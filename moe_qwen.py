# moe_qwen.py
import torch
import torch.nn as nn
import torch.nn.functional as F


def _slice_linear(src, out_s, out_e, in_s=None, in_e=None):
    in_f = src.in_features if in_s is None else (in_e - in_s)
    new = nn.Linear(in_f, out_e - out_s, bias=src.bias is not None)
    with torch.no_grad():
        w = src.weight[out_s:out_e]
        if in_s is not None:
            w = w[:, in_s:in_e]
        new.weight.copy_(w)
        if src.bias is not None:
            new.bias.copy_(src.bias[out_s:out_e])
    return new.to(src.weight.dtype)


class SplitExpert(nn.Module):
    def __init__(self, gate_proj, up_proj, down_proj, act_fn):
        super().__init__()
        self.gate_proj = gate_proj
        self.up_proj = up_proj
        self.down_proj = down_proj
        self.act_fn = act_fn

    @classmethod
    def from_dense(cls, base_mlp, start, end):
        gate = _slice_linear(base_mlp.gate_proj, start, end)
        up = _slice_linear(base_mlp.up_proj, start, end)
        down = _slice_linear(
            base_mlp.down_proj,
            0, base_mlp.down_proj.out_features,
            start, end
        )
        return cls(gate, up, down, base_mlp.act_fn)

    def forward(self, x):
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


class QwenMLPMoE(nn.Module):
    def __init__(self, base_mlp, num_experts=4, top_k=2,
                 aux_coef=0.001, router_temp=1.0):
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        self.aux_coef = aux_coef
        self.router_temp = router_temp

        hidden_size = base_mlp.gate_proj.in_features
        intermediate_size = base_mlp.gate_proj.out_features
        src_dtype = base_mlp.gate_proj.weight.dtype

        cuts = torch.linspace(0, intermediate_size, num_experts + 1).long().tolist()
        self.experts = nn.ModuleList([
            SplitExpert.from_dense(base_mlp, cuts[i], cuts[i + 1])
            for i in range(num_experts)
        ])

        self.router = nn.Linear(hidden_size, num_experts, bias=False).to(src_dtype)
        nn.init.normal_(self.router.weight, std=0.02)

        self.last_aux_loss = None
        self.register_buffer(
            "routing_counter",
            torch.zeros(num_experts),
            persistent=False,
        )

    def reset_stats(self):
        self.routing_counter.zero_()

    def forward(self, x):
        dtype = x.dtype
        orig_shape = x.shape
        x_flat = x.reshape(-1, x.shape[-1])

        logits = self.router(x_flat).float() / self.router_temp
        topk_v, topk_i = torch.topk(logits, self.top_k, dim=-1)
        topk_p = F.softmax(topk_v, dim=-1).to(dtype)

        out = torch.zeros_like(x_flat)

        for e, expert in enumerate(self.experts):
            mask = (topk_i == e)
            if not mask.any():
                continue
            t_idx, k_idx = mask.nonzero(as_tuple=True)
            y = expert(x_flat[t_idx]).to(dtype)
            w = topk_p[t_idx, k_idx].unsqueeze(-1)
            out.index_add_(0, t_idx, y * w)
            self.routing_counter[e] += mask.sum().detach().float()

        probs = F.softmax(logits, dim=-1).mean(0)
        assign = torch.zeros_like(probs)
        flat = topk_i.reshape(-1)
        assign.scatter_add_(
            0,
            flat,
            torch.ones(flat.shape[0], dtype=assign.dtype, device=assign.device),
        )
        assign = assign / flat.numel()
        self.last_aux_loss = self.num_experts * (assign * probs).sum() * self.aux_coef

        return out.reshape(orig_shape)


def convert_to_moe(model, num_experts=4, top_k=2,
                   aux_coef=0.001, router_temp=1.0):
    for layer in model.model.layers:
        layer.mlp = QwenMLPMoE(
            layer.mlp,
            num_experts=num_experts,
            top_k=top_k,
            aux_coef=aux_coef,
            router_temp=router_temp,
        )
    return model


def iter_moe(model):
    for name, m in model.named_modules():
        if isinstance(m, QwenMLPMoE):
            yield name, m


def get_aux_loss(model):
    losses = [
        m.last_aux_loss
        for _, m in iter_moe(model)
        if m.last_aux_loss is not None
    ]
    if not losses:
        return torch.tensor(0.0, device=next(model.parameters()).device)
    return torch.stack(losses).sum()


def reset_stats(model):
    for _, m in iter_moe(model):
        m.reset_stats()


def get_routing_stats(model):
    out = {}
    for name, m in iter_moe(model):
        total = max(float(m.routing_counter.sum()), 1.0)
        out[name] = (m.routing_counter / total).detach().cpu().tolist()
    return out


# Return raw routing counts for accumulation across lm_eval batches.
def get_routing_counts(model):
    """
    Return the current raw, unnormalized routing-count tensors for all MoE
    layers. This supports external accumulation across repeated calls. Dense
    models without MoE layers return an empty dictionary. Call reset_stats(model)
    before use to clear existing counters.
    """
    out = {}
    for name, m in iter_moe(model):
        out[name] = m.routing_counter.detach().cpu().clone()
    return out
