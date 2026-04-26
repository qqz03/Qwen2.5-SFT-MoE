# build_moe_init.py
import os
os.environ["OPENBLAS_NUM_THREADS"] = "8"
os.environ["OMP_NUM_THREADS"]      = "8"
os.environ["MKL_NUM_THREADS"]      = "8"

import json, random, torch
from pathlib import Path
from sklearn.cluster import MiniBatchKMeans
from transformers import AutoTokenizer, AutoModelForCausalLM

from config    import Paths, MoEConfig
from local_data import load_local_dir
from moe_qwen  import convert_to_moe


def set_seed(s=42):
    random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


@torch.no_grad()
def collect_hidden(model, tokenizer, texts, max_length=512, max_pts=15000):
    """
    Run forward passes through the dense model and collect the hidden states
    entering each layer's FFN as the calibration set for k-means.
    """
    device = next(model.parameters()).device
    n      = len(model.model.layers)
    feats  = {i: [] for i in range(n)}
    hooks  = []

    def make_hook(i):
        def h(module, inp):
            x = inp[0].detach().reshape(-1, inp[0].shape[-1])
            # Randomly sample at most 256 tokens per example to avoid dominance
            # by long sequences.
            if x.shape[0] > 256:
                x = x[torch.randperm(x.shape[0])[:256]]
            feats[i].append(x.cpu())
        return h

    for i, layer in enumerate(model.model.layers):
        hooks.append(layer.mlp.register_forward_pre_hook(make_hook(i)))

    for txt in texts:
        enc = tokenizer(
            txt, return_tensors="pt",
            truncation=True, max_length=max_length
        ).to(device)
        model(**enc)

    for h in hooks:
        h.remove()

    out = {}
    for i, xs in feats.items():
        x = torch.cat(xs, 0).float().numpy()
        if x.shape[0] > max_pts:
            idx = torch.randperm(x.shape[0])[:max_pts].numpy()
            x   = x[idx]
        out[i] = x
    return out


def main():
    paths = Paths()
    cfg   = MoEConfig()
    out_dir = Path(paths.work_dir) / "checkpoints" / "moe_init"
    out_dir.mkdir(parents=True, exist_ok=True)
    set_seed(42)

    tokenizer = AutoTokenizer.from_pretrained(
        paths.model_dir, trust_remote_code=True
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token    = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id

    # 1. Load the dense model and collect hidden states.
    print("Loading dense model for hidden state collection...")
    dense = AutoModelForCausalLM.from_pretrained(
        paths.model_dir, torch_dtype=torch.bfloat16,
        trust_remote_code=True, device_map="auto"
    )
    dense.eval()

    lima  = load_local_dir(Path(paths.data_root) / "LIMA").shuffle(seed=42)
    texts = []
    for i in range(min(cfg.calibrate_samples, len(lima))):
        conv = lima[i].get("conversations", [])
        if len(conv) >= 2:
            msgs = [
                {"role": "user",      "content": conv[0]},
                {"role": "assistant", "content": conv[1]},
            ]
            texts.append(
                tokenizer.apply_chat_template(
                    msgs, tokenize=False, add_generation_prompt=False
                )
            )

    print(f"Collecting hidden states from {len(texts)} samples...")
    layer_pts = collect_hidden(
        dense, tokenizer, texts,
        cfg.calibrate_max_tokens,
        cfg.kmeans_max_points_per_layer,
    )
    del dense
    torch.cuda.empty_cache()

    # 2. Load a fresh model and convert it to MoE.
    print("Loading fresh model for MoE conversion...")
    moe = AutoModelForCausalLM.from_pretrained(
        paths.model_dir, torch_dtype=torch.bfloat16, trust_remote_code=True
    )
    moe = convert_to_moe(
        moe,
        num_experts = cfg.num_experts,
        top_k       = cfg.top_k,
        aux_coef    = cfg.router_aux_coef,
        router_temp = cfg.router_temp,
    )

    # 3. Initialize routers with k-means.
    print("Running K-Means per layer...")
    for i, layer in enumerate(moe.model.layers):
        km = MiniBatchKMeans(
            n_clusters  = cfg.num_experts,
            random_state = 42,
            batch_size  = 4096,
            n_init      = 10,
        )
        km.fit(layer_pts[i])

        c = torch.tensor(
            km.cluster_centers_,
            dtype = layer.mlp.router.weight.dtype
        )

        # Critical stabilization: normalize router weights.
        # The norm of a k-means centroid is close to the hidden-state norm
        # (~30). Directly copying centroids would produce router logits around
        # 900, leading to an extremely sharp softmax, vanishing gradients, and
        # almost no router updates during training.
        # Unit-norm normalization reduces logits to approximately 30, matching
        # the scale of a standard Linear layer and preserving usable gradients.
        c = c / c.norm(dim=1, keepdim=True).clamp(min=1e-6)

        layer.mlp.router.weight.data.copy_(c)

        if (i + 1) % 4 == 0:
            print(f"  layer {i+1}/{len(moe.model.layers)} done")

    # 4. Save the checkpoint.
    torch.save(
        {
            "model_state":    moe.state_dict(),
            "moe_cfg":        cfg.__dict__,
            "base_model_dir": paths.model_dir,
        },
        out_dir / "moe_init.pt",
    )
    tokenizer.save_pretrained(out_dir / "tokenizer")
    with open(out_dir / "moe_cfg.json", "w") as f:
        json.dump(cfg.__dict__, f, indent=2)

    print(f"\nSaved to {out_dir}")


if __name__ == "__main__":
    main()
