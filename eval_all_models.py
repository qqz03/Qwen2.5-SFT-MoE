# eval_all_models.py
import os
import json
import argparse
from pathlib import Path
from collections import defaultdict

# Must be set before importing torch to reduce CUDA memory fragmentation for
# BoolQ 32-shot evaluation.
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

from lm_eval import simple_evaluate
from lm_eval.models.huggingface import HFLM
from lm_eval.tasks import TaskManager

# Local get_routing_counts implementation based on iter_moe.
from moe_qwen import convert_to_moe, reset_stats, iter_moe


def get_routing_counts(model):
    """
    Read raw, unnormalized routing-count tensors from all MoE layers.
    Return {layer_name: Tensor[num_experts]} on CPU.
    """
    return {
        name: m.routing_counter.detach().cpu().clone()
        for name, m in iter_moe(model)
    }


# Task-specific batch sizes.
# BoolQ 32-shot: 32 passages (~120 tokens each) yield contexts of ~5000 tokens.
# loglikelihood requires full-sequence logits:
# [batch, 5000, 151936] x 2 bytes.
# batch=32 requires ~75 GiB and can OOM; small batches remain tractable.
# ARC-Challenge 25-shot has moderate sequence lengths.
# GSM8K/ARC-Easy have shorter sequences or generation-oriented workloads.
TASK_BATCH_SIZES = {
    "boolq_local":         4,   # 32-shot with long passages; main OOM risk.
    "arc_challenge_local": 32,  # 25-shot with moderate sequence length.
    "arc_easy_local":      32,  # 0-shot and lightweight.
    "gsm8k_local":         32,  # Generation task with lower memory pressure.
}

MAX_LENGTH = 8192   # Hard truncation cap for BoolQ 32-shot contexts.


# ─────────────────────────────────────────────────────────────
# 1. Model loading.
# ─────────────────────────────────────────────────────────────

def _patch_tokenizer(tok):
    if tok.pad_token is None:
        tok.pad_token    = tok.eos_token
        tok.pad_token_id = tok.eos_token_id


def load_dense(model_dir, device="cuda"):
    tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    _patch_tokenizer(tok)
    model = AutoModelForCausalLM.from_pretrained(
        model_dir, torch_dtype=torch.bfloat16, trust_remote_code=True
    ).to(device).eval()
    model.config.pad_token_id = tok.pad_token_id
    return model, tok, None


def load_moe_ckpt(ckpt_path, model_dir, device="cuda"):
    pkg     = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    moe_cfg = pkg["moe_cfg"]

    tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    _patch_tokenizer(tok)

    model = AutoModelForCausalLM.from_pretrained(
        model_dir, torch_dtype=torch.bfloat16, trust_remote_code=True
    )
    model = convert_to_moe(
        model,
        num_experts = moe_cfg["num_experts"],
        top_k       = moe_cfg["top_k"],
        aux_coef    = moe_cfg["router_aux_coef"],
        router_temp = moe_cfg.get("router_temp", 1.0),
    )
    model.load_state_dict(pkg["model_state"], strict=False)
    model.config.pad_token_id = tok.pad_token_id
    return model.to(device).eval(), tok, moe_cfg


# ─────────────────────────────────────────────────────────────
# 2. RoutedHFLM: lm_eval wrapper with routing-count collection.
# ─────────────────────────────────────────────────────────────

class RoutedHFLM(HFLM):
    """
    Extend HFLM and override loglikelihood/generate_until to collect MoE routing
    counts around each evaluation call. For dense models with is_moe=False,
    reset and collection are no-op operations.

    Implementation notes:
      - max_length is forwarded to the superclass to truncate extremely long
        BoolQ 32-shot contexts and avoid OOM.
      - batch_size is supplied externally per task rather than fixed globally.
    """

    def __init__(self, pretrained, tokenizer, batch_size=8,
                 max_length=MAX_LENGTH, device="cuda", is_moe=False, **kwargs):
        super().__init__(
            pretrained = pretrained,
            tokenizer  = tokenizer,
            batch_size = batch_size,
            max_length = max_length,   # Forward to HFLM to truncate long contexts.
            device     = device,
            dtype      = "bfloat16",
            **kwargs,
        )
        self._is_moe    = is_moe
        self.current_task = None
        # routing_counts[canonical_task][mode][layer] = cumulative Tensor (cpu)
        self.routing_counts = defaultdict(lambda: defaultdict(dict))

    def set_task(self, task_name):
        self.current_task = task_name

    def _accumulate(self, mode):
        if not self._is_moe:
            return
        task   = self.current_task or "unknown"
        counts = get_routing_counts(self.model)   # {layer_name: Tensor}
        for layer, c in counts.items():
            bucket = self.routing_counts[task][mode]
            if layer not in bucket:
                bucket[layer] = c.clone().float()
            else:
                bucket[layer] = bucket[layer] + c.float()

    def loglikelihood(self, requests):
        if self._is_moe:
            reset_stats(self.model)
        out = super().loglikelihood(requests)
        self._accumulate("loglikelihood")
        return out

    def generate_until(self, requests):
        if self._is_moe:
            reset_stats(self.model)
        out = super().generate_until(requests)
        self._accumulate("generate_until")
        return out

    def dump_routing_jsonable(self):
        out = {}
        for task, mode_dict in self.routing_counts.items():
            out[task] = {}
            for mode, layer_dict in mode_dict.items():
                out[task][mode] = {}
                for layer, cnt in layer_dict.items():
                    cnt_list = cnt.tolist()
                    s = max(sum(cnt_list), 1e-9)
                    out[task][mode][layer] = {
                        "counts": cnt_list,
                        "probs":  [x / s for x in cnt_list],
                    }
        return out


# ─────────────────────────────────────────────────────────────
# 3. Task configuration for local *_local task names.
# ─────────────────────────────────────────────────────────────

def build_task_spec():
    """
    lm_eval_key: YAML filename without .yaml and task name passed to
    simple_evaluate.
    canonical: unified key used for routing statistics and result JSON.
    fewshot rationale:
      GSM8K       4-shot   official Qwen2.5 base setting
      ARC-C      25-shot   official Qwen2.5 base setting
      BoolQ      32-shot   LLaMA-MoE / harness fallback
      ARC-Easy    0-shot   user fallback
    """
    return {
        "gsm8k_local":         {"canonical": "gsm8k",         "fewshot": 4},
        "arc_challenge_local": {"canonical": "arc_challenge",  "fewshot": 25},
        "boolq_local":         {"canonical": "boolq",          "fewshot": 32},
        "arc_easy_local":      {"canonical": "arc_easy",       "fewshot": 0},
    }


def extract_primary_metric(task_metrics: dict):
    """
    Extract the most relevant numeric metric from an lm_eval results dictionary.
    lm_eval may include nonnumeric entries such as 'alias' or 'samples', so
    explicit filtering is required before conversion to float.
    """
    priority = [
        "exact_match,none", "acc_norm,none", "acc,none",
        "exact_match",      "acc_norm",      "acc",
    ]
    for k in priority:
        if k in task_metrics:
            try:
                return k, float(task_metrics[k])
            except (ValueError, TypeError):
                continue
    # Fallback: scan all keys and skip values that cannot be converted to float.
    for k, v in task_metrics.items():
        if k.endswith("_stderr,none") or k.endswith("_stderr"):
            continue
        try:
            return k, float(v)
        except (ValueError, TypeError):
            continue
    raise ValueError(f"No numeric metric found in task_metrics: {task_metrics}")


# ─────────────────────────────────────────────────────────────
# 4. Single-model evaluation.
#    Batch size is set dynamically from TASK_BATCH_SIZES[task_key] instead of a
#    fixed global value.
# ─────────────────────────────────────────────────────────────

def eval_one_model(label, model, tok, task_manager,
                   device="cuda", limit=None, is_moe=False,
                   only_task=None):
    """
    Evaluate a single model on all tasks or on one specified task.

    only_task: if specified, e.g. "boolq_local", evaluate only that task;
               if None, evaluate all four tasks.
    """
    task_spec = build_task_spec()

    # If --task is specified, evaluate only that task.
    if only_task is not None:
        if only_task not in task_spec:
            raise ValueError(f"Unknown task: {only_task}. "
                             f"Valid: {list(task_spec.keys())}")
        task_spec = {only_task: task_spec[only_task]}

    # Recreate RoutedHFLM per task so batch_size and max_length take effect for
    # the current task.
    all_results     = {}
    primary_metrics = {}
    routing_data    = defaultdict(lambda: defaultdict(dict))

    print(f"\n{'=' * 72}")
    print(f"[{label}]")
    print(f"{'=' * 72}")

    for task_key, spec in task_spec.items():
        canonical  = spec["canonical"]
        fewshot    = spec["fewshot"]
        # Select a task-specific batch size.
        batch_size = TASK_BATCH_SIZES.get(task_key, 4)

        limit_str = str(limit) if limit is not None else "full"
        print(f"\n→ {task_key} ({canonical}) | fewshot={fewshot} | "
              f"batch={batch_size} | max_len={MAX_LENGTH} | limit={limit_str}")

        # Rebuild lm for each task to ensure batch_size and max_length apply.
        lm = RoutedHFLM(
            pretrained = model,
            tokenizer  = tok,
            batch_size = batch_size,
            max_length = MAX_LENGTH,
            device     = device,
            is_moe     = is_moe,
        )
        lm.set_task(canonical)

        res = simple_evaluate(
            model        = lm,
            tasks        = [task_key],
            num_fewshot  = fewshot,
            limit        = limit,
            log_samples  = False,
            task_manager = task_manager,   # Register local YAML tasks.
        )

        task_metrics          = res["results"].get(task_key, {})
        all_results[canonical] = task_metrics

        mk, mv = extract_primary_metric(task_metrics)
        primary_metrics[canonical] = {"metric": mk, "value": mv}
        print(f"   {mk} = {mv:.4f}")

        # Collect routing statistics accumulated during loglikelihood or
        # generate_until.
        rd = lm.dump_routing_jsonable()
        for t, md in rd.items():
            for m_key, ld in md.items():
                routing_data[t][m_key].update(ld)

        del lm
        torch.cuda.empty_cache()

    return {
        "results":         all_results,
        "primary_metrics": primary_metrics,
        "routing":         dict(routing_data),
    }


# ─────────────────────────────────────────────────────────────
# 5. Main entry point.
# ─────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser("Evaluate all models (local tasks) + routing")
    ap.add_argument("--model_dir",   default="/home/qianqz/Model/Qwen2.5-0.5B")
    ap.add_argument("--moe_init",    required=True)
    ap.add_argument("--stage1_ckpt", required=True)
    ap.add_argument("--stage2_ckpt", required=True)
    ap.add_argument("--yaml_dir",    required=True,
                    help="Directory containing files such as gsm8k_local.yaml")
    ap.add_argument("--out_dir",     default="/home/qianqz/Qwen-MoE/analysis_lmeval")
    ap.add_argument("--limit",       type=int, default=None,
                    help="Debug option: evaluate only the first N examples.")
    # Use --task to evaluate a single dataset per run.
    # Example usage for four separate runs:
    #   python eval_all_models.py --task gsm8k_local        ...
    #   python eval_all_models.py --task arc_challenge_local ...
    #   python eval_all_models.py --task arc_easy_local     ...
    #   python eval_all_models.py --task boolq_local        ...
    # Without --task, all tasks are evaluated in one run.
    ap.add_argument("--task", type=str, default=None,
                    choices=list(build_task_spec().keys()),
                    help="Evaluate only the specified task; omit to run all four tasks.")
    args = ap.parse_args()

    device  = "cuda" if torch.cuda.is_available() else "cpu"
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load local YAML tasks from yaml_dir.
    task_manager = TaskManager(include_path=args.yaml_dir)

    model_specs = [
        ("Dense-orig",  "dense", args.model_dir),
        ("MoE-Init",    "moe",   args.moe_init),
        ("MoE-Stage1",  "moe",   args.stage1_ckpt),
        ("MoE-Stage2",  "moe",   args.stage2_ckpt),
    ]

    # Include the task name in the output filename to simplify merging results
    # from separate runs.
    task_suffix = f"_{args.task}" if args.task else "_all"

    final_out = {
        "meta": {
            "model_dir":  args.model_dir,
            "yaml_dir":   args.yaml_dir,
            "task":       args.task or "all",
            "device":     device,
            "limit":      args.limit,
            "task_spec":  {k: v for k, v in build_task_spec().items()
                           if args.task is None or k == args.task},
            "batch_sizes": TASK_BATCH_SIZES,
        },
        "models": {},
    }

    for label, mode, path in model_specs:
        print(f"\n{'#' * 72}")
        print(f" Loading {label} ({mode}) → {path}")
        print(f"{'#' * 72}")

        if mode == "dense":
            model, tok, moe_cfg = load_dense(path, device)
            is_moe = False
        else:
            model, tok, moe_cfg = load_moe_ckpt(path, args.model_dir, device)
            is_moe = True

        final_out["models"][label] = {
            "mode":    mode,
            "path":    path,
            "moe_cfg": moe_cfg,
        }

        result = eval_one_model(
            label        = label,
            model        = model,
            tok          = tok,
            task_manager = task_manager,
            device       = device,
            limit        = args.limit,
            is_moe       = is_moe,
            only_task    = args.task,   # None runs all tasks; a string runs one.
        )
        final_out["models"][label].update(result)

        del model
        torch.cuda.empty_cache()

    # Save results.
    save_path = out_dir / f"all_models_lm_eval_routing{task_suffix}.json"
    with open(save_path, "w") as f:
        json.dump(final_out, f, indent=2, ensure_ascii=False)

    # Print summary table.
    tasks = (
        [args.task.replace("_local", "")] if args.task
        else ["gsm8k", "arc_challenge", "boolq", "arc_easy"]
    )
    hdrs = (
        [args.task] if args.task
        else ["GSM8K(4)", "ARC-C(25)", "BoolQ(32)", "ARC-E(0)"]
    )
    W = 14
    print(f"\n{'─' * 72}")
    print(f"{'Model':<18}" + "".join(f"{h:>{W}}" for h in hdrs))
    print(f"{'─' * 72}")
    for label, _, _ in model_specs:
        pm  = final_out["models"][label].get("primary_metrics", {})
        row = f"{label:<18}" + "".join(
            f"{pm.get(t, {}).get('value', float('nan')):{W}.4f}" for t in tasks
        )
        print(row)

    print(f"\n[done] Completed -> {save_path}")


if __name__ == "__main__":
    main()
