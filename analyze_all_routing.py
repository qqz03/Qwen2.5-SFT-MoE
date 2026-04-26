# analyze_all_routing.py -- complete corrected version.
"""
Generate the full visualization suite from the JSON produced by
eval_all_models.py.

Input: all_models_lm_eval_routing.json
Output (plots_all_models/ directory):
  accuracy_comparison.png
  entropy_evolution_by_task.png
  heatmap_grid_stage2.png
  specialization_grid.png
  utilization_deadexperts.png
  summary.json
"""

import json
import argparse
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ─────────────────────────────────────────────────────────────
# 0. Constants.
# ─────────────────────────────────────────────────────────────

TASK_LABELS = {
    "gsm8k":        "GSM8K (4-shot)",
    "arc_challenge": "ARC-Challenge (25-shot)",
    # "boolq":         "BoolQ (32-shot)",
    "arc_easy":      "ARC-Easy (0-shot)",
}

MODEL_ORDER  = ["Dense-orig", "MoE-Init", "MoE-Stage1", "MoE-Stage2"]
MODEL_COLORS = ["#7f7f7f",    "#4C72B0",   "#DD8452",    "#55A868"]

TASK_COLORS = {
    "gsm8k":        "#4C72B0",
    "arc_challenge": "#DD8452",
    # "boolq":         "#55A868",
    "arc_easy":      "#C44E52",
}


# ─────────────────────────────────────────────────────────────
# 1. Data parsing utilities.
# ─────────────────────────────────────────────────────────────

def layer_label(full_name: str) -> str:
    """Shorten full names such as 'model.layers.3.mlp' to 'L3'."""
    parts = full_name.split(".")
    for i, p in enumerate(parts):
        if p == "layers" and i + 1 < len(parts):
            return f"L{parts[i + 1]}"
    return full_name.split(".")[-1]


def routing_entropy(probs) -> float:
    """Compute the Shannon entropy of an expert distribution in nats."""
    p = np.array(probs, dtype=np.float64) + 1e-9
    p /= p.sum()
    return float(-np.sum(p * np.log(p)))


def _extract_counts(obj) -> np.ndarray:
    """
    Support two possible storage formats emitted by eval_all_models.py:
      Format A (recommended): {"counts": [c0, c1, c2, c3]}
      Format B:               [p0, p1, p2, p3]
    Both formats return a float64 ndarray for subsequent normalization.
    """
    if isinstance(obj, dict):
        # Format A: {"counts": [...]}.
        if "counts" in obj:
            return np.array(obj["counts"], dtype=np.float64)
        # Format A': {"probs": [...]}.
        if "probs" in obj:
            return np.array(obj["probs"], dtype=np.float64)
        raise KeyError(
            f"routing layer object has neither 'counts' nor 'probs'; "
            f"available keys: {list(obj.keys())}"
        )
    # Format B: a list or ndarray directly.
    if isinstance(obj, (list, np.ndarray)):
        return np.array(obj, dtype=np.float64)
    raise TypeError(f"unrecognized routing layer object type: {type(obj)}")


def merge_modes(task_block: dict) -> dict:
    """
    Merge counts from loglikelihood and generate_until modes for one task.
    Return {layer: [prob_0, ..., prob_{E-1}]} with normalized probabilities.
    Dense models with task_block = {} return {}.
    """
    merged: dict = {}
    for _mode, layer_dict in task_block.items():
        if not isinstance(layer_dict, dict):
            continue                        # Skip malformed mode blocks.
        for layer, obj in layer_dict.items():
            try:
                cnt = _extract_counts(obj)  # Support multiple storage formats.
            except (KeyError, TypeError) as e:
                print(f"  [warn] merge_modes: failed to parse {layer} -> {e}")
                continue
            if layer not in merged:
                merged[layer] = cnt.copy()
            else:
                # Counts from different modes can be accumulated if lengths
                # match.
                if cnt.shape == merged[layer].shape:
                    merged[layer] += cnt
                else:
                    print(f"  [warn] {layer}: inconsistent expert count "
                          f"{merged[layer].shape} vs {cnt.shape}; skipped")

    out: dict = {}
    for layer, cnt in merged.items():
        s = max(float(cnt.sum()), 1e-9)
        out[layer] = (cnt / s).tolist()
    return out


def get_model_task_routing(all_obj: dict, model_name: str) -> dict:
    """
    Return routing distributions as {task_name: {layer_name: [probs...]}}.
    Dense models with routing={} return {}.
    """
    raw = all_obj["models"][model_name].get("routing", {})
    out: dict = {}
    for task, task_block in raw.items():
        merged = merge_modes(task_block)
        if merged:
            out[task] = merged
    return out


def get_sorted_layers(rd: dict) -> list:
    """Sort by layer index (L0, L1, ..., L23) rather than lexicographic order."""
    def _key(name):
        lbl = layer_label(name)
        num = lbl.lstrip("L")
        return int(num) if num.isdigit() else 999
    return sorted(rd.keys(), key=_key)


# ─────────────────────────────────────────────────────────────
# 2. Plotting utilities.
# ─────────────────────────────────────────────────────────────

def _heatmap(data_mat, row_labels, col_labels, title, save_path,
             cmap="Blues", diverging=False):
    """
    Generic heatmap. data_mat is an ndarray with shape (n_layers, n_experts).
    If diverging=True, use a symmetric color scale suitable for difference maps.
    """
    if data_mat is None or data_mat.ndim < 2 or data_mat.size == 0:
        print(f"  [skip heatmap] {Path(save_path).name}: empty data")
        return
    nr, nc = data_mat.shape
    fig, ax = plt.subplots(figsize=(max(6, nc * 0.9), max(4, nr * 0.32)))

    if diverging:
        vmax = max(abs(float(data_mat.min())), abs(float(data_mat.max())), 1e-6)
        im   = ax.imshow(data_mat, aspect="auto", cmap=cmap, vmin=-vmax, vmax=vmax)
    else:
        vmax = max(float(data_mat.max()), 1e-6)
        im   = ax.imshow(data_mat, aspect="auto", cmap=cmap, vmin=0, vmax=vmax)

    ax.set_xticks(range(nc));  ax.set_xticklabels(col_labels, fontsize=8)
    ax.set_yticks(range(nr));  ax.set_yticklabels(row_labels,  fontsize=7)
    ax.set_xlabel("Expert Index");  ax.set_ylabel("Layer")
    ax.set_title(title, fontsize=10)
    plt.colorbar(im, ax=ax, fraction=0.03, pad=0.04)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150);  plt.close()


# ─────────────────────────────────────────────────────────────
# 3. Figure 1: Accuracy comparison.
# ─────────────────────────────────────────────────────────────

def plot_accuracy_comparison(all_obj: dict, out_dir: Path):
    tasks  = ["gsm8k", "arc_challenge", "arc_easy"]
    labels = [TASK_LABELS[t] for t in tasks]
    x      = np.arange(len(tasks))
    w      = 0.18

    fig, ax = plt.subplots(figsize=(13, 5))

    for i, (model_name, color) in enumerate(zip(MODEL_ORDER, MODEL_COLORS)):
        model_data = all_obj["models"].get(model_name, {})
        pm         = model_data.get("primary_metrics", {})
        vals       = [pm.get(t, {}).get("value", 0.0) for t in tasks]
        bars       = ax.bar(x + i * w, vals, width=w, label=model_name,
                            color=color, alpha=0.9)
        ax.bar_label(bars, fmt="%.3f", fontsize=7, padding=2)

    ax.set_xticks(x + w * (len(MODEL_ORDER) - 1) / 2)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("Primary Metric (acc / exact_match)")
    ax.set_ylim(0, 1.12)
    # Use an actual newline in the title.
    ax.set_title(
        "Benchmark Accuracy: Dense-orig vs MoE-Init vs MoE-Stage1 vs MoE-Stage2\n"
        "(GSM8K 4-shot | ARC-Challenge 25-shot | ARC-Easy 0-shot)"
    )
    ax.legend(fontsize=9, loc="upper right")
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    p = out_dir / "accuracy_comparison.png"
    plt.savefig(p, dpi=150);  plt.close()
    print(f"  → {p.name}")


# ─────────────────────────────────────────────────────────────
# 4. Figure 2: Entropy evolution.
# ─────────────────────────────────────────────────────────────

def plot_entropy_evolution_by_task(all_obj: dict, out_dir: Path):
    tasks = ["gsm8k", "arc_challenge", "arc_easy"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 5), sharey=False)
    axes_flat = axes.flatten()

    for ax, task in zip(axes_flat, tasks):
        for model_name, color in zip(MODEL_ORDER, MODEL_COLORS):
            routing = get_model_task_routing(all_obj, model_name)
            rd      = routing.get(task, {})
            if not rd:
                continue
            layers = get_sorted_layers(rd)
            ents   = [routing_entropy(rd[l]) for l in layers]
            ax.plot(
                range(len(layers)), ents,
                label=model_name, color=color,
                marker="o", linewidth=1.4, markersize=3,
            )

        ax.set_title(TASK_LABELS[task], fontsize=10)
        ax.set_xlabel("Layer Index", fontsize=8)
        ax.set_ylabel("Routing Entropy (nats)", fontsize=8)
        ax.grid(alpha=0.3)

    # Select the first axes with legend handles.
    handles, labels_leg = [], []
    for ax in axes_flat:
        h, l = ax.get_legend_handles_labels()
        if h:
            handles, labels_leg = h, l
            break
    if handles:
        fig.legend(handles, labels_leg, loc="upper center", ncol=4, fontsize=9,
                   bbox_to_anchor=(0.5, 1.01))

    fig.suptitle("Layer-wise Routing Entropy Across Training Stages", fontsize=11, y=1.03)
    plt.tight_layout()
    p = out_dir / "entropy_evolution_by_task.png"
    plt.savefig(p, dpi=150, bbox_inches="tight");  plt.close()
    print(f"  → {p.name}")


# ─────────────────────────────────────────────────────────────
# 5. Figure 3: Stage 2 expert utilization heatmap grid.
# ─────────────────────────────────────────────────────────────

def plot_stage2_heatmap_grid(all_obj: dict, out_dir: Path):
    model_name = "MoE-Stage2"
    routing    = get_model_task_routing(all_obj, model_name)
    tasks      = ["gsm8k", "arc_challenge", "arc_easy"]

    fig, axes = plt.subplots(1, 3, figsize=(13, 5))
    axes_flat = axes.flatten()

    for ax, task in zip(axes_flat, tasks):
        rd = routing.get(task, {})
        if not rd:
            ax.axis("off")
            ax.text(0.5, 0.5, f"{TASK_LABELS[task]}\n(no data)",
                    ha="center", va="center", transform=ax.transAxes, fontsize=10)
            continue

        layers = get_sorted_layers(rd)
        data   = np.array([rd[l] for l in layers])   # (n_layers, n_experts)
        n_exp  = data.shape[1]

        im = ax.imshow(data, aspect="auto", cmap="Blues",
                       vmin=0, vmax=max(float(data.max()), 1e-6))
        ax.set_title(TASK_LABELS[task], fontsize=10)
        ax.set_xticks(range(n_exp))
        ax.set_xticklabels([f"E{i}" for i in range(n_exp)], fontsize=8)
        ax.set_yticks(range(len(layers)))
        ax.set_yticklabels([layer_label(l) for l in layers], fontsize=6)
        ax.set_xlabel("Expert Index", fontsize=8)
        ax.set_ylabel("Layer", fontsize=8)
        plt.colorbar(im, ax=ax, fraction=0.03, pad=0.04)

    fig.suptitle(f"[{model_name}] Expert Utilization Heatmaps", fontsize=12, y=1.01)
    plt.tight_layout()
    p = out_dir / "heatmap_grid_stage2.png"
    plt.savefig(p, dpi=150, bbox_inches="tight");  plt.close()
    print(f"  → {p.name}")


# ─────────────────────────────────────────────────────────────
# 6. Figure 4: Specialization grid.
# ─────────────────────────────────────────────────────────────

def plot_specialization_grid(all_obj: dict, out_dir: Path):
    """
    Two rows (Stage1/Stage2) by two columns (vs ARC-Challenge / vs ARC-Easy).
    Red indicates higher GSM8K usage; blue indicates higher comparison-task
    usage.
    """
    models        = ["MoE-Stage1", "MoE-Stage2"]
    compare_pairs = [
        ("gsm8k", "arc_challenge"),
        ("gsm8k", "arc_easy"),
    ]

    fig, axes = plt.subplots(
        len(models), len(compare_pairs),
        figsize=(13, 5 * len(models)),
    )
    if len(models) == 1:
        axes = axes[np.newaxis, :]

    for r, model_name in enumerate(models):
        routing = get_model_task_routing(all_obj, model_name)

        for c, (task_a, task_b) in enumerate(compare_pairs):
            ax = axes[r, c]

            if task_a not in routing or task_b not in routing:
                ax.axis("off")
                ax.text(0.5, 0.5, "no data", ha="center", va="center",
                        transform=ax.transAxes)
                continue

            common_layers = sorted(
                set(routing[task_a].keys()) & set(routing[task_b].keys()),
                key=lambda n: int(layer_label(n).lstrip("L"))
                              if layer_label(n).lstrip("L").isdigit() else 999
            )
            if not common_layers:
                ax.axis("off")
                continue

            mat_a = np.array([routing[task_a][l] for l in common_layers])
            mat_b = np.array([routing[task_b][l] for l in common_layers])
            diff  = mat_a - mat_b                          # (n_layers, n_experts)
            vmax  = max(abs(float(diff.min())), abs(float(diff.max())), 1e-6)
            n_exp = diff.shape[1]

            im = ax.imshow(diff, aspect="auto", cmap="RdBu_r", vmin=-vmax, vmax=vmax)
            # Use an actual newline in the title.
            ax.set_title(
                f"[{model_name}]\n"
                f"{TASK_LABELS[task_a].split(' ')[0]} "
                f"− {TASK_LABELS[task_b].split(' ')[0]}",
                fontsize=9,
            )
            ax.set_xticks(range(n_exp))
            ax.set_xticklabels([f"E{i}" for i in range(n_exp)], fontsize=8)
            ax.set_yticks(range(len(common_layers)))
            ax.set_yticklabels([layer_label(l) for l in common_layers], fontsize=6)
            ax.set_xlabel("Expert Index", fontsize=8)
            ax.set_ylabel("Layer", fontsize=8)
            plt.colorbar(im, ax=ax, fraction=0.03, pad=0.04)

    # Use an actual newline in the title.
    fig.suptitle(
        "Expert Specialization: GSM8K − Other Task\n"
        "Red = Math-preferred  |  Blue = Other task-preferred",
        fontsize=11, y=1.01,
    )
    plt.tight_layout()
    p = out_dir / "specialization_grid.png"
    plt.savefig(p, dpi=150, bbox_inches="tight");  plt.close()
    print(f"  → {p.name}")


# ─────────────────────────────────────────────────────────────
# 7. Figure 5: Utilization bars and dead experts.
# ─────────────────────────────────────────────────────────────

def plot_utilization_deadexperts(all_obj: dict, out_dir: Path, threshold: float = 0.01):
    tasks = list(TASK_LABELS.keys())
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Left panel: mean expert utilization.
    ax_util   = axes[0]
    width     = 0.18
    n_exp_ref = None
    bar_idx   = 0          # Independent counter incremented only when plotted.

    for model_name, color in zip(MODEL_ORDER, MODEL_COLORS):
        routing   = get_model_task_routing(all_obj, model_name)
        all_probs = [
            np.array(probs)
            for rd in routing.values()
            for probs in rd.values()
        ]
        if not all_probs:
            continue       # Skip Dense-orig without incrementing bar_idx.

        avg   = np.stack(all_probs).mean(axis=0)
        n_exp = len(avg)
        if n_exp_ref is None:
            n_exp_ref = n_exp

        # Use bar_idx rather than the original model index.
        x = np.arange(n_exp) + bar_idx * width
        ax_util.bar(x, avg, width=width, label=model_name, color=color, alpha=0.9)
        bar_idx += 1

    if n_exp_ref is not None:
        uniform = 1.0 / n_exp_ref
        ax_util.axhline(uniform, color="red", linestyle="--", linewidth=1.3,
                        label=f"Uniform (1/{n_exp_ref} = {uniform:.3f})")
        # bar_idx starts at zero, so this center offset aligns grouped bars.
        center_offset = width * (bar_idx - 1) / 2
        ax_util.set_xticks(np.arange(n_exp_ref) + center_offset)
        ax_util.set_xticklabels([f"E{i}" for i in range(n_exp_ref)], fontsize=8)

    ax_util.set_title("Avg Expert Utilization (all layers & tasks)", fontsize=10)
    ax_util.set_xlabel("Expert Index", fontsize=9)
    ax_util.set_ylabel("Mean Activation Rate", fontsize=9)
    ax_util.legend(fontsize=8, loc="upper right")
    ax_util.grid(axis="y", alpha=0.3)

    # Right panel: number of dead expert slots.
    ax_dead = axes[1]
    width2  = 0.18
    x2      = np.arange(len(MODEL_ORDER))

    for j, (task, color) in enumerate(TASK_COLORS.items()):
        vals = []
        for model_name in MODEL_ORDER:
            routing = get_model_task_routing(all_obj, model_name)
            rd      = routing.get(task, {})
            dead    = sum(
                1 for probs in rd.values() for p in probs if p < threshold
            )
            vals.append(dead)
        bars = ax_dead.bar(
            x2 + j * width2, vals, width=width2,
            label=TASK_LABELS[task].split(" ")[0], color=color, alpha=0.9,
        )
        ax_dead.bar_label(bars, padding=2, fontsize=7)

    ax_dead.set_xticks(x2 + width2 * (len(TASK_COLORS) - 1) / 2)
    ax_dead.set_xticklabels(MODEL_ORDER, rotation=8, fontsize=9)
    ax_dead.set_title(f"Dead Expert Slots (activation < {threshold})", fontsize=10)
    ax_dead.set_ylabel("Count", fontsize=9)
    ax_dead.legend(fontsize=8, loc="upper right")
    ax_dead.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    p = out_dir / "utilization_deadexperts.png"
    plt.savefig(p, dpi=150);  plt.close()
    print(f"  → {p.name}")


# ─────────────────────────────────────────────────────────────
# 8. Summary JSON
# ─────────────────────────────────────────────────────────────

def save_summary(all_obj: dict, out_dir: Path):
    summary = {"meta": all_obj.get("meta", {}), "models": {}}

    for model_name in MODEL_ORDER:
        model_data = all_obj["models"].get(model_name, {})
        routing    = get_model_task_routing(all_obj, model_name)

        entropy_summary: dict = {}
        for task, rd in routing.items():
            layers = get_sorted_layers(rd)
            if not layers:
                continue
            ents = [routing_entropy(rd[l]) for l in layers]
            entropy_summary[task] = {
                "mean":     round(float(np.mean(ents)), 4),
                "min":      round(float(np.min(ents)),  4),
                "max":      round(float(np.max(ents)),  4),
                "n_layers": len(ents),
            }

        summary["models"][model_name] = {
            "primary_metrics": model_data.get("primary_metrics", {}),
            "entropy_summary": entropy_summary,
        }

    p = out_dir / "summary.json"
    with open(p, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"  → {p.name}")


# ─────────────────────────────────────────────────────────────
# 9. Main entry point.
# ─────────────────────────────────────────────────────────────

def _print_accuracy_table(all_obj: dict):
    tasks = ["gsm8k", "arc_challenge", "boolq", "arc_easy"]
    hdrs  = ["GSM8K(4)", "ARC-C(25)", "BoolQ(32)", "ARC-E(0)"]
    W     = 12
    bar   = "─" * (18 + W * len(tasks))
    # Use actual newlines in f-strings.
    print(f"\n  ┌─ Accuracy Table {'─' * len(bar)}┐")
    print(f"  │ {'Model':<18}" + "".join(f"{h:>{W}}" for h in hdrs) + " │")
    print(f"  │ {bar} │")
    for model_name in MODEL_ORDER:
        pm  = all_obj["models"].get(model_name, {}).get("primary_metrics", {})
        row = f"  │ {model_name:<18}" + "".join(
            f"{pm.get(t, {}).get('value', 0.0):{W}.4f}" for t in tasks
        ) + " │"
        print(row)
    print(f"  └{'─' * (20 + W * len(tasks))}┘\n")


def main():
    ap = argparse.ArgumentParser("Analyze all-model lm_eval + routing results")
    ap.add_argument("--json_path", required=True,
                    help="Path to all_models_lm_eval_routing.json")
    ap.add_argument("--out_dir",   default=None,
                    help="Output directory; defaults to plots_all_models/ beside json_path")
    args = ap.parse_args()

    with open(args.json_path, "r", encoding="utf-8") as f:
        all_obj = json.load(f)

    out_dir = (
        Path(args.out_dir)
        if args.out_dir
        else Path(args.json_path).parent / "plots_all_models"
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n[output directory] {out_dir}\n{'-' * 60}")

    print("1/6  Accuracy comparison ...")
    plot_accuracy_comparison(all_obj, out_dir)

    print("2/6  Entropy evolution by task ...")
    plot_entropy_evolution_by_task(all_obj, out_dir)

    print("3/6  Stage2 heatmap grid ...")
    plot_stage2_heatmap_grid(all_obj, out_dir)

    print("4/6  Specialization grid ...")
    plot_specialization_grid(all_obj, out_dir)

    print("5/6  Utilization + dead experts ...")
    plot_utilization_deadexperts(all_obj, out_dir)

    print("6/6  Saving summary JSON ...")
    save_summary(all_obj, out_dir)

    _print_accuracy_table(all_obj)
    n_plots = sum(1 for p in out_dir.iterdir() if p.suffix == ".png")
    print(f"[done] Completed: {n_plots} plots + summary.json -> {out_dir}\n")


if __name__ == "__main__":
    main()
