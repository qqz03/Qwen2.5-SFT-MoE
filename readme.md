# Qwen2.5-0.5B SFT Dense-to-MoE 

[![HuggingFace Model](https://img.shields.io/badge/🤗%20Model-qqz03%2FQwen2.5--SFT--MoE-blue)](https://huggingface.co/qqz03/Qwen2.5-SFT-MoE)

> **Trained MoE checkpoint:** [huggingface.co/qqz03/Qwen2.5-SFT-MoE](https://huggingface.co/qqz03/Qwen2.5-SFT-MoE)

This project converts the dense [Qwen2.5-0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B) language model into a fine-grained Mixture-of-Experts (MoE) architecture via parameter-preserving FFN partitioning, followed by a two-stage supervised fine-tuning (SFT) curriculum. Router weights are initialized from K-Means centroids of the dense model's hidden states, with unit-norm normalization to prevent softmax saturation. Evaluation is conducted through [LM Evaluation Harness](https://github.com/EleutherAI/lm-evaluation-harness) to ensure reproducible, protocol-consistent benchmark results.

---

## Repository Structure

```tree
├── config.py                       # Paths, MoEConfig, TrainConfig
├── moe_qwen.py                     # MoE architecture: SplitExpert, QwenMLPMoE, router utilities
├── build_moe_init.py               # Dense-to-MoE conversion + K-Means router initialization
├── local_data.py                   # Dataset loading, tokenization, SFTCollator
├── train_sft.py                    # Two-stage SFT training loop
├── eval_all_models.py              # LM Eval Harness evaluation + routing count collection
├── analyze_all_routing.py          # Visualization suite (accuracy, entropy, heatmaps)
└── requirements.txt
```

---

## Requirements

Python 3.10+, one CUDA GPU (A100 80 GB recommended for full evaluation).

```bash
pip install -r requirements.txt
```

Key dependencies: `transformers==4.47.1`, `datasets==2.21.0`, `scikit-learn==1.5.1`, `lm_eval[hf]==0.4.9.1`.

---

## Configuration

Edit the three path fields at the top of `config.py` before running anything:

```python
@dataclass
class Paths:
    model_dir: str = "/path/to/Qwen2.5-0.5B"   # downloaded base model
    data_root: str = "/path/to/datasets"         # root containing dataset subdirectories
    work_dir:  str = "/path/to/output"           # checkpoints and logs written here
```

All other hyperparameters (MoE architecture, training schedule, data mixture ratios) are documented inline in `config.py` and do not need to be changed for the default experiment.

---

## Step 1 — Download the Base Model

```bash
huggingface-cli download Qwen/Qwen2.5-0.5B \
    --local-dir /path/to/Qwen2.5-0.5B
```

---

## Step 2 — Download Datasets

Training uses LIMA, SlimOrca, and MetaMathQA. Evaluation uses GSM8K and ARC (both Easy and Challenge partitions). Download each to a subdirectory under `data_root`:

```bash
# Training datasets
huggingface-cli download GAIR/lima \
    --repo-type dataset --local-dir /path/to/datasets/LIMA

huggingface-cli download Open-Orca/SlimOrca \
    --repo-type dataset --local-dir /path/to/datasets/SlimOrca

huggingface-cli download meta-math/MetaMathQA \
    --repo-type dataset --local-dir /path/to/datasets/MetaMathQA

# Evaluation datasets
huggingface-cli download allenai/ai2_arc \
    --repo-type dataset --local-dir /path/to/datasets/ARC

huggingface-cli download openai/gsm8k \
    --repo-type dataset --local-dir /path/to/datasets/GSM8K
```

The expected layout under `data_root`:
```tree
data_root/
├── LIMA/
├── SlimOrca/
├── MetaMathQA/
├── ARC/
└── GSM8K/
```

---

## Step 3 — Build the MoE Checkpoint

This step loads the dense model, collects hidden states from 300 LIMA calibration samples, runs per-layer MiniBatch K-Means (K=4), unit-normalizes the cluster centroids, assigns them as router weights, and saves the converted model.

```bash
python build_moe_init.py
```

Output: `{work_dir}/checkpoints/moe_init/moe_init.pt`

Runtime: ~10–20 minutes on A100. No GPU is strictly required for this step if system RAM is sufficient, but it will be slower.

---

## Step 4 — Stage 1 SFT (General Instruction Following)

Trains on LIMA (1,000 samples) + SlimOrca (4,000 samples) for 3 epochs with an effective batch size of 32 (4 per-device × 8 gradient accumulation steps).

```bash
python train_sft.py \
    --stage 1 \
    --init_ckpt /path/to/work_dir/checkpoints/moe_init/moe_init.pt \
    --out_dir   /path/to/work_dir/checkpoints/stage1
```

Outputs per-epoch checkpoints (`stage1_epoch1.pt`, ...) and a final `stage1.pt`, along with a loss curve PNG and a CSV training log.

---

## Step 5 — Stage 2 SFT (Mathematical Reasoning)

Trains on MetaMathQA (5,000 samples) with a 15% Stage-1 replay mixture (~750 samples/epoch) to mitigate catastrophic forgetting, for 3 epochs.

```bash
python train_sft.py \
    --stage 2 \
    --init_ckpt /path/to/work_dir/checkpoints/stage1/stage1.pt \
    --out_dir   /path/to/work_dir/checkpoints/stage2
```

Output: `stage2.pt`, loss curves, training log.

---

## Step 6 — Evaluation

Evaluates four checkpoints (Dense-orig, MoE-Init, MoE-Stage1, MoE-Stage2) on three benchmarks via LM Evaluation Harness. Per-layer routing counts are collected simultaneously during inference and saved alongside accuracy results.

| Benchmark     | Split        | Few-shot | Protocol                              |
| ------------- | ------------ | -------- | ------------------------------------- |
| GSM8K         | test (1,319) | 4-shot   | Matches Qwen2.5 official base setting |
| ARC-Challenge | test (1,172) | 25-shot  | Matches Qwen2.5 official base setting |
| ARC-Easy      | test (2,376) | 0-shot   | —                                    |

```bash
python eval_all_models.py \
    --model_dir  /path/to/Qwen2.5-0.5B \
    --moe_init   /path/to/work_dir/checkpoints/moe_init/moe_init.pt \
    --stage1     /path/to/work_dir/checkpoints/stage1/stage1.pt \
    --stage2     /path/to/work_dir/checkpoints/stage2/stage2.pt \
    --task_dir   ./lm_eval_tasks \
    --out_dir    /path/to/work_dir/eval_results
```

Output: `all_models_lm_eval_routing.json` containing accuracy metrics and raw per-layer routing counts for all models and tasks.

To evaluate a single model on a single task (e.g., for debugging):

```bash
python eval_all_models.py ... --only_model MoE-Stage2 --only_task gsm8k_local
```

---

## Step 7 — Routing Analysis and Visualization

Reads the JSON produced in Step 6 and generates the full figure suite.

```bash
python analyze_all_routing.py \
    --input  /path/to/work_dir/eval_results/all_models_lm_eval_routing.json \
    --out_dir /path/to/work_dir/plots
```

Generated figures:

| File                              | Content                                              |
| --------------------------------- | ---------------------------------------------------- |
| `accuracy_comparison.png`       | Grouped bar chart across all models and tasks        |
| `entropy_evolution_by_task.png` | Layer-wise routing entropy, Init → Stage1 → Stage2 |
| `heatmap_grid_stage2.png`       | 24×4 expert utilization heatmap (MoE-Stage2)        |
| `specialization_grid.png`       | GSM8K − ARC-Easy signed difference maps             |
| `utilization_deadexperts.png`   | Dead expert counts (utilization < 1%) per stage      |
| `summary.json`                  | Numeric entropy statistics for all model–task pairs |

---

## Checkpoint Naming Convention
```tree
work_dir/
└── checkpoints/
├── moe_init/
│ └── moe_init.pt
├── stage1/
│ ├── stage1_epoch1.pt
│ ├── stage1_epoch2.pt
│ ├── stage1_epoch3.pt
│ ├── stage1.pt ← final Stage 1 checkpoint
│ ├── stage1_log.csv
│ └── stage1_loss_curve.png
└── stage2/
├── stage2_epoch{1,2,3}.pt
├── stage2.pt ← final Stage 2 checkpoint
├── stage2_log.csv
└── stage2_loss_curve.png
```
---

## Reproducibility Notes

- All random seeds are fixed to `42` in `config.py` (`TrainConfig.seed`).
- The K-Means initialization uses `n_init=10` restarts; results may vary slightly across scikit-learn versions but router weights converge to the same qualitative structure.
- BF16 training is used throughout; no `GradScaler` is needed.
- The Dense-orig baseline is evaluated with the same `RoutedHFLM` wrapper as the MoE models (routing collection is a no-op for dense models), ensuring identical tokenization and batching across all four model evaluations.
