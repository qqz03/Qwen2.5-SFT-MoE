# train_sft.py
import os, sys, argparse, csv, json, time
import torch
from torch.utils.data import DataLoader
from pathlib import Path
from transformers import (
    AutoTokenizer, AutoModelForCausalLM,
    get_cosine_schedule_with_warmup,
)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent))
from config     import Paths, MoEConfig, TrainConfig
from moe_qwen   import convert_to_moe, get_aux_loss, iter_moe, QwenMLPMoE
from local_data import (
    prepare_stage1_dataset, prepare_stage2_dataset,
    SFTCollator,   # Use the validated collator from local_data.
)


# ── Checkpoint I/O ──────────────────────────────────────────────────

def load_moe_from_ckpt(ckpt_path, model_dir, device="cuda"):
    pkg     = torch.load(ckpt_path, map_location="cpu")
    moe_cfg = pkg["moe_cfg"]
    tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token    = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id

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
    return model.to(device), tokenizer, moe_cfg


def save_ckpt(model, moe_cfg, out_dir, name):
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    torch.save(
        {"model_state": model.state_dict(), "moe_cfg": moe_cfg},
        Path(out_dir) / name,
    )
    print(f"  Saved → {out_dir}/{name}")


# ── Logger ──────────────────────────────────────────────────────────

class TrainLogger:
    def __init__(self, out_dir, stage):
        self.out_dir  = Path(out_dir)
        self.stage    = stage
        self.rows     = []
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self._f  = open(self.out_dir / f"stage{stage}_log.csv", "w", newline="")
        self._w  = csv.writer(self._f)
        self._w.writerow(["epoch", "step", "lm_loss", "aux_loss",
                          "total_loss", "elapsed_min"])
        self._t0 = time.time()

    def log(self, epoch, step, lm_loss, aux_loss, total_loss):
        elapsed = (time.time() - self._t0) / 60
        row = [epoch, step,
               f"{lm_loss:.4f}", f"{aux_loss:.5f}",
               f"{total_loss:.4f}", f"{elapsed:.2f}"]
        self._w.writerow(row)
        self._f.flush()
        self.rows.append((epoch, step, lm_loss, aux_loss, total_loss, elapsed))
        print(f"  epoch={epoch} step={step} lm={lm_loss:.4f} "
              f"aux={aux_loss:.5f} total={total_loss:.4f} "
              f"elapsed={elapsed:.1f}min")

    def close_and_plot(self):
        self._f.close()
        if not self.rows:
            return
        steps     = [r[1] for r in self.rows]
        lm_losses = [r[2] for r in self.rows]
        aux_losses = [r[3] for r in self.rows]

        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7))
        ax1.plot(steps, lm_losses, color="steelblue", linewidth=1.2)
        ax1.set_title(f"Stage {self.stage} — LM Loss")
        ax1.set_xlabel("Step"); ax1.set_ylabel("CE Loss"); ax1.grid(alpha=0.3)

        ax2.plot(steps, aux_losses, color="coral", linewidth=1.2)
        ax2.set_title(f"Stage {self.stage} — Aux (Load-Balance) Loss")
        ax2.set_xlabel("Step"); ax2.set_ylabel("Aux Loss"); ax2.grid(alpha=0.3)

        plt.tight_layout()
        plot_path = self.out_dir / f"stage{self.stage}_loss_curve.png"
        plt.savefig(plot_path, dpi=150); plt.close()
        print(f"  Loss curve → {plot_path}")

        summary = {
            "stage":          self.stage,
            "total_steps":    steps[-1],
            "final_lm_loss":  lm_losses[-1],
            "final_aux_loss": aux_losses[-1],
            "min_lm_loss":    min(lm_losses),
            "total_time_min": self.rows[-1][5],
        }
        with open(self.out_dir / f"stage{self.stage}_summary.json", "w") as f:
            json.dump(summary, f, indent=2)


# ── Main ─────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage",     type=int, required=True, choices=[1, 2])
    parser.add_argument("--init_ckpt", type=str, required=True)
    parser.add_argument("--out_dir",   type=str, required=True)
    args = parser.parse_args()

    paths  = Paths()
    cfg    = TrainConfig()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"\n{'='*55}")
    print(f"  Stage {args.stage} SFT | device={device} | BF16={cfg.bf16}")
    print(f"  batch={cfg.train_batch_size} × accum={cfg.grad_accum} "
          f"= eff_batch={cfg.train_batch_size * cfg.grad_accum}")
    print(f"{'='*55}\n")

    model, tokenizer, moe_cfg = load_moe_from_ckpt(
        args.init_ckpt, paths.model_dir, device
    )
    model.config.use_cache = False

    # ── Dataset ────────────────────────────────────────────────────
    if args.stage == 1:
        ds     = prepare_stage1_dataset(
            paths.data_root, tokenizer, cfg.max_length,
            lima_max     = cfg.stage1_lima_max,
            slimorca_max = cfg.stage1_slimorca_max,
            seed         = cfg.seed,
        )
        epochs = cfg.epochs_stage1
    else:
        ds     = prepare_stage2_dataset(
            paths.data_root, tokenizer, cfg.max_length,
            metamath_max    = cfg.stage2_metamath_max,
            stage1_mix_ratio = cfg.stage2_mix_stage1_ratio,
            seed            = cfg.seed,
        )
        epochs = cfg.epochs_stage2

    ds.set_format(type="python")

    # Use SFTCollator so padding uses tokenizer.pad_token_id (151645) rather
    # than a hard-coded zero.
    loader = DataLoader(
        ds,
        batch_size  = cfg.train_batch_size,
        shuffle     = True,
        collate_fn  = SFTCollator(tokenizer),
        num_workers = 4,
        pin_memory  = True,
    )
    print(f"[Stage {args.stage}] total={len(ds)}, "
          f"steps/epoch={len(loader)}, epochs={epochs}\n")

    # ── Optimizer & Scheduler ───────────────────────────────────────
    optimizer    = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr           = cfg.lr,
        weight_decay = cfg.weight_decay,
    )
    total_steps  = len(loader) * epochs // cfg.grad_accum
    warmup_steps = max(1, int(total_steps * cfg.warmup_ratio))
    scheduler    = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps   = warmup_steps,
        num_training_steps = total_steps,
    )
    # BF16 does not require GradScaler because it is not prone to underflow.
    logger = TrainLogger(args.out_dir, args.stage)

    # ── Training Loop ────────────────────────────────────────────────
    model.train()
    global_step  = 0
    optimizer.zero_grad()

    for epoch in range(1, epochs + 1):
        for local_step, batch in enumerate(loader, 1):
            batch = {k: v.to(device) for k, v in batch.items()}

            with torch.amp.autocast("cuda", dtype=torch.bfloat16,
                                    enabled=cfg.bf16):
                out      = model(**batch)
                lm_loss  = out.loss
                aux_loss = get_aux_loss(model)
                loss     = lm_loss + aux_loss

            (loss / cfg.grad_accum).backward()

            # Global batch indexing avoids alignment artifacts at epoch
            # boundaries.
            global_batch = (epoch - 1) * len(loader) + local_step
            if global_batch % cfg.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                global_step += 1

                if global_step % 20 == 0:
                    logger.log(
                        epoch, global_step,
                        lm_loss.item(),
                        aux_loss.item() if isinstance(aux_loss, torch.Tensor)
                                        else float(aux_loss),
                        loss.item(),
                    )

        # Drop residual gradients at the end of each epoch to avoid
        # cross-epoch contamination.
        optimizer.zero_grad()

        save_ckpt(model, moe_cfg, args.out_dir,
                  f"stage{args.stage}_epoch{epoch}.pt")

    save_ckpt(model, moe_cfg, args.out_dir, f"stage{args.stage}.pt")
    logger.close_and_plot()
    print(f"\n[done] Stage {args.stage} complete -> {args.out_dir}\n")


if __name__ == "__main__":
    main()
