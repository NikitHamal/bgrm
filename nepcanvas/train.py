"""Training script for NepCanvas (GPU bf16/fp16 + EMA + cosine schedule + design metrics)."""
from __future__ import annotations

import argparse
import copy
import glob
import json
import math
import os
import signal
import time
from typing import Dict, List

import torch
from torch.utils.data import DataLoader

from nepmatte.checkpoint import safe_load_checkpoint

from .data import NepCanvasDataset
from .losses import compute_design_loss, evaluate_batch_metrics
from .model import build_model, count_parameters


class ModelEMA:
    def __init__(self, model: torch.nn.Module, decay: float = 0.995):
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)
        self.decay = decay

    @torch.no_grad()
    def update(self, model: torch.nn.Module):
        msd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(self.decay).add_(msd[k].detach(), alpha=1.0 - self.decay)
            else:
                v.copy_(msd[k])


@torch.no_grad()
def evaluate(model: torch.nn.Module, loader: DataLoader, device: torch.device) -> Dict[str, float]:
    model.eval()
    sums: Dict[str, float] = {}
    n = 0
    for batch in loader:
        b = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        preds = model(b["subject_rgba"], b["context_ids"], b["text_stats"])
        _, loss_m = compute_design_loss(preds, b)
        eval_m = evaluate_batch_metrics(preds, b)
        merged = {**loss_m, **eval_m}
        bs = int(b["boxes"].shape[0])
        for k, v in merged.items():
            sums[k] = sums.get(k, 0.0) + v * bs
        n += bs
    return {k: float(v / max(1, n)) for k, v in sums.items()}


def train(
    preset: str = "nepcanvas_s1",
    train_shards: List[str] | None = None,
    val_shards: List[str] | None = None,
    out_dir: str = "runs/nepcanvas_s1",
    epochs: int = 35,
    batch_size: int = 256,
    lr: float = 8e-4,
    weight_decay: float = 1e-2,
    workers: int = 6,
    online_train: int = 0,
    online_val: int = 0,
    device_str: str = "auto",
    teacher_ckpt: str = "",
    kd_weight: float = 0.45,
) -> Dict:
    os.makedirs(out_dir, exist_ok=True)
    device = torch.device(
        "cuda" if (device_str == "auto" and torch.cuda.is_available()) else ("cpu" if device_str == "auto" else device_str)
    )
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    train_ds = NepCanvasDataset(npz_paths=train_shards, online_len=online_train, seed=101)
    val_ds = NepCanvasDataset(npz_paths=val_shards, online_len=online_val, seed=99991)
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=workers,
        pin_memory=(device.type == "cuda"),
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=max(1, workers // 2),
        pin_memory=(device.type == "cuda"),
    )

    model = build_model(preset).to(device)
    ema = ModelEMA(model, decay=0.995)
    n_params = count_parameters(model)

    teacher = None
    if teacher_ckpt:
        t_ck = safe_load_checkpoint(
            teacher_ckpt,
            map_location="cpu",
            required_keys=("preset",),
            any_state_dict_keys=("ema", "model"),
        )
        if not isinstance(t_ck["preset"], str) or not t_ck["preset"]:
            raise ValueError(f"Checkpoint {teacher_ckpt!r} key 'preset' must be a non-empty string")
        teacher = build_model(t_ck["preset"]).to(device).eval()
        sd = t_ck["ema"] if t_ck.get("ema") is not None else t_ck["model"]
        teacher.load_state_dict(sd)
        for p in teacher.parameters():
            p.requires_grad_(False)
        print(f"[NepCanvas] loaded teacher={t_ck['preset']} ({count_parameters(teacher)/1e6:.2f}M) kd_weight={kd_weight}", flush=True)

    print(
        f"[NepCanvas] preset={preset} params={n_params/1e6:.2f}M device={device} "
        f"amp={amp_dtype if use_amp else 'off'} bs={batch_size} train={len(train_ds)} val={len(val_ds)}",
        flush=True,
    )

    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=weight_decay)
    total_steps = max(1, epochs * len(train_loader))
    warmup_steps = min(600, max(100, total_steps // 10))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        prog = (step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    stop_flag = {"stop": False}

    def _on_sigterm(signum, frame):
        stop_flag["stop"] = True

    signal.signal(signal.SIGTERM, _on_sigterm)

    best_loss = float("inf")
    best_metrics: Dict[str, float] = {}
    history: List[Dict] = []
    step = 0
    t0 = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        ep_loss = 0.0
        ep_n = 0
        for batch in train_loader:
            b = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            opt.zero_grad(set_to_none=True)
            t_preds = None
            if teacher is not None:
                with torch.no_grad(), torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    t_preds = teacher(b["subject_rgba"], b["context_ids"], b["text_stats"])
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                preds = model(b["subject_rgba"], b["context_ids"], b["text_stats"])
            loss, _ = compute_design_loss(preds, b, teacher_preds=t_preds, kd_weight=kd_weight)
            if not torch.isfinite(loss):
                opt.zero_grad(set_to_none=True)
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            ema.update(model)

            bs = int(b["boxes"].shape[0])
            ep_loss += float(loss.detach().item()) * bs
            ep_n += bs
            step += 1
            if stop_flag["stop"]:
                break

        val_m = evaluate(ema.ema, val_loader, device)
        row = {
            "epoch": epoch,
            "step": step,
            "train_loss": ep_loss / max(1, ep_n),
            "elapsed_s": round(time.time() - t0, 1),
            **{f"val_{k}": round(v, 5) for k, v in val_m.items()},
        }
        history.append(row)
        print(
            f"ep={epoch:02d}/{epochs} step={step:05d} train_loss={row['train_loss']:.4f} "
            f"val_loss={val_m['loss']:.4f} mIoU={val_m['miou']:.4f} pres={val_m['pres_acc']:.4f} "
            f"palMAE={val_m['pal_mae_255']:.2f} WCAG={val_m['wcag_aa_rate']*100:.1f}% ov={val_m['text_overlap']:.5f} "
            f"({row['elapsed_s']}s)",
            flush=True,
        )

        ckpt = {
            "preset": preset,
            "epoch": epoch,
            "step": step,
            "model": model.state_dict(),
            "ema": ema.ema.state_dict(),
            "metrics": val_m,
        }
        torch.save(ckpt, os.path.join(out_dir, "last.pt"))
        if val_m["loss"] < best_loss:
            best_loss = val_m["loss"]
            best_metrics = val_m
            torch.save(ckpt, os.path.join(out_dir, "best.pt"))

        if stop_flag["stop"]:
            print("[NepCanvas] SIGTERM received, saved checkpoint and exiting cleanly.", flush=True)
            break

    summary = {
        "preset": preset,
        "params": n_params,
        "best_metrics": best_metrics,
        "history": history,
    }
    with open(os.path.join(out_dir, "metrics.json"), "w") as f:
        json.dump(summary, f, indent=2)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="nepcanvas_s1")
    ap.add_argument("--train-glob", default="")
    ap.add_argument("--val-glob", default="")
    ap.add_argument("--online-train", type=int, default=0)
    ap.add_argument("--online-val", type=int, default=0)
    ap.add_argument("--out", default="runs/nepcanvas_s1")
    ap.add_argument("--epochs", type=int, default=35)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=8e-4)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--teacher-ckpt", default="")
    ap.add_argument("--kd-weight", type=float, default=0.45)
    a = ap.parse_args()

    tr = sorted(glob.glob(a.train_glob)) if a.train_glob else None
    va = sorted(glob.glob(a.val_glob)) if a.val_glob else None
    train(
        preset=a.preset,
        train_shards=tr,
        val_shards=va,
        out_dir=a.out,
        epochs=a.epochs,
        batch_size=a.batch_size,
        lr=a.lr,
        workers=a.workers,
        online_train=a.online_train,
        online_val=a.online_val,
        device_str=a.device,
        teacher_ckpt=a.teacher_ckpt,
        kd_weight=a.kd_weight,
    )


if __name__ == "__main__":
    main()
