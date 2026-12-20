"""NepMatte trainer: single-GPU, all-GPU augmentation, *wall-clock-budgeted* schedule.

The LR schedule, the hi-res stage switch and the end of training are functions of elapsed wall-clock time, not
of step count, so a run always finishes inside the GPU session no matter what the real throughput turns out
to be. Checkpoints are atomic + resumable (SIGTERM-safe), EMA weights are what gets evaluated/exported.

  python -m nepmatte.train --preset nepmatte_s1 --out runs/s1 --minutes 330 --batch 128
"""
from __future__ import annotations

from collections.abc import Mapping
import argparse
import copy
import json
import math
import os
import signal
import threading
import time
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn.functional as F

from .checkpoint import safe_load_checkpoint
from .data.gpu_aug import AugConfig, GPUCompositor
from .data.store import RGBAStore, batch_loader, load_bank
from .losses import matting_loss
from .metrics import matting_metrics
from .models import load_checkpoint
from .models.nepmatte import PRESETS, NepMatte, NepMatteConfig, count_params

STOP = {"flag": False}


def _sig(*_):
    STOP["flag"] = True


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="nepmatte_s1")
    ap.add_argument("--out", required=True)
    ap.add_argument("--data", default="/tmp/data/stores", help="dir with train/val/ood stores + bg_*.npy")
    ap.add_argument("--minutes", type=float, default=60)
    ap.add_argument("--batch", type=int, default=96)
    ap.add_argument("--res", default="512x384", help="stage-A train res HxW")
    ap.add_argument("--hi-res", default="768x576")
    ap.add_argument("--hi-frac", type=float, default=0.15, help="fraction of the time budget spent at hi-res (0=off)")
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--enc-lr-mult", type=float, default=0.35, help="encoder LR multiplier (pretrained)")
    ap.add_argument("--wd", type=float, default=0.02)
    ap.add_argument("--warmup-min", type=float, default=4.0)
    ap.add_argument("--ema", type=float, default=0.9995)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--teacher", help="checkpoint of a (frozen) teacher for distillation")
    ap.add_argument("--teacher2", help="optional 2nd frozen teacher for dual-teacher ensemble KD")
    ap.add_argument("--teacher2-weight", type=float, default=0.40, help="blend weight for teacher2 (0..1)")
    ap.add_argument("--kd", type=float, default=0.5)
    ap.add_argument("--init", help="init weights from checkpoint (fine-tune / KD student warm start)")
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--eval-every-min", type=float, default=20)
    ap.add_argument("--ckpt-every-min", type=float, default=10)
    ap.add_argument("--eval-n", type=int, default=480)
    ap.add_argument("--max-steps", type=int, default=0, help="smoke tests")
    ap.add_argument("--hf-repo", help="optional HF model repo to upload checkpoints to (token: /tmp/hf_token)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--p-distract", type=float, default=0.22)
    ap.add_argument("--no-export", action="store_true")
    ap.add_argument("--hard-mult", type=float, default=1.0, help="scale hard-case aug probabilities (lowcon/motion/lowlight/lowres); polish phases use >1")
    ap.add_argument("--lowcon-dark", type=float, default=0.4, help="share of low-contrast samples with a dark wall")
    return ap.parse_args()


def hw(s: str):
    return tuple(int(x) for x in s.split("x"))


class Ema:
    def __init__(self, model, decay):
        self.m = copy.deepcopy(model).eval()
        for p in self.m.parameters():
            p.requires_grad_(False)
        self.decay = decay

    @torch.no_grad()
    def update(self, model, step):
        d = min(self.decay, (1 + step) / (10 + step))
        ep, mp = list(self.m.parameters()), list(model.parameters())
        torch._foreach_lerp_(ep, mp, 1 - d)
        for eb, mb in zip(self.m.buffers(), model.buffers()):
            eb.copy_(mb)


def atomic_save(obj, path):
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def upload_async(repo: Optional[str], paths, prefix: str = ""):
    if not repo:
        return

    def run():
        try:
            from huggingface_hub import HfApi

            tok = open("/tmp/hf_token").read().strip()
            api = HfApi(token=tok)
            api.create_repo(repo, repo_type="model", private=False, exist_ok=True)
            for p in paths:
                rel = f"{prefix}/{os.path.basename(p)}" if prefix else os.path.basename(p)
                api.upload_file(path_or_fileobj=p, path_in_repo=rel, repo_id=repo, repo_type="model")
        except Exception as e:  # never kill training because of the network
            print("[upload] failed:", e, flush=True)

    threading.Thread(target=run, daemon=True).start()


@torch.no_grad()
def evaluate(model, data_dir, bank_val, res, n, device, tag_real=("val", "ood")) -> Dict[str, float]:
    model.eval()
    res_out: Dict[str, float] = {}
    comp = GPUCompositor(bank_val, res, AugConfig(), seed=1234)
    for name in tag_real:
        prefix = os.path.join(data_dir, name)
        if not os.path.exists(prefix + ".json"):
            continue
        store = RGBAStore(prefix)
        rows: Dict[str, list] = {}
        modes = ("comp", "real") if name == "val" else ("real",)
        for mode in modes:
            rows = {}
            for s in range(0, min(store.n, n), 32):
                idx = np.arange(s, min(s + 32, store.n, n))
                rgba = torch.from_numpy(store.gather(idx)).to(device)
                if mode == "comp":
                    bgi = torch.from_numpy((idx * 7919) % bank_val.shape[0]).to(device)
                    d = comp(rgba, train=False, bg_index=bgi)
                    img, alpha = d["img"], d["alpha"]
                else:
                    x = rgba.permute(0, 3, 1, 2).float() / 255.0
                    if tuple(x.shape[-2:]) != tuple(res):
                        x = F.interpolate(x, size=res, mode="bilinear", align_corners=False)
                    img, alpha = x[:, :3], x[:, 3:]
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    pred = model(img * 255.0)
                m = matting_metrics(pred, alpha)
                for k, v in m.items():
                    rows.setdefault(k, []).extend(v.tolist())
            for k, v in rows.items():
                res_out[f"{name}_{mode}/{k}"] = float(np.mean(v))
    model.train()
    return res_out


def main():
    a = parse()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(a.seed)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    os.makedirs(a.out, exist_ok=True)
    signal.signal(signal.SIGTERM, _sig)
    signal.signal(signal.SIGINT, _sig)

    cfg = PRESETS[a.preset]
    if a.no_pretrained:
        cfg = NepMatteConfig.from_dict({**cfg.to_dict(), "pretrained": False})
    model = NepMatte(cfg).to(device)
    if a.init:
        sd = load_checkpoint(a.init, map_location="cpu")[1]
        print("init:", model.load_state_dict(sd, strict=False))
    model = model.to(memory_format=torch.channels_last).train()
    print(f"{cfg.name}: {count_params(model):.2f}M params, device={device}", flush=True)
    teacher = None
    if a.teacher:
        teacher = load_checkpoint(a.teacher, map_location="cpu", build_model=True)[0].to(device).eval().to(memory_format=torch.channels_last)
        for p in teacher.parameters():
            p.requires_grad_(False)
    teacher2 = None
    if a.teacher2:
        teacher2 = load_checkpoint(a.teacher2, map_location="cpu", build_model=True)[0].to(device).eval().to(memory_format=torch.channels_last)
        for p in teacher2.parameters():
            p.requires_grad_(False)

    enc_params = [p for n, p in model.named_parameters() if n.startswith("encoder.")]
    dec_params = [p for n, p in model.named_parameters() if not n.startswith("encoder.")]
    opt = torch.optim.AdamW(
        [{"params": enc_params, "lr": a.lr * a.enc_lr_mult, "base": a.lr * a.enc_lr_mult},
         {"params": dec_params, "lr": a.lr, "base": a.lr}],
        weight_decay=a.wd, betas=(0.9, 0.99),
    )
    ema = Ema(model, a.ema)
    fmodel = torch.compile(model) if a.compile else model

    bank_tr = load_bank(os.path.join(a.data, "bg_train.npy"), device)
    bank_va = load_bank(os.path.join(a.data, "bg_val.npy"), device)
    _d = AugConfig()
    hm = a.hard_mult
    aug = AugConfig(p_distract=a.p_distract, p_lowcon=min(0.5, _d.p_lowcon * hm), p_motion=min(0.4, _d.p_motion * hm),
                    p_lowlight=min(0.4, _d.p_lowlight * hm), p_lowres=min(0.5, _d.p_lowres * hm), p_lowcon_dark=a.lowcon_dark)

    budget, step, elapsed0, stage = a.minutes * 60.0, 0, 0.0, "A"
    ck = os.path.join(a.out, "last.pt")
    if os.path.exists(ck):
        s = safe_load_checkpoint(
            ck,
            map_location="cpu",
            required_keys=("cfg", "opt", "step", "elapsed"),
            state_dict_keys=("raw", "ema"),
        )
        if not isinstance(s["opt"], Mapping):
            raise ValueError(f"Checkpoint {ck!r} key 'opt' must be a mapping")
        if not isinstance(s["step"], int) or isinstance(s["step"], bool):
            raise ValueError(f"Checkpoint {ck!r} key 'step' must be an int")
        if not isinstance(s["elapsed"], (int, float)) or isinstance(s["elapsed"], bool):
            raise ValueError(f"Checkpoint {ck!r} key 'elapsed' must be a number")
        model.load_state_dict(s["raw"])
        ema.m.load_state_dict(s["ema"])
        opt.load_state_dict(s["opt"])
        step, elapsed0 = s["step"], float(s["elapsed"])
        print(f"RESUMED at step {step}, elapsed {elapsed0/60:.1f} min", flush=True)

    def make_stage(name):
        if name == "A":
            res, batch, prefix = hw(a.res), a.batch, os.path.join(a.data, "train")
        else:
            res = hw(a.hi_res)
            batch = max(8, int(a.batch * (hw(a.res)[0] * hw(a.res)[1]) / (res[0] * res[1])))
            prefix = os.path.join(a.data, "train_hi")
        loader = iter(batch_loader(prefix, batch, workers=a.workers, seed=a.seed + (7 if name == "B" else 0)))
        return res, batch, loader, GPUCompositor(bank_tr, res, aug, seed=a.seed + step)

    use_hi = a.hi_frac > 0 and os.path.exists(os.path.join(a.data, "train_hi.json"))
    stage = "B" if (use_hi and elapsed0 / budget > 1 - a.hi_frac) else "A"
    res, batch, loader, comp = make_stage(stage)
    log = open(os.path.join(a.out, "log.jsonl"), "a")
    t_start = time.time()
    last_ck = last_ev = time.time()
    run = {"imgs": 0, "t": time.time(), "loss": 0.0, "n": 0}
    print(f"stage {stage} res={res} batch={batch}", flush=True)

    def elapsed():
        return elapsed0 + (time.time() - t_start)

    def save(final=False):
        st = {"raw": model.state_dict(), "ema": ema.m.state_dict(), "opt": opt.state_dict(), "step": step,
              "elapsed": elapsed(), "cfg": cfg.to_dict()}
        atomic_save(st, ck)
        atomic_save({"cfg": cfg.to_dict(), "model": ema.m.state_dict(), "step": step}, os.path.join(a.out, "ema.pt"))
        upload_async(a.hf_repo, [os.path.join(a.out, "ema.pt")], prefix=f"checkpoints/{os.path.basename(os.path.normpath(a.out))}")

    while not STOP["flag"]:
        el = elapsed()
        prog = el / budget
        if prog >= 1.0 or (a.max_steps and step >= a.max_steps):
            break
        if use_hi and stage == "A" and prog > 1 - a.hi_frac:
            stage = "B"
            res, batch, loader, comp = make_stage("B")
            print(f"== switching to stage B res={res} batch={batch} at {el/60:.1f} min", flush=True)
        warm = min(1.0, el / (a.warmup_min * 60))
        cosf = 0.5 * (1 + math.cos(math.pi * min(prog, 1.0)))
        mult = warm * (0.02 + 0.98 * cosf)
        for g in opt.param_groups:
            g["lr"] = g["base"] * mult

        rgba, _ = next(loader)
        d = comp(rgba.to(device, non_blocking=True), train=True)
        img = (d["img"] * 255.0).contiguous(memory_format=torch.channels_last)
        t_alpha = None
        if teacher is not None:
            with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                t_alpha = teacher(img)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            out = fmodel(img, aux=True)
        loss, logs = matting_loss(out, d["alpha"], d["fg"], d["bg"], t_alpha, a.kd)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        if torch.isfinite(gn):
            opt.step()
        ema.update(model, step)
        step += 1
        run["imgs"] += batch
        run["n"] += 1
        run["loss"] += float(loss.detach()) if step % 10 == 0 else 0.0

        if step % 50 == 0:
            now = time.time()
            ips = run["imgs"] / (now - run["t"])
            rec = {"step": step, "min": round(el / 60, 2), "stage": stage, "lr": g["lr"], "img_s": round(ips, 1),
                   **{k: round(float(v), 5) for k, v in logs.items()}, "gn": round(float(gn), 3)}
            if device.type == "cuda":
                rec["mem_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 1)
            log.write(json.dumps(rec) + "\n")
            log.flush()
            print(json.dumps(rec), flush=True)
            run.update(imgs=0, t=now, n=0, loss=0.0)
        if time.time() - last_ev > a.eval_every_min * 60 and device.type == "cuda" or (a.max_steps and step == a.max_steps):
            m = evaluate(ema.m, a.data, bank_va, hw(a.res), a.eval_n, device)
            print("EVAL", json.dumps({"step": step, "min": round(el / 60, 1), **{k: round(v, 4) for k, v in m.items()}}), flush=True)
            log.write(json.dumps({"eval": m, "step": step}) + "\n")
            log.flush()
            last_ev = time.time()
        if time.time() - last_ck > a.ckpt_every_min * 60:
            save()
            last_ck = time.time()

    save(final=True)
    m = evaluate(ema.m, a.data, bank_va, hw(a.res), 100000, device)
    print("FINAL_EVAL", json.dumps({k: round(v, 4) for k, v in m.items()}), flush=True)
    json.dump({"step": step, "minutes": elapsed() / 60, "metrics": m, "params_m": count_params(model), "preset": a.preset},
              open(os.path.join(a.out, "final_metrics.json"), "w"), indent=2)
    upload_async(a.hf_repo, [os.path.join(a.out, "final_metrics.json"), os.path.join(a.out, "ema.pt")], prefix=f"checkpoints/{os.path.basename(os.path.normpath(a.out))}")
    if not a.no_export and not STOP["flag"]:
        from .export import export_all

        export_all(os.path.join(a.out, "ema.pt"), os.path.join(a.out, "onnx"), calib_store=os.path.join(a.data, "val"))
    print("TRAINING_DONE", flush=True)


if __name__ == "__main__":
    main()
