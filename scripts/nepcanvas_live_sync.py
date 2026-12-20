#!/usr/bin/env python3
"""Sidecar daemon on Molab:
1. Parses /tmp/nepcanvas_v3.log + nvidia-smi to build live/nepcanvas_status.json
2. Renders 4 live predicted poster SVGs from the newest checkpoint (CPU-only)
3. Frequently backs up checkpoints, exports, and val dataset to ModelScope (nikithamal/nepcanvas-private)
4. Publishes live/nepcanvas_status.json + live/nepcanvas_sample_*.svg to GitHub Pages (main)
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch

from nepcanvas.model import build_model
from nepcanvas.rectifier import rectify_design
from nepcanvas.render import render_svg
from nepcanvas.schema import (
    FORMATS,
    OCCASIONS,
    PALETTE_HARMONIES,
    SCRIPT_MODES,
    STYLE_MOODS,
    SUBJECT_MODES,
    TEXT_DENSITIES,
    encode_text_stats,
)

SHOWCASE_PROMPTS = [
    {
        "id": "dashain_m3",
        "label": "Dashain · Material 3 Expressive",
        "occasion": "dashain",
        "fmt": "ig_post_4x5",
        "mood": "m3_expressive",
        "script": "devanagari",
        "subject_mode": "none",
        "density": "balanced",
        "harmony": "m3_tonal_expressive",
        "variation": 0,
        "headline": "विजया दशमी २०८३",
        "subheadline": "सुख, शान्ति र समृद्धिको हार्दिक शुभकामना",
        "kicker": "दशैँ विशेष",
        "cta": "नेपाल परिवार",
    },
    {
        "id": "editorial_anthropic",
        "label": "Editorial Quote · Anthropic Warmth",
        "occasion": "editorial_quote",
        "fmt": "ig_post_4x5",
        "mood": "anthropic_editorial",
        "script": "bilingual",
        "subject_mode": "none",
        "density": "balanced",
        "harmony": "warm_editorial",
        "variation": 1,
        "headline": "सिर्जनात्मकता नै भविष्य हो",
        "subheadline": "Good design is honest — calm space, strong hierarchy.",
        "kicker": "DESIGN NOTE",
        "cta": "STUDIO NEPAL",
    },
    {
        "id": "tihar_luxury",
        "label": "Tihar · Festive Luxury",
        "occasion": "tihar",
        "fmt": "ig_square_1x1",
        "mood": "festive_luxury",
        "script": "devanagari",
        "subject_mode": "none",
        "density": "balanced",
        "harmony": "dark_luxury",
        "variation": 2,
        "headline": "शुभ दीपावली २०८३",
        "subheadline": "उज्यालो, खुसी र समृद्धिको मंगलमय शुभकामना",
        "kicker": "शुभ तिहार",
        "cta": "२०८३ साल",
    },
    {
        "id": "yt_thumb",
        "label": "YouTube Thumbnail · Kinetic Pop",
        "occasion": "youtube_thumb",
        "fmt": "yt_thumb_16x9",
        "mood": "kinetic_pop",
        "script": "bilingual",
        "subject_mode": "none",
        "density": "punchy_short",
        "harmony": "m3_tonal_expressive",
        "variation": 3,
        "headline": "नेपालको सानो AI!",
        "subheadline": "Runs offline in your browser",
        "kicker": "NEW TECH",
        "cta": "WATCH NOW",
    },
]

EP_RE = re.compile(
    r"ep=(\d+)/(\d+)\s+step=(\d+)\s+train_loss=([\d.]+)\s+val_loss=([\d.]+)\s+"
    r"mIoU=([\d.]+)\s+pres=([\d.]+)\s+palMAE=([\d.]+)\s+WCAG=([\d.]+)%\s+ov=([\d.]+)\s+\(([\d.]+)s\)"
)


def query_gpu() -> Dict[str, Any]:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,utilization.gpu,memory.used,memory.total,power.draw,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
        ).strip()
        parts = [p.strip() for p in out.split(",")]
        return {
            "name": parts[0],
            "util_pct": int(float(parts[1])),
            "mem_used_gb": round(float(parts[2]) / 1024.0, 1),
            "mem_total_gb": round(float(parts[3]) / 1024.0, 1),
            "power_w": int(float(parts[4])),
            "temp_c": int(float(parts[5])),
        }
    except Exception:
        return {}


def parse_log(log_path: str) -> Dict[str, Any]:
    stages = [
        {"id": "nepcanvas_teacher", "title": "Master Designer (Teacher)", "subtitle": "118M params · learns layout, color & typography", "target_epochs": 25, "epochs_done": 0, "status": "queued", "history": []},
        {"id": "nepcanvas_s1", "title": "Fast S1 (Phone & Browser)", "subtitle": "~13 MB ONNX · distilled for instant mobile design", "target_epochs": 30, "epochs_done": 0, "status": "queued", "history": []},
        {"id": "nepcanvas_l1", "title": "Studio L1 (Desktop Pro)", "subtitle": "~38 MB ONNX · high-craft distilled studio model", "target_epochs": 30, "epochs_done": 0, "status": "queued", "history": []},
    ]
    stage_idx = -1
    all_done = False
    tail_lines: List[str] = []

    if os.path.exists(log_path):
        lines = Path(log_path).read_text(errors="replace").splitlines()
        tail_lines = lines[-18:]
        for line in lines:
            if "STAGE 2:" in line:
                stage_idx = 0
                stages[0]["status"] = "training"
            elif "STAGE 3:" in line:
                if stages[0]["status"] == "training":
                    stages[0]["status"] = "done"
                stage_idx = 1
                stages[1]["status"] = "training"
            elif "STAGE 4:" in line:
                if stages[1]["status"] == "training":
                    stages[1]["status"] = "done"
                stage_idx = 2
                stages[2]["status"] = "training"
            elif "STAGE 5:" in line or "ALL NEPCANVAS" in line:
                for st in stages:
                    if st["status"] == "training":
                        st["status"] = "done"
                if "ALL NEPCANVAS" in line:
                    all_done = True
            m = EP_RE.search(line)
            if m and 0 <= stage_idx < len(stages):
                st = stages[stage_idx]
                ep = int(m.group(1))
                ep_tot = int(m.group(2))
                st["target_epochs"] = ep_tot
                st["epochs_done"] = ep
                st["history"].append({
                    "epoch": ep,
                    "train_loss": float(m.group(4)),
                    "val_loss": float(m.group(5)),
                    "miou": float(m.group(6)),
                    "pres": float(m.group(7)),
                    "pal_mae": float(m.group(8)),
                    "wcag_pct": float(m.group(9)),
                    "overlap": float(m.group(10)),
                    "elapsed_s": float(m.group(11)),
                })

    # Compute per-stage ETA and overall progress
    est_sec_per_ep = [48.0, 22.0, 28.0]
    total_units = sum(s["target_epochs"] * w for s, w in zip(stages, [1.8, 0.9, 1.1]))
    done_units = 0.0
    total_eta_s = 0.0

    for i, (st, w) in enumerate(zip(stages, [1.8, 0.9, 1.1])):
        hist = st["history"]
        sec_per_ep = est_sec_per_ep[i]
        if len(hist) >= 1 and hist[-1]["epoch"] > 0:
            sec_per_ep = max(8.0, hist[-1]["elapsed_s"] / hist[-1]["epoch"])
        rem_ep = max(0, st["target_epochs"] - st["epochs_done"])
        if st["status"] == "done":
            done_units += st["target_epochs"] * w
            st["eta_min"] = 0.0
            st["progress"] = 1.0
        else:
            done_units += st["epochs_done"] * w
            st["eta_min"] = round((rem_ep * sec_per_ep) / 60.0, 1)
            st["progress"] = round(st["epochs_done"] / max(1, st["target_epochs"]), 4)
            total_eta_s += rem_ep * sec_per_ep
        st["latest"] = hist[-1] if hist else None

    overall_progress = 1.0 if all_done else round(min(0.99, done_units / max(1.0, total_units)), 4)
    if all_done:
        plain_status = "All models trained, exported, and backed up to ModelScope!"
        total_eta_s = 0.0
    elif stage_idx == 0:
        plain_status = f"Teaching the Master Designer (epoch {stages[0]['epochs_done']}/{stages[0]['target_epochs']})"
    elif stage_idx == 1:
        plain_status = f"Distilling Fast S1 for phones & browsers (epoch {stages[1]['epochs_done']}/{stages[1]['target_epochs']})"
    elif stage_idx == 2:
        plain_status = f"Distilling Studio L1 for desktop quality (epoch {stages[2]['epochs_done']}/{stages[2]['target_epochs']})"
    else:
        plain_status = "Preparing 120,000 Nepali design training examples..."

    return {
        "stages": stages,
        "active_stage_idx": stage_idx,
        "all_done": all_done,
        "overall_progress": overall_progress,
        "eta_min": round(total_eta_s / 60.0, 1),
        "plain_status": plain_status,
        "log_tail": tail_lines,
    }


def render_live_samples(runs_dir: str, out_dir: Path) -> Optional[Dict[str, Any]]:
    candidates = [
        ("Studio L1", Path(runs_dir) / "nepcanvas_l1" / "best.pt"),
        ("Fast S1", Path(runs_dir) / "nepcanvas_s1" / "best.pt"),
        ("Master Teacher", Path(runs_dir) / "nepcanvas_teacher" / "best.pt"),
    ]
    chosen_label, ckpt_path = None, None
    for label, p in candidates:
        if p.exists() and p.stat().st_size > 100_000:
            chosen_label, ckpt_path = label, p
            break
    if ckpt_path is None:
        return None

    ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    model = build_model(ck["preset"]).eval()
    model.load_state_dict(ck.get("ema", ck["model"]))

    samples_meta = []
    with torch.no_grad():
        for sp in SHOWCASE_PROMPTS:
            subj = torch.zeros((1, 4, 128, 128), dtype=torch.float32)
            ctx = torch.tensor([[
                OCCASIONS.index(sp["occasion"]),
                FORMATS.index(sp["fmt"]),
                STYLE_MOODS.index(sp["mood"]),
                SCRIPT_MODES.index(sp["script"]),
                SUBJECT_MODES.index(sp["subject_mode"]),
                TEXT_DENSITIES.index(sp["density"]),
                PALETTE_HARMONIES.index(sp["harmony"]),
                sp["variation"],
            ]], dtype=torch.long)
            tstats = torch.tensor([encode_text_stats(sp["headline"], sp["subheadline"], sp["kicker"], sp["cta"])], dtype=torch.float32)
            boxes, pres, props, pal, gs = model(subj, ctx, tstats)
            rect = rectify_design(
                boxes[0].numpy(), pres[0].numpy(), props[0].numpy(), pal[0].numpy(), gs[0].numpy(),
                fmt=sp["fmt"], text_stats=tstats[0].numpy(),
            )
            svg = render_svg(
                rect, fmt=sp["fmt"], headline=sp["headline"], subheadline=sp["subheadline"],
                kicker=sp["kicker"], cta=sp["cta"], date_meta="२०८३",
            )
            fname = f"nepcanvas_sample_{sp['id']}.svg"
            (out_dir / fname).write_text(svg, encoding="utf-8")
            samples_meta.append({"id": sp["id"], "label": sp["label"], "file": fname})

    return {
        "source_model": chosen_label,
        "source_epoch": int(ck.get("epoch", 0)),
        "files": samples_meta,
    }


def backup_to_modelscope(runs_dir: str, exports_dir: str, data_dir: str, repo_id: str, backed_up_val: bool) -> Dict[str, Any]:
    token = os.environ.get("MODELSCOPE_TOKEN", "")
    if not token and os.path.exists("/tmp/ms_token"):
        token = Path("/tmp/ms_token").read_text().strip()
    if not token:
        return {"ok": False, "note": "missing token"}

    from modelscope.hub.api import HubApi
    api = HubApi()
    api.login(token)
    uploaded = []

    for sub in ("nepcanvas_teacher", "nepcanvas_s1", "nepcanvas_l1"):
        p = Path(runs_dir) / sub
        if (p / "best.pt").exists():
            api.upload_file(
                path_or_fileobj=str(p / "best.pt"),
                path_in_repo=f"checkpoints/{sub}/best.pt",
                repo_id=repo_id,
                repo_type="model",
                commit_message=f"Periodic backup {sub} best.pt",
            )
            uploaded.append(f"{sub}/best.pt")
        if (p / "metrics.json").exists():
            api.upload_file(
                path_or_fileobj=str(p / "metrics.json"),
                path_in_repo=f"checkpoints/{sub}/metrics.json",
                repo_id=repo_id,
                repo_type="model",
                commit_message=f"Backup {sub} metrics.json",
            )

    exp = Path(exports_dir)
    if exp.exists():
        for f in sorted(exp.glob("*")):
            if f.is_file() and f.stat().st_size > 0:
                api.upload_file(
                    path_or_fileobj=str(f),
                    path_in_repo=f"onnx_v3/{f.name}",
                    repo_id=repo_id,
                    repo_type="model",
                    commit_message=f"Backup export {f.name}",
                )
                uploaded.append(f"onnx_v3/{f.name}")

    val_file = Path(data_dir) / "val_00.npz"
    if not backed_up_val and val_file.exists():
        api.upload_file(
            path_or_fileobj=str(val_file),
            path_in_repo="datasets/v3/val_00.npz",
            repo_id=repo_id,
            repo_type="model",
            commit_message="Backup NepCanvas v3 validation dataset shard (6k samples)",
        )
        uploaded.append("datasets/v3/val_00.npz")

    return {"ok": True, "ts": int(time.time()), "uploaded": uploaded, "backed_up_val": backed_up_val or val_file.exists()}


def push_live_to_github(repo_dir: str, live_files_dir: Path) -> bool:
    if not os.path.isdir(os.path.join(repo_dir, ".git")):
        return False
    dst1 = Path(repo_dir) / "live"
    dst2 = Path(repo_dir) / "apps" / "web" / "live"
    dst1.mkdir(parents=True, exist_ok=True)
    dst2.mkdir(parents=True, exist_ok=True)
    for f in live_files_dir.glob("*"):
        if f.is_file():
            shutil.copy2(f, dst1 / f.name)
            shutil.copy2(f, dst2 / f.name)

    def _run(cmd):
        return subprocess.run(cmd, cwd=repo_dir, capture_output=True, text=True, timeout=45)

    _run(["git", "pull", "--rebase", "origin", "main"])
    _run(["git", "add", "live/nepcanvas_status.json", "live/nepcanvas_sample_*.svg", "apps/web/live/"])
    st = _run(["git", "status", "--porcelain"])
    if not st.stdout.strip():
        return True
    _run(["git", "commit", "-m", "chore(live): update NepCanvas training status & poster previews"])
    p = _run(["git", "push", "origin", "main"])
    return p.returncode == 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", default="/tmp/nepcanvas_v3.log")
    ap.add_argument("--runs", default="/tmp/nepcanvas_runs")
    ap.add_argument("--exports", default="/tmp/nepcanvas_exports")
    ap.add_argument("--data", default="/tmp/nepcanvas_data")
    ap.add_argument("--out", default="/tmp/nepcanvas_live")
    ap.add_argument("--git-repo", default="/tmp/bgrm_live_repo")
    ap.add_argument("--ms-repo", default="nikithamal/nepcanvas-private")
    ap.add_argument("--interval", type=int, default=75)
    ap.add_argument("--backup-every", type=int, default=240)
    ap.add_argument("--once", action="store_true")
    a = ap.parse_args()

    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    last_backup_ts = 0.0
    backed_up_val = False
    last_backup_info: Dict[str, Any] = {"ok": False, "ts": 0, "uploaded": []}

    while True:
        parsed = parse_log(a.log)
        gpu = query_gpu()
        sample_info = None
        try:
            sample_info = render_live_samples(a.runs, out_dir)
        except Exception as e:
            print(f"[live_sync] sample render error: {e}", flush=True)

        now = time.time()
        if (now - last_backup_ts >= a.backup_every) or parsed["all_done"]:
            try:
                res = backup_to_modelscope(a.runs, a.exports, a.data, a.ms_repo, backed_up_val)
                if res.get("ok"):
                    last_backup_ts = now
                    backed_up_val = bool(res.get("backed_up_val", backed_up_val))
                    last_backup_info = {
                        "ok": True,
                        "ts": res["ts"],
                        "repo": a.ms_repo,
                        "count": len(res["uploaded"]),
                        "items": res["uploaded"],
                    }
                    print(f"[live_sync] ModelScope backup OK: {res['uploaded']}", flush=True)
            except Exception as e:
                print(f"[live_sync] ModelScope backup error: {e}", flush=True)

        payload = {
            "ts": int(now),
            "gpu": gpu,
            "plain_status": parsed["plain_status"],
            "overall_progress": parsed["overall_progress"],
            "eta_min": parsed["eta_min"],
            "all_done": parsed["all_done"],
            "stages": parsed["stages"],
            "samples": sample_info,
            "modelscope_backup": last_backup_info,
            "log_tail": parsed["log_tail"],
        }
        (out_dir / "nepcanvas_status.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

        try:
            pushed = push_live_to_github(a.git_repo, out_dir)
            print(f"[live_sync] ts={int(now)} prog={parsed['overall_progress']*100:.1f}% eta={parsed['eta_min']}m pushed={pushed}", flush=True)
        except Exception as e:
            print(f"[live_sync] git push error: {e}", flush=True)

        if a.once or parsed["all_done"]:
            break
        time.sleep(a.interval)


if __name__ == "__main__":
    main()
