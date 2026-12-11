#!/usr/bin/env python3
"""Event-driven repo + GitHub Pages publisher for NepMatte v2 training.

Watches `/data/runs_v2/*/log.jsonl`. Whenever a new evaluation lands (every ~20 min) — and once immediately on startup —
it:
  1. Updates `docs/results/v2_live.json` and the `## E9` live table in `docs/EXPERIMENTS.md`, then commits & pushes `main`.
  2. Writes `/data/live_v2/status.json` (format consumed by `apps/web/live.html`) + renders CPU sample grids, and pushes
     `apps/web/*` + `live/*` (+ refreshed ONNX models every `--models-every-min`) to `gh-pages` so
     https://nikithamal.github.io/bgrm/ and https://nikithamal.github.io/bgrm/live.html stay continuously live.

Runs niced on CPU only (zero GPU contention, outbound-only, credentials read from /tmp/gitenv.sh).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
REMOTE = "https://github.com/NikitHamal/bgrm.git"
V1_OOD_REF = {"v2_pro": 18.03, "v2_l1": 18.03, "v2_s2": 15.94, "v2_s1": 19.95}
ENV = {**os.environ, "GIT_ASKPASS": "/tmp/gitenv.sh", "GIT_TERMINAL_PROMPT": "0"}


def sh(cmd, cwd=None, check=True):
    r = subprocess.run(cmd, cwd=cwd, env=ENV, capture_output=True, text=True)
    if check and r.returncode:
        raise RuntimeError(f"{' '.join(cmd)}\n{r.stdout}\n{r.stderr}")
    return r


def gpu_info() -> dict:
    try:
        q = "utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw,power.limit"
        out = subprocess.check_output(
            ["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader,nounits"], text=True, timeout=10
        )
        v = [float(x) for x in out.strip().splitlines()[0].split(",")]
        return dict(
            util=v[0],
            mem_used_gb=round(v[1] / 1024, 1),
            mem_total_gb=round(v[2] / 1024, 1),
            temp_c=v[3],
            power_w=v[4],
            power_cap_w=v[5],
        )
    except Exception:
        return {}


def collect_runs(runs_dir: str, budget_min: float = 255.0):
    out = []
    eval_sig = []
    for lp in sorted(glob.glob(os.path.join(runs_dir, "*", "log.jsonl"))):
        d = os.path.dirname(lp)
        name = os.path.basename(d)
        train_pts, evals = [], []
        try:
            for ln in open(lp, errors="replace"):
                ln = ln.strip()
                if not ln:
                    continue
                obj = json.loads(ln)
                if "eval" in obj:
                    ev = dict(obj["eval"])
                    ev["step"] = obj.get("step")
                    evals.append(ev)
                elif "step" in obj:
                    if "total" in obj and "loss" not in obj:
                        obj["loss"] = obj["total"]
                    train_pts.append(obj)
        except Exception:
            pass
        last = train_pts[-1] if train_pts else {}
        step_stride = max(1, len(train_pts) // 240)
        curve = [{k: t.get(k) for k in ("step", "min", "loss", "img_s", "lr")} for t in train_pts[::step_stride]]
        el = float(last.get("min") or 0.0)
        done = os.path.exists(os.path.join(d, "final_metrics.json"))
        prog = 1.0 if done else min(0.99, el / max(budget_min, 1.0))
        eta = 0.0 if done else max(0.0, budget_min - el)
        out.append(
            {
                "name": name,
                "status": "done" if done else ("training" if train_pts else "starting"),
                "last": last,
                "curve": curve,
                "eval": evals,
                "progress": round(prog, 4),
                "eta_min": round(eta, 1),
            }
        )
        eval_sig.append((name, len(evals), evals[-1]["step"] if evals else 0))
    return out, tuple(eval_sig)


def update_main_repo(runs_data: list, gpu: dict):
    """Commit & push docs/results/v2_live.json and live E9 table in docs/EXPERIMENTS.md to main."""
    sh(["git", "fetch", "origin", "main"], cwd=str(ROOT), check=False)
    sh(["git", "pull", "--rebase", "origin", "main"], cwd=str(ROOT), check=False)

    res_path = ROOT / "docs" / "results" / "v2_live.json"
    res_path.parent.mkdir(parents=True, exist_ok=True)
    compact = {
        "updated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "gpu": gpu,
        "runs": [
            {
                "name": r["name"],
                "status": r["status"],
                "step": r["last"].get("step"),
                "min": r["last"].get("min"),
                "total_loss": r["last"].get("total"),
                "l1": r["last"].get("l1"),
                "dice": r["last"].get("dice"),
                "img_s": r["last"].get("img_s"),
                "evals": [
                    {
                        k: round(v, 4) if isinstance(v, float) else v
                        for k, v in ev.items()
                        if k in ("step", "val_comp/mad", "val_comp/unk_mad", "val_real/mad", "ood_real/mad", "ood_real/unk_mad", "ood_real/iou")
                    }
                    for ev in r["eval"]
                ],
            }
            for r in runs_data
        ],
    }
    res_path.write_text(json.dumps(compact, indent=2) + "\n")

    # Update auto-generated E9 block in docs/EXPERIMENTS.md
    exp_path = ROOT / "docs" / "EXPERIMENTS.md"
    txt = exp_path.read_text()
    marker_start = "<!-- E9_LIVE_START -->"
    marker_end = "<!-- E9_LIVE_END -->"
    rows = []
    for r in runs_data:
        ev = r["eval"][-1] if r["eval"] else None
        if not ev:
            continue
        ood = ev.get("ood_real/mad", 0.0)
        ref = next((v for k, v in V1_OOD_REF.items() if k in r["name"]), None)
        delta = f"{(ood - ref) / ref * 100:+.1f}%" if ref else "—"
        rows.append(
            f"| `{r['name']}` | {ev.get('step', '—')} | {r['last'].get('min', '—')} m | "
            f"{ev.get('val_comp/mad', 0):.2f} | {ev.get('val_comp/unk_mad', 0):.1f} | "
            f"{ev.get('val_real/mad', 0):.2f} | **{ood:.2f}** ({delta} vs v1) | "
            f"{ev.get('ood_real/unk_mad', 0):.1f} | **{ev.get('ood_real/iou', 0):.4f}** |"
        )
    block = (
        f"{marker_start}\n"
        f"## E9 - NepMatte v2 Breakthrough (live auto-updated {compact['updated_utc']})\n"
        f"Architecture: `PyramidContext` (multi-scale ASPP + global pool) + boundary-aware full-res refinement head + "
        f"soft-BCE/Dice/boundary-weighted gradient losses + JPEG 4:2:0/dark-on-dark/edge-crop aug + merged **AISegment + P3M-10K** (44,292 train / 20,503 hi-res).\n\n"
        f"| run | eval step | elapsed | val_comp MAD | val_comp unk | val_real MAD | OOD MAD (vs v1) | OOD unk | OOD IoU |\n"
        f"|---|---|---|---|---|---|---|---|---|\n"
        + ("\n".join(rows) if rows else "| *(awaiting first eval)* | — | — | — | — | — | — | — | — |")
        + f"\n{marker_end}"
    )
    if marker_start in txt and marker_end in txt:
        pre = txt.split(marker_start)[0]
        post = txt.split(marker_end)[1]
        txt = pre + block + post
    else:
        txt = txt.rstrip() + "\n\n" + block + "\n"
    exp_path.write_text(txt)

    sh(["git", "config", "user.name", "NikitHamal"], cwd=str(ROOT), check=False)
    sh(["git", "config", "user.email", "nikithamal@users.noreply.github.com"], cwd=str(ROOT), check=False)
    sh(["git", "add", "docs/results/v2_live.json", "docs/EXPERIMENTS.md"], cwd=str(ROOT))
    diff = sh(["git", "diff", "--cached", "--quiet"], cwd=str(ROOT), check=False)
    if diff.returncode != 0:
        best_ood = min((r["eval"][-1].get("ood_real/mad", 999) for r in runs_data if r["eval"]), default=None)
        msg = f"v2 live eval sync (best OOD MAD {best_ood:.2f})" if best_ood is not None else "v2 live telemetry sync"
        sh(["git", "commit", "-m", msg], cwd=str(ROOT))
        sh(["git", "push", "origin", "main"], cwd=str(ROOT))
        print(f"[sync] pushed main: {msg}", flush=True)


def export_web_models(runs_dir: str, site_dir: str, cache_dir: str):
    """Export newest v2 EMA checkpoints (<90 MB) to ONNX for the live GitHub Pages web demo."""
    from nepmatte.export import export_all

    mdir = os.path.join(site_dir, "models")
    os.makedirs(mdir, exist_ok=True)
    # Prefer v2 presets; keep existing models manifest entries if not yet exported
    models = []
    for preset in ("v2_s1", "v2_s2", "v2_l1", "v2_pro"):
        chosen = None
        for ph in ("p2", "p1"):
            d = os.path.join(runs_dir, f"nepmatte_{preset}_{ph}")
            if os.path.exists(os.path.join(d, "ema.pt")):
                chosen = d
                break
        if not chosen:
            continue
        ck = os.path.join(chosen, "ema.pt")
        key = f"{os.path.basename(chosen)}_{int(os.path.getmtime(ck))}"
        tgt = os.path.join(cache_dir, key)
        if not os.path.exists(os.path.join(tgt, "done")):
            shutil.rmtree(tgt, ignore_errors=True)
            try:
                info = export_all(ck, tgt, None, None, int8=False)
            except Exception as e:
                print(f"[sync] export failed for {preset}: {e}", flush=True)
                continue
            Path(tgt, "done").write_text(json.dumps(info))
        info = json.loads(Path(tgt, "done").read_text())
        files, sizes = {}, {}
        for kind in ("fp32", "fp16"):
            src = glob.glob(os.path.join(tgt, f"*.{kind}.onnx"))
            if not src:
                continue
            mb = os.path.getsize(src[0]) / 2**20
            if mb > 90:  # GitHub 100 MB hard limit
                continue
            dst = os.path.join(mdir, os.path.basename(src[0]))
            if not os.path.exists(dst) or os.path.getsize(dst) != os.path.getsize(src[0]):
                shutil.copy(src[0], dst)
            files[kind], sizes[kind] = os.path.basename(src[0]), round(mb, 1)
        if files:
            models.append(
                {
                    "id": preset,
                    "files": files,
                    "sizes": sizes,
                    "mb": max(sizes.values()),
                    "hw": info["hw"],
                    "status": "training",
                    "exported": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                }
            )
    if models:
        Path(mdir, "manifest.json").write_text(
            json.dumps({"updated": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "models": models}, indent=1)
        )


def update_gh_pages(runs_dir: str, live_dir: str, site_dir: str, cache_dir: str, runs_data: list, gpu: dict, start_ts: float, session_min: float, do_models: bool):
    os.makedirs(live_dir, exist_ok=True)
    os.makedirs(site_dir, exist_ok=True)
    elapsed_min = max(0.0, (time.time() - start_ts) / 60.0)
    status = {
        "ts": time.time(),
        "iso": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "session_min": session_min,
        "elapsed_min": round(elapsed_min, 1),
        "remaining_min": round(max(0.0, session_min - elapsed_min), 1),
        "gpu": gpu,
        "runs": runs_data,
        "samples": sorted(os.path.basename(p) for p in glob.glob(os.path.join(live_dir, "samples_*.jpg"))),
    }
    Path(live_dir, "status.json").write_text(json.dumps(status, indent=1))

    # Sync web assets + live status into site_dir (preserving existing models/)
    for f in glob.glob(str(ROOT / "apps" / "web" / "*")):
        shutil.copy(f, site_dir)
    os.makedirs(os.path.join(site_dir, "live"), exist_ok=True)
    for f in glob.glob(os.path.join(live_dir, "*")):
        if os.path.isfile(f):
            shutil.copy(f, os.path.join(site_dir, "live", os.path.basename(f)))
    if do_models:
        export_web_models(runs_dir, site_dir, cache_dir)

    # Push to gh-pages branch using a clean git worktree/repo in site_dir
    if not os.path.exists(os.path.join(site_dir, ".git")):
        sh(["git", "init", "-b", "gh-pages"], cwd=site_dir)
        sh(["git", "remote", "add", "origin", REMOTE], cwd=site_dir)
        sh(["git", "config", "user.name", "NikitHamal"], cwd=site_dir)
        sh(["git", "config", "user.email", "nikithamal@users.noreply.github.com"], cwd=site_dir)
        # Preserve existing models from gh-pages if we haven't exported yet
        if not do_models:
            r = sh(["git", "fetch", "origin", "gh-pages", "--depth=1"], cwd=site_dir, check=False)
            if r.returncode == 0:
                sh(["git", "checkout", "origin/gh-pages", "--", "models"], cwd=site_dir, check=False)
    sh(["git", "add", "-A"], cwd=site_dir)
    sh(["git", "commit", "--allow-empty", "-m", f"NepMatte v2 live update {status['iso']}"], cwd=site_dir)
    sh(["git", "push", "--force", "origin", "HEAD:gh-pages"], cwd=site_dir)
    print(f"[sync] pushed gh-pages ({status['iso']}, models={do_models})", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="/data/runs_v2")
    ap.add_argument("--live", default="/data/live_v2")
    ap.add_argument("--site", default="/data/site_v2")
    ap.add_argument("--cache", default="/data/export_cache_v2")
    ap.add_argument("--session-min", type=float, default=650.0)
    ap.add_argument("--poll-sec", type=float, default=60.0)
    ap.add_argument("--models-every-min", type=float, default=60.0)
    ap.add_argument("--once", action="store_true")
    a = ap.parse_args()

    start_ts = time.time() - 50 * 60  # approximate session start
    last_sig = None
    last_models_ts = 0.0
    while True:
        try:
            runs_data, sig = collect_runs(a.runs)
            need_sync = (sig != last_sig) or a.once
            if need_sync and runs_data:
                gpu = gpu_info()
                update_main_repo(runs_data, gpu)
                do_models = (time.time() - last_models_ts) >= a.models_every_min * 60.0
                update_gh_pages(a.runs, a.live, a.site, a.cache, runs_data, gpu, start_ts, a.session_min, do_models=do_models)
                if do_models:
                    last_models_ts = time.time()
                last_sig = sig
        except Exception as e:
            print(f"[sync] error: {e}", flush=True)
        if a.once:
            break
        time.sleep(a.poll_sec)


if __name__ == "__main__":
    main()
