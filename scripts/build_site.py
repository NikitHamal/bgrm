#!/usr/bin/env python3
"""Assemble + publish the GitHub Pages site (web demo + live dashboard + current models) to the `gh-pages` branch.

Runs on the GPU box (needs the PAT helper at /tmp/gitenv.sh) but also works locally with `--no-push`.

  python scripts/build_site.py --runs /data/runs --live /data/live --site /data/site --push            # live files only (fast)
  python scripts/build_site.py --runs /data/runs --live /data/live --site /data/site --push --models    # also (re-)export models

Models: for each preset the newest EMA checkpoint (phase 2 preferred) is exported to ONNX (fp32 + fp16). Files > 90 MB are dropped
(GitHub's 100 MB limit); WebGPU needs fp16, WASM needs fp32, so L1 is WebGPU-only.  `models/manifest.json` drives the demo UI.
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

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
PRESETS = ["s0", "s1", "s2", "l0", "l1"]
REMOTE = "https://github.com/NikitHamal/bgrm.git"
ENV = {**os.environ, "GIT_ASKPASS": "/tmp/gitenv.sh", "GIT_TERMINAL_PROMPT": "0"}


def sh(cmd, cwd=None, check=True):
    r = subprocess.run(cmd, cwd=cwd, env=ENV, capture_output=True, text=True)
    if check and r.returncode:
        raise RuntimeError(f"{' '.join(cmd)}\n{r.stdout}\n{r.stderr}")
    return r


def best_run(runs: str, p: str):
    for ph in ("p2", "p1"):
        d = os.path.join(runs, f"nepmatte_{p}_{ph}")
        if os.path.exists(os.path.join(d, "ema.pt")):
            return d
    return None


def last_eval(d: str):
    f = os.path.join(d, "final_metrics.json")
    if os.path.exists(f):
        m = json.load(open(f))
        return m["metrics"], m["step"], True
    ev, step = None, None
    lg = os.path.join(d, "stdout.log")
    if os.path.exists(lg):
        for ln in open(lg, errors="replace"):
            if ln.startswith("EVAL "):
                try:
                    ev = json.loads(ln[5:])
                    step = ev.get("step")
                except Exception:
                    pass
    return ev, step, False


def export_models(runs: str, site: str, cache: str):
    from nepmatte.export import export_all

    mdir = os.path.join(site, "models")
    os.makedirs(mdir, exist_ok=True)
    models = []
    for p in PRESETS:
        d = best_run(runs, p)
        if not d:
            continue
        ck = os.path.join(d, "ema.pt")
        key = f"{os.path.basename(d)}_{int(os.path.getmtime(ck))}"
        tgt = os.path.join(cache, key)
        if not os.path.exists(os.path.join(tgt, "done")):
            shutil.rmtree(tgt, ignore_errors=True)
            try:
                info = export_all(ck, tgt, None, None, int8=False)
            except Exception as e:
                print("export failed", p, e, flush=True)
                continue
            open(os.path.join(tgt, "done"), "w").write(json.dumps(info))
        info = json.load(open(os.path.join(tgt, "done")))
        files, sizes = {}, {}
        for kind in ("fp32", "fp16"):
            src = glob.glob(os.path.join(tgt, f"*.{kind}.onnx"))
            if not src:
                continue
            mb = os.path.getsize(src[0]) / 2**20
            if mb > 90:
                continue
            dst = os.path.join(mdir, os.path.basename(src[0]))
            if not os.path.exists(dst) or os.path.getsize(dst) != os.path.getsize(src[0]):
                shutil.copy(src[0], dst)
            files[kind], sizes[kind] = os.path.basename(src[0]), round(mb, 1)
        # remove stale files of this preset
        keep = set(files.values())
        for f in glob.glob(os.path.join(mdir, f"nepmatte_{p}_*.onnx")):
            if os.path.basename(f) not in keep:
                os.remove(f)
        ev, step, final = last_eval(d)
        models.append({"id": p, "files": files, "sizes": sizes, "mb": max(sizes.values()) if sizes else None, "hw": info["hw"],
                       "status": "final" if final else "training", "step": step, "mad": (ev or {}).get("val_comp/mad"),
                       "parity": info.get("parity"), "exported": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
    json.dump({"updated": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "models": models}, open(os.path.join(mdir, "manifest.json"), "w"), indent=1)
    return models


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="/data/runs")
    ap.add_argument("--live", default="/data/live")
    ap.add_argument("--site", default="/data/site")
    ap.add_argument("--cache", default="/data/export_cache")
    ap.add_argument("--models", action="store_true")
    ap.add_argument("--push", action="store_true")
    ap.add_argument("--loop-min", type=float, default=0, help="repeat every N minutes (models are re-exported every --models-every-min)")
    ap.add_argument("--models-every-min", type=float, default=120)
    ap.add_argument("--first-models-after-min", type=float, default=None, help="delay before the first model export in loop mode")
    ap.add_argument("--trigger", default="/data/trigger_models", help="if this file exists, re-export models now (touched by scripts/ship.py)")
    ap.add_argument("--msg", default="site update")
    a = ap.parse_args()
    t_models = 0.0
    if a.loop_min and a.first_models_after_min is not None:
        t_models = time.time() - (a.models_every_min - a.first_models_after_min) * 60
    while True:
        os.makedirs(a.site, exist_ok=True)
        if not os.path.isdir(os.path.join(a.site, ".git")):
            if a.push:
                r = sh(["git", "clone", "-q", "--branch", "gh-pages", "--single-branch", REMOTE, a.site], check=False)
                if r.returncode:
                    sh(["git", "init", "-q", "-b", "gh-pages"], cwd=a.site)
                    sh(["git", "remote", "add", "origin", REMOTE], cwd=a.site)
            else:
                sh(["git", "init", "-q", "-b", "gh-pages"], cwd=a.site)
            sh(["git", "config", "user.name", "bgrm"], cwd=a.site)
            sh(["git", "config", "user.email", "bgrm@example.com"], cwd=a.site)
        for f in glob.glob(os.path.join(ROOT, "apps", "web", "*")):
            if os.path.isfile(f):
                shutil.copy(f, a.site)
        open(os.path.join(a.site, ".nojekyll"), "w").close()
        ld = os.path.join(a.site, "live")
        os.makedirs(ld, exist_ok=True)
        for f in glob.glob(os.path.join(a.live, "*")):
            if f.endswith((".json", ".jpg")) and ".tmp" not in f:
                shutil.copy(f, ld)
        trig = os.path.exists(a.trigger)
        if trig:
            os.remove(a.trigger)
        if a.models or trig or (a.loop_min and time.time() - t_models > a.models_every_min * 60):
            ms = export_models(a.runs, a.site, a.cache)
            t_models = time.time()
            print("models:", [(m["id"], m["status"], m["sizes"]) for m in ms], flush=True)
        elif not os.path.exists(os.path.join(a.site, "models", "manifest.json")):
            os.makedirs(os.path.join(a.site, "models"), exist_ok=True)
            json.dump({"models": []}, open(os.path.join(a.site, "models", "manifest.json"), "w"))
        sh(["git", "add", "-A"], cwd=a.site)
        if sh(["git", "diff", "--cached", "--quiet"], cwd=a.site, check=False).returncode:
            sh(["git", "commit", "-q", "-m", a.msg], cwd=a.site)
            if a.push:
                r = sh(["git", "push", "-q", "origin", "gh-pages"], cwd=a.site, check=False)
                if r.returncode:
                    r = sh(["git", "pull", "-q", "--rebase", "origin", "gh-pages"], cwd=a.site, check=False)
                    r = sh(["git", "push", "-q", "origin", "gh-pages"], cwd=a.site, check=False)
                print("push:", "ok" if r.returncode == 0 else r.stderr[-300:], flush=True)
        if not a.loop_min:
            break
        time.sleep(a.loop_min * 60)


if __name__ == "__main__":
    main()
