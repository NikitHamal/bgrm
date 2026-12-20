#!/usr/bin/env python3
"""Unattended checkpoint shipper: nothing trained on the GPU box is ever only on the GPU box.

Runs as a detached daemon next to `run_session.py` (low priority, CPU only). Every --poll-min minutes it looks at every run dir
(`<preset>_p1`, `<preset>_p2`) and publishes to GitHub Releases (public repo => public download links):

  * milestone releases  `ckpt-1k`, `ckpt-5k`, `ckpt-10k`, `ckpt-20k`   - each preset is shipped once, the first time its EMA
                         checkpoint has reached that many optimiser steps (the "1k checkpoint" = first usable model).
  * rolling release     `latest`      - every --periodic-min minutes: newest EMA of every preset (assets are replaced).
  * final release       `v1-final`    - when the orchestrator has finished (RESULTS.md exists) or `--final-at-min` is reached:
                         the fully exported fp32/fp16/int8 ONNX files of the last phase + RESULTS.md + samples.

Per preset a release carries: ONNX fp32 + fp16 (+ int8 for S-family), the raw EMA checkpoint (.pt), and a `manifest.json`.
After each ship it touches the build_site trigger file, so the GitHub Pages demo picks the new models up within minutes.
Credentials: read from the /tmp/gitenv.sh helper only. State lives in /data/ship_state.json (restart-safe).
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
import urllib.request

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
REPO = "NikitHamal/bgrm"
PRESETS = ["s0", "s1", "s2", "l0", "l1"]
MILESTONES = [(1000, "ckpt-1k"), (5000, "ckpt-5k"), (10000, "ckpt-10k"), (20000, "ckpt-20k")]


def log(*a):
    print(f"[ship {time.strftime('%H:%M:%S')}]", *a, flush=True)


# ------------------------------------------------------------------ GitHub
def _pat() -> str:
    return subprocess.run(["sh", "/tmp/gitenv.sh", "Password"], capture_output=True, text=True).stdout.strip()


def api(path, data=None, method=None, tries=4):
    url = path if path.startswith("http") else f"https://api.github.com/repos/{REPO}/{path}"
    body = json.dumps(data).encode() if data is not None else None
    for i in range(tries):
        try:
            req = urllib.request.Request(url, data=body, method=method or ("POST" if body else "GET"),
                                         headers={"Authorization": f"token {_pat()}", "Accept": "application/vnd.github+json",
                                                  "User-Agent": "bgrm-ship", "Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=60) as r:
                raw = r.read()
                return json.loads(raw) if raw else {}
        except urllib.error.HTTPError as e:
            if e.code == 404 and method != "POST":
                return None
            if i == tries - 1:
                raise
        except Exception:
            if i == tries - 1:
                raise
        time.sleep(5 * (i + 1))


def ensure_release(tag: str, name: str, body: str, prerelease: bool = True, latest: bool = False):
    rel = api(f"releases/tags/{tag}")
    payload = {"tag_name": tag, "name": name, "body": body, "prerelease": prerelease, "make_latest": "true" if latest else "false"}
    if rel is None:
        return api("releases", payload, "POST")
    return api(f"releases/{rel['id']}", {k: v for k, v in payload.items() if k != "tag_name"}, "PATCH")


def upload(rel: dict, path: str, name: str | None = None) -> bool:
    name = name or os.path.basename(path)
    for a in rel.get("assets", []):
        if a["name"] == name:
            try:
                api(f"releases/assets/{a['id']}", method="DELETE")
            except Exception:
                pass
    for i in range(4):
        r = subprocess.run(["curl", "-sS", "-X", "POST", "-H", f"Authorization: token {_pat()}", "-H", "Content-Type: application/octet-stream",
                            "--data-binary", f"@{path}", f"https://uploads.github.com/repos/{REPO}/releases/{rel['id']}/assets?name={name}"],
                           capture_output=True, text=True)
        if '"state":"uploaded"' in r.stdout.replace(" ", ""):
            return True
        log("upload retry", name, (r.stdout + r.stderr)[:160])
        time.sleep(10 * (i + 1))
    return False


# ------------------------------------------------------------------ runs
def ema_step(run: str):
    p = os.path.join(run, "ema.pt")
    if not os.path.exists(p):
        return None
    try:
        from nepmatte.checkpoint import safe_load_checkpoint

        ck = safe_load_checkpoint(
            p,
            map_location="cpu",
            required_keys=("cfg", "step"),
            any_state_dict_keys=("model", "ema"),
        )
        step = ck["step"]
        if not isinstance(step, int) or isinstance(step, bool):
            raise ValueError(f"Checkpoint {p!r} key 'step' must be an int")
        return int(step)
    except Exception as e:
        log("cannot read", p, e)
        return None


def last_eval(run: str):
    f = os.path.join(run, "final_metrics.json")
    if os.path.exists(f):
        m = json.load(open(f))
        return m.get("metrics"), True
    ev = None
    lg = os.path.join(run, "stdout.log")
    if os.path.exists(lg):
        for ln in open(lg, errors="replace"):
            if ln.startswith("EVAL "):
                try:
                    ev = json.loads(ln[5:])
                except Exception:
                    pass
    return ev, False


def runs_for(runs_dir: str, p: str):
    """newest run dir of a preset first (p2 before p1) that has an EMA checkpoint"""
    return [d for d in (os.path.join(runs_dir, f"nepmatte_{p}_p2"), os.path.join(runs_dir, f"nepmatte_{p}_p1")) if os.path.exists(os.path.join(d, "ema.pt"))]


def export_run(run: str, cache: str, calib: str, int8: bool) -> dict | None:
    """ONNX export of run/ema.pt into the cache (keyed by checkpoint mtime). Returns {'dir', 'info'}."""
    ck = os.path.join(run, "ema.pt")
    key = f"{os.path.basename(run)}_{int(os.path.getmtime(ck))}{'_i8' if int8 else ''}"
    tgt = os.path.join(cache, key)
    done = os.path.join(tgt, "done")
    if not os.path.exists(done):
        shutil.rmtree(tgt, ignore_errors=True)
        from nepmatte.export import export_all

        try:
            info = export_all(ck, tgt, None, calib if int8 else None, int8=int8)
        except Exception as e:
            log("export failed", run, repr(e))
            return None
        open(done, "w").write(json.dumps(info))
    return {"dir": tgt, "info": json.load(open(done))}


def bundle(rel: dict, preset: str, run: str, step: int, args, int8: bool) -> list[str]:
    """export + upload everything for one preset into release `rel`"""
    ex = export_run(run, args.cache, args.calib, int8)
    if not ex:
        return []
    names = []
    files = sorted(glob.glob(os.path.join(ex["dir"], "*.onnx")))
    ev, final = last_eval(run)
    for f in files + [os.path.join(run, "ema.pt"), glob.glob(os.path.join(ex["dir"], "*.export.json"))[0]]:
        n = os.path.basename(f)
        if n == "ema.pt":
            n = f"nepmatte_{preset}_ema_step{step}.pt"
        if upload(rel, f, n):
            names.append(n)
    meta = {"preset": preset, "run": os.path.basename(run), "step": step, "final": final, "eval": ev, "export": ex["info"],
            "shipped": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    tmp = f"/tmp/ship_{preset}.json"
    json.dump(meta, open(tmp, "w"), indent=1)
    upload(rel, tmp, f"nepmatte_{preset}_meta.json")
    return names


def extras(rel: dict, live: str, runs_dir: str):
    for f in glob.glob(os.path.join(live, "samples_*.jpg")) + [os.path.join(live, "status.json"), os.path.join(runs_dir, "RESULTS.md"),
                                                                 os.path.join(runs_dir, "RESULTS.json")]:
        if os.path.exists(f):
            upload(rel, f)


def table(rows) -> str:
    out = ["| preset | run | step | val MAD (x1e3) | ONNX |", "|---|---|---|---|---|"]
    for p, run, step, ev, names in rows:
        mad = (ev or {}).get("val_comp/mad")
        out.append(f"| {p} | {os.path.basename(run)} | {step} | {'%.2f' % mad if mad is not None else '-'} | {', '.join(n for n in names if n.endswith('.onnx'))} |")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="/data/runs")
    ap.add_argument("--live", default="/data/live")
    ap.add_argument("--cache", default="/data/ship_cache")
    ap.add_argument("--calib", default="/data/stores/val")
    ap.add_argument("--state", default="/data/ship_state.json")
    ap.add_argument("--trigger", default="/data/trigger_models")
    ap.add_argument("--poll-min", type=float, default=4)
    ap.add_argument("--periodic-min", type=float, default=45)
    ap.add_argument("--final-at-min", type=float, default=0, help="wall-clock minutes from now at which to force the final ship (0=off)")
    ap.add_argument("--once", action="store_true")
    a = ap.parse_args()
    try:
        os.nice(10)
    except Exception:
        pass
    try:
        import torch

        torch.set_num_threads(4)
    except Exception:
        pass
    os.makedirs(a.cache, exist_ok=True)
    st = json.load(open(a.state)) if os.path.exists(a.state) else {"milestones": {}, "periodic": 0, "final": False}
    t0 = time.time()

    def save():
        json.dump(st, open(a.state, "w"), indent=1)

    while True:
        try:
            now = time.time()
            # ---- milestones: ship each preset the first time its EMA reached the step threshold ------------------------
            for thr, tag in MILESTONES:
                done = st["milestones"].setdefault(tag, [])
                todo = []
                for p in PRESETS:
                    if p in done:
                        continue
                    for run in runs_for(a.runs, p)[:1]:
                        s = ema_step(run)
                        if s is not None and s >= thr:
                            todo.append((p, run, s))
                if not todo:
                    continue
                log("milestone", tag, [t[0] for t in todo])
                rel = ensure_release(tag, f"NepMatte {tag} checkpoint",
                                     f"Intermediate EMA checkpoint at >= {thr} optimiser steps (auto-shipped during the GPU session). "
                                     "Models are NOT final - quality improves until the `v1-final` release. Load the `.onnx` files in the web demo "
                                     "(https://nikithamal.github.io/bgrm/) or with `python -m nepmatte.cli`.")
                rows = []
                for p, run, s in todo:
                    names = bundle(rel, p, run, s, a, int8=p in ("s0", "s1", "s2", "l0"))
                    if names:
                        done.append(p)
                        rows.append((p, run, s, last_eval(run)[0], names))
                        save()
                if rows:
                    extras(rel, a.live, a.runs)
                    prev = api(f"releases/{rel['id']}") or rel
                    ensure_release(tag, f"NepMatte {tag} checkpoint", prev.get("body", "").split("\n\n### Shipped")[0] + "\n\n### Shipped\n\n" + table(rows))
                    open(a.trigger, "w").write(tag)
                    log("milestone shipped", tag)

            # ---- rolling `latest` ---------------------------------------------------------------------------------------
            if now - st["periodic"] > a.periodic_min * 60 and st["milestones"].get("ckpt-1k"):
                rel = ensure_release("latest", "NepMatte latest EMA checkpoints (rolling)", "Rolling release, replaced every ~45 min while training.")
                rows = []
                for p in PRESETS:
                    for run in runs_for(a.runs, p)[:1]:
                        s = ema_step(run)
                        if s is None:
                            continue
                        rel = api(f"releases/{rel['id']}") or rel  # refresh asset list
                        names = bundle(rel, p, run, s, a, int8=False)
                        rows.append((p, run, s, last_eval(run)[0], names))
                if rows:
                    extras(rel, a.live, a.runs)
                    ensure_release("latest", "NepMatte latest EMA checkpoints (rolling)",
                                   f"Rolling release (updated {time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime())}).\n\n" + table(rows))
                    open(a.trigger, "w").write("latest")
                    st["periodic"] = time.time()
                    save()
                    log("rolling release updated")

            # ---- final --------------------------------------------------------------------------------------------------
            finished = os.path.exists(os.path.join(a.runs, "RESULTS.md"))
            forced = a.final_at_min and now - t0 > a.final_at_min * 60
            if not st["final"] and (finished or forced):
                log("FINAL ship", "(orchestrator finished)" if finished else "(forced)")
                rel = ensure_release("v1-final", "NepMatte v1 - final models",
                                     "Final EMA models of the GPU session with full ONNX exports (fp32/fp16/int8) and RESULTS.md (metrics + ORT-CPU latency).",
                                     prerelease=False, latest=True)
                rows = []
                for p in PRESETS:
                    for run in runs_for(a.runs, p)[:1]:
                        s = ema_step(run)
                        if s is None:
                            continue
                        rel = api(f"releases/{rel['id']}") or rel
                        names = bundle(rel, p, run, s, a, int8=p != "l1")
                        # extra: the trainer's own final export dir (int8 incl. calibration on val)
                        for f in glob.glob(os.path.join(run, "onnx", "*.onnx")):
                            if upload(rel, f):
                                names.append(os.path.basename(f))
                        rows.append((p, run, s, last_eval(run)[0], names))
                extras(rel, a.live, a.runs)
                ensure_release("v1-final", "NepMatte v1 - final models",
                               "Final EMA models of the GPU session with full ONNX exports (fp32/fp16/int8) and RESULTS.md.\n\n" + table(rows),
                               prerelease=False, latest=True)
                open(a.trigger, "w").write("final")
                st["final"] = True
                save()
                log("final release done")
        except Exception as e:  # never die: the user is asleep
            log("ERROR", repr(e))
        if a.once or st["final"]:
            break
        time.sleep(a.poll_min * 60)


if __name__ == "__main__":
    main()
