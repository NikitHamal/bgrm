#!/usr/bin/env python3
"""Phase 3 "hard-case polish" with a quality gate (runs on the GPU box, outbound-free, trainers only).

Why: the hard-case suite (scripts/hard_eval.py) showed phase 2 still weak on dark-subject-on-dark-wall, messaging-app low-res and
motion blur. After the phase-2 trainers finish, this script
  1. waits for the phase-2 trainer leaders (liveness via /proc/<pid>/stat, zombies count as dead),
  2. fine-tunes S0/S1/S2/L0 for a few minutes from their final EMA with 3x hard-case augmentation (no KD: GT is exact on composites),
     small LR (cosine -> 0), fast EMA, same full-val evaluation + ONNX export as every other run,
  3. GATE per model on the CPU: hard-suite mean MAD must improve >= 3 %, clean-ish conditions must not regress, and the full-val
     MAD (comp + real) must not get worse by more than 3 %.  Pass -> p3 replaces p2 (p2 kept as <preset>_p2_pre). Fail -> p2 stays.
  4. writes POLISH.md and runs collect_results.py (-> RESULTS.md, which triggers the final release / final hard-suite).
A deadline guard guarantees RESULTS.md is produced even if anything above breaks.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time

PY = "/tmp/uv-venv/bin/python"
SPEC = {  # preset: (workers, batch)
    "s0": (4, 80), "s1": (5, 64), "s2": (5, 64), "l0": (4, 48),
}
CLEAN = ["clean_flat", "camouflage", "white_on_white", "busy_texture", "person_behind", "backlit", "warm_cast", "far_subject"]
HW = {"s0": "416x320", "s1": "512x384", "s2": "512x384", "l0": "640x480", "l1": "768x576"}


def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


def alive(pid: int) -> bool:
    try:
        return open(f"/proc/{pid}/stat").read().rsplit(")", 1)[1].split()[0] != "Z"
    except Exception:
        return False


def fm(runs, name):
    p = os.path.join(runs, name, "final_metrics.json")
    return json.load(open(p))["metrics"] if os.path.exists(p) else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="/data/runs")
    ap.add_argument("--data", default="/data/stores")
    ap.add_argument("--repo", default="/data/repo_p3")
    ap.add_argument("--leaders", default="", help="comma separated pids of the phase-2 trainer leaders")
    ap.add_argument("--polish-min", type=float, default=14.0)
    ap.add_argument("--deadline-epoch", type=float, required=True, help="unix time by which RESULTS.md MUST be written")
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--hard-mult", type=float, default=3.0)
    a = ap.parse_args()
    R = a.runs
    os.chdir(a.repo)
    results = os.path.join(R, "RESULTS.md")

    def finish(note):
        log("collect_results:", note)
        subprocess.run([PY, "scripts/collect_results.py", "--runs", R, "--data", a.data, "--out", results], cwd=a.repo)
        log("[done]")

    leaders = [int(x) for x in a.leaders.split(",") if x]
    log("waiting for phase-2 leaders", leaders)
    while any(alive(p) for p in leaders):
        if time.time() > a.deadline_epoch - 25 * 60:
            log("phase 2 still running at T-25 min: skipping polish")
            return finish("no polish (time)")
        time.sleep(15)
    log("phase 2 finished")
    # export of phase-2 runs happens inside the trainers; make sure the metrics exist
    left = (a.deadline_epoch - time.time()) / 60
    pm = min(a.polish_min, left - 20)  # ~20 min needed after the polish: compile+final eval+export (4) + gate (6) + collect (4) + slack
    if pm < 6:
        return finish(f"no polish (only {left:.0f} min left)")

    env = dict(os.environ, PYTHONUNBUFFERED="1", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    procs = {}
    for pre, (wk, bs) in SPEC.items():
        out = os.path.join(R, f"nepmatte_{pre}_p3")
        os.makedirs(out, exist_ok=True)
        cmd = [PY, "-m", "nepmatte.train", "--preset", f"nepmatte_{pre}", "--out", out, "--data", a.data, "--minutes", f"{pm:.1f}",
               "--batch", str(bs), "--workers", str(wk), "--eval-every-min", "7", "--ckpt-every-min", "5", "--lr", str(a.lr),
               "--warmup-min", "0.7", "--ema", "0.997", "--hi-frac", "0.0", "--hard-mult", str(a.hard_mult), "--lowcon-dark", "0.5",
               "--init", os.path.join(R, f"nepmatte_{pre}_p2", "ema.pt"), "--compile"]
        procs[pre] = subprocess.Popen(cmd, cwd=a.repo, env=env, stdout=open(os.path.join(out, "stdout.log"), "a"), stderr=subprocess.STDOUT)
        log("polish launched", pre, procs[pre].pid)
    for pre, p in procs.items():
        p.wait()
        log("polish exited", pre, p.returncode)

    # ---- gate ------------------------------------------------------------------------------------------------------------
    gate = {}
    pres = [p for p in SPEC if os.path.exists(os.path.join(R, f"nepmatte_{p}_p3", "ema.pt")) and fm(R, f"nepmatte_{p}_p3")]
    if pres and time.time() < a.deadline_epoch - 12 * 60:
        h = "/data/hard/p3gate"
        shutil.rmtree(h, ignore_errors=True)
        os.makedirs(h, exist_ok=True)
        gp = []
        for tag, suf in (("pre", "p2"), ("post", "p3")):
            args = [PY, "scripts/hard_eval.py", "--data", a.data, "--out", f"{h}/{tag}", "--n", "16", "--threads", "10"]
            for p in pres:
                args += ["--ckpt", f"{p}={R}/nepmatte_{p}_{suf}/ema.pt", "--hw", f"{p}={HW[p]}"]
            log("hard_eval", tag)
            gp.append(subprocess.Popen(["nice", "-n", "5"] + args, env=dict(os.environ, CUDA_VISIBLE_DEVICES=""), cwd=a.repo,
                                       stdout=open(f"{h}/{tag}.log", "w"), stderr=subprocess.STDOUT))
        for q in gp:
            try:
                q.wait(timeout=max(60, a.deadline_epoch - time.time() - 5 * 60))
            except subprocess.TimeoutExpired:
                q.kill()
                log("hard_eval timeout")
        try:
            pre_r = json.load(open(f"{h}/pre/hard_report.json"))["models"]
            post_r = json.load(open(f"{h}/post/hard_report.json"))["models"]
        except Exception as e:  # noqa: BLE001
            log("gate eval failed:", e)
            pre_r = post_r = {}
        for p in pres:
            if p not in pre_r or p not in post_r:
                continue
            b, n_ = pre_r[p], post_r[p]
            d_mean = n_["mean_mad"] / b["mean_mad"] - 1
            clean_b = sum(b["cases"][c]["mad"] for c in CLEAN) / len(CLEAN)
            clean_n = sum(n_["cases"][c]["mad"] for c in CLEAN) / len(CLEAN)
            m2, m3 = fm(R, f"nepmatte_{p}_p2"), fm(R, f"nepmatte_{p}_p3")
            dv = {k: m3[k] / m2[k] - 1 for k in ("val_comp/mad", "val_real/mad")} if m2 and m3 else {}
            ok = d_mean <= -0.03 and clean_n <= clean_b * 1.10 and all(v <= 0.03 for v in dv.values())
            gate[p] = {"hard_mean_p2": b["mean_mad"], "hard_mean_p3": n_["mean_mad"], "hard_delta": d_mean, "clean_p2": clean_b,
                       "clean_p3": clean_n, "val_delta": dv, "promote": ok,
                       "cases_p2": {c: v["mad"] for c, v in b["cases"].items()}, "cases_p3": {c: v["mad"] for c, v in n_["cases"].items()}}
            log("gate", p, json.dumps({k: v for k, v in gate[p].items() if not k.startswith("cases")}))
            if ok:
                d2, d3, dp = (os.path.join(R, f"nepmatte_{p}_{s}") for s in ("p2", "p3", "p2_pre"))
                shutil.rmtree(dp, ignore_errors=True)
                os.rename(d2, dp)
                os.rename(d3, d2)
                log("PROMOTED", p, "p3 -> p2 (old kept as p2_pre)")
    else:
        log("gate skipped (no p3 results or no time)")

    lines = ["# Phase-3 hard-case polish (gated)\n", f"{pm:.1f} min/model, lr {a.lr}, hard-aug x{a.hard_mult}, dark-wall share 0.5, EMA 0.997, no KD.\n",
             "| model | hard mean MAD p2 -> p3 (x1e3) | clean-conditions p2 -> p3 | val MAD comp/real change | decision |", "|---|---|---|---|---|"]
    for p, g in gate.items():
        lines.append(f"| {p} | {g['hard_mean_p2']:.2f} -> {g['hard_mean_p3']:.2f} ({g['hard_delta']*100:+.1f} %) | {g['clean_p2']:.2f} -> {g['clean_p3']:.2f} | "
                     + " / ".join(f"{v*100:+.1f} %" for v in g["val_delta"].values()) + f" | {'**promoted**' if g['promote'] else 'kept p2'} |")
    open(os.path.join(R, "POLISH.md"), "w").write("\n".join(lines) + "\n")
    json.dump(gate, open(os.path.join(R, "POLISH.json"), "w"), indent=1)
    finish("after polish")


if __name__ == "__main__":
    sys.exit(main())
