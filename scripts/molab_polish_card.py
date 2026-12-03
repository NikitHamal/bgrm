#!/usr/bin/env python3
"""Install a live MoLab card for the phase-3 hard-case polish + gate (reads /data/runs/*_p3/log.jsonl, POLISH.md, /data/logs/polish_p3.log)."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

CELL = '''# nepmatte_polish
_tick = refresh.value
def _nm_polish():
    import glob, json, os, html, time
    import marimo as mo
    log = open("/data/logs/polish_p3.log").read().splitlines()[-14:] if os.path.exists("/data/logs/polish_p3.log") else []
    rows = ""
    for d in sorted(glob.glob("/data/runs/nepmatte_*_p3")):
        f = d + "/log.jsonl"
        last = None
        if os.path.exists(f):
            for ln in open(f).read().splitlines()[-40:]:
                try:
                    j = json.loads(ln)
                    if "total" in j: last = j
                except Exception: pass
        if last:
            rows += f"<tr><td>{os.path.basename(d)}</td><td>{last['step']}</td><td>{last['min']:.1f} min</td><td>{last['img_s']:.0f}</td><td>{last['total']:.4f}</td></tr>"
    pol = open("/data/runs/POLISH.md").read() if os.path.exists("/data/runs/POLISH.md") else ""
    css = "<style>.np{font-family:Poppins,system-ui,sans-serif;color:#22191a}.np .c{background:#fff;border-radius:20px;padding:16px 18px;box-shadow:0 1px 3px rgba(0,0,0,.25);margin-top:12px}.np .t{font-size:16px;font-weight:600;margin-bottom:8px}.np table{border-collapse:collapse;font-size:12px;width:100%}.np td,.np th{padding:5px 9px;border-bottom:1px solid #eadada;text-align:left}.np pre{font-size:11px;background:#fbeaea;border-radius:12px;padding:10px;white-space:pre-wrap}</style>"
    body = f'<div class="np"><h2>✨ Phase 3 · hard-case polish + quality gate</h2><div class="c"><div class="t">Plan</div>After phase 2 ends: 10 min fine-tune (S0/S1/S2/L0) with 3x hard-case aug (dark wall, low-res, motion, low light). Per-model CPU gate: hard-suite mean MAD must improve and clean conditions/val must not regress, else phase-2 weights ship.</div>'
    if rows: body += f'<div class="c"><div class="t">Polish training</div><table><tr><th>run</th><th>step</th><th>time</th><th>img/s</th><th>loss</th></tr>{rows}</table></div>'
    if pol: body += f'<div class="c"><div class="t">Gate result</div><pre>{html.escape(pol)}</pre></div>'
    body += f'<div class="c"><div class="t">Orchestrator log</div><pre>{html.escape(chr(10).join(log))}</pre></div></div>'
    return mo.Html(css + body)

_nm_polish()
'''


def main():
    sys.path.insert(0, HERE)
    import molab_exec as me

    code = f"""
import marimo._code_mode as cm
async with cm.get_context() as ctx:
    for c in list(ctx.cells.values()):
        if "nepmatte_polish" in c.code:
            ctx.delete_cell(c.id)
    hard = [c for c in ctx.cells.values() if "nepmatte_hard" in c.code]
    ctx.create_cell({CELL!r}, after=hard[-1].id if hard else None)
print("polish card created")
"""
    sys.exit(0 if me.execute(code) else 1)


if __name__ == "__main__":
    main()
