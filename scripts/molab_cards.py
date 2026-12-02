#!/usr/bin/env python3
"""Create live-refreshing MoLab (marimo) cards on the GPU notebook:  progress, ETA, GPU, loss curves, eval table, samples.

    MOLAB_URL=... MOLAB_TOKEN_FILE=... MOLAB_SESSION=... python scripts/molab_cards.py
Uses marimo's code-mode (never UI clicks). Cards read /data/live/status.json (written by scripts/live_status.py) and re-run
every 15 s through `mo.ui.refresh`.
"""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

CELL_REFRESH = '''import marimo as mo
refresh = mo.ui.refresh(options=["10s", "15s", "30s", "1m"], default_interval="15s", label="live refresh")
mo.hstack([mo.md("# 🇳🇵 NepMatte · live GPU training"), refresh], justify="space-between")
'''

CELL_CARDS = r'''
import json, os, base64, time, html
import marimo as mo
S = "/data/live/status.json"
if not os.path.exists(S):
    out = mo.md("⏳ waiting for first status…")
else:
    s = json.load(open(S)); age = time.time() - s["ts"]
    fm = lambda m: "—" if m is None else (f"{int(m // 60)} h {int(m % 60):02d} m" if m >= 60 else f"{int(m)} m")
    g = s.get("gpu", {})
    css = """<style>
    .nm{font-family:Poppins,system-ui,sans-serif;color:#22191a}
    .nm .g{display:grid;gap:12px;grid-template-columns:repeat(auto-fit,minmax(210px,1fr))}
    .nm .c{background:#fbeaea;border-radius:20px;padding:16px 18px}
    .nm .c.e{background:#fff;box-shadow:0 1px 3px rgba(0,0,0,.25)}
    .nm .l{font-size:11px;letter-spacing:.06em;text-transform:uppercase;color:#524344;font-weight:500}
    .nm .v{font-size:28px;font-weight:700;line-height:1.15}
    .nm .u{font-size:12px;color:#524344;margin-left:4px;font-weight:500}
    .nm .b{height:7px;border-radius:4px;background:#efdedf;overflow:hidden;margin:10px 0 6px}
    .nm .b i{display:block;height:100%;background:#b3002f;border-radius:4px}
    .nm .t{font-size:16px;font-weight:600}
    .nm .p{display:inline-block;font-size:11px;padding:2px 10px;border-radius:8px;border:1px solid #857374;margin-right:6px}
    .nm .ok{border-color:#1b7f3b;color:#1b7f3b}
    .nm table{border-collapse:collapse;width:100%;font-size:12px} .nm td,.nm th{padding:6px 10px;border-bottom:1px solid #d8c2c3;text-align:left}
    .nm img{width:100%;border-radius:14px}
    </style>"""
    stat = lambda l, v, u="": f'<div class="c"><div class="l">{l}</div><div class="v">{v}<span class="u">{u}</span></div></div>'
    live = "🟢 LIVE" if age < 120 else f"🔴 STALE ({int(age)} s)"
    top = (stat("GPU util", g.get("util", "—"), "%") + stat("VRAM", g.get("mem_used_gb", "—"), f'/ {g.get("mem_total_gb","—")} GB')
           + stat("Power", g.get("power_w", "—"), f'W · {g.get("temp_c","—")} °C') + stat("Session left", fm(s["remaining_min"])))
    pct = 100 * s["elapsed_min"] / s["session_min"]
    sess = f'<div class="c e" style="margin-top:12px"><div class="t">{live} · session {fm(s["elapsed_min"])} / {fm(s["session_min"])}</div><div class="b"><i style="width:{pct:.1f}%"></i></div></div>'

    def spark(curve, key, color, w=320, h=56):
        v = [p[key] for p in curve if p.get(key) is not None]
        if len(v) < 2: return ""
        lo, hi = min(v), max(v); r = (hi - lo) or 1
        pts = " ".join(f"{i/(len(v)-1)*(w-4)+2:.1f},{h-3-(y-lo)/r*(h-6):.1f}" for i, y in enumerate(v))
        return f'<svg width="100%" viewBox="0 0 {w} {h}" preserveAspectRatio="none"><polyline fill="none" stroke="{color}" stroke-width="2" points="{pts}"/></svg>'

    cards = ""
    for r in s["runs"]:
        l = r.get("last") or {}; p = 100 * (r.get("progress") or 0)
        ev = (r.get("eval") or [None])[-1]
        evs = f'<span class="p ok">val MAD {ev.get("val_comp/mad", float("nan")):.2f}</span><span class="p ok">OOD {ev.get("ood_real/mad", float("nan")):.2f}</span>' if ev else ""
        cards += (f'<div class="c e"><div class="t">{html.escape(r["name"])} <span class="p">{r["status"]}{" · stage "+l["stage"] if l.get("stage") else ""}</span></div>'
                  f'<div class="b"><i style="width:{p:.1f}%"></i></div><div class="l">{p:.1f}% · ETA {fm(r.get("eta_min"))} · step {l.get("step","—")} · {l.get("img_s","—")} img/s · {l.get("mem_gb","?")} GB</div>'
                  f'<div style="display:grid;grid-template-columns:1fr 1fr;gap:10px;margin-top:8px"><div><div class="l">loss</div>{spark(r.get("curve", []), "loss", "#b3002f")}</div>'
                  f'<div><div class="l">img/s</div>{spark(r.get("curve", []), "img_s", "#1c4abe")}</div></div><div style="margin-top:6px">{evs}</div></div>')
    rows = ""
    for r in s["runs"]:
        e = (r.get("eval") or [None])[-1]
        if e: rows += f'<tr><td><b>{r["name"]}</b></td><td>{e["step"]}</td>' + "".join(f'<td>{e.get(k, float("nan")):.3f}</td>' for k in ("val_comp/mad", "val_comp/sad", "val_comp/grad", "val_comp/unk_mad", "val_real/mad", "ood_real/mad")) + "</tr>"
    ev_tbl = f'<div class="c e" style="margin-top:12px;overflow-x:auto"><div class="t">Held-out evaluation (lower is better)</div><table><tr><th>run</th><th>step</th><th>val MAD</th><th>SAD</th><th>Grad</th><th>unknown MAD</th><th>real MAD</th><th>OOD MAD</th></tr>{rows}</table></div>' if rows else ""
    imgs = ""
    for n in s.get("samples", []):
        f = os.path.join("/data/live", n)
        if os.path.exists(f):
            imgs += f'<div class="c e"><div class="l">{n[8:-4]}</div><img src="data:image/jpeg;base64,{base64.b64encode(open(f, "rb").read()).decode()}"/></div>'
    out = mo.Html(css + f'<div class="nm"><div class="g">{top}</div>{sess}<div class="g" style="margin-top:12px">{cards}</div>{ev_tbl}<div class="g" style="margin-top:12px">{imgs}</div>'
                  f'<div class="l" style="margin-top:8px">updated {s["iso"]} · 🌐 https://nikithamal.github.io/bgrm/live.html</div></div>')
out
'''


def main():
    sys.path.insert(0, HERE)
    import molab_exec as me

    body = CELL_CARDS.strip("\n").replace("\nout\n", "\nreturn out\n") if False else CELL_CARDS.strip("\n")
    lines = body.split("\n")
    assert lines[-1] == "out"
    lines[-1] = "return out"
    fn = "_tick = refresh.value\ndef _nm_render():\n" + "\n".join("    " + ln for ln in lines) + "\n\n_nm_render()\n"
    c1, c2 = "# nepmatte_live\n" + CELL_REFRESH, "# nepmatte_live\n" + fn
    code = f'''
import marimo._code_mode as cm
async with cm.get_context() as ctx:
    for c in list(ctx.cells.values()):
        if "nepmatte_live" in c.code:
            ctx.delete_cell(c.id)
    a = ctx.create_cell({c1!r})
    ctx.create_cell({c2!r}, after=a)
print("cards created")
'''
    ok = me.execute(code)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
