#!/usr/bin/env python3
"""Create the live-refreshing MoLab 'hard-case stress suite' card (reads /data/hard/*/hard_report.json written by scripts/hard_eval.py).

    MOLAB_URL=... MOLAB_TOKEN_FILE=... MOLAB_SESSION=... python scripts/molab_hard_card.py   (run after molab_cards.py: it shares its `refresh` cell)
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
CELL = '# nepmatte_hard\n_tick = refresh.value\ndef _nm_hard():\n    import glob, json, os, base64, html, time\n    import marimo as mo\n    reps = sorted((p for p in glob.glob("/data/hard/*/hard_report.json") if "smoke" not in p), key=os.path.getmtime)\n    if not reps:\n        return mo.md("⏳ hard-case suite has not produced a report yet")\n    def heat(v, lo=2.0, hi=30.0):\n        t = min(1.0, max(0.0, (v - lo) / (hi - lo)))\n        r, g = int(240 - 60 * (1 - t)), int(244 - 170 * t)\n        return f"background:rgb({r},{g},{int(235 - 150 * t)})"\n    css = """<style>\n    .nh{font-family:Poppins,system-ui,sans-serif;color:#22191a}\n    .nh .c{background:#fff;border-radius:20px;padding:16px 18px;box-shadow:0 1px 3px rgba(0,0,0,.25);margin-top:12px;overflow-x:auto}\n    .nh .t{font-size:16px;font-weight:600;margin-bottom:8px}\n    .nh table{border-collapse:collapse;font-size:12px;width:100%} .nh td,.nh th{padding:5px 9px;border-bottom:1px solid #eadada;text-align:right}\n    .nh th:first-child,.nh td:first-child{text-align:left;font-weight:600}\n    .nh img{width:100%;border-radius:12px}\n    </style>"""\n    blocks = ""\n    for p in reps[-3:][::-1]:\n        R = json.load(open(p)); tag = os.path.basename(os.path.dirname(p))\n        ms = list(R["models"]); cases = list(next(iter(R["models"].values()))["cases"])\n        head = "".join(f"<th>{m}</th>" for m in ms)\n        rows = ""\n        for c in cases:\n            rows += f"<tr><td>{c}</td>" + "".join(f\'<td style="{heat(R["models"][m]["cases"][c]["mad"])}">{R["models"][m]["cases"][c]["mad"]:.1f}</td>\' for m in ms) + "</tr>"\n        rows += "<tr><td>MEAN</td>" + "".join(f\'<td><b>{R["models"][m]["mean_mad"]:.2f}</b></td>\' for m in ms) + "</tr>"\n        age = int((time.time() - R["ts"]) / 60)\n        blocks += f\'<div class="c"><div class="t">Hard-case MAD ×10³ (lower is better) · <code>{html.escape(tag)}</code> · {age} min ago · n={R["n"]}</div><table><tr><th>condition</th>{head}</tr>{rows}</table></div>\'\n    last = os.path.dirname(reps[-1])\n    imgs = ""\n    for m in ("l1", "s1"):\n        f = os.path.join(last, f"worst_{m}.jpg")\n        if os.path.exists(f):\n            imgs += f\'<div class="c"><div class="t">Worst sample per condition · {m} · [input | GT | prediction | on ID-blue]</div><img src="data:image/jpeg;base64,{base64.b64encode(open(f, "rb").read()).decode()}"/></div>\'\n    return mo.Html(css + f\'<div class="nh"><h2>🧪 Hard-case stress suite</h2>{blocks}{imgs}</div>\')\n\n_nm_hard()\n'


def main():
    sys.path.insert(0, HERE)
    import molab_exec as me

    code = f"""
import marimo._code_mode as cm
async with cm.get_context() as ctx:
    for c in list(ctx.cells.values()):
        if "nepmatte_hard" in c.code:
            ctx.delete_cell(c.id)
    live = [c for c in ctx.cells.values() if "nepmatte_live" in c.code]
    ctx.create_cell({CELL!r}, after=live[-1].id if live else None)
print("hard card created")
"""
    sys.exit(0 if me.execute(code) else 1)


if __name__ == "__main__":
    main()
