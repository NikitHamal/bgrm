// Live training dashboard: polls live/status.json (written every 30 s by scripts/live_status.py on the GPU box,
// published to GitHub Pages by scripts/publish_live.py).
const $ = (id) => document.getElementById(id);
const fmtMin = (m) => { if (m == null || !isFinite(m)) return "—"; const h = Math.floor(m / 60), mm = Math.round(m % 60); return h ? `${h} h ${mm} m` : `${mm} m`; };
const REFRESH = 20000;

function spark(canvas, pts, key, color) {
  const g = canvas.getContext("2d"), w = (canvas.width = canvas.clientWidth * devicePixelRatio), h = (canvas.height = canvas.clientHeight * devicePixelRatio);
  g.clearRect(0, 0, w, h);
  const v = pts.map((p) => p[key]).filter((x) => x != null && isFinite(x)); if (v.length < 2) return;
  const lo = Math.min(...v), hi = Math.max(...v), rng = hi - lo || 1;
  g.lineWidth = 2 * devicePixelRatio; g.strokeStyle = color; g.beginPath();
  v.forEach((y, i) => { const px = (i / (v.length - 1)) * (w - 4) + 2, py = h - 4 - ((y - lo) / rng) * (h - 8); i ? g.lineTo(px, py) : g.moveTo(px, py); });
  g.stroke();
  g.lineTo(w - 2, h); g.lineTo(2, h); g.closePath(); g.globalAlpha = 0.12; g.fillStyle = color; g.fill(); g.globalAlpha = 1;
}

const SAFE_FILENAME_RE = /^[A-Za-z0-9._-]+$/;
const isSafeFilename = (name) =>
  typeof name === "string" && SAFE_FILENAME_RE.test(name) && name !== "." && name !== ".." && !name.includes("..");

function mk(tag, cls, text) {
  const el = document.createElement(tag);
  if (cls) el.className = cls;
  if (text !== undefined) el.textContent = String(text);
  return el;
}

function stat(label, v, u = "") {
  const card = mk("div", "card filled stat");
  card.appendChild(mk("div", "label", label));
  const val = mk("div", "v mono");
  val.append(document.createTextNode(String(v)), mk("span", "u", u));
  card.appendChild(val);
  return card;
}

function render(s) {
  const ts = Number(s.ts);
  const age = isFinite(ts) ? Date.now() / 1000 - ts : Infinity, live = age < 180;
  $("dot").className = "dot" + (live ? "" : " off"); $("state").textContent = live ? "LIVE" : `OFFLINE · last update ${fmtMin(age / 60)} ago`;
  const g = s.gpu || {};
  $("top").replaceChildren(
    stat("GPU utilisation", g.util ?? "—", "%"),
    stat("VRAM", g.mem_used_gb ?? "—", `/ ${g.mem_total_gb ?? "—"} GB`),
    stat("Power", g.power_w ?? "—", `W · ${g.temp_c ?? "—"} °C`),
    stat("Time left", fmtMin(s.remaining_min), ""),
  );
  $("clock").textContent = `${fmtMin(s.elapsed_min)} elapsed of ${fmtMin(s.session_min)}`;
  const elapsedMin = Number(s.elapsed_min), sessionMin = Number(s.session_min);
  const spct = isFinite(elapsedMin) && isFinite(sessionMin) && sessionMin > 0 ? Math.max(0, Math.min(100, (100 * elapsedMin) / sessionMin)) : 0;
  $("sbar").style.width = `${spct}%`;

  const runList = Array.isArray(s.runs) ? s.runs : [];
  const runs = $("runs"); runs.replaceChildren();
  for (const r of runList) {
    const l = r.last || {};
    const rawP = r.progress != null ? Number(r.progress) * 100 : 0;
    const p = isFinite(rawP) ? Math.max(0, Math.min(100, rawP)) : 0;
    const ev = r.eval?.length ? r.eval[r.eval.length - 1] : null;
    const el = mk("div", "card elevated col");

    const hdr = mk("div", "row");
    const statusCls = r.status === "done" ? " ok" : r.status === "training" ? " warn" : "";
    hdr.append(
      mk("h3", "title", r.name ?? ""),
      mk("span", "spacer"),
      mk("span", `chip badge${statusCls}`, `${r.status ?? ""}${l.stage ? " · stage " + l.stage : ""}`),
    );

    const lp = mk("div", r.status === "done" ? "lp tert" : "lp");
    const bar = document.createElement("i");
    bar.style.width = `${p}%`;
    lp.appendChild(bar);

    const meta = mk("div", "row muted");
    meta.append(
      mk("span", "", `${p.toFixed(1)} %`),
      mk("span", "", "·"),
      mk("span", "", `ETA ${fmtMin(r.eta_min)}`),
      mk("span", "", "·"),
      mk("span", "", `step ${l.step ?? "—"}`),
      mk("span", "", "·"),
      mk("span", "", `${l.img_s ?? "—"} img/s`),
    );

    const grid = mk("div", "grid");
    grid.style.gridTemplateColumns = "1fr 1fr";
    grid.style.gap = "12px";
    for (const [label, key, color] of [["loss", "loss", "#b3002f"], ["throughput", "img_s", "#1c4abe"]]) {
      const col = document.createElement("div");
      col.appendChild(mk("div", "label", label));
      const cv = mk("canvas", "spark");
      cv.dataset.k = key;
      cv.dataset.c = color;
      col.appendChild(cv);
      grid.appendChild(col);
    }

    const chips = mk("div", "row");
    chips.appendChild(mk("span", "chip badge", `${r.params_m ?? "?"} M params`));
    if (l.mem_gb) chips.appendChild(mk("span", "chip badge", `${l.mem_gb} GB peak`));
    if (ev) {
      chips.append(
        mk("span", "chip badge ok", `val MAD ${Number(ev["val_comp/mad"] ?? NaN).toFixed(2)}`),
        mk("span", "chip badge ok", `OOD ${Number(ev["ood_real/mad"] ?? NaN).toFixed(2)}`),
      );
    }

    el.append(hdr, lp, meta, grid, chips);
    runs.appendChild(el);
    el.querySelectorAll("canvas").forEach((c) => spark(c, r.curve || [], c.dataset.k, c.dataset.c));
  }
  if (!runList.length) runs.replaceChildren(mk("div", "card tonal", "No runs yet – the orchestrator is in preflight."));

  const tb = document.querySelector("#evals tbody"); tb.replaceChildren();
  const f = (v) => (v == null || !isFinite(Number(v)) ? "—" : Number(v).toFixed(3));
  for (const r of runList) {
    const e = r.eval?.length ? r.eval[r.eval.length - 1] : null;
    if (!e) continue;
    const tr = document.createElement("tr");
    const tdName = document.createElement("td");
    tdName.appendChild(mk("b", "", r.name ?? ""));
    const stepNum = Number(e.step);
    const stepText = e.step != null && e.step !== "" && isFinite(stepNum) ? String(Math.round(stepNum)) : "—";
    tr.append(
      tdName,
      mk("td", "mono", stepText),
      mk("td", "mono", e.min ?? "—"),
      mk("td", "mono", f(e["val_comp/mad"])),
      mk("td", "mono", f(e["val_comp/sad"])),
      mk("td", "mono", f(e["val_comp/grad"])),
      mk("td", "mono", f(e["val_comp/unk_mad"])),
      mk("td", "mono", f(e["val_real/mad"])),
      mk("td", "mono", f(e["ood_real/mad"])),
    );
    tb.appendChild(tr);
  }

  const sm = $("samples"), t = isFinite(ts) ? Math.floor(ts / 600) : 0;
  const safeSamples = (Array.isArray(s.samples) ? s.samples : []).filter(isSafeFilename);
  if (safeSamples.length) {
    sm.replaceChildren(...safeSamples.map((n) => {
      const card = mk("div", "card outlined col");
      card.appendChild(mk("div", "label", n.replace("samples_", "").replace(".jpg", "")));
      const img = document.createElement("img");
      img.loading = "lazy";
      img.setAttribute("src", `live/${n}?t=${t}`);
      img.setAttribute("alt", n);
      card.appendChild(img);
      return card;
    }));
  } else {
    sm.replaceChildren(mk("div", "muted", "Samples appear once the first checkpoints are written (≈ 15 min in)."));
  }
  $("log").textContent = (s.session_tail || []).join("\n"); $("upd").textContent = isFinite(ts) ? new Date(ts * 1000).toLocaleString() : "—";
}

async function tick() {
  try { render(await (await fetch("live/status.json?" + Date.now())).json()); }
  catch (e) { $("state").textContent = "waiting for first status…"; }
}
tick(); setInterval(tick, REFRESH);
