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

const stat = (label, v, u = "") => `<div class="card filled stat"><div class="label">${label}</div><div class="v mono">${v}<span class="u">${u}</span></div></div>`;

function render(s) {
  const age = (Date.now() / 1000 - s.ts), live = age < 180;
  $("dot").className = "dot" + (live ? "" : " off"); $("state").textContent = live ? "LIVE" : `OFFLINE · last update ${fmtMin(age / 60)} ago`;
  const g = s.gpu || {};
  $("top").innerHTML = stat("GPU utilisation", g.util ?? "—", "%") + stat("VRAM", g.mem_used_gb ?? "—", `/ ${g.mem_total_gb ?? "—"} GB`) +
    stat("Power", g.power_w ?? "—", `W · ${g.temp_c ?? "—"} °C`) + stat("Time left", fmtMin(s.remaining_min), "");
  $("clock").textContent = `${fmtMin(s.elapsed_min)} elapsed of ${fmtMin(s.session_min)}`;
  $("sbar").style.width = Math.min(100, (100 * s.elapsed_min) / s.session_min) + "%";

  const runs = $("runs"); runs.innerHTML = "";
  for (const r of s.runs) {
    const l = r.last || {}, p = r.progress != null ? r.progress * 100 : 0;
    const ev = r.eval?.length ? r.eval[r.eval.length - 1] : null;
    const el = document.createElement("div"); el.className = "card elevated col";
    el.innerHTML = `<div class="row"><h3 class="title">${r.name}</h3><span class="spacer"></span>
        <span class="chip badge ${r.status === "done" ? "ok" : r.status === "training" ? "warn" : ""}">${r.status}${l.stage ? " · stage " + l.stage : ""}</span></div>
      <div class="lp ${r.status === "done" ? "tert" : ""}"><i style="width:${p}%"></i></div>
      <div class="row muted"><span>${p.toFixed(1)} %</span><span>·</span><span>ETA ${fmtMin(r.eta_min)}</span><span>·</span><span>step ${l.step ?? "—"}</span><span>·</span><span>${l.img_s ?? "—"} img/s</span></div>
      <div class="grid" style="grid-template-columns:1fr 1fr;gap:12px"><div><div class="label">loss</div><canvas class="spark" data-k="loss" data-c="#b3002f"></canvas></div>
        <div><div class="label">throughput</div><canvas class="spark" data-k="img_s" data-c="#1c4abe"></canvas></div></div>
      <div class="row"><span class="chip badge">${r.params_m ?? "?"} M params</span>${l.mem_gb ? `<span class="chip badge">${l.mem_gb} GB peak</span>` : ""}
        ${ev ? `<span class="chip badge ok">val MAD ${(ev["val_comp/mad"] ?? NaN).toFixed(2)}</span><span class="chip badge ok">OOD ${(ev["ood_real/mad"] ?? NaN).toFixed(2)}</span>` : ""}</div>`;
    runs.appendChild(el);
    el.querySelectorAll("canvas").forEach((c) => spark(c, r.curve || [], c.dataset.k, c.dataset.c));
  }
  if (!s.runs.length) runs.innerHTML = `<div class="card tonal">No runs yet – the orchestrator is in preflight.</div>`;

  const tb = document.querySelector("#evals tbody"); tb.innerHTML = "";
  const f = (v) => (v == null ? "—" : (+v).toFixed(3));
  for (const r of s.runs) { const e = r.eval?.length ? r.eval[r.eval.length - 1] : null; if (!e) continue;
    tb.insertAdjacentHTML("beforeend", `<tr><td><b>${r.name}</b></td><td class="mono">${e.step}</td><td class="mono">${e.min}</td><td class="mono">${f(e["val_comp/mad"])}</td><td class="mono">${f(e["val_comp/sad"])}</td><td class="mono">${f(e["val_comp/grad"])}</td><td class="mono">${f(e["val_comp/unk_mad"])}</td><td class="mono">${f(e["val_real/mad"])}</td><td class="mono">${f(e["ood_real/mad"])}</td></tr>`); }

  const sm = $("samples"), t = Math.floor(s.ts / 600);
  sm.innerHTML = (s.samples || []).map((n) => `<div class="card outlined col"><div class="label">${n.replace("samples_", "").replace(".jpg", "")}</div><img loading="lazy" src="live/${n}?t=${t}" alt="${n}" /></div>`).join("") ||
    `<div class="muted">Samples appear once the first checkpoints are written (≈ 15 min in).</div>`;
  $("log").textContent = (s.session_tail || []).join("\n"); $("upd").textContent = new Date(s.ts * 1000).toLocaleString();
}

async function tick() {
  try { render(await (await fetch("live/status.json?" + Date.now())).json()); }
  catch (e) { $("state").textContent = "waiting for first status…"; }
}
tick(); setInterval(tick, REFRESH);
