// Non-techie live-refreshing dashboard for NepCanvas training
const $ = (id) => document.getElementById(id);
const REFRESH_MS = 20000;

function fmtEta(min) {
  if (min == null || !isFinite(min)) return "Calculating…";
  if (min <= 0.1) return "Done!";
  if (min < 1) return "< 1 min";
  const h = Math.floor(min / 60);
  const m = Math.round(min % 60);
  return h ? `${h}h ${m}m` : `${m} min`;
}

function fmtAgo(tsSec) {
  if (!tsSec) return "not yet";
  const diff = Math.max(0, Math.round(Date.now() / 1000 - tsSec));
  if (diff < 60) return `${diff}s ago`;
  if (diff < 3600) return `${Math.round(diff / 60)}m ago`;
  return `${(diff / 3600).toFixed(1)}h ago`;
}

function statCard(label, value, sub = "") {
  return `<div class="card filled stat">
    <div class="label">${label}</div>
    <div class="v mono">${value}</div>
    ${sub ? `<div class="muted" style="font-size:.78rem;margin-top:2px">${sub}</div>` : ""}
  </div>`;
}

function render(s) {
  const ageSec = Date.now() / 1000 - (s.ts || 0);
  const isLive = ageSec < 300;
  const dot = $("dot");
  if (s.all_done) {
    dot.className = "pulse done";
    $("stateText").textContent = "TRAINING COMPLETE · MODELS READY";
  } else if (isLive) {
    dot.className = "pulse";
    $("stateText").textContent = "LIVE · TRAINING IN PROGRESS";
  } else {
    dot.className = "pulse off";
    $("stateText").textContent = `LAST UPDATE ${fmtAgo(s.ts).toUpperCase()}`;
  }

  $("plainStatus").textContent = s.plain_status || "Training NepCanvas…";

  const pct = Math.round((s.overall_progress || 0) * 100);
  $("overallPct").textContent = `${pct}%`;
  $("overallBar").style.width = `${pct}%`;

  // Pick best current readability & layout score from latest active/finished stage
  let bestWcag = null;
  let bestMiou = null;
  for (const st of s.stages || []) {
    if (st.latest) {
      bestWcag = st.latest.wcag_pct;
      bestMiou = Math.round(st.latest.miou * 100);
    }
  }
  const g = s.gpu || {};
  $("topCards").innerHTML =
    statCard("Estimated Time Left", fmtEta(s.eta_min), s.all_done ? "Ready in Design Studio" : "Updates every epoch") +
    statCard("Overall Progress", `${pct}%`, "3-stage teacher → browser pipeline") +
    statCard("Text Readability", bestWcag != null ? `${bestWcag.toFixed(0)}%` : "—", bestMiou != null ? `Layout fit: ${bestMiou}%` : "WCAG AA contrast target") +
    statCard("GPU Engine", g.util_pct != null ? `${g.util_pct}%` : "—", g.mem_used_gb != null ? `${g.mem_used_gb} / ${g.mem_total_gb} GB VRAM` : "RTX PRO 6000");

  // Backup status
  const bk = s.modelscope_backup || {};
  if (bk.ok && bk.ts) {
    $("backupText").innerHTML = `<strong>Synced ${fmtAgo(bk.ts)}</strong> to <code>${bk.repo}</code> (${bk.count} file${bk.count === 1 ? "" : "s"} backed up safely)`;
  } else {
    $("backupText").textContent = "Automatic cloud backup runs every few minutes once checkpoints appear.";
  }

  // Stage cards
  const sc = $("stageCards");
  sc.innerHTML = "";
  for (const st of s.stages || []) {
    const spct = Math.round((st.progress || 0) * 100);
    const badgeClass = st.status === "done" ? "ok" : st.status === "training" ? "warn" : "";
    const badgeLabel = st.status === "done" ? "Finished" : st.status === "training" ? "Training now" : "Up next";
    const latest = st.latest;
    const pills = latest
      ? `<div class="metric-row">
          <span class="m-pill good">Layout fit ${Math.round(latest.miou * 100)}%</span>
          <span class="m-pill good">Readable ${latest.wcag_pct.toFixed(0)}%</span>
          <span class="m-pill">Color diff ${latest.pal_mae.toFixed(1)}</span>
          <span class="m-pill">Overlap ${(latest.overlap * 100).toFixed(2)}%</span>
        </div>`
      : `<div class="muted" style="font-size:.8rem;margin-top:6px">${st.status === "training" ? "Finishing first epoch…" : "Waiting for previous stage to finish"}</div>`;

    const card = document.createElement("div");
    card.className = "card elevated col";
    card.innerHTML = `
      <div class="row">
        <div>
          <h3 class="title" style="margin:0">${st.title}</h3>
          <div class="muted" style="font-size:.78rem">${st.subtitle}</div>
        </div>
        <span class="spacer"></span>
        <span class="chip badge ${badgeClass}">${badgeLabel}</span>
      </div>
      <div class="lp ${st.status === "done" ? "tert" : ""}" style="margin:10px 0 6px"><i style="width:${spct}%"></i></div>
      <div class="row muted" style="font-size:.8rem">
        <span>Epoch ${st.epochs_done} / ${st.target_epochs} (${spct}%)</span>
        <span class="spacer"></span>
        <span>ETA: ${fmtEta(st.eta_min)}</span>
      </div>
      ${pills}
    `;
    sc.appendChild(card);
  }

  // Live poster previews
  const sm = s.samples;
  const grid = $("sampleGrid");
  if (sm && sm.files && sm.files.length) {
    $("sampleMeta").textContent = `Live output from ${sm.source_model} (Epoch ${sm.source_epoch})`;
    const bust = s.ts || Date.now();
    grid.innerHTML = sm.files
      .map(
        (f) => `<div class="card outlined poster-card">
          <div class="poster-frame"><img src="live/${f.file}?t=${bust}" alt="${f.label}" loading="lazy" /></div>
          <div style="font-weight:600;font-size:.84rem">${f.label}</div>
        </div>`
      )
      .join("");
  }

  $("logTail").textContent = (s.log_tail || []).join("\n");
  $("updatedAt").textContent = s.ts ? new Date(s.ts * 1000).toLocaleTimeString() : "—";
}

async function poll() {
  try {
    const res = await fetch(`live/nepcanvas_status.json?t=${Date.now()}`, { cache: "no-store" });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    render(await res.json());
  } catch (e) {
    $("stateText").textContent = "WAITING FOR FIRST LIVE SNAPSHOT…";
  }
}

poll();
setInterval(poll, REFRESH_MS);
