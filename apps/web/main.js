// NepMatte web demo - fully on-device (ONNX Runtime Web: WebGPU if available, else WASM/SIMD/threads).
// Mirrors nepmatte/infer.py: letterbox -> model -> crop -> upsample -> Blur-Fusion foreground -> flat colour -> optional ID crop.
import * as ort from "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.22.0/dist/ort.webgpu.min.mjs";

ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.22.0/dist/";
ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 2) : 1;

const $ = (id) => document.getElementById(id);
const MAX_SIDE = 1600; // process at most this many px on the long side (keeps Blur-Fusion fast on phones)

// Static description of the family; availability + metrics come from models/manifest.json (written by scripts/build_site.py).
const FAMILY = [
  { id: "s0", name: "NepMatte S0", fam: "S", target: "Ultra-low-end phones", params: 1.0, hw: [320, 416] },
  { id: "s1", name: "NepMatte S1", fam: "S", target: "Default Android / low-end browsers", params: 1.4, hw: [384, 512] },
  { id: "s2", name: "NepMatte S2", fam: "S", target: "Flagship phones & tablets", params: 7.4, hw: [384, 512] },
  { id: "l0", name: "NepMatte L0", fam: "L", target: "Mid-range laptops (CPU-only)", params: 7.5, hw: [480, 640] },
  { id: "l1", name: "NepMatte L1", fam: "L", target: "Desktops / best quality", params: 30.5, hw: [576, 768] },
];
let manifest = { models: [] };
let fam = "S", cur = null, session = null, H = 512, W = 384, last = null, usingEP = "wasm";
const hasWebGPU = !!navigator.gpu;

function toast(t, ms = 3200) { const s = $("snack"); s.textContent = t; s.classList.add("show"); clearTimeout(toast.t); toast.t = setTimeout(() => s.classList.remove("show"), ms); }
function status(t) { $("status").textContent = t; }

function entry(id) { return manifest.models.find((m) => m.id === id); }
function fileFor(m) { // choose the artefact for the current backend
  if (!m) return null;
  if (hasWebGPU && m.files.fp16) return { url: "models/" + m.files.fp16, ep: ["webgpu", "wasm"], kind: "fp16" };
  if (m.files.fp32) return { url: "models/" + m.files.fp32, ep: ["wasm"], kind: "fp32" };
  return null;
}

async function loadManifest() {
  try { manifest = await (await fetch("models/manifest.json?" + Date.now())).json(); } catch { manifest = { models: [] }; }
  renderModels(); renderTable();
}

function renderModels() {
  const box = $("models"); box.innerHTML = "";
  for (const f of FAMILY.filter((x) => x.fam === fam)) {
    const m = entry(f.id), file = fileFor(m);
    const b = document.createElement("button");
    b.className = "mcard" + (cur === f.id ? " sel" : ""); b.disabled = !file;
    const state = !m ? "not trained yet" : !file ? "needs WebGPU" : m.status === "final" ? "final" : `training · step ${m.step ?? "?"}`;
    b.innerHTML = `<div class="row"><span class="nm">${f.name}</span><span class="spacer"></span><span class="chip badge ${m && m.status === "final" ? "ok" : "warn"}">${state}</span></div>
      <div class="muted">${f.target}</div>
      <div class="row muted"><span>${f.params}M params</span><span>·</span><span>${f.hw[1]}×${f.hw[0]}</span>${m ? `<span>·</span><span>${m.mb} MB</span>` : ""}</div>`;
    b.onclick = () => selectModel(f.id);
    box.appendChild(b);
  }
}

function renderTable() {
  const tb = document.querySelector("#mtable tbody"); tb.innerHTML = "";
  for (const f of FAMILY) {
    const m = entry(f.id);
    tb.insertAdjacentHTML("beforeend", `<tr><td><b>${f.name}</b></td><td>${f.target}</td><td class="mono">${f.params} M</td><td class="mono">${f.hw[1]}×${f.hw[0]}</td>
      <td class="mono">${m ? Object.entries(m.files).map(([k, v]) => `${k} ${m.sizes?.[k] ?? "?"} MB`).join(" · ") : "—"}</td>
      <td>${m ? (m.status === "final" ? "final" : "training (live checkpoint)") : "queued"}</td><td class="mono">${m && m.mad != null ? m.mad.toFixed(2) + " ×10⁻³" : "—"}</td></tr>`);
  }
}

async function selectModel(id) {
  const m = entry(id), file = fileFor(m); if (!file) return;
  cur = id; renderModels(); session = null;
  const hw = FAMILY.find((x) => x.id === id).hw; H = m.hw ? m.hw[0] : hw[0]; W = m.hw ? m.hw[1] : hw[1];
  $("mload").style.visibility = "visible"; status(`loading ${file.url} …`);
  const t0 = performance.now();
  try {
    session = await ort.InferenceSession.create(file.url, { executionProviders: file.ep, graphOptimizationLevel: "all" });
    usingEP = file.ep[0];
  } catch (e) {
    console.warn(e);
    if (file.ep[0] === "webgpu" && m.files.fp32) { // fall back to CPU/WASM with fp32 if WebGPU init failed
      session = await ort.InferenceSession.create("models/" + m.files.fp32, { executionProviders: ["wasm"] }); usingEP = "wasm";
    } else { toast("Could not load model: " + (e.message || e)); $("mload").style.visibility = "hidden"; return; }
  }
  $("mload").style.visibility = "hidden";
  $("backend").textContent = "backend: " + usingEP; $("backend").className = "chip badge " + (usingEP === "webgpu" ? "ok" : "");
  status(`${FAMILY.find((x) => x.id === id).name} ready (${usingEP}, ${((performance.now() - t0) / 1000).toFixed(1)} s to load)`);
  if (pending) await run(pending);
}

let pending = null;
function letterbox(img) {
  const s = Math.min(H / img.height, W / img.width);
  const nh = Math.max(1, Math.round(img.height * s)), nw = Math.max(1, Math.round(img.width * s));
  const top = Math.floor((H - nh) / 2), left = Math.floor((W - nw) / 2);
  const c = new OffscreenCanvas(W, H), g = c.getContext("2d", { willReadFrequently: true });
  g.filter = "blur(12px)"; g.drawImage(img, 0, 0, W, H); g.filter = "none"; // soft edge-replicate padding
  g.imageSmoothingQuality = "high"; g.drawImage(img, left, top, nw, nh);
  return { data: g.getImageData(0, 0, W, H).data, top, left, nh, nw };
}

async function infer(src) {
  const lb = letterbox(src), n = H * W, x = new Float32Array(3 * n);
  for (let i = 0; i < n; i++) { x[i] = lb.data[4 * i]; x[n + i] = lb.data[4 * i + 1]; x[2 * n + i] = lb.data[4 * i + 2]; }
  const out = await session.run({ image: new ort.Tensor("float32", x, [1, 3, H, W]) });
  return { a: out.alpha.data, lb };
}

export async function matte(img) {
  const t0 = performance.now();
  const { a, lb } = await infer(img);
  const tModel = performance.now() - t0;
  const small = new OffscreenCanvas(lb.nw, lb.nh), sg = small.getContext("2d");
  const im = sg.createImageData(lb.nw, lb.nh);
  for (let y = 0; y < lb.nh; y++) for (let xx = 0; xx < lb.nw; xx++) {
    const v = Math.max(0, Math.min(255, Math.round(a[(y + lb.top) * W + xx + lb.left] * 255)));
    const o = 4 * (y * lb.nw + xx); im.data[o] = im.data[o + 1] = im.data[o + 2] = 255; im.data[o + 3] = v;
  }
  sg.putImageData(im, 0, 0);
  const full = new OffscreenCanvas(img.width, img.height), fg = full.getContext("2d", { willReadFrequently: true });
  fg.imageSmoothingQuality = "high"; fg.drawImage(small, 0, 0, img.width, img.height);
  const alpha = new Float32Array(img.width * img.height), ad = fg.getImageData(0, 0, img.width, img.height).data;
  for (let i = 0; i < alpha.length; i++) alpha[i] = ad[4 * i + 3] / 255;
  last = { img, alpha, ms: performance.now() - t0, model_ms: tModel };
  return last;
}

function boxBlur(src, w, h, ch, r) {
  const tmp = new Float32Array(src.length), out = new Float32Array(src.length), k = 2 * r + 1;
  for (let y = 0; y < h; y++) for (let c = 0; c < ch; c++) {
    let s = 0; const row = y * w;
    for (let i = -r; i <= r; i++) s += src[(row + Math.min(w - 1, Math.max(0, i))) * ch + c];
    for (let x = 0; x < w; x++) {
      tmp[(row + x) * ch + c] = s / k;
      s += src[(row + Math.min(w - 1, x + r + 1)) * ch + c] - src[(row + Math.max(0, x - r)) * ch + c];
    }
  }
  for (let x = 0; x < w; x++) for (let c = 0; c < ch; c++) {
    let s = 0;
    for (let i = -r; i <= r; i++) s += tmp[(Math.min(h - 1, Math.max(0, i)) * w + x) * ch + c];
    for (let y = 0; y < h; y++) {
      out[(y * w + x) * ch + c] = s / k;
      s += tmp[(Math.min(h - 1, y + r + 1) * w + x) * ch + c] - tmp[(Math.max(0, y - r) * w + x) * ch + c];
    }
  }
  return out;
}

export function composite(res, color /* [r,g,b] or null */) {
  const { img, alpha } = res, w = img.width, h = img.height, n = w * h;
  const c = new OffscreenCanvas(w, h), g = c.getContext("2d", { willReadFrequently: true });
  g.drawImage(img, 0, 0);
  const px = g.getImageData(0, 0, w, h), I = new Float32Array(3 * n);
  for (let i = 0; i < n; i++) for (let k = 0; k < 3; k++) I[3 * i + k] = px.data[4 * i + k] / 255;
  let F = I, B = I;
  for (const r of [Math.max(5, Math.round(Math.min(w, h) / 12)), 5]) { // Blur-Fusion (2 passes)
    const Fa = new Float32Array(3 * n), Ba = new Float32Array(3 * n);
    for (let i = 0; i < n; i++) for (let k = 0; k < 3; k++) { Fa[3 * i + k] = F[3 * i + k] * alpha[i]; Ba[3 * i + k] = B[3 * i + k] * (1 - alpha[i]); }
    const ba = boxBlur(alpha, w, h, 1, r), bF = boxBlur(Fa, w, h, 3, r), bB = boxBlur(Ba, w, h, 3, r);
    const Fn = new Float32Array(3 * n), Bn = new Float32Array(3 * n);
    for (let i = 0; i < n; i++) for (let k = 0; k < 3; k++) {
      const f = bF[3 * i + k] / (ba[i] + 1e-5), b = bB[3 * i + k] / (1 - ba[i] + 1e-5);
      Fn[3 * i + k] = Math.min(1, Math.max(0, f + alpha[i] * (I[3 * i + k] - alpha[i] * f - (1 - alpha[i]) * b))); Bn[3 * i + k] = b;
    }
    F = Fn; B = Bn;
  }
  for (let i = 0; i < n; i++) {
    const a = alpha[i];
    if (color) { for (let k = 0; k < 3; k++) px.data[4 * i + k] = Math.round(255 * (a * F[3 * i + k] + (1 - a) * color[k] / 255)); px.data[4 * i + 3] = 255; }
    else { for (let k = 0; k < 3; k++) px.data[4 * i + k] = Math.round(255 * F[3 * i + k]); px.data[4 * i + 3] = Math.round(255 * a); }
  }
  g.putImageData(px, 0, 0);
  return c;
}

// heuristic ID framing identical to nepmatte.infer.id_crop (3:4, 7 % head-room), then resize to 413x531 (35x45 mm @ 300 dpi)
function idCrop(canvas, alpha, color) {
  const w = canvas.width, h = canvas.height; let y0 = h, y1 = -1, x0 = w, x1 = -1;
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) if (alpha[y * w + x] > 0.5) { if (y < y0) y0 = y; if (y > y1) y1 = y; if (x < x0) x0 = x; if (x > x1) x1 = x; }
  if (y1 < 0) return canvas;
  const m = 0.07, ch = (y1 - y0) * (1 + m), cw = ch * 3 / 4, cx = (x0 + x1) / 2, top = y0 - (y1 - y0) * m;
  const out = new OffscreenCanvas(413, 531), g = out.getContext("2d");
  g.fillStyle = color ? `rgb(${color.join(",")})` : "rgba(0,0,0,0)"; if (color) g.fillRect(0, 0, 413, 531);
  g.imageSmoothingQuality = "high"; g.drawImage(canvas, cx - cw / 2, top, cw, ch, 0, 0, 413, 531);
  return out;
}

const hex = (s) => [1, 3, 5].map((i) => parseInt(s.slice(i, i + 2), 16));
let original = null, resultCanvas = null;

function showCompare(orig, res) {
  const stage = $("stage"); stage.innerHTML = "";
  const box = document.createElement("div"); box.className = "cmp";
  const base = document.createElement("canvas"); base.width = res.width; base.height = res.height; base.getContext("2d").drawImage(res, 0, 0);
  base.style.cssText = "width:100%;height:auto;max-height:72vh;object-fit:contain";
  const top = document.createElement("div"); top.className = "top";
  const oc = document.createElement("canvas"); oc.width = res.width; oc.height = res.height;
  const og = oc.getContext("2d");
  // original drawn with the same framing as the result (id-crop aware): when cropped, just show the cropped result vs. plain original scaled to fit
  og.drawImage(orig, 0, 0, orig.width, orig.height, 0, 0, res.width, res.height);
  top.appendChild(oc);
  const bar = document.createElement("div"); bar.className = "bar";
  box.append(base, top, bar); stage.appendChild(box);
  const set = (clientX) => { const r = box.getBoundingClientRect(); const p = Math.max(0, Math.min(1, (clientX - r.left) / r.width)); top.style.clipPath = `inset(0 ${100 - p * 100}% 0 0)`; bar.style.left = p * 100 + "%"; };
  let drag = false;
  box.addEventListener("pointerdown", (e) => { drag = true; box.setPointerCapture(e.pointerId); set(e.clientX); });
  box.addEventListener("pointermove", (e) => drag && set(e.clientX));
  box.addEventListener("pointerup", () => (drag = false));
  resultCanvas = res; $("save").disabled = false;
}

async function render() {
  if (!last) return;
  const col = $("transparent").checked ? null : hex($("color").value);
  let c = composite(last, col);
  if ($("idcrop").checked) c = idCrop(c, last.alpha, col);
  // when cropped the original panel is scaled to the cropped aspect so the slider still lines up
  const tmp = new OffscreenCanvas(c.width, c.height); const tg = tmp.getContext("2d");
  if ($("idcrop").checked) { tg.drawImage(last.img, 0, 0, c.width, c.height); } else tg.drawImage(last.img, 0, 0, c.width, c.height);
  showCompare(tmp, c);
  $("timing").textContent = `${last.ms.toFixed(0)} ms · model ${last.model_ms.toFixed(0)} ms`; $("timing").className = "chip badge ok";
  status(`${last.img.width}×${last.img.height} · ${FAMILY.find((x) => x.id === cur).name} on ${usingEP}`);
}

async function run(bmp) {
  if (!session) { pending = bmp; toast("Pick a model first (it will run as soon as it loads)"); return; }
  pending = null; status("matting…");
  const s = Math.min(1, MAX_SIDE / Math.max(bmp.width, bmp.height));
  let src = bmp;
  if (s < 1) { const c = new OffscreenCanvas(Math.round(bmp.width * s), Math.round(bmp.height * s)); const g = c.getContext("2d"); g.imageSmoothingQuality = "high"; g.drawImage(bmp, 0, 0, c.width, c.height); src = await createImageBitmap(c); }
  await new Promise((r) => setTimeout(r, 20));
  await matte(src); await render();
}

async function onFile(f) {
  if (!f) return;
  const bmp = await createImageBitmap(f, { imageOrientation: "from-image" });
  if (!session) {
    const first = FAMILY.find((x) => entry(x.id) && fileFor(entry(x.id)) && x.fam === fam) || FAMILY.find((x) => entry(x.id) && fileFor(entry(x.id)));
    if (!first) { toast("No model is published yet - training is in progress, check Live training."); return; }
    pending = bmp; await selectModel(first.id); return;
  }
  await run(bmp);
}

async function benchmark() {
  if (!session) { toast("Pick a model first"); return; }
  const x = new ort.Tensor("float32", Float32Array.from({ length: 3 * H * W }, () => Math.random() * 255), [1, 3, H, W]);
  $("benchout").textContent = "benchmarking…";
  for (let i = 0; i < 2; i++) await session.run({ image: x });
  const ts = []; for (let i = 0; i < 12; i++) { const t = performance.now(); await session.run({ image: x }); ts.push(performance.now() - t); }
  ts.sort((a, b) => a - b);
  $("benchout").textContent = `median ${ts[6].toFixed(1)} ms · best ${ts[0].toFixed(1)} ms · ≈ ${(1000 / ts[6]).toFixed(1)} img/s on ${usingEP} (${W}×${H}, model only)`;
}

// ---- wiring ---------------------------------------------------------------------------------
$("file").addEventListener("change", (e) => onFile(e.target.files[0]));
$("camfile").addEventListener("change", (e) => onFile(e.target.files[0]));
$("cam").onclick = () => $("camfile").click();
$("bench").onclick = benchmark;
const drop = $("drop");
["dragenter", "dragover"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add("over"); }));
["dragleave", "drop"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.remove("over"); }));
drop.addEventListener("drop", (e) => onFile(e.dataTransfer.files[0]));
window.addEventListener("paste", (e) => { const f = [...(e.clipboardData?.files || [])][0]; if (f) onFile(f); });
document.querySelectorAll("#fam button").forEach((b) => (b.onclick = () => { fam = b.dataset.f; document.querySelectorAll("#fam button").forEach((x) => x.classList.toggle("sel", x === b)); renderModels(); }));
document.querySelectorAll("#sw .swatch").forEach((b) => (b.onclick = () => { $("color").value = b.dataset.c; $("transparent").checked = false; document.querySelectorAll("#sw .swatch").forEach((x) => x.classList.toggle("sel", x === b)); render(); }));
$("color").addEventListener("input", () => { $("transparent").checked = false; render(); });
$("transparent").addEventListener("change", render);
$("idcrop").addEventListener("change", render);
$("save").onclick = async () => {
  if (!resultCanvas) return;
  const blob = await resultCanvas.convertToBlob({ type: "image/png" });
  const a = document.createElement("a"); a.download = "id-photo.png"; a.href = URL.createObjectURL(blob); a.click();
};
$("backend").textContent = "backend: " + (hasWebGPU ? "webgpu (available)" : "wasm");
loadManifest().then(() => { const f = FAMILY.find((x) => entry(x.id) && fileFor(entry(x.id)) && x.fam === fam); if (f) selectModel(f.id); });
setInterval(loadManifest, 10 * 60 * 1000);
