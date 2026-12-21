// NepMatte v2 web demo - fully on-device (ONNX Runtime Web: WebGPU if available, else WASM/SIMD/threads).
// Mirrors nepmatte/infer.py: letterbox -> model -> crop -> upsample -> Blur-Fusion foreground -> flat colour -> optional ID crop.
import * as ort from "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.22.0/dist/ort.webgpu.min.mjs";
import { MAX_WORK_SIDE, decodeBoundedImage } from "./image-guard.js";

ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.22.0/dist/";
ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 2) : 1;

const $ = (id) => document.getElementById(id);
const MAX_SIDE = MAX_WORK_SIDE; // process at most this many px on the long side (keeps Blur-Fusion fast on phones)

// NepMatte v2 family; availability + metrics come from models/manifest.json.
const FAMILY = [
  { id: "v5_s1", name: "NepMatte v5 S1", fam: "S", target: "Ultra-fast · 9:16 portrait sharp-edge for phones", params: 1.5, hw: [640, 384] },
  { id: "v6_s2", name: "NepMatte v6 S2", fam: "S", target: "Balanced · 148M dual-teacher WiSE-FT for laptops", params: 7.5, hw: [640, 384] },
  { id: "v4_dinov2_s", name: "NepMatte v4 DINOv2-S", fam: "L", target: "DINOv2 ViT-S/14 · OOD & dark-on-dark", params: 26.4, hw: [768, 576] },
  { id: "v6_pro", name: "NepMatte v6 Pro", fam: "L", target: "Flagship · 148M dual-teacher all-time record studio", params: 50.3, hw: [768, 576] },
];
let manifest = { models: [] };
let fam = "S", cur = null, session = null, H = 512, W = 384, last = null, usingEP = "wasm";
const hasWebGPU = !!navigator.gpu;

function toast(t, ms = 3200) { const s = $("snack"); s.textContent = t; s.classList.add("show"); clearTimeout(toast.t); toast.t = setTimeout(() => s.classList.remove("show"), ms); }
function status(t) { $("status").textContent = t; }

function entry(id) { return manifest.models.find((m) => m.id === id); }
function resolveUrl(u) { return /^https?:\/\//i.test(u) ? u : "models/" + u; }
function fileFor(m) { // choose the artefact for the current backend
  if (!m || !m.files) return null;
  if (hasWebGPU && m.files.fp16) return { url: resolveUrl(m.files.fp16), ep: ["webgpu", "wasm"], kind: "fp16" };
  if (m.files.fp32) return { url: resolveUrl(m.files.fp32), ep: ["wasm"], kind: "fp32" };
  if (m.files.fp16) return { url: resolveUrl(m.files.fp16), ep: ["wasm"], kind: "fp16" };
  return null;
}

async function loadManifest() {
  try { manifest = await (await fetch("models/manifest.json?" + Date.now())).json(); } catch { manifest = { models: [] }; }
  renderModels(); renderTable();
}

function mk(tag, cls, text) {
  const el = document.createElement(tag);
  if (cls) el.className = cls;
  if (text !== undefined) el.textContent = String(text);
  return el;
}

function renderModels() {
  const box = $("models"); box.replaceChildren();
  for (const f of FAMILY.filter((x) => x.fam === fam)) {
    const m = entry(f.id), file = fileFor(m);
    const b = document.createElement("button");
    b.className = "mcard" + (cur === f.id ? " sel" : ""); b.disabled = !file;
    const state = !m ? "not published" : !file ? "unavailable" : m.status === "final" ? "final" : `v2 preview · step ${m.step ?? "?"}`;
    const mb = m && file ? (m.sizes?.[file.kind] ?? m.mb) : m?.mb;
    const hdr = mk("div", "row");
    hdr.append(mk("span", "nm", f.name), mk("span", "spacer"), mk("span", `chip badge ${m ? "ok" : "warn"}`, state));
    const meta = mk("div", "row muted");
    meta.append(mk("span", "", `${f.params}M params`), mk("span", "", "·"), mk("span", "", `${f.hw[0]}×${f.hw[1]}`));
    if (mb) meta.append(mk("span", "", "·"), mk("span", "", `${mb} MB (${file?.kind ?? "onnx"})`));
    b.append(hdr, mk("div", "muted", f.target), meta);
    b.onclick = () => selectModel(f.id);
    box.appendChild(b);
  }
}

function renderTable() {
  const tb = document.querySelector("#mtable tbody"); tb.replaceChildren();
  for (const f of FAMILY) {
    const m = entry(f.id);
    const mad = m && (m.ood_mad ?? m.mad);
    const madNum = mad != null ? Number(mad) : NaN;
    const tr = document.createElement("tr");
    const tdName = document.createElement("td");
    tdName.appendChild(mk("b", "", f.name));
    const weights = m && m.files ? Object.entries(m.files).map(([k]) => `${k} ${m.sizes?.[k] ?? "?"} MB`).join(" · ") : "—";
    tr.append(
      tdName,
      mk("td", "", f.target),
      mk("td", "mono", `${f.params} M`),
      mk("td", "mono", `${f.hw[0]}×${f.hw[1]}`),
      mk("td", "mono", weights),
      mk("td", "", m ? (m.status === "final" ? "final" : "v2 preview") : "queued"),
      mk("td", "mono", isFinite(madNum) ? madNum.toFixed(2) + " ×10⁻³" : "—"),
    );
    tb.appendChild(tr);
  }
}

async function selectModel(id) {
  const m = entry(id), file = fileFor(m); if (!file) return;
  cur = id; renderModels(); session = null;
  const hw = FAMILY.find((x) => x.id === id).hw; H = m.hw ? m.hw[0] : hw[0]; W = m.hw ? m.hw[1] : hw[1];
  $("mload").style.visibility = "visible"; status(`loading ${FAMILY.find((x) => x.id === id).name} (${file.kind}) …`);
  const t0 = performance.now();
  try {
    session = await ort.InferenceSession.create(file.url, { executionProviders: file.ep, graphOptimizationLevel: "all" });
    usingEP = file.ep[0];
  } catch (e) {
    console.warn(e);
    if (file.ep[0] === "webgpu" && m.files.fp32) { // fall back to CPU/WASM with fp32 if WebGPU init failed
      session = await ort.InferenceSession.create(resolveUrl(m.files.fp32), { executionProviders: ["wasm"] }); usingEP = "wasm";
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

function clearMatteCache(res) {
  if (!res) return;
  res.srcImg = null;
  res.rgba = null;
  res.rgb = null;
  res.luma = null;
  res.rawAlpha = null;
  res.alpha = null;
  res.snappedAlpha = null;
  res.edits = null;
  res.undoStack = null;
  res.fg = null;
  res.fgImg = null;
  res.fgAlpha = null;
  res.compositeCanvas = null;
  res.displayCanvas = null;
  res.origPreviewCanvas = null;
}

function extractSourceBuffers(img) {
  const w = img.width, h = img.height, n = w * h;
  const c = new OffscreenCanvas(w, h), g = c.getContext("2d", { willReadFrequently: true });
  g.drawImage(img, 0, 0);
  const rgba = g.getImageData(0, 0, w, h).data;
  const rgb = new Float32Array(3 * n), luma = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const o = 4 * i, r = rgba[o], gr = rgba[o + 1], b = rgba[o + 2];
    rgb[3 * i] = r / 255;
    rgb[3 * i + 1] = gr / 255;
    rgb[3 * i + 2] = b / 255;
    luma[i] = (0.299 * r + 0.587 * gr + 0.114 * b) / 255;
  }
  return { rgba, rgb, luma };
}

function ensureSourceBuffers(res) {
  if (res.rgb && res.luma && res.rgba && res.srcImg === res.img) return res;
  const { rgba, rgb, luma } = extractSourceBuffers(res.img);
  res.srcImg = res.img;
  res.rgba = rgba;
  res.rgb = rgb;
  res.luma = luma;
  return res;
}

export async function matte(img) {
  const t0 = performance.now();
  const { a, lb } = await infer(img);
  const tModel = performance.now() - t0;
  if (colorRafId) { cancelAnimationFrame(colorRafId); colorRafId = 0; }
  if (last?.img && last.img !== img && typeof last.img.close === "function") last.img.close();
  clearMatteCache(last);
  last = null;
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
  const rawAlpha = new Float32Array(alpha);
  const { rgba, rgb, luma } = extractSourceBuffers(img);
  last = {
    img,
    srcImg: img,
    rgba,
    rgb,
    luma,
    rawAlpha,
    snappedAlpha: null,
    alpha,
    alphaVersion: 0,
    edits: null,
    undoStack: [],
    fg: null,
    fgImg: null,
    fgAlpha: null,
    fgVersion: -1,
    compositeCanvas: null,
    displayCanvas: null,
    origPreviewCanvas: null,
    dirty: { alpha: true, fg: true, color: true, crop: true, tool: true },
    ms: performance.now() - t0,
    model_ms: tModel,
  };
  return last;
}

// Fast O(N) RGB-Guided Filter applied smoothly to boundary bands to snap low-res matte to full-res RGB edges
function applyGuidedSnap(img, srcAlpha, cachedLuma = null) {
  const w = img.width, h = img.height, n = w * h;
  let I = cachedLuma;
  if (!I) {
    const c = new OffscreenCanvas(w, h), g = c.getContext("2d", { willReadFrequently: true });
    g.drawImage(img, 0, 0);
    const d = g.getImageData(0, 0, w, h).data;
    I = new Float32Array(n);
    for (let i = 0; i < n; i++) I[i] = (0.299 * d[4 * i] + 0.587 * d[4 * i + 1] + 0.114 * d[4 * i + 2]) / 255;
  }
  const r = Math.max(3, Math.min(8, Math.round(Math.min(w, h) / 180)));
  const eps = 1e-4;
  const meanI = boxBlur(I, w, h, 1, r);
  const meanP = boxBlur(srcAlpha, w, h, 1, r);
  const II = new Float32Array(n), IP = new Float32Array(n);
  for (let i = 0; i < n; i++) { II[i] = I[i] * I[i]; IP[i] = I[i] * srcAlpha[i]; }
  const corrI = boxBlur(II, w, h, 1, r);
  const corrIP = boxBlur(IP, w, h, 1, r);
  const a = new Float32Array(n), b = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const varI = Math.max(0, corrI[i] - meanI[i] * meanI[i]);
    const covIP = corrIP[i] - meanI[i] * meanP[i];
    a[i] = covIP / (varI + eps);
    b[i] = meanP[i] - a[i] * meanI[i];
  }
  const meanA = boxBlur(a, w, h, 1, r);
  const meanB = boxBlur(b, w, h, 1, r);
  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const p = srcAlpha[i];
    const q = Math.min(1, Math.max(0, meanA[i] * I[i] + meanB[i]));
    const band = Math.min(1, 4.0 * p * (1.0 - p) * 1.35);
    out[i] = p * (1.0 - band) + q * band;
  }
  return out;
}

function rebuildAlpha() {
  if (!last) return;
  const snap = $("edgesnap")?.checked;
  let srcBase = last.rawAlpha;
  if (snap) {
    if (!last.snappedAlpha) {
      const { luma } = ensureSourceBuffers(last);
      last.snappedAlpha = applyGuidedSnap(last.img, last.rawAlpha, luma);
    }
    srcBase = last.snappedAlpha;
  }
  const base = new Float32Array(srcBase);
  if (last.edits) {
    for (let i = 0; i < base.length; i++) {
      const e = last.edits[i];
      if (e >= 0) base[i] = e;
    }
  }
  last.alpha = base;
  last.alphaVersion = (last.alphaVersion ?? 0) + 1;
  const hasEdits = !!(last.undoStack && last.undoStack.length > 0);
  if ($("undo")) $("undo").disabled = !hasEdits;
  if ($("resetmask")) $("resetmask").disabled = !hasEdits;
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

function computeForeground(I, alpha, w, h) {
  const n = w * h;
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
  return F;
}

export function composite(res, color /* [r,g,b] or null */) {
  const { img, alpha } = res, w = img.width, h = img.height, n = w * h;
  const alphaVer = res.alphaVersion ?? 0;
  let F = res.fg;
  if (!F || res.fgImg !== img || res.fgAlpha !== alpha || res.fgVersion !== alphaVer) {
    const I = ensureSourceBuffers(res).rgb;
    F = computeForeground(I, alpha, w, h);
    res.fg = F;
    res.fgImg = img;
    res.fgAlpha = alpha;
    res.fgVersion = alphaVer;
  }
  const c = new OffscreenCanvas(w, h), g = c.getContext("2d", { willReadFrequently: true });
  const px = g.createImageData(w, h);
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
let resultCanvas = null;
let toolMode = "compare";
let colorRafId = 0;
let stageBox = null, stageBase = null, stageOverlayAbort = null, stageOverlayCanvas = null;

function paintStroke(x0, y0, x1, y1, radiusPx, val) {
  if (!last) return;
  const w = last.img.width, h = last.img.height;
  if (!last.edits) {
    last.edits = new Float32Array(w * h);
    last.edits.fill(-1);
  }
  const dist = Math.hypot(x1 - x0, y1 - y0);
  const steps = Math.max(1, Math.ceil(dist / Math.max(2, radiusPx * 0.35)));
  const r2 = radiusPx * radiusPx;
  const inner = radiusPx * 0.65;
  for (let s = 0; s <= steps; s++) {
    const cx = x0 + (x1 - x0) * (s / steps);
    const cy = y0 + (y1 - y0) * (s / steps);
    const minX = Math.max(0, Math.floor(cx - radiusPx)), maxX = Math.min(w - 1, Math.ceil(cx + radiusPx));
    const minY = Math.max(0, Math.floor(cy - radiusPx)), maxY = Math.min(h - 1, Math.ceil(cy + radiusPx));
    for (let y = minY; y <= maxY; y++) {
      const dy = y - cy;
      for (let x = minX; x <= maxX; x++) {
        const dx = x - cx, d2 = dx * dx + dy * dy;
        if (d2 > r2) continue;
        const idx = y * w + x;
        const d = Math.sqrt(d2);
        const wgt = d <= inner ? 1.0 : Math.max(0, 1.0 - (d - inner) / Math.max(1e-3, radiusPx - inner));
        const curA = last.edits[idx] >= 0 ? last.edits[idx] : last.alpha[idx];
        last.edits[idx] = curA * (1 - wgt) + val * wgt;
        last.alpha[idx] = last.edits[idx];
      }
    }
  }
}

function rebuildStageOverlay(orig, res) {
  if (!stageBox || !stageBase) return;
  if (stageOverlayAbort) stageOverlayAbort.abort();
  stageOverlayAbort = new AbortController();
  const { signal } = stageOverlayAbort;
  while (stageBox.children.length > 1) stageBox.removeChild(stageBox.lastChild);
  stageOverlayCanvas = null;
  stageBox.style.touchAction = "";
  stageBox.style.cursor = "";

  if (toolMode === "compare") {
    const top = document.createElement("div"); top.className = "top";
    const oc = document.createElement("canvas"); oc.width = res.width; oc.height = res.height;
    oc.getContext("2d").drawImage(orig, 0, 0, orig.width, orig.height, 0, 0, res.width, res.height);
    top.appendChild(oc);
    const bar = document.createElement("div"); bar.className = "bar";
    stageBox.append(top, bar);
    const set = (clientX) => { const r = stageBox.getBoundingClientRect(); const p = Math.max(0, Math.min(1, (clientX - r.left) / r.width)); top.style.clipPath = `inset(0 ${100 - p * 100}% 0 0)`; bar.style.left = p * 100 + "%"; };
    let drag = false;
    stageBox.addEventListener("pointerdown", (e) => { drag = true; stageBox.setPointerCapture(e.pointerId); set(e.clientX); }, { signal });
    stageBox.addEventListener("pointermove", (e) => drag && set(e.clientX), { signal });
    stageBox.addEventListener("pointerup", () => (drag = false), { signal });
  } else {
    stageBox.style.touchAction = "none";
    stageBox.style.cursor = "crosshair";
    const ov = document.createElement("canvas"); ov.width = stageBase.width; ov.height = stageBase.height;
    ov.style.cssText = "position:absolute;inset:0;width:100%;height:100%;pointer-events:none";
    stageBox.appendChild(ov);
    stageOverlayCanvas = ov;
    const og = ov.getContext("2d");
    const toImgXY = (e) => {
      const r = stageBase.getBoundingClientRect();
      return [(e.clientX - r.left) * (stageBase.width / r.width), (e.clientY - r.top) * (stageBase.height / r.height)];
    };
    let painting = false, lx = 0, ly = 0;
    stageBox.addEventListener("pointerdown", (e) => {
      if (!last) return;
      if ($("idcrop").checked) { toast("Turn off ID crop while using the touch-up brush"); return; }
      painting = true; stageBox.setPointerCapture(e.pointerId);
      const snap = last.edits ? new Float32Array(last.edits) : null;
      last.undoStack.push(snap);
      if (last.undoStack.length > 15) last.undoStack.shift();
      const [x, y] = toImgXY(e); lx = x; ly = y;
      const rad = Number($("bsize").value) * (stageBase.width / Math.max(300, stageBase.getBoundingClientRect().width));
      paintStroke(x, y, x, y, rad, toolMode === "erase" ? 0 : 1);
      og.fillStyle = toolMode === "erase" ? "rgba(255,80,100,0.45)" : "rgba(80,220,130,0.45)";
      og.beginPath(); og.arc(x, y, rad, 0, Math.PI * 2); og.fill();
    }, { signal });
    stageBox.addEventListener("pointermove", (e) => {
      if (!painting) return;
      const [x, y] = toImgXY(e);
      const rad = Number($("bsize").value) * (stageBase.width / Math.max(300, stageBase.getBoundingClientRect().width));
      paintStroke(lx, ly, x, y, rad, toolMode === "erase" ? 0 : 1);
      og.strokeStyle = toolMode === "erase" ? "rgba(255,80,100,0.45)" : "rgba(80,220,130,0.45)";
      og.lineWidth = rad * 2; og.lineCap = "round";
      og.beginPath(); og.moveTo(lx, ly); og.lineTo(x, y); og.stroke();
      lx = x; ly = y;
    }, { signal });
    stageBox.addEventListener("pointerup", () => {
      if (!painting) return;
      painting = false;
      $("undo").disabled = false; $("resetmask").disabled = false;
      render("fg");
    }, { signal });
  }
}

function showCompare(orig, res, { updateBase = true, updateOverlay = true } = {}) {
  const stage = $("stage");
  const needMount = !stageBox || !stageBase || stageBox.parentNode !== stage;
  let sizeChanged = false;
  if (needMount) {
    stage.replaceChildren();
    stageBox = document.createElement("div"); stageBox.className = "cmp";
    stageBase = document.createElement("canvas");
    stageBase.style.cssText = "width:100%;height:auto;max-height:72vh;object-fit:contain;display:block";
    stageBox.appendChild(stageBase);
    stage.appendChild(stageBox);
    sizeChanged = true;
  }
  if (updateBase || needMount) {
    if (stageBase.width !== res.width || stageBase.height !== res.height) {
      stageBase.width = res.width;
      stageBase.height = res.height;
      sizeChanged = true;
    }
    const bg = stageBase.getContext("2d");
    bg.clearRect(0, 0, stageBase.width, stageBase.height);
    bg.drawImage(res, 0, 0);
  }
  if (updateOverlay || sizeChanged || needMount) {
    rebuildStageOverlay(orig, res);
  } else if (stageOverlayCanvas && updateBase) {
    stageOverlayCanvas.getContext("2d").clearRect(0, 0, stageOverlayCanvas.width, stageOverlayCanvas.height);
  }
  resultCanvas = res; $("save").disabled = false;
}

function scheduleColorRender() {
  if (!last) return;
  last.dirty.color = true;
  if (colorRafId) return;
  colorRafId = requestAnimationFrame(() => {
    colorRafId = 0;
    render();
  });
}

async function render(stage = null) {
  if (!last) return;
  if (colorRafId) { cancelAnimationFrame(colorRafId); colorRafId = 0; }
  const dirty = last.dirty || (last.dirty = { alpha: true, fg: true, color: true, crop: true, tool: true });
  if (stage === "alpha" || stage === "fg" || stage === "color" || stage === "crop" || stage === "tool") {
    dirty[stage] = true;
  }
  const col = $("transparent").checked ? null : hex($("color").value);
  let updateBase = false;
  let updateOverlay = false;

  if (dirty.alpha) {
    rebuildAlpha();
    dirty.alpha = false;
    dirty.fg = true;
  }
  if (dirty.fg) {
    last.alphaVersion = (last.alphaVersion ?? 0) + 1;
    last.fg = null;
    last.fgImg = null;
    last.fgAlpha = null;
    last.fgVersion = -1;
    dirty.fg = false;
    dirty.color = true;
  }
  if (dirty.color || !last.compositeCanvas) {
    last.compositeCanvas = composite(last, col);
    dirty.color = false;
    dirty.crop = true;
  }
  if (dirty.crop || !last.displayCanvas) {
    const prevW = last.displayCanvas?.width ?? 0;
    const prevH = last.displayCanvas?.height ?? 0;
    const c = $("idcrop").checked ? idCrop(last.compositeCanvas, last.alpha, col) : last.compositeCanvas;
    last.displayCanvas = c;
    if (!last.origPreviewCanvas || last.origPreviewCanvas.width !== c.width || last.origPreviewCanvas.height !== c.height) {
      const tmp = new OffscreenCanvas(c.width, c.height);
      const tg = tmp.getContext("2d");
      tg.drawImage(last.img, 0, 0, c.width, c.height);
      last.origPreviewCanvas = tmp;
    }
    if (prevW !== c.width || prevH !== c.height) updateOverlay = true;
    updateBase = true;
    dirty.crop = false;
  }
  if (dirty.tool) {
    updateOverlay = true;
    dirty.tool = false;
  }
  if (updateBase || updateOverlay) {
    showCompare(last.origPreviewCanvas, last.displayCanvas, { updateBase, updateOverlay });
  }
  $("timing").textContent = `${last.ms.toFixed(0)} ms · model ${last.model_ms.toFixed(0)} ms`; $("timing").className = "chip badge ok";
  const modelName = FAMILY.find((x) => x.id === cur)?.name ?? "NepMatte";
  status(`${last.img.width}×${last.img.height} · ${modelName} on ${usingEP}${toolMode !== "compare" ? " · " + toolMode + " brush active" : ""}`);
}

async function run(bmp) {
  if (!session) {
    if (pending && pending !== bmp && typeof pending.close === "function") pending.close();
    pending = bmp;
    toast("Pick a model first (it will run as soon as it loads)");
    return;
  }
  pending = null; status("matting…");
  const s = Math.min(1, MAX_SIDE / Math.max(bmp.width, bmp.height));
  let src = bmp;
  if (s < 1) {
    const c = new OffscreenCanvas(Math.max(1, Math.round(bmp.width * s)), Math.max(1, Math.round(bmp.height * s)));
    const g = c.getContext("2d");
    g.imageSmoothingQuality = "high";
    g.drawImage(bmp, 0, 0, c.width, c.height);
    if (typeof bmp.close === "function") bmp.close();
    src = await createImageBitmap(c);
  }
  await new Promise((r) => setTimeout(r, 20));
  await matte(src); await render("alpha");
}

async function onFile(f) {
  if (!f) return;
  let bmp;
  try {
    bmp = await decodeBoundedImage(f, { maxWorkSide: MAX_SIDE });
  } catch (err) {
    toast(err?.message || "Could not load image.");
    return;
  }
  if (!session) {
    const first = FAMILY.find((x) => entry(x.id) && fileFor(entry(x.id)) && x.fam === fam) || FAMILY.find((x) => entry(x.id) && fileFor(entry(x.id)));
    if (!first) {
      if (typeof bmp.close === "function") bmp.close();
      toast("No model is published yet.");
      return;
    }
    if (pending && pending !== bmp && typeof pending.close === "function") pending.close();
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
document.querySelectorAll("#sw .swatch").forEach((b) => (b.onclick = () => { $("color").value = b.dataset.c; $("transparent").checked = false; document.querySelectorAll("#sw .swatch").forEach((x) => x.classList.toggle("sel", x === b)); render("color"); }));
$("color").addEventListener("input", () => { $("transparent").checked = false; scheduleColorRender(); });
$("transparent").addEventListener("change", () => render("color"));
$("idcrop").addEventListener("change", () => render("crop"));
$("edgesnap").addEventListener("change", () => render("alpha"));
document.querySelectorAll("#toolmode button").forEach((b) => (b.onclick = () => {
  toolMode = b.dataset.m;
  document.querySelectorAll("#toolmode button").forEach((x) => x.classList.toggle("sel", x === b));
  $("bsizewrap").style.display = toolMode === "compare" ? "none" : "inline-flex";
  if (last) render("tool");
}));
$("undo").onclick = () => {
  if (!last || !last.undoStack.length) return;
  last.edits = last.undoStack.pop();
  render("alpha");
};
$("resetmask").onclick = () => {
  if (!last) return;
  last.edits = null; last.undoStack = [];
  render("alpha");
};
$("save").onclick = async () => {
  if (!resultCanvas) return;
  const blob = await resultCanvas.convertToBlob({ type: "image/png" });
  const a = document.createElement("a"); a.download = "nepmatte-cutout.png"; a.href = URL.createObjectURL(blob); a.click();
};
$("backend").textContent = "backend: " + (hasWebGPU ? "webgpu (available)" : "wasm");
loadManifest().then(() => { const f = FAMILY.find((x) => entry(x.id) && fileFor(entry(x.id)) && x.fam === fam); if (f) selectModel(f.id); });
