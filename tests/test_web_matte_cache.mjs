import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, "..");

// ---- Reference uncached math (original main.js) ----
function refBoxBlur(src, w, h, ch, r) {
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

function refApplyGuidedSnap(rgba, w, h, srcAlpha) {
  const n = w * h;
  const I = new Float32Array(n);
  for (let i = 0; i < n; i++) I[i] = (0.299 * rgba[4 * i] + 0.587 * rgba[4 * i + 1] + 0.114 * rgba[4 * i + 2]) / 255;
  const r = Math.max(3, Math.min(8, Math.round(Math.min(w, h) / 180)));
  const eps = 1e-4;
  const meanI = refBoxBlur(I, w, h, 1, r);
  const meanP = refBoxBlur(srcAlpha, w, h, 1, r);
  const II = new Float32Array(n), IP = new Float32Array(n);
  for (let i = 0; i < n; i++) { II[i] = I[i] * I[i]; IP[i] = I[i] * srcAlpha[i]; }
  const corrI = refBoxBlur(II, w, h, 1, r);
  const corrIP = refBoxBlur(IP, w, h, 1, r);
  const a = new Float32Array(n), b = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const varI = Math.max(0, corrI[i] - meanI[i] * meanI[i]);
    const covIP = corrIP[i] - meanI[i] * meanP[i];
    a[i] = covIP / (varI + eps);
    b[i] = meanP[i] - a[i] * meanI[i];
  }
  const meanA = refBoxBlur(a, w, h, 1, r);
  const meanB = refBoxBlur(b, w, h, 1, r);
  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const p = srcAlpha[i];
    const q = Math.min(1, Math.max(0, meanA[i] * I[i] + meanB[i]));
    const band = Math.min(1, 4.0 * p * (1.0 - p) * 1.35);
    out[i] = p * (1.0 - band) + q * band;
  }
  return out;
}

function refCompositeRgba(rgba, w, h, alpha, color) {
  const n = w * h;
  const I = new Float32Array(3 * n);
  for (let i = 0; i < n; i++) for (let k = 0; k < 3; k++) I[3 * i + k] = rgba[4 * i + k] / 255;
  let F = I, B = I;
  for (const r of [Math.max(5, Math.round(Math.min(w, h) / 12)), 5]) {
    const Fa = new Float32Array(3 * n), Ba = new Float32Array(3 * n);
    for (let i = 0; i < n; i++) for (let k = 0; k < 3; k++) { Fa[3 * i + k] = F[3 * i + k] * alpha[i]; Ba[3 * i + k] = B[3 * i + k] * (1 - alpha[i]); }
    const ba = refBoxBlur(alpha, w, h, 1, r), bF = refBoxBlur(Fa, w, h, 3, r), bB = refBoxBlur(Ba, w, h, 3, r);
    const Fn = new Float32Array(3 * n), Bn = new Float32Array(3 * n);
    for (let i = 0; i < n; i++) for (let k = 0; k < 3; k++) {
      const f = bF[3 * i + k] / (ba[i] + 1e-5), b = bB[3 * i + k] / (1 - ba[i] + 1e-5);
      Fn[3 * i + k] = Math.min(1, Math.max(0, f + alpha[i] * (I[3 * i + k] - alpha[i] * f - (1 - alpha[i]) * b))); Bn[3 * i + k] = b;
    }
    F = Fn; B = Bn;
  }
  const out = new Uint8ClampedArray(4 * n);
  for (let i = 0; i < n; i++) {
    const a = alpha[i];
    if (color) { for (let k = 0; k < 3; k++) out[4 * i + k] = Math.round(255 * (a * F[3 * i + k] + (1 - a) * color[k] / 255)); out[4 * i + 3] = 255; }
    else { for (let k = 0; k < 3; k++) out[4 * i + k] = Math.round(255 * F[3 * i + k]); out[4 * i + 3] = Math.round(255 * a); }
  }
  return out;
}

// ---- Minimal DOM & OffscreenCanvas harness ----
class FakeImageData {
  constructor(w, h, data) {
    this.width = w;
    this.height = h;
    this.data = data || new Uint8ClampedArray(w * h * 4);
  }
}

class FakeContext2D {
  constructor(canvas) {
    this.canvas = canvas;
    this.filter = "none";
    this.imageSmoothingQuality = "high";
    this.fillStyle = "#000";
    this.strokeStyle = "#000";
    this.lineWidth = 1;
    this.lineCap = "butt";
  }
  createImageData(w, h) { return new FakeImageData(w, h); }
  putImageData(im) {
    this.canvas._data = new Uint8ClampedArray(im.data);
  }
  getImageData(x, y, w, h) {
    return new FakeImageData(w, h, new Uint8ClampedArray(this.canvas._data));
  }
  clearRect() {
    this.canvas._data.fill(0);
    this.canvas._clearCount = (this.canvas._clearCount || 0) + 1;
  }
  fillRect() {}
  beginPath() {}
  arc() {}
  moveTo() {}
  lineTo() {}
  fill() {}
  stroke() {}
  drawImage(src, ...args) {
    this.canvas._drawCount = (this.canvas._drawCount || 0) + 1;
    const dstW = this.canvas.width, dstH = this.canvas.height;
    const srcW = src.width, srcH = src.height;
    const srcData = src._data;
    if (!srcData) return;
    if (args.length <= 4 && dstW === srcW && dstH === srcH) {
      this.canvas._data.set(srcData);
      return;
    }
    // Nearest-neighbor resample for synthetic tests (letterbox / upsample / idCrop)
    const dst = this.canvas._data;
    for (let y = 0; y < dstH; y++) {
      const sy = Math.min(srcH - 1, Math.floor((y * srcH) / dstH));
      for (let x = 0; x < dstW; x++) {
        const sx = Math.min(srcW - 1, Math.floor((x * srcW) / dstW));
        const so = 4 * (sy * srcW + sx), doff = 4 * (y * dstW + x);
        dst[doff] = srcData[so];
        dst[doff + 1] = srcData[so + 1];
        dst[doff + 2] = srcData[so + 2];
        dst[doff + 3] = srcData[so + 3];
      }
    }
  }
}

class FakeOffscreenCanvas {
  constructor(w, h) {
    this._width = w;
    this._height = h;
    this._data = new Uint8ClampedArray(w * h * 4);
    this._ctx = new FakeContext2D(this);
  }
  get width() { return this._width; }
  set width(v) { this._width = v; this._data = new Uint8ClampedArray(this._width * this._height * 4); }
  get height() { return this._height; }
  set height(v) { this._height = v; this._data = new Uint8ClampedArray(this._width * this._height * 4); }
  getContext() { return this._ctx; }
  async convertToBlob() { return new Blob(); }
}

class FakeElement {
  constructor(tag = "div", id = "") {
    this.tagName = tag.toUpperCase();
    this.id = id;
    this.className = "";
    this.dataset = {};
    this.style = {};
    this.disabled = false;
    this.checked = false;
    this.value = "";
    this.textContent = "";
    this.children = [];
    this.parentNode = null;
    this._listeners = new Map();
    this._width = 0;
    this._height = 0;
    this._data = new Uint8ClampedArray(0);
    this._ctx = new FakeContext2D(this);
    this.classList = {
      _set: new Set(),
      add: (c) => this.classList._set.add(c),
      remove: (c) => this.classList._set.delete(c),
      toggle: (c, force) => {
        if (force === undefined) {
          if (this.classList._set.has(c)) this.classList._set.delete(c);
          else this.classList._set.add(c);
        } else if (force) this.classList._set.add(c);
        else this.classList._set.delete(c);
      },
      contains: (c) => this.classList._set.has(c),
    };
  }
  get width() { return this._width; }
  set width(v) { this._width = v; this._data = new Uint8ClampedArray(this._width * this._height * 4); }
  get height() { return this._height; }
  set height(v) { this._height = v; this._data = new Uint8ClampedArray(this._width * this._height * 4); }
  get lastChild() { return this.children[this.children.length - 1] || null; }
  set innerHTML(v) { if (v === "") { for (const c of this.children) c.parentNode = null; this.children = []; } }
  replaceChildren(...nodes) { for (const c of this.children) c.parentNode = null; this.children = []; this.append(...nodes); }
  getContext() { return this._ctx; }
  getBoundingClientRect() { return { left: 0, top: 0, width: Math.max(300, this._width || 300), height: Math.max(300, this._height || 300) }; }
  setPointerCapture() {}
  appendChild(child) { child.parentNode = this; this.children.push(child); return child; }
  append(...nodes) { for (const n of nodes) this.appendChild(n); }
  removeChild(child) {
    const idx = this.children.indexOf(child);
    if (idx >= 0) { this.children.splice(idx, 1); child.parentNode = null; }
    return child;
  }
  insertAdjacentHTML() {}
  addEventListener(type, fn, opts) {
    if (!this._listeners.has(type)) this._listeners.set(type, new Set());
    const set = this._listeners.get(type);
    set.add(fn);
    if (opts && opts.signal) {
      opts.signal.addEventListener("abort", () => set.delete(fn), { once: true });
    }
  }
  dispatch(type, event = {}) {
    const set = this._listeners.get(type);
    if (set) for (const fn of [...set]) fn(event);
  }
}

function makeSyntheticImage(w, h, seed = 1) {
  const c = new FakeOffscreenCanvas(w, h);
  const d = c._data;
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const o = 4 * (y * w + x);
      const dx = (x - w * 0.5) / (w * 0.35);
      const dy = (y - h * 0.5) / (h * 0.35);
      const inside = dx * dx + dy * dy < 1.0;
      d[o] = (inside ? 180 : 40 + ((x * 3 + seed * 17) & 63)) & 255;
      d[o + 1] = (inside ? 120 + ((y * 2 + seed * 11) & 31) : 90) & 255;
      d[o + 2] = (inside ? 95 : 160 + ((x + y + seed * 7) & 63)) & 255;
      d[o + 3] = 255;
    }
  }
  return c;
}

function makeSyntheticAlpha(w, h) {
  const a = new Float32Array(w * h);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const dx = (x - w * 0.5) / (w * 0.35);
      const dy = (y - h * 0.5) / (h * 0.35);
      const dist = Math.sqrt(dx * dx + dy * dy);
      a[y * w + x] = Math.min(1, Math.max(0, 1.0 - (dist - 0.85) / 0.3));
    }
  }
  return a;
}

let loadCounter = 0;

async function loadInstrumentedMain() {
  const elements = new Map();
  const makeEl = (id, tag = "div") => { const el = new FakeElement(tag, id); elements.set(id, el); return el; };
  for (const id of ["snack", "status", "models", "mload", "backend", "file", "camfile", "cam", "bench", "drop", "benchout", "stage", "timing", "save", "bsizewrap", "undo", "resetmask"]) {
    makeEl(id);
  }
  const colorEl = makeEl("color", "input"); colorEl.value = "#ffffff";
  const transparentEl = makeEl("transparent", "input"); transparentEl.checked = false;
  const edgesnapEl = makeEl("edgesnap", "input"); edgesnapEl.checked = true;
  const idcropEl = makeEl("idcrop", "input"); idcropEl.checked = false;
  const bsizeEl = makeEl("bsize", "input"); bsizeEl.value = "20";

  const swatches = ["#ffffff", "#1c4abe", "#6ea0eb", "#c81419", "#e8e8e8"].map((c) => {
    const b = new FakeElement("button"); b.dataset.c = c; return b;
  });
  const toolButtons = ["compare", "erase", "restore"].map((m) => {
    const b = new FakeElement("button"); b.dataset.m = m; return b;
  });
  const famButtons = ["S", "L"].map((f) => {
    const b = new FakeElement("button"); b.dataset.f = f; return b;
  });
  const mtableBody = new FakeElement("tbody");

  const rafQueue = new Map();
  let nextRafId = 1;
  const flushRaf = () => {
    const callbacks = [...rafQueue.values()];
    rafQueue.clear();
    for (const cb of callbacks) cb(performance.now());
  };

  globalThis.self = { crossOriginIsolated: false };
  globalThis.window = new FakeElement("window");
  globalThis.OffscreenCanvas = FakeOffscreenCanvas;
  globalThis.createImageBitmap = async (src) => src;
  globalThis.fetch = async () => ({ json: async () => ({ models: [] }) });
  globalThis.requestAnimationFrame = (cb) => { const id = nextRafId++; rafQueue.set(id, cb); return id; };
  globalThis.cancelAnimationFrame = (id) => { rafQueue.delete(id); };
  globalThis.document = {
    getElementById: (id) => elements.get(id) || null,
    createElement: (tag) => new FakeElement(tag),
    querySelector: (sel) => (sel === "#mtable tbody" ? mtableBody : null),
    querySelectorAll: (sel) => {
      if (sel === "#sw .swatch") return swatches;
      if (sel === "#toolmode button") return toolButtons;
      if (sel === "#fam button") return famButtons;
      return [];
    },
  };

  const srcPath = path.join(ROOT, "main.js");
  let src = fs.readFileSync(srcPath, "utf8");

  // Replace CDN ort dynamic import with an in-memory mock and add non-invasive counters for test assertions
  src = src.replace(
    "import(ORT_CDN_URL)",
    `Promise.resolve({
      env: { wasm: {} },
      Tensor: class { constructor(type, data, dims) { this.type = type; this.data = data; this.dims = dims; } },
      InferenceSession: { create: async () => ({ run: async ({ image }) => {
        const [, , H, W] = image.dims;
        const a = new Float32Array(H * W);
        for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
          const dx = (x - W * 0.5) / (W * 0.35), dy = (y - H * 0.5) / (H * 0.35);
          const d = Math.sqrt(dx * dx + dy * dy);
          a[y * W + x] = Math.min(1, Math.max(0, 1.0 - (d - 0.85) / 0.3));
        }
        return { alpha: { data: a } };
      } }) },
    })`
  );
  src = src.replace(
    /from "\.\/image-guard\.js";/,
    `from ${JSON.stringify(pathToFileURL(path.join(ROOT, "image-guard.js")).href)};`
  );

  src = src.replace(
    "function applyGuidedSnap(",
    "const __counts = { boxBlur: 0, applyGuidedSnap: 0, computeForeground: 0, composite: 0, idCrop: 0, render: 0 };\nfunction applyGuidedSnap("
  );
  src = src.replace(
    "function applyGuidedSnap(img, srcAlpha, cachedLuma = null) {",
    "function applyGuidedSnap(img, srcAlpha, cachedLuma = null) { __counts.applyGuidedSnap++;"
  );
  src = src.replace(
    "function boxBlur(src, w, h, ch, r) {",
    "function boxBlur(src, w, h, ch, r) { __counts.boxBlur++;"
  );
  src = src.replace(
    "function computeForeground(I, alpha, w, h) {",
    "function computeForeground(I, alpha, w, h) { __counts.computeForeground++;"
  );
  src = src.replace(
    "export function composite(res, color /* [r,g,b] or null */) {",
    "export function composite(res, color /* [r,g,b] or null */) { __counts.composite++;"
  );
  src = src.replace(
    "function idCrop(canvas, alpha, color) {",
    "function idCrop(canvas, alpha, color) { __counts.idCrop++;"
  );
  src = src.replace(
    "async function render(stage = null) {",
    "async function render(stage = null) { __counts.render++;"
  );

  src += `
export const __test = {
  counts: __counts,
  resetCounts() { for (const k of Object.keys(__counts)) __counts[k] = 0; },
  getLast: () => last,
  getResultCanvas: () => resultCanvas,
  getStageBase: () => stageBase,
  getStageBox: () => stageBox,
  setMockSession: async () => {
    cur = "v5_s1";
    H = 64; W = 48;
    const ort = await loadOrt();
    session = await ort.InferenceSession.create();
  },
  boxBlur,
  applyGuidedSnap,
  computeForeground,
  render,
  run,
};
`;

  const dataUrl = "data:text/javascript;base64," + Buffer.from(`// instance ${++loadCounter}\n` + src, "utf8").toString("base64");
  const mod = await import(dataUrl);
  await mod.__test.setMockSession();
  return {
    mod,
    elements,
    swatches,
    toolButtons,
    flushRaf,
    rafQueue,
  };
}

test("main.js and apps/web/main.js are byte-for-byte identical", () => {
  const rootBuf = fs.readFileSync(path.join(ROOT, "main.js"));
  const webBuf = fs.readFileSync(path.join(ROOT, "apps/web/main.js"));
  assert.equal(Buffer.compare(rootBuf, webBuf), 0, "main.js and apps/web/main.js must be identical");
});

test("direct composite(res, color) matches uncached reference bit-for-bit and caches F", async () => {
  const { mod } = await loadInstrumentedMain();
  const w = 80, h = 60;
  const img = makeSyntheticImage(w, h, 3);
  const alpha = makeSyntheticAlpha(w, h);
  const res = { img, alpha };

  mod.__test.resetCounts();
  const cOpaque = mod.composite(res, [28, 74, 190]);
  assert.equal(mod.__test.counts.computeForeground, 1);
  assert.equal(mod.__test.counts.boxBlur, 6);

  const refOpaque = refCompositeRgba(img._data, w, h, alpha, [28, 74, 190]);
  let maxDiff = 0;
  for (let i = 0; i < refOpaque.length; i++) {
    maxDiff = Math.max(maxDiff, Math.abs(cOpaque._data[i] - refOpaque[i]));
  }
  assert.equal(maxDiff, 0, "opaque composite must match reference with 0 byte diff");

  // Second call with different color reuses cached F (0 boxBlur)
  mod.__test.resetCounts();
  const cTrans = mod.composite(res, null);
  assert.equal(mod.__test.counts.computeForeground, 0);
  assert.equal(mod.__test.counts.boxBlur, 0);

  const refTrans = refCompositeRgba(img._data, w, h, alpha, null);
  maxDiff = 0;
  for (let i = 0; i < refTrans.length; i++) {
    maxDiff = Math.max(maxDiff, Math.abs(cTrans._data[i] - refTrans[i]));
  }
  assert.equal(maxDiff, 0, "transparent composite must match reference with 0 byte diff");

  // Replacing res.alpha invalidates F cache
  mod.__test.resetCounts();
  res.alpha = makeSyntheticAlpha(w, h);
  mod.composite(res, [255, 255, 255]);
  assert.equal(mod.__test.counts.computeForeground, 1);
  assert.equal(mod.__test.counts.boxBlur, 6);
});

test("UI controls skip boxBlur/applyGuidedSnap, coalesce #color input, and invalidate on edits", async () => {
  const { mod, elements, swatches, toolButtons, flushRaf, rafQueue } = await loadInstrumentedMain();
  const w = 96, h = 72;
  const img = makeSyntheticImage(w, h, 5);

  // Initial matte + render with #edgesnap checked
  mod.__test.resetCounts();
  await mod.matte(img);
  await mod.__test.render("alpha");
  assert.equal(mod.__test.counts.applyGuidedSnap, 1, "initial render computes guided snap once");
  assert.equal(mod.__test.counts.computeForeground, 1, "initial render computes F once");
  assert.equal(mod.__test.counts.boxBlur, 12, "6 boxBlur in guided snap + 6 in Blur-Fusion");

  // Verify initial guided-snapped composite matches uncached reference bit-for-bit
  const last = mod.__test.getLast();
  const refSnapped = refApplyGuidedSnap(img._data, w, h, last.rawAlpha);
  const refInitial = refCompositeRgba(img._data, w, h, refSnapped, [255, 255, 255]);
  let maxDiff = 0;
  for (let i = 0; i < refInitial.length; i++) {
    maxDiff = Math.max(maxDiff, Math.abs(last.compositeCanvas._data[i] - refInitial[i]));
  }
  assert.equal(maxDiff, 0, "guided-snapped composite must match reference bit-for-bit");

  // 1. Swatch click -> 0 boxBlur, 0 applyGuidedSnap, 0 computeForeground
  mod.__test.resetCounts();
  swatches[1].onclick(); // #1c4abe
  assert.equal(mod.__test.counts.boxBlur, 0);
  assert.equal(mod.__test.counts.applyGuidedSnap, 0);
  assert.equal(mod.__test.counts.computeForeground, 0);
  assert.equal(mod.__test.counts.composite, 1);

  // 2. Rapid #color input drag -> coalesced via rAF into 1 render, 0 boxBlur
  mod.__test.resetCounts();
  const colorEl = elements.get("color");
  for (const hex of ["#112233", "#223344", "#334455", "#445566", "#556677"]) {
    colorEl.value = hex;
    colorEl.dispatch("input", { type: "input" });
  }
  assert.equal(rafQueue.size, 1, "rapid #color inputs should coalesce to 1 rAF callback");
  assert.equal(mod.__test.counts.render, 0, "render should wait for rAF tick");
  flushRaf();
  assert.equal(mod.__test.counts.render, 1, "only 1 render per animation frame");
  assert.equal(mod.__test.counts.boxBlur, 0);
  assert.equal(mod.__test.counts.applyGuidedSnap, 0);
  assert.equal(mod.__test.counts.computeForeground, 0);

  // 3. #transparent toggle (passing DOM Event object) -> 0 boxBlur, 0 applyGuidedSnap
  mod.__test.resetCounts();
  const transEl = elements.get("transparent");
  transEl.checked = true;
  transEl.dispatch("change", { type: "change", target: transEl });
  assert.equal(mod.__test.counts.boxBlur, 0);
  assert.equal(mod.__test.counts.applyGuidedSnap, 0);
  assert.equal(mod.__test.counts.computeForeground, 0);
  transEl.checked = false;
  transEl.dispatch("change", { type: "change", target: transEl });
  assert.equal(mod.__test.counts.boxBlur, 0);
  assert.equal(mod.__test.counts.applyGuidedSnap, 0);

  // 4. #idcrop toggle on & off -> 0 boxBlur, 0 composite
  mod.__test.resetCounts();
  const cropEl = elements.get("idcrop");
  cropEl.checked = true;
  cropEl.dispatch("change", { type: "change" });
  assert.equal(mod.__test.counts.boxBlur, 0);
  assert.equal(mod.__test.counts.composite, 0);
  assert.equal(mod.__test.counts.idCrop, 1);
  assert.equal(mod.__test.getResultCanvas().width, 413);
  assert.equal(mod.__test.getResultCanvas().height, 531);

  cropEl.checked = false;
  cropEl.dispatch("change", { type: "change" });
  assert.equal(mod.__test.counts.boxBlur, 0);
  assert.equal(mod.__test.counts.composite, 0);
  assert.equal(mod.__test.getResultCanvas().width, w);
  assert.equal(mod.__test.getResultCanvas().height, h);

  // 5. #toolmode switches -> 0 boxBlur, 0 composite, 0 idCrop, preserves base canvas node
  const baseBefore = mod.__test.getStageBase();
  mod.__test.resetCounts();
  toolButtons[1].onclick(); // erase
  toolButtons[2].onclick(); // restore
  toolButtons[0].onclick(); // compare
  assert.equal(mod.__test.counts.boxBlur, 0);
  assert.equal(mod.__test.counts.composite, 0);
  assert.equal(mod.__test.counts.idCrop, 0);
  assert.equal(mod.__test.getStageBase(), baseBefore, "stage base canvas should be preserved across tool switches");

  // 6. Toggling #edgesnap off and back on reuses cached snappedAlpha (0 applyGuidedSnap)
  mod.__test.resetCounts();
  const snapEl = elements.get("edgesnap");
  snapEl.checked = false;
  snapEl.dispatch("change", { type: "change" });
  assert.equal(mod.__test.counts.applyGuidedSnap, 0);
  assert.equal(mod.__test.counts.computeForeground, 1);
  assert.equal(mod.__test.counts.boxBlur, 6);

  mod.__test.resetCounts();
  snapEl.checked = true;
  snapEl.dispatch("change", { type: "change" });
  assert.equal(mod.__test.counts.applyGuidedSnap, 0, "re-enabling #edgesnap must reuse cached snappedAlpha");
  assert.equal(mod.__test.counts.computeForeground, 1);
  assert.equal(mod.__test.counts.boxBlur, 6);

  // 7. Brush stroke pointerup invalidates F and recomputes once, updating edited region
  toolButtons[1].onclick(); // erase mode
  const stageBox = mod.__test.getStageBox();
  const beforeCenterAlpha = last.alpha[Math.floor(h / 2) * w + Math.floor(w / 2)];
  assert.ok(beforeCenterAlpha > 0.5, "center pixel should start foreground");

  mod.__test.resetCounts();
  stageBox.dispatch("pointerdown", { pointerId: 1, clientX: 150, clientY: 150 });
  stageBox.dispatch("pointermove", { pointerId: 1, clientX: 155, clientY: 155 });
  stageBox.dispatch("pointerup", { pointerId: 1 });
  assert.equal(mod.__test.counts.applyGuidedSnap, 0, "brush stroke must not rerun guided snap");
  assert.equal(mod.__test.counts.computeForeground, 1, "brush pointerup must recompute F once");
  assert.equal(mod.__test.counts.boxBlur, 6);
  const afterCenterAlpha = last.alpha[Math.floor(h / 2) * w + Math.floor(w / 2)];
  assert.ok(afterCenterAlpha < 0.1, "erased center pixel alpha should drop near 0");

  // 8. #undo reuses snappedAlpha (0 applyGuidedSnap) and recomputes F once
  mod.__test.resetCounts();
  elements.get("undo").onclick();
  assert.equal(mod.__test.counts.applyGuidedSnap, 0);
  assert.equal(mod.__test.counts.computeForeground, 1);
  assert.equal(mod.__test.counts.boxBlur, 6);
  assert.equal(last.alpha[Math.floor(h / 2) * w + Math.floor(w / 2)], beforeCenterAlpha);

  // Paint again then #resetmask
  stageBox.dispatch("pointerdown", { pointerId: 2, clientX: 150, clientY: 150 });
  stageBox.dispatch("pointerup", { pointerId: 2 });
  mod.__test.resetCounts();
  elements.get("resetmask").onclick();
  assert.equal(mod.__test.counts.applyGuidedSnap, 0);
  assert.equal(mod.__test.counts.computeForeground, 1);
  assert.equal(mod.__test.counts.boxBlur, 6);
  assert.equal(last.alpha[Math.floor(h / 2) * w + Math.floor(w / 2)], beforeCenterAlpha);

  // 9. Matting a second photo clears cached typed arrays on previous last
  const prevLast = mod.__test.getLast();
  const img2 = makeSyntheticImage(w, h, 9);
  await mod.matte(img2);
  assert.equal(prevLast.rgba, null);
  assert.equal(prevLast.rgb, null);
  assert.equal(prevLast.luma, null);
  assert.equal(prevLast.rawAlpha, null);
  assert.equal(prevLast.snappedAlpha, null);
  assert.equal(prevLast.alpha, null);
  assert.equal(prevLast.fg, null);
  assert.equal(prevLast.blurScratch, null);
  assert.equal(prevLast.compositeCanvas, null);
  assert.equal(prevLast.displayCanvas, null);
});

test("boxBlur, applyGuidedSnap, and computeForeground match reference across normal and small-dimension edge cases", async () => {
  const { mod } = await loadInstrumentedMain();
  const cases = [
    { w: 1, h: 1, r: 5 },
    { w: 3, h: 4, r: 5 },
    { w: 4, h: 20, r: 6 },
    { w: 20, h: 4, r: 6 },
    { w: 10, h: 10, r: 5 },
    { w: 11, h: 11, r: 5 },
    { w: 12, h: 12, r: 5 },
    { w: 16, h: 16, r: 0 },
    { w: 64, h: 48, r: 8 },
  ];

  // 1. Direct boxBlur(src, w, h, ch, r) 5-arg fallback for 1-ch, 3-ch, and generic ch=2
  for (const { w, h, r } of cases) {
    for (const ch of [1, 3, 2]) {
      const src = new Float32Array(w * h * ch);
      for (let i = 0; i < src.length; i++) {
        src[i] = ((i * 37 + w * 13 + h * 7) % 256) / 255;
      }
      const ref = refBoxBlur(src, w, h, ch, r);
      const got = mod.__test.boxBlur(src, w, h, ch, r);
      assert.equal(got.length, ref.length);
      let maxDiff = 0;
      for (let i = 0; i < ref.length; i++) {
        maxDiff = Math.max(maxDiff, Math.abs(got[i] - ref[i]));
      }
      assert.ok(maxDiff <= 1e-5, `boxBlur(${w}x${h}, ch=${ch}, r=${r}) maxAbsDiff=${maxDiff} exceeds 1e-5`);
    }
  }

  // 2. Full applyGuidedSnap and composite (computeForeground) across small and normal dimensions
  for (const [w, h] of [[1, 1], [3, 4], [5, 18], [18, 5], [11, 11], [64, 48]]) {
    const img = makeSyntheticImage(w, h, w + h);
    const alpha = makeSyntheticAlpha(w, h);
    const refSnap = refApplyGuidedSnap(img._data, w, h, alpha);
    const gotSnap = mod.__test.applyGuidedSnap(img, alpha);
    let maxSnapDiff = 0;
    for (let i = 0; i < refSnap.length; i++) {
      maxSnapDiff = Math.max(maxSnapDiff, Math.abs(gotSnap[i] - refSnap[i]));
    }
    assert.ok(maxSnapDiff <= 1e-5, `applyGuidedSnap(${w}x${h}) maxAbsDiff=${maxSnapDiff} exceeds 1e-5`);

    const res = { img, alpha: gotSnap };
    const gotCanvas = mod.composite(res, [28, 74, 190]);
    const refRgba = refCompositeRgba(img._data, w, h, refSnap, [28, 74, 190]);
    let maxByteDiff = 0;
    for (let i = 0; i < refRgba.length; i++) {
      maxByteDiff = Math.max(maxByteDiff, Math.abs(gotCanvas._data[i] - refRgba[i]));
    }
    assert.equal(maxByteDiff, 0, `composite(${w}x${h}) must match reference with 0 byte diff`);
  }
});

test("blurScratch buffers are reused within a photo and released when loading a new photo", async () => {
  const { mod, elements } = await loadInstrumentedMain();
  const img1 = makeSyntheticImage(48, 36, 1);

  await mod.matte(img1);
  await mod.__test.render("alpha");
  const firstLast = mod.__test.getLast();
  const scratch1 = firstLast.blurScratch;
  assert.ok(scratch1, "blurScratch should be allocated on initial render");
  assert.equal(scratch1.w, 48);
  assert.equal(scratch1.h, 36);
  assert.ok(scratch1.tmp3 instanceof Float32Array);
  assert.ok(scratch1.col3 instanceof Float64Array);

  // Recomputing foreground via #edgesnap toggle reuses the same scratch object
  const snapEl = elements.get("edgesnap");
  snapEl.checked = false;
  snapEl.dispatch("change", { type: "change" });
  assert.equal(firstLast.blurScratch, scratch1, "blurScratch should be reused across foreground recomputes");

  // Loading a new photo with different dimensions clears previous blurScratch and sizes new one cleanly
  const img2 = makeSyntheticImage(60, 40, 2);
  await mod.matte(img2);
  assert.equal(firstLast.blurScratch, null, "previous photo blurScratch must be released in clearMatteCache");

  await mod.__test.render("alpha");
  const secondLast = mod.__test.getLast();
  assert.ok(secondLast.blurScratch, "new photo should allocate its own blurScratch");
  assert.notEqual(secondLast.blurScratch, scratch1);
  assert.equal(secondLast.blurScratch.w, 60);
  assert.equal(secondLast.blurScratch.h, 40);
});
