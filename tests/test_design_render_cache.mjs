import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, "..");

let loadCounter = 0;

function createDesignHarness() {
  const stats = {
    canvasAllocs: [],
    backdropGradients: 0,
    shadowBlurDraws: 0,
    mainDrawImages: 0,
    subjectGetImageData: 0,
    toDataURLCalls: 0,
    contrastTextWrites: 0,
    contrastClassWrites: 0,
  };

  class FakeContext2D {
    constructor(canvas) {
      this.canvas = canvas;
      this.filter = "none";
      this.imageSmoothingQuality = "high";
      this.globalCompositeOperation = "source-over";
      this.fillStyle = "";
      this.strokeStyle = "";
      this.lineWidth = 1;
      this.font = "";
      this.textAlign = "left";
      this.textBaseline = "alphabetic";
      this.globalAlpha = 1;
      this.shadowColor = "";
      this.shadowBlur = 0;
      this.shadowOffsetY = 0;
      this._stack = [];
      this._drawCalls = [];
    }
    save() {
      this._stack.push({
        globalAlpha: this.globalAlpha,
        shadowBlur: this.shadowBlur,
        shadowOffsetY: this.shadowOffsetY,
        shadowColor: this.shadowColor,
      });
    }
    restore() {
      const prev = this._stack.pop();
      if (prev) {
        this.globalAlpha = prev.globalAlpha;
        this.shadowBlur = prev.shadowBlur;
        this.shadowOffsetY = prev.shadowOffsetY;
        this.shadowColor = prev.shadowColor;
      }
    }
    beginPath() {}
    closePath() {}
    moveTo() {}
    lineTo() {}
    arc() {}
    arcTo() {}
    fill() {}
    stroke() {}
    fillRect() {}
    strokeRect() {}
    clearRect() {}
    setLineDash() {}
    fillText() {}
    measureText(t) { return { width: (t || "").length * 10 }; }
    createLinearGradient() {
      stats.backdropGradients++;
      return { addColorStop() {} };
    }
    createRadialGradient() { return { addColorStop() {} }; }
    createImageData(w, h) { return { width: w, height: h, data: new Uint8ClampedArray(w * h * 4) }; }
    getImageData(x, y, w, h) {
      if (w === 128 && h === 128) stats.subjectGetImageData++;
      const data = new Uint8ClampedArray(w * h * 4);
      // Fill center region with opaque pixels so subjectBbox is non-trivial
      for (let yy = 24; yy < 104; yy++) {
        for (let xx = 32; xx < 96; xx++) {
          const o = 4 * (yy * w + xx);
          data[o] = 180; data[o + 1] = 120; data[o + 2] = 90; data[o + 3] = 255;
        }
      }
      return { width: w, height: h, data };
    }
    putImageData() {}
    drawImage(src, ...args) {
      if (this.shadowBlur >= 32) stats.shadowBlurDraws++;
      if (this.canvas.id === "posterCanvas") stats.mainDrawImages++;
      this._drawCalls.push({ src, args, shadowBlur: this.shadowBlur, shadowOffsetY: this.shadowOffsetY });
    }
  }

  class FakeElement {
    constructor(tag = "div", id = "") {
      this.tagName = tag.toUpperCase();
      this.id = id;
      this._className = "";
      this._textContent = "";
      this.dataset = {};
      this.style = {};
      this.disabled = false;
      this.checked = false;
      this.value = "";
      this.children = [];
      this._listeners = new Map();
      this._width = 0;
      this._height = 0;
      this._ctx = tag === "canvas" ? new FakeContext2D(this) : null;
      this._queryChildren = [];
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
    get textContent() { return this._textContent; }
    set textContent(v) {
      if (this.id === "statContrast") stats.contrastTextWrites++;
      this._textContent = String(v);
    }
    get className() { return this._className; }
    set className(v) {
      if (this.id === "statContrast") stats.contrastClassWrites++;
      this._className = String(v);
    }
    get width() { return this._width; }
    set width(v) {
      this._width = v;
      if (this.tagName === "CANVAS" && this._width > 0 && this._height > 0) {
        stats.canvasAllocs.push({ id: this.id, width: this._width, height: this._height });
      }
    }
    get height() { return this._height; }
    set height(v) {
      this._height = v;
      if (this.tagName === "CANVAS" && this._width > 0 && this._height > 0) {
        stats.canvasAllocs.push({ id: this.id, width: this._width, height: this._height });
      }
    }
    set innerHTML(v) {
      this._innerHTML = v;
      if (v === "") {
        this.children = [];
        this._inputEl = null;
        this._codeEl = null;
      } else if (v.includes('<input type="color"')) {
        this._inputEl = new FakeElement("input");
        this._codeEl = new FakeElement("code");
      }
    }
    get innerHTML() { return this._innerHTML || ""; }
    getContext() {
      if (!this._ctx) this._ctx = new FakeContext2D(this);
      return this._ctx;
    }
    getBoundingClientRect() { return { left: 0, top: 0, width: 540, height: 960 }; }
    setPointerCapture() {}
    toDataURL() {
      stats.toDataURLCalls++;
      return "data:image/png;base64,MOCK";
    }
    click() {}
    appendChild(child) { this.children.push(child); return child; }
    querySelector(sel) {
      if (sel === "input" && this._inputEl) return this._inputEl;
      if (sel === "code" && this._codeEl) return this._codeEl;
      return new FakeElement("div");
    }
    querySelectorAll() { return this._queryChildren; }
    closest() { return null; }
    addEventListener(type, fn) {
      if (!this._listeners.has(type)) this._listeners.set(type, []);
      this._listeners.get(type).push(fn);
    }
    async dispatch(type, event = {}) {
      const fns = this._listeners.get(type) || [];
      for (const fn of fns) {
        await fn(event);
      }
    }
  }

  const elements = new Map();
  const getEl = (id) => {
    if (!elements.has(id)) {
      const tag = id === "posterCanvas" ? "canvas" : "div";
      const el = new FakeElement(tag, id);
      if (id === "moodSel") el.value = "festive_luxury";
      if (id === "subjModeSel") el.value = "none";
      if (id === "harmSel") el.value = "auto_harmonize";
      if (id === "occasionSel") el.value = "dashain";
      if (id === "modelSel") el.value = "nepcanvas_s1";
      if (id === "chkRectify") el.checked = true;
      elements.set(id, el);
    }
    return elements.get(id);
  };

  const rafQueue = new Map();
  let nextRafId = 1;
  const flushRaf = () => {
    const entries = [...rafQueue.entries()];
    rafQueue.clear();
    for (const [, cb] of entries) cb(performance.now());
  };

  globalThis.self = { crossOriginIsolated: false };
  globalThis.window = new FakeElement("window");
  globalThis.URL = { createObjectURL: () => "blob:mock", revokeObjectURL: () => {} };
  globalThis.fetch = async () => ({ ok: false, status: 404 });
  globalThis.requestAnimationFrame = (cb) => {
    const id = nextRafId++;
    rafQueue.set(id, cb);
    return id;
  };
  globalThis.cancelAnimationFrame = (id) => {
    rafQueue.delete(id);
  };
  globalThis.document = {
    getElementById: getEl,
    createElement: (tag) => new FakeElement(tag),
    querySelector: () => new FakeElement("div"),
    querySelectorAll: () => [],
  };

  const resetStats = () => {
    stats.canvasAllocs.length = 0;
    stats.backdropGradients = 0;
    stats.shadowBlurDraws = 0;
    stats.mainDrawImages = 0;
    stats.subjectGetImageData = 0;
    stats.toDataURLCalls = 0;
    stats.contrastTextWrites = 0;
    stats.contrastClassWrites = 0;
  };

  return { FakeElement, elements, getEl, stats, resetStats, rafQueue, flushRaf };
}

async function loadInstrumentedDesign() {
  const harness = createDesignHarness();
  const srcPath = path.join(ROOT, "design.js");
  let src = fs.readFileSync(srcPath, "utf8");

  src = src.replace(
    /^import \* as ort from "https:\/\/[^"]+";/m,
    `const ort = {
      env: { wasm: {} },
      Tensor: class { constructor(type, data, dims) { this.type = type; this.data = data; this.dims = dims; } },
      InferenceSession: { create: async () => ({ run: async () => ({}) }) },
    };`
  );
  src = src.replace(
    /from "\.\/image-guard\.js";/,
    `from ${JSON.stringify(pathToFileURL(path.join(ROOT, "image-guard.js")).href)};`
  );

  // Add non-invasive instrumentation counters
  src = src.replace(
    "function updateSubjectTensor() {",
    "const __counts = { renderCanvas: 0, renderCanvasExport: 0, drawMotif: 0, backdropBuild: 0, cutoutShadowBuild: 0, updateSubjectTensorBody: 0 };\nfunction updateSubjectTensor() {"
  );
  src = src.replace(
    "  const src = mode === \"portrait_cutout\"",
    "  __counts.updateSubjectTensorBody++;\n  const src = mode === \"portrait_cutout\""
  );
  src = src.replace(
    "function drawMotif(ctx, W, H, occasion, mood, accentHex, opacity) {",
    "function drawMotif(ctx, W, H, occasion, mood, accentHex, opacity) { __counts.drawMotif++;"
  );
  src = src.replace(
    "  // 1. Background gradient",
    "  __counts.backdropBuild++;\n  // 1. Background gradient"
  );
  src = src.replace(
    "  sctx.shadowColor = \"rgba(0,0,0,0.34)\";",
    "  __counts.cutoutShadowBuild++;\n  sctx.shadowColor = \"rgba(0,0,0,0.34)\";"
  );
  src = src.replace(
    "function renderCanvas(forExport = false) {",
    "function renderCanvas(forExport = false) { __counts.renderCanvas++; if (forExport) __counts.renderCanvasExport++;"
  );

  src += `
export const __test = {
  counts: __counts,
  resetCounts() { for (const k of Object.keys(__counts)) __counts[k] = 0; },
  state,
  backdropCache,
  cutoutShadowCache,
  subjectTensorCache,
  CUTOUT_SHADOW_PAD,
  renderCanvas,
  scheduleRender,
  generateDesign,
  exportPNG,
  setFormat,
};
`;

  const dataUrl = "data:text/javascript;base64," + Buffer.from(`// instance ${++loadCounter}\n` + src, "utf8").toString("base64");
  const mod = await import(dataUrl);
  // Allow async init() to settle
  await new Promise((r) => setTimeout(r, 15));
  return { mod, ...harness };
}

test("design.js and apps/web/design.js are byte-for-byte identical", () => {
  const rootBuf = fs.readFileSync(path.join(ROOT, "design.js"));
  const webBuf = fs.readFileSync(path.join(ROOT, "apps/web/design.js"));
  assert.equal(Buffer.compare(rootBuf, webBuf), 0, "design.js and apps/web/design.js must be byte-for-byte identical");
});

test("static audit: scheduleRender with rAF covers all four continuous interactive handlers", () => {
  for (const rel of ["design.js", "apps/web/design.js"]) {
    const src = fs.readFileSync(path.join(ROOT, rel), "utf8");
    assert.match(src, /function scheduleRender\(/, `${rel} must define scheduleRender`);
    assert.match(src, /requestAnimationFrame\(/, `${rel} must use requestAnimationFrame`);
    assert.match(src, /addEventListener\("pointermove"[\s\S]{0,300}scheduleRender\(\)/, `${rel} pointermove must call scheduleRender()`);
    assert.match(src, /\$\("layerScale"\)\.addEventListener\("input"[\s\S]{0,250}scheduleRender\(\)/, `${rel} #layerScale input must call scheduleRender()`);
    assert.match(src, /el\.querySelector\("input"\)\.addEventListener\("input"[\s\S]{0,220}scheduleRender\(\)/, `${rel} palette color input must call scheduleRender()`);
    assert.match(src, /\["inHeadline", "inSub", "inKicker", "inCta"\]\.forEach[\s\S]{0,120}scheduleRender\(\)/, `${rel} text inputs must call scheduleRender()`);
  }
});

test("story_9x16 (1080x1920) drag benchmark: 120 pointermove events coalesce to 1 render/frame with 0 backdrop or shadowBlur rebuilds", async () => {
  const { mod, getEl, FakeElement, stats, resetStats, rafQueue, flushRaf } = await loadInstrumentedDesign();
  const { state, counts } = mod.__test;

  // Set up a synthetic portrait cutout on story_9x16 (1080x1920)
  const fakeCutout = new FakeElement("canvas");
  fakeCutout.width = 600;
  fakeCutout.height = 800;
  state.subjectImg = fakeCutout;
  state.subjectCutout = fakeCutout;
  getEl("subjModeSel").value = "portrait_cutout";
  mod.__test.setFormat("story_9x16");

  const posterCanvas = getEl("posterCanvas");
  assert.equal(posterCanvas.width, 1080);
  assert.equal(posterCanvas.height, 1920);
  assert.ok(mod.__test.cutoutShadowCache.canvas, "cutout shadow offscreen canvas should be populated");
  assert.ok(mod.__test.backdropCache.canvas, "backdrop offscreen canvas should be populated");

  // Verify cutout shadow canvas has >= 64px blur margin + 12px offset on all sides (76px each side = +152px)
  const expectedMinPad = 76;
  assert.ok(mod.__test.CUTOUT_SHADOW_PAD >= expectedMinPad);
  assert.ok(
    mod.__test.cutoutShadowCache.canvas.width >= Math.ceil(mod.__test.cutoutShadowCache.dw) + expectedMinPad * 2,
    "cutout shadow canvas width must include >= 76px padding on both horizontal sides"
  );
  assert.ok(
    mod.__test.cutoutShadowCache.canvas.height >= Math.ceil(mod.__test.cutoutShadowCache.dh) + expectedMinPad * 2,
    "cutout shadow canvas height must include >= 76px padding on both vertical sides"
  );

  // Start dragging slot 0 (portrait cutout)
  const [cx0, cy0] = state.design.boxes[0];
  await posterCanvas.dispatch("pointerdown", {
    pointerId: 1,
    clientX: cx0 * 540,
    clientY: cy0 * 960,
  });
  assert.equal(state.dragSlot, 0, "slot 0 should be grabbed for dragging");

  // Burst 1: 120 rapid pointermove events in a single animation frame
  mod.__test.resetCounts();
  resetStats();
  for (let i = 1; i <= 120; i++) {
    await posterCanvas.dispatch("pointermove", {
      pointerId: 1,
      clientX: cx0 * 540 + (i % 40) - 20,
      clientY: cy0 * 960 + Math.floor(i / 4) - 15,
    });
  }
  assert.equal(rafQueue.size, 1, "120 rapid pointermove events must coalesce to 1 rAF");
  assert.equal(counts.renderCanvas, 0, "renderCanvas must not execute synchronously on pointermove");

  flushRaf();
  assert.equal(counts.renderCanvas, 1, "exactly 1 renderCanvas execution per frame");
  assert.equal(counts.backdropBuild, 0, "0 backdrop rebuilds during drag");
  assert.equal(counts.drawMotif, 0, "0 motif redraws during drag");
  assert.equal(stats.backdropGradients, 0, "0 gradient redraws during drag");
  assert.equal(counts.cutoutShadowBuild, 0, "0 shadowBlur=32 rebuilds during drag");
  assert.equal(stats.shadowBlurDraws, 0, "0 shadowBlur drawImage calls during drag");
  assert.equal(stats.contrastTextWrites, 0, "0 #statContrast textContent writes during drag");
  assert.equal(stats.contrastClassWrites, 0, "0 #statContrast className writes during drag");

  // Burst 2: 120 pointermove events across 10 frames (12 events/frame) -> 10 renders, 0 backdrop/shadow rebuilds
  mod.__test.resetCounts();
  resetStats();
  for (let frame = 0; frame < 10; frame++) {
    for (let step = 0; step < 12; step++) {
      await posterCanvas.dispatch("pointermove", {
        pointerId: 1,
        clientX: cx0 * 540 + frame * 3 + step * 0.2,
        clientY: cy0 * 960 - frame * 2,
      });
    }
    assert.equal(rafQueue.size, 1, "at most 1 rAF queued per frame");
    flushRaf();
  }
  assert.equal(counts.renderCanvas, 10, "at most 1 renderCanvas call per frame across 10 frames");
  assert.equal(counts.backdropBuild, 0, "0 backdrop rebuilds across 10 drag frames");
  assert.equal(counts.cutoutShadowBuild, 0, "0 cutout shadow rebuilds across 10 drag frames");
  assert.equal(stats.shadowBlurDraws, 0, "0 shadowBlur draws across 10 drag frames");

  await posterCanvas.dispatch("pointerup", { pointerId: 1 });
  assert.equal(state.dragSlot, -1);
});

test("continuous interactive handlers coalesce via rAF and exportPNG renders synchronously while cancelling pending rAF", async () => {
  const { mod, getEl, FakeElement, stats, resetStats, rafQueue, flushRaf } = await loadInstrumentedDesign();
  const { state, counts } = mod.__test;

  // Add a portrait cutout so shadow cache is active
  const fakeCutout = new FakeElement("canvas");
  fakeCutout.width = 400;
  fakeCutout.height = 500;
  state.subjectImg = fakeCutout;
  state.subjectCutout = fakeCutout;
  getEl("subjModeSel").value = "portrait_cutout";
  await mod.__test.generateDesign();

  // 1. #layerScale rapid slider scrubbing
  mod.__test.resetCounts();
  resetStats();
  const scaleEl = getEl("layerScale");
  for (let i = 0; i < 25; i++) {
    scaleEl.value = String((0.2 + i * 0.03).toFixed(2));
    await scaleEl.dispatch("input", { target: scaleEl });
  }
  assert.equal(rafQueue.size, 1, "#layerScale rapid inputs should coalesce to 1 rAF");
  assert.equal(counts.renderCanvas, 0);
  flushRaf();
  assert.equal(counts.renderCanvas, 1);
  assert.equal(counts.backdropBuild, 0, "scaling text slot must not rebuild backdrop");
  assert.equal(counts.cutoutShadowBuild, 0, "scaling text slot must not rebuild cutout shadow");

  // 2. Text field rapid typing across all 4 text inputs
  mod.__test.resetCounts();
  resetStats();
  for (const id of ["inHeadline", "inSub", "inKicker", "inCta"]) {
    const el = getEl(id);
    el.value = `Updated ${id} copy`;
    await el.dispatch("input", { target: el });
  }
  assert.equal(rafQueue.size, 1, "rapid text inputs should coalesce to 1 rAF");
  assert.equal(counts.renderCanvas, 0);
  flushRaf();
  assert.equal(counts.renderCanvas, 1);
  assert.equal(counts.backdropBuild, 0, "typing copy must not rebuild backdrop");
  assert.equal(counts.cutoutShadowBuild, 0, "typing copy must not rebuild cutout shadow");

  // 3. Palette color picker rapid dragging coalesces and invalidates backdrop cache once
  mod.__test.resetCounts();
  resetStats();
  const palGrid = getEl("palGrid");
  assert.ok(palGrid.children.length === 6, "palette inspector should render 6 color inputs");
  const bg1Input = palGrid.children[0].querySelector("input");
  for (const hex of ["#101010", "#202020", "#303030", "#f8f8f8"]) {
    bg1Input.value = hex;
    await bg1Input.dispatch("input", { target: bg1Input });
  }
  assert.equal(rafQueue.size, 1, "palette color inputs should coalesce to 1 rAF");
  assert.equal(counts.renderCanvas, 0);
  flushRaf();
  assert.equal(counts.renderCanvas, 1);
  assert.equal(counts.backdropBuild, 1, "palette change must rebuild backdrop once on frame flush");
  assert.equal(counts.cutoutShadowBuild, 0, "palette change must not rebuild cutout shadow");

  // 4. exportPNG while a rAF render is pending must cancel pending rAF and render synchronously
  const headlineEl = getEl("inHeadline");
  headlineEl.value = "Export Synchronous Test";
  await headlineEl.dispatch("input", { target: headlineEl });
  assert.equal(rafQueue.size, 1, "pending rAF should exist before exportPNG");

  mod.__test.resetCounts();
  resetStats();
  mod.__test.exportPNG();
  assert.equal(rafQueue.size, 0, "exportPNG must cancel pending rAF");
  assert.equal(counts.renderCanvasExport, 1, "exportPNG must call renderCanvas(true) synchronously");
  assert.equal(counts.renderCanvas, 2, "exportPNG must call renderCanvas(true) then renderCanvas(false)");
  assert.equal(stats.toDataURLCalls, 1, "exportPNG must invoke toDataURL once");
  assert.equal(counts.backdropBuild, 0, "exportPNG should reuse cached backdrop");
  assert.equal(counts.cutoutShadowBuild, 0, "exportPNG should reuse cached cutout shadow");
});

test("updateSubjectTensor memoizes across non-subject generateDesign triggers and cleans caches on photo clear", async () => {
  const { mod, getEl, FakeElement, stats, resetStats } = await loadInstrumentedDesign();
  const { state, counts } = mod.__test;

  const fakePhoto = new FakeElement("canvas");
  fakePhoto.width = 640;
  fakePhoto.height = 800;
  const fakeCutout = new FakeElement("canvas");
  fakeCutout.width = 640;
  fakeCutout.height = 800;

  // Initial photo + portrait_cutout mode -> updateSubjectTensor computes once
  mod.__test.resetCounts();
  resetStats();
  state.subjectImg = fakePhoto;
  state.subjectCutout = fakeCutout;
  getEl("subjModeSel").value = "portrait_cutout";
  await mod.__test.generateDesign();
  assert.equal(counts.updateSubjectTensorBody, 1, "initial photo should run updateSubjectTensor once");
  assert.equal(stats.subjectGetImageData, 1, "initial photo should run 128x128 getImageData once");

  // Non-subject generateDesign triggers: Shuffle, Format, Occasion, Language, Preset, Mood, Harmony, Model
  mod.__test.resetCounts();
  resetStats();

  await getEl("btnShuffle").dispatch("click");
  await getEl("btnShuffleTop").dispatch("click");
  await getEl("btnPaletteAuto").dispatch("click");

  getEl("fmtSelMobile").value = "story_9x16";
  await getEl("fmtSelMobile").dispatch("change", { target: getEl("fmtSelMobile") });

  getEl("occasionSel").value = "tihar";
  await getEl("occasionSel").dispatch("change");

  await getEl("btnLangToggle").dispatch("click");

  const fakeCard = { dataset: { mood: "m3_expressive", harm: "m3_tonal_expressive" } };
  await getEl("presetCards").dispatch("click", { target: { closest: () => fakeCard } });

  getEl("moodSel").value = "anthropic_editorial";
  await getEl("moodSel").dispatch("change");

  getEl("harmSel").value = "warm_editorial";
  await getEl("harmSel").dispatch("change");

  getEl("modelSel").value = "nepcanvas_l1";
  await getEl("modelSel").dispatch("change");

  assert.equal(counts.updateSubjectTensorBody, 0, "non-subject triggers must execute 0 updateSubjectTensor recomputations");
  assert.equal(stats.subjectGetImageData, 0, "non-subject triggers must execute 0 getImageData readbacks");

  // Switching subjModeSel to full_bleed_photo MUST recompute once
  mod.__test.resetCounts();
  resetStats();
  getEl("subjModeSel").value = "full_bleed_photo";
  await getEl("subjModeSel").dispatch("change");
  assert.equal(counts.updateSubjectTensorBody, 1, "mode change must recompute subject tensor once");
  assert.equal(stats.subjectGetImageData, 1, "mode change must read back 128x128 pixels once");

  // Subsequent shuffle in full_bleed_photo -> 0 recomputations
  mod.__test.resetCounts();
  resetStats();
  await getEl("btnShuffle").dispatch("click");
  assert.equal(counts.updateSubjectTensorBody, 0);
  assert.equal(stats.subjectGetImageData, 0);

  // Clicking #btnClearPhoto releases cutout shadow canvas, clears subjectImg refs, and resets bbox
  await getEl("btnClearPhoto").dispatch("click");
  assert.equal(state.subjectImg, null);
  assert.equal(state.subjectCutout, null);
  assert.equal(mod.__test.cutoutShadowCache.canvas, null, "cutout shadow offscreen canvas must be released on photo clear");
  assert.equal(mod.__test.cutoutShadowCache.img, null);
  assert.equal(mod.__test.backdropCache.subjectImg, null, "backdrop cache must not retain cleared subjectImg");
  assert.deepEqual(state.subjectBbox, [0.5, 0.5, 0, 0]);
});
