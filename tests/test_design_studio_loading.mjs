import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, "..");

function createDeferred() {
  let resolve, reject;
  const promise = new Promise((res, rej) => {
    resolve = res;
    reject = rej;
  });
  return { promise, resolve, reject };
}

class FakeCanvas {
  constructor(w = 0, h = 0) {
    this.width = w;
    this.height = h;
    this.style = {};
  }
  getContext() {
    const selfCanvas = this;
    return {
      filter: "none",
      imageSmoothingQuality: "high",
      globalCompositeOperation: "source-over",
      fillStyle: "",
      strokeStyle: "",
      lineWidth: 1,
      font: "",
      textAlign: "left",
      textBaseline: "alphabetic",
      globalAlpha: 1,
      shadowColor: "",
      shadowBlur: 0,
      shadowOffsetY: 0,
      save() {},
      restore() {},
      beginPath() {},
      closePath() {},
      moveTo() {},
      lineTo() {},
      arc() {},
      arcTo() {},
      fill() {},
      stroke() {},
      fillRect() {},
      strokeRect() {},
      clearRect() {},
      setLineDash() {},
      drawImage() {},
      fillText() {},
      measureText(t) { return { width: (t || "").length * 10 }; },
      createLinearGradient() { return { addColorStop() {} }; },
      createRadialGradient() { return { addColorStop() {} }; },
      createImageData(w, h) { return { width: w, height: h, data: new Uint8ClampedArray(w * h * 4) }; },
      getImageData(x, y, w, h) {
        const rw = w || selfCanvas.width || 16;
        const rh = h || selfCanvas.height || 16;
        return { width: rw, height: rh, data: new Uint8ClampedArray(rw * rh * 4) };
      },
      putImageData() {},
    };
  }
  getBoundingClientRect() { return { left: 0, top: 0, width: this.width || 400, height: this.height || 400 }; }
  toDataURL() { return "data:image/png;base64,"; }
  addEventListener() {}
  setPointerCapture() {}
}

class FakeElement {
  constructor(tag = "div", id = "") {
    this.tagName = tag.toUpperCase();
    this.id = id;
    this.className = "";
    this.style = {};
    this.dataset = {};
    this.value = "";
    this.checked = false;
    this.textContent = "";
    this.innerHTML = "";
    this.children = [];
    this._listeners = new Map();
    const classSet = new Set();
    this.classList = {
      add: (c) => classSet.add(c),
      remove: (c) => classSet.delete(c),
      toggle: (c, force) => (force === undefined ? (classSet.has(c) ? classSet.delete(c) : classSet.add(c)) : (force ? classSet.add(c) : classSet.delete(c))),
      contains: (c) => classSet.has(c),
    };
  }
  addEventListener(type, fn) {
    if (!this._listeners.has(type)) this._listeners.set(type, []);
    this._listeners.get(type).push(fn);
  }
  async dispatch(type, event = {}) {
    const fns = this._listeners.get(type) || [];
    for (const fn of fns) await fn(event);
  }
  appendChild(child) { this.children.push(child); return child; }
  querySelector() { return new FakeElement("div"); }
  querySelectorAll() { return []; }
  closest() { return null; }
  click() {}
}

function makeFakeInferenceOutput() {
  return {
    boxes: { data: new Float32Array(12 * 4).fill(0.5) },
    presence: { data: new Float32Array(12).fill(1) },
    layer_props: { data: new Float32Array(12 * 8).fill(0.5) },
    palette: { data: new Float32Array(6 * 3).fill(0.5) },
    global_style: { data: new Float32Array(16).fill(0.2) },
  };
}

let instanceCounter = 0;

async function loadInstrumentedDesign({
  ortLoader,
  fetchImpl,
  gpuAdapter = null,
  initialMood = "m3_expressive",
  fontsReadyPromise = Promise.resolve(),
} = {}) {
  const elements = new Map();
  const getEl = (id) => {
    if (!elements.has(id)) {
      const el = id === "posterCanvas" ? new FakeCanvas(1080, 1350) : new FakeElement("div", id);
      el.id = id;
      if (id === "moodSel") el.value = initialMood;
      if (id === "subjModeSel") el.value = "none";
      if (id === "harmSel") el.value = "m3_tonal_expressive";
      if (id === "occasionSel") el.value = "dashain";
      if (id === "modelSel") el.value = "nepcanvas_s1";
      if (id === "chkRectify") el.checked = true;
      elements.set(id, el);
    }
    return elements.get(id);
  };

  const headLinks = [];
  const fontListeners = new Map();

  globalThis.self = { crossOriginIsolated: false };
  globalThis.window = { addEventListener() {} };
  Object.defineProperty(globalThis, "navigator", {
    configurable: true,
    writable: true,
    value: {
      hardwareConcurrency: 4,
      gpu: gpuAdapter === undefined ? undefined : {
        async requestAdapter() {
          return typeof gpuAdapter === "function" ? gpuAdapter() : gpuAdapter;
        },
      },
    },
  });
  globalThis.document = {
    head: {
      appendChild(node) {
        headLinks.push(node);
        return node;
      },
    },
    fonts: {
      ready: fontsReadyPromise,
      addEventListener(type, fn) {
        if (!fontListeners.has(type)) fontListeners.set(type, []);
        fontListeners.get(type).push(fn);
      },
    },
    getElementById: getEl,
    createElement: (tag) => (tag === "canvas" ? new FakeCanvas() : new FakeElement(tag)),
    querySelector: () => new FakeElement("div"),
    querySelectorAll: () => [],
  };
  globalThis.fetch = fetchImpl || (async () => ({ ok: false, status: 404 }));
  globalThis.__mockImportOrt = ortLoader;

  let src = fs.readFileSync(path.join(ROOT, "design.js"), "utf8");
  src = src.replace(
    /from "\.\/image-guard\.js";/,
    `from ${JSON.stringify(pathToFileURL(path.join(ROOT, "image-guard.js")).href)};`
  );
  src = src.replace(
    "import(ORT_CDN_URL)",
    "globalThis.__mockImportOrt(ORT_CDN_URL)"
  );
  src = src.replace(
    "function applyRectifierAndRender(msLabel) {",
    "const __events = []; let __renderCanvasCount = 0;\nfunction applyRectifierAndRender(msLabel) { __events.push({ type: 'applyRectifierAndRender', msLabel });"
  );
  src = src.replace(
    "function renderCanvas(forExport = false) {",
    "function renderCanvas(forExport = false) { __renderCanvasCount++;"
  );
  src += `
export const __test = {
  state,
  events: __events,
  getRenderCanvasCount: () => __renderCanvasCount,
  resetRenderCanvasCount: () => { __renderCanvasCount = 0; },
  loadNepCanvas,
  loadOrt,
  runNepMatteCutout,
  generateDesign,
};
`;

  const dataUrl = "data:text/javascript;base64," + Buffer.from(`// instance ${++instanceCounter}\n` + src, "utf8").toString("base64");
  const mod = await import(dataUrl);
  return { mod, elements, getEl, headLinks, fontListeners };
}

test("static audit: preconnect, non-blocking fonts, deferred ort import, no HEAD, and mirror parity", () => {
  const rootHtml = fs.readFileSync(path.join(ROOT, "design.html"), "utf8");
  const webHtml = fs.readFileSync(path.join(ROOT, "apps/web/design.html"), "utf8");
  const rootJs = fs.readFileSync(path.join(ROOT, "design.js"), "utf8");
  const webJs = fs.readFileSync(path.join(ROOT, "apps/web/design.js"), "utf8");

  assert.equal(webHtml, rootHtml, "apps/web/design.html must be byte-identical to design.html");
  assert.equal(webJs, rootJs, "apps/web/design.js must be byte-identical to design.js");

  assert.match(rootHtml, /<link[^>]+rel="preconnect"[^>]+href="https:\/\/cdn\.jsdelivr\.net"/i, "design.html must preconnect to cdn.jsdelivr.net");

  const htmlWithoutNoscript = rootHtml.replace(/<noscript>[\s\S]*?<\/noscript>/gi, "");
  assert.doesNotMatch(
    htmlWithoutNoscript,
    /<link[^>]+rel="stylesheet"[^>]*fonts\.googleapis\.com/i,
    "design.html must have zero render-blocking Google Fonts stylesheets"
  );
  assert.doesNotMatch(
    htmlWithoutNoscript,
    /Instrument\+Serif|Noto\+Serif\+Devanagari|Playfair\+Display/,
    "serif fonts must be deferred out of design.html head"
  );

  assert.doesNotMatch(
    rootJs,
    /^\s*import\s+.*onnxruntime-web/m,
    "design.js must not statically import onnxruntime-web at top level"
  );
  assert.doesNotMatch(
    rootJs,
    /method:\s*["']HEAD["']/,
    "design.js must not issue HEAD requests in loadNepCanvas()"
  );
});

test("init() renders Instant Preview synchronously before dynamic ort import resolves", async () => {
  const ortDeferred = createDeferred();
  let ortImportCalls = 0;
  const fetchCalls = [];
  const createCalls = [];
  const modelPayload = new Uint8Array([1, 2, 3, 4, 5, 6, 7, 8]);

  const { mod, getEl } = await loadInstrumentedDesign({
    ortLoader: () => {
      ortImportCalls++;
      return ortDeferred.promise;
    },
    fetchImpl: async (url, opts) => {
      fetchCalls.push({ url, method: opts?.method || "GET", signal: opts?.signal });
      return { ok: true, async arrayBuffer() { return modelPayload.buffer.slice(0); } };
    },
    gpuAdapter: {},
  });

  // Immediately after module evaluation, BEFORE ort dynamic import resolves:
  assert.equal(ortImportCalls, 1, "loadOrt() should be kicked off after instant preview");
  assert.equal(fetchCalls.length, 1, "model GET fetch should start in parallel with loadOrt()");
  assert.equal(fetchCalls[0].method, "GET");
  assert.ok(
    mod.__test.events.some((e) => e.type === "applyRectifierAndRender" && e.msLabel === "instant"),
    "init() must invoke applyRectifierAndRender('instant') before dynamic import() resolves"
  );
  assert.equal(getEl("statTime").textContent, "instant");
  assert.equal(mod.__test.state.session, null);

  // Now resolve the dynamic ort import
  const fakeSession = {
    released: false,
    async run() { return makeFakeInferenceOutput(); },
    async release() { this.released = true; },
  };
  const fakeOrt = {
    env: { wasm: { wasmPaths: "", numThreads: 0 } },
    Tensor: class { constructor(type, data, dims) { this.type = type; this.data = data; this.dims = dims; } },
    InferenceSession: {
      async create(model, opts) {
        createCalls.push({ model, opts });
        return fakeSession;
      },
    },
  };
  ortDeferred.resolve(fakeOrt);
  await new Promise((r) => setTimeout(r, 25));

  assert.equal(fakeOrt.env.wasm.wasmPaths, "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.22.0/dist/");
  assert.equal(fakeOrt.env.wasm.numThreads, 1);
  assert.equal(createCalls.length, 1);
  assert.ok(createCalls[0].model instanceof Uint8Array, "InferenceSession.create must receive Uint8Array bytes");
  assert.equal(createCalls[0].model.byteLength, modelPayload.byteLength);
  assert.equal(mod.__test.state.session, fakeSession);
  assert.equal(getEl("ncBackend").textContent, "WebGPU");
});

test("loadNepCanvas() issues 1 GET, 0 HEAD, and reuses the same Uint8Array buffer on WebGPU-to-WASM fallback", async () => {
  const fetchCalls = [];
  const createCalls = [];
  const modelPayload = new Uint8Array(64).fill(42);
  const wasmSession = {
    async run() { return makeFakeInferenceOutput(); },
    async release() {},
  };

  const fakeOrt = {
    env: { wasm: {} },
    Tensor: class { constructor(type, data, dims) { this.type = type; this.data = data; this.dims = dims; } },
    InferenceSession: {
      async create(model, opts) {
        createCalls.push({ model, opts });
        if (opts.executionProviders.includes("webgpu")) {
          throw new Error("WebGPU adapter compilation failed");
        }
        return wasmSession;
      },
    },
  };

  const { mod, getEl } = await loadInstrumentedDesign({
    ortLoader: async () => fakeOrt,
    fetchImpl: async (url, opts) => {
      fetchCalls.push({ url, method: opts?.method || "GET" });
      return { ok: true, async arrayBuffer() { return modelPayload.buffer.slice(0); } };
    },
    gpuAdapter: {},
  });

  await new Promise((r) => setTimeout(r, 25));

  assert.equal(fetchCalls.length, 1, "must issue exactly 1 fetch during WebGPU-to-WASM fallback");
  assert.equal(fetchCalls.filter((c) => c.method === "HEAD").length, 0, "must issue 0 HEAD requests");
  assert.equal(fetchCalls[0].method, "GET");
  assert.equal(createCalls.length, 2, "must attempt WebGPU then fall back to WASM");
  assert.ok(createCalls[0].model instanceof Uint8Array);
  assert.strictEqual(createCalls[1].model, createCalls[0].model, "WASM fallback must reuse the exact same Uint8Array buffer");
  assert.deepEqual(createCalls[1].opts.executionProviders, ["wasm"]);
  assert.equal(mod.__test.state.session, wasmSession);
  assert.equal(mod.__test.state.engineMode, "wasm");
  assert.equal(getEl("ncBackend").textContent, "WASM");
});

test("switching models releases prior session, aborts in-flight fetch, and releases late stale sessions", async () => {
  const sessions = [];
  const fetchRecords = [];
  const createDeferreds = new Map();

  const fakeOrt = {
    env: { wasm: {} },
    Tensor: class { constructor(type, data, dims) { this.type = type; this.data = data; this.dims = dims; } },
    InferenceSession: {
      async create(model, opts) {
        const tag = model[0];
        if (createDeferreds.has(tag)) {
          await createDeferreds.get(tag).promise;
        }
        const s = {
          tag,
          releaseCount: 0,
          async run() { return makeFakeInferenceOutput(); },
          async release() { this.releaseCount++; },
        };
        sessions.push(s);
        return s;
      },
    },
  };

  const slowFetchDeferred = createDeferred();
  let useSlowFetchForTag = null;

  const { mod, getEl } = await loadInstrumentedDesign({
    ortLoader: async () => fakeOrt,
    fetchImpl: async (url, opts) => {
      const rec = { url, signal: opts?.signal };
      fetchRecords.push(rec);
      const tag = url.includes("nepcanvas_l1") ? 2 : 1;
      if (useSlowFetchForTag === tag) {
        await slowFetchDeferred.promise;
      }
      return { ok: true, async arrayBuffer() { return new Uint8Array([tag, 0, 0, 0]).buffer; } };
    },
    gpuAdapter: null,
  });

  await new Promise((r) => setTimeout(r, 25));
  assert.equal(sessions.length, 1);
  const s1 = sessions[0];
  assert.equal(mod.__test.state.session, s1);
  assert.equal(s1.releaseCount, 0);

  // 1. Switch #modelSel from S1 -> L1: prior session s1 must be released
  getEl("modelSel").value = "nepcanvas_l1";
  await getEl("modelSel").dispatch("change");
  assert.equal(s1.releaseCount, 1, "switching models must call release() on the prior session");
  assert.equal(sessions.length, 2);
  const l1 = sessions[1];
  assert.equal(mod.__test.state.session, l1);

  // 2. Rapid switch: start slow S1 fetch, then immediately switch to L1 -> S1 AbortSignal aborted
  useSlowFetchForTag = 1;
  const pSlow = mod.__test.loadNepCanvas("nepcanvas_s1");
  await new Promise((r) => setTimeout(r, 5));
  const slowRec = fetchRecords[fetchRecords.length - 1];
  assert.equal(slowRec.signal.aborted, false);

  useSlowFetchForTag = null;
  const pFast = mod.__test.loadNepCanvas("nepcanvas_l1");
  assert.equal(slowRec.signal.aborted, true, "new model load must abort prior in-flight fetch");

  await pFast;
  slowFetchDeferred.resolve();
  await pSlow;

  assert.equal(l1.releaseCount, 1, "previous L1 session must be released before replacement");
  const activeL1 = mod.__test.state.session;
  assert.equal(activeL1.tag, 2, "stale slow S1 load must not overwrite newer L1 session");

  // 3. Out-of-order InferenceSession.create(): slow S1 create finishes AFTER fast L1 -> stale S1 session released
  const staleCreateDef = createDeferred();
  createDeferreds.set(1, staleCreateDef);

  const pStaleCreate = mod.__test.loadNepCanvas("nepcanvas_s1");
  await new Promise((r) => setTimeout(r, 10));
  const pNewL1 = mod.__test.loadNepCanvas("nepcanvas_l1");
  await pNewL1;
  const latestL1 = mod.__test.state.session;
  assert.equal(latestL1.tag, 2);

  staleCreateDef.resolve();
  await pStaleCreate;

  const staleSession = sessions.find((s) => s.tag === 1 && s !== s1);
  assert.ok(staleSession, "stale session should have been created late");
  assert.equal(staleSession.releaseCount, 1, "late stale session must be released instead of leaked");
  assert.equal(mod.__test.state.session, latestL1, "active session must remain latest L1");
});

test("offline / 404 and dual-provider failures gracefully fall back to Instant Preview", async () => {
  const fakeOrt = {
    env: { wasm: {} },
    Tensor: class {},
    InferenceSession: {
      async create() { throw new Error("both providers failed"); },
    },
  };

  const { mod, getEl } = await loadInstrumentedDesign({
    ortLoader: async () => fakeOrt,
    fetchImpl: async () => ({ ok: false, status: 404 }),
    gpuAdapter: {},
  });

  await new Promise((r) => setTimeout(r, 20));
  assert.equal(mod.__test.state.session, null);
  assert.equal(mod.__test.state.engineMode, "preview");
  assert.equal(getEl("ncBackend").textContent, "Instant Preview");

  // Now simulate 200 OK bytes but both WebGPU and WASM session creation throw
  globalThis.fetch = async () => ({ ok: true, async arrayBuffer() { return new Uint8Array([9, 9]).buffer; } });
  await mod.__test.loadNepCanvas("nepcanvas_l1");
  assert.equal(mod.__test.state.session, null);
  assert.equal(mod.__test.state.engineMode, "preview");
  assert.equal(getEl("ncBackend").textContent, "Instant Preview");
});

test("serif fonts are deferred on m3_expressive startup, loaded on serif mood selection, and redraw canvas on load", async () => {
  const { mod, getEl, headLinks } = await loadInstrumentedDesign({
    ortLoader: async () => ({
      env: { wasm: {} },
      Tensor: class {},
      InferenceSession: { async create() { throw new Error("offline"); } },
    }),
    fetchImpl: async () => ({ ok: false, status: 404 }),
    initialMood: "m3_expressive",
  });

  await new Promise((r) => setTimeout(r, 15));
  assert.equal(headLinks.length, 0, "default m3_expressive startup must not load serif stylesheet");

  // Switch to anthropic_editorial -> triggers deferred serif font load
  getEl("moodSel").value = "anthropic_editorial";
  await getEl("moodSel").dispatch("change");

  assert.equal(headLinks.length, 1, "selecting serif mood must inject deferred serif stylesheet");
  assert.match(headLinks[0].href, /Instrument\+Serif/);
  assert.match(headLinks[0].href, /Noto\+Serif\+Devanagari/);
  assert.match(headLinks[0].href, /Playfair\+Display/);

  // Firing link.onload should redraw the canvas once document.fonts.ready resolves
  mod.__test.resetRenderCanvasCount();
  headLinks[0].onload();
  await new Promise((r) => setTimeout(r, 15));
  assert.ok(mod.__test.getRenderCanvasCount() >= 1, "canvas must redraw when deferred serif fonts finish loading");
});

test("runNepMatteCutout() loads ort dynamically and produces a cutout canvas", async () => {
  let ortCalls = 0;
  const fakeOrt = {
    env: { wasm: {} },
    Tensor: class { constructor(type, data, dims) { this.type = type; this.data = data; this.dims = dims; } },
    InferenceSession: {
      async create() {
        return {
          async run({ image }) {
            const [, , h, w] = image.dims;
            return { alpha: { data: new Float32Array(h * w).fill(0.9) } };
          },
          async release() {},
        };
      },
    },
  };

  const { mod, getEl } = await loadInstrumentedDesign({
    ortLoader: async () => { ortCalls++; return fakeOrt; },
    fetchImpl: async () => ({ ok: false, status: 404 }),
    gpuAdapter: null,
  });

  await new Promise((r) => setTimeout(r, 15));
  const cutout = await mod.__test.runNepMatteCutout({ width: 320, height: 240 });
  assert.equal(ortCalls, 1, "loadOrt() must be memoized across loadNepCanvas() and runNepMatteCutout()");
  assert.equal(cutout.width, 320);
  assert.equal(cutout.height, 240);
  assert.match(getEl("matteStatus").textContent, /Cutout ready/i);
});
