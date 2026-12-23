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

class FakeElement {
  constructor(tag = "div", id = "") {
    this.tagName = tag.toUpperCase();
    this.id = id;
    this.className = "";
    this.style = {};
    this.dataset = {};
    this.value = "";
    this.checked = false;
    this.disabled = false;
    this.textContent = "";
    this.children = [];
    this._listeners = new Map();
    const classSet = new Set();
    this.classList = {
      add: (c) => classSet.add(c),
      remove: (c) => classSet.delete(c),
      toggle: (c, force) =>
        force === undefined
          ? (classSet.has(c) ? classSet.delete(c) : classSet.add(c))
          : (force ? classSet.add(c) : classSet.delete(c)),
      contains: (c) => classSet.has(c),
    };
  }
  addEventListener(type, fn) {
    if (!this._listeners.has(type)) this._listeners.set(type, []);
    this._listeners.get(type).push(fn);
  }
  hasListener(type) {
    return (this._listeners.get(type)?.length || 0) > 0;
  }
  appendChild(child) { this.children.push(child); return child; }
  append(...nodes) { this.children.push(...nodes); }
  replaceChildren(...nodes) { this.children = [...nodes]; }
}

const SAMPLE_MANIFEST = {
  models: [
    {
      id: "v5_s1",
      name: "NepMatte v5 S1",
      status: "final",
      hw: [640, 384],
      sizes: { fp16: 2.9, fp32: 5.8 },
      files: {
        fp16: "nepmatte_v5_s1_640x384.fp16.onnx",
        fp32: "nepmatte_v5_s1_640x384.fp32.onnx",
      },
    },
    {
      id: "v6_s2",
      name: "NepMatte v6 S2",
      status: "final",
      hw: [640, 384],
      sizes: { fp16: 15.1, fp32: 30.0 },
      files: {
        fp16: "nepmatte_v6_s2_640x384.fp16.onnx",
        fp32: "nepmatte_v6_s2_640x384.fp32.onnx",
      },
    },
  ],
};

let instanceCounter = 0;

async function loadInstrumentedMain({
  ortLoader,
  fetchImpl,
  gpuAdapter = null,
  hasNavigatorGpu = true,
} = {}) {
  const elements = new Map();
  const makeEl = (id, tag = "div") => {
    const el = new FakeElement(tag, id);
    elements.set(id, el);
    return el;
  };
  for (const id of [
    "snack", "status", "models", "mload", "backend", "file", "camfile",
    "cam", "bench", "drop", "benchout", "stage", "timing", "save",
    "bsizewrap", "undo", "resetmask",
  ]) {
    makeEl(id);
  }
  makeEl("color", "input").value = "#ffffff";
  makeEl("transparent", "input").checked = false;
  makeEl("edgesnap", "input").checked = true;
  makeEl("idcrop", "input").checked = false;
  makeEl("bsize", "input").value = "28";

  const swatches = ["#ffffff", "#1c4abe"].map((c) => {
    const b = new FakeElement("button");
    b.dataset.c = c;
    return b;
  });
  const toolButtons = ["compare", "erase", "restore"].map((m) => {
    const b = new FakeElement("button");
    b.dataset.m = m;
    return b;
  });
  const famButtons = ["S", "L"].map((f) => {
    const b = new FakeElement("button");
    b.dataset.f = f;
    return b;
  });
  const mtableBody = new FakeElement("tbody");

  let requestAdapterCalls = 0;

  globalThis.self = { crossOriginIsolated: false };
  globalThis.window = new FakeElement("window");
  Object.defineProperty(globalThis, "navigator", {
    configurable: true,
    writable: true,
    value: {
      hardwareConcurrency: 4,
      gpu: hasNavigatorGpu
        ? {
            async requestAdapter() {
              requestAdapterCalls++;
              return typeof gpuAdapter === "function" ? gpuAdapter() : gpuAdapter;
            },
          }
        : undefined,
    },
  });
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
  globalThis.fetch = fetchImpl;
  globalThis.__mockMainImportOrt = ortLoader;

  let src = fs.readFileSync(path.join(ROOT, "main.js"), "utf8");
  src = src.replace(
    /from "\.\/image-guard\.js";/,
    `from ${JSON.stringify(pathToFileURL(path.join(ROOT, "image-guard.js")).href)};`
  );
  src = src.replace(
    "import(ORT_CDN_URL)",
    "globalThis.__mockMainImportOrt(ORT_CDN_URL)"
  );
  src += `
export const __test = {
  getSession: () => session,
  getCur: () => cur,
  getUsingEP: () => usingEP,
  getHasWebGPU: () => hasWebGPU,
  getFam: () => fam,
  loadOrt,
  probeWebGPU,
  selectModel,
  benchmark,
};
`;

  const dataUrl =
    "data:text/javascript;base64," +
    Buffer.from(`// main-loading instance ${++instanceCounter}\n` + src, "utf8").toString("base64");
  const mod = await import(dataUrl);
  return {
    mod,
    elements,
    swatches,
    toolButtons,
    famButtons,
    getRequestAdapterCalls: () => requestAdapterCalls,
  };
}

test("static audit: index.html and main.js parity, jsDelivr preconnect, non-blocking Poppins, and no static ORT import", () => {
  const rootHtml = fs.readFileSync(path.join(ROOT, "index.html"), "utf8");
  const webHtml = fs.readFileSync(path.join(ROOT, "apps/web/index.html"), "utf8");
  const rootJs = fs.readFileSync(path.join(ROOT, "main.js"), "utf8");
  const webJs = fs.readFileSync(path.join(ROOT, "apps/web/main.js"), "utf8");

  assert.equal(webHtml, rootHtml, "apps/web/index.html must be byte-identical to index.html");
  assert.equal(webJs, rootJs, "apps/web/main.js must be byte-identical to main.js");

  const linkTags = rootHtml.match(/<link\b[^>]*>/gi) || [];
  const hasJsDelivrPreconnect = linkTags.some(
    (tag) =>
      /\brel="preconnect"/i.test(tag) &&
      /\bhref="https:\/\/cdn\.jsdelivr\.net"/i.test(tag) &&
      /\bcrossorigin\b/i.test(tag)
  );
  assert.ok(hasJsDelivrPreconnect, "index.html must preconnect to https://cdn.jsdelivr.net with crossorigin");

  const htmlWithoutNoscript = rootHtml.replace(/<noscript>[\s\S]*?<\/noscript>/gi, "");
  const nonNoscriptLinks = htmlWithoutNoscript.match(/<link\b[^>]*>/gi) || [];
  const blockingFontLinks = nonNoscriptLinks.filter(
    (tag) => /fonts\.googleapis\.com/i.test(tag) && /\brel="stylesheet"/i.test(tag)
  );
  assert.equal(
    blockingFontLinks.length,
    0,
    `index.html must have zero render-blocking Google Fonts stylesheets outside <noscript>, found: ${blockingFontLinks.join(", ")}`
  );

  const preloadFontLinks = nonNoscriptLinks.filter(
    (tag) =>
      /fonts\.googleapis\.com\/css2\?family=Poppins/i.test(tag) &&
      /\brel="preload"/i.test(tag) &&
      /\bas="style"/i.test(tag)
  );
  assert.equal(preloadFontLinks.length, 1, "index.html must preload Poppins stylesheet non-blockingly");
  assert.match(
    rootHtml,
    /<noscript>\s*<link[^>]*fonts\.googleapis\.com\/css2\?family=Poppins[^>]*rel="stylesheet"[^>]*>\s*<\/noscript>/i,
    "index.html must include a <noscript> fallback for Poppins"
  );

  assert.doesNotMatch(
    rootJs,
    /^\s*import\s+.*onnxruntime-web/m,
    "main.js must not statically import onnxruntime-web at top level"
  );
});

test("UI listeners attach synchronously and manifest fetch starts before dynamic loadOrt() resolves", async () => {
  const ortDeferred = createDeferred();
  let ortImportCalls = 0;
  const fetchUrls = [];
  const createCalls = [];
  const modelBytes = new Uint8Array([1, 2, 3, 4]);

  const { mod, elements, famButtons, swatches } = await loadInstrumentedMain({
    ortLoader: () => {
      ortImportCalls++;
      return ortDeferred.promise;
    },
    fetchImpl: async (url) => {
      const u = String(url);
      fetchUrls.push(u);
      if (u.includes("manifest.json")) {
        return { ok: true, async json() { return SAMPLE_MANIFEST; } };
      }
      return { ok: true, async arrayBuffer() { return modelBytes.buffer.slice(0); } };
    },
    gpuAdapter: null,
  });

  // Immediately after module evaluation, BEFORE loadOrt() resolves:
  assert.equal(ortImportCalls, 1, "loadOrt() should be kicked off immediately during boot");
  assert.ok(
    fetchUrls.some((u) => u.startsWith("models/manifest.json?")),
    "models/manifest.json fetch must start before loadOrt() resolves"
  );
  assert.equal(elements.get("file").hasListener("change"), true, "#file change listener must be wired synchronously");
  assert.equal(elements.get("drop").hasListener("drop"), true, "#drop listener must be wired synchronously");
  assert.equal(typeof elements.get("bench").onclick, "function", "#bench onclick must be wired synchronously");
  assert.equal(typeof famButtons[1].onclick, "function", "#fam buttons must be wired synchronously");
  assert.equal(typeof swatches[0].onclick, "function", "#sw swatches must be wired synchronously");
  assert.equal(mod.__test.getSession(), null, "session must still be null before loadOrt() resolves");

  // UI family tab works immediately before ORT resolves
  famButtons[1].onclick();
  assert.equal(mod.__test.getFam(), "L");
  famButtons[0].onclick();
  assert.equal(mod.__test.getFam(), "S");

  // Resolve dynamic loadOrt()
  const fakeSession = {
    async run() { return { alpha: { data: new Float32Array(640 * 384) } }; },
    async release() {},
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
  await new Promise((r) => setTimeout(r, 30));

  assert.equal(fakeOrt.env.wasm.wasmPaths, "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.22.0/dist/");
  assert.equal(fakeOrt.env.wasm.numThreads, 1);
  assert.equal(createCalls.length, 1);
  assert.ok(createCalls[0].model instanceof Uint8Array);
  assert.equal(mod.__test.getSession(), fakeSession);
  assert.equal(elements.get("backend").textContent, "backend: wasm");
});

test("when navigator.gpu.requestAdapter() returns null, selectModel() downloads only FP32 and issues zero FP16 requests", async () => {
  const fetchUrls = [];
  const createCalls = [];
  const fakeSession = {
    async run() { return { alpha: { data: new Float32Array(640 * 384) } }; },
    async release() {},
  };
  const fakeOrt = {
    env: { wasm: {} },
    Tensor: class { constructor(type, data, dims) { this.type = type; this.data = data; this.dims = dims; } },
    InferenceSession: {
      async create(model, opts) {
        createCalls.push({ model, opts });
        return fakeSession;
      },
    },
  };

  const { mod, elements, getRequestAdapterCalls } = await loadInstrumentedMain({
    ortLoader: async () => fakeOrt,
    fetchImpl: async (url) => {
      const u = String(url);
      fetchUrls.push(u);
      if (u.includes("manifest.json")) {
        return { ok: true, async json() { return SAMPLE_MANIFEST; } };
      }
      return { ok: true, async arrayBuffer() { return new Uint8Array([7, 8, 9]).buffer; } };
    },
    gpuAdapter: null,
    hasNavigatorGpu: true,
  });

  await new Promise((r) => setTimeout(r, 30));

  assert.equal(getRequestAdapterCalls(), 1, "navigator.gpu.requestAdapter() must be probed once");
  assert.equal(mod.__test.getHasWebGPU(), false);

  const modelFetches = fetchUrls.filter((u) => u.endsWith(".onnx"));
  assert.equal(modelFetches.length, 1, "must download exactly 1 model binary on WASM fallback");
  assert.match(modelFetches[0], /\.fp32\.onnx$/, "must download FP32 binary directly");
  assert.equal(
    modelFetches.filter((u) => u.includes(".fp16.onnx")).length,
    0,
    "must issue zero FP16 requests when requestAdapter() returns null"
  );
  assert.equal(createCalls.length, 1);
  assert.deepEqual(createCalls[0].opts.executionProviders, ["wasm"]);
  assert.equal(elements.get("backend").textContent, "backend: wasm");

  // Also verify benchmark() works with dynamic loadOrt()
  await mod.__test.benchmark();
  assert.match(elements.get("benchout").textContent, /median .* ms · best .* ms · ≈ .* img\/s on wasm \(384×640, model only\)/);
});

test("when navigator.gpu.requestAdapter() returns an adapter, selectModel() downloads FP16 and uses WebGPU", async () => {
  const fetchUrls = [];
  const createCalls = [];
  const fakeSession = {
    async run() { return { alpha: { data: new Float32Array(640 * 384) } }; },
    async release() {},
  };
  const fakeOrt = {
    env: { wasm: {} },
    Tensor: class { constructor(type, data, dims) { this.type = type; this.data = data; this.dims = dims; } },
    InferenceSession: {
      async create(model, opts) {
        createCalls.push({ model, opts });
        return fakeSession;
      },
    },
  };

  const { mod, elements } = await loadInstrumentedMain({
    ortLoader: async () => fakeOrt,
    fetchImpl: async (url) => {
      const u = String(url);
      fetchUrls.push(u);
      if (u.includes("manifest.json")) {
        return { ok: true, async json() { return SAMPLE_MANIFEST; } };
      }
      return { ok: true, async arrayBuffer() { return new Uint8Array([1, 2]).buffer; } };
    },
    gpuAdapter: {},
    hasNavigatorGpu: true,
  });

  await new Promise((r) => setTimeout(r, 30));

  const modelFetches = fetchUrls.filter((u) => u.endsWith(".onnx"));
  assert.equal(modelFetches.length, 1);
  assert.match(modelFetches[0], /\.fp16\.onnx$/);
  assert.deepEqual(createCalls[0].opts.executionProviders, ["webgpu", "wasm"]);
  assert.equal(mod.__test.getUsingEP(), "webgpu");
  assert.equal(elements.get("backend").textContent, "backend: webgpu");
});

test("rapid model switching aborts prior fetch, releases prior session, and releases late stale sessions", async () => {
  const sessions = [];
  const fetchRecords = [];
  const createDeferreds = new Map();

  const fakeOrt = {
    env: { wasm: {} },
    Tensor: class { constructor(type, data, dims) { this.type = type; this.data = data; this.dims = dims; } },
    InferenceSession: {
      async create(model) {
        const tag = model[0];
        if (createDeferreds.has(tag)) {
          await createDeferreds.get(tag).promise;
        }
        const s = {
          tag,
          releaseCount: 0,
          async run() { return { alpha: { data: new Float32Array(640 * 384) } }; },
          async release() { this.releaseCount++; },
        };
        sessions.push(s);
        return s;
      },
    },
  };

  let slowFetchDeferred = null;
  let slowTag = null;

  const { mod } = await loadInstrumentedMain({
    ortLoader: async () => fakeOrt,
    fetchImpl: async (url, opts) => {
      const u = String(url);
      if (u.includes("manifest.json")) {
        return { ok: true, async json() { return SAMPLE_MANIFEST; } };
      }
      const tag = u.includes("v6_s2") ? 2 : 1;
      const rec = { url: u, tag, signal: opts?.signal };
      fetchRecords.push(rec);
      if (slowTag === tag && slowFetchDeferred) {
        await slowFetchDeferred.promise;
      }
      return { ok: true, async arrayBuffer() { return new Uint8Array([tag, 0, 0, 0]).buffer; } };
    },
    gpuAdapter: null,
  });

  await new Promise((r) => setTimeout(r, 30));
  assert.equal(sessions.length, 1);
  const s1 = sessions[0];
  assert.equal(s1.tag, 1);
  assert.equal(mod.__test.getSession(), s1);
  assert.equal(s1.releaseCount, 0);

  // 1. Switch from v5_s1 -> v6_s2: prior session s1 must be released
  await mod.__test.selectModel("v6_s2");
  assert.equal(s1.releaseCount, 1, "switching models must call release() on the prior session");
  assert.equal(sessions.length, 2);
  const s2 = sessions[1];
  assert.equal(s2.tag, 2);
  assert.equal(mod.__test.getSession(), s2);

  // 2. Rapid switch while fetch is in-flight: start slow v5_s1 fetch, then immediately switch to v6_s2
  slowFetchDeferred = createDeferred();
  slowTag = 1;
  const pSlow = mod.__test.selectModel("v5_s1");
  await new Promise((r) => setTimeout(r, 10));
  const slowRec = fetchRecords[fetchRecords.length - 1];
  assert.equal(slowRec.tag, 1);
  assert.ok(slowRec.signal, "fetch must receive an AbortSignal");
  assert.equal(slowRec.signal.aborted, false);

  slowTag = null;
  const pFast = mod.__test.selectModel("v6_s2");
  assert.equal(slowRec.signal.aborted, true, "newer selectModel() must abort prior in-flight fetch");

  await pFast;
  slowFetchDeferred.resolve();
  await pSlow;

  assert.equal(s2.releaseCount, 1, "prior s2 session must be released");
  const activeS2 = mod.__test.getSession();
  assert.equal(activeS2.tag, 2, "stale slow v5_s1 fetch must not overwrite newer v6_s2 session");

  // 3. Out-of-order InferenceSession.create(): slow v5_s1 create finishes AFTER fast v6_s2 -> late stale session released
  const staleCreateDef = createDeferred();
  createDeferreds.set(1, staleCreateDef);

  const pStaleCreate = mod.__test.selectModel("v5_s1");
  await new Promise((r) => setTimeout(r, 10));
  const pLatest = mod.__test.selectModel("v6_s2");
  await pLatest;
  const latestS2 = mod.__test.getSession();
  assert.equal(latestS2.tag, 2);

  staleCreateDef.resolve();
  await pStaleCreate;

  const staleSession = sessions.find((s) => s.tag === 1 && s !== s1);
  assert.ok(staleSession, "late stale session should have been created");
  assert.equal(staleSession.releaseCount, 1, "late stale session must be released instead of leaked");
  assert.equal(mod.__test.getSession(), latestS2, "active session must remain latest v6_s2");
});
