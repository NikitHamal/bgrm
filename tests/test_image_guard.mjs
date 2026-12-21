import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import { registerHooks } from "node:module";

import {
  MAX_FILE_BYTES,
  MAX_SOURCE_PIXELS,
  MAX_SOURCE_DIM,
  MAX_WORK_SIDE,
  ImageGuardError,
  parseImageDimensions,
  decodeBoundedImage,
} from "../image-guard.js";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, "..");

// ---- Helpers to construct minimal valid image headers ----

function makePngHeader(width, height) {
  // 45-byte minimal PNG header (signature + IHDR + IEND)
  const buf = new Uint8Array(45);
  // PNG signature
  buf.set([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a], 0);
  // IHDR length = 13
  buf[11] = 13;
  // "IHDR"
  buf.set([0x49, 0x48, 0x44, 0x52], 12);
  const dv = new DataView(buf.buffer);
  dv.setUint32(16, width, false);
  dv.setUint32(20, height, false);
  buf[24] = 8; // bit depth
  buf[25] = 6; // RGBA
  // IEND chunk at 33..44
  buf.set([0x49, 0x45, 0x4e, 0x44], 37);
  return buf;
}

function makeJpegHeader(width, height, sofMarker = 0xc0) {
  // SOI + APP0 (16 bytes) + SOF segment
  const buf = new Uint8Array(2 + 18 + 11);
  const dv = new DataView(buf.buffer);
  buf[0] = 0xff; buf[1] = 0xd8; // SOI
  buf[2] = 0xff; buf[3] = 0xe0; // APP0
  dv.setUint16(4, 16, false);   // APP0 length
  buf[20] = 0xff; buf[21] = sofMarker; // SOF0 or SOF2
  dv.setUint16(22, 11, false);  // SOF length
  buf[24] = 8;                  // precision
  dv.setUint16(25, height, false);
  dv.setUint16(27, width, false);
  return buf;
}

function makeGifHeader(width, height, version = "GIF89a") {
  const buf = new Uint8Array(13);
  for (let i = 0; i < 6; i++) buf[i] = version.charCodeAt(i);
  const dv = new DataView(buf.buffer);
  dv.setUint16(6, width, true);
  dv.setUint16(8, height, true);
  return buf;
}

function makeWebpVp8x(width, height) {
  const buf = new Uint8Array(30);
  buf.set([..."RIFF"].map((c) => c.charCodeAt(0)), 0);
  buf.set([..."WEBP"].map((c) => c.charCodeAt(0)), 8);
  buf.set([..."VP8X"].map((c) => c.charCodeAt(0)), 12);
  const w = width - 1, h = height - 1;
  buf[24] = w & 0xff; buf[25] = (w >> 8) & 0xff; buf[26] = (w >> 16) & 0xff;
  buf[27] = h & 0xff; buf[28] = (h >> 8) & 0xff; buf[29] = (h >> 16) & 0xff;
  return buf;
}

function makeWebpVp8(width, height) {
  const buf = new Uint8Array(30);
  buf.set([..."RIFF"].map((c) => c.charCodeAt(0)), 0);
  buf.set([..."WEBP"].map((c) => c.charCodeAt(0)), 8);
  buf.set([..."VP8 "].map((c) => c.charCodeAt(0)), 12);
  buf[23] = 0x9d; buf[24] = 0x01; buf[25] = 0x2a;
  const dv = new DataView(buf.buffer);
  dv.setUint16(26, width & 0x3fff, true);
  dv.setUint16(28, height & 0x3fff, true);
  return buf;
}

function makeWebpVp8l(width, height) {
  const buf = new Uint8Array(25);
  buf.set([..."RIFF"].map((c) => c.charCodeAt(0)), 0);
  buf.set([..."WEBP"].map((c) => c.charCodeAt(0)), 8);
  buf.set([..."VP8L"].map((c) => c.charCodeAt(0)), 12);
  buf[20] = 0x2f;
  const bits = ((width - 1) & 0x3fff) | (((height - 1) & 0x3fff) << 14);
  new DataView(buf.buffer).setUint32(21, bits >>> 0, true);
  return buf;
}

function makeMockFile(bytes, { size = bytes.byteLength, name = "test.png", declaredDims = null } = {}) {
  return {
    name,
    size,
    _bytes: bytes,
    _declaredDims: declaredDims,
    slice(start = 0, end = bytes.byteLength) {
      const sliced = bytes.slice(start, Math.min(end, bytes.byteLength));
      return {
        async arrayBuffer() {
          return sliced.buffer.slice(sliced.byteOffset, sliced.byteOffset + sliced.byteLength);
        },
      };
    },
    async arrayBuffer() {
      return bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength);
    },
  };
}

// ---- 1. Unit tests for parseImageDimensions ----

test("parseImageDimensions parses PNG, JPEG, GIF, and WebP headers", () => {
  assert.deepEqual(parseImageDimensions(makePngHeader(16384, 16384)), { width: 16384, height: 16384, format: "png" });
  assert.deepEqual(parseImageDimensions(makeJpegHeader(4032, 3024, 0xc0)), { width: 4032, height: 3024, format: "jpeg" });
  assert.deepEqual(parseImageDimensions(makeJpegHeader(2048, 1536, 0xc2)), { width: 2048, height: 1536, format: "jpeg" });
  assert.deepEqual(parseImageDimensions(makeGifHeader(640, 480, "GIF87a")), { width: 640, height: 480, format: "gif" });
  assert.deepEqual(parseImageDimensions(makeGifHeader(1200, 900, "GIF89a")), { width: 1200, height: 900, format: "gif" });
  assert.deepEqual(parseImageDimensions(makeWebpVp8x(3840, 2160)), { width: 3840, height: 2160, format: "webp" });
  assert.deepEqual(parseImageDimensions(makeWebpVp8(1920, 1080)), { width: 1920, height: 1080, format: "webp" });
  assert.deepEqual(parseImageDimensions(makeWebpVp8l(1024, 768)), { width: 1024, height: 768, format: "webp" });
  assert.equal(parseImageDimensions(new Uint8Array([0x00, 0x00, 0x00, 0x1c, 0x66, 0x74, 0x79, 0x70])), null);
  assert.equal(parseImageDimensions(new Uint8Array(0)), null);
});

// ---- 2. Unit tests for decodeBoundedImage ----

test("decodeBoundedImage enforces file size, header dimensions, resize options, and post-decode fallback", async () => {
  const prevCreateImageBitmap = globalThis.createImageBitmap;
  const calls = [];
  globalThis.createImageBitmap = async (file, opts) => {
    calls.push({ file, opts });
    if (file.name === "corrupt.png") throw new Error("decode failed");
    const dims = file._declaredDims || parseImageDimensions(file._bytes) || { width: 800, height: 600 };
    let w = dims.width, h = dims.height;
    if (opts?.resizeWidth) {
      h = Math.max(1, Math.round((h * opts.resizeWidth) / w));
      w = opts.resizeWidth;
    } else if (opts?.resizeHeight) {
      w = Math.max(1, Math.round((w * opts.resizeHeight) / h));
      h = opts.resizeHeight;
    }
    return { width: w, height: h, closed: false, close() { this.closed = true; } };
  };

  try {
    // 100 MiB file rejected before createImageBitmap
    const hugeFile = makeMockFile(makePngHeader(800, 600), { size: 100 * 1024 * 1024, name: "huge.png" });
    await assert.rejects(() => decodeBoundedImage(hugeFile), ImageGuardError);
    assert.equal(calls.length, 0);

    // 45-byte 16384x16384 PNG bomb rejected before createImageBitmap
    const pngBomb = makeMockFile(makePngHeader(16384, 16384), { name: "bomb.png" });
    assert.equal(pngBomb.size, 45);
    await assert.rejects(() => decodeBoundedImage(pngBomb), ImageGuardError);
    assert.equal(calls.length, 0);

    // Dimension > MAX_SOURCE_DIM rejected
    const widePng = makeMockFile(makePngHeader(MAX_SOURCE_DIM + 1, 1000), { name: "wide.png" });
    await assert.rejects(() => decodeBoundedImage(widePng), ImageGuardError);
    assert.equal(calls.length, 0);

    // Pixels > MAX_SOURCE_PIXELS rejected (6000 * 5000 = 30M > 25M)
    const mpPng = makeMockFile(makePngHeader(6000, 5000), { name: "30mp.png" });
    await assert.rejects(() => decodeBoundedImage(mpPng), ImageGuardError);
    assert.equal(calls.length, 0);

    // Valid 3200x2400 landscape PNG passes resizeWidth = MAX_WORK_SIDE
    const landPng = makeMockFile(makePngHeader(3200, 2400), { name: "land.png" });
    const landBmp = await decodeBoundedImage(landPng);
    assert.equal(calls.length, 1);
    assert.equal(calls[0].opts.resizeWidth, MAX_WORK_SIDE);
    assert.equal(calls[0].opts.resizeHeight, undefined);
    assert.equal(landBmp.width, MAX_WORK_SIDE);
    assert.equal(landBmp.height, 1200);

    // Valid 1200x2400 portrait PNG passes resizeHeight = MAX_WORK_SIDE
    const portPng = makeMockFile(makePngHeader(1200, 2400), { name: "port.png" });
    const portBmp = await decodeBoundedImage(portPng);
    assert.equal(calls.length, 2);
    assert.equal(calls[1].opts.resizeHeight, MAX_WORK_SIDE);
    assert.equal(calls[1].opts.resizeWidth, undefined);
    assert.equal(portBmp.width, 800);
    assert.equal(portBmp.height, MAX_WORK_SIDE);

    // Valid 800x600 PNG does not force resize options
    const smallPng = makeMockFile(makePngHeader(800, 600), { name: "small.png" });
    const smallBmp = await decodeBoundedImage(smallPng);
    assert.equal(calls.length, 3);
    assert.equal(calls[2].opts.resizeWidth, undefined);
    assert.equal(calls[2].opts.resizeHeight, undefined);
    assert.equal(smallBmp.width, 800);
    assert.equal(smallBmp.height, 600);

    // Unknown format (e.g. AVIF) decoding to oversized bitmap is closed and rejected post-decode
    let lastCreatedBmp = null;
    const prevStub = globalThis.createImageBitmap;
    globalThis.createImageBitmap = async (file, opts) => {
      const bmp = await prevStub(file, opts);
      lastCreatedBmp = bmp;
      return bmp;
    };
    const unknownOversized = makeMockFile(new Uint8Array([0, 0, 0, 28, 102, 116, 121, 112]), {
      name: "huge.avif",
      declaredDims: { width: 10000, height: 10000 },
    });
    await assert.rejects(() => decodeBoundedImage(unknownOversized), ImageGuardError);
    assert.equal(lastCreatedBmp.closed, true);
    globalThis.createImageBitmap = prevStub;

    // Corrupted file triggers friendly ImageGuardError
    const corrupt = makeMockFile(makePngHeader(400, 400), { name: "corrupt.png" });
    await assert.rejects(() => decodeBoundedImage(corrupt), ImageGuardError);
  } finally {
    globalThis.createImageBitmap = prevCreateImageBitmap;
  }
});

// ---- 3. Offline Node integration harness for main.js and design.js ----

// Register a module hook to stub the CDN onnxruntime-web import offline
const ORT_STUB_SOURCE = `
export const env = { wasm: { wasmPaths: "", numThreads: 1 } };
export class Tensor {
  constructor(type, data, dims) { this.type = type; this.data = data; this.dims = dims; }
}
export const InferenceSession = {
  async create() {
    return {
      async run(feeds) {
        const img = feeds.image;
        if (img) {
          const h = img.dims[2], w = img.dims[3];
          return { alpha: { data: new Float32Array(h * w).fill(0.8) } };
        }
        return {
          boxes: { data: new Float32Array(12 * 4).fill(0.5) },
          presence: { data: new Float32Array(12).fill(1) },
          layer_props: { data: new Float32Array(12 * 8).fill(0.5) },
          palette: { data: new Float32Array(6 * 3).fill(0.5) },
          global_style: { data: new Float32Array(16).fill(0.5) },
        };
      },
    };
  },
};
`;

registerHooks({
  resolve(specifier, context, nextResolve) {
    if (specifier.startsWith("https://cdn.jsdelivr.net/npm/onnxruntime-web")) {
      return { shortCircuit: true, url: "ort-stub://onnxruntime-web" };
    }
    return nextResolve(specifier, context);
  },
  load(url, context, nextLoad) {
    if (url === "ort-stub://onnxruntime-web") {
      return { shortCircuit: true, format: "module", source: ORT_STUB_SOURCE };
    }
    return nextLoad(url, context);
  },
});

function createMockCanvasClass(canvasAllocs) {
  return class MockCanvas {
    constructor(w = 0, h = 0) {
      this._w = w;
      this._h = h;
      this.style = {};
      if (w > 0 && h > 0) canvasAllocs.push({ width: w, height: h, pixels: w * h });
    }
    get width() { return this._w; }
    set width(v) {
      this._w = v;
      if (this._w > 0 && this._h > 0) canvasAllocs.push({ width: this._w, height: this._h, pixels: this._w * this._h });
    }
    get height() { return this._h; }
    set height(v) {
      this._h = v;
      if (this._w > 0 && this._h > 0) canvasAllocs.push({ width: this._w, height: this._h, pixels: this._w * this._h });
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
        ellipse() {},
        quadraticCurveTo() {},
        bezierCurveTo() {},
        clip() {},
        scale() {},
        fill() {},
        stroke() {},
        fillRect() {},
        strokeRect() {},
        clearRect() {},
        setLineDash() {},
        translate() {},
        rotate() {},
        drawImage() {},
        fillText() {},
        measureText(t) { return { width: (t || "").length * 10 }; },
        createLinearGradient() { return { addColorStop() {} }; },
        createRadialGradient() { return { addColorStop() {} }; },
        createImageData(w, h) { return { width: w, height: h, data: new Uint8ClampedArray(w * h * 4) }; },
        getImageData(x, y, w, h) {
          const rw = w || selfCanvas._w, rh = h || selfCanvas._h;
          return { width: rw, height: rh, data: new Uint8ClampedArray(rw * rh * 4) };
        },
        putImageData() {},
      };
    }
    getBoundingClientRect() { return { left: 0, top: 0, width: this._w || 400, height: this._h || 400 }; }
    toDataURL() { return "data:image/png;base64,"; }
    async convertToBlob() { return new Blob([]); }
    addEventListener() {}
  };
}

function createMockElement(tag, canvasAllocs, MockCanvas) {
  if (tag === "canvas") return new MockCanvas();
  const listeners = new Map();
  const classSet = new Set();
  return {
    tagName: tag.toUpperCase(),
    style: {},
    dataset: {},
    value: "",
    checked: false,
    disabled: false,
    textContent: "",
    innerHTML: "",
    children: [],
    classList: {
      add(c) { classSet.add(c); },
      remove(c) { classSet.delete(c); },
      toggle(c, force) { force ? classSet.add(c) : classSet.delete(c); },
      contains(c) { return classSet.has(c); },
    },
    addEventListener(ev, fn) {
      if (!listeners.has(ev)) listeners.set(ev, []);
      listeners.get(ev).push(fn);
    },
    async dispatchEvent(ev, payload = {}) {
      const fns = listeners.get(ev) || [];
      for (const fn of fns) {
        await fn(payload);
      }
    },
    appendChild(child) { this.children.push(child); return child; },
    append(...nodes) { this.children.push(...nodes); },
    replaceChildren(...nodes) { this.children = [...nodes]; },
    insertAdjacentHTML() {},
    querySelector() { return createMockElement("div", canvasAllocs, MockCanvas); },
    querySelectorAll() { return []; },
    closest() { return null; },
    click() {},
    getBoundingClientRect() { return { left: 0, top: 0, width: 400, height: 400 }; },
    setPointerCapture() {},
  };
}

function installBrowserGlobals({ decodeCalls, canvasAllocs, closedBitmaps }) {
  const MockCanvas = createMockCanvasClass(canvasAllocs);
  const elements = new Map();
  const getEl = (id) => {
    if (!elements.has(id)) {
      const tag = id === "posterCanvas" ? "canvas" : "div";
      const el = createMockElement(tag, canvasAllocs, MockCanvas);
      el.id = id;
      if (id === "color") el.value = "#ffffff";
      if (id === "bsize") el.value = "28";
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

  globalThis.self = globalThis;
  globalThis.window = {
    addEventListener() {},
  };
  globalThis.document = {
    getElementById: getEl,
    createElement: (tag) => createMockElement(tag, canvasAllocs, MockCanvas),
    querySelector: () => createMockElement("tbody", canvasAllocs, MockCanvas),
    querySelectorAll: () => [],
  };
  globalThis.OffscreenCanvas = MockCanvas;
  globalThis.URL = {
    createObjectURL: () => "blob:mock",
    revokeObjectURL: () => {},
  };
  globalThis.fetch = async (url) => {
    if (String(url).includes("manifest.json")) {
      return {
        ok: true,
        async json() {
          return {
            models: [
              { id: "v5_s1", status: "final", hw: [640, 384], files: { fp32: "v5_s1.fp32.onnx" }, sizes: { fp32: 6 } },
            ],
          };
        },
      };
    }
    return { ok: false, status: 404, async json() { return {}; } };
  };
  globalThis.createImageBitmap = async (src, opts = {}) => {
    if (src instanceof MockCanvas) {
      const bmp = {
        width: src.width,
        height: src.height,
        close() { closedBitmaps.push(this); },
      };
      return bmp;
    }
    const parsed = src?._bytes ? parseImageDimensions(src._bytes) : null;
    const declaredDims = src?._declaredDims || parsed || { width: 800, height: 600 };
    const declaredPixels = declaredDims.width * declaredDims.height;
    const boundedByOpts = Boolean(
      (opts?.resizeWidth && opts.resizeWidth <= MAX_WORK_SIDE) ||
      (opts?.resizeHeight && opts.resizeHeight <= MAX_WORK_SIDE)
    );
    decodeCalls.push({
      fileSize: src?.size ?? 0,
      declaredPixels,
      boundedByOpts,
      opts,
      name: src?.name,
    });
    if (src?.name === "corrupt.png") throw new Error("Corrupted image");

    let w = declaredDims.width;
    let h = declaredDims.height;
    if (opts?.resizeWidth) {
      h = Math.max(1, Math.round((h * opts.resizeWidth) / w));
      w = opts.resizeWidth;
    } else if (opts?.resizeHeight) {
      w = Math.max(1, Math.round((w * opts.resizeHeight) / h));
      h = opts.resizeHeight;
    }
    return {
      width: w,
      height: h,
      close() { closedBitmaps.push(this); },
    };
  };

  return { elements, getEl };
}

test("offline integration: main.js rejects oversized/bomb files before decode and handles valid images", async () => {
  const decodeCalls = [];
  const canvasAllocs = [];
  const closedBitmaps = [];
  const { getEl } = installBrowserGlobals({ decodeCalls, canvasAllocs, closedBitmaps });

  await import(pathToFileURL(path.join(ROOT, "main.js")).href + "?t=" + Date.now());
  // Wait for initial loadManifest + selectModel microtasks
  await new Promise((r) => setTimeout(r, 30));

  const fileInput = getEl("file");
  const snack = getEl("snack");

  // 1. 45-byte 16384x16384 PNG header
  const pngBomb = makeMockFile(makePngHeader(16384, 16384), { name: "bomb.png" });
  await fileInput.dispatchEvent("change", { target: { files: [pngBomb] } });
  assert.match(snack.textContent, /exceed/i);

  // 2. 100 MiB mock file
  const hugeFile = makeMockFile(makePngHeader(800, 600), { size: 100 * 1024 * 1024, name: "100mb.png" });
  await fileInput.dispatchEvent("change", { target: { files: [hugeFile] } });
  assert.match(snack.textContent, /25 MB/i);

  // 3. Corrupted file triggers friendly toast
  const corrupt = makeMockFile(makePngHeader(400, 400), { name: "corrupt.png" });
  await fileInput.dispatchEvent("change", { target: { files: [corrupt] } });
  assert.match(snack.textContent, /corrupted|decode/i);

  // 4. Valid 3200x2400 PNG decodes with bounded resizeWidth and succeeds
  const validLarge = makeMockFile(makePngHeader(3200, 2400), { name: "valid_large.png" });
  await fileInput.dispatchEvent("change", { target: { files: [validLarge] } });
  await new Promise((r) => setTimeout(r, 40));

  // 5. Valid 800x600 PNG succeeds and closes previous bitmap
  const validSmall = makeMockFile(makePngHeader(800, 600), { name: "valid_small.png" });
  await fileInput.dispatchEvent("change", { target: { files: [validSmall] } });
  await new Promise((r) => setTimeout(r, 40));

  const unboundedDecodes = decodeCalls.filter(
    (c) => (c.declaredPixels > MAX_SOURCE_PIXELS && !c.boundedByOpts) || c.fileSize > MAX_FILE_BYTES
  );
  const oversizedCanvases = canvasAllocs.filter((c) => c.pixels > MAX_SOURCE_PIXELS);

  assert.equal(unboundedDecodes.length, 0, `Unexpected unbounded decodes: ${JSON.stringify(unboundedDecodes)}`);
  assert.equal(oversizedCanvases.length, 0, `Unexpected oversized canvases: ${JSON.stringify(oversizedCanvases)}`);
  assert.ok(decodeCalls.some((c) => c.name === "valid_large.png" && c.boundedByOpts), "Expected bounded decode for 3200x2400");
  assert.ok(closedBitmaps.length >= 1, "Expected previous ImageBitmap to be closed");
});

test("offline integration: design.js rejects oversized/bomb files before decode, bounds canvases, and closes bitmaps", async () => {
  const decodeCalls = [];
  const canvasAllocs = [];
  const closedBitmaps = [];
  const { getEl } = installBrowserGlobals({ decodeCalls, canvasAllocs, closedBitmaps });

  await import(pathToFileURL(path.join(ROOT, "design.js")).href + "?t=" + Date.now());
  await new Promise((r) => setTimeout(r, 30));

  const photoInput = getEl("photoInput");
  const snack = getEl("snack");

  // 1. 45-byte 16384x16384 PNG header
  const pngBomb = makeMockFile(makePngHeader(16384, 16384), { name: "bomb.png" });
  await photoInput.dispatchEvent("change", { target: { files: [pngBomb] } });
  assert.match(snack.textContent, /exceed/i);

  // 2. 100 MiB mock file
  const hugeFile = makeMockFile(makePngHeader(800, 600), { size: 100 * 1024 * 1024, name: "100mb.png" });
  await photoInput.dispatchEvent("change", { target: { files: [hugeFile] } });
  assert.match(snack.textContent, /25 MB/i);

  // 3. Valid 3200x2400 PNG decodes bounded, scales canvas <= 1600, closes ImageBitmap
  const validLarge = makeMockFile(makePngHeader(3200, 2400), { name: "valid_large.png" });
  await photoInput.dispatchEvent("change", { target: { files: [validLarge] } });
  await new Promise((r) => setTimeout(r, 40));

  const unboundedDecodes = decodeCalls.filter(
    (c) => (c.declaredPixels > MAX_SOURCE_PIXELS && !c.boundedByOpts) || c.fileSize > MAX_FILE_BYTES
  );
  const oversizedCanvases = canvasAllocs.filter((c) => c.pixels > MAX_SOURCE_PIXELS);
  const oversizedWorkCanvases = canvasAllocs.filter(
    (c) => Math.max(c.width, c.height) > MAX_WORK_SIDE && !(c.width === 1080 && c.height === 1920)
  );

  assert.equal(unboundedDecodes.length, 0, `Unexpected unbounded decodes: ${JSON.stringify(unboundedDecodes)}`);
  assert.equal(oversizedCanvases.length, 0, `Unexpected oversized canvases: ${JSON.stringify(oversizedCanvases)}`);
  assert.equal(oversizedWorkCanvases.length, 0, `Unexpected oversized work canvases: ${JSON.stringify(oversizedWorkCanvases)}`);
  assert.ok(decodeCalls.some((c) => c.name === "valid_large.png" && c.boundedByOpts), "Expected bounded decode for 3200x2400");
  assert.ok(closedBitmaps.length >= 1, "Expected decoded ImageBitmap to be closed in handlePhotoFile");
});

test("apps/web mirrors stay byte-for-byte identical to root web modules", () => {
  for (const name of ["image-guard.js", "main.js", "design.js"]) {
    const rootContent = fs.readFileSync(path.join(ROOT, name), "utf8");
    const webContent = fs.readFileSync(path.join(ROOT, "apps", "web", name), "utf8");
    assert.equal(webContent, rootContent, `apps/web/${name} is out of sync with ${name}`);
  }
});
