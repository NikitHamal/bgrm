// NepMatte web demo - fully on-device (ONNX Runtime Web: WebGPU if available, else WASM/SIMD/threads).
// Mirrors nepmatte/infer.py: letterbox -> model -> crop -> upsample -> Blur-Fusion foreground -> flat colour.
import * as ort from "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.22.0/dist/ort.webgpu.min.mjs";

ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.22.0/dist/";
ort.env.wasm.numThreads = Math.min(4, navigator.hardwareConcurrency || 2);

const $ = (id) => document.getElementById(id);
let session = null, H = 512, W = 384, last = null;

function status(t) { $("status").textContent = t; }

export async function loadModel(url) {
  // model file names carry their static shape: nepmatte_s1_512x384.fp16.onnx
  const m = /_(\d+)x(\d+)\./.exec(url);
  if (m) { H = +m[1]; W = +m[2]; }
  const eps = navigator.gpu ? ["webgpu", "wasm"] : ["wasm"];
  status(`loading ${url} (${eps[0]})...`);
  session = await ort.InferenceSession.create(url, { executionProviders: eps, graphOptimizationLevel: "all" });
  status(`model ready ${W}x${H} on ${eps[0]}`);
}

function letterbox(img) {
  const s = Math.min(H / img.height, W / img.width);
  const nh = Math.max(1, Math.round(img.height * s)), nw = Math.max(1, Math.round(img.width * s));
  const top = Math.floor((H - nh) / 2), left = Math.floor((W - nw) / 2);
  const c = new OffscreenCanvas(W, H), g = c.getContext("2d", { willReadFrequently: true });
  // edge-replicate padding: stretch the image over the whole canvas first (blurred), then draw on top
  g.filter = "blur(12px)"; g.drawImage(img, 0, 0, W, H); g.filter = "none";
  g.imageSmoothingQuality = "high"; g.drawImage(img, left, top, nw, nh);
  return { data: g.getImageData(0, 0, W, H).data, top, left, nh, nw };
}

export async function matte(img) {
  const t0 = performance.now();
  const lb = letterbox(img), n = H * W, x = new Float32Array(3 * n);
  for (let i = 0; i < n; i++) { x[i] = lb.data[4 * i]; x[n + i] = lb.data[4 * i + 1]; x[2 * n + i] = lb.data[4 * i + 2]; }
  const out = await session.run({ image: new ort.Tensor("float32", x, [1, 3, H, W]) });
  const a = out.alpha.data; // Float32Array H*W in 0..1
  // crop letterbox, upsample to source size through a canvas (bilinear)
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
  last = { img, alpha, ms: performance.now() - t0 };
  return last;
}

function boxBlur(src, w, h, ch, r) { // separable running-sum box blur, replicate borders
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
  // Blur-Fusion (2 passes): removes the old background colour from semi-transparent edge pixels
  let F = I, B = I;
  for (const r of [Math.max(5, Math.round(Math.min(w, h) / 12)), 5]) {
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
    if (color) for (let k = 0; k < 3; k++) px.data[4 * i + k] = Math.round(255 * (a * F[3 * i + k] + (1 - a) * color[k] / 255));
    else { for (let k = 0; k < 3; k++) px.data[4 * i + k] = Math.round(255 * F[3 * i + k]); px.data[4 * i + 3] = Math.round(255 * a); }
    if (color) px.data[4 * i + 3] = 255;
  }
  g.putImageData(px, 0, 0);
  return c;
}

const hex = (s) => [1, 3, 5].map((i) => parseInt(s.slice(i, i + 2), 16));
async function render() {
  if (!last) return;
  const col = $("transparent").checked ? null : hex($("color").value);
  const c = composite(last, col), out = $("out");
  out.width = c.width; out.height = c.height; out.getContext("2d").drawImage(c, 0, 0);
  status(`done in ${last.ms.toFixed(0)} ms (model+resample) - ${last.img.width}x${last.img.height}`);
}

$("file").addEventListener("change", async (e) => {
  const f = e.target.files[0]; if (!f) return;
  if (!session) await loadModel($("model").value);
  const bmp = await createImageBitmap(f, { imageOrientation: "from-image" });
  status("matting..."); await matte(bmp); await render();
});
$("model").addEventListener("change", () => { session = null; status("model changed - pick a photo"); });
$("color").addEventListener("input", render);
$("transparent").addEventListener("change", render);
document.querySelectorAll("[data-c]").forEach((b) => b.addEventListener("click", () => { $("color").value = b.dataset.c; $("transparent").checked = false; render(); }));
$("save").addEventListener("click", () => {
  const a = document.createElement("a"); a.download = "id-photo.png"; a.href = $("out").toDataURL("image/png"); a.click();
});
