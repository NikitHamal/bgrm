// NepCanvas Design Studio — 100% on-device Nepali poster & thumbnail engine (ORT-Web + NepMatte integration).
import * as ort from "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.22.0/dist/ort.webgpu.min.mjs";

ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.22.0/dist/";
ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 2) : 1;

const $ = (id) => document.getElementById(id);
const toast = (t, ms = 3000) => {
  const s = $("snack");
  s.textContent = t;
  s.classList.add("show");
  clearTimeout(toast.t);
  toast.t = setTimeout(() => s.classList.remove("show"), ms);
};

// Schema vocabularies matching nepcanvas/schema.py exactly
const OCCASIONS = [
  ["dashain", "दशैँ Dashain"],
  ["tihar", "तिहार Tihar"],
  ["holi", "होली Holi"],
  ["teej", "तीज Teej"],
  ["new_year", "नयाँ वर्ष New Year"],
  ["lhosar", "ल्होसार Lhosar"],
  ["buddha_jayanti", "बुद्ध जयन्ती"],
  ["sale_offer", "Sale / Offer"],
  ["event_concert", "Event / Live"],
  ["youtube_thumb", "YouTube Thumb"],
  ["school_notice", "School Notice"],
  ["editorial_quote", "Quote / Editorial"],
];
const FORMATS = ["ig_post_4x5", "ig_square_1x1", "story_9x16", "yt_thumb_16x9", "fb_banner_16x9"];
const FORMAT_SIZES = {
  ig_post_4x5: [1080, 1350],
  ig_square_1x1: [1080, 1080],
  story_9x16: [1080, 1920],
  yt_thumb_16x9: [1280, 720],
  fb_banner_16x9: [1600, 900],
};
const SAFE_MARGINS = {
  ig_post_4x5: [0.065, 0.06, 0.065, 0.065],
  ig_square_1x1: [0.065, 0.065, 0.065, 0.065],
  story_9x16: [0.065, 0.11, 0.065, 0.13],
  yt_thumb_16x9: [0.05, 0.065, 0.05, 0.075],
  fb_banner_16x9: [0.055, 0.07, 0.055, 0.07],
};
const STYLE_MOODS = ["m3_expressive", "anthropic_editorial", "festive_luxury", "modern_minimal", "editorial_bold", "warm_heritage", "dark_neon", "kinetic_pop", "clean_glass", "brutalist_zine"];
const SCRIPT_MODES = ["devanagari", "bilingual", "latin"];
const SUBJECT_MODES = ["none", "portrait_cutout", "full_bleed_photo"];
const TEXT_DENSITIES = ["punchy_short", "balanced", "info_rich"];
const PALETTE_HARMONIES = ["auto_harmonize", "m3_tonal_expressive", "warm_editorial", "vibrant_festive", "dark_luxury", "light_airy"];
const PALETTE_LABELS = ["BG 1", "BG 2", "Surface", "Ink 1", "Ink 2", "Accent"];
const TEXT_SLOTS = [1, 2, 3, 4, 10];

const COPY_PRESETS = {
  dashain: [
    { k: "शुभकामना", h: "विजया दशमी २०८३", s: "सुख, शान्ति र समृद्धिको हार्दिक मंगलमय शुभकामना", c: "नेपाल परिवार", m: "२०८३" },
    { k: "FESTIVE WISHES", h: "Happy Dashain 2083", s: "May Goddess Durga bless your home with joy & prosperity", c: "KATHMANDU · NEPAL", m: "2083 BS" },
  ],
  tihar: [
    { k: "तिहार विशेष", h: "शुभ दीपावली २०८३", s: "उज्यालो, खुसी र समृद्धिको हार्दिक मंगलमय शुभकामना", c: "दिदीबहिनी र दाजुभाइमा", m: "२०८३" },
    { k: "FESTIVAL OF LIGHTS", h: "Happy Tihar & Dipawali", s: "Wishing your family warmth, light, and abundance", c: "CELEBRATE TOGETHER", m: "NEPAL" },
  ],
  holi: [
    { k: "शुभ होली", h: "फागु पूर्णिमाको शुभकामना", s: "रङ्ग र खुसीको पर्व होली मंगलमय रहोस्", c: "खुसी बाँडौँ", m: "२०८३" },
    { k: "PHAGU PURNIMA", h: "Happy Holi Nepal", s: "Celebrate colors, joy, and togetherness", c: "KATHMANDU · POKHARA", m: "2083" },
  ],
  teej: [
    { k: "तीज विशेष", h: "हरितालिका तीजको शुभकामना", s: "सुस्वास्थ्य, दीर्घायु र सौभाग्यको कामना", c: "शुभकामना", m: "२०८३" },
    { k: "HARITALIKA TEEJ", h: "Happy Teej", s: "Celebrating grace, strength, and sisterhood", c: "NEPAL", m: "2083" },
  ],
  new_year: [
    { k: "नव वर्ष", h: "नयाँ वर्ष २०८३ को शुभकामना", s: "नयाँ आशा, नयाँ उर्जा र सफलताको कामना", c: "शुभकामना", m: "२०८३" },
    { k: "NAYA BARSHA", h: "Happy New Year 2083", s: "Fresh starts, bold dreams, and brighter days", c: "NEPAL 2083", m: "2083 BS" },
  ],
  lhosar: [
    { k: "शुभ ल्होसार", h: "ल्होसारको हार्दिक शुभकामना", s: "सुख, शान्ति र प्रगतिको मंगलमय कामना", c: "तासी देलेक", m: "२०८३" },
    { k: "TASHI DELEK", h: "Happy Lhosar", s: "Peace, harmony, and prosperity in the new year", c: "NEPAL", m: "LHOSAR" },
  ],
  buddha_jayanti: [
    { k: "२५७० औँ बुद्ध जयन्ती", h: "बुद्ध जयन्तीको शुभकामना", s: "शान्ति, करुणा र अहिंसाको सन्देश फैलियोस्", c: "लुम्बिनी, नेपाल", m: "शान्ति" },
    { k: "LUMBINI · NEPAL", h: "Buddha Jayanti", s: "Peace comes from within — walk in compassion", c: "MAY PEACE PREVAIL", m: "2570" },
  ],
  sale_offer: [
    { k: "MEGA SALE", h: "दशैँ महाअफर ५०% छुट", s: "सीमित अवधिका लागि सम्पूर्ण सामानमा विशेष छुट", c: "आजै अर्डर गर्नुहोस्", m: "LIMITED" },
    { k: "LIMITED DROP", h: "FLAT 40% OFF", s: "Festive drop across Kathmandu & nationwide delivery", c: "SHOP NOW · DM TO ORDER", m: "KTM" },
  ],
  event_concert: [
    { k: "LIVE MUSIC", h: "काठमाडौँ लाइभ कन्सर्ट", s: "साँझ ६ बजे · पाटन दरबार स्क्वायर, ललितपुर", c: "टिकट खुला छ", m: "शनिबार" },
    { k: "FREE ENTRY", h: "HIMALAYAN DESIGN SUMMIT", s: "Saturday 10 AM · Patan Museum Courtyard", c: "REGISTER NOW", m: "PATAN" },
  ],
  youtube_thumb: [
    { k: "NEW TECH", h: "नेपालको सबैभन्दा सानो AI!", s: "मोबाइलमै चल्ने सानो ONNX मोडेल", c: "हेर्नुहोस्", m: "2026" },
    { k: "DEEP DIVE", h: "I BUILT A 13MB AI IN NEPAL", s: "Runs offline on any phone — no cloud!", c: "WATCH NOW", m: "4K" },
  ],
  school_notice: [
    { k: "भर्ना सूचना", h: "नयाँ भर्ना खुल्यो २०८३", s: "कक्षा १ देखि १० सम्म छात्रवृत्ति सुविधा सहित", c: "सम्पर्क: ०१-५५२१०००", m: "चैत ३०" },
    { k: "ADMISSIONS OPEN", h: "ENROLLMENT 2083 BS", s: "Modern STEM labs, Montessori & Scholarship Program", c: "APPLY NOW", m: "KATHMANDU" },
  ],
  editorial_quote: [
    { k: "विचार", h: "सिर्जनात्मकता नै भविष्य हो", s: "सरल डिजाइन, स्पष्ट सन्देश र बलियो पहिचान", c: "नेपक्यान्भास", m: "०१" },
    { k: "DESIGN NOTE", h: "Good design is honest.", s: "Less noise, stronger hierarchy, intentional space.", c: "STUDIO NEPAL", m: "01" },
  ],
};

// App state
let state = {
  occasion: "dashain",
  copyAlt: 0,
  variation: 0,
  session: null,
  modelId: "nepcanvas_s1",
  matteSession: null,
  subjectImg: null,       // HTMLImageElement or HTMLCanvasElement (original)
  subjectCutout: null,    // HTMLCanvasElement (RGBA cutout from NepMatte)
  subjectTensor: new Float32Array(4 * 128 * 128),
  subjectBbox: [0.5, 0.5, 0, 0],
  rawPred: null,
  design: null,           // rectified + user-edited { boxes, presence, props, palette, global_style }
  dragSlot: -1,
  dragOffset: [0, 0],
};

// ---- Color & WCAG Helpers ----
const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
const rgbToHex = (c) =>
  "#" + [0, 1, 2].map((i) => clamp(Math.round(c[i] * 255), 0, 255).toString(16).padStart(2, "0")).join("");
const hexToRgb = (h) => {
  const s = h.replace("#", "");
  return [parseInt(s.slice(0, 2), 16) / 255, parseInt(s.slice(2, 4), 16) / 255, parseInt(s.slice(4, 6), 16) / 255];
};
function relLum(c) {
  const f = (v) => (v <= 0.03928 ? v / 12.92 : Math.pow((v + 0.055) / 1.055, 2.4));
  return 0.2126 * f(clamp(c[0], 0, 1)) + 0.7152 * f(clamp(c[1], 0, 1)) + 0.0722 * f(clamp(c[2], 0, 1));
}
function contrastRatio(c1, c2) {
  const l1 = relLum(c1), l2 = relLum(c2);
  return (Math.max(l1, l2) + 0.05) / (Math.min(l1, l2) + 0.05);
}
function enforceWcag(ink, bg, minRatio = 4.6) {
  if (contrastRatio(ink, bg) >= minRatio) return [...ink];
  const tgt = relLum(bg) < 0.36 ? [0.985, 0.98, 0.97] : [0.07, 0.065, 0.075];
  for (let i = 1; i <= 18; i++) {
    const a = i / 18;
    const cand = [0, 1, 2].map((k) => (1 - a) * ink[k] + a * tgt[k]);
    if (contrastRatio(cand, bg) >= minRatio) return cand;
  }
  return tgt;
}
function devaRatio(str) {
  const chars = [...(str || "")].filter((c) => !/\s/.test(c));
  if (!chars.length) return 0;
  return chars.filter((c) => c.charCodeAt(0) >= 0x0900 && c.charCodeAt(0) <= 0x097f).length / chars.length;
}

// ---- Deterministic Rectifier (mirrors nepcanvas/rectifier.py) ----
function rectifyDesign(raw, fmt, devaR) {
  const boxes = raw.boxes.map((b) => [...b]);
  const pres = [...raw.presence];
  const props = raw.props.map((p) => [...p]);
  const pal = raw.palette.map((c) => [...c]);
  const gs = [...raw.global_style];

  const [ml, mt, mr, mb] = SAFE_MARGINS[fmt] || SAFE_MARGINS.ig_post_4x5;
  const safeW = 1 - ml - mr;
  const devaPad = devaR > 0.15 ? 1.12 : 1.0;
  const snap = (v, step, s = 0.6) => v * (1 - s) + Math.round(v / step) * step * s;

  for (const idx of TEXT_SLOTS) {
    if (pres[idx] < 0.42) continue;
    boxes[idx][2] = clamp(boxes[idx][2], 0.16, safeW);
    const minH = (idx === 2 ? 0.095 : 0.045) * devaPad;
    boxes[idx][3] = clamp(boxes[idx][3] * (devaR > 0.15 ? 1.04 : 1.0), minH, idx === 2 ? 0.42 : 0.22);
    const al = props[idx][0];
    if (al < 0.33) {
      const left = clamp(snap(boxes[idx][0] - boxes[idx][2] / 2, 1 / 24, 0.55), ml, 1 - mr - boxes[idx][2]);
      boxes[idx][0] = left + boxes[idx][2] / 2;
    } else if (al > 0.67) {
      const right = clamp(snap(boxes[idx][0] + boxes[idx][2] / 2, 1 / 24, 0.55), ml + boxes[idx][2], 1 - mr);
      boxes[idx][0] = right - boxes[idx][2] / 2;
    } else {
      let cx = snap(boxes[idx][0], 1 / 12, 0.7);
      if (Math.abs(cx - 0.5) < 0.055) cx = 0.5;
      boxes[idx][0] = clamp(cx, ml + boxes[idx][2] / 2, 1 - mr - boxes[idx][2] / 2);
    }
    boxes[idx][1] = clamp(boxes[idx][1], mt + boxes[idx][3] / 2, 1 - mb - boxes[idx][3] / 2);
  }

  // Non-overlap vertical pass for active text slots
  const active = TEXT_SLOTS.filter((i) => pres[i] >= 0.42).sort((a, b) => boxes[a][1] - boxes[b][1]);
  const gap = 0.016 * devaPad;
  for (let pass = 0; pass < 4; pass++) {
    for (let a = 0; a < active.length; a++) {
      for (let b = a + 1; b < active.length; b++) {
        const i = active[a], j = active[b];
        const x1i = boxes[i][0] - boxes[i][2] / 2, x2i = boxes[i][0] + boxes[i][2] / 2;
        const y1i = boxes[i][1] - boxes[i][3] / 2, y2i = boxes[i][1] + boxes[i][3] / 2;
        const x1j = boxes[j][0] - boxes[j][2] / 2, x2j = boxes[j][0] + boxes[j][2] / 2;
        const y1j = boxes[j][1] - boxes[j][3] / 2, y2j = boxes[j][1] + boxes[j][3] / 2;
        if (Math.min(x2i, x2j) - Math.max(x1i, x1j) <= 0.02) continue;
        const ov = y2i + gap - y1j;
        if (ov > 0) {
          const dn = Math.min(ov * 0.7, Math.max(0, 1 - mb - y2j));
          const up = Math.min(ov - dn, Math.max(0, y1i - mt));
          boxes[j][1] += dn;
          boxes[i][1] -= up;
        }
      }
    }
  }

  const avgBg = [0, 1, 2].map((k) => 0.55 * pal[0][k] + 0.45 * pal[1][k]);
  const refBg = pres[5] >= 0.42 ? [0, 1, 2].map((k) => 0.4 * avgBg[k] + 0.6 * pal[2][k]) : avgBg;
  pal[3] = enforceWcag(pal[3], refBg, 5.5);
  if (contrastRatio(pal[3], avgBg) < 4.8) pal[3] = enforceWcag(pal[3], avgBg, 4.8);
  pal[4] = enforceWcag(pal[4], refBg, 4.6);
  if (contrastRatio(pal[4], avgBg) < 4.6) pal[4] = enforceWcag(pal[4], avgBg, 4.6);
  if (contrastRatio(pal[5], pal[0]) < 2.8) pal[5] = enforceWcag(pal[5], pal[0], 3.0);

  return { boxes, presence: pres, props, palette: pal, global_style: gs };
}

// ---- Model Loading ----
async function loadNepCanvas(modelId) {
  state.modelId = modelId;
  $("ncLoad").style.visibility = "visible";
  $("ncBackend").textContent = "loading…";
  const url = `models/${modelId}.fp16.onnx`;
  const eps = navigator.gpu ? ["webgpu", "wasm"] : ["wasm"];
  try {
    state.session = await ort.InferenceSession.create(url, { executionProviders: eps, graphOptimizationLevel: "all" });
    $("ncBackend").textContent = navigator.gpu ? "WebGPU / WASM" : "WASM";
    $("ncBackend").className = "chip badge ok";
  } catch (e) {
    try {
      state.session = await ort.InferenceSession.create(url, { executionProviders: ["wasm"] });
      $("ncBackend").textContent = "WASM";
      $("ncBackend").className = "chip badge ok";
    } catch (err) {
      $("ncBackend").textContent = "load error";
      $("ncBackend").className = "chip badge warn";
      toast("Could not load " + modelId + ": " + (err.message || err));
    }
  }
  $("ncLoad").style.visibility = "hidden";
}

// ---- On-device NepMatte v5 S1 Cutout ----
async function runNepMatteCutout(img) {
  $("matteStatus").textContent = "Running NepMatte v5 S1 locally…";
  if (!state.matteSession) {
    const url = navigator.gpu ? "models/nepmatte_v5_s1_640x384.fp16.onnx" : "models/nepmatte_v5_s1_640x384.fp32.onnx";
    const eps = navigator.gpu ? ["webgpu", "wasm"] : ["wasm"];
    try {
      state.matteSession = await ort.InferenceSession.create(url, { executionProviders: eps });
    } catch {
      state.matteSession = await ort.InferenceSession.create("models/nepmatte_v5_s1_640x384.fp32.onnx", { executionProviders: ["wasm"] });
    }
  }
  const H = 640, W = 384;
  const s = Math.min(H / img.height, W / img.width);
  const nh = Math.max(1, Math.round(img.height * s)), nw = Math.max(1, Math.round(img.width * s));
  const top = Math.floor((H - nh) / 2), left = Math.floor((W - nw) / 2);

  const lb = document.createElement("canvas");
  lb.width = W; lb.height = H;
  const lg = lb.getContext("2d", { willReadFrequently: true });
  lg.filter = "blur(10px)"; lg.drawImage(img, 0, 0, W, H); lg.filter = "none";
  lg.drawImage(img, left, top, nw, nh);
  const d = lg.getImageData(0, 0, W, H).data;
  const n = H * W, x = new Float32Array(3 * n);
  for (let i = 0; i < n; i++) { x[i] = d[4 * i]; x[n + i] = d[4 * i + 1]; x[2 * n + i] = d[4 * i + 2]; }

  const t0 = performance.now();
  const out = await state.matteSession.run({ image: new ort.Tensor("float32", x, [1, 3, H, W]) });
  const alpha = out.alpha.data;
  const ms = Math.round(performance.now() - t0);

  // Build RGBA cutout canvas
  const ac = document.createElement("canvas");
  ac.width = nw; ac.height = nh;
  const ag = ac.getContext("2d");
  const aim = ag.createImageData(nw, nh);
  for (let y = 0; y < nh; y++) {
    for (let xx = 0; xx < nw; xx++) {
      const a = clamp(Math.round(alpha[(y + top) * W + xx + left] * 255), 0, 255);
      const o = 4 * (y * nw + xx);
      aim.data[o] = aim.data[o + 1] = aim.data[o + 2] = 255;
      aim.data[o + 3] = a;
    }
  }
  ag.putImageData(aim, 0, 0);

  const cut = document.createElement("canvas");
  cut.width = img.width; cut.height = img.height;
  const cg = cut.getContext("2d");
  cg.drawImage(img, 0, 0);
  cg.globalCompositeOperation = "destination-in";
  cg.drawImage(ac, 0, 0, img.width, img.height);
  cg.globalCompositeOperation = "source-over";

  $("matteStatus").textContent = `NepMatte cutout ready in ${ms} ms (100% local)`;
  return cut;
}

function updateSubjectTensor() {
  const mode = $("subjModeSel").value;
  const src = mode === "portrait_cutout" ? (state.subjectCutout || state.subjectImg) : state.subjectImg;
  const arr = new Float32Array(4 * 128 * 128);
  if (!src || mode === "none") {
    state.subjectTensor = arr;
    state.subjectBbox = [0.5, 0.5, 0, 0];
    return;
  }
  const c = document.createElement("canvas");
  c.width = 128; c.height = 128;
  const g = c.getContext("2d", { willReadFrequently: true });
  const s = Math.min(128 / src.width, 128 / src.height);
  const nw = Math.round(src.width * s), nh = Math.round(src.height * s);
  const ox = Math.floor((128 - nw) / 2), oy = Math.floor((128 - nh) / 2);
  g.drawImage(src, ox, oy, nw, nh);
  const px = g.getImageData(0, 0, 128, 128).data;
  const n = 128 * 128;
  let x1 = 128, y1 = 128, x2 = 0, y2 = 0;
  for (let i = 0; i < n; i++) {
    const a = mode === "full_bleed_photo" ? 1.0 : px[4 * i + 3] / 255;
    arr[i] = (px[4 * i] / 255) * a;
    arr[n + i] = (px[4 * i + 1] / 255) * a;
    arr[2 * n + i] = (px[4 * i + 2] / 255) * a;
    arr[3 * n + i] = a;
    if (a > 0.25) {
      const yy = (i / 128) | 0, xx = i % 128;
      if (xx < x1) x1 = xx; if (xx > x2) x2 = xx;
      if (yy < y1) y1 = yy; if (yy > y2) y2 = yy;
    }
  }
  state.subjectTensor = arr;
  state.subjectBbox = x2 > x1 ? [(x1 + x2) / 256, (y1 + y2) / 256, (x2 - x1) / 128, (y2 - y1) / 128] : [0.5, 0.5, 0.5, 0.6];
}

// ---- Neural Inference ----
async function generateDesign() {
  if (!state.session) return;
  updateSubjectTensor();

  const h = $("inHeadline").value.trim();
  const sub = $("inSub").value.trim();
  const k = $("inKicker").value.trim();
  const cta = $("inCta").value.trim();
  const drH = devaRatio(h), drS = devaRatio(sub);
  const scriptIdx = drH > 0.45 ? 0 : (drH > 0.05 || drS > 0.05 ? 1 : 2);
  const densIdx = !sub ? 0 : (h.length + sub.length > 55 ? 2 : 1);

  const ctx = BigInt64Array.from([
    BigInt(OCCASIONS.findIndex((o) => o[0] === state.occasion)),
    BigInt(FORMATS.indexOf($("fmtSel").value)),
    BigInt(STYLE_MOODS.indexOf($("moodSel").value)),
    BigInt(scriptIdx),
    BigInt(SUBJECT_MODES.indexOf($("subjModeSel").value)),
    BigInt(densIdx),
    BigInt(PALETTE_HARMONIES.indexOf($("harmSel").value)),
    BigInt(state.variation % 16),
  ]);

  const txtStats = new Float32Array([
    Math.min(1, h.length / 60),
    Math.min(1, (h ? h.split(/\s+/).length : 0) / 12),
    drH,
    Math.min(1, sub.length / 100),
    Math.min(1, (sub ? sub.split(/\s+/).length : 0) / 20),
    drS,
    Math.min(1, k.length / 30),
    Math.min(1, cta.length / 50),
    ...state.subjectBbox,
  ]);

  const t0 = performance.now();
  const out = await state.session.run({
    subject_rgba: new ort.Tensor("float32", state.subjectTensor, [1, 4, 128, 128]),
    context_ids: new ort.Tensor("int64", ctx, [1, 8]),
    text_stats: new ort.Tensor("float32", txtStats, [1, 12]),
  });
  const ms = (performance.now() - t0).toFixed(1);

  const unflat = (arr, rows, cols) => {
    const res = [];
    for (let r = 0; r < rows; r++) res.push(Array.from(arr.slice(r * cols, (r + 1) * cols)));
    return res;
  };
  state.rawPred = {
    boxes: unflat(out.boxes.data, 12, 4),
    presence: Array.from(out.presence.data),
    props: unflat(out.layer_props.data, 12, 8),
    palette: unflat(out.palette.data, 6, 3),
    global_style: Array.from(out.global_style.data),
  };

  applyRectifierAndRender(ms);
}

function applyRectifierAndRender(ms) {
  if (!state.rawPred) return;
  const fmt = $("fmtSel").value;
  const dr = devaRatio($("inHeadline").value + " " + $("inSub").value);
  state.design = $("chkRectify").checked ? rectifyDesign(state.rawPred, fmt, dr) : structuredClone(state.rawPred);
  if (ms != null) $("statTime").textContent = `${ms} ms (${state.modelId})`;
  $("statVar").textContent = `variation #${(state.variation % 16) + 1}`;
  renderPaletteBar();
  renderCanvas();
}

// ---- High-Craft Canvas Renderer ----
function wrapText(ctx, text, maxW) {
  const words = text.trim().split(/\s+/);
  const lines = [];
  let line = "";
  for (const w of words) {
    const test = line ? line + " " + w : w;
    if (ctx.measureText(test).width > maxW && line) {
      lines.push(line);
      line = w;
    } else {
      line = test;
    }
  }
  if (line) lines.push(line);
  return lines;
}

function roundRectPath(ctx, x, y, w, h, r) {
  const rr = Math.min(r, w / 2, h / 2);
  ctx.beginPath();
  ctx.moveTo(x + rr, y);
  ctx.arcTo(x + w, y, x + w, y + h, rr);
  ctx.arcTo(x + w, y + h, x, y + h, rr);
  ctx.arcTo(x, y + h, x, y, rr);
  ctx.arcTo(x, y, x + w, y, rr);
  ctx.closePath();
}

function drawMotif(ctx, W, H, occasion, accentHex, opacity) {
  ctx.save();
  ctx.globalAlpha = opacity;
  ctx.strokeStyle = accentHex;
  ctx.fillStyle = accentHex;
  const minS = Math.min(W, H);

  if (occasion === "dashain" || occasion === "teej" || occasion === "buddha_jayanti") {
    // Modern minimalist concentric mandala / lotus halo
    const cx = W * 0.5, cy = H * 0.44;
    for (let r = 1; r <= 4; r++) {
      ctx.lineWidth = r === 4 ? 2 : 1.2;
      ctx.beginPath();
      ctx.arc(cx, cy, minS * (0.14 + r * 0.095), 0, Math.PI * 2);
      ctx.stroke();
    }
    const petals = occasion === "buddha_jayanti" ? 12 : 16;
    for (let i = 0; i < petals; i++) {
      const a = (i / petals) * Math.PI * 2;
      ctx.beginPath();
      ctx.moveTo(cx + Math.cos(a) * minS * 0.22, cy + Math.sin(a) * minS * 0.22);
      ctx.lineTo(cx + Math.cos(a) * minS * 0.46, cy + Math.sin(a) * minS * 0.46);
      ctx.stroke();
    }
  } else if (occasion === "tihar") {
    // Soft golden diya bokeh & starburst sparkles
    const pts = [[0.14, 0.16, 48], [0.85, 0.18, 62], [0.88, 0.78, 54], [0.12, 0.82, 40], [0.5, 0.12, 34]];
    for (const [px, py, rad] of pts) {
      const g = ctx.createRadialGradient(px * W, py * H, 2, px * W, py * H, rad * 2.2);
      g.addColorStop(0, accentHex);
      g.addColorStop(1, "transparent");
      ctx.fillStyle = g;
      ctx.beginPath();
      ctx.arc(px * W, py * H, rad * 2.2, 0, Math.PI * 2);
      ctx.fill();
    }
  } else if (occasion === "lhosar") {
    // Clean geometric Himalayan ridge line
    ctx.lineWidth = 2.5;
    ctx.beginPath();
    ctx.moveTo(0, H * 0.86);
    ctx.lineTo(W * 0.22, H * 0.74);
    ctx.lineTo(W * 0.42, H * 0.81);
    ctx.lineTo(W * 0.68, H * 0.69);
    ctx.lineTo(W * 0.86, H * 0.78);
    ctx.lineTo(W, H * 0.72);
    ctx.stroke();
  }
  ctx.restore();
}

function renderCanvas() {
  if (!state.design) return;
  const fmt = $("fmtSel").value;
  const [W, H] = FORMAT_SIZES[fmt] || [1080, 1350];
  const canvas = $("posterCanvas");
  if (canvas.width !== W || canvas.height !== H) { canvas.width = W; canvas.height = H; }
  const ctx = canvas.getContext("2d");

  const { boxes, presence, props, palette, global_style: gs } = state.design;
  const hex = palette.map(rgbToHex);
  const minS = Math.min(W, H);

  // Live WCAG contrast indicator
  const avgBg = [0, 1, 2].map((k) => 0.55 * palette[0][k] + 0.45 * palette[1][k]);
  const cr = contrastRatio(palette[3], avgBg);
  $("statContrast").textContent = `WCAG ${cr.toFixed(1)}:1 (${cr >= 7 ? "AAA" : cr >= 4.5 ? "AA" : "Low"})`;
  $("statContrast").className = "chip badge " + (cr >= 4.5 ? "ok" : "warn");

  // 1. Background gradient
  const ang = gs[0] * Math.PI * 2;
  const gx = Math.cos(ang) * W * 0.5, gy = Math.sin(ang) * H * 0.5;
  const grad = ctx.createLinearGradient(W * 0.5 - gx, H * 0.5 - gy, W * 0.5 + gx, H * 0.5 + gy);
  grad.addColorStop(0, hex[0]);
  grad.addColorStop(1, hex[1]);
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, W, H);

  // 2. Ambient glow orbs (slots 6, 7)
  for (const idx of [6, 7]) {
    if (presence[idx] < 0.42) continue;
    const [cx, cy, bw, bh] = boxes[idx];
    const rad = Math.max(bw * W, bh * H) * 0.65;
    const og = ctx.createRadialGradient(cx * W, cy * H, 4, cx * W, cy * H, rad);
    og.addColorStop(0, idx === 6 ? hex[5] : hex[1]);
    og.addColorStop(1, "transparent");
    ctx.save();
    ctx.globalAlpha = clamp(props[idx][4] * 0.42, 0.08, 0.42);
    ctx.fillStyle = og;
    ctx.fillRect(0, 0, W, H);
    ctx.restore();
  }

  // 3. Nepali festival / M3 Expressive / Anthropic Editorial motif
  drawMotif(ctx, W, H, state.occasion, $("moodSel").value, hex[5], clamp(gs[6] * 0.34, 0.08, 0.30));

  // 4. Full-bleed photo (if selected)
  const subjMode = $("subjModeSel").value;
  if (subjMode === "full_bleed_photo" && state.subjectImg) {
    const img = state.subjectImg;
    const sc = Math.max(W / img.width, H / img.height);
    const dw = img.width * sc, dh = img.height * sc;
    ctx.drawImage(img, (W - dw) / 2, (H - dh) / 2, dw, dh);
    // Atmospheric color-graded scrim
    const vg = ctx.createLinearGradient(0, 0, 0, H);
    vg.addColorStop(0, hex[0] + "66");
    vg.addColorStop(0.55, hex[0] + "33");
    vg.addColorStop(1, hex[0] + "dd");
    ctx.fillStyle = vg;
    ctx.fillRect(0, 0, W, H);
  }

  // 5. Hairline modern frame ornament (slot 11)
  if (presence[11] >= 0.42) {
    const [cx, cy, bw, bh] = boxes[11];
    ctx.save();
    ctx.strokeStyle = hex[5];
    ctx.globalAlpha = clamp(props[11][4] * 0.42, 0.14, 0.45);
    ctx.lineWidth = Math.max(1.5, minS * 0.0022);
    roundRectPath(ctx, (cx - bw / 2) * W, (cy - bh / 2) * H, bw * W, bh * H, minS * 0.025);
    ctx.stroke();
    ctx.restore();
  }

  // 6. Portrait Cutout (slot 0)
  if (subjMode === "portrait_cutout" && (state.subjectCutout || state.subjectImg) && presence[0] >= 0.35) {
    const src = state.subjectCutout || state.subjectImg;
    const [cx, cy, bw, bh] = boxes[0];
    const boxW = bw * W, boxH = bh * H;
    const sc = Math.min(boxW / src.width, boxH / src.height);
    const dw = src.width * sc, dh = src.height * sc;
    // Soft rim glow behind subject
    ctx.save();
    ctx.shadowColor = hex[5] + "55";
    ctx.shadowBlur = minS * 0.055;
    ctx.drawImage(src, cx * W - dw / 2, cy * H - dh / 2, dw, dh);
    ctx.restore();
  }

  // 7. Scrim / Glass Surface (slot 5)
  if (presence[5] >= 0.42) {
    const [cx, cy, bw, bh] = boxes[5];
    ctx.save();
    ctx.globalAlpha = clamp(props[5][4] * 0.84, 0.45, 0.88);
    ctx.fillStyle = hex[2];
    roundRectPath(ctx, (cx - bw / 2) * W, (cy - bh / 2) * H, bw * W, bh * H, minS * 0.03 * Math.max(0.3, props[5][5]));
    ctx.fill();
    ctx.strokeStyle = hex[5];
    ctx.globalAlpha = 0.22;
    ctx.lineWidth = 1.5;
    ctx.stroke();
    ctx.restore();
  }

  // 8. Accent rule (slot 8)
  if (presence[8] >= 0.42) {
    const [cx, cy, bw, bh] = boxes[8];
    ctx.save();
    ctx.fillStyle = hex[5];
    ctx.globalAlpha = 0.92;
    roundRectPath(ctx, (cx - bw / 2) * W, (cy - bh / 2) * H, bw * W, Math.max(5, bh * H), 999);
    ctx.fill();
    ctx.restore();
  }

  // 9. Typography Layers (Devanagari-aware font selection & headroom)
  const useSerif = gs[7] > 0.55;
  const headFont = useSerif
    ? '"Noto Serif Devanagari", "Playfair Display", Georgia, serif'
    : '"Noto Sans Devanagari", "Poppins", system-ui, sans-serif';
  const bodyFont = '"Noto Sans Devanagari", "Poppins", system-ui, sans-serif';

  function drawTextSlot(idx, text, color, isPill, baseRatio, fontFam, weight) {
    if (presence[idx] < 0.42 || !text.trim()) return;
    const [cx, cy, bw, bh] = boxes[idx];
    const x = (cx - bw / 2) * W, y = (cy - bh / 2) * H, w = bw * W, h = bh * H;
    const al = props[idx][0];
    const align = al < 0.33 ? "left" : al > 0.67 ? "right" : "center";

    ctx.save();
    const isDeva = devaRatio(text) > 0.15;
    let fontSize = Math.round(minS * baseRatio);
    ctx.font = `${weight} ${fontSize}px ${fontFam}`;

    if (isPill) {
      const tw = ctx.measureText(text).width;
      const padX = fontSize * 0.85, padY = fontSize * 0.42;
      const pw = Math.min(w, tw + padX * 2), ph = Math.max(h * 0.85, fontSize + padY * 2);
      const px = align === "left" ? x : align === "right" ? x + w - pw : cx * W - pw / 2;
      const py = cy * H - ph / 2;
      ctx.fillStyle = hex[5];
      roundRectPath(ctx, px, py, pw, ph, ph * 0.5);
      ctx.fill();
      const pillInk = contrastRatio(palette[0], palette[5]) >= 4.5 ? hex[0] : (relLum(palette[5]) > 0.45 ? "#121012" : "#ffffff");
      ctx.fillStyle = pillInk;
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(text, px + pw / 2, py + ph / 2 + (isDeva ? fontSize * 0.05 : 0), pw - padX);
      ctx.restore();
      return;
    }

    // Fit multi-line text inside box cleanly
    let lines = wrapText(ctx, text, w);
    const lhMult = isDeva ? 1.32 : 1.18;
    while (lines.length * fontSize * lhMult > h * 1.18 && fontSize > minS * 0.022) {
      fontSize -= 2;
      ctx.font = `${weight} ${fontSize}px ${fontFam}`;
      lines = wrapText(ctx, text, w);
    }

    ctx.fillStyle = color;
    ctx.textAlign = align;
    ctx.textBaseline = "middle";
    if (idx === 2 && gs[9] > 0.45) {
      ctx.shadowColor = "rgba(0,0,0,0.34)";
      ctx.shadowBlur = fontSize * 0.25;
      ctx.shadowOffsetY = fontSize * 0.06;
    }
    const tx = align === "left" ? x : align === "right" ? x + w : cx * W;
    const totalH = lines.length * fontSize * lhMult;
    const startY = cy * H - totalH / 2 + (fontSize * lhMult) / 2;
    lines.forEach((ln, li) => {
      ctx.fillText(ln, tx, startY + li * fontSize * lhMult, w);
    });
    ctx.restore();
  }

  drawTextSlot(1, $("inKicker").value, hex[3], true, 0.027, bodyFont, 700);
  drawTextSlot(2, $("inHeadline").value, hex[3], false, 0.068 + 0.028 * props[2][2], headFont, 800);
  drawTextSlot(3, $("inSub").value, hex[4], false, 0.032, bodyFont, 500);
  drawTextSlot(4, $("inCta").value, hex[3], true, 0.026, bodyFont, 700);
  drawTextSlot(10, $("inMeta").value, hex[4], false, 0.024, bodyFont, 600);
}

// ---- Live Palette Editor ----
function renderPaletteBar() {
  const row = $("palRow");
  row.innerHTML = "";
  state.design.palette.forEach((col, i) => {
    const chip = document.createElement("label");
    chip.className = "pal-chip";
    const inp = document.createElement("input");
    inp.type = "color";
    inp.value = rgbToHex(col);
    inp.oninput = () => {
      state.design.palette[i] = hexToRgb(inp.value);
      renderCanvas();
    };
    const sp = document.createElement("span");
    sp.textContent = PALETTE_LABELS[i];
    chip.append(inp, sp);
    row.appendChild(chip);
  });
}

// ---- Direct Manipulation (Drag Text / Subject on Canvas) ----
function canvasNormPos(ev) {
  const r = $("posterCanvas").getBoundingClientRect();
  return [(ev.clientX - r.left) / r.width, (ev.clientY - r.top) / r.height];
}
function hitTestSlot(nx, ny) {
  const order = [2, 1, 3, 4, 10, 0];
  for (const idx of order) {
    if (state.design.presence[idx] < 0.35) continue;
    const [cx, cy, w, h] = state.design.boxes[idx];
    if (nx >= cx - w / 2 && nx <= cx + w / 2 && ny >= cy - h / 2 && ny <= cy + h / 2) return idx;
  }
  return -1;
}
$("posterCanvas").addEventListener("pointerdown", (ev) => {
  if (!state.design) return;
  const [nx, ny] = canvasNormPos(ev);
  const idx = hitTestSlot(nx, ny);
  if (idx >= 0) {
    state.dragSlot = idx;
    state.dragOffset = [nx - state.design.boxes[idx][0], ny - state.design.boxes[idx][1]];
    $("posterCanvas").setPointerCapture(ev.pointerId);
  }
});
$("posterCanvas").addEventListener("pointermove", (ev) => {
  if (state.dragSlot < 0 || !state.design) return;
  const [nx, ny] = canvasNormPos(ev);
  state.design.boxes[state.dragSlot][0] = clamp(nx - state.dragOffset[0], 0.05, 0.95);
  state.design.boxes[state.dragSlot][1] = clamp(ny - state.dragOffset[1], 0.05, 0.95);
  renderCanvas();
});
$("posterCanvas").addEventListener("pointerup", () => { state.dragSlot = -1; });

// ---- Editable SVG Export ----
function exportEditableSvg() {
  if (!state.design) return;
  const fmt = $("fmtSel").value;
  const [W, H] = FORMAT_SIZES[fmt];
  const { boxes, presence, props, palette, global_style: gs } = state.design;
  const hex = palette.map(rgbToHex);
  const esc = (s) => s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  const ang = (gs[0] * 360).toFixed(1);
  const minS = Math.min(W, H);
  const parts = [
    `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${W} ${H}" width="${W}" height="${H}">`,
    `<defs><linearGradient id="bg" gradientTransform="rotate(${ang} 0.5 0.5)"><stop offset="0%" stop-color="${hex[0]}"/><stop offset="100%" stop-color="${hex[1]}"/></linearGradient></defs>`,
    `<rect width="${W}" height="${H}" fill="url(#bg)"/>`,
  ];
  if (presence[11] >= 0.42) {
    const [cx, cy, bw, bh] = boxes[11];
    parts.push(`<rect x="${((cx-bw/2)*W).toFixed(1)}" y="${((cy-bh/2)*H).toFixed(1)}" width="${(bw*W).toFixed(1)}" height="${(bh*H).toFixed(1)}" rx="${(minS*0.025).toFixed(1)}" fill="none" stroke="${hex[5]}" stroke-width="2" stroke-opacity="0.38"/>`);
  }
  if (presence[5] >= 0.42) {
    const [cx, cy, bw, bh] = boxes[5];
    parts.push(`<rect x="${((cx-bw/2)*W).toFixed(1)}" y="${((cy-bh/2)*H).toFixed(1)}" width="${(bw*W).toFixed(1)}" height="${(bh*H).toFixed(1)}" rx="${(minS*0.025).toFixed(1)}" fill="${hex[2]}" fill-opacity="0.82"/>`);
  }
  const slots = [
    [1, $("inKicker").value, hex[3], 700, minS * 0.027],
    [2, $("inHeadline").value, hex[3], 800, minS * (0.068 + 0.028 * props[2][2])],
    [3, $("inSub").value, hex[4], 500, minS * 0.032],
    [4, $("inCta").value, hex[3], 700, minS * 0.026],
    [10, $("inMeta").value, hex[4], 600, minS * 0.024],
  ];
  for (const [idx, txt, col, wt, sz] of slots) {
    if (presence[idx] < 0.42 || !txt.trim()) continue;
    const [cx, cy, bw] = boxes[idx];
    const al = props[idx][0];
    const anchor = al < 0.33 ? "start" : al > 0.67 ? "end" : "middle";
    const tx = anchor === "start" ? (cx - bw / 2) * W : anchor === "end" ? (cx + bw / 2) * W : cx * W;
    parts.push(`<text x="${tx.toFixed(1)}" y="${(cy*H).toFixed(1)}" text-anchor="${anchor}" dominant-baseline="central" font-family="Noto Sans Devanagari, Poppins, sans-serif" font-weight="${wt}" font-size="${sz.toFixed(1)}" fill="${col}">${esc(txt)}</text>`);
  }
  parts.push("</svg>");
  const blob = new Blob([parts.join("\n")], { type: "image/svg+xml" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = `nepcanvas-${state.occasion}-${fmt}.svg`;
  a.click();
}

// ---- Wire UI ----
function buildOccasionPills() {
  const wrap = $("occPills");
  wrap.innerHTML = "";
  for (const [id, label] of OCCASIONS) {
    const b = document.createElement("button");
    b.className = "pill deva" + (state.occasion === id ? " sel" : "");
    b.textContent = label;
    b.onclick = () => {
      state.occasion = id;
      state.copyAlt = 0;
      applyCopyPreset();
      buildOccasionPills();
      generateDesign();
    };
    wrap.appendChild(b);
  }
}

function applyCopyPreset() {
  const list = COPY_PRESETS[state.occasion] || COPY_PRESETS.dashain;
  const p = list[state.copyAlt % list.length];
  $("inKicker").value = p.k;
  $("inHeadline").value = p.h;
  $("inSub").value = p.s;
  $("inCta").value = p.c;
  $("inMeta").value = p.m;
}

$("btnSampleCopy").onclick = () => { state.copyAlt++; applyCopyPreset(); generateDesign(); };
$("btnGenerate").onclick = () => generateDesign();
$("btnShuffle").onclick = () => { state.variation = (state.variation + 1) % 16; generateDesign(); };
$("chkRectify").onchange = () => applyRectifierAndRender(null);
$("modelSel").onchange = async () => { await loadNepCanvas($("modelSel").value); generateDesign(); };
["fmtSel", "moodSel", "harmSel", "subjModeSel"].forEach((id) => ($(id).onchange = () => generateDesign()));
["inKicker", "inHeadline", "inSub", "inCta", "inMeta"].forEach((id) => ($(id).oninput = () => renderCanvas()));

$("btnExportPng").onclick = () => {
  const a = document.createElement("a");
  a.href = $("posterCanvas").toDataURL("image/png");
  a.download = `nepcanvas-${state.occasion}-${$("fmtSel").value}.png`;
  a.click();
};
$("btnExportSvg").onclick = () => exportEditableSvg();

async function handlePhotoFile(file) {
  if (!file) return;
  const img = await createImageBitmap(file);
  const c = document.createElement("canvas");
  c.width = img.width; c.height = img.height;
  c.getContext("2d").drawImage(img, 0, 0);
  state.subjectImg = c;
  state.subjectCutout = null;
  $("btnClearPhoto").style.display = "inline-flex";
  if ($("subjModeSel").value === "none") $("subjModeSel").value = "portrait_cutout";
  if ($("subjModeSel").value === "portrait_cutout") {
    try {
      state.subjectCutout = await runNepMatteCutout(c);
    } catch (e) {
      $("matteStatus").textContent = "Cutout skipped (using original photo): " + (e.message || e);
    }
  }
  generateDesign();
}
$("photoFile").onchange = (e) => handlePhotoFile(e.target.files[0]);
$("photoDrop").ondragover = (e) => e.preventDefault();
$("photoDrop").ondrop = (e) => { e.preventDefault(); handlePhotoFile(e.dataTransfer.files[0]); };
$("btnClearPhoto").onclick = () => {
  state.subjectImg = null;
  state.subjectCutout = null;
  $("subjModeSel").value = "none";
  $("btnClearPhoto").style.display = "none";
  $("matteStatus").textContent = "";
  generateDesign();
};

// Boot
buildOccasionPills();
await document.fonts.ready;
await loadNepCanvas($("modelSel").value);
await generateDesign();
