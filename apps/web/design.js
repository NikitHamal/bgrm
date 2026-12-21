// NepCanvas Design Studio — 100% on-device Nepali poster & thumbnail engine
// Clean WebGPU adapter probing, graceful offline/fallback preview, NepMatte v5 S1 cutout, interactive canvas + editable SVG/PNG export.
import { MAX_WORK_SIDE, decodeBoundedImage } from "./image-guard.js";

const ORT_CDN_URL = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.22.0/dist/ort.webgpu.min.mjs";
const ORT_WASM_PATHS = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.22.0/dist/";
const SERIF_FONTS_URL = "https://fonts.googleapis.com/css2?family=Instrument+Serif:ital@0;1&family=Noto+Serif+Devanagari:wght@600;700&family=Playfair+Display:wght@600;700&display=swap";

let _ortPromise = null;
function loadOrt() {
  if (!_ortPromise) {
    _ortPromise = import(ORT_CDN_URL)
      .then((ort) => {
        ort.env.wasm.wasmPaths = ORT_WASM_PATHS;
        ort.env.wasm.numThreads =
          typeof self !== "undefined" && self.crossOriginIsolated
            ? Math.min(4, navigator.hardwareConcurrency || 2)
            : 1;
        return ort;
      })
      .catch((err) => {
        _ortPromise = null;
        throw err;
      });
  }
  return _ortPromise;
}

let _serifFontsRequested = false;
function ensureSerifFonts() {
  if (_serifFontsRequested) return;
  if (typeof document === "undefined" || !document.head || typeof document.head.appendChild !== "function") return;
  _serifFontsRequested = true;
  const link = document.createElement("link");
  link.rel = "stylesheet";
  link.href = SERIF_FONTS_URL;
  link.onload = () => {
    const redraw = () => { if (state.design) renderCanvas(); };
    if (document.fonts && document.fonts.ready && typeof document.fonts.ready.then === "function") {
      document.fonts.ready.then(redraw);
    } else {
      redraw();
    }
  };
  link.onerror = () => { _serifFontsRequested = false; };
  document.head.appendChild(link);
}

const $ = (id) => document.getElementById(id);
const toast = (msg, ms = 2800) => {
  const s = $("snack");
  s.textContent = msg;
  s.classList.add("show");
  clearTimeout(toast._t);
  toast._t = setTimeout(() => s.classList.remove("show"), ms);
};

// ---- Schema Vocabularies (matches nepcanvas/schema.py) ----
const OCCASIONS = [
  ["dashain", "दशैँ · Dashain"],
  ["tihar", "तिहार · Tihar / Dipawali"],
  ["holi", "होली · Holi"],
  ["teej", "तीज · Haritalika Teej"],
  ["new_year", "नयाँ वर्ष · Nepali New Year"],
  ["lhosar", "ल्होसार · Lhosar"],
  ["buddha_jayanti", "बुद्ध जयन्ती · Buddha Jayanti"],
  ["sale_offer", "Sale / Promo Offer"],
  ["event_concert", "Event / Live Concert"],
  ["youtube_thumb", "YouTube Thumbnail"],
  ["school_notice", "School / Campus Notice"],
  ["editorial_quote", "Editorial Quote"],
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
const STYLE_MOODS = [
  "m3_expressive", "anthropic_editorial", "festive_luxury", "modern_minimal",
  "editorial_bold", "warm_heritage", "dark_neon", "kinetic_pop", "clean_glass", "brutalist_zine",
];
const SUBJECT_MODES = ["none", "portrait_cutout", "full_bleed_photo"];
const PALETTE_HARMONIES = [
  "auto_harmonize", "m3_tonal_expressive", "warm_editorial", "vibrant_festive", "dark_luxury", "light_airy",
];
const PALETTE_LABELS = ["BG 1", "BG 2", "Surface", "Ink 1", "Ink 2", "Accent"];
const SLOT_NAMES = [
  "Subject", "Kicker", "Headline", "Subheadline", "CTA Pill", "Card Surface",
  "Glow 1", "Glow 2", "Accent Rule", "Badge", "Date Meta", "Frame",
];
const TEXT_SLOTS = [1, 2, 3, 4, 10];
const DRAGGABLE_SLOTS = [1, 2, 3, 4, 10, 0];

const COPY_PRESETS = {
  dashain: [
    { k: "शुभकामना", h: "विजया दशमी २०८३", s: "सुख, शान्ति र समृद्धिको हार्दिक मंगलमय शुभकामना", c: "नेपाल परिवार" },
    { k: "FESTIVE WISHES", h: "Happy Dashain 2083", s: "May Goddess Durga bless your home with joy & prosperity", c: "KATHMANDU · NEPAL" },
  ],
  tihar: [
    { k: "तिहार विशेष", h: "शुभ दीपावली २०८३", s: "उज्यालो, खुसी र समृद्धिको हार्दिक मंगलमय शुभकामना", c: "दिदीबहिनी र दाजुभाइमा" },
    { k: "FESTIVAL OF LIGHTS", h: "Happy Tihar & Dipawali", s: "Wishing your home warmth, light, and abundance", c: "CELEBRATE TOGETHER" },
  ],
  holi: [
    { k: "शुभ होली", h: "फागु पूर्णिमाको शुभकामना", s: "रङ्ग र खुसीको पर्व होली मंगलमय रहोस्", c: "खुसी बाँडौँ" },
    { k: "PHAGU PURNIMA", h: "Happy Holi Nepal", s: "Celebrate colors, joy, and togetherness", c: "KATHMANDU · POKHARA" },
  ],
  teej: [
    { k: "तीज विशेष", h: "हरितालिका तीजको शुभकामना", s: "सुस्वास्थ्य, दीर्घायु र सौभाग्यको कामना", c: "शुभकामना" },
    { k: "HARITALIKA TEEJ", h: "Happy Teej", s: "Celebrating grace, strength, and sisterhood", c: "NEPAL" },
  ],
  new_year: [
    { k: "नव वर्ष", h: "नयाँ वर्ष २०८३ को शुभकामना", s: "नयाँ आशा, नयाँ उर्जा र सफलताको कामना", c: "शुभकामना" },
    { k: "NAYA BARSHA", h: "Happy New Year 2083", s: "Fresh starts, bold dreams, and brighter days", c: "2083 BS" },
  ],
  lhosar: [
    { k: "शुभ ल्होसार", h: "ल्होसारको हार्दिक शुभकामना", s: "सुख, शान्ति र प्रगतिको मंगलमय कामना", c: "तासी देलेक" },
    { k: "TASHI DELEK", h: "Happy Lhosar", s: "Peace, harmony, and prosperity in the new year", c: "NEPAL" },
  ],
  buddha_jayanti: [
    { k: "२५७० औँ बुद्ध जयन्ती", h: "बुद्ध जयन्तीको शुभकामना", s: "शान्ति, करुणा र अहिंसाको सन्देश फैलियोस्", c: "लुम्बिनी, नेपाल" },
    { k: "LUMBINI · NEPAL", h: "Buddha Jayanti", s: "Peace comes from within — walk in compassion", c: "MAY PEACE PREVAIL" },
  ],
  sale_offer: [
    { k: "MEGA SALE", h: "दशैँ महाअफर ५०% छुट", s: "सीमित अवधिका लागि सम्पूर्ण सामानमा विशेष छुट", c: "आजै अर्डर गर्नुहोस्" },
    { k: "LIMITED DROP", h: "FLAT 40% OFF", s: "Festive drop across Kathmandu & nationwide delivery", c: "SHOP NOW" },
  ],
  event_concert: [
    { k: "LIVE MUSIC", h: "काठमाडौँ लाइभ कन्सर्ट", s: "साँझ ६ बजे · पाटन दरबार स्क्वायर, ललितपुर", c: "टिकट खुला छ" },
    { k: "FREE ENTRY", h: "HIMALAYAN DESIGN SUMMIT", s: "Saturday 10 AM · Patan Museum Courtyard", c: "REGISTER NOW" },
  ],
  youtube_thumb: [
    { k: "NEW TECH", h: "नेपालको सबैभन्दा सानो AI!", s: "मोबाइलमै चल्ने सानो ONNX मोडेल", c: "हेर्नुहोस्" },
    { k: "DEEP DIVE", h: "I BUILT A 13MB AI IN NEPAL", s: "Runs offline on any phone — no cloud!", c: "WATCH NOW" },
  ],
  school_notice: [
    { k: "भर्ना सूचना", h: "नयाँ भर्ना खुल्यो २०८३", s: "कक्षा १ देखि १० सम्म छात्रवृत्ति सुविधा सहित", c: "सम्पर्क: ०१-५५२१०००" },
    { k: "ADMISSIONS OPEN", h: "ENROLLMENT 2083 BS", s: "Modern STEM labs, Montessori & Scholarship Program", c: "APPLY NOW" },
  ],
  editorial_quote: [
    { k: "विचार", h: "सिर्जनात्मकता नै भविष्य हो", s: "सरल डिजाइन, स्पष्ट सन्देश र बलियो पहिचान", c: "नेपक्यान्भास" },
    { k: "DESIGN NOTE", h: "Good design is honest.", s: "Less noise, stronger hierarchy, intentional space.", c: "STUDIO NEPAL" },
  ],
};

// Curated fallback palettes so the Studio renders beautifully even before ONNX finishes loading
const FALLBACK_PALETTES = {
  m3_expressive: [
    ["#fff8f6", "#ffdadb", "#ffffff", "#2c1517", "#5c3f42", "#b3002f"],
    ["#f6f2ff", "#e9ddff", "#ffffff", "#1e1633", "#4c3e6b", "#6750a4"],
    ["#fff7ec", "#ffdfb3", "#ffffff", "#2c1a04", "#5c3f1d", "#c75b00"],
    ["#16111d", "#261c33", "#20172b", "#f4ecff", "#d4c3eb", "#d0bcff"],
  ],
  anthropic_editorial: [
    ["#f4efe6", "#eae2d4", "#faf7f2", "#191816", "#57534e", "#c96442"],
    ["#eef1ec", "#e2e7df", "#f9faf8", "#18201b", "#4b574f", "#c96442"],
    ["#191816", "#23211e", "#201e1b", "#f5f1e8", "#b8b0a2", "#d97757"],
  ],
  festive_luxury: [
    ["#2a080c", "#5c1118", "#3d1216", "#fff7eb", "#f0d4b8", "#f4b942"],
    ["#140d21", "#2b1644", "#221336", "#fff8e7", "#e6d2ff", "#ffb703"],
    ["#090d16", "#162033", "#111827", "#f8fafc", "#cbd5e1", "#38bdf8"],
  ],
};

const state = {
  occasion: "dashain",
  fmt: "ig_post_4x5",
  copyAlt: 0,
  variation: 0,
  session: null,
  modelId: "nepcanvas_s1",
  engineMode: "preview", // "webgpu" | "wasm" | "preview"
  matteSession: null,
  subjectImg: null,
  subjectCutout: null,
  subjectTensor: new Float32Array(4 * 128 * 128),
  subjectBbox: [0.5, 0.5, 0, 0],
  rawPred: null,
  design: null,
  selectedSlot: 2, // Headline by default
  dragSlot: -1,
  dragOffset: [0, 0],
  showGuides: false,
};

// ---- Render Coalescing & Offscreen Layer Caches ----
const CUTOUT_SHADOW_BLUR = 32;
const CUTOUT_SHADOW_OFFSET_Y = 12;
const CUTOUT_SHADOW_PAD = CUTOUT_SHADOW_BLUR * 2 + CUTOUT_SHADOW_OFFSET_Y; // 76px (>= 64px blur margin + 12px offset)

let renderRafId = 0;
let lastContrastLabel = "";

const subjectTensorCache = {
  initialized: false,
  mode: null,
  subjectImg: null,
  subjectCutout: null,
};

const backdropCache = {
  canvas: null,
  ctx: null,
  key: "",
  subjectImg: null,
};

const cutoutShadowCache = {
  canvas: null,
  ctx: null,
  img: null,
  dw: 0,
  dh: 0,
};

function cancelScheduledRender() {
  if (renderRafId) {
    if (typeof cancelAnimationFrame === "function") cancelAnimationFrame(renderRafId);
    renderRafId = 0;
  }
}

function scheduleRender() {
  if (renderRafId) return;
  if (typeof requestAnimationFrame !== "function") {
    renderCanvas();
    return;
  }
  renderRafId = requestAnimationFrame(() => {
    renderRafId = 0;
    renderCanvas();
  });
}

function releaseCutoutShadowCache() {
  if (cutoutShadowCache.canvas) {
    cutoutShadowCache.canvas.width = 0;
    cutoutShadowCache.canvas.height = 0;
  }
  cutoutShadowCache.canvas = null;
  cutoutShadowCache.ctx = null;
  cutoutShadowCache.img = null;
  cutoutShadowCache.dw = 0;
  cutoutShadowCache.dh = 0;
}

function invalidateBackdropCache(releaseCanvas = false) {
  backdropCache.key = "";
  backdropCache.subjectImg = null;
  if (releaseCanvas && backdropCache.canvas) {
    backdropCache.canvas.width = 0;
    backdropCache.canvas.height = 0;
    backdropCache.canvas = null;
    backdropCache.ctx = null;
  }
}

// ---- Clean WebGPU Capability Probe (avoids ORT adapter error spam) ----
let _gpuProbed = false;
let _gpuAvailable = false;
async function probeWebGPU() {
  if (_gpuProbed) return _gpuAvailable;
  _gpuProbed = true;
  try {
    if (typeof navigator !== "undefined" && navigator.gpu) {
      const adapter = await navigator.gpu.requestAdapter();
      _gpuAvailable = Boolean(adapter);
    }
  } catch {
    _gpuAvailable = false;
  }
  return _gpuAvailable;
}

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

  const active = TEXT_SLOTS.filter((i) => pres[i] >= 0.42).sort((a, b) => boxes[a][1] - boxes[b][1]);
  const gap = 0.018 * devaPad;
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

// ---- Built-in Instant Preview Layout (zero-404 graceful fallback) ----
function buildFallbackPred() {
  const mood = $("moodSel").value;
  const subjMode = $("subjModeSel").value;
  const isWide = state.fmt === "yt_thumb_16x9" || state.fmt === "fb_banner_16x9";
  const palSet = FALLBACK_PALETTES[mood] || FALLBACK_PALETTES.festive_luxury;
  const hexes = palSet[state.variation % palSet.length];
  const palette = hexes.map(hexToRgb);

  const boxes = Array.from({ length: 12 }, () => [0.5, 0.5, 0.2, 0.1]);
  const presence = new Array(12).fill(0);
  const props = Array.from({ length: 12 }, () => [0.5, 0.5, 0.5, 0.6, 1.0, 0.2, 0.5, 0.5]);

  const v = state.variation % 3;
  if (subjMode === "portrait_cutout") {
    if (isWide) {
      boxes[0] = [0.74, 0.55, 0.46, 0.88]; presence[0] = 1;
      boxes[1] = [0.22, 0.16, 0.24, 0.065]; presence[1] = 1; props[1][0] = 0.05;
      boxes[2] = [0.30, 0.44, 0.48, 0.28]; presence[2] = 1; props[2][0] = 0.05; props[2][2] = 0.85;
      boxes[3] = [0.30, 0.68, 0.48, 0.12]; presence[3] = 1; props[3][0] = 0.05;
      boxes[4] = [0.22, 0.84, 0.28, 0.075]; presence[4] = 1; props[4][0] = 0.05;
    } else {
      boxes[0] = [0.50, 0.72, 0.72, 0.56]; presence[0] = 1;
      boxes[1] = [0.50, 0.12, 0.28, 0.052]; presence[1] = 1;
      boxes[2] = [0.50, 0.26, 0.82, 0.18]; presence[2] = 1; props[2][2] = 0.78;
      boxes[3] = [0.50, 0.40, 0.76, 0.09]; presence[3] = 1;
      boxes[4] = [0.50, 0.90, 0.36, 0.06]; presence[4] = 1;
    }
  } else if (v === 1) {
    // Editorial left-aligned Swiss grid
    boxes[1] = [0.24, 0.14, 0.30, 0.052]; presence[1] = 1; props[1][0] = 0.05;
    boxes[2] = [0.46, 0.36, 0.78, 0.22]; presence[2] = 1; props[2][0] = 0.05; props[2][2] = 0.82;
    boxes[8] = [0.20, 0.51, 0.24, 0.008]; presence[8] = 1;
    boxes[3] = [0.46, 0.62, 0.76, 0.12]; presence[3] = 1; props[3][0] = 0.05;
    boxes[4] = [0.26, 0.84, 0.36, 0.062]; presence[4] = 1; props[4][0] = 0.05;
  } else {
    // Centered editorial / M3 hero card
    if (mood === "m3_expressive") {
      boxes[5] = [0.50, 0.50, 0.86, 0.74]; presence[5] = 1; props[5][4] = 0.85; props[5][5] = 0.28;
    }
    boxes[1] = [0.50, 0.22, 0.30, 0.052]; presence[1] = 1;
    boxes[2] = [0.50, 0.43, 0.78, 0.22]; presence[2] = 1; props[2][2] = 0.84;
    boxes[8] = [0.50, 0.56, 0.18, 0.008]; presence[8] = 1;
    boxes[3] = [0.50, 0.66, 0.74, 0.11]; presence[3] = 1;
    boxes[4] = [0.50, 0.82, 0.38, 0.062]; presence[4] = 1;
  }

  // Ambient glow & frame
  boxes[6] = [0.18, 0.18, 0.55, 0.55]; presence[6] = mood === "anthropic_editorial" ? 0.1 : 1; props[6][4] = 0.35;
  boxes[11] = [0.50, 0.50, 0.90, 0.90]; presence[11] = mood === "anthropic_editorial" || mood === "festive_luxury" ? 1 : 0; props[11][4] = 0.4;

  const isSerif = mood === "anthropic_editorial" || mood === "festive_luxury" || mood === "warm_heritage";
  const gs = [0.18 + v * 0.22, 0.2, 0.12, 0.15, 0.7, 0.2, 0.3, isSerif ? 0.9 : 0.15, 0.2, 0.25, 0.2, 0.35, 0.6, 0.75, 0.3, 0.65];
  return { boxes, presence, props, palette, global_style: gs };
}

// ---- Model Loading (parallel runtime/GPU/fetch + single-download buffer reuse + session cleanup) ----
let _modelLoadToken = 0;
let _modelAbortController = null;

async function releaseSession(sess) {
  if (sess && typeof sess.release === "function") {
    try {
      await sess.release();
    } catch {
      // Ignore errors from already-disposed sessions
    }
  }
}

async function loadNepCanvas(modelId) {
  const token = ++_modelLoadToken;
  if (_modelAbortController) {
    _modelAbortController.abort();
  }
  const controller = typeof AbortController !== "undefined" ? new AbortController() : null;
  _modelAbortController = controller;

  state.modelId = modelId;
  const badge = $("ncBackend");
  badge.textContent = "loading…";
  badge.className = "pill-badge";

  const prevSession = state.session;
  if (prevSession) {
    state.session = null;
    await releaseSession(prevSession);
    if (token !== _modelLoadToken) return;
  }

  const url = `models/${modelId}.fp16.onnx`;
  try {
    const fetchOpts = controller ? { signal: controller.signal } : undefined;
    const [ort, gpuOk, res] = await Promise.all([
      loadOrt(),
      probeWebGPU(),
      fetch(url, fetchOpts),
    ]);
    if (token !== _modelLoadToken) return;

    if (!res.ok) {
      state.session = null;
      state.engineMode = "preview";
      badge.textContent = "Instant Preview";
      badge.className = "pill-badge warn";
      return;
    }

    const modelBytes = new Uint8Array(await res.arrayBuffer());
    if (token !== _modelLoadToken) return;

    let session;
    let engineMode;
    try {
      const eps = gpuOk ? ["webgpu", "wasm"] : ["wasm"];
      session = await ort.InferenceSession.create(modelBytes, {
        executionProviders: eps,
        graphOptimizationLevel: "all",
      });
      engineMode = gpuOk ? "webgpu" : "wasm";
    } catch {
      if (token !== _modelLoadToken) return;
      session = await ort.InferenceSession.create(modelBytes, {
        executionProviders: ["wasm"],
      });
      engineMode = "wasm";
    }

    if (token !== _modelLoadToken) {
      await releaseSession(session);
      return;
    }

    state.session = session;
    state.engineMode = engineMode;
    badge.textContent = engineMode === "webgpu" ? "WebGPU" : "WASM";
    badge.className = "pill-badge ok";
  } catch {
    if (token !== _modelLoadToken) return;
    state.session = null;
    state.engineMode = "preview";
    badge.textContent = "Instant Preview";
    badge.className = "pill-badge warn";
  } finally {
    if (_modelAbortController === controller) {
      _modelAbortController = null;
    }
  }
}

// ---- On-device NepMatte v5 S1 Cutout ----
async function runNepMatteCutout(img) {
  $("matteStatus").textContent = "Running NepMatte v5 S1 locally…";
  const ort = await loadOrt();
  if (!state.matteSession) {
    const gpuOk = await probeWebGPU();
    const url = gpuOk ? "models/nepmatte_v5_s1_640x384.fp16.onnx" : "models/nepmatte_v5_s1_640x384.fp32.onnx";
    const eps = gpuOk ? ["webgpu", "wasm"] : ["wasm"];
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

  const outScale = Math.min(1, MAX_WORK_SIDE / Math.max(img.width, img.height));
  const outW = Math.max(1, Math.round(img.width * outScale));
  const outH = Math.max(1, Math.round(img.height * outScale));
  const cut = document.createElement("canvas");
  cut.width = outW; cut.height = outH;
  const cg = cut.getContext("2d");
  cg.imageSmoothingQuality = "high";
  cg.drawImage(img, 0, 0, outW, outH);
  cg.globalCompositeOperation = "destination-in";
  cg.drawImage(ac, 0, 0, outW, outH);
  cg.globalCompositeOperation = "source-over";

  $("matteStatus").textContent = `Cutout ready in ${ms} ms (NepMatte v5 S1 · 100% local)`;
  return cut;
}

function updateSubjectTensor() {
  const mode = $("subjModeSel").value;
  if (
    subjectTensorCache.initialized &&
    subjectTensorCache.mode === mode &&
    subjectTensorCache.subjectImg === state.subjectImg &&
    subjectTensorCache.subjectCutout === state.subjectCutout
  ) {
    return;
  }
  subjectTensorCache.initialized = true;
  subjectTensorCache.mode = mode;
  subjectTensorCache.subjectImg = state.subjectImg;
  subjectTensorCache.subjectCutout = state.subjectCutout;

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

// ---- Inference or Instant Preview ----
async function generateDesign() {
  updateSubjectTensor();
  if (!state.session) {
    state.rawPred = buildFallbackPred();
    applyRectifierAndRender("instant");
    return;
  }

  const h = $("inHeadline").value.trim();
  const sub = $("inSub").value.trim();
  const k = $("inKicker").value.trim();
  const cta = $("inCta").value.trim();
  const drH = devaRatio(h), drS = devaRatio(sub);
  const scriptIdx = drH > 0.45 ? 0 : (drH > 0.05 || drS > 0.05 ? 1 : 2);
  const densIdx = !sub ? 0 : (h.length + sub.length > 55 ? 2 : 1);

  const ctx = BigInt64Array.from([
    BigInt(OCCASIONS.findIndex((o) => o[0] === state.occasion)),
    BigInt(FORMATS.indexOf(state.fmt)),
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

  const ort = await loadOrt();
  const activeSession = state.session;
  if (!activeSession) {
    state.rawPred = buildFallbackPred();
    applyRectifierAndRender("instant");
    return;
  }

  const t0 = performance.now();
  const out = await activeSession.run({
    subject_rgba: new ort.Tensor("float32", state.subjectTensor, [1, 4, 128, 128]),
    context_ids: new ort.Tensor("int64", ctx, [1, 8]),
    text_stats: new ort.Tensor("float32", txtStats, [1, 12]),
  });
  const ms = `${(performance.now() - t0).toFixed(1)} ms`;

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

function applyRectifierAndRender(msLabel) {
  if (!state.rawPred) return;
  const dr = devaRatio($("inHeadline").value + " " + $("inSub").value);
  state.design = $("chkRectify").checked ? rectifyDesign(state.rawPred, state.fmt, dr) : structuredClone(state.rawPred);
  if (msLabel != null) $("statTime").textContent = msLabel;
  $("statVar").textContent = `#${(state.variation % 16) + 1} / 16`;
  renderPaletteInspector();
  syncLayerInspector();
  renderCanvas();
}

// ---- Canvas Renderer ----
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

function drawMotif(ctx, W, H, occasion, mood, accentHex, opacity) {
  ctx.save();
  ctx.globalAlpha = opacity;
  ctx.strokeStyle = accentHex;
  ctx.fillStyle = accentHex;
  const minS = Math.min(W, H);

  if (mood === "m3_expressive") {
    // Organic Material 3 Expressive scalloped ring & soft pill accents
    const cx = W * 0.84, cy = H * 0.16, r = minS * 0.14;
    ctx.beginPath();
    for (let i = 0; i <= 72; i++) {
      const a = (i / 72) * Math.PI * 2;
      const rr = r * (1 + 0.08 * Math.sin(a * 10));
      const px = cx + Math.cos(a) * rr, py = cy + Math.sin(a) * rr;
      i === 0 ? ctx.moveTo(px, py) : ctx.lineTo(px, py);
    }
    ctx.closePath();
    ctx.lineWidth = 2.5;
    ctx.stroke();
    ctx.restore();
    return;
  }

  if (mood === "anthropic_editorial") {
    // Subtle corner registration marks
    const m = minS * 0.045, len = minS * 0.028;
    ctx.lineWidth = 1.5;
    for (const [x, y, dx, dy] of [[m, m, 1, 1], [W - m, m, -1, 1], [m, H - m, 1, -1], [W - m, H - m, -1, -1]]) {
      ctx.beginPath();
      ctx.moveTo(x, y + dy * len); ctx.lineTo(x, y); ctx.lineTo(x + dx * len, y);
      ctx.stroke();
    }
    ctx.restore();
    return;
  }

  if (occasion === "dashain" || occasion === "teej" || occasion === "buddha_jayanti") {
    const cx = W * 0.5, cy = H * 0.44;
    for (let r = 1; r <= 4; r++) {
      ctx.lineWidth = r === 4 ? 2 : 1.1;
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
    ctx.lineWidth = 2.4;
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

function buildBackdropKey(W, H, gs, hex, occasion, mood, subjMode, fullBleedImg, boxes, presence, props) {
  const slotKey = (idx) =>
    presence[idx] >= 0.42
      ? `${boxes[idx][0]},${boxes[idx][1]},${boxes[idx][2]},${boxes[idx][3]},${props[idx][4]}`
      : "0";
  const imgDims = fullBleedImg ? `${fullBleedImg.width}x${fullBleedImg.height}` : "";
  return [
    W, H, gs[0], gs[6],
    hex[0], hex[1], hex[2], hex[3], hex[5],
    occasion, mood, subjMode, imgDims,
    slotKey(5), slotKey(6), slotKey(7), slotKey(11),
  ].join("|");
}

function getBackdropCanvas(W, H, minS, gs, hex, mood, subjMode, fullBleedImg, boxes, presence, props) {
  const key = buildBackdropKey(W, H, gs, hex, state.occasion, mood, subjMode, fullBleedImg, boxes, presence, props);
  if (
    backdropCache.canvas &&
    backdropCache.key === key &&
    backdropCache.subjectImg === fullBleedImg
  ) {
    return backdropCache.canvas;
  }

  if (!backdropCache.canvas) {
    backdropCache.canvas = document.createElement("canvas");
    backdropCache.ctx = backdropCache.canvas.getContext("2d");
  }
  const bCanvas = backdropCache.canvas;
  if (bCanvas.width !== W || bCanvas.height !== H) {
    bCanvas.width = W;
    bCanvas.height = H;
  }
  const bctx = backdropCache.ctx;

  // 1. Background gradient
  const ang = gs[0] * Math.PI * 2;
  const gx = Math.cos(ang) * W * 0.5, gy = Math.sin(ang) * H * 0.5;
  const grad = bctx.createLinearGradient(W * 0.5 - gx, H * 0.5 - gy, W * 0.5 + gx, H * 0.5 + gy);
  grad.addColorStop(0, hex[0]);
  grad.addColorStop(1, hex[1]);
  bctx.fillStyle = grad;
  bctx.fillRect(0, 0, W, H);

  // 2. Ambient glow orbs
  for (const idx of [6, 7]) {
    if (presence[idx] < 0.42) continue;
    const [cx, cy, bw, bh] = boxes[idx];
    const rad = Math.max(bw * W, bh * H) * 0.65;
    const og = bctx.createRadialGradient(cx * W, cy * H, 4, cx * W, cy * H, rad);
    og.addColorStop(0, idx === 6 ? hex[5] : hex[1]);
    og.addColorStop(1, "transparent");
    bctx.save();
    bctx.globalAlpha = clamp(props[idx][4] * 0.38, 0.06, 0.36);
    bctx.fillStyle = og;
    bctx.fillRect(0, 0, W, H);
    bctx.restore();
  }

  // 3. Motif
  drawMotif(bctx, W, H, state.occasion, mood, hex[5], clamp(gs[6] * 0.34, 0.08, 0.28));

  // 4. Full-bleed photo
  if (fullBleedImg) {
    const sc = Math.max(W / fullBleedImg.width, H / fullBleedImg.height);
    const dw = fullBleedImg.width * sc, dh = fullBleedImg.height * sc;
    bctx.drawImage(fullBleedImg, (W - dw) / 2, (H - dh) / 2, dw, dh);
    const vg = bctx.createLinearGradient(0, 0, 0, H);
    vg.addColorStop(0, hex[0] + "66");
    vg.addColorStop(0.55, hex[0] + "33");
    vg.addColorStop(1, hex[0] + "dd");
    bctx.fillStyle = vg;
    bctx.fillRect(0, 0, W, H);
  }

  // 5. Hairline frame (slot 11)
  if (presence[11] >= 0.42) {
    const [cx, cy, bw, bh] = boxes[11];
    bctx.save();
    bctx.strokeStyle = hex[5];
    bctx.globalAlpha = clamp(props[11][4] * 0.55, 0.14, 0.45);
    bctx.lineWidth = mood === "anthropic_editorial" ? 1.5 : 2.5;
    roundRectPath(bctx, (cx - bw / 2) * W, (cy - bh / 2) * H, bw * W, bh * H, minS * 0.022);
    bctx.stroke();
    bctx.restore();
  }

  // 6. Tonal Surface / Scrim Card (slot 5)
  if (presence[5] >= 0.42) {
    const [cx, cy, bw, bh] = boxes[5];
    const x = (cx - bw / 2) * W, y = (cy - bh / 2) * H, ww = bw * W, hh = bh * H;
    bctx.save();
    bctx.globalAlpha = clamp(props[5][4] * 0.88, 0.25, 0.90);
    bctx.fillStyle = hex[2];
    roundRectPath(bctx, x, y, ww, hh, Math.min(ww, hh) * (mood === "m3_expressive" ? 0.08 : 0.04));
    bctx.fill();
    bctx.strokeStyle = hex[3];
    bctx.globalAlpha = 0.09;
    bctx.lineWidth = 1.5;
    bctx.stroke();
    bctx.restore();
  }

  backdropCache.key = key;
  backdropCache.subjectImg = fullBleedImg;
  return bCanvas;
}

function getCutoutShadowCanvas(img, dw, dh) {
  if (
    cutoutShadowCache.canvas &&
    cutoutShadowCache.img === img &&
    cutoutShadowCache.dw === dw &&
    cutoutShadowCache.dh === dh
  ) {
    return cutoutShadowCache.canvas;
  }

  const pad = CUTOUT_SHADOW_PAD;
  const cw = Math.ceil(dw) + pad * 2;
  const ch = Math.ceil(dh) + pad * 2;
  if (!cutoutShadowCache.canvas) {
    cutoutShadowCache.canvas = document.createElement("canvas");
    cutoutShadowCache.ctx = cutoutShadowCache.canvas.getContext("2d");
  }
  const sCanvas = cutoutShadowCache.canvas;
  if (sCanvas.width !== cw || sCanvas.height !== ch) {
    sCanvas.width = cw;
    sCanvas.height = ch;
  }
  const sctx = cutoutShadowCache.ctx;
  sctx.clearRect(0, 0, cw, ch);
  sctx.save();
  sctx.shadowColor = "rgba(0,0,0,0.34)";
  sctx.shadowBlur = CUTOUT_SHADOW_BLUR;
  sctx.shadowOffsetY = CUTOUT_SHADOW_OFFSET_Y;
  sctx.drawImage(img, pad, pad, dw, dh);
  sctx.restore();

  cutoutShadowCache.img = img;
  cutoutShadowCache.dw = dw;
  cutoutShadowCache.dh = dh;
  return sCanvas;
}

function renderCanvas(forExport = false) {
  if (!forExport) cancelScheduledRender();
  if (!state.design) return;
  const [W, H] = FORMAT_SIZES[state.fmt] || [1080, 1350];
  const canvas = $("posterCanvas");
  if (canvas.width !== W || canvas.height !== H) { canvas.width = W; canvas.height = H; }
  const ctx = canvas.getContext("2d");

  const { boxes, presence, props, palette, global_style: gs } = state.design;
  const hex = palette.map(rgbToHex);
  const minS = Math.min(W, H);
  const mood = $("moodSel").value;

  // WCAG badge (guarded DOM write)
  const avgBg = [0, 1, 2].map((k) => 0.55 * palette[0][k] + 0.45 * palette[1][k]);
  const cr = contrastRatio(palette[3], avgBg);
  const contrastLabel = `WCAG ${cr.toFixed(1)}:1 (${cr >= 7 ? "AAA" : cr >= 4.5 ? "AA" : "Low"})`;
  if (contrastLabel !== lastContrastLabel) {
    lastContrastLabel = contrastLabel;
    const contrastEl = $("statContrast");
    contrastEl.textContent = contrastLabel;
    contrastEl.className = "pill-badge " + (cr >= 4.5 ? "ok" : "warn");
  }

  // 1-6. Cached static backdrop composite
  const subjMode = $("subjModeSel").value;
  const fullBleedImg = subjMode === "full_bleed_photo" && state.subjectImg ? state.subjectImg : null;
  const backdrop = getBackdropCanvas(W, H, minS, gs, hex, mood, subjMode, fullBleedImg, boxes, presence, props);
  ctx.drawImage(backdrop, 0, 0);

  // 7. Portrait Cutout (slot 0) with cached padded drop shadow
  if (subjMode === "portrait_cutout" && presence[0] >= 0.35 && (state.subjectCutout || state.subjectImg)) {
    const img = state.subjectCutout || state.subjectImg;
    const [cx, cy, bw, bh] = boxes[0];
    const targetW = bw * W, targetH = bh * H;
    const sc = Math.min(targetW / img.width, targetH / img.height);
    const dw = img.width * sc, dh = img.height * sc;
    if (dw > 0 && dh > 0) {
      const shadowed = getCutoutShadowCanvas(img, dw, dh);
      ctx.drawImage(shadowed, cx * W - dw / 2 - CUTOUT_SHADOW_PAD, cy * H - dh / 2 - CUTOUT_SHADOW_PAD);
    }
  }

  // 8. Accent rule (slot 8)
  if (presence[8] >= 0.42) {
    const [cx, cy, bw, bh] = boxes[8];
    ctx.save();
    ctx.fillStyle = hex[5];
    ctx.globalAlpha = 0.9;
    roundRectPath(ctx, (cx - bw / 2) * W, (cy - bh / 2) * H, bw * W, Math.max(4, bh * H), 4);
    ctx.fill();
    ctx.restore();
  }

  // 9. Typography
  const useSerif = gs[7] > 0.55 || mood === "anthropic_editorial";
  if (!forExport && useSerif) ensureSerifFonts();
  const headFont = useSerif
    ? '"Noto Serif Devanagari", "Instrument Serif", "Playfair Display", Georgia, serif'
    : '"Noto Sans Devanagari", "Inter", sans-serif';
  const bodyFont = '"Noto Sans Devanagari", "Inter", sans-serif';

  const drawTextSlot = (idx, text, color, isPill, weight, fontFam, baseRatio) => {
    if (presence[idx] < 0.42 || !text.trim()) return;
    const [cx, cy, bw, bh] = boxes[idx];
    const x = (cx - bw / 2) * W, y = (cy - bh / 2) * H, ww = bw * W, hh = bh * H;
    const alignVal = props[idx][0];
    const align = alignVal < 0.33 ? "left" : alignVal > 0.67 ? "right" : "center";

    let px = minS * baseRatio * (0.65 + 0.55 * props[idx][2]);
    ctx.save();
    ctx.font = `${weight} ${px}px ${fontFam}`;
    let lines = wrapText(ctx, text, ww * 0.94);
    while (lines.length * px * 1.24 > hh * 1.08 && px > minS * 0.022) {
      px *= 0.92;
      ctx.font = `${weight} ${px}px ${fontFam}`;
      lines = wrapText(ctx, text, ww * 0.94);
    }

    if (isPill) {
      const pillW = Math.min(ww, Math.max(...lines.map((l) => ctx.measureText(l).width)) + px * 1.9);
      const pillH = Math.max(hh * 0.85, px * 1.9);
      const px0 = align === "left" ? x : align === "right" ? x + ww - pillW : cx * W - pillW / 2;
      const py0 = cy * H - pillH / 2;
      ctx.fillStyle = hex[5];
      roundRectPath(ctx, px0, py0, pillW, pillH, pillH * 0.5);
      ctx.fill();
      const pillInk = contrastRatio(palette[0], palette[5]) >= 4.5 ? hex[0] : (relLum(palette[5]) > 0.42 ? "#141210" : "#ffffff");
      ctx.fillStyle = pillInk;
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(lines[0], px0 + pillW / 2, cy * H + 1);
      ctx.restore();
      return;
    }

    ctx.fillStyle = color;
    ctx.textAlign = align;
    ctx.textBaseline = "middle";
    const tx = align === "left" ? x : align === "right" ? x + ww : cx * W;
    const lh = px * (devaRatio(text) > 0.15 ? 1.28 : 1.16);
    const startY = cy * H - ((lines.length - 1) * lh) / 2;
    lines.forEach((line, i) => ctx.fillText(line, tx, startY + i * lh));
    ctx.restore();
  };

  drawTextSlot(1, $("inKicker").value, hex[3], true, 700, bodyFont, 0.026);
  drawTextSlot(2, $("inHeadline").value, hex[3], false, useSerif ? 700 : 800, headFont, 0.082);
  drawTextSlot(3, $("inSub").value, hex[4], false, 500, bodyFont, 0.036);
  drawTextSlot(4, $("inCta").value, hex[3], true, 700, bodyFont, 0.025);

  // 10. Optional studio guides & active layer selection box (omitted on export)
  if (!forExport && state.showGuides) {
    const [ml, mt, mr, mb] = SAFE_MARGINS[state.fmt] || SAFE_MARGINS.ig_post_4x5;
    ctx.save();
    ctx.strokeStyle = "rgba(201, 74, 56, 0.45)";
    ctx.setLineDash([8, 6]);
    ctx.lineWidth = 2;
    ctx.strokeRect(ml * W, mt * H, (1 - ml - mr) * W, (1 - mt - mb) * H);
    ctx.restore();
  }
  if (!forExport && state.selectedSlot >= 0 && presence[state.selectedSlot] >= 0.42) {
    const [cx, cy, bw, bh] = boxes[state.selectedSlot];
    ctx.save();
    ctx.strokeStyle = "rgba(201, 74, 56, 0.85)";
    ctx.lineWidth = 2.5;
    ctx.setLineDash([7, 5]);
    ctx.strokeRect((cx - bw / 2) * W - 6, (cy - bh / 2) * H - 6, bw * W + 12, bh * H + 12);
    ctx.restore();
  }
}

// ---- Inspector Sync ----
function renderPaletteInspector() {
  if (!state.design) return;
  const grid = $("palGrid");
  grid.innerHTML = "";
  state.design.palette.forEach((col, i) => {
    const h = rgbToHex(col);
    const el = document.createElement("div");
    el.className = "pal-item";
    el.innerHTML = `
      <input type="color" value="${h}" data-idx="${i}" aria-label="${PALETTE_LABELS[i]}" />
      <div class="pal-meta"><b>${PALETTE_LABELS[i]}</b><code>${h}</code></div>
    `;
    el.querySelector("input").addEventListener("input", (e) => {
      state.design.palette[i] = hexToRgb(e.target.value);
      el.querySelector("code").textContent = e.target.value;
      scheduleRender();
    });
    grid.appendChild(el);
  });
}

function syncLayerInspector() {
  if (!state.design) return;
  const idx = state.selectedSlot;
  $("selLayerName").textContent = SLOT_NAMES[idx] || "Layer";
  const al = state.design.props[idx][0];
  const curAlign = al < 0.33 ? "0.05" : al > 0.67 ? "0.95" : "0.50";
  $("alignSeg").querySelectorAll("button").forEach((b) => {
    b.classList.toggle("sel", b.dataset.align === curAlign);
  });
  const sc = state.design.props[idx][2];
  $("layerScale").value = sc.toFixed(2);
  $("scaleVal").textContent = `${Math.round((0.65 + 0.55 * sc) * 100)}%`;
  $("layerVisible").checked = state.design.presence[idx] >= 0.42;
}

// ---- Editable SVG & PNG Export ----
function exportPNG() {
  if (!state.design) return;
  cancelScheduledRender();
  renderCanvas(true);
  const a = document.createElement("a");
  a.download = `nepcanvas-${state.occasion}-${state.fmt}.png`;
  a.href = $("posterCanvas").toDataURL("image/png");
  a.click();
  renderCanvas(false);
  toast("Exported high-res PNG");
}

function exportSVG() {
  if (!state.design) return;
  const [W, H] = FORMAT_SIZES[state.fmt] || [1080, 1350];
  const { boxes, presence, props, palette, global_style: gs } = state.design;
  const hex = palette.map(rgbToHex);
  const minS = Math.min(W, H);
  const esc = (s) => (s || "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
  const parts = [
    `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${W} ${H}" width="${W}" height="${H}">`,
    `<defs><linearGradient id="bg" gradientTransform="rotate(${(gs[0] * 360).toFixed(1)} 0.5 0.5)">`,
    `<stop offset="0%" stop-color="${hex[0]}"/><stop offset="100%" stop-color="${hex[1]}"/></linearGradient></defs>`,
    `<rect width="${W}" height="${H}" fill="url(#bg)"/>`,
  ];
  if (presence[5] >= 0.42) {
    const [cx, cy, bw, bh] = boxes[5];
    parts.push(`<rect x="${((cx - bw / 2) * W).toFixed(1)}" y="${((cy - bh / 2) * H).toFixed(1)}" width="${(bw * W).toFixed(1)}" height="${(bh * H).toFixed(1)}" rx="28" fill="${hex[2]}" fill-opacity="0.86"/>`);
  }
  const addText = (idx, txt, col, weight, ratio, pill) => {
    if (presence[idx] < 0.42 || !txt.trim()) return;
    const [cx, cy, bw, bh] = boxes[idx];
    const al = props[idx][0];
    const anchor = al < 0.33 ? "start" : al > 0.67 ? "end" : "middle";
    const tx = anchor === "start" ? (cx - bw / 2) * W : anchor === "end" ? (cx + bw / 2) * W : cx * W;
    const px = minS * ratio * (0.65 + 0.55 * props[idx][2]);
    if (pill) {
      parts.push(`<rect x="${((cx - bw / 2) * W).toFixed(1)}" y="${((cy - bh / 2) * H).toFixed(1)}" width="${(bw * W).toFixed(1)}" height="${(bh * H).toFixed(1)}" rx="${(bh * H * 0.5).toFixed(1)}" fill="${hex[5]}"/>`);
      col = relLum(palette[5]) > 0.42 ? "#141210" : "#ffffff";
    }
    parts.push(`<text x="${(pill ? cx * W : tx).toFixed(1)}" y="${(cy * H).toFixed(1)}" text-anchor="${pill ? "middle" : anchor}" dominant-baseline="central" font-family="Noto Sans Devanagari, Inter, sans-serif" font-weight="${weight}" font-size="${px.toFixed(1)}" fill="${col}">${esc(txt)}</text>`);
  };
  addText(1, $("inKicker").value, hex[3], 700, 0.026, true);
  addText(2, $("inHeadline").value, hex[3], 800, 0.080, false);
  addText(3, $("inSub").value, hex[4], 500, 0.036, false);
  addText(4, $("inCta").value, hex[3], 700, 0.025, true);
  parts.push("</svg>");

  const blob = new Blob([parts.join("\n")], { type: "image/svg+xml" });
  const a = document.createElement("a");
  a.download = `nepcanvas-${state.occasion}-${state.fmt}.svg`;
  a.href = URL.createObjectURL(blob);
  a.click();
  toast("Exported editable SVG");
}

// ---- Pointer Selection & Dragging ----
function canvasNormPos(e) {
  const r = $("posterCanvas").getBoundingClientRect();
  return [clamp((e.clientX - r.left) / r.width, 0, 1), clamp((e.clientY - r.top) / r.height, 0, 1)];
}

function setupCanvasDrag() {
  const cv = $("posterCanvas");
  cv.addEventListener("pointerdown", (e) => {
    if (!state.design) return;
    const [nx, ny] = canvasNormPos(e);
    for (const idx of DRAGGABLE_SLOTS) {
      if (state.design.presence[idx] < 0.42) continue;
      const [cx, cy, bw, bh] = state.design.boxes[idx];
      if (Math.abs(nx - cx) <= bw / 2 + 0.02 && Math.abs(ny - cy) <= bh / 2 + 0.02) {
        state.selectedSlot = idx;
        state.dragSlot = idx;
        state.dragOffset = [nx - cx, ny - cy];
        cv.setPointerCapture(e.pointerId);
        syncLayerInspector();
        renderCanvas();
        return;
      }
    }
  });
  cv.addEventListener("pointermove", (e) => {
    if (state.dragSlot < 0 || !state.design) return;
    const [nx, ny] = canvasNormPos(e);
    state.design.boxes[state.dragSlot][0] = clamp(nx - state.dragOffset[0], 0.05, 0.95);
    state.design.boxes[state.dragSlot][1] = clamp(ny - state.dragOffset[1], 0.05, 0.95);
    scheduleRender();
  });
  const endDrag = () => { state.dragSlot = -1; };
  cv.addEventListener("pointerup", endDrag);
  cv.addEventListener("pointercancel", endDrag);
}

// ---- Wire Controls & Boot ----
function applyOccasionCopy() {
  const list = COPY_PRESETS[state.occasion] || COPY_PRESETS.dashain;
  const p = list[state.copyAlt % list.length];
  $("inKicker").value = p.k;
  $("inHeadline").value = p.h;
  $("inSub").value = p.s;
  $("inCta").value = p.c;
}

function setFormat(fmt) {
  state.fmt = fmt;
  invalidateBackdropCache(false);
  releaseCutoutShadowCache();
  $("fmtSelMobile").value = fmt;
  $("fmtSeg").querySelectorAll("button").forEach((b) => b.classList.toggle("sel", b.dataset.fmt === fmt));
  generateDesign();
}

async function handlePhotoFile(file) {
  if (!file) return;
  let img;
  try {
    img = await decodeBoundedImage(file, { maxWorkSide: MAX_WORK_SIDE });
  } catch (err) {
    toast(err?.message || "Could not load photo.");
    return;
  }
  const s = Math.min(1, MAX_WORK_SIDE / Math.max(img.width, img.height));
  const c = document.createElement("canvas");
  c.width = Math.max(1, Math.round(img.width * s));
  c.height = Math.max(1, Math.round(img.height * s));
  const g = c.getContext("2d");
  g.imageSmoothingQuality = "high";
  g.drawImage(img, 0, 0, c.width, c.height);
  if (typeof img.close === "function") img.close();

  state.subjectImg = c;
  $("btnClearPhoto").style.display = "inline-flex";
  $("subjModeSel").value = "portrait_cutout";
  try {
    state.subjectCutout = await runNepMatteCutout(c);
  } catch {
    state.subjectCutout = null;
    $("matteStatus").textContent = "Using original photo (NepMatte unavailable).";
  }
  generateDesign();
}

async function init() {
  // Populate occasions
  const occSel = $("occasionSel");
  OCCASIONS.forEach(([id, label]) => {
    const opt = document.createElement("option");
    opt.value = id;
    opt.textContent = label;
    occSel.appendChild(opt);
  });

  // Left rail tabs
  $("railTabs").addEventListener("click", (e) => {
    const btn = e.target.closest("button[data-tab]");
    if (!btn) return;
    const t = btn.dataset.tab;
    $("railTabs").querySelectorAll("button").forEach((b) => b.classList.toggle("active", b === btn));
    document.querySelectorAll(".tab-pane").forEach((p) => p.classList.toggle("active", p.dataset.pane === t));
  });

  // Format switchers
  $("fmtSeg").addEventListener("click", (e) => {
    const b = e.target.closest("button[data-fmt]");
    if (b) setFormat(b.dataset.fmt);
  });
  $("fmtSelMobile").addEventListener("change", (e) => setFormat(e.target.value));

  // Occasion & copy
  occSel.addEventListener("change", () => {
    state.occasion = occSel.value;
    applyOccasionCopy();
    generateDesign();
  });
  $("btnLangToggle").addEventListener("click", () => {
    state.copyAlt = (state.copyAlt + 1) % 2;
    applyOccasionCopy();
    generateDesign();
  });
  ["inHeadline", "inSub", "inKicker", "inCta"].forEach((id) => {
    $(id).addEventListener("input", () => scheduleRender());
  });

  // Signature aesthetic cards
  $("presetCards").addEventListener("click", (e) => {
    const card = e.target.closest(".preset-card");
    if (!card) return;
    $("presetCards").querySelectorAll(".preset-card").forEach((c) => c.classList.toggle("sel", c === card));
    $("moodSel").value = card.dataset.mood;
    $("harmSel").value = card.dataset.harm;
    generateDesign();
  });
  $("moodSel").addEventListener("change", () => {
    const m = $("moodSel").value;
    $("presetCards").querySelectorAll(".preset-card").forEach((c) => c.classList.toggle("sel", c.dataset.mood === m));
    generateDesign();
  });
  $("harmSel").addEventListener("change", generateDesign);
  $("subjModeSel").addEventListener("change", generateDesign);
  $("chkRectify").addEventListener("change", () => applyRectifierAndRender());

  $("modelSel").addEventListener("change", async () => {
    const targetModel = $("modelSel").value;
    await loadNepCanvas(targetModel);
    if (state.modelId === targetModel) generateDesign();
  });

  // Shuffle, guides, reset, export
  const doShuffle = () => { state.variation = (state.variation + 1) % 16; generateDesign(); };
  $("btnShuffle").addEventListener("click", doShuffle);
  $("btnShuffleTop").addEventListener("click", doShuffle);
  $("btnPaletteAuto").addEventListener("click", doShuffle);
  $("btnGuides").addEventListener("click", () => {
    state.showGuides = !state.showGuides;
    $("btnGuides").classList.toggle("soft", state.showGuides);
    renderCanvas();
  });
  $("btnReset").addEventListener("click", () => applyRectifierAndRender());
  $("btnExportPng").addEventListener("click", exportPNG);
  $("btnExportSvg").addEventListener("click", exportSVG);

  // Layer inspector controls
  $("alignSeg").addEventListener("click", (e) => {
    const b = e.target.closest("button[data-align]");
    if (!b || !state.design) return;
    state.design.props[state.selectedSlot][0] = parseFloat(b.dataset.align);
    syncLayerInspector();
    renderCanvas();
  });
  $("layerScale").addEventListener("input", (e) => {
    if (!state.design) return;
    const v = parseFloat(e.target.value);
    state.design.props[state.selectedSlot][2] = v;
    $("scaleVal").textContent = `${Math.round((0.65 + 0.55 * v) * 100)}%`;
    scheduleRender();
  });
  $("layerVisible").addEventListener("change", (e) => {
    if (!state.design) return;
    state.design.presence[state.selectedSlot] = e.target.checked ? 1.0 : 0.0;
    renderCanvas();
  });

  // Photo drop & input
  $("photoInput").addEventListener("change", (e) => handlePhotoFile(e.target.files?.[0]));
  const dz = $("dropZone");
  dz.addEventListener("dragover", (e) => { e.preventDefault(); dz.style.borderColor = "var(--accent)"; });
  dz.addEventListener("dragleave", () => { dz.style.borderColor = ""; });
  dz.addEventListener("drop", (e) => {
    e.preventDefault();
    dz.style.borderColor = "";
    handlePhotoFile(e.dataTransfer?.files?.[0]);
  });
  $("btnClearPhoto").addEventListener("click", () => {
    state.subjectImg = null;
    state.subjectCutout = null;
    releaseCutoutShadowCache();
    invalidateBackdropCache(false);
    $("subjModeSel").value = "none";
    $("btnClearPhoto").style.display = "none";
    $("matteStatus").textContent = "No photo uploaded — using pure typographic composition.";
    generateDesign();
  });

  setupCanvasDrag();
  applyOccasionCopy();
  if (typeof document !== "undefined" && document.fonts) {
    document.fonts.ready?.then(() => { if (state.design) renderCanvas(); });
    document.fonts.addEventListener?.("loadingdone", () => { if (state.design) renderCanvas(); });
  }
  // Render instant preview immediately, then load neural ONNX model cleanly
  state.rawPred = buildFallbackPred();
  applyRectifierAndRender("instant");
  await loadNepCanvas("nepcanvas_s1");
  if (state.session) generateDesign();
}

init();
