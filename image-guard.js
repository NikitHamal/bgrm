// Pre-decode image size and pixel-dimension guard to prevent memory exhaustion (CWE-400).
export const MAX_FILE_BYTES = 25 * 1024 * 1024; // 25 MiB
export const MAX_SOURCE_PIXELS = 25_000_000; // 25 megapixels
export const MAX_SOURCE_DIM = 8192; // max width or height in px
export const MAX_WORK_SIDE = 1600; // max working canvas long side in px
export const HEADER_READ_BYTES = 65536; // 64 KiB header peek

export class ImageGuardError extends Error {
  constructor(message) {
    super(message);
    this.name = "ImageGuardError";
  }
}

function u16BE(b, o) {
  return (b[o] << 8) | b[o + 1];
}

function u16LE(b, o) {
  return b[o] | (b[o + 1] << 8);
}

function u24LE(b, o) {
  return b[o] | (b[o + 1] << 8) | (b[o + 2] << 16);
}

function u32BE(b, o) {
  return ((b[o] << 24) | (b[o + 1] << 16) | (b[o + 2] << 8) | b[o + 3]) >>> 0;
}

function u32LE(b, o) {
  return (b[o] | (b[o + 1] << 8) | (b[o + 2] << 16) | (b[o + 3] << 24)) >>> 0;
}

function ascii(b, o, len) {
  let s = "";
  for (let i = 0; i < len; i++) s += String.fromCharCode(b[o + i]);
  return s;
}

/**
 * Parse declared image dimensions from leading header bytes for PNG, JPEG, WebP, and GIF.
 * Returns { width, height, format } or null if unrecognized / incomplete.
 */
export function parseImageDimensions(input) {
  const b = input instanceof Uint8Array ? input : new Uint8Array(input);
  const len = b.length;

  // PNG: 8-byte signature + IHDR chunk (width at 16..19, height at 20..23)
  if (
    len >= 24 &&
    b[0] === 0x89 && b[1] === 0x50 && b[2] === 0x4e && b[3] === 0x47 &&
    b[4] === 0x0d && b[5] === 0x0a && b[6] === 0x1a && b[7] === 0x0a &&
    ascii(b, 12, 4) === "IHDR"
  ) {
    return { width: u32BE(b, 16), height: u32BE(b, 20), format: "png" };
  }

  // GIF: GIF87a or GIF89a (width at 6..7 LE, height at 8..9 LE)
  if (len >= 10) {
    const sig = ascii(b, 0, 6);
    if (sig === "GIF87a" || sig === "GIF89a") {
      return { width: u16LE(b, 6), height: u16LE(b, 8), format: "gif" };
    }
  }

  // WebP: RIFF....WEBP
  if (len >= 21 && ascii(b, 0, 4) === "RIFF" && ascii(b, 8, 4) === "WEBP") {
    const chunk = ascii(b, 12, 4);
    if (chunk === "VP8X" && len >= 30) {
      return {
        width: u24LE(b, 24) + 1,
        height: u24LE(b, 27) + 1,
        format: "webp",
      };
    }
    if (chunk === "VP8 " && len >= 30 && b[23] === 0x9d && b[24] === 0x01 && b[25] === 0x2a) {
      return {
        width: u16LE(b, 26) & 0x3fff,
        height: u16LE(b, 28) & 0x3fff,
        format: "webp",
      };
    }
    if (chunk === "VP8L" && len >= 25 && b[20] === 0x2f) {
      const bits = u32LE(b, 21);
      return {
        width: (bits & 0x3fff) + 1,
        height: ((bits >>> 14) & 0x3fff) + 1,
        format: "webp",
      };
    }
  }

  // JPEG: SOI (0xFF 0xD8), scan markers for SOF0..SOF3, SOF5..SOF7, SOF9..SOF11, SOF13..SOF15
  if (len >= 4 && b[0] === 0xff && b[1] === 0xd8) {
    let off = 2;
    while (off + 1 < len) {
      while (off < len && b[off] !== 0xff) off++;
      while (off < len && b[off] === 0xff) off++;
      if (off >= len) break;
      const marker = b[off++];

      // Standalone markers without length
      if (marker === 0x00 || marker === 0x01 || (marker >= 0xd0 && marker <= 0xd8)) continue;
      // EOI or SOS (image data starts after SOS)
      if (marker === 0xd9 || marker === 0xda) break;

      if (off + 1 >= len) break;
      const segLen = u16BE(b, off);
      if (segLen < 2) break;

      const isSOF =
        (marker >= 0xc0 && marker <= 0xc3) ||
        (marker >= 0xc5 && marker <= 0xc7) ||
        (marker >= 0xc9 && marker <= 0xcb) ||
        (marker >= 0xcd && marker <= 0xcf);
      if (isSOF) {
        if (off + 7 <= len && segLen >= 7) {
          return { width: u16BE(b, off + 5), height: u16BE(b, off + 3), format: "jpeg" };
        }
        break;
      }

      off += segLen;
    }
  }

  return null;
}

/**
 * Validate image dimensions against MAX_SOURCE_DIM and MAX_SOURCE_PIXELS.
 */
export function validateDimensions(width, height) {
  if (!Number.isFinite(width) || !Number.isFinite(height) || width <= 0 || height <= 0) {
    throw new ImageGuardError("Invalid image dimensions.");
  }
  const pixels = width * height;
  if (width > MAX_SOURCE_DIM || height > MAX_SOURCE_DIM) {
    throw new ImageGuardError(
      `Image dimensions (${width}×${height}) exceed the ${MAX_SOURCE_DIM} px per-side limit.`
    );
  }
  if (pixels > MAX_SOURCE_PIXELS) {
    const mp = (pixels / 1_000_000).toFixed(1);
    const maxMp = (MAX_SOURCE_PIXELS / 1_000_000).toFixed(0);
    throw new ImageGuardError(
      `Image resolution (${width}×${height}, ${mp} MP) exceeds the ${maxMp} MP limit.`
    );
  }
}

/**
 * Validate file size and header dimensions before calling createImageBitmap,
 * pass bounded resize options when parsed dimensions exceed maxWorkSide,
 * and verify decoded bitmap dimensions as defense-in-depth.
 */
export async function decodeBoundedImage(file, { maxWorkSide = MAX_WORK_SIDE } = {}) {
  if (!file) throw new ImageGuardError("No image file provided.");

  if (typeof file.size === "number") {
    if (file.size <= 0) {
      throw new ImageGuardError("Selected image file is empty.");
    }
    if (file.size > MAX_FILE_BYTES) {
      const mb = (file.size / (1024 * 1024)).toFixed(1);
      const maxMb = Math.round(MAX_FILE_BYTES / (1024 * 1024));
      throw new ImageGuardError(`Image file (${mb} MB) exceeds the ${maxMb} MB limit.`);
    }
  }

  let dims = null;
  try {
    const slice = typeof file.slice === "function" ? file.slice(0, HEADER_READ_BYTES) : file;
    if (typeof slice?.arrayBuffer === "function") {
      const buf = await slice.arrayBuffer();
      dims = parseImageDimensions(buf);
    }
  } catch {
    throw new ImageGuardError("Could not read image file.");
  }

  if (dims) {
    validateDimensions(dims.width, dims.height);
  }

  const opts = { imageOrientation: "from-image" };
  if (dims && Math.max(dims.width, dims.height) > maxWorkSide) {
    if (dims.width >= dims.height) {
      opts.resizeWidth = maxWorkSide;
    } else {
      opts.resizeHeight = maxWorkSide;
    }
    opts.resizeQuality = "high";
  }

  let bmp;
  try {
    bmp = await createImageBitmap(file, opts);
  } catch {
    throw new ImageGuardError("Could not decode image. The file may be corrupted or unsupported.");
  }

  try {
    validateDimensions(bmp?.width, bmp?.height);
  } catch (err) {
    if (typeof bmp?.close === "function") bmp.close();
    throw err;
  }

  return bmp;
}
