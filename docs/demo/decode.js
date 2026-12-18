// SimiRad web demo: decode an uploaded file to 8-bit RGB exactly as the Python app receives it.
//
// The Python app (Gradio, gr.Image(type="pil")) does PIL.Image.open -> ImageOps.exif_transpose when the EXIF
// orientation is not 1 -> .convert("RGB"). PNG files are decoded here, to keep Pillow's exact samples and mode
// conversions: 16-bit RGB(A) and grey+alpha keep the high byte, 16-bit greyscale is clipped at 255, 1/2/4-bit grey is
// scaled to 0..255, palettes are expanded, alpha is dropped (never composited), and colour profiles and gamma are
// ignored. Other formats (JPEG, WebP, BMP, GIF) go through the browser's own decoder without colour management;
// `python -m simirad.webtest parity` measures how close that is to Pillow (results/web_preprocess.md).

const PNG_SIGNATURE = [137, 80, 78, 71, 13, 10, 26, 10];
const CHANNELS = { 0: 1, 2: 3, 3: 1, 4: 2, 6: 4 };
const ADAM7 = [[0, 0, 8, 8], [4, 0, 8, 8], [0, 4, 4, 8], [2, 0, 4, 4], [0, 2, 2, 4], [1, 0, 2, 2], [0, 1, 1, 2]];

// blob -> { rgb: Uint8Array(w*h*3), width, height, decoder: "png" | "browser" }
export async function decodeImage(blob) {
  const head = new Uint8Array(await blob.slice(0, 8).arrayBuffer());
  if (PNG_SIGNATURE.every((v, i) => head[i] === v)) {
    try {
      return await decodePng(new Uint8Array(await blob.arrayBuffer()));
    } catch (err) {
      console.warn("PNG decoder failed, using the browser's:", err);
    }
  }
  return decodeWithBrowser(blob);
}

export async function decodePng(bytes) {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  let pos = 8, ihdr = null, palette = null, exif = null;
  const idat = [];
  while (pos + 12 <= bytes.length) {
    const len = view.getUint32(pos);
    const type = String.fromCharCode(bytes[pos + 4], bytes[pos + 5], bytes[pos + 6], bytes[pos + 7]);
    const data = bytes.subarray(pos + 8, pos + 8 + len);
    pos += 12 + len;
    if (type === "IHDR") {
      const d = new DataView(data.buffer, data.byteOffset, data.byteLength);
      ihdr = { w: d.getUint32(0), h: d.getUint32(4), depth: data[8], color: data[9], interlace: data[12] };
    } else if (type === "PLTE") palette = data;
    else if (type === "IDAT") idat.push(data);
    else if (type === "eXIf") exif = data;
    else if (type === "IEND") break;
  }
  if (!ihdr || !idat.length || !(ihdr.color in CHANNELS)) throw new Error("not a supported PNG");
  const { w, h, depth, color, interlace } = ihdr;
  const raw = await inflate(idat);
  const rgb = new Uint8Array(w * h * 3);
  const bits = CHANNELS[color] * depth;
  if (!interlace) {
    unpack(raw, 0, w, h, bits, (row, y) => rowToRgb(row, w, color, depth, palette, rgb, y * w, 1));
  } else {
    let off = 0;
    for (const [xs, ys, dx, dy] of ADAM7) {
      const pw = Math.ceil((w - xs) / dx), ph = Math.ceil((h - ys) / dy);
      if (pw <= 0 || ph <= 0) continue;
      off = unpack(raw, off, pw, ph, bits, (row, y) => rowToRgb(row, pw, color, depth, palette, rgb, (ys + y * dy) * w + xs, dx));
    }
  }
  const o = exif ? exifOrientation(exif) : 1;
  return { ...orient(rgb, w, h, o), decoder: "png" };
}

async function inflate(chunks) {
  const stream = new Blob(chunks).stream().pipeThrough(new DecompressionStream("deflate"));
  return new Uint8Array(await new Response(stream).arrayBuffer());
}

// Undo the PNG row filters of one (sub)image; calls emit(row, y) for each row, returns the offset after it.
function unpack(raw, off, w, h, bits, emit) {
  const stride = Math.ceil((w * bits) / 8), bpp = Math.max(1, bits >> 3);
  let prev = new Uint8Array(stride), cur = new Uint8Array(stride);
  for (let y = 0; y < h; y++) {
    const ft = raw[off++];
    if (off + stride > raw.length) throw new Error("PNG data is truncated");
    for (let x = 0; x < stride; x++) cur[x] = raw[off + x];
    off += stride;
    if (ft === 1) for (let x = bpp; x < stride; x++) cur[x] = (cur[x] + cur[x - bpp]) & 255;
    else if (ft === 2) for (let x = 0; x < stride; x++) cur[x] = (cur[x] + prev[x]) & 255;
    else if (ft === 3) {
      for (let x = 0; x < stride; x++) cur[x] = (cur[x] + (((x >= bpp ? cur[x - bpp] : 0) + prev[x]) >> 1)) & 255;
    } else if (ft === 4) {
      for (let x = 0; x < stride; x++) {
        const a = x >= bpp ? cur[x - bpp] : 0, b = prev[x], c = x >= bpp ? prev[x - bpp] : 0;
        const p = a + b - c, pa = Math.abs(p - a), pb = Math.abs(p - b), pc = Math.abs(p - c);
        cur[x] = (cur[x] + (pa <= pb && pa <= pc ? a : pb <= pc ? b : c)) & 255;
      }
    } else if (ft !== 0) throw new Error("bad PNG filter " + ft);
    emit(cur, y);
    [prev, cur] = [cur, prev];
  }
  return off;
}

// One row of samples -> RGB with Pillow's conversions; pixel i goes to out[(start + i * step) * 3].
function rowToRgb(row, w, color, depth, palette, out, start, step) {
  const ch = CHANNELS[color];
  const sample = depth === 8 ? (i) => row[i]
    : depth === 16 ? (i) => (row[2 * i] << 8) | row[2 * i + 1]
    : (i) => { const bit = i * depth; return (row[bit >> 3] >> (8 - depth - (bit & 7))) & ((1 << depth) - 1); };
  const hi = depth === 16 ? (v) => v >> 8 : (v) => v;
  for (let x = 0; x < w; x++) {
    const o = (start + x * step) * 3;
    let r, g, b;
    if (color === 0) {
      const v = sample(x);
      r = g = b = depth === 16 ? Math.min(v, 255) : depth === 8 ? v : v * (255 / ((1 << depth) - 1));
    } else if (color === 3) {
      const i = sample(x);
      if (palette && 3 * i + 2 < palette.length) { r = palette[3 * i]; g = palette[3 * i + 1]; b = palette[3 * i + 2]; }
      else r = g = b = i;                          // Pillow's palette is a grey ramp past the PLTE entries
    } else if (color === 4) {
      r = g = b = hi(sample(x * ch));
    } else {
      r = hi(sample(x * ch)); g = hi(sample(x * ch + 1)); b = hi(sample(x * ch + 2));
    }
    out[o] = r; out[o + 1] = g; out[o + 2] = b;
  }
}

// EXIF orientation tag (274) from a TIFF-structured EXIF block (a PNG eXIf chunk).
export function exifOrientation(tiff) {
  if (tiff.length < 8) return 1;
  const le = tiff[0] === 0x49;
  const v = new DataView(tiff.buffer, tiff.byteOffset, tiff.byteLength);
  const ifd = v.getUint32(4, le);
  if (ifd + 2 > tiff.length) return 1;
  const n = v.getUint16(ifd, le);
  for (let i = 0; i < n; i++) {
    const e = ifd + 2 + i * 12;
    if (e + 12 > tiff.length) break;
    if (v.getUint16(e, le) === 274) return v.getUint16(e + 8, le);
  }
  return 1;
}

// Pillow's ImageOps.exif_transpose: orientation 2..8 -> flip / rotate / transpose.
export function orient(rgb, w, h, o) {
  if (!(o >= 2 && o <= 8)) return { rgb, width: w, height: h };
  const swap = o >= 5, W = swap ? h : w, H = swap ? w : h;
  const src = {
    2: (x, y) => [w - 1 - x, y], 3: (x, y) => [w - 1 - x, h - 1 - y], 4: (x, y) => [x, h - 1 - y],
    5: (x, y) => [y, x], 6: (x, y) => [y, h - 1 - x], 7: (x, y) => [w - 1 - y, h - 1 - x], 8: (x, y) => [w - 1 - y, x],
  }[o];
  const out = new Uint8Array(W * H * 3);
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      const [sx, sy] = src(x, y), s = (sy * w + sx) * 3, d = (y * W + x) * 3;
      out[d] = rgb[s]; out[d + 1] = rgb[s + 1]; out[d + 2] = rgb[s + 2];
    }
  }
  return { rgb: out, width: W, height: H };
}

export async function decodeWithBrowser(blob) {
  const bmp = await createImageBitmap(blob, {
    colorSpaceConversion: "none", premultiplyAlpha: "none", imageOrientation: "from-image",
  });
  const w = bmp.width, h = bmp.height;
  const canvas = typeof OffscreenCanvas !== "undefined" ? new OffscreenCanvas(w, h)
    : Object.assign(document.createElement("canvas"), { width: w, height: h });
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  ctx.drawImage(bmp, 0, 0);
  bmp.close();
  const rgba = ctx.getImageData(0, 0, w, h).data;
  const rgb = new Uint8Array(w * h * 3);
  for (let i = 0, j = 0; i < rgba.length; i += 4, j += 3) {
    rgb[j] = rgba[i]; rgb[j + 1] = rgba[i + 1]; rgb[j + 2] = rgba[i + 2];
  }
  return { rgb, width: w, height: h, decoder: "browser" };
}
