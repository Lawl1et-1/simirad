// SimiRad web demo: image preprocessing identical to the Python app.
//
// Python: PIL.Image.open(file).convert("RGB") -> letterbox (longest side 224 with Pillow's BICUBIC resampler,
// centred on black) -> /255 -> (x - mean) / std, all in float32. This module reproduces each step exactly:
// Pillow's two-pass 8-bit fixed-point bicubic resampler (src/libImaging/Resample.c), Python's round-half-to-even,
// floor division for the offsets, and float32 arithmetic for the normalization.

export const SIZE = 224;
const MEAN = [0.48145466, 0.4578275, 0.40821073].map(Math.fround);
const STD = [0.26862954, 0.26130258, 0.27577711].map(Math.fround);
const PRECISION_BITS = 22;                       // 32 - 8 - 2
const ONE_HALF = 1 << (PRECISION_BITS - 1);
const MAX_SUM = 2 ** (PRECISION_BITS + 8);

function bicubic(x) {                            // Pillow's bicubic_filter, a = -0.5, support 2
  const a = -0.5;
  if (x < 0) x = -x;
  if (x < 1) return ((a + 2) * x - (a + 3)) * x * x + 1;
  if (x < 2) return (((x - 5) * x + 8) * x - 4) * a;
  return 0;
}

// precompute_coeffs + normalize_coeffs_8bpc
function coefficients(inSize, outSize) {
  const scale = inSize / outSize;
  const filterscale = scale < 1 ? 1 : scale;
  const support = 2 * filterscale;
  const ksize = Math.ceil(support) * 2 + 1;
  const bounds = new Int32Array(outSize * 2);
  const kk = new Float64Array(outSize * ksize);
  for (let xx = 0; xx < outSize; xx++) {
    const center = (xx + 0.5) * scale;
    const ss = 1 / filterscale;
    let xmin = Math.trunc(center - support + 0.5);
    if (xmin < 0) xmin = 0;
    let xmax = Math.trunc(center + support + 0.5);
    if (xmax > inSize) xmax = inSize;
    xmax -= xmin;
    let ww = 0;
    for (let x = 0; x < xmax; x++) {
      const w = bicubic((x + xmin - center + 0.5) * ss);
      kk[xx * ksize + x] = w;
      ww += w;
    }
    for (let x = 0; x < xmax; x++) if (ww !== 0) kk[xx * ksize + x] /= ww;
    bounds[xx * 2] = xmin;
    bounds[xx * 2 + 1] = xmax;
  }
  const fixed = new Int32Array(kk.length);
  for (let i = 0; i < kk.length; i++) {
    const v = kk[i] * (1 << PRECISION_BITS);
    fixed[i] = kk[i] < 0 ? Math.trunc(-0.5 + v) : Math.trunc(0.5 + v);
  }
  return { ksize, bounds, k: fixed };
}

function clip8(ss) {
  if (ss >= MAX_SUM) return 255;
  if (ss <= 0) return 0;
  return Math.floor(ss / (1 << PRECISION_BITS));
}

// rgb: Uint8Array of w*h*3. Returns Uint8Array of outW*outH*3 (horizontal pass first, as Pillow does).
export function resizeBicubic(rgb, w, h, outW, outH) {
  if (outW === w && outH === h) return rgb.slice();
  let src = rgb, sw = w;
  if (outW !== w) {
    const { ksize, bounds, k } = coefficients(w, outW);
    const tmp = new Uint8Array(outW * h * 3);
    for (let y = 0; y < h; y++) {
      const row = y * w * 3;
      for (let xx = 0; xx < outW; xx++) {
        const xmin = bounds[xx * 2], xmax = bounds[xx * 2 + 1], off = xx * ksize;
        let s0 = ONE_HALF, s1 = ONE_HALF, s2 = ONE_HALF;
        for (let x = 0; x < xmax; x++) {
          const p = row + (x + xmin) * 3, c = k[off + x];
          s0 += src[p] * c; s1 += src[p + 1] * c; s2 += src[p + 2] * c;
        }
        const o = (y * outW + xx) * 3;
        tmp[o] = clip8(s0); tmp[o + 1] = clip8(s1); tmp[o + 2] = clip8(s2);
      }
    }
    src = tmp; sw = outW;
  }
  if (outH === h) return src;
  const { ksize, bounds, k } = coefficients(h, outH);
  const out = new Uint8Array(sw * outH * 3);
  for (let yy = 0; yy < outH; yy++) {
    const ymin = bounds[yy * 2], ymax = bounds[yy * 2 + 1], off = yy * ksize;
    for (let xx = 0; xx < sw; xx++) {
      let s0 = ONE_HALF, s1 = ONE_HALF, s2 = ONE_HALF;
      for (let y = 0; y < ymax; y++) {
        const p = ((y + ymin) * sw + xx) * 3, c = k[off + y];
        s0 += src[p] * c; s1 += src[p + 1] * c; s2 += src[p + 2] * c;
      }
      const o = (yy * sw + xx) * 3;
      out[o] = clip8(s0); out[o + 1] = clip8(s1); out[o + 2] = clip8(s2);
    }
  }
  return out;
}

export function pyRound(x) {                     // Python's round(): halves go to the even neighbour
  const f = Math.floor(x), d = x - f;
  if (d > 0.5) return f + 1;
  if (d < 0.5) return f;
  return f % 2 === 0 ? f : f + 1;
}

// Letterbox geometry, as data.letterbox / explain.Geometry
export function geometry(w, h, size = SIZE) {
  const scale = size / Math.max(w, h);
  const nw = Math.max(1, pyRound(w * scale)), nh = Math.max(1, pyRound(h * scale));
  return { size, nw, nh, ox: Math.floor((size - nw) / 2), oy: Math.floor((size - nh) / 2) };
}

// rgb (w x h) -> letterboxed square Uint8Array size*size*3
export function letterbox(rgb, w, h, size = SIZE) {
  const g = geometry(w, h, size);
  const small = resizeBicubic(rgb, w, h, g.nw, g.nh);
  const out = new Uint8Array(size * size * 3);       // black padding
  for (let y = 0; y < g.nh; y++) {
    out.set(small.subarray(y * g.nw * 3, (y + 1) * g.nw * 3), ((y + g.oy) * size + g.ox) * 3);
  }
  return out;
}

// letterboxed square -> Float32Array [3, size, size], CLIP normalization in float32
export function normalize(square, size = SIZE) {
  const n = size * size, out = new Float32Array(3 * n);
  for (let i = 0; i < n; i++) {
    for (let c = 0; c < 3; c++) {
      const v = Math.fround(Math.fround(square[i * 3 + c] / 255) - MEAN[c]);
      out[c * n + i] = Math.fround(v / STD[c]);
    }
  }
  return out;
}

export function pixels(rgb, w, h) {
  return normalize(letterbox(rgb, w, h));
}

// embed.rad_dino_tensor: the original image letterboxed to 518 px, one mean and std for every channel (RAD-DINO)
export const FINDINGS_SIZE = 518;
export function normalizeOne(square, size, mean, std) {
  const n = size * size, out = new Float32Array(3 * n), m = Math.fround(mean), sd = Math.fround(std);
  for (let i = 0; i < n; i++) {
    for (let c = 0; c < 3; c++) out[c * n + i] = Math.fround(Math.fround(Math.fround(square[i * 3 + c] / 255) - m) / sd);
  }
  return out;
}

export function findingsPixels(rgb, w, h, size = FINDINGS_SIZE, mean = 0.5307, std = 0.2583) {
  return normalizeOne(letterbox(rgb, w, h, size), size, mean, std);
}
