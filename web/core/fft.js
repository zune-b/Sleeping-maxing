// Minimal in-place radix-2 FFT. Size must be a power of two.
// Used per audio frame, so twiddles and bit-reversal tables are cached per size.

const cache = new Map();

function tables(n) {
  let t = cache.get(n);
  if (t) return t;
  const levels = Math.log2(n);
  if (!Number.isInteger(levels)) throw new Error(`FFT size ${n} is not a power of two`);
  const rev = new Uint32Array(n);
  for (let i = 0; i < n; i++) {
    let r = 0;
    for (let b = 0; b < levels; b++) r |= ((i >>> b) & 1) << (levels - 1 - b);
    rev[i] = r;
  }
  const cos = new Float64Array(n / 2);
  const sin = new Float64Array(n / 2);
  for (let i = 0; i < n / 2; i++) {
    cos[i] = Math.cos((2 * Math.PI * i) / n);
    sin[i] = Math.sin((2 * Math.PI * i) / n);
  }
  // Hann window, applied before the transform to limit spectral leakage.
  const hann = new Float64Array(n);
  for (let i = 0; i < n; i++) hann[i] = 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / (n - 1));
  t = { rev, cos, sin, hann };
  cache.set(n, t);
  return t;
}

/**
 * Power spectrum of a real frame (Hann windowed).
 * @param {Float32Array|Float64Array} frame length n (power of two)
 * @param {Float64Array} [out] length n/2 + 1
 * @returns {Float64Array} power per bin (|X|^2 / n)
 */
export function powerSpectrum(frame, out) {
  const n = frame.length;
  const { rev, cos, sin, hann } = tables(n);
  const re = new Float64Array(n);
  const im = new Float64Array(n);
  for (let i = 0; i < n; i++) re[rev[i]] = frame[i] * hann[i];

  for (let size = 2; size <= n; size <<= 1) {
    const half = size >>> 1;
    const step = n / size;
    for (let start = 0; start < n; start += size) {
      for (let j = 0; j < half; j++) {
        const k = j * step;
        const wr = cos[k];
        const wi = -sin[k];
        const a = start + j;
        const b = a + half;
        const tr = re[b] * wr - im[b] * wi;
        const ti = re[b] * wi + im[b] * wr;
        re[b] = re[a] - tr;
        im[b] = im[a] - ti;
        re[a] += tr;
        im[a] += ti;
      }
    }
  }

  const bins = n / 2 + 1;
  const p = out || new Float64Array(bins);
  for (let i = 0; i < bins; i++) p[i] = (re[i] * re[i] + im[i] * im[i]) / n;
  return p;
}
