// Population age distribution for a set of stars (web worker; mirrors popage/popage.py).
// Input per star: sparse 8-bit posterior histogram on linear-age bins (agehist.bin). The likelihood is posterior / prior,
// with prior = DECIMA's marginal age prior per bin. EM (with a light smoothing step) fits the population mixture weights.
// Messages out: {kind:'main', stack, w, iters} then {kind:'boot', k, w} for each bootstrap resample.

function em(st, ln, val, prior, B, cnt, iters = 500, tol = 1e-6, smooth = 0.25) {
  const n = st.length, acc = new Float64Array(B);
  let w = new Float64Array(B).fill(1 / B), it = 0, ntot = 0;
  for (let i = 0; i < n; i++) ntot += cnt ? cnt[i] : 1;
  for (; it < iters; it++) {
    acc.fill(0);
    for (let i = 0, o = 0; i < n; o += ln[i], i++) {
      const c = cnt ? cnt[i] : 1; if (!c) continue;
      const s0 = st[i]; let s = 0;
      for (let j = 0; j < ln[i]; j++) s += val[o + j] * w[s0 + j];
      if (!(s > 0)) continue;
      const f = c / s;
      for (let j = 0; j < ln[i]; j++) acc[s0 + j] += val[o + j] * w[s0 + j] * f;
    }
    const nw = new Float64Array(B); let t = 0;
    for (let b = 0; b < B; b++) {
      const l = acc[b > 0 ? b - 1 : 0], r = acc[b < B - 1 ? b + 1 : B - 1];
      nw[b] = (1 - 2 * smooth) * acc[b] + smooth * (l + r); t += nw[b];
    }
    let d = 0; for (let b = 0; b < B; b++) { nw[b] /= t; d = Math.max(d, Math.abs(nw[b] - w[b])); }
    w = nw; if (d < tol) break;
  }
  return { w, iters: it + 1 };
}

self.onmessage = (e) => {
  const { st, ln, val, prior, B, nboot } = e.data, n = st.length;
  // stacked posterior (each star normalised to unit mass) and per-star likelihood l = p / prior, normalised
  const stack = new Float64Array(B);
  for (let i = 0, o = 0; i < n; o += ln[i], i++) {
    let s = 0; for (let j = 0; j < ln[i]; j++) s += val[o + j];
    let t = 0;
    for (let j = 0; j < ln[i]; j++) { stack[st[i] + j] += val[o + j] / s / n; val[o + j] /= prior[st[i] + j]; t += val[o + j]; }
    for (let j = 0; j < ln[i]; j++) val[o + j] /= t;
  }
  const m = em(st, ln, val, prior, B, null);
  self.postMessage({ kind: 'main', stack, w: m.w, iters: m.iters });
  // bootstrap: multinomial resample counts (a seeded LCG so the band is reproducible)
  let seed = 12345; const rnd = () => (seed = (seed * 1664525 + 1013904223) >>> 0) / 4294967296;
  for (let k = 0; k < nboot; k++) {
    const cnt = new Uint16Array(n); for (let i = 0; i < n; i++) cnt[Math.floor(rnd() * n)]++;
    self.postMessage({ kind: 'boot', k, w: em(st, ln, val, prior, B, cnt).w });
  }
};
