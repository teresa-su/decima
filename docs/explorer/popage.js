// Population age panel: stacked posterior and deconvolved age distribution of the stars that pass the filters and
// selection. Data: <dataset>/agehist.{json,off,bin} (popage/pack_agehist.py); the fit runs in popage_worker.js.

const css = (n) => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
const P = { meta: null, off: null, bin: null, worker: null, res: null, boots: [], rows: 0, timer: null, base: null };
const AGE_UNIVERSE = 13.8;
window.__popage = P;  // for automated tests

// Loads the histograms of rows [0, n) only (the page loads a random-order prefix); a larger n fetches the rest.
// fetchRange(url, from, to) -> ArrayBuffer of bytes [from, to). Calls are serialised so a 'load more' cannot race.
export function popageLoad(base, n, fetchRange) {
  return (P.loading = (P.loading || Promise.resolve()).then(async () => {
    if (P.base !== base) {
      const r = await fetch(`${base}/agehist.json`); if (!r.ok) return false;
      P.meta = await r.json(); P.base = base; P.n = 0; P.off = new Uint32Array(1); P.bin = new Uint8Array(0);
    }
    if (n <= P.n) return true;
    const off = new Uint32Array(await fetchRange(`${base}/agehist.off`, 4 * P.n, 4 * (n + 1)));  // offsets P.n..n
    const bin = new Uint8Array(await fetchRange(`${base}/agehist.bin`, off[0], off[off.length - 1]));
    const O = new Uint32Array(n + 1); O.set(P.off.subarray(0, P.n)); O.set(off, P.n);
    const Bn = new Uint8Array(off[off.length - 1]); Bn.set(P.bin); Bn.set(bin, off[0]);
    P.off = O; P.bin = Bn; P.n = n; return true;
  }));
}

// rows: Uint32Array/Array of catalogue rows. Debounced; restarts the worker so the newest selection always wins.
export function popageUpdate(rows, onStatus) {
  clearTimeout(P.timer);
  P.timer = setTimeout(() => run(rows, onStatus), 150);
}

function run(rows, onStatus) {
  if (P.worker) P.worker.terminate();
  const n = rows.length, B = P.meta.prior.length;
  P.res = null; P.boots = []; P.rows = n; draw();
  if (!n) { onStatus('No stars selected'); return; }
  const st = new Uint8Array(n), ln = new Uint8Array(n); let tot = 0;
  for (let i = 0; i < n; i++) { const o = P.off[rows[i]]; st[i] = P.bin[o]; ln[i] = P.bin[o + 1]; tot += ln[i]; }
  const val = new Float32Array(tot);
  for (let i = 0, k = 0; i < n; i++) { const o = P.off[rows[i]] + 2; for (let j = 0; j < ln[i]; j++) val[k++] = P.bin[o + j]; }
  const nboot = n <= 30000 ? 20 : 0, t0 = performance.now();
  P.worker = new Worker(new URL('./popage_worker.js', import.meta.url));
  P.worker.onmessage = (e) => {
    const d = e.data;
    if (d.kind === 'main') { P.res = d; onStatus(`${n.toLocaleString()} stars${nboot ? ', bootstrapping…' : ', no bootstrap above 30,000 stars (statistical errors negligible)'}`); }
    else { P.boots.push(d.w); if (d.k === nboot - 1) onStatus(`${n.toLocaleString()} stars, ${nboot} bootstrap resamples`); }
    draw();
  };
  P.worker.postMessage({ st, ln, val, prior: Float64Array.from(P.meta.prior), B, nboot }, [st.buffer, ln.buffer, val.buffer]);
}

const quant = (w, edges, p) => { let c = 0; for (let b = 0; b < w.length; b++) { if (c + w[b] >= p) return edges[b] + (p - c) / w[b] * (edges[b + 1] - edges[b]); c += w[b]; } return edges[edges.length - 1]; };

function band(boots, B) {  // 16 / 84 % per bin
  const lo = new Float64Array(B), hi = new Float64Array(B);
  for (let b = 0; b < B; b++) { const v = boots.map(w => w[b]).sort((x, y) => x - y); lo[b] = v[Math.floor(0.16 * (v.length - 1))]; hi[b] = v[Math.ceil(0.84 * (v.length - 1))]; }
  return [lo, hi];
}

export function draw() {
  const cv = document.getElementById('popcv'); if (!cv || !P.meta) return;
  const show = (id) => document.getElementById(id).checked;
  const dpr = window.devicePixelRatio || 1, W = cv.clientWidth, H = cv.clientHeight;
  cv.width = W * dpr; cv.height = H * dpr;
  const g = cv.getContext('2d'); g.setTransform(dpr, 0, 0, dpr, 0, 0); g.clearRect(0, 0, W, H);
  const E = P.meta.edges, B = E.length - 1, dw = E[1] - E[0], L = 52, R = 12, T = 12, Bm = 40, w = W - L - R, h = H - T - Bm;
  const curves = [];
  if (P.res) {
    if (show('pop_dec')) curves.push(P.res.w);
    if (show('pop_stack')) curves.push(P.res.stack);
  }
  if (show('pop_prior')) curves.push(P.meta.prior);
  let ymax = 0; for (const c of curves) for (const v of c) ymax = Math.max(ymax, v / dw);
  if (P.boots.length > 1 && show('pop_dec')) for (const v of band(P.boots, B)[1]) ymax = Math.max(ymax, v / dw);
  ymax = ymax > 0 ? ymax * 1.08 : 1;
  const X = (a) => L + a / E[B] * w, Y = (p) => T + h - p / ymax * h;
  // axes
  g.strokeStyle = css('--line'); g.fillStyle = css('--faint'); g.font = `11px ${css('--font-mono')}`; g.lineWidth = 1;
  g.beginPath(); g.moveTo(L, T); g.lineTo(L, T + h); g.lineTo(L + w, T + h); g.stroke();
  g.textAlign = 'center'; for (let a = 0; a <= E[B] + 1e-9; a += 2) { g.fillText(a, X(a), T + h + 16); g.beginPath(); g.moveTo(X(a), T + h); g.lineTo(X(a), T + h + 3); g.stroke(); }
  const ystep = [0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1].find(s => ymax / s <= 6) || 1;
  g.textAlign = 'right'; for (let y = 0; y <= ymax; y += ystep) { g.fillText(+y.toFixed(2), L - 5, Y(y) + 3); g.beginPath(); g.moveTo(L - 3, Y(y)); g.lineTo(L, Y(y)); g.stroke(); }
  g.fillStyle = css('--muted'); g.font = `12px ${css('--font-sans')}`; g.textAlign = 'center'; g.fillText('age (Gyr)', L + w / 2, H - 4);
  g.save(); g.translate(12, T + h / 2); g.rotate(-Math.PI / 2); g.fillText('fraction of stars per Gyr', 0, 0); g.restore();
  g.setLineDash([2, 3]); g.strokeStyle = css('--muted'); g.beginPath(); g.moveTo(X(AGE_UNIVERSE), T); g.lineTo(X(AGE_UNIVERSE), T + h); g.stroke(); g.setLineDash([]);
  g.fillStyle = css('--muted'); g.textAlign = 'left'; g.font = `11px ${css('--font-mono')}`; const note = '13.8 Gyr, age of the Universe', left = X(AGE_UNIVERSE) + 8 + g.measureText(note).width > W;
  g.textAlign = left ? 'right' : 'left'; g.fillText(note, X(AGE_UNIVERSE) + (left ? -8 : 8), T + 10);
  const step = (c, colour, lw, dash = []) => {
    g.strokeStyle = colour; g.lineWidth = lw; g.setLineDash(dash); g.beginPath();
    for (let b = 0; b < B; b++) { const y = Y(c[b] / dw); if (b === 0) g.moveTo(X(E[0]), y); else g.lineTo(X(E[b]), y); g.lineTo(X(E[b + 1]), y); }
    g.stroke(); g.setLineDash([]);
  };
  if (P.res && show('pop_dec') && P.boots.length > 1) {
    const [lo, hi] = band(P.boots, B); g.fillStyle = css('--accent'); g.globalAlpha = 0.25; g.beginPath();
    for (let b = 0; b < B; b++) { g.lineTo(X(E[b]), Y(hi[b] / dw)); g.lineTo(X(E[b + 1]), Y(hi[b] / dw)); }
    for (let b = B - 1; b >= 0; b--) { g.lineTo(X(E[b + 1]), Y(lo[b] / dw)); g.lineTo(X(E[b]), Y(lo[b] / dw)); }
    g.fill(); g.globalAlpha = 1;
  }
  if (show('pop_prior')) step(P.meta.prior, css('--faint'), 1.5, [1.5, 2.5]);
  if (P.res && show('pop_stack')) step(P.res.stack, css('--muted'), 1.5, [5, 3]);
  if (P.res && show('pop_dec')) step(P.res.w, css('--ink'), 2);
  // summary
  const sm = document.getElementById('popsum');
  if (!P.res) { sm.textContent = P.rows ? 'Computing…' : ''; return; }
  const s = (c) => { const old = c.reduce((t, v, b) => t + ((E[b] + E[b + 1]) / 2 > AGE_UNIVERSE ? v : 0), 0);
    return `<td>${quant(c, E, 0.5).toFixed(1)}</td><td>${quant(c, E, 0.16).toFixed(1)}–${quant(c, E, 0.84).toFixed(1)}</td><td>${(100 * old).toFixed(0)} %</td>`; };
  sm.innerHTML = `<table><tr><th>Gyr</th><th>Median</th><th>16–84 %</th><th>Above 13.8</th></tr><tr><td>Deconvolved</td>${s(P.res.w)}</tr><tr><td>Stacked</td>${s(P.res.stack)}</tr></table>`;
}
