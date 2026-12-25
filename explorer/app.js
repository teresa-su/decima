import { loadMeta, fetchRecord } from './decode.js';
import { drawCorner } from './corner.js';
import { popageLoad, popageUpdate, draw as popDraw } from './popage.js';
import { GridPotential, phaseSpace, integrate, orbitStats, rng } from './orbit.js';

// Datasets: <ROOT>/datasets.json lists them; each lives in <ROOT>/<path>/ (meta.json, records.bin, cat/). Pick with ?ds=<id>.
// ROOT is the public data bucket; on localhost (serve.py SITE_DIR PORT DATA_DIR) it is ./data.
const R2_URL = 'https://pub-eb7efb5c05c84a9c95305c31fdfce39f.r2.dev';
const ROOT = ['localhost', '127.0.0.1'].includes(location.hostname) ? 'data' : R2_URL;
const PARAMS = new URLSearchParams(location.search);
let BASE = ROOT;
// Rows are stored in random order (shuffle.py), so the first S.N rows of each column are a random subsample.
const LOAD_STEPS = [500000, 1000000, 2000000];
const { Deck, OrthographicView, OrbitView, ScatterplotLayer, PointCloudLayer, IconLayer } = deck;
const $ = (id) => document.getElementById(id);
const css = (n) => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
const setStatus = (s) => { $('status').textContent = s ? s[0].toUpperCase() + s.slice(1) : ''; };
const icon = (id) => `<svg class="ico" aria-hidden="true"><use href="#i-${id}"/></svg>`;
const minus = (s) => String(s).replace(/^-/, '−');   // a true minus sign in displayed numbers
const PAD = { l: 64, r: 16, t: 44, b: 44 };         // plot area inside a card; the same numbers as .view .deck in index.html

const VIRIDIS = ['#440154', '#482878', '#3e4989', '#31688e', '#26828e', '#1f9e89', '#35b779', '#6ece58', '#b5de2b', '#fde725'];
const hex = (h) => [1, 3, 5].map(i => parseInt(h.slice(i, i + 2), 16));
function lut(stops, n = 256) {
  const c = stops.map(hex), out = new Uint8Array(n * 3);
  for (let i = 0; i < n; i++) {
    const t = i / (n - 1) * (c.length - 1), a = Math.floor(t), b = Math.min(c.length - 1, a + 1), f = t - a;
    for (let k = 0; k < 3; k++) out[3 * i + k] = Math.round(c[a][k] * (1 - f) + c[b][k] * f);
  }
  return out;
}
const CMAP = lut(VIRIDIS);

// Catalogue columns (cat/<name>.f32). Unlisted columns (e.g. x_<extra>) appear under their own name.
const COL_LABELS = {
  age: 'age (Gyr, p50)', logage: 'log age (p50)', age_err: 'σ(age) (Gyr)', age_relerr: 'σ(age)/age', logage_err: 'σ(log age)',
  dist: 'distance (kpc, p50)', dist_relerr: 'σ(dist)/dist', A0: 'A0 (p50)', A0_err: 'σ(A0)',
  feh_init: '[Fe/H] initial (p50)', feh_init_err: 'σ([Fe/H] initial)', alpha_init_err: 'σ([α/Fe] initial)', eep: 'EEP (p50)',
  feh: '[Fe/H] input', alpha: '[α/Fe] input', teff: 'T_eff input', logg: 'log g input', ess_frac: 'ESS fraction',
  bp_rp: 'BP − RP', M_G: 'M_G', ra: 'RA', dec: 'Dec', l: 'l', b: 'b', x: 'X (kpc)', y: 'Y (kpc)', z: 'Z (kpc)',
  x_snr: 'S/N', x_ruwe: 'RUWE',
  R: 'R (kpc)', vR: 'v_R (km/s)', vphi: 'v_φ (km/s)', vz: 'v_z (km/s)', Lz: 'L_z (kpc km/s)', E: 'E (km²/s²)',
  R_err: 'σ(R)', vR_err: 'σ(v_R)', vphi_err: 'σ(v_φ)', vz_err: 'σ(v_z)', Lz_err: 'σ(L_z)', E_err: 'σ(E)',
  JR: 'J_R (kpc km/s)', Jz: 'J_z (kpc km/s)', JR_err: 'σ(J_R)', Jz_err: 'σ(J_z)',
  vtot: '|v| Galactocentric (km/s)', rv_scatter: 'RV visit scatter (km/s)',
  rv_src: 'RV source (1 APOGEE, 2 Gaia DR3, 3 Gaia DR4, 4 GALAH, 5 LAMOST)',
};
// Presets for the two configurable scatter panels: [x, y]
const PRESETS = {
  vphi_feh: ['feh', 'vphi', 'v_φ vs [Fe/H]'], vphi_age: ['age', 'vphi', 'v_φ vs age'], E_Lz: ['Lz', 'E', 'E vs L_z'],
  vR_vphi: ['vR', 'vphi', 'v_φ vs v_R'], alpha_feh: ['feh', 'alpha', '[α/Fe] vs [Fe/H]'], age_feh: ['feh', 'age', 'age vs [Fe/H]'],
  JR_Lz: ['Lz', 'JR', 'J_R vs L_z'], Jz_age: ['age', 'Jz', 'J_z vs age'],
};
const NOT_COLOUR = new Set(['failed', 'ra', 'dec', 'l', 'b', 'x', 'y', 'z']);
const label = (c) => COL_LABELS[c] || c.replace(/^x_/, '');
// Labels are written with v_φ, L_z, M_G: real subscripts in SVG and HTML, no underscore in menus (plain text only).
const SUBS = /(v|L|J|M|T)_(φ|eff|[A-Za-z])/g;
const plain = (s) => s.replace(SUBS, '$1$2').replace('A0', 'A₀');
const subHTML = (s) => s.replace(SUBS, '$1<sub>$2</sub>').replace('A0', 'A₀');
const subSVG = (s) => s.replace(SUBS, '$1<tspan dy="3" font-size="9">$2</tspan><tspan dy="-3">\u200b</tspan>').replace('A0', 'A₀');
const NEEDED = ['l', 'b', 'teff', 'logg', 'bp_rp', 'M_G', 'x', 'y', 'z', 'failed', 'ess_frac', 'age'];

// S.N: rows loaded (the first S.N of S.Ntot); plots, filters, lassos and the CSV use only these.
const S = { meta: null, N: 0, Ntot: 0, col: {}, keep: null, views: [], sel: null, top: null, lassos: {}, selMask: null, filters: [] };

async function fetchRange(url, from, to) {  // bytes [from, to) of a file
  const r = await fetch(url, { headers: { Range: `bytes=${from}-${to - 1}` } });
  if (r.status === 200) return (await r.arrayBuffer()).slice(from, to);  // server ignored the Range header
  if (r.status !== 206) throw new Error(`${url.split('/').pop()}: HTTP ${r.status}`);
  return r.arrayBuffer();
}
async function loadCol(name) {
  if (S.col[name]) return S.col[name];
  return (S.col[name] = new Float32Array(await fetchRange(`${BASE}/cat/${name}.f32`, 0, 4 * S.N)));
}
async function loadMore() {  // extend every loaded column to the next step
  const n0 = S.N, n1 = Math.min(S.Ntot, LOAD_STEPS.find(n => n > n0) || S.Ntot);
  setStatus(`loading ${n1.toLocaleString()} stars…`); $('more').disabled = true;
  const cols = await Promise.all(Object.keys(S.col).map(async c => {
    const a = new Float32Array(n1); a.set(S.col[c].subarray(0, n0));
    a.set(new Float32Array(await fetchRange(`${BASE}/cat/${c}.f32`, 4 * n0, 4 * n1)), n0); return [c, a];
  }));
  for (const [c, a] of cols) S.col[c] = a;
  S.N = n1; moreButton();
  if (Object.keys(S.lassos).length) await computeSelection(); else await update();
}
function moreButton() {
  const b = $('more'), n1 = Math.min(S.Ntot, LOAD_STEPS.find(n => n > S.N) || S.Ntot);
  b.hidden = S.N >= S.Ntot; b.disabled = false; b.textContent = `Load ${n1.toLocaleString()} stars`;
}

function pctRange(a, lo = 0.02, hi = 0.98, idx = null) {
  const v = []; const src = idx || a;
  for (let i = 0; i < src.length; i += Math.max(1, Math.floor(src.length / 50000))) {
    const x = idx ? a[idx[i]] : a[i]; if (Number.isFinite(x)) v.push(x);
  }
  if (!v.length) return [0, 1];  // no finite values (e.g. no star passes): keep legend and axes defined
  v.sort((p, q) => p - q);
  return [v[Math.floor(lo * (v.length - 1))], v[Math.floor(hi * (v.length - 1))]];
}

// ---------- configurable panels ----------
const presetOk = (key) => PRESETS[key] && S.meta.cat.includes(PRESETS[key][0]) && S.meta.cat.includes(PRESETS[key][1]);
function presetAxes(key) { return presetOk(key) ? PRESETS[key].slice(0, 2) : ['feh', 'alpha']; }
function axisRange(c) {  // robust range, padded; magnitudes and log g run downwards
  const [a, b] = pctRange(S.col[c], 0.005, 0.995), pad = 0.05 * (b - a || 1);
  return ['M_G', 'logg'].includes(c) ? [b + pad, a - pad] : c === 'teff' ? [b + pad, a - pad] : [a - pad, b + pad];
}
function applyAxes(v, x, y) { v.x = x; v.y = y; v.xl = label(x); v.yl = label(y); v.xr = axisRange(x); v.yr = axisRange(y); }
async function setAxes(v, x, y) {
  await Promise.all([loadCol(x), loadCol(y)]);
  applyAxes(v, x, y);
  const had = !!S.lassos[v.id]; delete S.lassos[v.id];
  viewPositions(v);
  v.vs = { ...v.initial }; v.deck.setProps({ initialViewState: { ...v.initial } });
  drawAxes(v, v.vs);
  if (had) await computeSelection(); else { render(); writeURL(); }
}
function customControls(v) {
  const box = document.createElement('div'); box.className = 'vctl';
  const pre = document.createElement('select');
  for (const [k, p] of Object.entries(PRESETS)) {
    const o = document.createElement('option'); o.value = k; o.textContent = plain(p[2]);
    o.disabled = !presetOk(k); pre.appendChild(o);
  }
  const oc = document.createElement('option'); oc.value = 'custom'; oc.textContent = 'Choose axes…'; pre.appendChild(oc);
  pre.value = v.presetKey;
  const mk = (cur) => { const s = document.createElement('select'); s.hidden = true;
    for (const c of S.meta.cat) { if (c === 'failed') continue; const o = document.createElement('option'); o.value = c; o.textContent = plain(label(c)); s.appendChild(o); }
    s.value = cur; return s; };
  const sx = mk(v.x), sy = mk(v.y), vs = document.createElement('span'); vs.textContent = 'vs';
  sx.hidden = sy.hidden = vs.hidden = v.presetKey !== 'custom';
  pre.onchange = () => {
    const cust = pre.value === 'custom'; sx.hidden = sy.hidden = vs.hidden = !cust; v.presetKey = pre.value;
    if (!cust) { const [x, y] = presetAxes(pre.value); sx.value = x; sy.value = y; setAxes(v, x, y); } else writeURL();
  };
  sx.onchange = sy.onchange = () => setAxes(v, sx.value, sy.value);
  box.append(pre, sx, vs, sy);  // custom: "x vs y"
  v.el.appendChild(box);
}

// ---------- views ----------
// Marker of the selected star: the four-point star of the DECIMA logo (yellow, outlined in black for light backgrounds).
const STAR_SVG = '<svg xmlns="http://www.w3.org/2000/svg" width="64" height="64" viewBox="0 0 64 64"><path d="M32 3 L39.5 24.5 L61 32 L39.5 39.5 L32 61 L24.5 39.5 L3 32 L24.5 24.5 Z" fill="#ffd23f" stroke="#1d1d1f" stroke-width="3" stroke-linejoin="round"/></svg>';
const STAR_ICON = { url: 'data:image/svg+xml;charset=utf-8,' + encodeURIComponent(STAR_SVG), width: 64, height: 64, anchorY: 32 };
function starPath(g, x, y, R) {  // the same star on a 2-D canvas
  const r = R * 0.33; g.beginPath();
  for (let k = 0; k < 8; k++) { const a = k * Math.PI / 4 - Math.PI / 2, q = k % 2 ? r : R; g.lineTo(x + q * Math.cos(a), y + q * Math.sin(a)); }
  g.closePath(); g.fillStyle = '#ffd23f'; g.fill(); g.lineWidth = 1.4; g.lineJoin = 'round'; g.strokeStyle = '#1d1d1f'; g.stroke();
}
const VIEW_DEFS = [
  { id: 'v-kiel', x: 'teff', y: 'logg', xr: [7200, 3200], yr: [5.2, -0.3], xl: 'T_eff (K)', yl: 'log g' },
  { id: 'v-cmd', x: 'bp_rp', y: 'M_G', xr: null, yr: null, xl: 'BP − RP (not dereddened)', yl: 'M_G (DECIMA distance)', flipY: true },
  { id: 'v-sky', x: 'l', y: 'b', xr: [180, -180], yr: [-90, 90], xl: 'l (deg)', yl: 'b (deg)' },
  { id: 'v-3d', three: true },
  { id: 'v-c1', custom: true, preset: 'vphi_feh', fallback: 'alpha_feh' },  // fallback: datasets without kinematics
  { id: 'v-c2', custom: true, preset: 'E_Lz', fallback: 'age_feh' },
];

function niceTicks(lo, hi, n) {
  const a = Math.min(lo, hi), b = Math.max(lo, hi), span = b - a; if (!(span > 0)) return [];
  const raw = span / n, mag = Math.pow(10, Math.floor(Math.log10(raw)));
  const step = [1, 2, 2.5, 5, 10].map(m => m * mag).find(s => span / s <= n) || 10 * mag;
  const d = Math.max(0, 1 - Math.floor(Math.log10(step)));  // integer multiples of step, rounded: no float noise (e.g. -1e-17)
  const out = []; for (let k = Math.ceil(a / step - 1e-9); k * step <= b + 1e-9 * span; k++) out.push(+(k * step).toFixed(d) || 0);
  return out;
}

function drawAxes(v, vs) {
  const el = v.el, W = el.clientWidth, H = el.clientHeight;
  const L = PAD.l, R = W - PAD.r, T = PAD.t, B = H - PAD.b, w = R - L, h = B - T;
  const [zx, zy] = Array.isArray(vs.zoom) ? vs.zoom : [vs.zoom, vs.zoom];
  const sx = 2 ** zx, sy = 2 ** zy, [tx, ty] = vs.target;
  const u0 = tx - w / 2 / sx, u1 = tx + w / 2 / sx, w0 = ty - h / 2 / sy, w1 = ty + h / 2 / sy;
  const [xa, xb] = v.xr, [ya, yb] = v.yr;
  const X = (d) => L + ((d - xa) / (xb - xa) - u0) / (u1 - u0) * w;
  const Y = (d) => B - ((d - ya) / (yb - ya) - w0) / (w1 - w0) * h;
  let s = `<path class="frame" d="M${L - 0.5} ${T}V${B + 0.5}H${R}"/>`;
  const tf = (t) => minus(Math.abs(t) >= 1e4 ? `${+(t / 1e3).toPrecision(4)}k` : t);  // keep wide labels (E, L_z) short
  for (const t of niceTicks(xa + u0 * (xb - xa), xa + u1 * (xb - xa), Math.max(3, Math.floor(w / 70)))) {
    const x = X(t); s += `<line x1="${x}" x2="${x}" y1="${B}" y2="${B + 4}"/><text x="${x}" y="${B + 16}" text-anchor="middle">${tf(t)}</text>`;
  }
  for (const t of niceTicks(ya + w0 * (yb - ya), ya + w1 * (yb - ya), Math.max(3, Math.floor(h / 50)))) {
    const y = Y(t); s += `<line x1="${L - 4}" x2="${L}" y1="${y}" y2="${y}"/><text x="${L - 8}" y="${y + 4}" text-anchor="end">${tf(t)}</text>`;
  }
  const poly = S.lassos[v.id];
  if (poly) s += `<path class="lasso" d="M${poly.map(([u, w2]) => `${L + (u - u0) / (u1 - u0) * w},${B - (w2 - w0) / (w1 - w0) * h}`).join('L')}Z"/>`;
  if (v.drawing && v.drawing.length > 1) s += `<path class="lasso" d="M${v.drawing.map(p => p.join(',')).join('L')}"/>`;
  s += `<text class="lab" x="${(L + R) / 2}" y="${H - 10}" text-anchor="middle">${subSVG(v.xl)}</text>`;
  s += `<text class="lab" transform="translate(16 ${(T + B) / 2}) rotate(-90)" text-anchor="middle">${subSVG(v.yl)}</text>`;
  v.svg.innerHTML = s;
}

function buildView(def) {
  const el = $(def.id);
  const div = document.createElement('div'); div.className = 'deck'; el.appendChild(div);
  const v = { ...def, el, div };
  if (def.custom) { v.presetKey = def.preset; applyAxes(v, ...(def.axes || presetAxes(def.preset))); }
  if (!def.three) {
    v.svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg'); v.svg.setAttribute('class', 'axes'); el.appendChild(v.svg);
    if (!v.xr) v.xr = pctRange(S.col[def.x], 0.002, 0.998);
    if (!v.yr) { const r = pctRange(S.col[def.y], 0.002, 0.998); v.yr = def.flipY ? [r[1], r[0]] : r; }
  }
  v.initial = initialView(v);
  v.deck = new Deck({
    parent: div,
    views: def.three ? new OrbitView({ orbitAxis: 'Z', fovy: 30 }) : new OrthographicView({ flipY: false }),
    initialViewState: v.initial,
    controller: def.three ? true : { zoomAxis: 'all', doubleClickZoom: false },
    pickingRadius: 4,
    onViewStateChange: ({ viewState }) => { v.vs = viewState; if (!def.three) drawAxes(v, viewState); return viewState; },
    getCursor: ({ isHovering, isDragging }) => isDragging ? 'grabbing' : isHovering ? 'pointer' : 'crosshair',
    layers: [],
  });
  // our own click detection (deck's tap gesture is timing-based and misses clicks on slow devices)
  let down = null;
  div.addEventListener('pointerdown', (e) => { down = [e.clientX, e.clientY]; });
  div.addEventListener('pointerup', (e) => {
    if (!down || S.lassoMode) return;
    const moved = Math.hypot(e.clientX - down[0], e.clientY - down[1]); down = null;
    if (moved > 5) return;  // a drag (pan / rotate), not a click
    const r = div.getBoundingClientRect();
    const info = v.deck.pickObject({ x: e.clientX - r.left, y: e.clientY - r.top, radius: 4, layerIds: ['pts'] });
    if (info && info.index >= 0) selectRow(v.rows[info.index]);
  });
  v.vs = v.initial;
  v.grow = document.createElement('button'); v.grow.className = 'grow'; v.grow.innerHTML = icon('grow'); v.grow.title = 'Enlarge this plot'; v.grow.setAttribute('aria-label', 'Enlarge this plot');
  v.grow.onclick = () => enlarge(v); el.appendChild(v.grow);
  if (!def.three) { drawAxes(v, v.initial); setupLasso(v); }
  if (def.custom) customControls(v);
  return v;
}

function initialView(v) {
  const W = v.div.clientWidth, H = v.div.clientHeight;
  return v.three
    ? { target: [-4, 0, 0], zoom: Math.log2(Math.min(W, H) / 20), rotationOrbit: -30, rotationX: 25, minZoom: 0, maxZoom: 12 }
    : { target: [0.5, 0.5, 0], zoom: [Math.log2(W), Math.log2(H)] };
}
function fitView(v) {  // after a size change: show the whole plot again (lassos are stored in plot units, so they stay)
  v.initial = initialView(v); v.vs = { ...v.initial }; v.deck.setProps({ initialViewState: { ...v.initial } });
  if (!v.three) drawAxes(v, v.vs);
}
function enlarge(v) {  // one plot at full size, or back to all six
  const on = S.big !== v.id; S.big = on ? v.id : null;
  document.querySelector('.views').classList.toggle('one', on);
  for (const w of S.views) { w.el.classList.toggle('big', on && w === v); const big = on && w === v; w.grow.innerHTML = big ? 'Show all plots' : icon('grow'); w.grow.title = big ? '' : 'Enlarge this plot'; w.grow.setAttribute('aria-label', big ? 'Show all plots' : 'Enlarge this plot'); }
  requestAnimationFrame(() => { for (const w of S.views) if (!on || w === v) fitView(w); });
}

function viewPositions(v) {
  const M = S.selMask;
  const keep = M ? Uint32Array.from([...S.keep].sort((a, b) => M[a] - M[b])) : S.keep, n = keep.length;
  const rows = new Uint32Array(n);
  const dim = v.three ? 3 : 2, pos = new Float32Array(n * dim);
  let m = 0;
  if (v.three) {
    const X = S.col.x, Y = S.col.y, Z = S.col.z;
    for (let i = 0; i < n; i++) { const r = keep[i]; if (!(Number.isFinite(X[r]) && Number.isFinite(Y[r]) && Number.isFinite(Z[r]))) continue; pos[3 * m] = X[r]; pos[3 * m + 1] = Y[r]; pos[3 * m + 2] = Z[r]; rows[m++] = r; }
  } else {
    const A = S.col[v.x], B = S.col[v.y], [xa, xb] = v.xr, [ya, yb] = v.yr;
    for (let i = 0; i < n; i++) { const r = keep[i], a = A[r], b = B[r]; if (!(Number.isFinite(a) && Number.isFinite(b))) continue; pos[2 * m] = (a - xa) / (xb - xa); pos[2 * m + 1] = (b - ya) / (yb - ya); rows[m++] = r; }
  }
  v.rows = rows.subarray(0, m); v.pos = pos.subarray(0, m * dim); v.dim = dim;
}

function colours(rows, name, rng) {
  const c = S.col[name], out = new Uint8Array(rows.length * 4), [a, b] = rng, M = S.selMask;
  for (let i = 0; i < rows.length; i++) {
    if (M && !M[rows[i]]) { out[4 * i] = 160; out[4 * i + 1] = 160; out[4 * i + 2] = 160; out[4 * i + 3] = 40; continue; }
    const x = c[rows[i]]; let k = Math.round((x - a) / (b - a) * 255);
    if (!Number.isFinite(k)) { out[4 * i] = 150; out[4 * i + 1] = 150; out[4 * i + 2] = 150; out[4 * i + 3] = 90; continue; }
    k = Math.max(0, Math.min(255, k));
    out[4 * i] = CMAP[3 * k]; out[4 * i + 1] = CMAP[3 * k + 1]; out[4 * i + 2] = CMAP[3 * k + 2]; out[4 * i + 3] = 170;
  }
  return out;
}

function render() {
  const name = $('colorby').value, rng = S.crange;
  for (const v of S.views) {
    const data = { length: v.rows.length, attributes: {
      getPosition: { value: v.pos, size: v.dim }, getFillColor: { value: colours(v.rows, name, rng), size: 4 },
      getColor: { value: colours(v.rows, name, rng), size: 4 } } };
    const layers = [v.three
      ? new PointCloudLayer({ id: 'pts', data, pointSize: 1.6, sizeUnits: 'pixels', pickable: true, material: false })
      : new ScatterplotLayer({ id: 'pts', data, radiusUnits: 'pixels', getRadius: 1.1, pickable: true, stroked: false })];
    if (v.three) layers.push(new ScatterplotLayer({ id: 'ref', data: [{ p: [0, 0, 0] }, { p: [-8.2, 0, 0.0208] }], getPosition: d => d.p, radiusUnits: 'pixels', getRadius: 4, stroked: true, filled: false, lineWidthUnits: 'pixels', getLineWidth: 1.5, getLineColor: hex(css('--muted') || '#888888') }));
    if (S.sel != null) {
      const r = S.sel; let p = null;
      if (v.three) { if (Number.isFinite(S.col.x[r])) p = [S.col.x[r], S.col.y[r], S.col.z[r]]; }
      else { const a = S.col[v.x][r], b = S.col[v.y][r]; if (Number.isFinite(a) && Number.isFinite(b)) p = [(a - v.xr[0]) / (v.xr[1] - v.xr[0]), (b - v.yr[0]) / (v.yr[1] - v.yr[0]), 0]; }
      if (p) layers.push(new IconLayer({ id: 'sel', data: [p], getPosition: d => d, getIcon: () => STAR_ICON, sizeUnits: 'pixels', getSize: 26, updateTriggers: { getPosition: r } }));
    }
    v.deck.setProps({ layers });
  }
  const [a, b] = rng, dec = Math.max(0, Math.min(4, 2 - Math.floor(Math.log10(b - a || 1))));  // the same decimals at both ends
  $('lmin').textContent = minus(a.toFixed(dec)); $('lmax').textContent = minus(b.toFixed(dec));
}

async function recolour() {
  const name = $('colorby').value; setStatus(`loading ${name}…`);
  await loadCol(name);
  const idx = S.selMask ? S.keep.filter(r => S.selMask[r]) : S.keep;
  S.crange = pctRange(S.col[name], 0.02, 0.98, idx.length ? idx : S.keep);
  render(); showCounts(); writeURL();
}

function showCounts() {
  const nsel = S.selMask ? S.keep.reduce((n, r) => n + S.selMask[r], 0) : null;
  const of = S.N < S.Ntot ? `${S.N.toLocaleString()} loaded, a random subsample of ${S.Ntot.toLocaleString()}` : `${S.N.toLocaleString()} loaded`;
  $('count').textContent = (nsel != null ? nsel : S.keep.length).toLocaleString();
  $('countof').textContent = nsel != null ? `stars in the lasso, ${S.keep.length.toLocaleString()} pass the filters, of ${of}`
    : `stars pass the filters, of ${of}`;
  setStatus('');
  $('selbar').hidden = nsel == null;
}

async function refilter() {
  const hide = $('hidefail').checked, F = S.col.failed;
  const fs = S.filters.filter(f => Number.isFinite(f.lo) || Number.isFinite(f.hi));
  await Promise.all(fs.map(f => loadCol(f.col)));
  const cols = fs.map(f => [S.col[f.col], Number.isFinite(f.lo) ? f.lo : -Infinity, Number.isFinite(f.hi) ? f.hi : Infinity]);
  const k = new Uint32Array(S.N); let m = 0;
  const stride = Math.max(1, parseInt(PARAMS.get('stride')) || 1);
  outer: for (let i = 0; i < S.N; i += stride) {
    if (hide && F[i] > 0) continue;
    for (const [c, lo, hi] of cols) { const x = c[i]; if (!(x >= lo && x <= hi)) continue outer; }  // NaN fails a filter
    k[m++] = i;
  }
  S.keep = k.subarray(0, m);
  if (S.selMask && $('hideunsel').checked) S.keep = S.keep.filter(r => S.selMask[r]);
  for (const v of S.views) viewPositions(v);
}
async function update() { await refilter(); await recolour(); writeURL(); popRefresh(); }

// ---------- population age panel ----------
function popRows() { return S.selMask ? S.keep.filter(r => S.selMask[r]) : S.keep; }
async function popRefresh() {
  if (!S.popOn) return;
  if (!(await popageLoad(BASE, S.N, fetchRange))) { $('popstatus').textContent = 'No age histograms for this dataset'; return; }
  popageUpdate(popRows(), (t) => { $('popstatus').textContent = t; });
}
async function togglePop(on) {
  S.popOn = on; $('popage').hidden = !on; $('popbtn').classList.toggle('on', on); writeURL();
  $('popbtn').setAttribute('aria-pressed', String(on));
  if (on) { $('popage').scrollIntoView({ behavior: 'smooth', block: 'start' }); $('popstatus').textContent = 'Loading per-star age histograms…'; await popRefresh(); }
}

// ---------- filters ----------
function filterRow(f) {
  const row = document.createElement('span'); row.className = 'filter';
  const sel = document.createElement('select');
  for (const c of S.meta.cat) { if (c === 'failed') continue; const o = document.createElement('option'); o.value = c; o.textContent = plain(label(c)); sel.appendChild(o); }
  sel.value = f.col;
  const lo = document.createElement('input'), hi = document.createElement('input');
  for (const [inp, k, ph] of [[lo, 'lo', 'min'], [hi, 'hi', 'max']]) {
    inp.type = 'number'; inp.step = 'any'; inp.placeholder = ph; inp.value = Number.isFinite(f[k]) ? f[k] : '';
    inp.onchange = () => { f[k] = inp.value === '' ? NaN : parseFloat(inp.value); update(); };
  }
  const hint = document.createElement('span'); hint.className = 'hint';
  const showRange = async () => { await loadCol(f.col); const [a, b] = pctRange(S.col[f.col], 0.01, 0.99); hint.textContent = `1–99 %: ${minus(+a.toPrecision(3))} to ${minus(+b.toPrecision(3))}`; };
  sel.onchange = () => { f.col = sel.value; showRange(); update(); };
  const x = document.createElement('button'); x.innerHTML = icon('x'); x.title = 'Remove filter'; x.setAttribute('aria-label', 'Remove filter');
  x.onclick = () => { S.filters = S.filters.filter(g => g !== f); row.remove(); update(); };
  row.append(sel, '≥', lo, '≤', hi, hint, x);
  showRange();
  return row;
}
function addFilter(col, lo = NaN, hi = NaN) {
  const f = { col, lo, hi }; S.filters.push(f); $('filters').insertBefore(filterRow(f), $('addfilter')); return f;
}

// ---------- lasso selection (2-D views) ----------
function toNorm(v, px, py) {  // view-element pixel -> normalised plot coordinates
  const W = v.el.clientWidth, H = v.el.clientHeight, L = PAD.l, T = PAD.t, w = W - PAD.r - L, h = H - PAD.b - T;
  const [zx, zy] = Array.isArray(v.vs.zoom) ? v.vs.zoom : [v.vs.zoom, v.vs.zoom], [tx, ty] = v.vs.target;
  return [tx + (px - L - w / 2) / 2 ** zx, ty - (py - T - h / 2) / 2 ** zy];
}
function setupLasso(v) {
  const svg = v.svg;
  const pt = (e) => { const r = v.el.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top]; };
  svg.addEventListener('pointerdown', (e) => { if (!S.lassoMode) return; svg.setPointerCapture(e.pointerId); v.drawing = [pt(e)]; });
  svg.addEventListener('pointermove', (e) => { if (!v.drawing) return; v.drawing.push(pt(e)); drawAxes(v, v.vs); });
  svg.addEventListener('pointerup', () => {
    if (!v.drawing) return;
    const d = v.drawing; v.drawing = null;
    if (d.length > 4) { const step = Math.max(1, Math.floor(d.length / 80)); S.lassos[v.id] = d.filter((_, i) => i % step === 0).map(p => toNorm(v, ...p)); }
    drawAxes(v, v.vs); computeSelection();
  });
}
function inPoly(x, y, P) {
  let c = false;
  for (let i = 0, j = P.length - 1; i < P.length; j = i++) {
    const [xi, yi] = P[i], [xj, yj] = P[j];
    if ((yi > y) !== (yj > y) && x < (xj - xi) * (y - yi) / (yj - yi) + xi) c = !c;
  }
  return c;
}
async function computeSelection() {
  const ids = Object.keys(S.lassos);
  if (!ids.length) { S.selMask = null; await update(); return; }
  const M = new Uint8Array(S.N).fill(1);
  for (const id of ids) {
    const v = S.views.find(w => w.id === id), P = S.lassos[id], A = S.col[v.x], B = S.col[v.y];
    const [xa, xb] = v.xr, [ya, yb] = v.yr;
    let u0 = Infinity, u1 = -Infinity, w0 = Infinity, w1 = -Infinity;
    for (const [u, w] of P) { u0 = Math.min(u0, u); u1 = Math.max(u1, u); w0 = Math.min(w0, w); w1 = Math.max(w1, w); }
    for (let r = 0; r < S.N; r++) {
      if (!M[r]) continue;
      const u = (A[r] - xa) / (xb - xa), w = (B[r] - ya) / (yb - ya);
      M[r] = (u >= u0 && u <= u1 && w >= w0 && w <= w1 && inPoly(u, w, P)) ? 1 : 0;
    }
  }
  S.selMask = M; await update();
}
function clearSelection() { S.lassos = {}; for (const v of S.views) if (!v.three) drawAxes(v, v.vs); computeSelection(); }

async function rowSourceIds() {
  if (!S.rowSid || S.rowSid.length !== S.N) S.rowSid = new BigInt64Array(await fetchRange(`${BASE}/cat/source_id.i64`, 0, 8 * S.N));
  return S.rowSid;
}
// ---------- downloads ----------
// table: display columns of the loaded rows (no requests per star). summary / samples: the DECIMA record of each star
// from records.bin, one Range request per star, so at most MAX_RECORDS stars.
const MAX_RECORDS = 5000;
const num = (x) => Number.isFinite(x) ? String(+x.toPrecision(7)) : '';  // float32 -> short text
const selectedRows = () => S.keep.filter(r => !S.selMask || S.selMask[r]);
const selNote = (n, of) => `${n.toLocaleString()}${of > n ? ` (random subsample) of ${of.toLocaleString()}` : ''} stars that pass the filters and selection, ` +
  `among ${S.N.toLocaleString()} loaded of ${S.Ntot.toLocaleString()}`;
function save(blob, name) {
  const a = document.createElement('a'); a.href = URL.createObjectURL(blob); a.download = name; a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 10000);
}
async function downloadSelection() {
  const rows = selectedRows();
  const cols = S.meta.cat.filter(c => c !== 'failed');
  await Promise.all(cols.map(loadCol)); const sid = await rowSourceIds();
  const out = [`# DECIMA medians and errors, ${S.meta.name}, ${selNote(rows.length, rows.length)}`, ['source_id', ...cols].join(',')];
  for (const r of rows) out.push([sid[r].toString(), ...cols.map(c => Number.isFinite(S.col[c][r]) ? S.col[c][r].toPrecision(6) : '')].join(','));
  save(new Blob([out.join('\n')], { type: 'text/csv' }), `decima_${S.meta.id}_selection.csv`);
}
async function fetchRecords(rows) {  // 16 requests in parallel; each one is tried twice
  const out = new Array(rows.length); let next = 0, done = 0;
  const get = (r) => fetchRecord(BASE, S.meta, r).catch(() => new Promise(t => setTimeout(t, 1000)).then(() => fetchRecord(BASE, S.meta, r)));
  await Promise.all(Array.from({ length: Math.min(16, rows.length) }, async () => {
    while (next < rows.length) {
      const i = next++; out[i] = await get(rows[i]);
      if (++done % 100 === 0) setStatus(`fetching ${done.toLocaleString()} of ${rows.length.toLocaleString()} stars…`);
    }
  }));
  return out;
}
async function downloadRecords(rows, kind, file, note) {  // kind: 'summary' or 'samples'
  const m = S.meta, recs = await fetchRecords(rows);
  let parts;
  if (kind === 'summary') {
    parts = [`# DECIMA summary (posterior percentiles, diagnostics, inputs as given to DECIMA), ${m.name}, ${note}\n`,
      ['source_id', ...m.info].join(',') + '\n', ...recs.map(r => [r.sid, ...m.info.map(k => num(r.info[k]))].join(',') + '\n')];
  } else {
    parts = [`# DECIMA posterior samples (${m.n_keep} per star, ${m.bits}-bit quantised per star and quantity), ${m.name}, ${note}\n`,
      ['source_id', 'sample', ...m.stored, 'age_gyr', 'distance_pc'].join(',') + '\n',
      ...recs.map(r => {
        const s = r.samples, out = [];
        for (let j = 0; j < m.n_keep; j++) out.push([r.sid, j, ...m.stored.map(n => num(s[n][j])), num(10 ** (s.log_age[j] - 9)), num(10 ** s.log_distance[j])].join(','));
        return out.join('\n') + '\n';
      })];
  }
  let blob = new Blob(parts, { type: 'text/csv' });
  if (kind === 'samples' && rows.length > 1) {  // 400 rows per star: gzip (about 3x smaller; pandas reads .csv.gz)
    blob = await new Response(blob.stream().pipeThrough(new CompressionStream('gzip'))).blob(); file += '.gz';
  }
  save(blob, file);
  return blob.size;
}
async function downloadSelected(kind) {
  const all = selectedRows(), n = all.length;
  if (!n) { setStatus('no stars pass the filters and selection'); return; }
  if (n > MAX_RECORDS && !confirm(`${n.toLocaleString()} stars pass the filters and selection.\n` +
    `The ${kind} download takes 1 request per star, so it is limited to ${MAX_RECORDS.toLocaleString()} stars.\n` +
    `Download a random ${MAX_RECORDS.toLocaleString()} of the ${n.toLocaleString()} stars?`)) return;
  const rows = all.subarray(0, MAX_RECORDS);  // rows are in random order, so the first ones are a random subsample
  const btns = [$('dlsum'), $('dlsamp')]; btns.forEach(b => { b.disabled = true; });
  try {
    const bytes = await downloadRecords(rows, kind, `decima_${S.meta.id}_${kind}.csv`, selNote(rows.length, n));
    setStatus(`${kind} of ${rows.length.toLocaleString()} stars saved (${(bytes / 1e6).toFixed(1)} MB)`);
  } catch (e) { setStatus(`${kind} download failed: ${e.message}`); }
  finally { btns.forEach(b => { b.disabled = false; }); }
}

// ---------- shareable state in the URL ----------
// ?ds=<id>&c=<colour>&f=col:lo:hi,...&p1=<preset>|custom:x:y&p2=...&l=<view>:x,y;x,y;...&hf=0&hu=1&age=log&sm=0#source_id
const VIEW_KEYS = { 'v-kiel': 'kiel', 'v-cmd': 'cmd', 'v-sky': 'sky', 'v-c1': 'p1', 'v-c2': 'p2' };
const sig = (x) => +(+x).toPrecision(5);
function writeURL() {
  if (!S.ready) return;  // not while the page is restoring its state
  const q = new URLSearchParams();
  for (const k of ['ds', 'stride']) if (PARAMS.get(k)) q.set(k, PARAMS.get(k));
  if (S.N !== Math.min(S.Ntot, LOAD_STEPS[0])) q.set('n', S.N);
  q.set('c', $('colorby').value);
  const fs = S.filters.filter(f => Number.isFinite(f.lo) || Number.isFinite(f.hi));
  if (fs.length) q.set('f', fs.map(f => `${f.col}:${Number.isFinite(f.lo) ? sig(f.lo) : ''}:${Number.isFinite(f.hi) ? sig(f.hi) : ''}`).join(','));
  for (const v of S.views) if (v.custom) q.set(VIEW_KEYS[v.id], v.presetKey === 'custom' ? `custom:${v.x}:${v.y}` : v.presetKey);
  for (const [id, P] of Object.entries(S.lassos)) {  // lasso vertices in data units (zoom-independent), <= 40 points
    const v = S.views.find(w => w.id === id), step = Math.max(1, Math.ceil(P.length / 40));
    const pts = P.filter((_, i) => i % step === 0).map(([u, w]) => `${sig(v.xr[0] + u * (v.xr[1] - v.xr[0]))},${sig(v.yr[0] + w * (v.yr[1] - v.yr[0]))}`);
    q.append('l', `${VIEW_KEYS[id]}:${pts.join(';')}`);
  }
  if (!$('hidefail').checked) q.set('hf', '0');
  if ($('hideunsel').checked) q.set('hu', '1');
  if ($('ageaxis').value === 'log') q.set('age', 'log');
  if (!$('smooth').checked) q.set('sm', '0');
  if (S.popOn) q.set('pop', '1');
  history.replaceState(null, '', '?' + q.toString().replace(/%3A/g, ':').replace(/%2C/g, ',').replace(/%3B/g, ';') + location.hash);
}
function readURLBeforeViews() {  // settings needed before the views are built
  const bad = [];
  const c = PARAMS.get('c'); if (c) { if (S.meta.cat.includes(c) && !NOT_COLOUR.has(c)) $('colorby').value = c; else bad.push(c); }
  if (PARAMS.get('hf') === '0') $('hidefail').checked = false;
  if (PARAMS.get('hu') === '1') $('hideunsel').checked = true;
  if (PARAMS.get('age') === 'log') $('ageaxis').value = 'log';
  if (PARAMS.get('sm') === '0') $('smooth').checked = false;
  for (const d of VIEW_DEFS) {
    const p = d.custom && PARAMS.get(VIEW_KEYS[d.id]); if (!p) continue;
    const [k, x, y] = p.split(':');
    if (k === 'custom' && S.meta.cat.includes(x) && S.meta.cat.includes(y)) { d.preset = 'custom'; d.axes = [x, y]; }
    else if (PRESETS[k]) d.preset = k; else bad.push(p);
  }
  for (const item of (PARAMS.get('f') || '').split(',').filter(Boolean)) {
    const [col, lo, hi] = item.split(':');
    if (!S.meta.cat.includes(col)) { bad.push(col); continue; }
    addFilter(col, lo === '' || lo == null ? NaN : parseFloat(lo), hi === '' || hi == null ? NaN : parseFloat(hi));
  }
  return bad;
}
function readLassos() {  // after the views exist (needs their axis ranges)
  for (const item of PARAMS.getAll('l')) {
    const [key, pts] = [item.slice(0, item.indexOf(':')), item.slice(item.indexOf(':') + 1)];
    const id = Object.keys(VIEW_KEYS).find(k => VIEW_KEYS[k] === key), v = S.views.find(w => w.id === id);
    if (!v) continue;
    const P = pts.split(';').map(p => p.split(',').map(Number)).filter(p => p.length === 2 && p.every(Number.isFinite))
      .map(([x, y]) => [(x - v.xr[0]) / (v.xr[1] - v.xr[0]), (y - v.yr[0]) / (v.yr[1] - v.yr[0])]);
    if (P.length >= 3) { S.lassos[id] = P; drawAxes(v, v.vs); }
  }
}
async function copyLink() {
  writeURL();
  try { await navigator.clipboard.writeText(location.href); setStatus('link copied to the clipboard'); }
  catch { window.prompt('Copy this link:', location.href); }
}

// ---------- search ----------
// Search covers all S.Ntot stars: the top-level index (every id_top-th sorted id) gives the block, then two byte
// ranges give the block of sorted ids and the row (shuffle.py).
async function findSourceId(str) {
  let id; try { id = BigInt(str.trim()); } catch { setStatus('not a source_id'); return; }
  if (!S.top) S.top = new BigInt64Array(await (await fetch(`${BASE}/cat/source_id_top.i64`)).arrayBuffer());
  let lo = 0, hi = S.top.length - 1, b = -1;
  while (lo <= hi) { const m = (lo + hi) >> 1; if (S.top[m] <= id) { b = m; lo = m + 1; } else hi = m - 1; }
  if (b >= 0) {
    const T = S.meta.id_top, s = b * T;
    const ids = new BigInt64Array(await fetchRange(`${BASE}/cat/source_id_sorted.i64`, 8 * s, 8 * Math.min(S.Ntot, s + T)));
    lo = 0; hi = ids.length - 1;
    while (lo <= hi) {
      const m = (lo + hi) >> 1;
      if (ids[m] < id) lo = m + 1; else if (ids[m] > id) hi = m - 1;
      else return selectRow(new Uint32Array(await fetchRange(`${BASE}/cat/perm.u32`, 4 * (s + m), 4 * (s + m + 1)))[0]);
    }
  }
  setStatus(`Gaia ${S.meta.gaia || 'DR3'} ${str.trim()} is not in this catalogue`);
}

// ---------- star panel ----------
const f = (x, d = 2) => Number.isFinite(x) ? minus(x.toFixed(d)) : '–';
const QROWS = [['age', 'age (Gyr)', 2], ['log_age', 'log age', 3], ['distance', 'distance (pc)', 0], ['A0', 'A<sub>0</sub> (mag)', 3],
  ['feh_init', '[Fe/H] initial', 3], ['alpha_fe_init', '[α/Fe] initial', 3], ['eep', 'EEP', 1]];

function cornerRamp() {
  const a = hex(css('--plotbg')), b = hex(css('--accent')), c = hex(css('--ink')), out = [];
  for (let i = 0; i < 32; i++) { const t = i / 31, [p, q, s] = t < 0.6 ? [a, b, t / 0.6] : [b, c, (t - 0.6) / 0.4];
    out.push(`rgb(${p.map((x, k) => Math.round(x + (q[k] - x) * s)).join(',')})`); }
  return out;
}

function drawThread(cv, logAge, p50) {  // the age posterior along a line from 0 Gyr: the logo's needle and thread
  const ages = Array.from(logAge, x => 10 ** (x - 9)).filter(Number.isFinite), n = ages.length; if (!n) return;
  const dpr = window.devicePixelRatio || 1, W = cv.clientWidth, H = cv.clientHeight; if (!W || !H) return;
  cv.width = W * dpr; cv.height = H * dpr; const g = cv.getContext('2d'); g.setTransform(dpr, 0, 0, dpr, 0, 0);
  const top = Math.max(14, 2 * Math.ceil(Math.max(...ages) / 2)), step = top > 14 ? 4 : 2;
  const L = 1, R = 1, base = H * 0.38, half = H * 0.3, X = (a) => L + a / top * (W - L - R);
  const mean = ages.reduce((a, b) => a + b, 0) / n, sd = Math.sqrt(ages.reduce((a, b) => a + (b - mean) ** 2, 0) / n);
  const bw = Math.max(0.04, 0.9 * sd * n ** -0.2), G = 300, d = new Float64Array(G + 1);
  for (let k = 0; k <= G; k++) { const t = k / G * top; let s = 0; for (const a of ages) s += Math.exp(-0.5 * ((t - a) / bw) ** 2); d[k] = s; }
  let m = 0; for (const v of d) m = Math.max(m, v); m = m || 1;
  g.strokeStyle = '#dcdce0'; g.lineWidth = 1.2; g.beginPath(); g.moveTo(X(0), base); g.lineTo(X(top), base); g.stroke();
  g.fillStyle = css('--thread'); g.beginPath();
  for (let k = 0; k <= G; k++) g.lineTo(X(k / G * top), base - Math.max(0.6, d[k] / m * half));
  for (let k = G; k >= 0; k--) g.lineTo(X(k / G * top), base + Math.max(0.6, d[k] / m * half));
  g.closePath(); g.fill();
  g.fillStyle = css('--faint'); g.font = `11px ${css('--font-sans')}`; g.textAlign = 'center'; g.textBaseline = 'bottom';
  for (let t = 0; t <= top; t += step) { g.fillRect(X(t) - 0.5, base + half + 2, 1, 4); g.textAlign = t === 0 ? 'left' : t === top ? 'right' : 'center'; g.fillText(t === top ? `${t} Gyr` : String(t), t === 0 ? 0 : t === top ? W : X(t), H); }
  g.setLineDash([2, 3]); g.strokeStyle = css('--muted'); g.beginPath(); g.moveTo(X(13.8), base - half); g.lineTo(X(13.8), base + half); g.stroke(); g.setLineDash([]);
  starPath(g, X(Number.isFinite(p50) ? p50 : mean), base, 9);
}

S.starTab = 'post';
async function selectRow(row) {
  S.sel = row; render();
  const t0 = performance.now(); setStatus('Fetching the posterior…');
  let rec; try { rec = await fetchRecord(BASE, S.meta, row); } catch (e) { setStatus(String(e)); return; }
  const dt = performance.now() - t0;
  const I = rec.info, sid = rec.sid.toString();
  history.replaceState(null, '', '#' + sid); $('sid').value = sid;
  const failed = I.failed > 0 || I.uniform_fallback > 0;
  const bands = ['G', 'BP', 'RP', 'J', 'H', 'Ks'].filter((b, i) => (I.bands_used_bits >> i) & 1).join(' ');
  const ess = I.ess_frac * S.meta.decima_config.n_latent_x * S.meta.decima_config.n_theta, hasS = S.meta.n_keep > 0;
  const okS = hasS && rec.samples.log_age.every(Number.isFinite);
  const gdr = S.meta.gaia || 'DR3';   // SIMBAD knows DR3 ids; otherwise query by position
  const simbad = gdr === 'DR3' ? `https://simbad.cds.unistra.fr/simbad/sim-id?Ident=Gaia+DR3+${sid}`
    : `https://simbad.cds.unistra.fr/simbad/sim-coo?Coord=${I.in_ra}+${I.in_dec}&Radius=2&Radius.unit=arcsec`;
  const hasKin = S.meta.cat.includes('vphi'), hasOrb = !!(S.meta.kinematics && S.meta.kinematics.potential_grid && S.meta.cat.includes('pmra'));
  const tabs = [['post', 'Posterior'], ['pct', 'Percentiles'], ['inp', 'Inputs']];
  if (hasKin) tabs.push(['kin', 'Kinematics']); if (hasOrb) tabs.push(['orb', 'Orbit']);
  if (!tabs.some(t => t[0] === S.starTab)) S.starTab = 'post';
  const wide = $('layout').classList.contains('wide');
  const links = `<p class="links"><a href="${simbad}" target="_blank" rel="noopener">SIMBAD</a><a href="#" id="dlsum1">Summary CSV</a>${hasS ? '<a href="#" id="dlsamp1">Samples CSV</a>' : ''}</p>`;
  const health = failed ? '<p class="health bad">The fit failed. Do not use these values.</p>'
    : `<p class="health${I.ess_frac < 0.01 ? ' bad' : ''}">${I.ess_frac < 0.01 ? 'Low effective sample size: use with care. ' : ''}${Math.round(ess).toLocaleString()} effective samples (ESS fraction ${f(I.ess_frac, 3)}). Bands ${bands}${I.par_valid > 0 ? ', parallax used in stage 2' : ''}</p>`;
  let h = `<p class="idlabel">Gaia ${gdr} source_id</p><h2 title="Row ${row.toLocaleString()}, fetched in ${dt.toFixed(0)} ms">${sid}</h2>`;
  h += `<p class="agebig">${f(I.age_p50, 1)} <span class="u">Gyr</span><span class="r">68 % from ${f(I.age_p16, 1)} to ${f(I.age_p84, 1)}</span></p>`;
  if (okS) h += '<canvas id="thread" role="img" aria-label="Age posterior from 0 Gyr" title="Age posterior. Dashed line: 13.8 Gyr, the age of the Universe"></canvas>';
  h += `<div class="nums"><div><p class="k">Distance</p><p class="v">${f(I.distance_p50 / 1000, 2)} kpc</p></div>
    <div><p class="k">Extinction A<sub>0</sub></p><p class="v">${f(I.A0_p50, 2)} mag</p></div>
    <div><p class="k">[Fe/H] initial</p><p class="v">${f(I.feh_init_p50, 2)}</p></div></div>`;
  h += health + links;
  h += `<div class="tabs" role="tablist">${tabs.map(([id, name]) => `<button role="tab" data-tab="${id}" aria-selected="${id === S.starTab}">${name}</button>`).join('')}</div>`;
  h += `<div data-panel="post">${!hasS ? '<p class="panelnote">Summary only: this catalogue has no posterior samples.</p>'
    : !okS ? '<p class="panelnote">No usable posterior samples for this star.</p>' : `<canvas id="corner"></canvas><p class="panelnote"><a href="#" id="wide">${wide ? 'Smaller corner plot' : 'Larger corner plot with [α/Fe] and EEP'}</a></p>`}</div>`;
  h += '<div data-panel="pct"><table><tr><th>Quantity</th><th>5 %</th><th>16 %</th><th>50 %</th><th>84 %</th><th>95 %</th></tr>' +
    QROWS.map(([q, lab, d]) => `<tr><td>${lab}</td>${[5, 16, 50, 84, 95].map(p => `<td>${f(I[`${q}_p${p}`], d)}</td>`).join('')}</tr>`).join('') + '</table></div>';
  const inp = (k, d) => f(I['in_' + k], d);
  const extra = (S.meta.extra || []).map(c => `<tr><td>${c}</td><td>${f(I['x_' + c], Math.abs(I['x_' + c]) >= 100 ? 0 : 3)}</td></tr>`).join('');
  h += `<div data-panel="inp"><table><tr><th colspan="2">Spectroscopic input, as given to DECIMA</th></tr>
    <tr><td>T<sub>eff</sub> (K)</td><td>${inp('teff', 0)} ± ${inp('teff_error', 0)}</td></tr><tr><td>log g</td><td>${inp('logg', 2)} ± ${inp('logg_error', 2)}</td></tr>
    <tr><td>[Fe/H]</td><td>${inp('feh', 3)} ± ${inp('feh_error', 3)}</td></tr><tr><td>[α/Fe]</td><td>${inp('alpha_fe', 3)} ± ${inp('alpha_fe_error', 3)}</td></tr></table>
    <table><tr><th colspan="2">Gaia and 2MASS input</th></tr>
    <tr><td>ϖ (mas)</td><td>${inp('parallax', 3)} ± ${inp('parallax_error', 3)}</td></tr>
    <tr><td>G, BP, RP</td><td>${inp('G', 2)}, ${inp('BP', 2)}, ${inp('RP', 2)}</td></tr>
    <tr><td>J, H, K<sub>s</sub></td><td>${inp('J', 2)}, ${inp('H', 2)}, ${inp('Ks', 2)}</td></tr>
    <tr><td>RA, Dec</td><td>${inp('ra', 5)}, ${inp('dec', 5)}</td></tr></table>
    ${extra ? `<table><tr><th colspan="2">Other catalogue columns</th></tr>${extra}</table>` : ''}</div>`;
  if (hasKin) h += '<div data-panel="kin"><div id="kin"></div></div>';
  if (hasOrb) h += '<div data-panel="orb"><div id="orbit"></div></div>';
  $('star').innerHTML = h;
  if (okS) drawThread($('thread'), rec.samples.log_age, I.age_p50);
  const s = rec.samples;
  const drawPost = () => {
    const cv = $('corner'); if (!cv || cv.closest('[hidden]')) return;
    const dist = s.log_distance.map(x => 10 ** x);
    const P = (q) => [16, 50, 84].map(p => I[`${q}_p${p}`]);  // DECIMA's exact percentiles (full precision)
    const age = $('ageaxis').value === 'log' ? { label: 'log age (yr)', data: s.log_age, pct: P('log_age') }
      : { label: 'age (Gyr)', data: s.log_age.map(x => 10 ** (x - 9)), pct: P('age') };
    const fe = { label: '[Fe/H] init', data: s.feh_init, pct: P('feh_init') }, d = { label: 'distance (pc)', data: dist, pct: P('distance') };
    const a0 = { label: 'A₀ (mag)', data: s.A0, pct: P('A0') };
    // the side panel has room for 4 quantities; the larger corner plot adds [α/Fe] and EEP
    const cols = $('layout').classList.contains('wide')
      ? [fe, { label: '[α/Fe] init', data: s.alpha_fe_init, pct: P('alpha_fe_init') }, age, { label: 'EEP', data: s.eep, pct: P('eep') }, d, a0]
      : [age, d, a0, fe];
    drawCorner(cv, cols, { ramp: cornerRamp(), smooth: $('smooth').checked, neff: ess });
  };
  S.orbitRow = null;
  const show = (id) => {  // one tab at a time; the corner plot and the orbit are drawn when their tab is shown
    S.starTab = id;
    for (const b of $('star').querySelectorAll('[data-tab]')) b.setAttribute('aria-selected', String(b.dataset.tab === id));
    for (const p of $('star').querySelectorAll('[data-panel]')) p.hidden = p.dataset.panel !== id;
    if (id === 'post') drawPost();
    if (id === 'orb' && S.orbitRow !== row) { S.orbitRow = row; orbitPanel(row, rec); }
  };
  for (const b of $('star').querySelectorAll('[data-tab]')) b.onclick = () => show(b.dataset.tab);
  if (hasKin) fillKinematics(row);
  show(S.starTab);
  S.redraw = () => selectRow(row);
  if (okS) $('wide').onclick = (e) => { e.preventDefault(); $('layout').classList.toggle('wide'); S.redraw(); };
  for (const kind of hasS ? ['summary', 'samples'] : ['summary']) {
    $(kind === 'summary' ? 'dlsum1' : 'dlsamp1').onclick = (e) => {
      e.preventDefault();
      downloadRecords([row], kind, `decima_${sid}_${kind}.csv`, `Gaia ${gdr} ${sid}`).catch(err => setStatus(`Download failed: ${err.message}`));
    };
  }
  showCounts();
  window.__lastRecord = rec;  // for automated round-trip tests
}

async function catValues(row, cols) {  // one float32 per column via 4-byte Range requests
  const vals = await Promise.all(cols.map(async c => {
    if (S.col[c] && row < S.N) return S.col[c][row];
    const r = await fetch(`${BASE}/cat/${c}.f32`, { headers: { Range: `bytes=${row * 4}-${row * 4 + 3}` } });
    if (r.status !== 206) return NaN;
    return new DataView(await r.arrayBuffer()).getFloat32(0, true);
  }));
  return Object.fromEntries(cols.map((c, i) => [c, vals[i]]));
}
async function fillKinematics(row) {
  const has = (c) => S.meta.cat.includes(c);   // central-value datasets have no _err columns
  const q = ['R', 'vR', 'vphi', 'vz', 'Lz', 'E', 'JR', 'Jz'].filter(has);
  const v = await catValues(row, [...q, ...q.map(c => c + '_err').filter(has), 'rv_src', 'rv_scatter']);
  if (S.sel !== row || !$('kin')) return;
  const src = { 1: 'APOGEE', 2: 'Gaia DR3', 3: 'Gaia DR4', 4: 'GALAH', 5: 'LAMOST' }[v.rv_src] || 'none';
  const k = S.meta.kinematics || {};
  $('kin').innerHTML = `<table><tr><th colspan="2">Galactocentric kinematics (RV: ${src}${Number.isFinite(v.rv_scatter) ? `, visit scatter ${v.rv_scatter.toFixed(2)} km/s` : ''})</th></tr>` +
    q.map(c => `<tr><td>${subHTML(label(c))}</td><td>${Number.isFinite(v[c]) ? `${minus(v[c].toFixed(['E', 'Lz', 'JR', 'Jz'].includes(c) ? 0 : c === 'R' ? 2 : 1))}${Number.isFinite(v[c + '_err']) ? ` ± ${v[c + '_err'].toPrecision(2)}` : ''}` : '–'}</td></tr>`).join('') +
    `<tr><td colspan="2" class="tnote">${k.potential || ''}; R<sub>0</sub> = ${k.R0_kpc} kpc; v<sub>φ</sub>, L<sub>z</sub> &gt; 0 prograde${k.n_mc === 0 ? '; central values (median distance), no uncertainties' : ''}</td></tr></table>`;
}

// ---------- orbit visualiser ----------
S.orbitT = 3; S.orbitDraws = true;
async function orbitPanel(row, rec) {
  const box = $('orbit'); if (!box) return;
  const kin = S.meta.kinematics;
  box.innerHTML = `<p class="panelnote">Integrated forward in the axisymmetric ${kin.potential.split(',')[0]} potential, without bar or spirals</p>
    <div class="orbit-head"><label>Time <select id="orbT">${[1, 3, 10].map(t => `<option value="${t}"${t === S.orbitT ? ' selected' : ''}>${t} Gyr</option>`).join('')}</select></label>
    <label><input type="checkbox" id="orbD"${S.orbitDraws ? ' checked' : ''}> 20 posterior draws</label>
    <button id="orbP" aria-label="Pause">${icon('pause')}</button></div>
    <div class="orbit-plots"><canvas id="orbXY"></canvas><canvas id="orbRz"></canvas></div><div id="orbStats" class="orbit-stats"><p class="panelnote">Integrating…</p></div>`;
  $('orbT').onchange = () => { S.orbitT = +$('orbT').value; orbitPanel(row, rec); };
  $('orbD').onchange = () => { S.orbitDraws = $('orbD').checked; orbitPanel(row, rec); };
  const obs = await catValues(row, ['pmra', 'pmdec', 'pmra_error', 'pmdec_error', 'pmra_pmdec_corr', 'rv', 'rv_error']);
  if (!S.pot) S.pot = await GridPotential.load(`${ROOT}/${kin.potential_grid.replace(/^data\//, '')}`);
  if (S.sel !== row || !$('orbXY')) return;
  const I = rec.info, ra = I.in_ra, dec = I.in_dec;
  if (![obs.pmra, obs.pmdec, obs.rv, I.distance_p50].every(Number.isFinite)) { $('orbStats').textContent = 'no orbit: missing proper motion, RV or distance'; return; }
  const t0 = performance.now();
  const main = integrate(S.pot, phaseSpace(ra, dec, I.distance_p50 / 1e3, obs.pmra, obs.pmdec, obs.rv, kin), S.orbitT);
  const draws = [];
  if (S.orbitDraws && S.meta.n_keep > 0) {  // distance from the posterior draws, PM (correlated) and RV from their errors
    const g = rng(Number(rec.sid % 1000000007n)), c = Number.isFinite(obs.pmra_pmdec_corr) ? obs.pmra_pmdec_corr : 0;
    for (let k = 0; k < 20; k++) {
      const z1 = g.normal(), z2 = g.normal(), z3 = g.normal();
      const d = 10 ** rec.samples.log_distance[k] / 1e3;
      const pa = obs.pmra + obs.pmra_error * z1, pd = obs.pmdec + obs.pmdec_error * (c * z1 + Math.sqrt(1 - c * c) * z2);
      draws.push(integrate(S.pot, phaseSpace(ra, dec, d, pa, pd, obs.rv + obs.rv_error * z3, kin), S.orbitT, { nOut: 1500 }));
    }
  }
  const ms = performance.now() - t0;
  // statistics: median orbit, spread over draws
  const st = orbitStats(main.xyz), ds = draws.map(o => orbitStats(o.xyz));
  // with draws: median and 16-84 % over the draws plus the median-observables orbit (skewed posteriors put the
  // latter at the edge); without: the median-observables orbit alone
  const all = ds.length ? [st, ...ds] : [st];
  const q = (name, p) => { const v = all.map(x => x[name]).sort((a, b) => a - b); return v[Math.min(v.length - 1, Math.max(0, Math.round(p * (v.length - 1))))]; };
  const cell = (k, name, unit = '') => `<div><p class="k">${k}</p><p class="v">${(ds.length ? q(name, 0.5) : st[name]).toFixed(2)}${unit}</p>${ds.length ? `<p class="q">${q(name, 0.16).toFixed(2)}–${q(name, 0.84).toFixed(2)}</p>` : ''}</div>`;
  $('orbStats').innerHTML = `<div class="nums">${cell('Pericentre', 'peri', ' kpc')}${cell('Apocentre', 'apo', ' kpc')}${cell('z<sub>max</sub>', 'zmax', ' kpc')}${cell('Eccentricity', 'ecc')}</div>
    <p class="panelnote" title="|ΔE/E| ${Math.abs(main.dE).toExponential(0)}, integrated in ${ms.toFixed(0)} ms">${ds.length ? 'Median and 16–84 % over 21 orbits. Thick line: orbit at the median observables.' : 'Orbit at the median observables'}</p>`;
  drawOrbits(main, draws, st);
}

function drawOrbits(main, draws, st) {
  const ink = css('--ink'), muted = css('--muted'), accent = css('--accent'), hl = css('--hl'), rule = css('--rule'), mono = css('--font-mono');
  const R0 = S.meta.kinematics.R0_kpc, dpr = window.devicePixelRatio || 1;
  const setup = (cv) => { const W = cv.clientWidth, H = cv.clientHeight; cv.width = W * dpr; cv.height = H * dpr;
    const g = cv.getContext('2d'); g.setTransform(dpr, 0, 0, dpr, 0, 0); return [g, W, H]; };
  // extents from the median orbit (draws may wander further: they are clipped)
  let L = Math.max(10, R0 * 1.15); for (let k = 0; k < main.xyz.length; k += 3) L = Math.max(L, 1.08 * Math.abs(main.xyz[k]), 1.08 * Math.abs(main.xyz[k + 1]));
  const Rm = Math.max(R0 * 1.15, 1.08 * Math.max(...Array.from({ length: main.n }, (_, i) => Math.hypot(main.xyz[3 * i], main.xyz[3 * i + 1]))));
  let Zm = Math.max(0.5, 1.2 * st.zmax);
  if (draws.length) {  // widen to the 84th percentile of the draws, at most 3x the median orbit
    const ext = draws.map(o => { let m = 0, mz = 0; for (let k = 0; k < o.xyz.length; k += 3) { m = Math.max(m, Math.abs(o.xyz[k]), Math.abs(o.xyz[k + 1])); mz = Math.max(mz, Math.abs(o.xyz[k + 2])); } return [m, mz]; });
    const p84 = (a) => a.sort((x, y) => x - y)[Math.round(0.84 * (a.length - 1))];
    const L0 = L, Z0 = Zm;
    L = Math.min(3 * L0, Math.max(L0, 1.08 * p84(ext.map(e => e[0])))); Zm = Math.min(3 * Z0, Math.max(Z0, 1.1 * p84(ext.map(e => e[1]))));
  }
  const RmPlot = Math.max(Rm, L);
  const views = [
    { cv: $('orbXY'), x: (p, k) => p[k], y: (p, k) => p[k + 1], xr: [-L, L], yr: [-L, L], xl: 'X (kpc)', yl: 'Y (kpc)' },
    { cv: $('orbRz'), x: (p, k) => Math.hypot(p[k], p[k + 1]), y: (p, k) => p[k + 2], xr: [0, RmPlot], yr: [-Zm, Zm], xl: 'R (kpc)', yl: 'z (kpc)' },
  ];
  for (const v of views) {
    const [g, W, H] = setup(v.cv), l = 40, r = 8, t = 8, b = 30;
    v.X = (q) => l + (q - v.xr[0]) / (v.xr[1] - v.xr[0]) * (W - l - r); v.Y = (q) => H - b - (q - v.yr[0]) / (v.yr[1] - v.yr[0]) * (H - t - b);
    v.g = g;
    g.save(); g.beginPath(); g.rect(l, t, W - l - r, H - t - b); g.clip();
    g.strokeStyle = rule; g.setLineDash([3, 3]); g.lineWidth = 1;
    if (v.cv.id === 'orbXY') { g.beginPath(); g.arc(v.X(0), v.Y(0), (v.X(R0) - v.X(0)), 0, 2 * Math.PI); g.stroke(); }
    else { g.beginPath(); g.moveTo(v.X(0), v.Y(0)); g.lineTo(v.X(RmPlot), v.Y(0)); g.stroke(); }
    g.setLineDash([]);
    const line = (o, col, w) => { g.strokeStyle = col; g.lineWidth = w; g.beginPath();
      for (let i = 0; i < o.n; i++) { const xx = v.X(v.x(o.xyz, 3 * i)), yy = v.Y(v.y(o.xyz, 3 * i)); i ? g.lineTo(xx, yy) : g.moveTo(xx, yy); } g.stroke(); };
    g.globalAlpha = 0.35; for (const o of draws) line(o, muted, 0.6); g.globalAlpha = 1;
    line(main, accent, 1.1);
    // Galactic centre and Sun
    g.strokeStyle = ink; g.lineWidth = 1.2; g.beginPath(); g.moveTo(v.X(0) - 4, v.Y(0)); g.lineTo(v.X(0) + 4, v.Y(0)); g.moveTo(v.X(0), v.Y(0) - 4); g.lineTo(v.X(0), v.Y(0) + 4); g.stroke();
    const sx = v.cv.id === 'orbXY' ? [-R0, 0] : [R0, S.meta.kinematics.z_sun_kpc];
    g.beginPath(); g.arc(v.X(sx[0]), v.Y(sx[1]), 4, 0, 2 * Math.PI); g.stroke(); g.fillStyle = ink; g.beginPath(); g.arc(v.X(sx[0]), v.Y(sx[1]), 1.2, 0, 2 * Math.PI); g.fill();
    g.restore();
    // frame, ticks, labels
    g.strokeStyle = rule; g.strokeRect(l + 0.5, t + 0.5, W - l - r - 1, H - t - b - 1);
    g.fillStyle = muted; g.font = `10px ${mono}`; g.textAlign = 'center'; g.textBaseline = 'top';
    for (const q of niceTicks(...v.xr, 5)) { g.fillText(minus(q), v.X(q), H - b + 4); }
    g.textAlign = 'right'; g.textBaseline = 'middle';
    for (const q of niceTicks(...v.yr, 5)) { g.fillText(minus(q), l - 5, v.Y(q)); }
    g.fillStyle = ink; g.font = `11px ${css('--font-sans')}`; g.textAlign = 'center'; g.textBaseline = 'alphabetic'; g.fillText(v.xl, (l + W - r) / 2, H - 3);
    g.save(); g.translate(10, (t + H - b) / 2); g.rotate(-Math.PI / 2); g.fillText(v.yl, 0, 0); g.restore();
    v.bg = g.getImageData(0, 0, v.cv.width, v.cv.height);
  }
  // animate a dot along the median orbit (about 12 s per pass)
  let i = 0, playing = !matchMedia('(prefers-reduced-motion: reduce)').matches, last = performance.now();
  $('orbP').onclick = () => { playing = !playing; $('orbP').innerHTML = icon(playing ? 'pause' : 'play'); $('orbP').setAttribute('aria-label', playing ? 'Pause' : 'Play'); };
  const frame = (now) => {
    if (!views[0].cv.isConnected) return;
    if (playing) { i = (i + Math.max(1, Math.round((now - last) / 12000 * main.n))) % main.n; }
    last = now;
    for (const v of views) {
      v.g.setTransform(1, 0, 0, 1, 0, 0); v.g.putImageData(v.bg, 0, 0); v.g.setTransform(dpr, 0, 0, dpr, 0, 0);
      starPath(v.g, v.X(v.x(main.xyz, 3 * i)), v.Y(v.y(main.xyz, 3 * i)), 7);
    }
    requestAnimationFrame(frame);
  };
  requestAnimationFrame(frame);
}

function drawEmptyAxis() {  // the age axis of the star panel, before a star is on it
  const el = $('emptyaxis'); if (!el) return;
  const W = el.clientWidth; let s = `<line x1="0" x2="${W}" y1="8" y2="8" stroke="#c4c4ca"/>`;
  for (let t = 0; t <= 14; t += 2) {
    const x = Math.min(W - 0.5, Math.max(0.5, t / 14 * W));
    s += `<line x1="${x}" x2="${x}" y1="14" y2="18" stroke="#c4c4ca"/><text x="${x}" y="32" text-anchor="${t === 0 ? 'start' : t === 14 ? 'end' : 'middle'}">${t === 14 ? '14 Gyr' : t}</text>`;
  }
  el.innerHTML = s;
}

// ---------- boot ----------
async function main() {
  // dataset menu
  const dr = await fetch(`${ROOT}/datasets.json`);
  if (!dr.ok) throw new Error(`datasets.json: HTTP ${dr.status}`);
  S.datasets = await dr.json();
  const ds = S.datasets.find(d => d.id === PARAMS.get('ds')) || S.datasets[0];
  BASE = `${ROOT}/${ds.path}`;
  for (const d of S.datasets) {
    const o = document.createElement('option'); o.value = d.id; o.textContent = `${d.name} (${d.N.toLocaleString()})`;
    o.title = d.description; if (d.id === ds.id) o.selected = true; $('dataset').appendChild(o);
  }
  $('dataset').onchange = () => {  // reload on the new dataset, keeping the selected star (#source_id) and other params
    const q = new URLSearchParams(location.search); q.set('ds', $('dataset').value); location.search = q.toString();
  };
  drawEmptyAxis();
  S.meta = await loadMeta(BASE); S.Ntot = S.meta.N;
  S.N = Math.min(S.Ntot, Math.max(1, parseInt(PARAMS.get('n')) || LOAD_STEPS[0]));
  $('subtitle').textContent = `${S.meta.description}. ${S.Ntot.toLocaleString()} stars, ` +
    (S.meta.n_keep ? `${S.meta.n_keep} posterior samples each.` : 'summary only (no posterior samples).');
  $('foot').textContent = `DECIMA (Su et al.), config: ${S.meta.decima_config.bands.join(' ')} bands, extinction ${S.meta.decima_config.extinction}.` +
    (S.meta.n_keep ? ` Samples stored at ${S.meta.bits} bits per value with a per-star range.` : '') +
    ` Galactocentric frame R0 = ${S.meta.galcen.R0_kpc} kpc. Explorer (with its population-age panel, kinematics and orbits) adapted from code by Jason L. Sanders.`;
  $('sid').placeholder = `Gaia ${S.meta.gaia || 'DR3'} source_id`;
  moreButton();
  for (const k of S.meta.cat) { if (NOT_COLOUR.has(k)) continue; const o = document.createElement('option'); o.value = k; o.textContent = plain(label(k)); $('colorby').appendChild(o); }
  $('colorby').value = 'age';
  const lb = $('lbar').getContext('2d'); for (let i = 0; i < 140; i++) { const k = Math.round(i / 139 * 255); lb.fillStyle = `rgb(${CMAP[3 * k]},${CMAP[3 * k + 1]},${CMAP[3 * k + 2]})`; lb.fillRect(i, 0, 1, 10); }
  setStatus('loading catalogue…');
  const want = new Set(NEEDED);
  const bad = readURLBeforeViews();
  for (const d of VIEW_DEFS) if (d.fallback && PRESETS[d.preset] && !presetOk(d.preset)) d.preset = d.fallback;
  for (const d of VIEW_DEFS) if (d.custom) (d.axes || presetAxes(d.preset)).forEach(c => want.add(c));
  await Promise.all([...want].filter(c => S.meta.cat.includes(c)).map(loadCol));
  S.views = VIEW_DEFS.map(buildView);
  readLassos();
  if (Object.keys(S.lassos).length) await computeSelection(); else await update();
  S.ready = true; writeURL();
  if (bad.length) setStatus(`ignored link settings not available in this dataset: ${bad.join(', ')}`);
  $('colorby').onchange = recolour;
  $('smooth').onchange = $('ageaxis').onchange = () => { writeURL(); S.redraw && S.redraw(); };
  $('copylink').onclick = copyLink;
  $('hidefail').onchange = $('hideunsel').onchange = update;
  $('addfilter').onclick = () => { addFilter('age_relerr'); };
  $('lasso').onclick = () => { S.lassoMode = !S.lassoMode; $('lasso').classList.toggle('on', S.lassoMode); $('lasso').setAttribute('aria-pressed', String(S.lassoMode)); document.querySelector('.views').classList.toggle('lassoing', S.lassoMode); };
  $('clearsel').onclick = clearSelection;
  $('popbtn').onclick = () => togglePop(!S.popOn);
  for (const id of ['pop_dec', 'pop_stack', 'pop_prior']) $(id).onchange = popDraw;
  window.addEventListener('resize', popDraw);
  if (PARAMS.get('pop') === '1') togglePop(true);
  $('dlsel').onclick = downloadSelection;
  $('dlsum').onclick = () => downloadSelected('summary');
  $('dlsamp').onclick = () => downloadSelected('samples');
  $('dlsamp').hidden = !S.meta.n_keep;
  $('more').onclick = loadMore;
  $('search').onsubmit = (e) => { e.preventDefault(); findSourceId($('sid').value); };
  if (location.hash.length > 1) findSourceId(location.hash.slice(1));
  window.__ready = true;
}
main().catch(e => { setStatus('error: ' + e.message); console.error(e); });
window.__S = S; window.__selectRow = selectRow; window.__findSourceId = findSourceId; window.__addFilter = addFilter; window.__update = update;
window.__screenPos = (vi, row) => {  // page coordinates of a star in 2-D view vi (tests)
  const v = S.views[vi], r = v.el.getBoundingClientRect(), W = v.el.clientWidth, H = v.el.clientHeight, L = PAD.l, T = PAD.t, w = W - PAD.r - L, h = H - PAD.b - T;
  const [zx, zy] = Array.isArray(v.vs.zoom) ? v.vs.zoom : [v.vs.zoom, v.vs.zoom], [tx, ty] = v.vs.target;
  const u = (S.col[v.x][row] - v.xr[0]) / (v.xr[1] - v.xr[0]), q = (S.col[v.y][row] - v.yr[0]) / (v.yr[1] - v.yr[0]);
  return [r.left + L + w / 2 + (u - tx) * 2 ** zx, r.top + T + h / 2 - (q - ty) * 2 ** zy];
};
