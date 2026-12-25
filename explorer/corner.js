// Canvas corner plot.
// Diagonal: 1-D marginals (smoothed curve or histogram) titled p50^{+(p84-p50)}_{-(p50-p16)}.
// Below: 2-D posteriors as highest-density contours (39.3 %, 86.5 %) with outlying draws as dots, or raw histograms.

const css = (n) => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
const LEVELS = [1 - Math.exp(-0.5), 1 - Math.exp(-2)];  // 2-D 1- and 2-sigma mass

function quantile(sorted, p) {
  const i = (sorted.length - 1) * p, a = Math.floor(i), b = Math.ceil(i);
  return sorted[a] + (sorted[b] - sorted[a]) * (i - a);
}

function robustSigma(sorted) {
  const n = sorted.length; if (n < 2) return 0;
  let m = 0; for (const v of sorted) m += v; m /= n;
  let v2 = 0; for (const v of sorted) v2 += (v - m) ** 2;
  const sd = Math.sqrt(v2 / (n - 1)), iqr = (quantile(sorted, 0.75) - quantile(sorted, 0.25)) / 1.349;
  return iqr > 0 ? Math.min(sd, iqr) : sd;
}

function kernel(sb) {  // normalised Gaussian kernel, width sb in bins
  if (!(sb > 0.3)) return [1];
  const r = Math.ceil(3 * sb), k = []; let t = 0;
  for (let i = -r; i <= r; i++) { const w = Math.exp(-0.5 * (i / sb) ** 2); k.push(w); t += w; }
  return k.map(w => w / t);
}

function blur1(h, nb, k, stride = 1, off = 0) {  // 1-D convolution along a strided line, zero padded
  const r = (k.length - 1) / 2, tmp = new Float64Array(nb);
  for (let i = 0; i < nb; i++) { let s = 0; for (let j = -r; j <= r; j++) { const q = i + j; if (q >= 0 && q < nb) s += h[off + q * stride] * k[j + r]; } tmp[i] = s; }
  for (let i = 0; i < nb; i++) h[off + i * stride] = tmp[i];
}

function hpdLevels(h, fracs) {  // density thresholds enclosing the given mass fractions
  const v = Float64Array.from(h).sort().reverse(); let tot = 0; for (const x of v) tot += x;
  const out = []; let c = 0, i = 0;
  for (const f of fracs) { while (i < v.length && c < f * tot) c += v[i++]; out.push(v[Math.max(0, i - 1)]); }
  return out;
}

function marchingSquares(h, nb, L) {  // contour segments in bin-centre coordinates
  const segs = [], at = (x, y) => h[y * nb + x];
  const lerp = (x0, y0, x1, y1) => { const a = at(x0, y0), b = at(x1, y1), t = (L - a) / (b - a); return [x0 + (x1 - x0) * t, y0 + (y1 - y0) * t]; };
  for (let y = 0; y < nb - 1; y++) for (let x = 0; x < nb - 1; x++) {
    const c = (at(x, y) >= L) | ((at(x + 1, y) >= L) << 1) | ((at(x + 1, y + 1) >= L) << 2) | ((at(x, y + 1) >= L) << 3);
    if (c === 0 || c === 15) continue;
    const B = () => lerp(x, y, x + 1, y), R = () => lerp(x + 1, y, x + 1, y + 1), T = () => lerp(x, y + 1, x + 1, y + 1), Lf = () => lerp(x, y, x, y + 1);
    switch (c) {
      case 1: case 14: segs.push([Lf(), B()]); break;
      case 2: case 13: segs.push([B(), R()]); break;
      case 3: case 12: segs.push([Lf(), R()]); break;
      case 4: case 11: segs.push([R(), T()]); break;
      case 6: case 9: segs.push([B(), T()]); break;
      case 7: case 8: segs.push([Lf(), T()]); break;
      case 5: segs.push([Lf(), T()], [B(), R()]); break;
      case 10: segs.push([Lf(), B()], [R(), T()]); break;
    }
  }
  return segs;
}

function niceTicks(lo, hi, n) {
  const span = hi - lo; if (!(span > 0)) return { ticks: [lo], step: 1 };
  const raw = span / n, mag = Math.pow(10, Math.floor(Math.log10(raw)));
  const step = [1, 2, 2.5, 5, 10].map(m => m * mag).find(s => span / s <= n) || 10 * mag;
  const ticks = []; for (let t = Math.ceil(lo / step) * step; t <= hi + 1e-12 * Math.abs(hi); t += step) ticks.push(+t.toPrecision(12));
  return { ticks, step };
}

function tickFmt(step) {  // enough decimals to separate neighbouring ticks
  const d = Math.max(0, Math.min(6, -Math.floor(Math.log10(step) + 1e-9) + (/^2\.5/.test(step.toExponential()) ? 1 : 0)));
  return (t) => (Math.abs(t) < step * 1e-6 ? 0 : t).toFixed(d).replace('-', '−');
}

export function errDecimals(lo, hi) {  // two significant figures on the smaller error
  const e = Math.min(Math.abs(lo), Math.abs(hi));
  if (!(e > 0)) return 2;
  return Math.max(0, Math.min(6, 1 - Math.floor(Math.log10(e))));
}

export function drawCorner(canvas, cols, opts = {}) {
  // cols: [{label, data: Float32Array, pct: [p16, p50, p84] (optional, exact)}]
  const smooth = opts.smooth !== false;
  const nb = smooth ? 64 : (opts.bins || 28);
  const dpr = window.devicePixelRatio || 1;
  const n = cols.length, padL = 60, padB = 60, padT = 28, gap = 8, padR = 8;
  const W = canvas.clientWidth;
  const cell = (W - padL - padR - gap * (n - 1)) / n, H = padT + n * cell + gap * (n - 1) + padB;
  canvas.width = W * dpr; canvas.height = H * dpr; canvas.style.height = H + 'px';
  const g = canvas.getContext('2d'); g.setTransform(dpr, 0, 0, dpr, 0, 0);
  g.clearRect(0, 0, W, H);
  const ink = css('--ink'), muted = css('--muted'), accent = css('--accent'), grid = css('--rule');
  const mono = css('--font-mono'), sans = css('--font-sans');
  const ramp = (opts.ramp || ['rgb(220,220,220)', 'rgb(40,40,40)']).map(c => c.match(/\d+/g).slice(0, 3).map(Number));
  const accentRGB = accent.startsWith('#') ? [1, 3, 5].map(k => parseInt(accent.slice(k, k + 2), 16)) : accent.match(/\d+/g).slice(0, 3).map(Number);
  const off = document.createElement('canvas');

  const sorted = cols.map(c => Float32Array.from(c.data).filter(Number.isFinite).sort());
  const ranges = sorted.map(s => {
    if (!s.length) return [0, 1];
    // central 99 % plus a 25 % margin, never beyond the actual extremes: one stray draw cannot squash the plot
    const q0 = quantile(s, 0.005), q1 = quantile(s, 0.995), m = 0.25 * (q1 - q0);
    let a = Math.max(s[0], q0 - m), b = Math.min(s[s.length - 1], q1 + m);
    if (b <= a) { const d = Math.abs(a) * 0.01 + 1e-6; a -= d; b += d; }
    const pad = 0.04 * (b - a); return [a - pad, b + pad];
  });
  const pcts = cols.map((c, k) => (c.pct && c.pct.every(Number.isFinite)) ? c.pct
    : sorted[k].length ? [0.16, 0.5, 0.84].map(p => quantile(sorted[k], p)) : [NaN, NaN, NaN]);
  const tick = ranges.map(([a, b]) => { const t = niceTicks(a, b, cell > 130 ? 6 : 4); return { ...t, fmt: tickFmt(t.step) }; });

  // Scott's rule with the effective sample size (draws repeat after importance resampling)
  const neff = Math.max(5, Math.min(opts.neff || 400, cols[0].data.length));
  const bw = (d, dim) => robustSigma(sorted[d]) * Math.pow(neff, -1 / (dim + 4)) / ((ranges[d][1] - ranges[d][0]) / nb);
  const x0 = (j) => padL + j * (cell + gap), y0 = (i) => padT + i * (cell + gap);
  g.lineWidth = 1;

  for (let i = 0; i < n; i++) for (let j = 0; j <= i; j++) {
    const X = x0(j), Y = y0(i), [ax, bx] = ranges[j];
    const xpix = (v) => X + (v - ax) / (bx - ax) * cell;
    if (i === j) {
      const h = new Float64Array(nb), d = cols[j].data;
      for (const v of d) { const k = Math.floor((v - ax) / (bx - ax) * nb); if (k >= 0 && k < nb) h[k]++; }
      if (smooth) blur1(h, nb, kernel(bw(j, 1)));
      let m = 0; for (const v of h) if (v > m) m = v; m = m || 1;
      g.fillStyle = accent + '33'; g.strokeStyle = accent; g.lineWidth = 1.4;
      g.beginPath(); g.moveTo(X, Y + cell);
      for (let k = 0; k < nb; k++) {
        const yy = Y + cell - (h[k] / m) * (cell - 6);
        if (smooth) g.lineTo(X + (k + 0.5) * cell / nb, yy); else { g.lineTo(X + k * cell / nb, yy); g.lineTo(X + (k + 1) * cell / nb, yy); }
      }
      g.lineTo(X + cell, Y + cell); g.closePath(); g.fill(); g.stroke(); g.lineWidth = 1;
      const [p16, p50, p84] = pcts[j];
      for (const [v, dash] of [[p16, [3, 3]], [p50, []], [p84, [3, 3]]]) {
        if (!Number.isFinite(v)) continue;
        g.setLineDash(dash); g.strokeStyle = ink; g.beginPath(); g.moveTo(xpix(v), Y + 2); g.lineTo(xpix(v), Y + cell); g.stroke();
      }
      g.setLineDash([]);
      // title: p50^{+..}_{-..}
      if (Number.isFinite(p50)) {
        const ep = p84 - p50, em = p50 - p16, dd = errDecimals(em, ep);
        const main = p50.toFixed(dd).replace('-', '−'), sup = '+' + ep.toFixed(dd), sub = '−' + em.toFixed(dd);
        g.font = `500 12px ${mono}`; const wm = g.measureText(main).width;
        g.font = `10px ${mono}`; const ws = Math.max(g.measureText(sup).width, g.measureText(sub).width);
        const tx = X + cell / 2 - (wm + 2 + ws) / 2, ty = Y - 9;
        g.textAlign = 'left'; g.textBaseline = 'alphabetic'; g.fillStyle = ink;
        g.font = `500 12px ${mono}`; g.fillText(main, tx, ty);
        g.font = `10px ${mono}`; g.fillText(sup, tx + wm + 2, ty - 6); g.fillText(sub, tx + wm + 2, ty + 5);
      }
    } else {
      const [ay, by] = ranges[i];
      const h = new Float64Array(nb * nb), dx = cols[j].data, dy = cols[i].data;
      for (let t = 0; t < dx.length; t++) {
        const kx = Math.floor((dx[t] - ax) / (bx - ax) * nb), ky = Math.floor((dy[t] - ay) / (by - ay) * nb);
        if (kx >= 0 && kx < nb && ky >= 0 && ky < nb) h[ky * nb + kx]++;
      }
      const cw = cell / nb, PX = (k) => X + (k + 0.5) * cw, PY = (k) => Y + cell - (k + 0.5) * cw;
      if (smooth) {
        const kx = kernel(bw(j, 2)), ky = kernel(bw(i, 2));
        for (let r = 0; r < nb; r++) blur1(h, nb, kx, 1, r * nb);
        for (let c = 0; c < nb; c++) blur1(h, nb, ky, nb, c);
        const lev = hpdLevels(h, LEVELS);
        const img = new ImageData(nb, nb), px = img.data, tint = [accentRGB.concat(45), accentRGB.concat(100)];
        for (let ky = 0; ky < nb; ky++) for (let kx = 0; kx < nb; kx++) {
          const v = h[ky * nb + kx], t = v >= lev[0] ? tint[1] : v >= lev[1] ? tint[0] : null; if (!t) continue;
          const o = 4 * ((nb - 1 - ky) * nb + kx); px[o] = t[0]; px[o + 1] = t[1]; px[o + 2] = t[2]; px[o + 3] = t[3];
        }
        off.width = nb; off.height = nb; off.getContext('2d').putImageData(img, 0, 0);
        g.imageSmoothingEnabled = true; g.drawImage(off, X + cw / 2, Y + cw / 2, cell - cw, cell - cw);
        g.fillStyle = muted;  // draws outside the outer contour
        for (let t = 0; t < dx.length; t++) {
          const fx = (dx[t] - ax) / (bx - ax) * nb - 0.5, fy = (dy[t] - ay) / (by - ay) * nb - 0.5;
          const kx = Math.round(fx), ky = Math.round(fy);
          if (kx < 0 || kx >= nb || ky < 0 || ky >= nb || h[ky * nb + kx] >= lev[1]) continue;
          g.fillRect(PX(fx) - 0.75, PY(fy) - 0.75, 1.5, 1.5);
        }
        g.strokeStyle = accent;
        for (const [li, L] of lev.entries()) {
          g.lineWidth = li === 0 ? 1.4 : 1.0; g.beginPath();
          for (const [a, b] of marchingSquares(h, nb, L)) { g.moveTo(PX(a[0]), PY(a[1])); g.lineTo(PX(b[0]), PY(b[1])); }
          g.stroke();
        }
        g.lineWidth = 1;
      } else {
        let m = 0; for (const v of h) if (v > m) m = v; m = m || 1;
        const img = new ImageData(nb, nb), px = img.data;
        for (let ky = 0; ky < nb; ky++) for (let kx = 0; kx < nb; kx++) {
          const v = h[ky * nb + kx]; if (!(v > 0)) continue;
          const c = ramp[Math.min(ramp.length - 1, Math.floor(Math.sqrt(v / m) * (ramp.length - 1)))];
          const o = 4 * ((nb - 1 - ky) * nb + kx); px[o] = c[0]; px[o + 1] = c[1]; px[o + 2] = c[2]; px[o + 3] = 255;
        }
        off.width = nb; off.height = nb; off.getContext('2d').putImageData(img, 0, 0);
        g.imageSmoothingEnabled = false; g.drawImage(off, X, Y, cell, cell);
      }
    }
    // frame + tick marks on every panel; labels on the outer edges
    g.strokeStyle = grid; g.strokeRect(X + 0.5, Y + 0.5, cell - 1, cell - 1);
    g.strokeStyle = muted; g.fillStyle = muted; g.font = `10px ${mono}`;
    const tx = tick[j];
    for (const t of tx.ticks) {
      const xx = xpix(t); if (xx < X + 1 || xx > X + cell - 1) continue;
      g.beginPath(); g.moveTo(xx, Y + cell); g.lineTo(xx, Y + cell - 4); g.stroke();
      if (i === n - 1 && xx > X + 0.1 * cell && xx < X + 0.94 * cell) {  // keep labels clear of the neighbours'
        g.save(); g.translate(xx, Y + cell + 6); g.rotate(-0.7); g.textAlign = 'right'; g.textBaseline = 'middle';
        g.fillText(tx.fmt(t), 0, 0); g.restore();
        g.beginPath(); g.moveTo(xx, Y + cell); g.lineTo(xx, Y + cell + 3); g.stroke();
      }
    }
    if (i !== j) {
      const ty = tick[i], [ay, by] = ranges[i];
      for (const t of ty.ticks) {
        const yy = Y + cell - (t - ay) / (by - ay) * cell; if (yy < Y + 1 || yy > Y + cell - 1) continue;
        g.beginPath(); g.moveTo(X, yy); g.lineTo(X + 4, yy); g.stroke();
        if (j === 0 && yy > Y + 6 && yy < Y + cell - 6) {
          g.textAlign = 'right'; g.textBaseline = 'middle'; g.fillText(ty.fmt(t), X - 5, yy);
          g.beginPath(); g.moveTo(X - 3, yy); g.lineTo(X, yy); g.stroke();
        }
      }
    }
    if (i === n - 1) {
      g.fillStyle = ink; g.font = `11px ${sans}`; g.textAlign = 'center'; g.textBaseline = 'alphabetic';
      g.fillText(cols[j].label, X + cell / 2, H - 6);
    }
    if (j === 0 && i > 0) {
      g.save(); g.translate(11, Y + cell / 2); g.rotate(-Math.PI / 2); g.textAlign = 'center'; g.textBaseline = 'middle';
      g.fillStyle = ink; g.font = `11px ${sans}`; g.fillText(cols[i].label, 0, 0); g.restore();
    }
  }
}
