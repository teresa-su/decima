// Orbit integration in a tabulated axisymmetric potential (make_potential_grid.py). No DOM use: runs in node too.
// Units: kpc, km/s; time unit kpc/(km/s) = 977.79 Myr.

export const TIME_UNIT_MYR = 977.79;
const K = 4.740470463533348;  // km/s per (mas/yr kpc)

export class GridPotential {
  constructor(meta, buf) {
    Object.assign(this, meta);
    const n = meta.nR * meta.nz;
    const a = new Float32Array(buf);
    this.phi = a.subarray(0, n); this.FR = a.subarray(n, 2 * n); this.Fz = a.subarray(2 * n, 3 * n);
    this.dsR = meta.sR_max / (meta.nR - 1); this.dsz = meta.sz_max / (meta.nz - 1);
    this.Rmax = meta.R_S * Math.sinh(meta.sR_max); this.Zmax = meta.Z_S * Math.sinh(meta.sz_max);
  }
  static async load(prefix) {
    const [m, b] = await Promise.all([fetch(prefix + '.json'), fetch(prefix + '.bin')]);
    return new GridPotential(await m.json(), await b.arrayBuffer());
  }
  _cell(R, z) {
    const fi = Math.asinh(R / this.R_S) / this.dsR, fj = Math.asinh(Math.abs(z) / this.Z_S) / this.dsz;
    const i = Math.min(this.nR - 2, Math.floor(fi)), j = Math.min(this.nz - 2, Math.floor(fj));
    return [i, j, fi - i, fj - j];
  }
  _lerp(A, i, j, t, u) {
    const n = this.nR, a = j * n + i;
    return A[a] * (1 - t) * (1 - u) + A[a + 1] * t * (1 - u) + A[a + n] * (1 - t) * u + A[a + n + 1] * t * u;
  }
  force(x, y, z) {  // returns [Fx, Fy, Fz]
    const R = Math.hypot(x, y);
    if (R >= this.Rmax || Math.abs(z) >= this.Zmax) {  // point mass outside the grid
      const r = Math.hypot(R, z), f = -this.GM_outside / (r * r * r);
      return [f * x, f * y, f * z];
    }
    const [i, j, t, u] = this._cell(R, z);
    const FR = this._lerp(this.FR, i, j, t, u), Fz = Math.sign(z) * this._lerp(this.Fz, i, j, t, u);
    return R > 0 ? [FR * x / R, FR * y / R, Fz] : [0, 0, Fz];
  }
  potential(x, y, z) {
    const R = Math.hypot(x, y);
    if (R >= this.Rmax || Math.abs(z) >= this.Zmax) return -this.GM_outside / Math.hypot(R, z);
    const [i, j, t, u] = this._cell(R, z);
    return this._lerp(this.phi, i, j, t, u);
  }
}

// Heliocentric observables -> Galactocentric phase space [X, Y, Z, vX, vY, vZ] (frame of add_kinematics.py).
export function phaseSpace(ra, dec, dKpc, pmra, pmdec, rv, kin) {
  const a = ra * Math.PI / 180, b = dec * Math.PI / 180;
  const rh = [Math.cos(b) * Math.cos(a), Math.cos(b) * Math.sin(a), Math.sin(b)];
  const ea = [-Math.sin(a), Math.cos(a), 0], ed = [-Math.sin(b) * Math.cos(a), -Math.sin(b) * Math.sin(a), Math.cos(b)];
  const p = rh.map(c => dKpc * c), v = rh.map((c, k) => rv * c + K * dKpc * (pmra * ea[k] + pmdec * ed[k]));
  const A = kin.icrs_to_gal, rot = (w) => [0, 1, 2].map(k => w[0] * A[0][k] + w[1] * A[1][k] + w[2] * A[2][k]);
  const pg = rot(p), vg = rot(v), vs = kin.v_sun_kms;
  return [pg[0] - kin.R0_kpc, pg[1], pg[2] + kin.z_sun_kpc, vg[0] + vs[0], vg[1] + vs[1], vg[2] + vs[2]];
}

// Leapfrog (kick-drift-kick), step min(dtMax, eta r/|v|). Returns {xyz: Float32Array (n*3), t, dE} with <= nOut points.
export function integrate(pot, w0, tGyr, { dtMaxMyr = 0.5, eta = 0.01, nOut = 3000 } = {}) {
  let [x, y, z, vx, vy, vz] = w0;
  const T = tGyr * 1000 / TIME_UNIT_MYR, dtMax = dtMaxMyr / TIME_UNIT_MYR;
  const E0 = 0.5 * (vx * vx + vy * vy + vz * vz) + pot.potential(x, y, z);
  const out = new Float32Array(3 * (nOut + 1)); let n = 0, t = 0, nextOut = 0;
  const outEvery = T / nOut;
  let [fx, fy, fz] = pot.force(x, y, z);
  let steps = 0;
  while (t < T && steps < 2e6) {
    if (t >= nextOut && n <= nOut) { out[3 * n] = x; out[3 * n + 1] = y; out[3 * n + 2] = z; n++; nextOut += outEvery; }
    const r = Math.hypot(x, y, z), v = Math.hypot(vx, vy, vz);
    const dt = Math.min(dtMax, Math.max(1e-7, eta * r / Math.max(v, 1e-3)), T - t + 1e-12);
    vx += 0.5 * dt * fx; vy += 0.5 * dt * fy; vz += 0.5 * dt * fz;
    x += dt * vx; y += dt * vy; z += dt * vz;
    [fx, fy, fz] = pot.force(x, y, z);
    vx += 0.5 * dt * fx; vy += 0.5 * dt * fy; vz += 0.5 * dt * fz;
    t += dt; steps++;
  }
  const E1 = 0.5 * (vx * vx + vy * vy + vz * vz) + pot.potential(x, y, z);
  return { xyz: out.subarray(0, 3 * n), n, E0, dE: (E1 - E0) / Math.abs(E0), steps };
}

export function orbitStats(xyz) {
  let peri = Infinity, apo = 0, zmax = 0;
  for (let k = 0; k < xyz.length; k += 3) {
    const r = Math.hypot(xyz[k], xyz[k + 1], xyz[k + 2]);
    if (r < peri) peri = r; if (r > apo) apo = r; zmax = Math.max(zmax, Math.abs(xyz[k + 2]));
  }
  return { peri, apo, zmax, ecc: (apo - peri) / (apo + peri) };
}

// Small seeded RNG (mulberry32) + Box-Muller, so a shared link shows the same orbit draws.
export function rng(seed) {
  let a = seed >>> 0;
  const u = () => { a |= 0; a = a + 0x6D2B79F5 | 0; let t = Math.imul(a ^ a >>> 15, 1 | a); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; };
  return { u, normal: () => Math.sqrt(-2 * Math.log(u() + 1e-12)) * Math.cos(2 * Math.PI * u()) };
}
