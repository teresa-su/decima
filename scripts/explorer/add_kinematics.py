"""Add Galactocentric kinematics to a packed dataset (site/data/<id>/): cat/<col>.f32 columns + meta.json entries.

For each star, N_MC posterior distance draws (the first draws of the packed record: they are iid) are paired with
draws of the proper motions (with their correlation) and the radial velocity, then transformed to the
Galactocentric frame. Each quantity's median and (p84 - p16)/2 are stored.

Frame: McMillan (2017) potential (agama data/McMillan17.ini); R0 = 8.21 kpc, z_sun = 20.8 pc,
v_sun = (U, V + v_c, W) = (11.1, 12.24 + 233.1, 7.25) km/s (Schoenrich+10, McMillan 2017 v_c).
Signs: x from the Sun towards the Galactic centre is negative X (Sun at X = -R0); vR > 0 outwards;
vphi > 0 and Lz = R vphi > 0 for prograde (Galactic-rotation) orbits. E in km^2 s^-2.
Actions J_R, J_z (kpc km/s; J_phi = Lz): agama Staeckel fudge in the same potential; unbound draws (E >= 0) -> NaN.
KIN.fits (generic; written by fetch_kin.py / kin_dr4.py): source_id (sorted), pmra, pmra_error, pmdec, pmdec_error,
pmra_pmdec_corr, rv, rv_error, rv_src, rv_scatter. Stars without RV get NaN kinematics.

--central: one point per star at DECIMA's median distance and the catalogue PM/RV (no MC, no _err columns).
usage: python add_kinematics.py DATASET_DIR KIN.fits [--nmc 100 | --central]
"""
import argparse, json, os, time
import numpy as np
from astropy.table import Table
from astropy.coordinates import SkyCoord, Galactic, Galactocentric, CartesianDifferential
import astropy.units as u
import agama

R0, ZSUN = 8.21, 0.0208
VSUN = np.array([11.1, 12.24 + 233.1, 7.25])
K = 4.740470463533348  # km/s per (mas/yr * kpc)
POT_FILE = os.path.join(os.path.dirname(agama.__file__), 'data', 'McMillan17.ini')
NAMES = ['R', 'vR', 'vphi', 'vz', 'Lz', 'E', 'JR', 'Jz']


def icrs_to_gal():
    """3x3 rotation taking ICRS cartesian to Galactic cartesian (heliocentric), from astropy."""
    e = np.eye(3)
    g = SkyCoord(x=e[0], y=e[1], z=e[2], representation_type='cartesian', frame='icrs').transform_to(Galactic())
    g.representation_type = 'cartesian'
    M = np.stack([g.cartesian.x.value, g.cartesian.y.value, g.cartesian.z.value])  # M[k, i] = Galactic k of ICRS e_i
    return M.T  # for row vectors: v_gal = v_icrs @ M.T


def kinematics(ra, dec, d_kpc, pmra, pmdec, rv, A, pot, af=None):
    """ra, dec (n,) deg; d_kpc, pmra, pmdec, rv (n, m). Returns dict of (n, m) arrays."""
    a, b = np.radians(ra)[:, None], np.radians(dec)[:, None]
    rhat = np.stack([np.cos(b) * np.cos(a), np.cos(b) * np.sin(a), np.sin(b) * np.ones_like(a)], -1)
    ea = np.stack([-np.sin(a), np.cos(a), np.zeros_like(a)], -1)
    ed = np.stack([-np.sin(b) * np.cos(a), -np.sin(b) * np.sin(a), np.cos(b)], -1)
    pos = d_kpc[..., None] * rhat                                                   # (n, m, 3) ICRS, kpc
    vel = rv[..., None] * rhat + K * d_kpc[..., None] * (pmra[..., None] * ea + pmdec[..., None] * ed)
    pos, vel = pos @ A, vel @ A                                                     # Galactic, heliocentric
    X, Y, Z = pos[..., 0] - R0, pos[..., 1], pos[..., 2] + ZSUN
    vX, vY, vZ = vel[..., 0] + VSUN[0], vel[..., 1] + VSUN[1], vel[..., 2] + VSUN[2]
    R = np.hypot(X, Y)
    vR = (X * vX + Y * vY) / R
    vphi = -(X * vY - Y * vX) / R
    Lz = R * vphi
    flat = np.stack([X, Y, Z], -1).reshape(-1, 3)
    ok = np.all(np.isfinite(flat), axis=1)
    phi = np.full(len(flat), np.nan); phi[ok] = pot.potential(flat[ok])
    E = 0.5 * (vX ** 2 + vY ** 2 + vZ ** 2) + phi.reshape(X.shape)
    out = dict(R=R, vR=vR, vphi=vphi, vz=vZ, Lz=Lz, E=E)
    if af is not None:
        xv = np.stack([X, Y, Z, vX, vY, vZ], -1).reshape(-1, 6)
        b = np.isfinite(xv).all(1) & (E.ravel() < 0)
        J = np.full((len(xv), 3), np.nan); J[b] = af(xv[b])
        J[np.isfinite(xv).all(1) & ~b] = np.inf          # unbound: counts against the median, not dropped
        out['JR'], out['Jz'] = J[:, 0].reshape(X.shape), J[:, 1].reshape(X.shape)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('dataset'); ap.add_argument('kin'); ap.add_argument('--nmc', type=int, default=100)
    ap.add_argument('--chunk', type=int, default=20000)
    ap.add_argument('--central', action='store_true')
    a = ap.parse_args()
    t0 = time.time()
    meta = json.load(open(os.path.join(a.dataset, 'meta.json')))
    N, Rb, H, NQ, KK = meta['N'], meta['record_bytes'], meta['header_bytes'], len(meta['stored']), meta['n_keep']
    assert meta['bits'] == 8
    kd = meta['stored'].index('log_distance')
    mm = np.memmap(os.path.join(a.dataset, meta['records']), np.uint8, 'r').reshape(N, Rb)
    ii = {n: i for i, n in enumerate(meta['info'])}

    T = Table.read(a.kin)
    ksid = np.asarray(T['source_id'], np.int64)
    col = lambda c: np.asarray(T[c], np.float64)
    assert np.all(np.diff(ksid) > 0)
    RV, ERV, SRC = col('rv'), col('rv_error'), col('rv_src').astype(np.float32)
    PMRA, EPMRA, PMDEC, EPMDEC, CORR = col('pmra'), col('pmra_error'), col('pmdec'), col('pmdec_error'), col('pmra_pmdec_corr')
    RVSCAT = col('rv_scatter')

    A = icrs_to_gal()
    agama.setUnits(mass=1, length=1, velocity=1)
    pot = agama.Potential(POT_FILE)
    af = agama.ActionFinder(pot)
    rng = np.random.default_rng(7)
    out = {n: np.full(N, np.nan, np.float32) for n in NAMES}
    if not a.central: out.update({n + '_err': np.full(N, np.nan, np.float32) for n in NAMES})
    out['rv_src'] = np.zeros(N, np.float32); out['rv_scatter'] = np.full(N, np.nan, np.float32)
    out['vtot'] = np.full(N, np.nan, np.float32)
    OBS = ['pmra', 'pmdec', 'pmra_error', 'pmdec_error', 'pmra_pmdec_corr', 'rv', 'rv_error']  # for in-browser orbits
    out.update({n: np.full(N, np.nan, np.float32) for n in OBS})
    m = 1 if a.central else a.nmc
    for s in range(0, N, a.chunk):
        e = min(N, s + a.chunk)
        r = np.asarray(mm[s:e])
        sid = r[:, :8].copy().view('<i8')[:, 0]
        j = np.searchsorted(ksid, sid).clip(0, len(ksid) - 1)
        hit = ksid[j] == sid
        lo = r[:, 8 + 4 * kd:12 + 4 * kd].copy().view('<f4')[:, 0].astype(np.float64)
        hi = r[:, 8 + 4 * (NQ + kd):12 + 4 * (NQ + kd)].copy().view('<f4')[:, 0].astype(np.float64)
        q = r[:, H + kd * KK:H + kd * KK + m].astype(np.float64)
        d_kpc = 10 ** (lo[:, None] + q * ((hi - lo)[:, None] / 255)) / 1e3
        info = r[:, 8 + 8 * NQ:H].copy().view('<f4')
        ra, dec = info[:, ii['in_ra']].astype(np.float64), info[:, ii['in_dec']].astype(np.float64)
        jj = np.where(hit, j, 0)
        nan = lambda x: np.where(hit, x[jj], np.nan)
        pmra, epmra, pmdec, epmdec, corr = nan(PMRA), nan(EPMRA), nan(PMDEC), nan(EPMDEC), np.nan_to_num(nan(CORR))
        rv, erv = nan(RV), nan(ERV)
        if a.central:
            d_kpc = info[:, ii['distance_p50']].astype(np.float64)[:, None] / 1e3
        z1, z2, z3 = np.zeros((3, e - s, m)) if a.central else rng.standard_normal((3, e - s, m))
        pa = pmra[:, None] + epmra[:, None] * z1
        pd_ = pmdec[:, None] + epmdec[:, None] * (corr[:, None] * z1 + np.sqrt(1 - corr[:, None] ** 2) * z2)
        rvs = rv[:, None] + erv[:, None] * z3
        k = kinematics(ra, dec, d_kpc, pa, pd_, rvs, A, pot, af)
        for n, v in k.items():
            if a.central:
                p50 = v[:, 0]
            else:
                p16, p50, p84 = np.nanpercentile(v, [16, 50, 84], axis=1) if np.isfinite(v).any() else (np.full(e - s, np.nan),) * 3
            out[n][s:e] = np.where(np.isfinite(p50), p50, np.nan)
            if not a.central:
                er = 0.5 * (p84 - p16); out[n + '_err'][s:e] = np.where(np.isfinite(er), er, np.nan)   # inf -> NaN
        out['vtot'][s:e] = np.nanmedian(np.sqrt(k['vR'] ** 2 + k['vphi'] ** 2 + k['vz'] ** 2), axis=1)
        out['rv_src'][s:e] = np.where(hit, SRC[jj], 0)
        out['rv_scatter'][s:e] = nan(RVSCAT)
        for n, v in zip(OBS, (pmra, epmra, pmdec, epmdec, corr, rv, erv)):
            out[n][s:e] = np.where(hit, v, np.nan)
        if (s // a.chunk) % 5 == 0:
            print(f'  {e}/{N}  {time.time() - t0:.0f}s', flush=True)

    # check against astropy for a few stars (median distance, no MC)
    sel = np.where(np.isfinite(out['vphi']))[0][:2000]
    rr = np.asarray(mm[sel]); info = rr[:, 8 + 8 * NQ:H].copy().view('<f4')
    j = np.searchsorted(ksid, rr[:, :8].copy().view('<i8')[:, 0])
    dist = info[:, ii['distance_p50']].astype(np.float64)
    c = SkyCoord(ra=info[:, ii['in_ra']] * u.deg, dec=info[:, ii['in_dec']] * u.deg, distance=dist * u.pc,
                 pm_ra_cosdec=PMRA[j] * u.mas / u.yr, pm_dec=PMDEC[j] * u.mas / u.yr, radial_velocity=RV[j] * u.km / u.s)
    gc = c.transform_to(Galactocentric(galcen_distance=R0 * u.kpc, z_sun=ZSUN * 1e3 * u.pc,
                                       galcen_v_sun=CartesianDifferential(VSUN * u.km / u.s)))
    X, Y = gc.x.to(u.kpc).value, gc.y.to(u.kpc).value
    vphi_ap = -(X * gc.v_y.value - Y * gc.v_x.value) / np.hypot(X, Y)
    kk = kinematics(info[:, ii['in_ra']].astype(float), info[:, ii['in_dec']].astype(float), dist[:, None] / 1e3,
                    PMRA[j][:, None], PMDEC[j][:, None], RV[j][:, None], A, pot)
    print(f'check vs astropy (2000 stars, median distance): max |dvphi| = {np.nanmax(np.abs(kk["vphi"][:, 0] - vphi_ap)):.3f} km/s '
          '(differences come only from neglecting the 0.15 deg tilt of the plane by z_sun)')

    for n, v in out.items():
        v.astype('<f4').tofile(os.path.join(a.dataset, 'cat', f'{n}.f32'))
    meta['cat'] = [c for c in meta['cat'] if c not in out] + list(out)
    meta['kinematics'] = dict(potential='McMillan (2017), agama McMillan17.ini', R0_kpc=R0, z_sun_kpc=ZSUN,
                              v_sun_kms=VSUN.tolist(), n_mc=0 if a.central else m, rv='rv_src: 1 APOGEE DR19 v_rad, 2 Gaia DR3, 3 Gaia DR4, 4 GALAH DR4, 5 LAMOST DR12, 0 none',
                              actions='JR, Jz [kpc km/s]: agama Staeckel fudge (ActionFinder), unbound draws NaN; Jphi = Lz',
                              signs='vphi, Lz > 0 prograde; vR > 0 outward; E in km^2/s^2',
                              uncertainty=('none: central values (median distance, catalogue PM/RV)' if a.central else
                                           'median and (p84-p16)/2 over distance posterior x PM x RV draws'),
                              icrs_to_gal=A.tolist(), potential_grid='potentials/mcmillan17')
    json.dump(meta, open(os.path.join(a.dataset, 'meta.json'), 'w'), indent=1)
    print(f'done {time.time() - t0:.0f}s; with kinematics: {np.isfinite(out["vphi"]).sum()} of {N}; '
          f'rv_src counts (0..5) {np.bincount(out["rv_src"].astype(int), minlength=6).tolist()}; '
          f'JR finite {int(np.isfinite(out["JR"]).sum())}')


if __name__ == '__main__':
    main()
