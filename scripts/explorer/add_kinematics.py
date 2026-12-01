"""Add Galactocentric kinematics to a packed dataset (site/data/<id>/): cat/<col>.f32 columns + meta.json entries.

For each star, N_MC posterior distance draws (the first draws of the packed record: they are iid) are paired with
draws of the proper motions (with their correlation) and the radial velocity, then transformed to the
Galactocentric frame. Each quantity's median and (p84 - p16)/2 are stored.

Frame: McMillan (2017) potential (agama data/McMillan17.ini); R0 = 8.21 kpc, z_sun = 20.8 pc,
v_sun = (U, V + v_c, W) = (11.1, 12.24 + 233.1, 7.25) km/s (Schoenrich+10, McMillan 2017 v_c).
Signs: x from the Sun towards the Galactic centre is negative X (Sun at X = -R0); vR > 0 outwards;
vphi > 0 and Lz = R vphi > 0 for prograde (Galactic-rotation) orbits. E in km^2 s^-2.
RV: APOGEE v_rad (Astra; error 0.5 km/s where Astra gives 0), else Gaia DR3 radial_velocity; stars with neither get NaN kinematics.

usage: python add_kinematics.py DATASET_DIR KIN.fits [--nmc 100]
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
NAMES = ['R', 'vR', 'vphi', 'vz', 'Lz', 'E']


def icrs_to_gal():
    """3x3 rotation taking ICRS cartesian to Galactic cartesian (heliocentric), from astropy."""
    e = np.eye(3)
    g = SkyCoord(x=e[0], y=e[1], z=e[2], representation_type='cartesian', frame='icrs').transform_to(Galactic())
    g.representation_type = 'cartesian'
    M = np.stack([g.cartesian.x.value, g.cartesian.y.value, g.cartesian.z.value])  # M[k, i] = Galactic k of ICRS e_i
    return M.T  # for row vectors: v_gal = v_icrs @ M.T


def kinematics(ra, dec, d_kpc, pmra, pmdec, rv, A, pot):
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
    return dict(R=R, vR=vR, vphi=vphi, vz=vZ, Lz=Lz, E=E)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('dataset'); ap.add_argument('kin'); ap.add_argument('--nmc', type=int, default=100)
    ap.add_argument('--chunk', type=int, default=20000)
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
    vrad, e_vrad = col('v_rad'), col('e_v_rad')
    grv, e_grv = col('radial_velocity'), col('radial_velocity_error')
    # Astra leaves e_v_rad = 0 for ~1/3 of stars (mostly single visits) although v_rad agrees with Gaia as well as
    # elsewhere: use v_rad with a conservative 0.5 km/s there (negligible next to distance and PM errors).
    use_ap = np.isfinite(vrad)
    use_g = ~use_ap & np.isfinite(grv) & np.isfinite(e_grv)
    RV = np.where(use_ap, vrad, np.where(use_g, grv, np.nan))
    e_ap = np.where(np.isfinite(e_vrad) & (e_vrad > 0), e_vrad, 0.5)
    ERV = np.where(use_ap, e_ap, np.where(use_g, e_grv, np.nan))
    SRC = np.where(use_ap, 1, np.where(use_g, 2, 0)).astype(np.float32)
    PMRA, EPMRA, PMDEC, EPMDEC, CORR = col('pmra'), col('pmra_error'), col('pmdec'), col('pmdec_error'), col('pmra_pmdec_corr')
    RVSCAT = col('std_v_rad')

    A = icrs_to_gal()
    agama.setUnits(mass=1, length=1, velocity=1)
    pot = agama.Potential(POT_FILE)
    rng = np.random.default_rng(7)
    out = {n: np.full(N, np.nan, np.float32) for n in NAMES}
    out.update({n + '_err': np.full(N, np.nan, np.float32) for n in NAMES})
    out['rv_src'] = np.zeros(N, np.float32); out['rv_scatter'] = np.full(N, np.nan, np.float32)
    out['vtot'] = np.full(N, np.nan, np.float32)
    OBS = ['pmra', 'pmdec', 'pmra_error', 'pmdec_error', 'pmra_pmdec_corr', 'rv', 'rv_error']  # for in-browser orbits
    out.update({n: np.full(N, np.nan, np.float32) for n in OBS})
    m = a.nmc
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
        z1, z2, z3 = rng.standard_normal((3, e - s, m))
        pa = pmra[:, None] + epmra[:, None] * z1
        pd_ = pmdec[:, None] + epmdec[:, None] * (corr[:, None] * z1 + np.sqrt(1 - corr[:, None] ** 2) * z2)
        rvs = rv[:, None] + erv[:, None] * z3
        k = kinematics(ra, dec, d_kpc, pa, pd_, rvs, A, pot)
        for n, v in k.items():
            p16, p50, p84 = np.nanpercentile(v, [16, 50, 84], axis=1) if np.isfinite(v).any() else (np.full(e - s, np.nan),) * 3
            out[n][s:e] = p50; out[n + '_err'][s:e] = 0.5 * (p84 - p16)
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
                              v_sun_kms=VSUN.tolist(), n_mc=m, rv='APOGEE v_rad (rv_src 1), else Gaia DR3 (2), none (0)',
                              signs='vphi, Lz > 0 prograde; vR > 0 outward; E in km^2/s^2',
                              uncertainty='median and (p84-p16)/2 over distance posterior x PM x RV draws',
                              icrs_to_gal=A.tolist(), potential_grid='data/potentials/mcmillan17')
    json.dump(meta, open(os.path.join(a.dataset, 'meta.json'), 'w'), indent=1)
    print(f'done {time.time() - t0:.0f}s; with kinematics: {np.isfinite(out["vphi"]).sum()} of {N}; '
          f'rv_src apogee {int((out["rv_src"] == 1).sum())}, gaia {int((out["rv_src"] == 2).sum())}')


if __name__ == '__main__':
    main()
