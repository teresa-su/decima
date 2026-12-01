"""Tabulate an axisymmetric agama potential for in-browser orbit integration.

Grid in (R, |z|) with asinh spacing: s_R = asinh(R / R_S), s_z = asinh(|z| / Z_S), uniform in s. Stores Phi, F_R, F_z
(float32, (nz, nR) row-major) in OUT.bin and the layout in OUT.json. Outside the grid the page uses a point mass with
GM from the grid edge. Units: kpc, km/s (time unit kpc/(km/s) = 977.79 Myr).

usage: python make_potential_grid.py OUT_PREFIX [--file McMillan17.ini]
"""
import argparse, json, os
import numpy as np
import agama

R_S, Z_S, R_MAX, Z_MAX, NR, NZ = 0.5, 0.1, 250.0, 250.0, 256, 256


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out')
    ap.add_argument('--file', default=os.path.join(os.path.dirname(agama.__file__), 'data', 'McMillan17.ini'))
    a = ap.parse_args()
    agama.setUnits(mass=1, length=1, velocity=1)
    pot = agama.Potential(a.file)
    sR = np.linspace(0, np.arcsinh(R_MAX / R_S), NR); R = R_S * np.sinh(sR)
    sz = np.linspace(0, np.arcsinh(Z_MAX / Z_S), NZ); z = Z_S * np.sinh(sz)
    RR, ZZ = np.meshgrid(R, z)  # (nz, nR)
    xyz = np.stack([RR.ravel(), np.zeros(RR.size), ZZ.ravel()], 1)
    phi = pot.potential(xyz).reshape(RR.shape)
    f = pot.force(xyz)
    FR, Fz = f[:, 0].reshape(RR.shape), f[:, 2].reshape(RR.shape)
    FR[:, 0] = 0.0  # exactly on the axis
    GM = -FR[0, -1] * R[-1] ** 2  # point-mass continuation outside the grid
    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
    np.stack([phi, FR, Fz]).astype('<f4').tofile(a.out + '.bin')
    json.dump(dict(name='McMillan (2017)', source=os.path.basename(a.file), units='kpc, km/s; time unit 977.79 Myr',
                   R_S=R_S, Z_S=Z_S, nR=NR, nz=NZ, sR_max=float(sR[-1]), sz_max=float(sz[-1]), GM_outside=float(GM),
                   layout='float32 [Phi, F_R, F_z], each (nz, nR) row-major, z >= 0 (F_z odd in z)'),
              open(a.out + '.json', 'w'), indent=1)

    # accuracy of bilinear interpolation in (s_R, s_z) at random points, vs agama
    rng = np.random.default_rng(1)
    pts = np.stack([np.exp(rng.uniform(np.log(0.1), np.log(100), 20000)), np.zeros(20000),
                    rng.normal(0, 1, 20000) * np.exp(rng.uniform(-3, 2, 20000))], 1)
    fi = interp(np.hypot(pts[:, 0], pts[:, 1]), pts[:, 2], phi, FR, Fz, sR, sz)
    f0 = pot.force(pts)
    err = np.hypot(fi[1] - f0[:, 0], fi[2] - f0[:, 2]) / np.hypot(f0[:, 0], f0[:, 2])
    print(f'wrote {a.out}.bin ({os.path.getsize(a.out + ".bin") / 1e6:.2f} MB); GM_outside {GM:.4g}; '
          f'force rel. error median {np.median(err):.1e}, 99th pct {np.percentile(err, 99):.1e}')


def interp(R, z, phi, FR, Fz, sR, sz):
    s1, s2 = np.arcsinh(R / R_S), np.arcsinh(np.abs(z) / Z_S)
    i = np.clip((s1 / sR[1]).astype(int), 0, len(sR) - 2); j = np.clip((s2 / sz[1]).astype(int), 0, len(sz) - 2)
    t, u = s1 / sR[1] - i, s2 / sz[1] - j
    f = lambda A: (A[j, i] * (1 - t) * (1 - u) + A[j, i + 1] * t * (1 - u) + A[j + 1, i] * (1 - t) * u + A[j + 1, i + 1] * t * u)
    return f(phi), f(FR), np.sign(z) * f(Fz)


if __name__ == '__main__':
    main()
