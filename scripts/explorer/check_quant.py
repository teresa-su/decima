"""Compare quantised records against float32 samples.h5.

usage: python check_quant.py RAW_DIR DATA8_DIR DATA4_DIR OUT_DIR [--n 10000]   (dirs made by pack.py)
Reports percentile shifts in units of the star's (p84-p16)/2, and the total-variation distance of 20x20 2-D
histograms (decoded vs original) against the TV between two random halves of the original (pure sampling noise).
"""
import argparse, json, os
import numpy as np, h5py
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pack import STORED, dequantise, unpack_nibbles

LABELS = ['[Fe/H]$_{init}$', r'[$\alpha$/Fe]$_{init}$', 'log age', 'EEP', 'log d/pc', '$A_0$']


def load(data, bits, rows):
    m = json.load(open(os.path.join(data, 'meta.json'))); assert m['bits'] == bits
    R, H, NQ, K = m['record_bytes'], m['header_bytes'], len(m['stored']), m['n_keep']
    mm = np.memmap(os.path.join(data, m['records']), np.uint8, 'r').reshape(-1, R)
    r = np.asarray(mm[rows])
    sid = r[:, :8].copy().view('<i8')[:, 0]
    lo = r[:, 8:8 + 4 * NQ].copy().view('<f4')
    hi = r[:, 8 + 4 * NQ:8 + 8 * NQ].copy().view('<f4')
    q = r[:, H:H + NQ * K * bits // 8]
    if bits == 4: q = unpack_nibbles(q)
    return sid, dequantise(lo, hi, q.reshape(-1, NQ, K), bits), (hi - lo) / ((1 << bits) - 1)


def orig(raw, rows):
    h5 = h5py.File(os.path.join(raw, 'samples.h5'), 'r')
    names = [n.decode() if isinstance(n, bytes) else str(n) for n in h5['quantity_names'][:]]
    c = {n: i for i, n in enumerate(names)}
    x = np.stack([h5['samples'][int(i)] for i in rows])  # (n, K, 7), sorted rows
    st = np.stack([x[..., c['feh_init']], x[..., c['alpha_fe_init']], x[..., c['log_age']], x[..., c['eep']],
                   np.log10(x[..., c['distance']]), x[..., c['A0']]], axis=1)
    return h5['id'][:][rows], st


def tv2d(a, b, ref, i, j, nb=20):
    rx = np.nanpercentile(ref[i], [0, 100]); ry = np.nanpercentile(ref[j], [0, 100])
    if not (rx[1] > rx[0] and ry[1] > ry[0]): return np.nan
    ha = np.histogram2d(a[i], a[j], nb, [rx, ry])[0]; hb = np.histogram2d(b[i], b[j], nb, [rx, ry])[0]
    return 0.5 * np.abs(ha / ha.sum() - hb / hb.sum()).sum()


def corner(ax, x, col, nb=30, rng=None):
    n = x.shape[0]
    for i in range(n):
        for j in range(n):
            a = ax[i, j]
            if j > i: a.set_visible(False); continue
            if i == j:
                a.hist(x[i], nb, range=rng[i], histtype='step', color=col, density=True)
            else:
                a.hist2d(x[j], x[i], nb, [rng[j], rng[i]], cmap='Greys')
            a.set_xticks([]); a.set_yticks([])
            if i == n - 1: a.set_xlabel(LABELS[j], fontsize=7)
            if j == 0 and i > 0: a.set_ylabel(LABELS[i], fontsize=7)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('raw'); ap.add_argument('data8'); ap.add_argument('data4'); ap.add_argument('out')
    ap.add_argument('--n', type=int, default=10000)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    N = json.load(open(os.path.join(a.data8, 'meta.json')))['N']
    rng = np.random.default_rng(1)
    rows = np.sort(rng.choice(N, a.n, replace=False))
    ids, x0 = orig(a.raw, rows)
    ok = np.all(np.isfinite(x0), axis=(1, 2))
    lines = [f'{a.n} random stars, {ok.sum()} with finite samples\n']
    res = {}
    for bits in (8, 4):
        sid, xd, step = load(a.data8 if bits == 8 else a.data4, bits, rows)
        assert np.array_equal(sid, ids)
        if bits == 4:  # uniform dither within the code bin on decode
            xd = xd + (rng.random(xd.shape) - 0.5) * step[..., None]
        res[bits] = xd
        p0 = np.percentile(x0[ok], [5, 16, 50, 84, 95], axis=2)
        p1 = np.percentile(xd[ok], [5, 16, 50, 84, 95], axis=2)
        sig = 0.5 * (p0[3] - p0[1]); sig = np.where(sig > 0, sig, np.nan)
        lines.append(f'--- {bits}-bit: |percentile shift| / sigma, median / 99th pct / max ---')
        for k, qn in enumerate(STORED):
            d = np.abs(p1[:, :, k] - p0[:, :, k]) / sig[:, k]
            lines.append(f'  {qn:14s} ' + '  '.join(f'p{p}: {np.nanmedian(d[m]):.4f}/{np.nanpercentile(d[m], 99):.3f}/{np.nanmax(d[m]):.2f}'
                                                    for m, p in enumerate([5, 16, 50, 84, 95])))
    # 2-D TV for a few pairs, 1000 stars
    pairs = [(2, 0), (2, 4), (4, 5), (2, 3), (0, 1)]
    sub = np.where(ok)[0][:1000]
    lines.append('--- 2-D TV distance (20x20 bins) median over 1000 stars: noise(halves) | 8-bit | 4-bit ---')
    for i, j in pairs:
        tn = np.nanmedian([tv2d(x0[s][:, ::2], x0[s][:, 1::2], x0[s], i, j) for s in sub])
        t8 = np.nanmedian([tv2d(res[8][s], x0[s], x0[s], i, j) for s in sub])
        t4 = np.nanmedian([tv2d(res[4][s], x0[s], x0[s], i, j) for s in sub])
        lines.append(f'  {STORED[i]} x {STORED[j]}: {tn:.3f} | {t8:.3f} | {t4:.3f}')
    txt = '\n'.join(lines); print(txt)
    open(os.path.join(a.out, 'check_quant.txt'), 'w').write(txt + '\n')
    # corner plots for 3 stars
    for s in np.where(ok)[0][[0, 7, 23]]:
        fig, axs = plt.subplots(6, 18, figsize=(18, 6.4))
        r = [(x0[s][k].min(), x0[s][k].max() + 1e-9) for k in range(6)]
        for b, (xx, t) in enumerate([(x0[s], 'float32'), (res[8][s], '8-bit'), (res[4][s], '4-bit + dither')]):
            corner(axs[:, 6 * b:6 * b + 6], xx, 'k', rng=r)
            axs[0, 6 * b].set_title(t, fontsize=10, loc='left')
        fig.suptitle(f'Gaia DR3 {ids[s]}', fontsize=10)
        fig.savefig(os.path.join(a.out, f'corner_{ids[s]}.png'), dpi=110); plt.close(fig)


if __name__ == '__main__':
    main()
