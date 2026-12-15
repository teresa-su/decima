"""Per-star linear-age posterior histograms for the population-age panel (sparse, 8-bit), plus DECIMA's marginal age prior.

agehist.bin : per star  u8 start | u8 len | u8 h[len]  (bins start..start+len-1; h scaled so max = 255, nonzero >= 1)
agehist.off : u32[N+1] byte offsets (row order = records.bin order)
agehist.json: bin edges (Gyr), prior mass per bin (DECIMA prior: flat box in log age x IMF dm/dEEP, on-isochrone)
usage: python pack_agehist.py RAW_DIR NALIVE_TXT OUT_DIR [--nbin 80 --amax 20]
RAW_DIR without samples.h5: a packed dataset folder; the 8-bit log_age draws of its records.bin are used
(checked on dr4/v1, 19,992 stars: median-age bin the same for 96%, within 1 bin for all).
"""
import argparse, json, os, time
import numpy as np, h5py

ap = argparse.ArgumentParser(); ap.add_argument('raw'); ap.add_argument('nalive'); ap.add_argument('out')
ap.add_argument('--nbin', type=int, default=80); ap.add_argument('--amax', type=float, default=20.0)
ap.add_argument('--chunk', type=int, default=20000)
a = ap.parse_args()
edges = np.linspace(0, a.amax, a.nbin + 1)

# marginal prior per linear-age bin: integral of n(log_age) d log_age over the bin
la, n = np.loadtxt(a.nalive, unpack=True)
fine = np.linspace(la[0], la[-1], 200001)
w = np.interp(fine, la, n) * np.gradient(fine)
b = np.clip(np.digitize(10 ** (fine - 9), edges) - 1, 0, a.nbin - 1)
prior = np.bincount(b, w, a.nbin); prior /= prior.sum()

if os.path.exists(os.path.join(a.raw, 'samples.h5')):
    h5 = h5py.File(os.path.join(a.raw, 'samples.h5'), 'r'); S = h5['samples']
    q = [x.decode() for x in h5['quantity_names'][:]]; ia = q.index('log_age')
    N, K, _ = S.shape
    log_age = lambda s, e: S[s:e, :, ia].astype(np.float64)
else:  # packed dataset: decode log_age from records.bin (layout in meta.json)
    m = json.load(open(os.path.join(a.raw, 'meta.json')))
    N, K, NQ, HB, ka = m['N'], m['n_keep'], len(m['stored']), m['header_bytes'], m['stored'].index('log_age')
    assert m['bits'] == 8
    mm = np.memmap(os.path.join(a.raw, m['records']), np.uint8, 'r').reshape(N, m['record_bytes'])
    def log_age(s, e):
        r = np.asarray(mm[s:e])
        lo = r[:, 8 + 4 * ka:12 + 4 * ka].copy().view('<f4').astype(np.float64)
        hi = r[:, 8 + 4 * (NQ + ka):12 + 4 * (NQ + ka)].copy().view('<f4').astype(np.float64)
        return lo + r[:, HB + ka * K:HB + (ka + 1) * K] * ((hi - lo) / 255)
off = np.zeros(N + 1, np.uint64); t0 = time.time()
with open(os.path.join(a.out, 'agehist.bin'), 'wb') as f:
    for s in range(0, N, a.chunk):
        e = min(N, s + a.chunk)
        age = 10 ** (log_age(s, e) - 9)
        bi = np.clip(np.floor(age / (a.amax / a.nbin)), 0, a.nbin - 1)
        bi = np.where(np.isfinite(age), bi, -1).astype(np.int64)
        rows = np.repeat(np.arange(e - s), K)
        ok = bi.ravel() >= 0
        H = np.zeros((e - s, a.nbin)); np.add.at(H, (rows[ok], bi.ravel()[ok]), 1.0)
        Hs = H.copy(); Hs[:, 1:] += 0.5 * H[:, :-1]; Hs[:, :-1] += 0.5 * H[:, 1:]   # light [1,2,1] smoothing
        mx = Hs.max(1, keepdims=True); mx[mx == 0] = 1
        Q = np.where(Hs > 0, np.maximum(1, np.rint(Hs / mx * 255)), 0).astype(np.uint8)
        nz = Q > 0; has = nz.any(1)
        st = np.where(has, nz.argmax(1), 0); en = np.where(has, a.nbin - nz[:, ::-1].argmax(1), 0)
        out = bytearray()
        for i in range(e - s):
            out += bytes((st[i], en[i] - st[i])) + Q[i, st[i]:en[i]].tobytes()
            off[s + i + 1] = off[s + i] + 2 + en[i] - st[i]
        f.write(out)
        if (s // a.chunk) % 5 == 0: print(f'{e}/{N} {time.time() - t0:.0f}s {off[e] / e:.1f} B/star', flush=True)
assert off[-1] < 2 ** 32
off.astype('<u4').tofile(os.path.join(a.out, 'agehist.off'))
json.dump(dict(edges=edges.tolist(), prior=prior.tolist(), N=int(N), n_keep=int(K),
               note='h_ib ~ posterior mass in bin b (8-bit, max=255); likelihood_ib ~ h_ib / prior_b'),
          open(os.path.join(a.out, 'agehist.json'), 'w'))
print('done', time.time() - t0, 'bytes', int(off[-1]))
