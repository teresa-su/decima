"""Pack DECIMA outputs into a static-site layout.

records.bin : one fixed-size little-endian record per star (row order = samples.h5 order)
  int64   source_id
  float32 lo[NQ], hi[NQ]            per-star affine range of each stored quantity
  float32 info[NI]                  full-precision summary + diagnostics + inputs (names in meta.json)
  uint8   q[NQ * NKEEP * bits / 8]  quantity-major; 4-bit packs two samples per byte (low nibble first)
cat/<col>.f32, cat/source_id_sorted.i64, cat/perm.u32 : display catalogue + id index
meta.json : layout and provenance

--no-samples packs a run without samples.h5 (summary only): records hold no samples (NQ = 0, n_keep = 0) and the
page shows no corner plot.

Pipeline: pack.py -> (add_kinematics.py) -> shuffle.py -> make_index.py (see README.md). OUT_DIR is a work directory;
shuffle.py writes the published copy.
usage: python pack.py RAW_DIR INPUT_FITS OUT_DIR --cols cols.json --name NAME [--description D] [--extra c1,c2]
       [--bits 8] [--nmax N] [--no-samples]
cols.json is DECIMA's own column mapping (DECIMA name -> input-table column), so every survey packs the same way.
"""
import argparse, json, os, time
import numpy as np, h5py
from astropy.table import Table
from astropy.io import fits
from astropy.coordinates import SkyCoord, Galactocentric
import astropy.units as u

STORED = ['feh_init', 'alpha_fe_init', 'log_age', 'eep', 'log_distance', 'A0']
PCT_Q = ['feh_init', 'alpha_fe_init', 'log_age', 'eep', 'age', 'distance', 'A0']
PCTS = [5, 16, 50, 84, 95]
DIAG = ['failed', 'uniform_fallback', 'ess_frac', 'ess_norm_stage1', 'frac_valid_samples_pre',
        'frac_colour_clipped', 'n_negative_extinction', 'par_valid', 'pseudo_mag_inflated', 'zero_point_applied']
BANDS = ['G', 'BP', 'RP', 'J', 'H', 'Ks']
INPUTS = ['teff', 'teff_error', 'logg', 'logg_error', 'feh', 'feh_error', 'alpha_fe', 'alpha_fe_error',
          'parallax', 'parallax_error', 'G', 'BP', 'RP', 'J', 'H', 'Ks', 'ra', 'dec']  # DECIMA input names


def info_names(extra=()):
    return ([f'{q}_p{p}' for q in PCT_Q for p in PCTS] + DIAG + ['bands_used_bits'] + ['in_' + c for c in INPUTS]
            + ['x_' + c for c in extra])


def quantise(x, bits):
    """x (n, NQ, K) -> lo, hi (n, NQ), q (n, NQ, K) uint8 codes in [0, 2^bits-1]."""
    L = (1 << bits) - 1
    lo = np.nanmin(x, axis=2)
    hi = np.nanmax(x, axis=2)
    w = hi - lo
    ws = np.where(w > 0, w, 1.0)
    q = np.rint((x - lo[..., None]) / ws[..., None] * L)
    q = np.nan_to_num(q, nan=0.0)
    return lo.astype('<f4'), hi.astype('<f4'), np.clip(q, 0, L).astype(np.uint8)


def dequantise(lo, hi, q, bits):
    L = (1 << bits) - 1
    return lo[..., None] + q.astype(np.float32) * ((hi - lo)[..., None] / L)


def pack_nibbles(q):
    q = q.reshape(*q.shape[:-1], -1, 2)
    return (q[..., 0] | (q[..., 1] << 4)).astype(np.uint8)


def unpack_nibbles(b):
    out = np.empty((*b.shape[:-1], b.shape[-1] * 2), np.uint8)
    out[..., 0::2] = b & 15
    out[..., 1::2] = b >> 4
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('raw'); ap.add_argument('inputs'); ap.add_argument('out')
    ap.add_argument('--cols', required=True, help="DECIMA cols.json")
    ap.add_argument('--name', required=True); ap.add_argument('--description', default='')
    ap.add_argument('--extra', default='', help='extra numeric input columns to show, comma separated')
    ap.add_argument('--order', type=int, default=0, help='position in the dataset menu')
    ap.add_argument('--bits', type=int, default=8, choices=[4, 8])
    ap.add_argument('--nmax', type=int, default=None)
    ap.add_argument('--chunk', type=int, default=10000)
    ap.add_argument('--no-samples', action='store_true', help='summary.fits only (no samples.h5): no corner plots')
    ap.add_argument('--gaia', default='DR3', help='Gaia release of source_id (shown in the star panel)')
    a = ap.parse_args()
    os.makedirs(os.path.join(a.out, 'cat'), exist_ok=True)
    cmap = json.load(open(a.cols))
    extra = [c for c in a.extra.split(',') if c]
    t0 = time.time()

    summ = Table.read(os.path.join(a.raw, 'summary.fits'))
    if a.no_samples:
        stored, K = [], 0
        ids = np.asarray(summ['id'], np.int64)
        N = min(len(ids), a.nmax or len(ids)); ids = ids[:N]; summ = summ[:N]
    else:
        stored = STORED
        h5 = h5py.File(os.path.join(a.raw, 'samples.h5'), 'r')
        S = h5['samples']
        qnames = [n.decode() if isinstance(n, bytes) else str(n) for n in h5['quantity_names'][:]]
        ids = h5['id'][:].astype(np.int64)
        N, K, _ = S.shape
        if a.nmax: N = min(N, a.nmax); ids = ids[:N]
        col = {n: i for i, n in enumerate(qnames)}
        print('samples', S.shape, qnames, flush=True)
        summ = summ[:N]
        assert np.array_equal(np.asarray(summ['id'], np.int64), ids), 'summary/samples id mismatch'
    inp = Table.read(a.inputs)
    sid = np.asarray(inp[cmap['id']], np.int64)
    o = np.argsort(sid); pos = np.searchsorted(sid[o], ids)
    assert np.all(sid[o][np.clip(pos, 0, len(sid) - 1)] == ids), 'ids missing from input table'
    inp = inp[o[pos]]

    names = info_names(extra); NI = len(names); NQ = len(stored)
    info = np.full((N, NI), np.nan, np.float32)
    j = 0
    for qn in PCT_Q:
        for p in PCTS:
            info[:, j] = np.asarray(summ[f'{qn}_p{p}'], np.float32); j += 1
    for d in DIAG:
        info[:, j] = np.asarray(summ[d], np.float32); j += 1
    bits = np.zeros(N, np.int64)
    for i, b in enumerate(BANDS):
        bits |= np.asarray(summ[f'{b}_used'], np.int64) << i
    info[:, j] = bits; j += 1
    for c in INPUTS:
        info[:, j] = np.asarray(inp[cmap[c]], np.float32) if c in cmap else np.nan; j += 1
    for c in extra:
        info[:, j] = np.asarray(inp[c], np.float32); j += 1
    assert j == NI

    qbytes = NQ * K * a.bits // 8
    hdr = 8 + 4 * 2 * NQ + 4 * NI
    rec = hdr + qbytes
    rec += (-rec) % 8
    print(f'record {rec} B, total {rec * N / 1e9:.3f} GB', flush=True)

    fn = os.path.join(a.out, 'records.bin')
    with open(fn, 'wb') as f:
        for s in range(0, N, a.chunk):
            e = min(N, s + a.chunk)
            buf = np.zeros((e - s, rec), np.uint8)
            buf[:, 0:8] = ids[s:e].astype('<i8').view(np.uint8).reshape(-1, 8)
            buf[:, 8 + 8 * NQ:hdr] = info[s:e].astype('<f4').view(np.uint8).reshape(e - s, -1)
            if NQ:
                x = S[s:e]  # (n, K, 7)
                st = np.stack([x[..., col['feh_init']], x[..., col['alpha_fe_init']], x[..., col['log_age']],
                               x[..., col['eep']], np.log10(x[..., col['distance']]), x[..., col['A0']]], axis=1)
                lo, hi, q = quantise(st, a.bits)
                if a.bits == 4: q = pack_nibbles(q)
                buf[:, 8:8 + 4 * NQ] = lo.view(np.uint8).reshape(e - s, -1)
                buf[:, 8 + 4 * NQ:8 + 8 * NQ] = hi.view(np.uint8).reshape(e - s, -1)
                buf[:, hdr:hdr + qbytes] = q.reshape(e - s, -1)
            f.write(buf.tobytes())
            if (s // a.chunk) % 10 == 0:
                print(f'  {e}/{N}  {time.time() - t0:.0f}s', flush=True)

    # display catalogue
    col = lambda k: np.asarray(inp[cmap[k]], np.float64)
    c = SkyCoord(ra=col('ra') * u.deg, dec=col('dec') * u.deg)
    g = c.galactic
    l = g.l.wrap_at(180 * u.deg).deg
    dist = info[:, names.index('distance_p50')].astype(np.float64)
    good = np.isfinite(dist)
    gc = SkyCoord(ra=c.ra, dec=c.dec, distance=np.where(good, dist, 1.0) * u.pc).transform_to(
        Galactocentric(galcen_distance=8.2 * u.kpc, z_sun=20.8 * u.pc))
    G = col('G')
    cat = {
        'ra': col('ra'), 'dec': col('dec'), 'l': l, 'b': g.b.deg,
        'teff': col('teff'), 'logg': col('logg'), 'feh': col('feh'), 'alpha': col('alpha_fe'),
        'bp_rp': col('BP') - col('RP'),
        'M_G': G - 5 * np.log10(dist / 10.0),
        'x': np.where(good, gc.x.to(u.kpc).value, np.nan), 'y': np.where(good, gc.y.to(u.kpc).value, np.nan),
        'z': np.where(good, gc.z.to(u.kpc).value, np.nan),
        'age': info[:, names.index('age_p50')], 'dist': dist / 1e3,
        'feh_init': info[:, names.index('feh_init_p50')], 'A0': info[:, names.index('A0_p50')],
        'ess_frac': info[:, names.index('ess_frac')],
        'age_relerr': (info[:, names.index('age_p84')] - info[:, names.index('age_p16')]) / 2 /
                      info[:, names.index('age_p50')],
        'failed': (info[:, names.index('failed')] > 0) | (info[:, names.index('uniform_fallback')] > 0),
    }
    half = lambda q: (info[:, names.index(f'{q}_p84')] - info[:, names.index(f'{q}_p16')]) / 2  # (p84-p16)/2
    cat.update({'age_err': half('age'), 'logage_err': half('log_age'),
                'dist_relerr': half('distance') / info[:, names.index('distance_p50')],
                'A0_err': half('A0'), 'feh_init_err': half('feh_init'), 'alpha_init_err': half('alpha_fe_init'),
                'logage': info[:, names.index('log_age_p50')], 'eep': info[:, names.index('eep_p50')]})
    for c in extra:
        cat['x_' + c] = info[:, names.index('x_' + c)]
    for k, v in cat.items():
        np.asarray(v, '<f4').tofile(os.path.join(a.out, 'cat', f'{k}.f32'))
    perm = np.argsort(ids, kind='stable')
    ids[perm].astype('<i8').tofile(os.path.join(a.out, 'cat', 'source_id_sorted.i64'))
    perm.astype('<u4').tofile(os.path.join(a.out, 'cat', 'perm.u32'))

    cf = os.path.join(a.raw, 'config.json')    # older runs; newer ones keep it in the summary header (CONFIG)
    cfg = json.load(open(cf)) if os.path.exists(cf) else json.loads(fits.getheader(os.path.join(a.raw, 'summary.fits'), 1)['CONFIG'])
    meta = dict(id=os.path.basename(os.path.normpath(a.out)), name=a.name, description=a.description, order=a.order,
                N=int(N), n_keep=int(K), gaia=a.gaia, bits=a.bits, record_bytes=int(rec), header_bytes=int(hdr),
                records=os.path.basename(fn), stored=stored, info=names, cat=list(cat.keys()),
                layout='int64 source_id | f32 lo[NQ] | f32 hi[NQ] | f32 info[NI] | codes quantity-major',
                decode='x = lo + q * (hi - lo) / (2^bits - 1); log_distance = log10(pc); age = 10^(log_age-9) Gyr',
                decima_config=cfg, input_columns=cmap, extra=extra,
                galcen=dict(R0_kpc=8.2, z_sun_pc=20.8))
    json.dump(meta, open(os.path.join(a.out, 'meta.json'), 'w'), indent=1)
    print(f'done {time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
