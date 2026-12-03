"""Last build step for a packed dataset: put its rows in a fixed random order and write the search index.

With rows in random order, the first M rows of every column are a random subsample, so the page loads only those
(and "load more" extends them). Reads PACKED_DIR (pack.py output, after add_kinematics.py if used) and writes
OUT_DIR = DATA_DIR/<id>/<version>, which must not exist yet (published files are never overwritten):
  records.bin, cat/*.f32          rows permuted
  cat/source_id.i64               source_id of each row (CSV download of a selection)
  cat/source_id_sorted.i64        sorted source_ids, and cat/perm.u32 their rows
  cat/source_id_top.i64           every TOP-th sorted source_id: search reads this, then 2 small byte ranges
  agehist.{off,bin,json}          rows permuted, if PACKED_DIR has them (popage/pack_agehist.py)
  meta.json                       id = <id>, plus shuffle_seed and id_top
usage: python shuffle.py PACKED_DIR OUT_DIR [--seed 0]
"""
import argparse, glob, json, os
import numpy as np

TOP = 1024
CHUNK = 100000


def find(top, ids_sorted, perm, sid):
    """The page's search, in numpy: top-level block, then the block itself. Returns the row or -1."""
    b = np.searchsorted(top, sid, side='right') - 1
    if b < 0: return -1
    blk = ids_sorted[b * TOP:(b + 1) * TOP]
    j = np.searchsorted(blk, sid)
    return int(perm[b * TOP + j]) if j < len(blk) and blk[j] == sid else -1


def shuffle_agehist(packed, out, order):
    """agehist.bin holds variable-length rows at byte offsets agehist.off[N+1]: write them in the new row order."""
    off = np.fromfile(os.path.join(packed, 'agehist.off'), '<u4').astype(np.int64)
    assert len(off) == len(order) + 1 and off[0] == 0
    src = np.fromfile(os.path.join(packed, 'agehist.bin'), np.uint8)
    assert len(src) == off[-1]
    ln = np.diff(off)[order]
    new = np.zeros(len(order) + 1, np.int64); np.cumsum(ln, out=new[1:])
    with open(os.path.join(out, 'agehist.bin'), 'wb') as f:
        for s in range(0, len(order), CHUNK):  # chunks keep the gather index small
            o, l = off[order[s:s + CHUNK]], ln[s:s + CHUNK]
            f.write(src[np.repeat(o - np.cumsum(l) + l, l) + np.arange(l.sum())].tobytes())
    new.astype('<u4').tofile(os.path.join(out, 'agehist.off'))
    with open(os.path.join(packed, 'agehist.json'), 'rb') as a, open(os.path.join(out, 'agehist.json'), 'wb') as b: b.write(a.read())
    dst = np.fromfile(os.path.join(out, 'agehist.bin'), np.uint8)
    assert len(dst) == new[-1]
    for r in np.random.default_rng(2).choice(len(order), min(len(order), 1000), replace=False):
        assert np.array_equal(dst[new[r]:new[r + 1]], src[off[order[r]]:off[order[r] + 1]])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('packed'); ap.add_argument('out'); ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    meta = json.load(open(os.path.join(a.packed, 'meta.json')))
    N, R = meta['N'], meta['record_bytes']
    os.makedirs(os.path.join(a.out, 'cat'))
    order = np.random.default_rng(a.seed).permutation(N)  # new row r = packed row order[r]

    src = np.memmap(os.path.join(a.packed, meta['records']), np.uint8, 'r', shape=(N, R))
    dst = np.memmap(os.path.join(a.out, meta['records']), np.uint8, 'w+', shape=(N, R))
    for s in range(0, N, CHUNK):
        dst[s:s + CHUNK] = src[order[s:s + CHUNK]]
        print(f'  records {min(N, s + CHUNK)}/{N}', end='\r', flush=True)
    dst.flush(); print()
    ids = np.ascontiguousarray(dst[:, :8]).view('<i8').ravel()

    cols = sorted(os.path.basename(f)[:-4] for f in glob.glob(os.path.join(a.packed, 'cat', '*.f32')))
    assert set(meta['cat']) <= set(cols), set(meta['cat']) - set(cols)
    for c in cols:
        v = np.fromfile(os.path.join(a.packed, 'cat', f'{c}.f32'), '<f4')
        assert len(v) == N, (c, len(v))
        v[order].tofile(os.path.join(a.out, 'cat', f'{c}.f32'))

    perm = np.argsort(ids, kind='stable').astype('<u4')
    ids_sorted = ids[perm]
    assert np.all(np.diff(ids_sorted) > 0), 'duplicate source_id'
    ids.astype('<i8').tofile(os.path.join(a.out, 'cat', 'source_id.i64'))
    ids_sorted.astype('<i8').tofile(os.path.join(a.out, 'cat', 'source_id_sorted.i64'))
    perm.tofile(os.path.join(a.out, 'cat', 'perm.u32'))
    top = ids_sorted[::TOP]
    top.astype('<i8').tofile(os.path.join(a.out, 'cat', 'source_id_top.i64'))

    # self-check on random rows: records, a column and the search all agree with the packed input
    old = np.ascontiguousarray(src[:, :8]).view('<i8').ravel()
    c0 = np.fromfile(os.path.join(a.packed, 'cat', 'age.f32'), '<f4')
    c1 = np.fromfile(os.path.join(a.out, 'cat', 'age.f32'), '<f4')
    for r in np.random.default_rng(1).choice(N, min(N, 1000), replace=False):
        assert ids[r] == old[order[r]]
        assert np.array_equal(dst[r], src[order[r]])
        assert c1[r] == c0[order[r]] or (np.isnan(c1[r]) and np.isnan(c0[order[r]]))
        assert find(top, ids_sorted, perm, ids[r]) == r
    assert find(top, ids_sorted, perm, ids_sorted[0] - 1) == -1 and find(top, ids_sorted, perm, ids_sorted[-1] + 1) == -1

    if os.path.exists(os.path.join(a.packed, 'agehist.off')):
        shuffle_agehist(a.packed, a.out, order)
        print('agehist shuffled, self-check passed')

    meta.update(id=os.path.basename(os.path.dirname(os.path.normpath(a.out))), shuffle_seed=a.seed, id_top=TOP)
    json.dump(meta, open(os.path.join(a.out, 'meta.json'), 'w'), indent=1)
    print(f'{meta["id"]}: {N} rows shuffled, {len(cols)} columns, self-check passed')


if __name__ == '__main__':
    main()
