"""Proper motions + radial velocities for the DR4 DECIMA stars -> generic kin file read by add_kinematics.py.
Decima env (pyarrow). All inputs are local:
  PM, pmra_pmdec_corr, Gaia RV: CDN GaiaSourceWithRv parquet (decima_calib/gdr4_gsrv_dl, RV stars)
  PM, Gaia RV for the rest:     per-survey DR4 inputs (gaia_source values; no PM correlation -> 0)
  PM for NSS binaries (null in gaia_source): NSS parquet, solution with the smallest parallax_error (as nss_parallax.py)
  survey RV fallback:            survey_rv_dr4.py output (APOGEE > GALAH > LAMOST)
Codes: pm_src 1 gaia_source, 2 NSS; rv_src 3 Gaia DR4, 1 APOGEE, 4 GALAH, 5 LAMOST, 0 none (rv_src 2 = Gaia DR3 in apogee_dr19).

usage: python kin_dr4.py SUMMARY.fits SURVEY_RV.fits OUT.fits
"""
import glob, sys, time
from multiprocessing.pool import ThreadPool
import numpy as np, pyarrow as pa, pyarrow.parquet as pq
from astropy.io import fits
from astropy.table import Table

C = "/export/linnunrata/jls/home_offload/decima_calib"
PM = ["pmra", "pmra_error", "pmdec", "pmdec_error"]


def f64(x):
    return np.asarray(x.to_numpy(zero_copy_only=False), dtype=float) if hasattr(x, "to_numpy") else np.asarray(x, float)


def read_parquets(pattern, cols, ids):
    """Rows of all parquet files matching pattern whose source_id is in sorted ids."""
    def one(f):
        t = pq.read_table(f, columns=cols)
        s = t["source_id"].to_numpy()
        sub = ids[np.searchsorted(ids, s.min()):np.searchsorted(ids, s.max(), "right")]
        return t.filter(pa.array(np.isin(s, sub)))
    with ThreadPool(16) as p:
        t = pa.concat_tables(p.map(one, sorted(glob.glob(pattern, recursive=True))))
    return {c: (t[c].to_numpy() if c == "source_id" else f64(t[c])) for c in cols}


def put(dst, have, ids, src, cols):
    """Fill rows of dst (not yet in `have`) from table src (dict with source_id) for the given cols."""
    j = np.searchsorted(ids, src["source_id"])
    ok = (j < len(ids)) & np.isfinite(src[cols[0]])
    j, k = j[ok], np.where(ok)[0]
    m = ids[j] == src["source_id"][k]
    j, k = j[m], k[m]
    new = ~have[j]
    j, k = j[new], k[new]
    for c in cols:
        dst[c][j] = src[c][k]
    have[j] = True
    return len(j)


def main():
    t0 = time.time()
    ids = np.asarray(fits.open(sys.argv[1], memmap=True)[1].data["id"], np.int64)
    assert np.all(np.diff(ids) > 0)
    n = len(ids)
    o = {c: np.full(n, np.nan) for c in PM + ["pmra_pmdec_corr", "rv", "rv_error", "rv_scatter"]}
    o["pm_src"] = np.zeros(n, np.int16); o["rv_src"] = np.zeros(n, np.int16)
    hpm, hrv = np.zeros(n, bool), np.zeros(n, bool)

    g = read_parquets(f"{C}/gdr4_gsrv_dl/data/region=*/sector_*/*.parquet",
                      ["source_id"] + PM + ["pmra_pmdec_corr", "radial_velocity", "radial_velocity_error"], ids)
    g["rv"], g["rv_error"] = g["radial_velocity"], g["radial_velocity_error"]
    print(f"GaiaSourceWithRv rows {len(g['source_id'])}  {time.time() - t0:.0f}s", flush=True)
    k = put(o, hpm, ids, g, PM + ["pmra_pmdec_corr"]); o["pm_src"][hpm] = 1
    print("  PM from GaiaSourceWithRv", k)
    k = put(o, hrv, ids, g, ["rv", "rv_error"]); o["rv_src"][hrv] = 3
    print("  RV Gaia DR4 (parquet)", k)

    for s in ["apogee", "galah", "lamost", "gspdr4"]:
        d = fits.open(f"{C}/dr4/inputs/{s}_dr4_calibrated.fits", memmap=True)[1].data
        t = {"source_id": np.asarray(d["source_id"], np.int64), **{c: np.asarray(d[c], float) for c in PM},
             "rv": np.asarray(d["radial_velocity"], float), "rv_error": np.asarray(d["radial_velocity_error"], float)}
        a = put(o, hpm, ids, t, PM); b = put(o, hrv, ids, t, ["rv", "rv_error"])
        print(f"  {s}: +PM {a}, +Gaia RV {b}", flush=True)
    o["pm_src"][hpm & (o["pm_src"] == 0)] = 1
    o["rv_src"][hrv & (o["rv_src"] == 0)] = 3
    o["pmra_pmdec_corr"][hpm & ~np.isfinite(o["pmra_pmdec_corr"])] = 0.0

    parts = [read_parquets(f"{C}/gdr4_nss_dl/{t}/**/*.parquet", ["source_id"] + PM + ["parallax_error"], ids)
             for t in ["NssTwoBodyOrbit", "NssAccelerationAstro", "NssMultipleOrbits"]]
    ns = {c: np.concatenate([p[c] for p in parts]) for c in parts[0]}
    ok = np.isfinite(ns["pmra"]) & np.isfinite(ns["pmdec"])
    ns = {c: v[ok] for c, v in ns.items()}
    e = np.where(np.isfinite(ns["parallax_error"]), ns["parallax_error"], np.inf)
    srt = np.lexsort((e, ns["source_id"])); ns = {c: v[srt] for c, v in ns.items()}
    u = np.r_[True, ns["source_id"][1:] != ns["source_id"][:-1]]; ns = {c: v[u] for c, v in ns.items()}
    before = hpm.copy()
    k = put(o, hpm, ids, ns, PM); o["pm_src"][hpm & ~before] = 2; o["pmra_pmdec_corr"][hpm & ~before] = 0.0
    print(f"  PM from NSS {k}  {time.time() - t0:.0f}s", flush=True)

    sv = Table.read(sys.argv[2])
    sv = {c: np.asarray(sv[c]) for c in ["source_id", "rv", "rv_error", "rv_scatter", "survey"]}
    before = hrv.copy()
    put(o, hrv, ids, sv, ["rv", "rv_error"])
    j = np.searchsorted(ids, sv["source_id"]).clip(0, n - 1); m = ids[j] == sv["source_id"]
    fill = m & ~before[j]
    o["rv_src"][j[fill]] = sv["survey"][fill]
    ap = m & (sv["survey"] == 1)
    o["rv_scatter"][j[ap]] = sv["rv_scatter"][ap]            # APOGEE visit scatter for every APOGEE star (binary flag)
    print("  survey RV fallback:", {int(c): int((o['rv_src'] == c).sum()) for c in (1, 4, 5)})

    print(f"PM {hpm.sum()}/{n} ({hpm.mean():.4f}); RV {hrv.sum()}/{n} ({hrv.mean():.4f}); "
          f"rv_src counts {np.bincount(o['rv_src'])}; {time.time() - t0:.0f}s")
    Table({"source_id": ids, **{c: (v.astype(np.float32) if v.dtype == float else v) for c, v in o.items()}}).write(
        sys.argv[3], overwrite=True)


if __name__ == "__main__":
    main()
