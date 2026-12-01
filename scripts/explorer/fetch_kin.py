"""Proper motions and radial velocities for the APOGEE DR19 x Gaia DR3 stars (input to add_kinematics.py).

Same rows as ~/decima_apogee/make_input.py: Astra ASPCAP APOGEE x gaia_dr3.gaia_source, one row per Gaia source
(highest snr), flag_bad == 0. Adds APOGEE v_rad (+ error, visit scatter, n good RVs) and Gaia DR3 pmra/pmdec
(+ errors, correlation) and Gaia radial_velocity (+ error).

usage: python fetch_kin.py OUT.fits
"""
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import sqlutilpy
from astropy.table import Table

KW = dict(host="wsdb.ast.cam.ac.uk", db="wsdb", asDict=True)
Q = """
select a.gaia_dr3_source_id as source_id, a.snr, a.flag_bad,
       a.v_rad, a.e_v_rad, a.std_v_rad, a.n_good_rvs,
       g.pmra, g.pmra_error, g.pmdec, g.pmdec_error, g.pmra_pmdec_corr,
       g.radial_velocity, g.radial_velocity_error
from (select * from sdss5_dr19.astraallstaraspcap_apogee
      where gaia_dr3_source_id > 0 and sdss_id %% {n} = {k}
      order by gaia_dr3_source_id) a
join gaia_dr3.gaia_source g on g.source_id = a.gaia_dr3_source_id
"""
NPAR = 6  # sorted outer side + concurrent queries (see make_input.py)


def main():
    out = sys.argv[1]
    with ThreadPoolExecutor(NPAR) as ex:
        parts = list(ex.map(lambda k: pd.DataFrame(sqlutilpy.get(Q.format(n=NPAR, k=k).replace("%%", "%"), **KW)),
                            range(NPAR)))
    d = pd.concat(parts, ignore_index=True)
    print(f"joined rows: {len(d)}", flush=True)
    d = d.sort_values("snr", ascending=False).drop_duplicates("source_id")
    d = d[d.flag_bad == 0].sort_values("source_id").reset_index(drop=True)
    print(f"unique sources, flag_bad == 0: {len(d)}")
    for c in ("v_rad", "pmra", "radial_velocity"):
        print(f"  finite {c}: {np.isfinite(d[c].to_numpy(float)).sum()}")
    Table.from_pandas(d.drop(columns=["snr", "flag_bad"])).write(out, overwrite=True)


if __name__ == "__main__":
    main()
