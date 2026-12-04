# Catalogue explorer: build and publish

The explorer is a static page in [`docs/explorer/`](../../docs/explorer/). The docs workflow publishes it at
`https://teresa-su.github.io/decima/explorer/`. It is not in the docs navigation.

The data is not in git. It is on a public Cloudflare R2 bucket. The page reads it with HTTP Range requests.

The page and these scripts are adapted from code by Jason L. Sanders, used with his permission.

## How the page reads data

- `R2_URL` at the top of [`app.js`](../../docs/explorer/app.js) is the bucket URL. On `localhost`, the page reads `./data` instead.
- `<root>/datasets.json` is the dataset menu. Each entry has:
  - `id`: the public name, used in links (`?ds=<id>`).
  - `path`: the folder in the bucket, for example `apogee_dr19/v1`.
- Each dataset folder holds `meta.json`, `records.bin` (one fixed-size record per star) and `cat/` (one float32 file per column).
- Rows are in a random order. The page loads the first 500,000 rows of each column. "Load more" extends this to 1M, 2M, then all rows.
  - Plots, filters, lassos, counts and the CSV download use the loaded rows only.
  - Search and the star panel use all rows. They read single records with Range requests.
- Downloads use the stars that pass the filters and the lasso selection (loaded rows only):
  - *table (CSV)*: the plotted columns (`cat/`). No limit.
  - *summary (CSV)*: DECIMA percentiles, diagnostics and inputs. *samples (CSV.gz)*: the stored posterior samples, as
    the page decodes them. Both read `records.bin`, 1 Range request per star, so the page caps them at 5,000 stars
    (`MAX_RECORDS` in `app.js`). Above the cap, the page offers a random 5,000.
  - The star panel downloads the summary or samples of 1 star.
- A dataset without posterior samples (`n_keep = 0`) shows no corner plot.
- *population age* panel: the age distribution of the stars that pass the filters and the lasso, from `agehist.{json,off,bin}`
  (per-star 8-bit age histograms, made by `popage/pack_agehist.py`). The page fetches the histograms of the loaded rows
  only (1 Range request up to `agehist.off[N_loaded]`). The fit (stacked, deconvolved by EM, bootstrap) runs in
  `popage_worker.js`.
- Kinematics table, J_R/J_z views and the orbit panel: only for datasets with `meta.kinematics` (from `add_kinematics.py`).
  The orbit panel reads the potential grid `potentials/mcmillan17.{json,bin}` in the bucket.
- `meta.gaia` (`pack.py --gaia`, default DR3) sets the Gaia release in the title, search and CSV headers. For DR4 ids,
  SIMBAD is queried by position.

## Build a dataset

All steps run on the machine with the DECIMA outputs. Use a Python with numpy, astropy and h5py, for example the
`decima` venv. `add_kinematics.py` also needs `agama`. `fetch_kin.py` needs WSDB access.

```sh
S=scripts/explorer; DATA=../explorer_data          # DATA: local copy of the bucket, outside git

# 1. pack the DECIMA run (RAW holds summary.fits, config.json and, if present, samples.h5)
python $S/pack.py RAW INPUT.fits $DATA/_work/<id> --cols cols.json --name "..." --description "..." [--extra ruwe] [--no-samples]
# 2. optional: Galactocentric kinematics and actions (--central: median distance only, no _err columns)
python $S/fetch_kin.py kin.fits; python $S/add_kinematics.py $DATA/_work/<id> kin.fits [--central]
#    Gaia DR4 runs: kin_dr4.py (Jason Sanders) instead of fetch_kin.py. IDS.fits has one column `id` (sorted source_ids).
#    It reads his local Gaia DR4 parquet and calibrated inputs and the survey RVs (survey_rv_dr4.py output) on linnunrata.
#    A shuffled pack needs no re-shuffle: add_kinematics.py works row by row, so run it on a copy of the version folder.
python $S/kin_dr4.py IDS.fits SURVEY_RV.fits kin.fits    # decima venv (pyarrow); add_kinematics.py needs agama
# 2b. optional: per-star age histograms for the population-age panel (reads RAW/samples.h5, row order = pack order).
#     nalive.txt is the DECIMA age prior from grid_prior.py on the model grid.npz (same for the DR3 and DR4 runs).
python $S/popage/pack_agehist.py RAW $S/popage/nalive.txt $DATA/_work/<id>
# 3. random row order + search index (also reorders agehist.*); self-checks; writes the version folder
python $S/shuffle.py $DATA/_work/<id> $DATA/<id>/v1
# 4. dataset menus: all datasets for local tests, public ones for the bucket
python $S/make_index.py $DATA <id>/v1 [<id2>/v1 ...]
python $S/make_index.py $DATA <public id>/v1 [...] --out $DATA/datasets.public.json
```

Public datasets (2026-12-04; the bucket's datasets.json is the full list):
- `full_nologg/v4`: DECIMA DR3 (no log g). `records.bin` and `cat/` are the same as v3 (server-side copy);
  v4 adds `agehist.*` (from `dr3_run/out/samples.h5`, reordered with the seed-0 shuffle). No kinematics yet.
- `dr4/v1`: Jason Sanders' pack of `dr4_run/outputs` (pack.py --gaia DR4, add_kinematics.py --central with Gaia DR4 /
  APOGEE / GALAH / LAMOST RVs, pack_agehist.py), shuffled with `shuffle.py`. Not in the public list since 2026-12-04.
- `dr4_nologg/v4`, `dr4_apogee/v2`, `dr4_galah/v2`, `dr4_lamost/v2` (2026-12-04): the DR4 v2 runs. Same `records.bin` and
  `cat/` as the previous version (server-side copy). The new version adds kinematics and actions (`kin_dr4.py`, then
  `add_kinematics.py --central`) and `meta.gaia = DR4`.
- `dr4_nologg/v5`, `dr4_apogee/v3`, `dr4_galah/v3`, `dr4_lamost/v3` (2026-12-04, live): the versions above + `agehist.*`
  from `pack_agehist.py <dataset folder>` (8-bit draws in records.bin; no samples.h5 needed).
  `dr4_nologg/v3` is not used: `add_kinematics.py` swapped `cat/pmdec.f32` and `cat/pmra_error.f32` (fixed 2026-12-04;
  velocities and actions were correct). `dr4/v1` and `apogee_dr19/v1` on R2 have the same swap.

## Never overwrite a published file

Browsers keep data files in their cache. If you replace `records.bin` but a browser keeps old `cat/` files, the page shows
the wrong star's results, with no error. So:

- Put new data in a new version folder (`<id>/v2`). `shuffle.py` refuses to write into a folder that exists.
- Point the `path` in `datasets.json` to the new folder. The public `id` and the shared links do not change.
- `datasets.json` is the only file that you replace. Upload it with `no-cache` (see below).

## Test locally

```sh
python $S/serve.py docs/explorer 8793 $DATA       # page at http://localhost:8793/, data at /data/
# from your laptop: ssh -L 8793:localhost:8793 <host>, then open http://localhost:8793/
```

Browser tests (Playwright, Chromium):

```sh
uv venv pw && uv pip install -p pw/bin/python playwright numpy astropy
PLAYWRIGHT_BROWSERS_PATH=$PWD/pwb pw/bin/playwright install chromium
PLAYWRIGHT_BROWSERS_PATH=$PWD/pwb pw/bin/python $S/test_site.py http://localhost:8793/ $DATA/<id>/v1 shots/
PLAYWRIGHT_BROWSERS_PATH=$PWD/pwb pw/bin/python $S/test_select.py http://localhost:8793/ shots/
```

`test_site.py` checks: load time, a click, 20 records against the local files, search for a loaded and a not-loaded star,
"load more", and a bad id. To test the public page, give the public URL and the local copy of the same dataset version.

## Set up Cloudflare R2 (one time)

1. Make a Cloudflare account. Open **R2 Object Storage** and turn on R2. R2 asks for a payment method, but the free tier
   covers this use. Check the current limits on Cloudflare's R2 pricing page. Downloads (egress) are free.
   Each Range request counts as one read operation.
2. Make a bucket, for example `decima-explorer`.
3. Bucket **Settings → Public Development URL → Enable** (older name: "R2.dev subdomain"). Copy the URL (`https://pub-<hash>.r2.dev`).
   Cloudflare rate-limits `r2.dev` and says it is not for production. Later, connect a custom domain in the same section.
4. Bucket **Settings → CORS policy → Add**, and paste:

   ```json
   [
     {
       "AllowedOrigins": ["https://teresa-su.github.io"],
       "AllowedMethods": ["GET", "HEAD"],
       "AllowedHeaders": ["Range"],
       "ExposeHeaders": ["Content-Range", "Content-Length", "Accept-Ranges"],
       "MaxAgeSeconds": 86400
     }
   ]
   ```

5. **R2 → Manage API tokens → Create API token**: permission *Object Read & Write*, only this bucket.
   Keep the *Access Key ID*, the *Secret Access Key* and the S3 endpoint (`https://<account id>.r2.cloudflarestorage.com`).
6. Install rclone without root, and add the bucket as remote `r2`:

   ```sh
   curl -LO https://downloads.rclone.org/rclone-current-linux-amd64.zip && unzip rclone-current-linux-amd64.zip
   mkdir -p ~/bin && cp rclone-*-linux-amd64/rclone ~/bin/
   rclone config create r2 s3 provider=Cloudflare access_key_id=<KEY ID> secret_access_key=<SECRET> \
       endpoint=https://<account id>.r2.cloudflarestorage.com acl=private
   ```

   The keys go into `~/.config/rclone/rclone.conf`. Do not commit them.

## Upload

```sh
B=r2:decima-explorer
IMM="Cache-Control: public, max-age=31536000, immutable"   # version folders never change
rclone copy $DATA/apogee_dr19/v1 $B/apogee_dr19/v1 --header-upload "$IMM" --progress
rclone copyto $DATA/datasets.public.json $B/datasets.json --header-upload "Cache-Control: no-cache"
curl -sI -H 'Range: bytes=0-3' -H 'Origin: https://teresa-su.github.io' https://pub-<hash>.r2.dev/apogee_dr19/v1/cat/age.f32
#   expect: HTTP 206, Content-Range, Access-Control-Allow-Origin
```

Then set `R2_URL` in `app.js` to the `r2.dev` URL, and push. The docs workflow publishes the page.
