"""Headless browser test of the page against one dataset (local serve.py or the public bucket).
usage: PLAYWRIGHT_BROWSERS_PATH=... python test_site.py URL DATASET_DIR OUT_DIR
DATASET_DIR is the local copy of the dataset version the page serves (e.g. explorer_data/apogee_dr19/v1).
SITE_DIR=docs/explorer (environment) serves the page from local files at URL, so a page that is not deployed yet can be
tested at its real address, e.g. https://teresa-su.github.io/decima/explorer/ (real cross-origin requests to the bucket).
DATASETS_JSON=<file> (environment) serves that file as datasets.json, to test a new list before it is uploaded.
"""
import json, os, sys, time
import numpy as np
from playwright.sync_api import sync_playwright

url, data, out = sys.argv[1], sys.argv[2], sys.argv[3]
SITE = os.environ.get('SITE_DIR')


def route_site(pg):
    if os.environ.get('DATASETS_JSON'):  # test a dataset list before it is public (bucket datasets.json not yet replaced)
        pg.route('**/datasets.json', lambda r: r.fulfill(path=os.environ['DATASETS_JSON'], headers={'Access-Control-Allow-Origin': '*'}))
    if SITE:
        pg.route(url + '**', lambda r: r.fulfill(path=os.path.join(SITE, r.request.url[len(url):].split('?')[0].split('#')[0] or 'index.html')))
os.makedirs(out, exist_ok=True)
meta = json.load(open(os.path.join(data, 'meta.json')))  # data = one dataset dir
R, H, NQ, K, N = meta['record_bytes'], meta['header_bytes'], len(meta['stored']), meta['n_keep'], meta['N']
AGE = 8 + 8 * NQ + 4 * meta['info'].index('age_p50')
mm = np.memmap(os.path.join(data, meta['records']), np.uint8, 'r').reshape(-1, R)


def py_decode(row):
    r = np.asarray(mm[row])
    lo = r[8:8 + 4 * NQ].copy().view('<f4').astype(np.float64)
    hi = r[8 + 4 * NQ:8 + 8 * NQ].copy().view('<f4').astype(np.float64)
    q = r[H:H + NQ * K].reshape(NQ, K).astype(np.float64)
    return int(r[:8].copy().view('<i8')[0]), lo[:, None] + q * ((hi - lo)[:, None] / 255), float(r[AGE:AGE + 4].copy().view('<f4')[0])


with sync_playwright() as p:
    b = p.chromium.launch(args=['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader'])
    pg = b.new_page(viewport={'width': 1500, 'height': 980}, device_scale_factor=1)
    route_site(pg)
    logs = []
    pg.on('console', lambda m: logs.append(f'{m.type}: {m.text}'))
    pg.on('pageerror', lambda e: logs.append(f'pageerror: {e}'))
    t0 = time.time()
    pg.goto(f"{url}?ds={meta['id']}&stride=40")
    pg.wait_for_function('window.__ready === true', timeout=120000)
    print(f'ready in {time.time() - t0:.1f} s:', pg.inner_text('#count'), pg.inner_text('#countof'))
    pg.screenshot(path=os.path.join(out, 'load.png'))

    # click near the red-clump in the Kiel view
    box = pg.locator('#v-kiel .deck').bounding_box()
    pg.mouse.click(box['x'] + box['width'] * 0.62, box['y'] + box['height'] * 0.55)
    try:
        pg.wait_for_selector('#star h2', timeout=10000)
        print('kiel click ->', pg.inner_text('#star h2'))
    except Exception:
        print('kiel click: no star picked')
    time.sleep(0.5)
    pg.screenshot(path=os.path.join(out, 'kiel_click.png'), full_page=True)

    # round trip on 20 random rows (any row: records are fetched by byte range, not from the loaded prefix)
    rng = np.random.default_rng(3); rows = rng.choice(N, 20, replace=False)
    worst = 0.0
    for row in rows:
        js = pg.evaluate(f'''async () => {{ await window.__selectRow({int(row)}); const r = window.__lastRecord;
            return {{ sid: r.sid.toString(), age: r.info.age_p50, s: {json.dumps(meta["stored"])}.map(n => Array.from(r.samples[n])) }}; }}''')
        sid, x, age = py_decode(int(row))
        assert int(js['sid']) == sid, (js['sid'], sid)
        assert np.array_equal([np.nan if js['age'] is None else js['age']], [age], equal_nan=True), (js['age'], age)
        if K:
            xs = np.array(js['s'])
            ok = np.isfinite(x)
            d = np.abs(xs[ok] - x[ok]) / np.maximum(1e-12, np.abs(x[ok]) + 1e-6)
            worst = max(worst, d.max() if d.size else 0)
            assert np.array_equal(np.isfinite(xs), ok)
    print(f'round trip 20 rows: sid and age_p50 exact; samples max rel diff {worst:.2e}' if K else 'round trip 20 rows: sid and age_p50 exact (summary only)')

    # source_id search, inside and outside the loaded rows
    for row in (12345, N - 1):
        sid = py_decode(row)[0]
        pg.fill('#sid', str(sid)); t1 = time.time(); pg.click('#search button')
        pg.wait_for_function(f'window.__S.sel === {row} && document.querySelector("#star h2") && document.querySelector("#star h2").textContent.includes("{sid}")', timeout=30000)
        print(f'search row {row} ({"loaded" if row < pg.evaluate("window.__S.N") else "not loaded"}) -> found in {time.time() - t1:.2f} s')

    # load more
    if pg.is_visible('#more'):
        n0 = pg.evaluate('window.__S.N'); t1 = time.time(); pg.click('#more')
        pg.wait_for_function(f'window.__S.N > {n0} && !document.querySelector("#status").textContent.startsWith("Loading")', timeout=120000)
        print(f'load more {n0} -> {pg.evaluate("window.__S.N")} in {time.time() - t1:.1f} s; status:', pg.inner_text('#status'))
    sid = py_decode(12345)[0]
    pg.fill('#sid', str(sid)); t1 = time.time(); pg.click('#search button')
    pg.wait_for_function(f'document.querySelector("#star h2") && document.querySelector("#star h2").textContent.includes("{sid}")', timeout=30000)
    print(f'search {sid} -> found in {time.time() - t1:.2f} s (incl. id index load)')
    time.sleep(0.5)
    pg.screenshot(path=os.path.join(out, 'search.png'), full_page=True)
    pg.fill('#sid', '123'); pg.click('#search button'); time.sleep(0.5)
    print('bad id ->', pg.inner_text('#status'))

    # population age panel: fetches agehist only for the loaded rows; stacked curve = mean of per-star histograms
    if os.path.exists(os.path.join(data, 'agehist.off')):
        ranges = []
        pg.on('request', lambda r: ranges.append(r.headers.get('range')) if 'agehist.bin' in r.url else None)
        pg.click('#popbtn'); t1 = time.time()
        pg.wait_for_function('window.__popage.res && document.querySelector("#popsum").textContent.includes("Median")', timeout=180000)
        n_loaded, keep = pg.evaluate('window.__S.N'), np.array(pg.evaluate('Array.from(window.__S.keep)'))
        off = np.fromfile(os.path.join(data, 'agehist.off'), '<u4'); ab = np.fromfile(os.path.join(data, 'agehist.bin'), np.uint8)
        top = max(int(r.split('-')[1]) + 1 for r in ranges if r)
        assert top == off[n_loaded], (top, off[n_loaded])
        B = len(json.load(open(os.path.join(data, 'agehist.json')))['edges']) - 1; stack = np.zeros(B)
        for r in keep:
            st, ln = ab[off[r]], ab[off[r] + 1]; h = ab[off[r] + 2:off[r] + 2 + ln].astype(float)
            if ln: stack[st:st + ln] += h / h.sum()
        stack /= len(keep)
        got = np.array(pg.evaluate('Array.from(window.__popage.res.stack)'))
        assert np.abs(got - stack).max() < 1e-9, np.abs(got - stack).max()
        assert 'pop=1' in pg.evaluate('location.search')
        print(f'popage: {len(keep)} stars in {time.time() - t1:.1f} s; agehist bytes fetched up to off[{n_loaded}] = {top:,} '
              f'of {off[-1]:,}; stacked curve matches numpy; {pg.inner_text("#popstatus")}')
        pg.screenshot(path=os.path.join(out, 'popage.png'), full_page=True)

    # orbit panel: only for datasets with kinematics (in headless software GL this can take minutes)
    if meta.get('kinematics', {}).get('potential_grid'):
        vphi = np.fromfile(os.path.join(data, 'cat', 'vphi.f32'), '<f4'); row = int(np.flatnonzero(np.isfinite(vphi[:1000]))[0])
        t1 = time.time(); pg.evaluate(f'window.__selectRow({row})')
        pg.click('[data-tab="orb"]')  # the orbit is integrated when its tab is opened
        pg.wait_for_function('document.querySelector("#orbStats") && !document.querySelector("#orbStats").textContent.startsWith("Integrating")', timeout=300000)
        print(f'orbit row {row}: {time.time() - t1:.0f} s;', pg.inner_text('#orbStats')[:160])
        pg.screenshot(path=os.path.join(out, 'orbit.png'), full_page=True)
        pg.click('[data-tab="post"]')
    else:
        pg.evaluate('window.__selectRow(0)'); pg.wait_for_selector('#star h2'); time.sleep(0.5)
        assert pg.locator('#orbit').count() == 0; print('no kinematics: orbit panel absent')

    # downloads: summary and samples of one star and of the filtered stars (capped at MAX_RECORDS), against the files
    import csv, gzip, io
    ids_all = np.fromfile(os.path.join(data, 'cat', 'source_id.i64'), '<i8'); order = np.argsort(ids_all)
    row_of = lambda s: int(order[np.searchsorted(ids_all[order], s)])
    HI = 8 + 8 * NQ

    def grab(sel, gz=False):
        with pg.expect_download(timeout=900000) as d: pg.click(sel)
        raw = open(d.value.path(), 'rb').read()
        rows = list(csv.reader(l for l in io.StringIO((gzip.decompress(raw) if gz else raw).decode()) if not l.startswith('#')))
        return rows[0], rows[1:]

    def check(hdr, body, kind):
        sids = sorted({int(r[0]) for r in body}); worst = 0.0
        for r in body[::max(1, len(body) // 300)]:
            row = row_of(int(r[0]))
            if kind == 'summary':
                want = np.asarray(mm[row, HI:HI + 4 * len(meta['info'])]).copy().view('<f4').astype(np.float64)
            else:
                want = py_decode(row)[1][:, int(r[1])]
            got = np.array([float(v) if v else np.nan for v in r[2 if kind == 'samples' else 1:][:len(want)]])
            assert np.array_equal(np.isfinite(got), np.isfinite(want)), (kind, r[0])
            ok = np.isfinite(want); worst = max(worst, (np.abs(got[ok] - want[ok]) / np.maximum(np.abs(want[ok]), 1)).max(initial=0))
        assert worst < 1e-6, (kind, worst)  # |diff| / max(|x|, 1): float32 and 7-digit text
        return len(sids), worst

    pg.evaluate('window.__selectRow(4242)'); pg.wait_for_selector('#dlsum1')
    for sel, kind in [('#dlsum1', 'summary')] + ([('#dlsamp1', 'samples')] if K else []):
        hdr, body = grab(sel); n, w = check(hdr, body, kind)
        assert n == 1 and len(body) == (K if kind == 'samples' else 1), (kind, n, len(body))
        print(f'one star {kind}: {len(body)} rows, max rel diff {w:.1e}')
    pg.on('dialog', lambda dl: dl.accept())  # selection > MAX_RECORDS: accept the random subsample
    npass = pg.evaluate('window.__S.keep.length')
    pg.click('.toolbar summary')  # the download menu
    for sel, kind in [('#dlsum', 'summary')] + ([('#dlsamp', 'samples')] if K else []):
        t1 = time.time(); hdr, body = grab(sel, gz=kind == 'samples'); n, w = check(hdr, body, kind)
        assert n == min(npass, 5000), (kind, n, npass)
        print(f'filtered {kind}: {n} of {npass} stars, {len(body)} rows, {time.time() - t1:.1f} s, max rel diff {w:.1e}; status:', pg.inner_text('#status'))
    pg.emulate_media(color_scheme='dark'); time.sleep(0.3)
    pg.evaluate('window.__selectRow(4242)'); time.sleep(1)
    pg.screenshot(path=os.path.join(out, 'dark.png'), full_page=True)
    print('\n'.join(l for l in logs if 'error' in l.lower())[:3000] or 'no console errors')
    b.close()

# smoothing on/off for two stars (datasets with samples only)
if K:
    with sync_playwright() as p:
        b = p.chromium.launch(args=['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader'])
        pg = b.new_page(viewport={'width': 1500, 'height': 980}, device_scale_factor=1)
        route_site(pg)
        pg.goto(f"{url}?ds={meta['id']}&stride=200"); pg.wait_for_function('window.__ready === true', timeout=120000)
        pg.click('header summary')  # the View menu
        for sid in [str(py_decode(r)[0]) for r in (0, 1)]:
            for sm in (True, False):
                pg.set_checked('#smooth', sm)
                pg.evaluate(f'window.__findSourceId("{sid}")'); time.sleep(1.2)
                pg.locator('#corner').screenshot(path=os.path.join(out, f'corner_{sid}_{"smooth" if sm else "raw"}.png'))
        b.close()
