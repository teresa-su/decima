"""Headless browser test of the site (run with the pw venv; server must be up).
usage: PLAYWRIGHT_BROWSERS_PATH=... python test_site.py URL DATA_DIR OUT_DIR
"""
import json, os, sys, time
import numpy as np
from playwright.sync_api import sync_playwright

url, data, out = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(out, exist_ok=True)
meta = json.load(open(os.path.join(data, 'meta.json')))  # data = one dataset dir
R, H, NQ, K = meta['record_bytes'], meta['header_bytes'], len(meta['stored']), meta['n_keep']
mm = np.memmap(os.path.join(data, meta['records']), np.uint8, 'r').reshape(-1, R)


def py_decode(row):
    r = np.asarray(mm[row])
    lo = r[8:8 + 4 * NQ].copy().view('<f4').astype(np.float64)
    hi = r[8 + 4 * NQ:8 + 8 * NQ].copy().view('<f4').astype(np.float64)
    q = r[H:H + NQ * K].reshape(NQ, K).astype(np.float64)
    return int(r[:8].copy().view('<i8')[0]), lo[:, None] + q * ((hi - lo)[:, None] / 255)


with sync_playwright() as p:
    b = p.chromium.launch(args=['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader'])
    pg = b.new_page(viewport={'width': 1500, 'height': 980}, device_scale_factor=1)
    logs = []
    pg.on('console', lambda m: logs.append(f'{m.type}: {m.text}'))
    pg.on('pageerror', lambda e: logs.append(f'pageerror: {e}'))
    t0 = time.time()
    pg.goto(url + '?stride=40')
    pg.wait_for_function('window.__ready === true', timeout=120000)
    print(f'ready in {time.time() - t0:.1f} s; status:', pg.inner_text('#status'))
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

    # round trip on 20 random rows
    rng = np.random.default_rng(3); rows = rng.choice(meta['N'], 20, replace=False)
    worst = 0.0
    for row in rows:
        js = pg.evaluate(f'''async () => {{ await window.__selectRow({int(row)}); const r = window.__lastRecord;
            return {{ sid: r.sid.toString(), s: {json.dumps(meta["stored"])}.map(n => Array.from(r.samples[n])) }}; }}''')
        sid, x = py_decode(int(row))
        assert int(js['sid']) == sid, (js['sid'], sid)
        xs = np.array(js['s'])
        ok = np.isfinite(x)
        d = np.abs(xs[ok] - x[ok]) / np.maximum(1e-12, np.abs(x[ok]) + 1e-6)
        worst = max(worst, d.max() if d.size else 0)
        assert np.array_equal(np.isfinite(xs), ok)
    print(f'round trip 20 rows: max rel diff {worst:.2e}')

    # source_id search
    sid, _ = py_decode(12345)
    pg.fill('#sid', str(sid)); t1 = time.time(); pg.click('#search button')
    pg.wait_for_function(f'document.querySelector("#star h2") && document.querySelector("#star h2").textContent.includes("{sid}")', timeout=30000)
    print(f'search {sid} -> found in {time.time() - t1:.2f} s (incl. id index load)')
    time.sleep(0.5)
    pg.screenshot(path=os.path.join(out, 'search.png'), full_page=True)
    pg.fill('#sid', '123'); pg.click('#search button'); time.sleep(0.5)
    print('bad id ->', pg.inner_text('#status'))
    pg.emulate_media(color_scheme='dark'); time.sleep(0.3)
    pg.evaluate('window.__selectRow(4242)'); time.sleep(1)
    pg.screenshot(path=os.path.join(out, 'dark.png'), full_page=True)
    print('\n'.join(l for l in logs if 'error' in l.lower())[:3000] or 'no console errors')
    b.close()

# smoothing on/off for a low-ESS and a typical star
with sync_playwright() as p:
    b = p.chromium.launch(args=['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader'])
    pg = b.new_page(viewport={'width': 1500, 'height': 980}, device_scale_factor=1)
    pg.goto(url + '?stride=200'); pg.wait_for_function('window.__ready === true', timeout=120000)
    for sid in ['3126271411607701760', '2154986101170101504']:
        for sm in (True, False):
            pg.set_checked('#smooth', sm)
            pg.evaluate(f'window.__findSourceId("{sid}")'); time.sleep(1.2)
            pg.locator('#corner').screenshot(path=os.path.join(out, f'corner_{sid}_{"smooth" if sm else "raw"}.png'))
    b.close()

# dataset switching: same star in the calibrated and original e2e datasets
from astropy.table import Table
t = Table.read('/export/linnunrata/jls/home_offload/decima_calib/e2e/e2e_input.fits')
ok = np.isfinite(np.asarray(t['k_AgeRGB'], float)) & (np.asarray(t['logg'], float) < 3)
sid = int(t['source_id'][np.where(ok)[0][5]])
with sync_playwright() as p:
    b = p.chromium.launch(args=['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader'])
    pg = b.new_page(viewport={'width': 1500, 'height': 1100}, device_scale_factor=1)
    pg.goto(url + f'?ds=e2e_calibrated#{sid}'); pg.wait_for_function('window.__ready === true', timeout=120000)
    pg.wait_for_selector('#corner', timeout=20000); time.sleep(0.8)
    a1 = pg.evaluate('window.__lastRecord.info.age_p50')
    pg.screenshot(path=os.path.join(out, 'ds_calibrated.png'), full_page=True)
    pg.select_option('#dataset', 'e2e_original')
    pg.wait_for_function('window.__ready === true && window.__lastRecord', timeout=120000)
    pg.wait_for_selector('#corner', timeout=20000); time.sleep(0.8)
    a2 = pg.evaluate('window.__lastRecord.info.age_p50')
    print(f'dataset switch: {sid} url={pg.url.split("/")[-1]} age_p50 calibrated {a1:.2f} -> original {a2:.2f} Gyr')
    pg.locator('#corner').screenshot(path=os.path.join(out, 'ds_original_corner.png'))
    b.close()
