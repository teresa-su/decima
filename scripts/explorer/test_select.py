"""Test click / lasso / filters / age axis. usage: PLAYWRIGHT_BROWSERS_PATH=... python test_select.py URL OUT"""
import os, sys, time
from playwright.sync_api import sync_playwright
url, out = sys.argv[1], sys.argv[2]
JS_DATA2PAGE = '''([vi, x, y]) => { const S = window.__S, v = S.views[vi], r = v.el.getBoundingClientRect();
  const W = v.el.clientWidth, H = v.el.clientHeight, L = 64, T = 44, w = W - 16 - L, h = H - 44 - T;  // PAD in app.js
  const [zx, zy] = v.vs.zoom, [tx, ty] = v.vs.target;
  const u = (x - v.xr[0]) / (v.xr[1] - v.xr[0]), q = (y - v.yr[0]) / (v.yr[1] - v.yr[0]);
  return [r.left + L + w / 2 + (u - tx) * 2 ** zx, r.top + T + h / 2 - (q - ty) * 2 ** zy]; }'''
def counts(pg):  # the sample size and what it counts (left column)
    return pg.inner_text('#count') + ' ' + pg.inner_text('#countof')


with sync_playwright() as p:
    b = p.chromium.launch(args=['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader'])
    pg = b.new_page(viewport={'width': 1500, 'height': 1000})
    errs = []; pg.on('pageerror', lambda e: errs.append(str(e))); pg.on('console', lambda m: m.type == 'error' and errs.append(m.text))
    pg.goto(url + '?stride=40'); pg.wait_for_function('window.__ready === true', timeout=120000)
    print('load:', counts(pg))
    # 1. click a real star in the Kiel view
    row = pg.evaluate('window.__S.views[0].rows[500]')
    x, y = pg.evaluate(f'window.__screenPos(0, {row})')
    pg.mouse.click(x, y); pg.wait_for_selector('#star h2', timeout=15000)
    print('kiel click row', row, '->', pg.inner_text('#star h2'), '| picked row', pg.evaluate('window.__S.sel'))
    # 2. lasso the red clump in the Kiel view (Teff 4550-4900, logg 2.25-2.65)
    pg.click('#lasso')
    poly = [(4900, 2.25), (4550, 2.25), (4550, 2.65), (4900, 2.65)]
    pts = [pg.evaluate(JS_DATA2PAGE, [0, t, g]) for t, g in poly]
    dense = []
    for i in range(4):
        (x0, y0), (x1, y1) = pts[i], pts[(i + 1) % 4]
        dense += [(x0 + (x1 - x0) * k / 6, y0 + (y1 - y0) * k / 6) for k in range(6)]
    pg.mouse.move(*dense[0]); pg.mouse.down()
    for q in dense[1:] + [dense[0]]: pg.mouse.move(*q)
    pg.mouse.up(); time.sleep(1.5)
    print('lasso:', counts(pg))
    pg.click('#lasso')
    pg.screenshot(path=os.path.join(out, 'lasso.png'))
    # 3. filter sigma(age)/age <= 0.2
    pg.evaluate("window.__addFilter('age_relerr', NaN, 0.2); window.__update()"); time.sleep(1.5)
    print('filter age_relerr<=0.2:', counts(pg))
    pg.screenshot(path=os.path.join(out, 'lasso_filter.png'))
    # 4. age axis Gyr vs log on the clicked star
    pg.evaluate(f'window.__selectRow({row})'); time.sleep(1)
    pg.locator('#corner').screenshot(path=os.path.join(out, 'corner_gyr.png'))
    pg.click('header summary')  # the View menu
    pg.select_option('#ageaxis', 'log'); time.sleep(1)
    pg.locator('#corner').screenshot(path=os.path.join(out, 'corner_log.png'))
    # 5. clear
    pg.click('#clearsel'); time.sleep(1.5); print('cleared:', counts(pg))
    print('errors:', errs or 'none')
    b.close()
