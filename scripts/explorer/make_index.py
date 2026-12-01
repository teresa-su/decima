"""Write the page's dataset menu (datasets.json) for the given dataset versions, in menu order.
Each entry: id (public, used in ?ds=), path (folder under DATA_DIR, changes with the version), name, description, N.
usage: python make_index.py DATA_DIR ID/VERSION [ID/VERSION ...] [--out FILE]   (default DATA_DIR/datasets.json)"""
import argparse, json, os

ap = argparse.ArgumentParser()
ap.add_argument('data'); ap.add_argument('paths', nargs='+'); ap.add_argument('--out')
a = ap.parse_args()
ds = []
for p in a.paths:
    j = json.load(open(os.path.join(a.data, p, 'meta.json')))
    ds.append(dict(id=j['id'], path=p, name=j['name'], description=j.get('description', ''), N=j['N']))
assert len({d['id'] for d in ds}) == len(ds), 'one version per id'
json.dump(ds, open(a.out or os.path.join(a.data, 'datasets.json'), 'w'), indent=1)
print('\n'.join(f"{x['id']:24s} {x['path']:28s} {x['N']:>9d}  {x['name']}" for x in ds))
