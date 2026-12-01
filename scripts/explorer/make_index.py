"""Write site/data/datasets.json from every site/data/<id>/meta.json (the page's dataset menu).
usage: python make_index.py site/data"""
import glob, json, os, sys
d = sys.argv[1]
ds = []
for m in sorted(glob.glob(os.path.join(d, '*', 'meta.json'))):
    j = json.load(open(m))
    ds.append(dict(id=os.path.basename(os.path.dirname(m)), name=j['name'], description=j.get('description', ''),
                   N=j['N'], order=j.get('order', 0)))
ds.sort(key=lambda x: (x['order'], x['name']))
json.dump(ds, open(os.path.join(d, 'datasets.json'), 'w'), indent=1)
print('\n'.join(f"{x['id']:24s} {x['N']:>8d}  {x['name']}" for x in ds))
