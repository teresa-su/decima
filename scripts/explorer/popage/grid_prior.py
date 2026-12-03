"""Marginal age prior implied by DECIMA's prior: flat box in (feh, alpha, log_age, EEP) x IMF dm/dEEP, on-isochrone only."""
import numpy as np, sys
d = np.load(sys.argv[1]); c = [str(x) for x in d['columns']]
print({k: d[k].shape for k in d.files}); print(c)
a = d['ages']; e = d['eep_grid']
print('ages', a[0], a[1], a[-1], len(a), 'eep', d['min_eep'], d['max_eep'], 'feh', d['met'][[0, -1]], 'alpha', d['alpha'][[0, -1]])
g = d['grid_cube'][..., c.index('ln_dm_dEEP_prior')]
w = np.where(np.isfinite(g), np.exp(g), 0.0)
m = (e >= d['min_eep']) & (e <= d['max_eep'])
n = w[..., m].sum(axis=(0, 1, 3))
np.savetxt(sys.argv[2], np.c_[a, n], header='log_age  prior_marginal_unnorm (sum over feh,alpha,eep grid of exp(ln_dm_dEEP))')
print(np.c_[a, n / n.max()][::3])
