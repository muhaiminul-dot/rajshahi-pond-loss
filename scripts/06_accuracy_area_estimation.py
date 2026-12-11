"""Accuracy and area-adjusted estimates from the stratified reference sample.
import os
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

Area: stratified estimator (Olofsson et al. 2014).
User's, producer's and overall accuracy: ratio estimators for a sample whose
strata differ from the map classes (Stehman 2014).
Run from the repository root:  python scripts/06_accuracy_area_estimation.py
"""
import json
import numpy as np
import pandas as pd
from PIL import Image

PIX_KM2 = 15 * 15 / 1e6
CODE = {1: 'W', 2: 'B', 3: 'V', 4: 'V', 5: 'S'}          # map codes -> classes
NAME = {'W': 'Water', 'B': 'Built-up', 'V': 'Vegetation', 'S': 'Bare soil'}

pts = pd.read_csv('ref/reference_points_labelled.csv')
Nh = {int(k): v for k, v in json.load(open('ref/strata_counts.json')).items()}
N = sum(Nh.values())
A = N * PIX_KM2
INSIDE = np.load('ref/inside.npy')   # pixels inside the RCC boundary

MAPS = {'2000': ('gee/cls2000_15m.tif', 'ref2000'),
        '2014': ('gee/cls2014_15m.tif', 'ref2014'),
        '2024': ('gee/cls2024_L9_15m.tif', 'ref2024'),
        '2024S2': ('gee/cls2024_S2_15m.tif', 'ref2024')}


def strat_total(y):
    """Stratified estimate of a population mean of y, and its variance."""
    m, v = 0.0, 0.0
    for h, g in pts.assign(y=y).groupby('stratum'):
        W, n = Nh[h] / N, len(g)
        m += W * g.y.mean()
        v += W ** 2 * (1 - n / Nh[h]) * g.y.var(ddof=1) / n
    return m, v


def ratio(yv, xv):
    """Stehman (2014) ratio estimator R = Y/X with its standard error."""
    d = pts.assign(y=yv, x=xv)
    Y = sum(Nh[h] * g.y.mean() for h, g in d.groupby('stratum'))
    X = sum(Nh[h] * g.x.mean() for h, g in d.groupby('stratum'))
    R = Y / X
    var = 0.0
    for h, g in d.groupby('stratum'):
        n = len(g)
        s2 = (g.y.var(ddof=1) + R ** 2 * g.x.var(ddof=1)
              - 2 * R * np.cov(g.y, g.x, ddof=1)[0, 1])
        var += Nh[h] ** 2 * (1 - n / Nh[h]) * s2 / n
    return R, np.sqrt(max(var, 0.0)) / X


rows = []
for tag, (path, refcol) in MAPS.items():
    m = np.array(Image.open(path))
    mc = pd.Series(m[pts.row, pts.col]).map(CODE).values
    rc = pts[refcol].values
    oa, oav = strat_total((mc == rc).astype(float))
    for k in 'WBVS':
        ua, uase = ratio(((mc == k) & (rc == k)).astype(float), (mc == k).astype(float))
        pa, pase = ratio(((mc == k) & (rc == k)).astype(float), (rc == k).astype(float))
        p, v = strat_total((rc == k).astype(float))
        mapped = (np.isin(m, [c for c, n in CODE.items() if n == k]) & INSIDE).sum() * PIX_KM2
        rows.append(dict(map=tag, cls=NAME[k], UA=ua, UA_se=uase, PA=pa, PA_se=pase,
                         mapped_km2=mapped, adj_km2=A * p, adj_ci95=1.96 * A * np.sqrt(v),
                         OA=oa, OA_se=np.sqrt(oav)))
out = pd.DataFrame(rows)
out.to_csv('res/accuracy_area_adjusted_reproduced.csv', index=False)
print(out.round(3).to_string(index=False))
