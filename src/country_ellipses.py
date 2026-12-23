"""80% confidence ellipse of each country's mean position, for the dashboard.

Scores every World/European Values respondent with the saved projection (imputed,
as for the published centroids: compute_weights.py --impute), then fits a
Hotelling T^2 ellipse of the S017-weighted mean per country (weighted covariance,
Kish effective n), as compare.py does for models. This treats each country's
respondents as a simple random sample: the surveys' clustering, strata and waves
are ignored beyond the weights, so the ellipses are likely too narrow.

Writes out/country_ellipses.js (window.COUNTRY_ELLIPSES = {country: {ea, eb, etheta, en, neff}}: en respondents placed,
neff Kish's effective sample size used for the ellipse).
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from compare import hotelling_ellipse
from compute_weights import FEATURES, S003_FILE, load_ivs
from impute import map_coords

OUT = Path(__file__).parent.parent / 'out'
CONF = 0.80


def main() -> None:
    dx = load_ivs()
    X = dx[FEATURES].astype(float).values
    weights = np.loadtxt(OUT / 'weights.txt')
    means = np.loadtxt(OUT / 'column_means.txt')
    sds = np.loadtxt(OUT / 'column_sds.txt')
    R = np.loadtxt(OUT / 'item_correlations.txt')
    xy = map_coords(X, means, sds, weights, R=R)
    dx = dx.assign(x=xy[:, 0], y=xy[:, 1]).dropna(subset=['x', 'y'])

    s003 = pd.read_csv(S003_FILE).rename(columns={'s003': 'S003', 'country.territory': 'country'})
    names = dict(zip(s003['S003'], s003['country']))
    centroids = pd.read_csv(OUT / 'country_centroids.csv').set_index('country')

    out, worst = {}, 0.0
    for code, g in dx.groupby('S003'):
        name = names.get(code)
        if name not in centroids.index:
            continue
        e = hotelling_ellipse(g['x'].values, g['y'].values, CONF, w=g['S017'].values)
        if e is None:
            continue
        c = centroids.loc[name]
        worst = max(worst, abs(np.average(g['x'], weights=g['S017']) - c['surv-self']),
                    abs(np.average(g['y'], weights=g['S017']) - c['trad-sec']))
        out[name] = {k: v if k in ('en', 'neff') else round(float(v), 5) for k, v in e.items()}

    if worst > 1e-6:
        raise SystemExit(f'Means differ from country_centroids.csv by up to {worst:.3g}; rerun compute_weights.py --impute')
    (OUT / 'country_ellipses.js').write_text('window.COUNTRY_ELLIPSES = ' + json.dumps(out, indent=0) + ';\n')
    ea = sorted(v['ea'] for v in out.values())
    print(f'{len(out)} countries; semi-major axis median {ea[len(ea) // 2]:.3f}, max {ea[-1]:.3f}')


if __name__ == '__main__':
    main()
