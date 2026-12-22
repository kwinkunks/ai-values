#!/usr/bin/env python3
"""
How much do the map's weighting conventions matter? (Review remark 3.)

compute_weights.py fits the PCA on S017-weighted correlations (psych::principal(weight=)), but standardises answers
with unweighted means / SDs and averages respondents into countries unweighted. This script rebuilds the map four
ways from the same IVS data and compares countries and models:

    A  current: psych's weighted correlations; unweighted standardisation; unweighted country means
    B  weighted PCA and weighted standardisation; unweighted country means
    C  B with S017-weighted country means
    D  C, with the weighted correlations computed over jointly observed respondents (see below)

psych (checked on 2.6.5): with `weight=`, principal() calls cor.wt() and ignores use="pairwise". cor.wt normalises
each item's weights over ALL rows, including those where the item is missing, so with missing answers its weighted
means are pulled towards 0 and each covariance is summed only over respondents who answered both items while the
variances are summed over everyone who answered each one. D computes the weighted pairwise correlation properly.

Scoring is as in production (compute_weights.py --impute, src/impute.py), with each variant's own correlations.
Models: the balanced survey, as in out/coords.js (mean over positioned interviews).

    uv run python src/weighting_sensitivity.py      # needs R + psych and the licensed .dta files
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from compute_weights import FEATURES, S003_FILE, assign_axes, load_ivs   # noqa: E402
from impute import MIN_OBSERVED, map_coords                               # noqa: E402
import compare as C                                                       # noqa: E402

ROOT = Path(__file__).parent.parent
OUT = ROOT / 'out'
EUROPE = {'Protestant Europe', 'Catholic Europe'}   # as on the poster (poster/figures.py)
assert FEATURES == C.VARIABLES


def psych_cor_wt(X, w):
    """psych::cor.wt(X, w=matrix(w))$r, NaN-aware exactly as psych does it."""
    obs = ~np.isnan(X)
    W = np.repeat(w[:, None], X.shape[1], 1)
    wt = W / W.sum(0)                                   # normalised over all rows, observed or not
    means = np.nansum(X * wt, 0)
    xwt = np.sqrt(wt) * (X - means)
    xz = np.where(obs, xwt, 0.0)
    cov = xz.T @ xz
    d = np.sqrt(np.diag(cov))
    return cov / np.outer(d, d)


def weighted_pairwise_cor(X, w):
    """Weighted Pearson correlation for each item pair over respondents who answered both."""
    p = X.shape[1]
    R = np.eye(p)
    for i in range(p):
        for j in range(i + 1, p):
            k = ~np.isnan(X[:, i]) & ~np.isnan(X[:, j])
            a, b, ww = X[k, i], X[k, j], w[k] / w[k].sum()
            ma, mb = ww @ a, ww @ b
            R[i, j] = R[j, i] = (ww @ ((a - ma) * (b - mb))) / np.sqrt((ww @ (a - ma) ** 2) * (ww @ (b - mb) ** 2))
    return R


def weighted_mean_sd(X, w):
    m, s = [], []
    for j in range(X.shape[1]):
        k = ~np.isnan(X[:, j])
        ww = w[k] / w[k].sum()
        mu = ww @ X[k, j]
        var = (ww @ (X[k, j] - mu) ** 2) / (1 - (ww ** 2).sum())   # reliability-weighted, ~ddof=1
        m.append(mu); s.append(np.sqrt(var))
    return np.array(m), np.array(s)


def principal_from_r(R):
    """psych::principal on a correlation matrix: 2 components, varimax; factor-score weights, axes assigned."""
    from rpy2.robjects import default_converter, globalenv, numpy2ri, r
    from rpy2.robjects.conversion import localconverter
    r('suppressMessages(library(psych))')
    with localconverter(default_converter + numpy2ri.converter):
        globalenv['R_R'] = R
        r('pr <- principal(as.matrix(R_R), nfactors=2, rotate="varimax")')
        return assign_axes(np.asarray(r('pr$weights')))


def centroids(dx, xy, weighted):
    d = dx.assign(x=xy[:, 0], y=xy[:, 1]).dropna(subset=['x'])
    if weighted:
        g = d.assign(wx=d.x * d.S017, wy=d.y * d.S017).groupby('S003')[['wx', 'wy', 'S017']].sum()
        cc = pd.DataFrame({'x': g.wx / g.S017, 'y': g.wy / g.S017})
    else:
        cc = d.groupby('S003')[['x', 'y']].mean()
    s003 = pd.read_csv(S003_FILE).rename(columns={'s003': 'S003', 'country.territory': 'country', 'Category': 'region'})
    return s003.merge(cc.reset_index(), on='S003').set_index('country')[['region', 'x', 'y']].sort_index()


def model_answers():
    experiments = json.loads(C.EXPERIMENTS_FILE.read_text())
    df = C.load_responses(latest_only=True, drop_reordered=False, drop_off_map=False)
    ids = {int(k) for k, v in experiments.items() if v.get('study') == 'balanced'}
    df = df[df.experiment_id.isin(ids)]
    df = df[df.groupby('experiment_id').experiment_id.transform('size') >= 30]
    return df.assign(model=df.experiment_id.astype(str).map({k: v['label'] for k, v in experiments.items()}))


def nearest(points, cc):
    """Nearest country for each (x, y) row."""
    P = np.asarray(points)[:, None, :]
    d = np.hypot(*(P - cc[['x', 'y']].to_numpy()[None]).transpose(2, 0, 1))
    return cc.index.to_numpy()[d.argmin(1)]


def main():
    dx = load_ivs()
    X = dx[FEATURES].astype(float).to_numpy()
    w = dx.S017.astype(float).to_numpy()

    R_psych = psych_cor_wt(X, w)
    saved = np.loadtxt(OUT / 'item_correlations.txt')
    print(f'psych cor.wt reproduced: max |diff| vs saved item_correlations = {np.abs(R_psych - saved).max():.2e}')
    R_pair = weighted_pairwise_cor(X, w)
    um, us = np.nanmean(X, 0), np.nanstd(X, 0, ddof=1)
    wm, ws = weighted_mean_sd(X, w)
    psych_means = np.nansum(X * (w / w.sum())[:, None], 0)

    variants = {
        'A': dict(R=saved, W=np.loadtxt(OUT / 'weights.txt'), m=np.loadtxt(OUT / 'column_means.txt'),
                  s=np.loadtxt(OUT / 'column_sds.txt'), wc=False),
        'B': dict(R=R_psych, W=principal_from_r(R_psych), m=wm, s=ws, wc=False),
        'C': dict(R=R_psych, W=principal_from_r(R_psych), m=wm, s=ws, wc=True),
        'D': dict(R=R_pair, W=principal_from_r(R_pair), m=wm, s=ws, wc=True),
    }
    print(f'principal() on psych r reproduces saved weights: max |diff| = '
          f'{np.abs(variants["B"]["W"] - variants["A"]["W"]).max():.2e}')

    items = pd.DataFrame({'missing %': 100 * np.isnan(X).mean(0), 'mean': um, 'weighted mean': wm,
                          'psych weighted mean': psych_means, 'sd': us, 'weighted sd': ws}, index=FEATURES)
    print('\nItems\n' + items.round(3).to_string())
    iu = np.triu_indices(len(FEATURES), 1)
    print(f'\nCorrelations, psych vs jointly-observed weighted: median |diff| {np.median(np.abs(R_psych - R_pair)[iu]):.3f}, '
          f'max {np.abs(R_psych - R_pair)[iu].max():.3f}')
    k = np.abs(R_psych - R_pair)[iu].argmax()
    print(f'  largest: {FEATURES[iu[0][k]]}-{FEATURES[iu[1][k]]}: psych {R_psych[iu][k]:.3f}, pairwise {R_pair[iu][k]:.3f}')

    llm = model_answers()
    LX = llm[FEATURES].astype(float).to_numpy()
    out = {}
    for name, v in variants.items():
        xy = map_coords(X, v['m'], v['s'], v['W'], R=v['R'], min_observed=MIN_OBSERVED)
        cc = centroids(dx, xy, v['wc'])
        lxy = map_coords(LX, v['m'], v['s'], v['W'], R=v['R'], min_observed=MIN_OBSERVED)
        mm = llm.assign(x=lxy[:, 0], y=lxy[:, 1]).dropna(subset=['x']).groupby('model')[['x', 'y']].mean()
        out[name] = dict(cc=cc, mm=mm, W=v['W'])

    A = out['A']
    check = pd.read_csv(OUT / 'country_centroids.csv').set_index('country')
    print(f'\nVariant A reproduces country_centroids.csv: max |diff| = '
          f'{np.abs(A["cc"][["x", "y"]].to_numpy() - check.loc[A["cc"].index, ["surv-self", "trad-sec"]].to_numpy()).max():.2e}')

    rows = []
    for name, o in out.items():
        cc, mm = o['cc'], o['mm']
        disp = np.hypot(*(cc[['x', 'y']].to_numpy() - A['cc'].loc[cc.index, ['x', 'y']].to_numpy()).T)
        nn = lambda c: nearest(c[['x', 'y']].to_numpy(), c)  # noqa: E731  (itself is nearest; take the 2nd)
        def nn2(c):
            P = c[['x', 'y']].to_numpy()
            d = np.hypot(*(P[:, None] - P[None]).transpose(2, 0, 1)); np.fill_diagonal(d, np.inf)
            return c.index.to_numpy()[d.argmin(1)]
        near_models = pd.Series(nearest(mm.to_numpy(), cc), index=mm.index)
        near_A = pd.Series(nearest(A['mm'].to_numpy(), A['cc']), index=A['mm'].index)
        mdisp = np.hypot(*(mm.to_numpy() - A['mm'].loc[mm.index].to_numpy()).T)
        rows.append({
            'variant': name,
            'country shift median': np.median(disp), 'country shift max': disp.max(),
            'largest shift': cc.index[disp.argmax()],
            'countries whose nearest country changes': int((nn2(cc) != nn2(A['cc'])).sum()),
            'model shift median': np.median(mdisp), 'model shift max': mdisp.max(),
            'models whose nearest country changes': int((near_models != near_A.loc[near_models.index]).sum()),
            'models nearest a European country': f"{int(cc.loc[near_models, 'region'].isin(EUROPE).sum())} of {len(mm)}",
            'nearest to the model mean': nearest(mm.mean().to_numpy()[None], cc)[0],
            'model median x, y': f'{mm.x.median():.2f}, {mm.y.median():.2f}',
        })
        o['near'] = near_models
    res = pd.DataFrame(rows).set_index('variant')
    pd.set_option('display.width', 200)
    print('\n' + res.T.to_string(float_format=lambda v: f'{v:.3f}'))
    for name in 'BCD':
        ch = out[name]['near'] != out['A']['near']
        if ch.any():
            print(f'\n{name}: nearest country changes: ' + '; '.join(
                f'{m}: {out["A"]["near"][m]} -> {out[name]["near"][m]}' for m in ch[ch].index))
    P = A['cc'][['x', 'y']].to_numpy()
    d = np.hypot(*(P[:, None] - P[None]).transpose(2, 0, 1)); np.fill_diagonal(d, np.inf)
    print(f'\nFor scale, in A: median distance from a country to its nearest country {np.median(d.min(1)):.3f}')
    for name in 'CD':
        disp = pd.Series(np.hypot(*(out[name]['cc'][['x', 'y']].to_numpy() - P).T), index=A['cc'].index)
        print(f'{name}: countries moving most: ' + ', '.join(f'{c} {v:.2f}' for c, v in disp.nlargest(6).items())
              + f'; {int((disp > 0.1).sum())} countries move more than 0.1')
    print('\nLoadings (score weights), A vs D:\n' + pd.DataFrame(
        np.c_[out['A']['W'], out['D']['W']], index=FEATURES, columns=['A x', 'A y', 'D x', 'D y']).round(3).to_string())


if __name__ == '__main__':
    main()
