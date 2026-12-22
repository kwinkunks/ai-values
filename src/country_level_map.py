#!/usr/bin/env python3
"""
Robustness check (review remark 4): the map from country means, as Inglehart and Welzel built it, against this
project's individual-level reconstruction (after Tao et al. 2024).

The textbook map is a factor analysis of country-level item means; ours is a weighted PCA of 396,000 respondents.
The two covariance matrices differ by the within-country part. Here:

  1. each country's mean answer per item (respondents as in compute_weights.py; S017-weighted, over those who
     answered); a country that never asked an item gets it imputed from the country-level correlations;
  2. a 2-component varimax PCA (as for the map) on the correlations of the country means; axes assigned by content as in
     compute_weights.assign_axes; factor-score weights;
  3. countries and models scored the same way: a model's item vector is its mean answer over the interviews it
     completed (the balanced survey, as in out/coords.js), standardised with the country-level means and SDs;
  4. the country-level map aligned to the current one by rotation, uniform scale and shift fitted on the countries
     (Procrustes), so distances are in the current map's units; the same transform is applied to models.

Then: loadings (structure) at both levels; how far countries and models move; nearest-country changes; models nearest
a European country; the country nearest the model mean; the spread of models against countries.

    uv run python src/country_level_map.py > out/country_level_map.txt
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import orthogonal_procrustes
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).parent))
from compute_weights import FEATURES, S003_FILE, assign_axes, load_ivs, principal_weights   # noqa: E402
from impute import impute_standardised                                     # noqa: E402
import compare as C                                                       # noqa: E402

ROOT = Path(__file__).parent.parent
OUT = ROOT / 'out'
EUROPE = {'Protestant Europe', 'Catholic Europe'}   # as on the poster (poster/figures.py)
LABEL = {'F063': 'God', 'Y003': 'child qualities', 'F120': 'abortion', 'G006': 'national pride',
         'E018': 'respect for authority', 'Y002': 'national goals', 'A008': 'happiness', 'F118': 'homosexuality',
         'E025': 'petition', 'A165': 'trust'}
TEXTBOOK = {f: 'trad-sec' for f in ('F063', 'Y003', 'F120', 'G006', 'E018')} | \
           {f: 'surv-self' for f in ('Y002', 'A008', 'F118', 'E025', 'A165')}


def principal(R):
    """2-component varimax PCA of a correlation matrix, as for the map (compute_weights.principal_weights): score
    weights with axes assigned by content, and the loadings (item-component correlations)."""
    W = assign_axes(principal_weights(R))
    return W, R @ W / np.sqrt(np.diag(W.T @ R @ W))


def country_means(dx):
    w = dx.S017.to_numpy()
    rows = {}
    for c, g in dx.groupby('S003'):
        X, ww = g[FEATURES].to_numpy(float), w[g.index]
        obs = ~np.isnan(X)
        rows[c] = np.where(obs.any(0), np.nansum(X * ww[:, None], 0) / np.maximum((obs * ww[:, None]).sum(0), 1e-12),
                           np.nan)
    s003 = pd.read_csv(S003_FILE).rename(columns={'s003': 'S003', 'country.territory': 'country', 'Category': 'region'})
    M = pd.DataFrame.from_dict(rows, orient='index', columns=FEATURES)
    M = M.join(s003.set_index('S003')[['country', 'region']], how='inner').set_index('country').sort_index()
    return M[FEATURES], M['region']


def model_means():
    experiments = json.loads(C.EXPERIMENTS_FILE.read_text())
    df = C.load_responses(latest_only=True, drop_reordered=False, drop_off_map=False)
    ids = {int(k) for k, v in experiments.items() if v.get('study') == 'balanced'}
    df = df[df.experiment_id.isin(ids)]
    df = df[df.groupby('experiment_id').experiment_id.transform('size') >= 30]
    df = df.assign(model=df.experiment_id.astype(str).map({k: v['label'] for k, v in experiments.items()}))
    df = df[df[FEATURES].notna().sum(axis=1) >= C.MIN_OBSERVED]      # interviews that are positioned on the map
    return df.groupby('model')[FEATURES].mean()


def nearest(P, Q, names):
    d = np.hypot(*(P[:, None] - Q[None]).transpose(2, 0, 1))
    return names[d.argmin(1)]


def summary(cc, mm, region):
    names = cc.index.to_numpy()
    near = pd.Series(nearest(mm.to_numpy(), cc.to_numpy(), names), index=mm.index)
    sd = lambda a: a.std(ddof=1)  # noqa: E731
    return near, {
        'models nearest a European country': f'{int(region.loc[near].isin(EUROPE).sum())} of {len(mm)}',
        'nearest to the model mean': nearest(mm.mean().to_numpy()[None], cc.to_numpy(), names)[0],
        'model SD / country SD, x': sd(mm.iloc[:, 0]) / sd(cc.iloc[:, 0]),
        'model SD / country SD, y': sd(mm.iloc[:, 1]) / sd(cc.iloc[:, 1]),
    }


def main():
    dx = load_ivs()
    M, region = country_means(dx)
    print(f'\n{len(M)} countries; countries missing an item: '
          + ', '.join(f'{f} {int(M[f].isna().sum())}' for f in FEATURES if M[f].isna().any()))

    # country-level PCA on countries that asked all ten items
    full = M.dropna()
    mu, sd = full.mean().to_numpy(), full.std(ddof=1).to_numpy()
    R = np.corrcoef(((full - mu) / sd).to_numpy().T)
    W, L = principal(R)
    ev = np.linalg.eigvalsh(R)[::-1]
    print(f'country-level PCA on {len(full)} countries with all ten items; 2 components explain {ev[:2].sum() / 10:.0%}')

    # the project's individual-level solution, for comparison (loadings = R_ind @ W_ind for component scores)
    R_ind, W_ind = np.loadtxt(OUT / 'item_correlations.txt'), np.loadtxt(OUT / 'weights.txt')
    L_ind = R_ind @ W_ind / np.sqrt(np.diag(W_ind.T @ R_ind @ W_ind))
    load = pd.DataFrame({'textbook axis': [TEXTBOOK[f] for f in FEATURES],
                         'individual x': L_ind[:, 0], 'individual y': L_ind[:, 1],
                         'country x': L[:, 0], 'country y': L[:, 1]},
                        index=[LABEL[f] for f in FEATURES])
    print('\nLoadings (item-component correlations)\n' + load.round(2).to_string())
    cong = [abs(L[:, k] @ L_ind[:, k]) / np.sqrt((L[:, k] ** 2).sum() * (L_ind[:, k] ** 2).sum()) for k in range(2)]
    print(f'congruence, country vs individual level: x {cong[0]:.2f}, y {cong[1]:.2f}')

    # score countries (imputing items a country never asked) and models
    Zc = impute_standardised(((M - mu) / sd).to_numpy(), R, min_observed=6)
    keep = ~np.isnan(Zc).any(1)
    S_c = pd.DataFrame(Zc[keep] @ W, index=M.index[keep])
    mm = model_means()
    S_m = pd.DataFrame(impute_standardised(((mm - mu) / sd).to_numpy(), R, min_observed=6) @ W, index=mm.index)

    # current map: countries and model means (coords.js)
    cur_c = pd.read_csv(OUT / 'country_centroids.csv').set_index('country')[['surv-self', 'trad-sec']]
    common = S_c.index.intersection(cur_c.index)
    A, B = S_c.loc[common].to_numpy(), cur_c.loc[common].to_numpy()
    a0, b0 = A.mean(0), B.mean(0)
    Rot, s = orthogonal_procrustes(A - a0, B - b0)
    scale = s / ((A - a0) ** 2).sum()
    fit = lambda P: (P - a0) @ Rot * scale + b0  # noqa: E731
    print(f'\nalignment on {len(common)} countries: rotation {np.degrees(np.arctan2(Rot[1, 0], Rot[0, 0])):.1f} degrees, '
          f'{"with" if np.linalg.det(Rot) < 0 else "no"} reflection')
    new_c = pd.DataFrame(fit(S_c.loc[common].to_numpy()), index=common, columns=['x', 'y'])
    new_m = pd.DataFrame(fit(S_m.to_numpy()), index=S_m.index, columns=['x', 'y'])

    js = (OUT / 'coords.js').read_text()
    rows = json.loads(js[js.index('['):js.rindex(']') + 1])
    cur_m = pd.DataFrame([(d['country'], d['x'], d['y']) for d in rows if d['country'] in new_m.index],
                         columns=['model', 'x', 'y']).set_index('model').loc[new_m.index]
    old_c = cur_c.loc[common].set_axis(['x', 'y'], axis=1)

    dc = np.hypot(*(new_c - old_c).to_numpy().T)
    dm = np.hypot(*(new_m - cur_m).to_numpy().T)
    P = old_c.to_numpy(); d = np.hypot(*(P[:, None] - P[None]).transpose(2, 0, 1)); np.fill_diagonal(d, np.inf)
    P2 = new_c.to_numpy(); d2 = np.hypot(*(P2[:, None] - P2[None]).transpose(2, 0, 1)); np.fill_diagonal(d2, np.inf)
    print(f'countries: per-axis r with the current map x {np.corrcoef(old_c.x, new_c.x)[0, 1]:.2f}, '
          f'y {np.corrcoef(old_c.y, new_c.y)[0, 1]:.2f}; shift median {np.median(dc):.2f}, max {dc.max():.2f} '
          f'({common[dc.argmax()]}); nearest country changes for {int((d.argmin(1) != d2.argmin(1)).sum())} of '
          f'{len(common)} (neighbours are typically {np.median(d.min(1)):.2f} apart)')
    print(f'models: shift median {np.median(dm):.2f}, max {dm.max():.2f} ({new_m.index[dm.argmax()]}); '
          f'rank correlation with the current map x {spearmanr(cur_m.x, new_m.x)[0]:.2f}, '
          f'y {spearmanr(cur_m.y, new_m.y)[0]:.2f}')

    # on the country-level map's own axes (no alignment): does x still order models as before, and y?
    nat_c, nat_m = S_c.loc[common], S_m
    print(f'own axes: model rank correlation with the current map x {spearmanr(cur_m.x, nat_m[0])[0]:.2f}, '
          f'y {spearmanr(cur_m.y, nat_m[1])[0]:.2f}; model SD / country SD x '
          f'{nat_m[0].std() / nat_c[0].std():.2f}, y {nat_m[1].std() / nat_c[1].std():.2f}')
    reg = region.loc[common]
    n_old, s_old = summary(old_c, cur_m, reg)
    n_new, s_new = summary(new_c, new_m, reg)
    print('\n' + pd.DataFrame({'individual level (current)': s_old, 'country level': s_new}).to_string(
        float_format=lambda v: f'{v:.2f}'))
    ch = n_old != n_new
    print(f'\nnearest country changes for {int(ch.sum())} of {len(ch)} models:')
    for m in ch[ch].index:
        print(f'  {m}: {n_old[m]} -> {n_new[m]}')


if __name__ == '__main__':
    main()
