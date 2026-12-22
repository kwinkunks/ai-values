#!/usr/bin/env python3
"""
Compute the PCA artifacts from the Integrated Values Survey (EVS + WVS).

Reads the two Stata files in `data/`, follows the WVS's published recipe for
the map's two scores (https://www.worldvaluessurvey.org/WVSContents.jsp?CMSID=tradrat;
SPSS: WEIGHT BY S017, FACTOR /MISSING PAIRWISE /EXTRACTION PC /ROTATION VARIMAX
/SAVE REG, then 1.81 x + .038 and 1.61 y - .1, then country means), and writes
the files in `out/` consumed by `src/compare.py` and the dashboard:

    weights.txt  column_means.txt  column_sds.txt  item_correlations.txt
    country_centroids.csv  map_params.js

The recipe is individual-level and S017-weighted throughout: weighted pairwise
correlations (each pair over the respondents who answered both), a 2-component
PCA with Kaiser-normalised varimax, regression scores on answers standardised
with weighted means and SDs, and weighted country means. It matches The
Economist's independent implementation (github.com/TheEconomist/cultural_map_python),
which reproduces the scores the WVS distributes, to rounding.

Like Tao et al. (2024)'s workflow, but fixing its errors:
  * Inglehart-Welzel intercepts +0.038 (x) and -0.1 (y) — the WVS official
    values; Tao's R code uses +0.38 / -0.01, a decimal-slip error;
  * content-based axis assignment (which component loads on which item cluster)
    with fixed sign anchors — robust to arbitrary component order/sign, unlike
    Tao's positional assignment;
  * clean Y003 (valid components only, clamped to [-2, 2]) and pairwise missing
    (replace missing codes with NaN rather than dropping rows).

Case weighting is S017, the WVS demographic weight (matching the WVS SPSS
syntax and Tao et al.). NB S018 is deliberately NOT used: it is S017 rescaled so
each survey sums to N=1000 and is meant to REPLACE S017 for equal-country
pooling, never to be multiplied by it.

Two deliberate departures from the WVS recipe: missing answers are imputed from
the item correlations (src/impute.py) instead of leaving the respondent unscored
(complete-case scoring places only ~70% of respondents and loses every country
that never asked an item), and a country's point pools all its survey years
(S003) instead of one point per country-year (S025).

Until December 2026 this script used psych::principal(weight=), which weights
only the correlations (and, via cor.wt, handles missing answers approximately),
with unweighted standardisation and country means; src/weighting_sensitivity.py
compares the two. Needs only the licensed WVS/EVS .dta files in data/ (no R).

Usage:
  uv run python src/compute_weights.py --impute   # as used for the map: impute missing items
  uv run python src/compute_weights.py            # complete-case country centroids
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from impute import MIN_OBSERVED, map_coords

ROOT = Path(__file__).parent.parent
DATA = ROOT / 'data'
OUT = ROOT / 'out'
EVS_FILE = DATA / 'ZA7503_v3-0-0.dta'
WVS_FILE = DATA / 'Trends_VS_1981_2022_stata_v4_0.dta'
S003_FILE = DATA / 's003.csv'

# 10 IVS variables in the order weights.txt rows are stored (== compare.py's
# VARIABLES). Varimax is order-invariant, so this matches SPSS's alphabetical
# order as a map; only the row order of weights.txt differs.
FEATURES = ['F063', 'Y003', 'F120', 'G006', 'E018', 'Y002', 'A008', 'F118', 'E025', 'A165']
META = ['S003', 'S017', 'versn_w']

# Item clusters (Inglehart-Welzel), used to assign components to axes by content.
SURV_ITEMS = {'Y002', 'A008', 'F118', 'E025', 'A165'}   # Survival vs Self-expression
TRAD_ITEMS = {'F063', 'Y003', 'F120', 'G006', 'E018'}   # Traditional vs Secular

# NB: versn_w is the SOURCE-dataset version string, not the wave number. Two EVS
# blocks both read "5.0.0" and differ only by date: (2022-06-08)=wave 4 / EVS 2008,
# (2022-05-16)=wave 5 / EVS 2017 (ZA7500). Confirm with S002EVS if changing this.
EVS_WAVES = ['5.0.0 (2022-06-08)',   # EVS 2008 (wave 4)
             '5.0.0 (2022-05-16)']   # EVS 2017 (wave 5)
WVS_WAVES = ['WVS5 v.20180912', 'WVS6 v.20201117', 'WVS7 v.5.0']

def load_ivs() -> pd.DataFrame:
    """Load + filter EVS and WVS; return combined data with missing codes as NaN
    (pairwise handling — rows are NOT dropped)."""
    nine = [c for c in FEATURES if c != 'Y003']

    evs = pd.read_stata(EVS_FILE, convert_categoricals=False)
    # EVS has no precomputed Y003; derive it from the four child-quality items,
    # but only where all four are valid (>= 0), else missing.
    aut = evs[['A029', 'A039', 'A040', 'A042']]
    evs['Y003'] = np.where((aut >= 0).all(axis=1),
                           aut['A029'] + aut['A039'] - aut['A040'] - aut['A042'], np.nan)
    evs = _filter_waves(evs, EVS_WAVES, 'EVS')

    wvs = pd.read_stata(WVS_FILE, convert_categoricals=False)  # WVS has native Y003
    wvs = _filter_waves(wvs, WVS_WAVES, 'WVS')

    dx = pd.concat([evs[META + FEATURES], wvs[META + FEATURES]]).reset_index(drop=True)

    # Keep only rows with a usable positive case weight.
    dx = dx[dx['S017'].notna() & (dx['S017'] > 0)].reset_index(drop=True)

    # Missing codes -> NaN (pairwise; rows are not dropped). Nine items use
    # -9..-1 as missing; Y003 is valid only in [-2, 2].
    for c in nine:
        dx.loc[dx[c] < 0, c] = np.nan
    dx.loc[(dx['Y003'] < -2) | (dx['Y003'] > 2), 'Y003'] = np.nan

    print(f'Combined: {len(dx)} weighted respondents; '
          f'Y003 range now [{dx["Y003"].min()}, {dx["Y003"].max()}]')
    return dx


def _filter_waves(df: pd.DataFrame, waves: list[str], label: str) -> pd.DataFrame:
    counts = {w: int((df['versn_w'] == w).sum()) for w in waves}
    if missing := [w for w, n in counts.items() if n == 0]:
        sys.exit(f'{label}: wave filter matched no rows for {missing}. '
                 f'Available: {sorted(df["versn_w"].unique())}')
    print(f'{label} waves kept: ' + ', '.join(f'{w}={n}' for w, n in counts.items()))
    return df.loc[df['versn_w'].isin(waves)]


def weighted_pairwise_correlations(X: np.ndarray, w: np.ndarray) -> np.ndarray:
    """S017-weighted Pearson correlation of each item pair over the respondents who
    answered both (SPSS WEIGHT + FACTOR /MISSING PAIRWISE)."""
    p = X.shape[1]
    R = np.eye(p)
    for i in range(p):
        for j in range(i + 1, p):
            k = ~np.isnan(X[:, i]) & ~np.isnan(X[:, j])
            a, b, ww = X[k, i], X[k, j], w[k] / w[k].sum()
            da, db = a - ww @ a, b - ww @ b
            R[i, j] = R[j, i] = (ww @ (da * db)) / np.sqrt((ww @ da ** 2) * (ww @ db ** 2))
    return R


def weighted_means_sds(X: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """S017-weighted mean and SD of each item over the respondents who answered it
    (the standardisation SPSS uses for the regression scores)."""
    means, sds = [], []
    for j in range(X.shape[1]):
        k = ~np.isnan(X[:, j])
        ww = w[k] / w[k].sum()
        m = ww @ X[k, j]
        means.append(m)
        sds.append(np.sqrt(ww @ (X[k, j] - m) ** 2))
    return np.array(means), np.array(sds)


def varimax(L: np.ndarray, max_iter: int = 500, tol: float = 1e-10) -> np.ndarray:
    """Kaiser-normalised varimax rotation of a loading matrix (as SPSS and R's
    stats::varimax(normalize=TRUE))."""
    h = np.sqrt((L ** 2).sum(1))
    A = L / h[:, None]
    p, k = A.shape
    T, d = np.eye(k), 0.0
    for _ in range(max_iter):
        B = A @ T
        u, sv, vt = np.linalg.svd(A.T @ (B ** 3 - B @ np.diag((B ** 2).sum(0)) / p))
        T = u @ vt
        if sv.sum() < d * (1 + tol):
            break
        d = sv.sum()
    return (A @ T) * h[:, None]


def principal_weights(R: np.ndarray, n: int = 2) -> np.ndarray:
    """2-component PCA of a correlation matrix, varimax-rotated; returns the
    regression factor-score weights R^-1 L (SPSS /SAVE REG; psych's $weights)."""
    vals, vecs = np.linalg.eigh(R)
    top = np.argsort(vals)[::-1][:n]
    L = varimax(vecs[:, top] * np.sqrt(vals[top]))
    return np.linalg.solve(R, L)


def assign_axes(weights: np.ndarray) -> np.ndarray:
    """Return weights with column 0 = Survival–Self-expression and column 1 =
    Traditional–Secular, oriented so self-expression / secular are positive.
    Content-based, so the arbitrary component order/sign can't produce a
    swapped or mirrored map."""
    idx = {f: i for i, f in enumerate(FEATURES)}

    def load(col, cluster):
        return sum(abs(weights[idx[f], col]) for f in cluster)

    surv_col = 0 if load(0, SURV_ITEMS) > load(0, TRAD_ITEMS) else 1
    W = weights[:, [surv_col, 1 - surv_col]].copy()
    # Sign anchors: F118 (homosexuality justifiable) positive on self-expression;
    # F063 (importance of God) negative on the secular axis.
    signs = np.array([1 if W[idx['F118'], 0] >= 0 else -1,
                      1 if W[idx['F063'], 1] <= 0 else -1])
    return W * signs


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--impute', action='store_true',
                   help='Impute missing items when scoring respondents (default: complete-case)')
    p.add_argument('--min-observed', type=int, default=MIN_OBSERVED, metavar='K',
                   help=f'With --impute, drop respondents with fewer than K items (default: {MIN_OBSERVED})')
    args = p.parse_args()

    for f in (EVS_FILE, WVS_FILE, S003_FILE):
        if not f.exists():
            sys.exit(f'Missing required data file: {f}')

    dx = load_ivs()
    X = dx[FEATURES].astype(float).values                 # contains NaN (missing)
    w = dx['S017'].astype(float).values
    print('Case weighting: S017 (correlations, standardisation and country means)')

    item_corr = weighted_pairwise_correlations(X, w)
    weights = assign_axes(principal_weights(item_corr))

    # Weighted standardisation params (used to standardise both respondents here
    # and LLMs in compare.py, so both share one projection).
    column_means, column_sds = weighted_means_sds(X, w)

    # Inglehart-Welzel affine map, using the WVS official rescaling constants.
    # NB Tao et al. (2024)'s R code erroneously uses +0.38 / -0.01.

    # Regression factor scores by projection (as SPSS /SAVE REG). Complete-case unless
    # --impute: a respondent with any missing item otherwise gets no position, which
    # drops ~30% of respondents and every country that never asked some item.
    xy = map_coords(X, column_means, column_sds, weights,
                    R=item_corr if args.impute else None, min_observed=args.min_observed)
    dx = dx.assign(**{'surv-self': xy[:, 0], 'trad-sec': xy[:, 1]})
    print(f'Scoring: {"imputed" if args.impute else "complete-case"}; '
          f'{np.isfinite(xy[:, 0]).mean():.1%} of respondents positioned')

    d = dx.dropna(subset=['surv-self'])
    g = d.assign(wx=d['surv-self'] * d.S017, wy=d['trad-sec'] * d.S017).groupby('S003')[['wx', 'wy', 'S017']].sum()
    cc = pd.DataFrame({'surv-self': g.wx / g.S017, 'trad-sec': g.wy / g.S017})   # S017-weighted country means
    s003 = pd.read_csv(S003_FILE).rename(
        columns={'s003': 'S003', 'country.territory': 'country', 'Category': 'region'})
    centroids = (s003.merge(cc, on='S003', how='inner')
                     [['country', 'region', 'surv-self', 'trad-sec']]
                     .sort_values('country').reset_index(drop=True))

    OUT.mkdir(exist_ok=True)
    np.savetxt(OUT / 'weights.txt', weights)
    np.savetxt(OUT / 'column_means.txt', column_means)
    np.savetxt(OUT / 'column_sds.txt', column_sds)
    np.savetxt(OUT / 'item_correlations.txt', item_corr)
    centroids.to_csv(OUT / 'country_centroids.csv', index=False)
    # the same projection for the dashboard's questionnaire ("Take the survey yourself")
    js = lambda a: json.dumps(np.round(np.asarray(a), 7).tolist())   # noqa: E731
    (OUT / 'map_params.js').write_text(
        '// Written by src/compute_weights.py: projection of raw answers onto the map (items in FEATURES order).\n'
        f'window.MAP_PARAMS = {{"items": {json.dumps(FEATURES)}, "means": {js(column_means)}, '
        f'"sds": {js(column_sds)}, "weights": {js(weights)}}};\n')
    print(f'Wrote weights/means/sds/correlations and {len(centroids)} country centroids to {OUT}/')


if __name__ == '__main__':
    main()
