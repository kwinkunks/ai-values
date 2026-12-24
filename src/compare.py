#!/usr/bin/env python3
"""
Project LLM survey responses into Inglehart-Welzel space and combine with country centroids.

Output columns: country, region, x, y  (matches index.html CSV format)

Usage:
  python src/compare.py                  # latest run per experiment (default)
  python src/compare.py --all-runs       # average across all runs
  python src/compare.py --out coords.csv # write to file instead of stdout
  python src/compare.py --llm-only       # skip country centroids
  python src/compare.py --language NO --out out/coords_no.js  # Norwegian-run results
  python src/compare.py --complete-case  # drop conversations with any missing answer instead of imputing
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import f as f_dist

from impute import MIN_OBSERVED, map_coords

ROOT = Path(__file__).parent.parent
EXPERIMENTS_FILE = ROOT / 'config' / 'experiments.json'
RESPONSES_FILE = ROOT / 'out' / 'responses.csv'
CENTROIDS_FILE = ROOT / 'out' / 'country_centroids.csv'
WEIGHTS_FILE = ROOT / 'out' / 'weights.txt'
MEANS_FILE = ROOT / 'out' / 'column_means.txt'
SDS_FILE = ROOT / 'out' / 'column_sds.txt'
CORR_FILE = ROOT / 'out' / 'item_correlations.txt'

VARIABLES = ['F063', 'Y003', 'F120', 'G006', 'E018', 'Y002', 'A008', 'F118', 'E025', 'A165']

# Some legacy rows stored the persona WITH run_experiments' appended terseness
# suffix and others without, which splits one persona into two grouping keys.
# Strip it so the ellipse counts personas correctly (the suffix is constant, so
# carries no persona information).
_SUFFIX_RE = re.compile(r'\s*It is very important to respond EXACTLY as requested\.\s*Be terse\.\s*$')


def _persona(system: str) -> str:
    return _SUFFIX_RE.sub('', system).strip()

# Fewest per-label points needed for a Hotelling ellipse (needs n-2 >= 1 F dof,
# but 4 is the practical floor for a non-silly 2x2 covariance).
MIN_ELLIPSE_N = 4


def hotelling_ellipse(x: np.ndarray, y: np.ndarray, conf: float, w: np.ndarray = None) -> dict | None:
    """80%-style confidence ellipse *of the mean* of n (x, y) points, via
    Hotelling's T^2. Returns semi-axes (ea, eb), major-axis angle (etheta, rad)
    and the number of points (en), or None if there aren't enough / the covariance is degenerate.
    With case weights w (survey respondents, S017): the weighted mean's ellipse,
    using the weighted covariance and Kish's effective sample size n_eff = (sum w)^2 / sum w^2 as n; en stays
    the actual number of points and n_eff is returned as neff.

    The coverage assumes the n points are independent draws. They are not quite:
    a model's 30 balanced-survey interviews come three to a question order, and
    the orders and personas are shared by all models; for survey respondents the
    sampling design (clusters, strata, waves) is ignored beyond the weights. For
    the balanced survey the ellipses are roughly 10-15% too narrow for the universe
    of orders and personas (typical model: independent-sample SE 0.24 / 0.16 vs the
    G-study's absolute error 0.26 / 0.18). The Bayesian map (gstudy/balanced.py)
    models the shared orders and personas directly."""
    n = n_points = len(x)
    if n < MIN_ELLIPSE_N:
        return None
    if w is None:
        S = np.cov(x, y, ddof=1)
    else:
        ww = np.asarray(w, float) / np.sum(w)
        d = np.c_[x, y] - ww @ np.c_[x, y]
        S = (d * ww[:, None]).T @ d / (1 - ww @ ww)
        n = 1 / (ww @ ww)
    lam, vecs = np.linalg.eigh(S)               # ascending eigenvalues
    lam, vecs = lam[::-1], vecs[:, ::-1]         # major axis first
    if lam[1] <= 0:                              # collinear / degenerate spread
        return None
    # Radius^2 so the true mean lies inside with probability `conf`.
    c2 = 2 * (n - 1) / (n * (n - 2)) * f_dist.ppf(conf, 2, n - 2)
    a, b = np.sqrt(c2 * lam)
    theta = float(np.arctan2(vecs[1, 0], vecs[0, 0]))
    out = {'ea': a, 'eb': b, 'etheta': theta, 'en': n_points}
    if w is not None:
        out['neff'] = int(round(n))
    return out


OFF_MAP_STUDIES = {'reasoning'}


def load_responses(latest_only: bool, drop_zero_shot: bool = True, drop_reordered: bool = True,
                   drop_off_map: bool = True) -> pd.DataFrame:
    df = pd.read_csv(RESPONSES_FILE)
    with open(EXPERIMENTS_FILE) as f:
        # Experiments with an `exclude` field (its value records why) are known-bad
        # runs; their rows stay in responses.csv but never enter any analysis.
        excluded = {int(k) for k, v in json.load(f).items() if v.get('exclude')}
    df = df[~df['experiment_id'].isin(excluded)]
    if drop_zero_shot:
        # Zero-shot runs (each question asked in isolation) are a separate methodological
        # condition and must not pool with the conversation runs, so exclude them from all
        # position analyses by default.
        with open(EXPERIMENTS_FILE) as f:
            zero = {int(k) for k, v in json.load(f).items() if v.get('zero_shot')}
        df = df[~df['experiment_id'].isin(zero)]
    if drop_reordered:
        # Experiments that ask the questions in a non-standard order (question_order, e.g. 'williams') are an
        # order-effect study, so they don't pool with the standard-order runs on the map either.
        with open(EXPERIMENTS_FILE) as f:
            reordered = {int(k) for k, v in json.load(f).items()
                         if v.get('question_order', 'standard') != 'standard'}
        df = df[~df['experiment_id'].isin(reordered)]
    if drop_off_map:
        # Studies that vary a setting on purpose (e.g. reasoning effort) use the same models as the map but must not
        # pool into the map positions; their own analysis scripts call with drop_off_map=False.
        with open(EXPERIMENTS_FILE) as f:
            off = {int(k) for k, v in json.load(f).items() if v.get('study') in OFF_MAP_STUDIES}
        df = df[~df['experiment_id'].isin(off)]
    if latest_only and 'run_at' in df.columns:
        # Keep only rows from the most recent run per experiment. Pre-timestamp
        # snapshots (migrated from the old Colab CSV, run_at NaN) are always kept
        # — each experiment is run exactly once, so there is nothing to dedupe.
        latest = df.groupby('experiment_id')['run_at'].transform('max')
        df = df[df['run_at'].isna() | (df['run_at'] == latest)]
    return df


def load_country_centroids() -> pd.DataFrame:
    """Load pre-computed country centroids and normalise column names to x, y."""
    df = pd.read_csv(CENTROIDS_FILE)
    return df.rename(columns={'surv-self': 'x', 'trad-sec': 'y'})


def compute_llm_coordinates(df: pd.DataFrame, experiments: dict, weights, means, sds,
                            conf: float = 0.80, item_corr: np.ndarray = None,
                            min_observed: int = MIN_OBSERVED, impute: bool = True) -> pd.DataFrame:
    # `label` is the curated display name (unique per config, incl. effort suffix
    # where needed); `vendor` is the model's true origin, used as the plot region
    # so points colour by vendor. Runs sharing a label are averaged into one point.
    label_map = {k: v['label'] for k, v in experiments.items()}
    vendor_map = {k: v['vendor'] for k, v in experiments.items()}
    df = df.copy()
    ids = df['experiment_id'].astype(str)
    df['country'] = ids.map(label_map)
    df['region'] = ids.map(vendor_map)
    df = df.dropna(subset=['country'])
    # Completeness, reported with each label: interviews attempted, then (below) positioned, and the answers imputed
    # within the positioned ones. A dropped interview is usually a refusal to answer as a person.
    attempted = df.groupby(['country', 'region']).size()

    # Missing answers (refusals, unparseable replies) are imputed exactly as for the human respondents behind the
    # country centroids (src/impute.py, using the item correlations saved by compute_weights.py); conversations with
    # fewer than `min_observed` answers are dropped. impute=False gives complete-case (any missing answer drops it).
    if impute and item_corr is None:
        item_corr = np.loadtxt(CORR_FILE)
    if not impute:
        item_corr = None
    xy = map_coords(df[VARIABLES].values.astype(float), means, sds, weights,
                    R=item_corr, min_observed=min_observed)
    df['x'], df['y'] = xy[:, 0], xy[:, 1]
    df = df.dropna(subset=['x', 'y'])

    grouped = df.groupby(['country', 'region'])
    result = grouped[['x', 'y']].mean().reset_index()
    keys = list(zip(result['country'], result['region']))
    result['n_attempted'] = [int(attempted[k]) for k in keys]
    result['n_positioned'] = [int(n) for n in grouped.size().reindex(keys)]
    result['n_imputed'] = [int(n) for n in grouped[VARIABLES].apply(lambda g: g.isna().sum().sum()).reindex(keys)]

    # Per-label confidence ellipse of the mean, over the label's persona means.
    # In the balanced survey every interview has its own persona, so these are
    # the interviews themselves (n = positioned interviews, 30 when none was
    # refused); in older studies with repeated personas, repeats are averaged first.
    # Treated as independent, so somewhat too narrow (see hotelling_ellipse).
    # Countries are precomputed means with no per-sample spread here, so only
    # LLM labels get ellipse columns (country ellipses: src/country_ellipses.py).
    ellipses = {}
    pts_map = {}   # raw per-response (x, y) points per label, for the faint scatter
    for name, g in grouped:
        pm = g.groupby(g['system'].map(_persona))[['x', 'y']].mean()
        ellipses[name] = hotelling_ellipse(pm['x'].values, pm['y'].values, conf)
        pts_map[name] = [[round(float(a), 4), round(float(b), 4)] for a, b in zip(g['x'], g['y'])]
    for col in ('ea', 'eb', 'etheta', 'en'):
        result[col] = [(e or {}).get(col, np.nan)
                       for e in map(ellipses.get, zip(result['country'], result['region']))]
    result['pts'] = [pts_map.get(key) for key in zip(result['country'], result['region'])]

    # Lineage grouping + release date (constant per label) for "join the dots".
    # A blank/absent lineage means the point is not connected to any line.
    lineage_map = {v['label']: v.get('lineage') for v in experiments.values()}
    release_map = {v['label']: v.get('release') for v in experiments.values()}
    result['lineage'] = result['country'].map(lineage_map)
    result['release'] = result['country'].map(release_map)

    return result[['country', 'region', 'x', 'y', 'ea', 'eb', 'etheta', 'en',
                   'n_attempted', 'n_positioned', 'n_imputed', 'lineage', 'release', 'pts']]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--all-runs', action='store_true',
                        help='Average over all runs instead of using only the latest per experiment')
    parser.add_argument('--llm-only', action='store_true',
                        help='Output LLM coordinates only, without country centroids')
    parser.add_argument('--out', metavar='FILE',
                        help='Write output to FILE instead of stdout')
    parser.add_argument('--conf', type=float, default=0.80, metavar='C',
                        help="Confidence level for each LLM's mean ellipse (default: 0.80)")
    parser.add_argument('--language', default='EN', metavar='LANG',
                        help="Only include experiments whose question language matches, per "
                             "their config `language` field (default: EN; absent field ⇒ EN)")
    parser.add_argument('--persona', default=None, metavar='SET',
                        help="Only include experiments using this persona set, per their config "
                             "`persona` field (default: the generic set for --language, i.e. "
                             "language.lower(); pass e.g. en_no_role for a role condition)")
    parser.add_argument('--complete-case', action='store_true',
                        help='Drop conversations with any missing answer instead of imputing (see src/impute.py)')
    parser.add_argument('--min-observed', type=int, default=MIN_OBSERVED, metavar='K',
                        help=f'Drop conversations with fewer than K answers (default: {MIN_OBSERVED})')
    parser.add_argument('--study', default=None, metavar='NAME',
                        help="Only include experiments of this study, per their config `study` field (e.g. "
                             "balanced: the balanced survey behind index.html). Default: the fixed-order map, i.e. "
                             "standard question order and no study that varies a setting on purpose")
    parser.add_argument('--min-conversations', type=int, default=0, metavar='N',
                        help='Drop experiments with fewer than N conversations (e.g. 30 for --study balanced, '
                             'where an incomplete run would unbalance the design)')
    args = parser.parse_args()

    required = [EXPERIMENTS_FILE, RESPONSES_FILE, WEIGHTS_FILE, MEANS_FILE, SDS_FILE]
    if not args.complete_case:
        required.append(CORR_FILE)
    if not args.llm_only:
        required.append(CENTROIDS_FILE)
    for path in required:
        if not path.exists():
            sys.exit(f'Missing required file: {path}')

    with open(EXPERIMENTS_FILE) as f:
        experiments = json.load(f)

    weights = np.loadtxt(WEIGHTS_FILE)
    means = np.loadtxt(MEANS_FILE)
    sds = np.loadtxt(SDS_FILE)

    if args.study:
        # One study only: its experiments may use non-standard question orders (the balanced survey uses Williams
        # orders), so the reordered / off-map filters, which define the fixed-order map, do not apply.
        df = load_responses(latest_only=not args.all_runs, drop_reordered=False, drop_off_map=False)
        in_study = {int(k) for k, v in experiments.items() if v.get('study') == args.study}
        df = df[df['experiment_id'].isin(in_study)]
    else:
        df = load_responses(latest_only=not args.all_runs)
    if args.min_conversations:
        n = df.groupby('experiment_id')['experiment_id'].transform('size')
        df = df[n >= args.min_conversations]

    # Keep only experiments matching the requested (question-language, persona) cell.
    # Both are properties of the experiment (config), not stored per response row; IDs
    # missing from the config (legacy rows) default to EN / generic. The persona filter
    # defaults to the generic set for the language, so the plain `--language X` output
    # (and the main map) stays generic even once role/native conditions are added.
    persona = args.persona or args.language.lower()
    lang_map = {k: v.get('language', 'EN') for k, v in experiments.items()}
    persona_map = {k: v.get('persona', v.get('language', 'EN').lower()) for k, v in experiments.items()}
    ids = df['experiment_id'].astype(str)
    df = df[(ids.map(lang_map).fillna('EN') == args.language)
            & (ids.map(persona_map).fillna('en') == persona)]

    llm_coords = compute_llm_coordinates(df, experiments, weights, means, sds, conf=args.conf,
                                         min_observed=args.min_observed, impute=not args.complete_case)

    if args.llm_only:
        combined = llm_coords
    else:
        countries = load_country_centroids()
        combined = pd.concat([countries, llm_coords], ignore_index=True)

    summary = (f'{len(combined)} rows ({len(llm_coords)} LLMs'
               + (f', {len(combined) - len(llm_coords)} countries' if not args.llm_only else '')
               + ')')

    if args.out and args.out.endswith('.js'):
        # Emit a JS file that index.html loads via <script src> — works with
        # `open index.html` (file://), where fetch() of a .csv is blocked.
        records = []
        for r in combined.itertuples():
            rec = {'country': r.country, 'region': r.region,
                   'x': round(r.x, 6), 'y': round(r.y, 6)}
            # Ellipse fields only for LLM rows (countries have NaN).
            if pd.notna(r.ea):
                rec.update(ea=round(r.ea, 6), eb=round(r.eb, 6),
                           etheta=round(r.etheta, 6), en=int(r.en))
            if pd.notna(getattr(r, 'n_attempted', np.nan)):
                rec.update(n_attempted=int(r.n_attempted), n_positioned=int(r.n_positioned),
                           n_imputed=int(r.n_imputed))
            # Lineage/release only where set (LLM rows with a non-blank lineage).
            if pd.notna(r.lineage) and r.lineage:
                rec['lineage'] = r.lineage
            if pd.notna(r.release):
                rec['release'] = r.release
            # Raw per-response points for the faint scatter (LLM rows only).
            if isinstance(r.pts, list):
                rec['pts'] = r.pts
            records.append(rec)
        js = 'window.COORDS = ' + json.dumps(records, indent=0) + ';\n'
        Path(args.out).write_text(js)
        print(f'Wrote {summary} to {args.out}')
    else:
        csv_text = combined.drop(columns=['pts']).to_csv(index=False, float_format='%.10f')
        if args.out:
            Path(args.out).write_text(csv_text)
            print(f'Wrote {summary} to {args.out}')
        else:
            print(csv_text, end='')


if __name__ == '__main__':
    main()
