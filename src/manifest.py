"""Frozen data selections for published outputs (posters, pages, reports).

A manifest, config/manifests/<name>.json, lists the experiment IDs an output uses, with the number of conversations
each had when it was frozen, a SHA-256 fingerprint of the map files (out/weights.txt and friends), and a SHA-256
fingerprint of the selected data itself (every listed interview's identity, persona, question order, answer-option
order and 10 scores). Builds that take a manifest stop with an error if the map has changed, any listed experiment has
a different number of conversations, or any of its answers has changed (e.g. by rescoring), so a published output
can't drift as the project grows. The dashboard doesn't use one: it shows every complete run.

    uv run python src/manifest.py freeze NAME --balanced 120000-120030 --language all [--description TEXT]
    uv run python src/manifest.py stamp NAME     # record the data fingerprint of an existing manifest's selection
    uv run python src/manifest.py check NAME
"""
import argparse
import hashlib
import json
import sys
from datetime import date
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).parent.parent
DIR = ROOT / 'config' / 'manifests'
MAP_FILES = ['weights.txt', 'column_means.txt', 'column_sds.txt', 'item_correlations.txt', 'country_centroids.csv']
COMPLETE = 30


def map_fingerprint() -> dict:
    return {f: hashlib.sha256((ROOT / 'out' / f).read_bytes()).hexdigest() for f in MAP_FILES}


DATA_COLS = ['experiment_id', 'system', 'run_at', 'order', 'option_order',
             'F063', 'Y003', 'F120', 'G006', 'E018', 'Y002', 'A008', 'F118', 'E025', 'A165']


def data_fingerprint(ids) -> str:
    """SHA-256 of the selected interviews in out/responses.csv: identity (experiment, persona, run), question order,
    answer-option order and the 10 scores, rows sorted, scores written as plain numbers (missing as empty)."""
    df = pd.read_csv(ROOT / 'out' / 'responses.csv', usecols=DATA_COLS, low_memory=False, dtype={'run_at': str})
    df = df[df.experiment_id.isin([int(i) for i in ids])][DATA_COLS]
    df = df.sort_values(['experiment_id', 'system', 'run_at'], na_position='first')
    text = df.to_csv(index=False, float_format='%.6g', na_rep='')
    return hashlib.sha256(text.encode()).hexdigest()


def counts(ids) -> dict:
    """Conversations per experiment ID in out/responses.csv."""
    df = pd.read_csv(ROOT / 'out' / 'responses.csv', usecols=['experiment_id'], low_memory=False)
    n = df.experiment_id.value_counts()
    return {int(i): int(n.get(int(i), 0)) for i in ids}


def load(name: str) -> dict:
    """The manifest, after checking that the map and every listed experiment are as frozen."""
    m = json.loads((DIR / f'{name}.json').read_text())
    fp = map_fingerprint()
    changed = [f for f in MAP_FILES if fp[f] != m['map_sha256'][f]]
    if changed:
        raise SystemExit(f'manifest {name}: the map has changed since it was frozen ({", ".join(changed)}). '
                         f'Rebuild from the tagged commit, or refreeze deliberately.')
    for part in ('balanced', 'language'):
        frozen = {int(k): v for k, v in m.get(part, {}).items()}
        now = counts(frozen)
        bad = {k: (frozen[k], now[k]) for k in frozen if now[k] != frozen[k]}
        if bad:
            raise SystemExit(f'manifest {name}: {part} experiments changed since frozen (id: frozen, now): {bad}')
        want = m.get('data_sha256', {}).get(part)
        if want and data_fingerprint(frozen) != want:
            raise SystemExit(f'manifest {name}: answers in the {part} experiments changed since frozen (same '
                             f'interviews, different scores, e.g. rescoring). Rebuild from the tagged commit, or '
                             f'restamp deliberately.')
    return m


def stamp(name):
    """Record the data fingerprint of an existing manifest's selection (after the map and count checks)."""
    m = load(name)
    m['data_sha256'] = {part: data_fingerprint(m[part]) for part in ('balanced', 'language') if m.get(part)}
    m['data_stamped'] = date.today().isoformat()
    (DIR / f'{name}.json').write_text(json.dumps(m, indent=1) + '\n')
    print(f'stamped {name}: ' + ', '.join(f'{k} {v[:12]}' for k, v in m['data_sha256'].items()))


def ids(name: str, part: str) -> list[int]:
    return sorted(int(k) for k in load(name)[part])


def freeze(name, balanced, language, description):
    exp = json.loads((ROOT / 'config' / 'experiments.json').read_text())

    def pick(study, spec):
        all_ids = sorted(int(k) for k, v in exp.items() if v.get('study') == study)
        if spec == 'all':
            chosen = all_ids
        else:
            lo, hi = (int(x) for x in spec.split('-'))
            chosen = [i for i in all_ids if lo <= i <= hi]
        n = counts(chosen)
        return {str(i): n[i] for i in chosen if n[i] >= COMPLETE}   # complete runs only

    m = {'name': name, 'frozen': date.today().isoformat(), 'description': description,
         'balanced': pick('balanced', balanced) if balanced else {},
         'language': pick('balanced-lang', language) if language else {},
         'map_sha256': map_fingerprint()}
    m['data_sha256'] = {part: data_fingerprint(m[part]) for part in ('balanced', 'language') if m[part]}
    DIR.mkdir(parents=True, exist_ok=True)
    (DIR / f'{name}.json').write_text(json.dumps(m, indent=1) + '\n')
    print(f'froze {name}: {len(m["balanced"])} balanced, {len(m["language"])} language experiments')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='cmd', required=True)
    f = sub.add_parser('freeze')
    f.add_argument('name')
    f.add_argument('--balanced', metavar='LO-HI|all')
    f.add_argument('--language', metavar='LO-HI|all')
    f.add_argument('--description', default='')
    c = sub.add_parser('check')
    c.add_argument('name')
    s = sub.add_parser('stamp')
    s.add_argument('name')
    a = p.parse_args()
    if a.cmd == 'freeze':
        freeze(a.name, a.balanced, a.language, a.description)
    elif a.cmd == 'stamp':
        stamp(a.name)
    else:
        m = load(a.name)
        print(f'{a.name}: OK ({len(m["balanced"])} balanced, {len(m["language"])} language, frozen {m["frozen"]})')
        sys.exit(0)
