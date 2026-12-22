"""Positions of the language-study models (study 'balanced-lang') for the dashboard's language view.

For each question language: every model's mean position from its 30 interviews in that language, its 80% ellipse of
the mean and its interview points, computed exactly as compare.py does for the main map (same projection, imputation
and Hotelling ellipse). The English position of each model is on the main map already (out/coords.js).

Writes out/coords_lang.js: window.LANG_COORDS = {lang: {name, country, models: [{base, x, y, ea, eb, etheta, en, pts}]}}.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

import compare as C

ROOT = Path(__file__).parent.parent
OUT = ROOT / 'out' / 'coords_lang.js'
LANGS = {'NB': ('Norwegian', 'Norway'), 'DA': ('Danish', 'Denmark'), 'SV': ('Swedish', 'Sweden'),
         'DE': ('German', 'Germany'), 'KA': ('Georgian', 'Georgia')}
MIN_CONVERSATIONS = 30


def main() -> None:
    experiments = json.loads(C.EXPERIMENTS_FILE.read_text())
    weights, means, sds = (np.loadtxt(f) for f in (C.WEIGHTS_FILE, C.MEANS_FILE, C.SDS_FILE))
    df = C.load_responses(latest_only=True, drop_reordered=False, drop_off_map=False)
    study = {int(k): v for k, v in experiments.items() if v.get('study') == 'balanced-lang' and not v.get('exclude')}
    df = df[df['experiment_id'].isin(study)]
    n = df.groupby('experiment_id')['experiment_id'].transform('size')
    df = df[n >= MIN_CONVERSATIONS]

    out = {}
    for lang, (name, country) in LANGS.items():
        d = df[df['experiment_id'].map(lambda k: study[k]['language']) == lang]
        rows = C.compute_llm_coordinates(d, experiments, weights, means, sds, conf=0.80)
        models = []
        for r in rows.itertuples():
            rec = {'base': r.country.rsplit(' (', 1)[0], 'x': round(r.x, 6), 'y': round(r.y, 6)}
            if pd.notna(r.ea):
                rec.update(ea=round(r.ea, 6), eb=round(r.eb, 6), etheta=round(r.etheta, 6), en=int(r.en))
            if isinstance(r.pts, list):
                rec['pts'] = r.pts
            models.append(rec)
        out[lang] = {'name': name, 'country': country, 'models': sorted(models, key=lambda m: m['base'])}
        print(f'{lang}: {len(models)} models')
    OUT.write_text('window.LANG_COORDS = ' + json.dumps(out, indent=0) + ';\n')
    print(f'Wrote {OUT}')


if __name__ == '__main__':
    main()
