"""Positions of the language-study models (study 'balanced-lang') for the dashboard's language view.

Matched design: the English balanced survey reverses the answer options for 15 of its 30 persona slots, and the
other languages print every option list in its normal order. So each comparison uses only the 15 slots asked with the
options as printed in English, on both sides (gstudy/balanced.normal_slot): English and the language then share
persona slot, question order and option order. What remains is the effect of the native-language questionnaire and
native-language personas together.

For each question language: every model's mean position over those 15 interviews in that language and in English,
the 80% ellipse of the language mean and its interview points, computed as compare.py does for the main map (same
projection, imputation and Hotelling ellipse).

Writes out/coords_lang.js: window.LANG_COORDS = {lang: {name, country, models: [{base, x, y, ea, eb, etheta, en, pts,
enx, eny}]}}, where enx, eny is the model's matched English mean (not its main-map position, which uses all 30).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import compare as C

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / 'gstudy'))
import balanced as B  # noqa: E402

OUT = ROOT / 'out' / 'coords_lang.js'
LANGS = {'NB': ('Norwegian', 'Norway'), 'DA': ('Danish', 'Denmark'), 'SV': ('Swedish', 'Sweden'),
         'DE': ('German', 'Germany'), 'KA': ('Georgian', 'Georgia')}
MIN_CONVERSATIONS = 30


def coords(df, experiments, weights, means, sds):
    """compare.py's per-experiment mean, ellipse and points, keyed by the model name without the language suffix."""
    rows = C.compute_llm_coordinates(df, experiments, weights, means, sds, conf=0.80)
    return {r.country.rsplit(' (', 1)[0]: r for r in rows.itertuples()}


def main() -> None:
    experiments = json.loads(C.EXPERIMENTS_FILE.read_text())
    weights, means, sds = (np.loadtxt(f) for f in (C.WEIGHTS_FILE, C.MEANS_FILE, C.SDS_FILE))
    df = C.load_responses(latest_only=True, drop_reordered=False, drop_off_map=False)
    study = {int(k): v for k, v in experiments.items() if v.get('study') == 'balanced-lang' and not v.get('exclude')}
    bases = {v['label'].rsplit(' (', 1)[0] for v in study.values()}
    english = {int(k) for k, v in experiments.items() if v.get('study') == 'balanced' and v['label'] in bases}
    df = df[df['experiment_id'].isin(set(study) | english)]
    n = df.groupby('experiment_id')['experiment_id'].transform('size')
    df = df[n >= MIN_CONVERSATIONS]
    df = df[B.normal_slot(B.persona_slots(df, experiments))]

    en = coords(df[df['experiment_id'].isin(english)], experiments, weights, means, sds)
    out = {}
    for lang, (name, country) in LANGS.items():
        d = df[df['experiment_id'].map(lambda k: study.get(k, {}).get('language')) == lang]
        models = []
        for base, r in coords(d, experiments, weights, means, sds).items():
            if base not in en:
                continue
            rec = {'base': base, 'x': round(r.x, 6), 'y': round(r.y, 6),
                   'enx': round(en[base].x, 6), 'eny': round(en[base].y, 6)}
            if pd.notna(r.ea):
                rec.update(ea=round(r.ea, 6), eb=round(r.eb, 6), etheta=round(r.etheta, 6), en=int(r.en))
            if isinstance(r.pts, list):
                rec['pts'] = r.pts
            models.append(rec)
        out[lang] = {'name': name, 'country': country, 'models': sorted(models, key=lambda m: m['base'])}
        print(f'{lang}: {len(models)} models, {models[0]["en"]} interviews each')
    OUT.write_text('window.LANG_COORDS = ' + json.dumps(out, indent=0) + ';\n')
    print(f'Wrote {OUT}')


if __name__ == '__main__':
    main()
