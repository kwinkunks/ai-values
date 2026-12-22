"""Sensitivity check for the balanced language study: does the English option-order mix bias the language shifts?

English (study 'balanced') reverses the answer options for 15 of 30 persona slots; the other languages (study
'balanced-lang') never do. So the published shift, mean(language, 30) - mean(English, 30), also carries about half of
each model's reversed-minus-normal effect. Persona slot i fixes the question order in both studies and the option
order in English, so the matched comparison uses only the 15 slots that were normal in English, in both languages:
same question orders, options as printed on both sides.

Prints, per model and language, the published and the matched shift and their difference, plus each model's English
reversed-minus-normal effect; writes the table to gstudy/language_option_check.csv.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / 'src'))
import compare as C  # noqa: E402
import run_experiments as R  # noqa: E402
from impute import map_coords  # noqa: E402


def slot_index(df, cfg):
    """Persona slot (position in the experiment's persona list) of each interview."""
    personas = R.personas_for(R.load_respondents(R.persona_of(cfg)), cfg.get('batch', 'v1'))
    def find(system):
        s = C._persona(system)
        hits = [i for i, p in enumerate(personas) if p.strip() == s or p.strip() in s]
        return hits[0] if len(hits) == 1 else np.nan
    return df['system'].map(find)


def main():
    exp = json.loads(C.EXPERIMENTS_FILE.read_text())
    W, M, S = (np.loadtxt(f) for f in (C.WEIGHTS_FILE, C.MEANS_FILE, C.SDS_FILE))
    Rc = np.loadtxt(C.CORR_FILE)
    df = C.load_responses(latest_only=True, drop_reordered=False, drop_off_map=False)
    lang_ids = {int(k): v for k, v in exp.items() if v.get('study') == 'balanced-lang' and not v.get('exclude')}
    bases = {v['label'].rsplit(' (', 1)[0] for v in lang_ids.values()}
    en_ids = {int(k): v for k, v in exp.items() if v.get('study') == 'balanced' and v['label'] in bases}
    rows = []
    for ids in (en_ids, lang_ids):
        for k, cfg in ids.items():
            d = df[df.experiment_id == k].copy()
            if len(d) < 30:
                continue
            d['slot'] = slot_index(d, cfg)
            assert d['slot'].notna().all() and d['slot'].nunique() == len(d), (k, cfg['label'])
            xy = map_coords(d[C.VARIABLES].values.astype(float), M, S, W, R=Rc)
            d['x'], d['y'] = xy[:, 0], xy[:, 1]
            d['base'] = cfg['label'].rsplit(' (', 1)[0]
            d['lang'] = cfg.get('language', 'EN')
            rows.append(d[['base', 'lang', 'slot', 'option_order', 'x', 'y']])
    a = pd.concat(rows, ignore_index=True)
    a['normal_slot'] = ((a.slot + a.slot // 10) % 2 == 0)
    en = a[a.lang == 'EN']
    # the English slots marked normal are exactly the ones asked with normal options
    assert (en.normal_slot == (en.option_order == 'normal')).all()

    out = []
    for (base, lang), g in a[a.lang != 'EN'].groupby(['base', 'lang']):
        e = en[en.base == base]
        pub = g[['x', 'y']].mean() - e[['x', 'y']].mean()
        mat = g[g.normal_slot][['x', 'y']].mean() - e[e.normal_slot][['x', 'y']].mean()
        rev = e[~e.normal_slot][['x', 'y']].mean() - e[e.normal_slot][['x', 'y']].mean()
        out.append(dict(base=base, lang=lang, pub_x=pub.x, pub_y=pub.y, mat_x=mat.x, mat_y=mat.y,
                        diff_x=pub.x - mat.x, diff_y=pub.y - mat.y, rev_x=rev.x, rev_y=rev.y))
    t = pd.DataFrame(out)
    t.to_csv(ROOT / 'gstudy' / 'language_option_check.csv', index=False, float_format='%.4f')
    pd.set_option('display.width', 200)
    print(t.round(2).to_string(index=False))
    return t


if __name__ == '__main__':
    main()
