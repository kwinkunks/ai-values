"""Build pages/gstudy.html (an explainer of the G-study results) from the template and the data in this repo.

    uv run --group gstudy python pages/src/build_gstudy.py

Everything on the page is aggregated: country centroids (as published in out/coords.js), model positions and
interview points (from out/responses.csv), country-level women − men gaps, and effects from the G-study fits
(gstudy/fits/*.nc, git-ignored; refitted if missing). No individual survey respondents are included.
Same structure as decision-demo/pages: the template's __DATA__ is replaced by one JSON blob.
"""
import json
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).parent
ROOT = HERE.parent.parent
sys.path[:0] = [str(ROOT / "poster"), str(ROOT / "gstudy"), str(ROOT / "src")]
import figures as F            # noqa: E402  model positions as on the poster and in the app
import figures_gstudy as G     # noqa: E402  facet numbers and per-model shifts used on the poster
import fig_language_shifts as LS   # noqa: E402
import order_full as O         # noqa: E402
import fig_persona_vs_order as FP  # noqa: E402
import gender as GE            # noqa: E402
import compare as C            # noqa: E402


def r(x, nd=3):
    if isinstance(x, (list, tuple, np.ndarray)):
        return [r(v, nd) for v in x]
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), nd)


def main():
    cc = C.load_country_centroids()
    countries = [[c.country, c.region, r(c.x), r(c.y)] for c in cc.itertuples()]

    m = F.models("EN")
    cxy = cc[["x", "y"]].to_numpy()
    models = []
    for row in m.itertuples():
        near = cc.iloc[int(np.argmin(((cxy - [row.x, row.y]) ** 2).sum(1)))]
        models.append({"n": row.country, "v": row.region, "x": r(row.x), "y": r(row.y), "near": near.country,
                       "nreg": near.region, "pts": r(row.pts, 2), "rel": str(row.release)[:10]})

    # facets (as on the poster)
    derived = {"OPTION": G.two_level(G.OPTION), "ZEROSHOT": G.two_level(G.zeroshot_shifts())}
    facets = []
    for label, sh, sp, note in G.FACETS:
        if isinstance(sh, str):
            sh, sp = derived[sh]
        if label == "Gendered persona":
            sp = tuple(G.gender_specific())
        facets.append({"f": label, "sh": r(sh, 2), "sp": r(sp, 2) if sp is not None else None, "note": note})

    # language: each matrix model's position in English and in each language (10 personas each)
    D, ccl = LS.data()
    lang = {"langs": LS.LANGS, "names": LS.LNAME, "country": {}, "models": {}}
    for L in LS.LANGS:
        lang["country"][L] = [LS.COUNTRY[L], r(ccl.loc[LS.COUNTRY[L], "x"]), r(ccl.loc[LS.COUNTRY[L], "y"])]
        en, lx = D[L]
        for name in en.index:
            lang["models"].setdefault(name, {"EN": r(en.loc[name].to_numpy())})[L] = r(lx.loc[name].to_numpy())

    # persona and question order: each model's effect (shared + model-specific), from the full-crossing fit
    df = O.load()
    names = sorted(df.model.unique())
    pers = df.drop_duplicates("p").sort_values("p").persona.map(FP.PERSONA_SHORT).tolist()
    firsts = df.drop_duplicates("o").sort_values("o").order.str.split(",").str[0].map(O.NAMESHORT).tolist()
    eff = {}
    for col in ("x", "y"):
        E_p, E_o, s = FP.effects(df, col)
        eff[col] = (E_p, E_o, s)
    persona = {"levels": pers, "models": names, "x": r(eff["x"][0], 2), "y": r(eff["y"][0], 2)}
    order = {"levels": firsts, "models": names, "x": r(eff["x"][1], 2), "y": r(eff["y"][1], 2)}

    hum = GE.human_gap()
    gender = {"man": {k: r(v, 2) for k, v in G.MAN.items()}, "woman": {k: r(v, 2) for k, v in G.WOMAN.items()},
              "human": r(hum[["x", "y"]].to_numpy(), 2)}
    data = {
        "countries": countries, "models": models, "facets": facets,
        "ref": {"country_sd": G.COUNTRY_SD, "model_sd": G.MODEL_SD, "resid": G.RESIDUAL, "centre": F.CENTRE},
        "lang": lang, "persona": persona, "order": order, "gender": gender,
        "option": {k: r(v, 2) for k, v in G.OPTION.items()},
        "zeroshot": {k: r(v, 2) for k, v in G.zeroshot_shifts().items()},
        "dstudy": {str(k): v for k, v in G.DSTUDY.items()},
    }
    html = (HERE / "gstudy.template.html").read_text()
    html = html.replace("__DATA__", json.dumps(data, separators=(",", ":"), ensure_ascii=False))
    out = ROOT / "pages/gstudy.html"
    out.write_text(html)
    print(f"Wrote {out.relative_to(ROOT)} ({len(html) / 1024:.0f} kB); {len(models)} models, {len(countries)} countries")


if __name__ == "__main__":
    main()
