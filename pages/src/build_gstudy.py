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
import order_full as O         # noqa: E402
import fig_persona_vs_order as FP  # noqa: E402
import gender as GE            # noqa: E402
import compare as C            # noqa: E402
import figures_v2 as V2        # noqa: E402  balanced survey: reliability before / after, variance components
import balanced as B           # noqa: E402
from fig_balanced_map import universe_scores   # noqa: E402
from fig_balanced_vs_old import old_positions  # noqa: E402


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
        if label == "Question language":   # language effects have their own page (balanced language study)
            continue
        if isinstance(sh, str):
            sh, sp = derived[sh]
        if label == "Gendered persona":
            sp = tuple(G.gender_specific())
        facets.append({"f": label, "sh": r(sh, 2), "sp": r(sp, 2) if sp is not None else None, "note": note})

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
    bal = balanced_section()
    data = {
        "countries": countries, "models": models, "facets": facets,
        "ref": {"country_sd": G.COUNTRY_SD, "model_sd": G.MODEL_SD, "resid": G.RESIDUAL, "centre": F.CENTRE},
        "persona": persona, "order": order, "gender": gender,
        "option": {k: r(v, 2) for k, v in G.OPTION.items()},
        "zeroshot": {k: r(v, 2) for k, v in G.zeroshot_shifts().items()},
        "dstudy": {str(k): v for k, v in G.DSTUDY.items()},
        "bal": bal,
    }
    html = (HERE / "gstudy.template.html").read_text()
    html = html.replace("__DATA__", json.dumps(data, separators=(",", ":"), ensure_ascii=False))
    out = ROOT / "pages/gstudy.html"
    out.write_text(html)
    print(f"Wrote {out.relative_to(ROOT)} ({len(html) / 1024:.0f} kB); {len(models)} models, {len(countries)} countries")


def q(a):
    """Posterior median and 89% interval."""
    return r(np.percentile(a, [50, 5.5, 94.5]), 2)


def balanced_section():
    """Section 6, the balanced survey: posterior positions (universe scores), each model's 30 interviews, reliability
    of the old map's design and of the balanced one, the variance components, and old -> new positions."""
    from scipy.stats import spearmanr
    df, dropped = B.load(manifest=B.REPORT_MANIFEST)
    U = universe_scores(df)
    models = []
    for m, g in df.groupby("model"):
        u = U[m]
        models.append({"n": m, "v": g.vendor.iloc[0], "x": r(np.median(u[:, 0]), 3), "y": r(np.median(u[:, 1]), 3),
                       "sx": r(u[:, 0].std(), 3), "sy": r(u[:, 1].std(), 3),
                       "miss": r(g[C.VARIABLES].isna().to_numpy().mean(), 3),
                       "att": len(g), "pos": int(g.x.notna().sum()),
                       "pts": r(g[["x", "y"]].dropna().to_numpy(), 2)})
    # pairs told apart: the 89% interval of the difference excludes 0 on at least one axis (the shared order and
    # persona draw cancels in a difference)
    names = sorted(U)
    apart = 0
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            d = U[a] - U[b]
            lo, hi = np.percentile(d, [5.5, 94.5], axis=0)
            apart += bool(((lo > 0) | (hi < 0)).any())
    P = V2.components(df)
    rel = {}
    for name, des in (("fixed", V2.FIXED), ("balanced", V2.BALANCED)):
        d = V2.design(P, *des)
        rel[name] = {c: {"G": q(d[c]["G"]), "Phi": q(d[c]["Φ"])} for c in "xy"}
    comp = [("The model itself", "sig", "s_model"), ("Persona wording", "sh", "s_persona"),
            ("Question order", "sh", "s_order"), ("Question order", "sp", "s_mo"),
            ("Answer-option order", "sh", "b_rev"), ("Answer-option order", "sp", "s_mr"),
            ("Residual", "res", "s_resid")]
    comps = []
    for label, kind, v in comp:
        vals = {c: (np.abs(P[c][v]) / 2 if v == "b_rev" else P[c][v]) for c in "xy"}   # 2 settings: half the shift
        comps.append({"f": label, "k": kind, "x": q(vals["x"]), "y": q(vals["y"])})
    # data completeness: models that lost interviews (refusals), with the reliability their kept interviews achieve
    full = V2.design(P, *V2.BALANCED)
    comp_tab = []
    for m, row in B.completeness(df).iterrows():
        if row.dropped == 0 and row.imputed < 10:
            continue
        a = B.achieved(P, df, m)
        comp_tab.append({"n": m, "pos": int(row.positioned), "att": int(row.attempted), "imp": int(row.imputed),
                         "nr": [int(row.normal), int(row.reversed)], "ord": [int(row.orders), int(row.order_min)],
                         "G": [q(a[c]["G"]) for c in "xy"], "Phi": [q(a[c]["Φ"]) for c in "xy"]})
    comp_tab.sort(key=lambda d: d["pos"] / d["att"])
    design_g = [q(full[c]["G"]) for c in "xy"]
    # sensitivity: is the nearest country European, with and without models that lost interviews
    near_eu = sensitivity_europe(models)
    old = old_positions()
    moved = [{"n": m["n"], "v": m["v"], "old": r(old[m["n"]], 3), "new": [m["x"], m["y"]]}
             for m in models if m["n"] in old]
    ox, oy = np.array([d["old"] for d in moved]).T
    nx, ny = np.array([d["new"] for d in moved]).T
    stats = {"models": len(models), "vendors": int(df.vendor.nunique()), "interviews": len(df),
             "dropped": dropped, "pairs": len(names) * (len(names) - 1) // 2, "apart": apart,
             "moved": len(moved), "shift": r([np.mean(nx - ox), np.mean(ny - oy)], 2),
             "shift_med": r(np.median(np.hypot(nx - ox, ny - oy)), 2),
             "rho": r([spearmanr(ox, nx)[0], spearmanr(oy, ny)[0]], 2),
             "complete": sum(m["pos"] == m["att"] for m in models), "near_eu": near_eu}
    return {"models": models, "rel": rel, "comps": comps, "moved": moved, "stats": stats,
            "completeness": comp_tab, "design_g": design_g}


def sensitivity_europe(models):
    """How many models have a European nearest country (as on the poster): all models, without those that lost more
    than 10% of their interviews, and without any that lost one."""
    cc = F.countries()
    eu = {m["n"]: cc.region.iloc[np.argmin(np.hypot(cc.x - m["x"], cc.y - m["y"]))] in F.EUROPE for m in models}
    out = []
    for keep in (lambda m: True, lambda m: m["pos"] >= 0.9 * m["att"], lambda m: m["pos"] == m["att"]):
        k = [m["n"] for m in models if keep(m)]
        out.append([sum(eu[n] for n in k), len(k)])
    return out


if __name__ == "__main__":
    main()
