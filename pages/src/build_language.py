"""Build pages/language.html (language effects: the balanced language study and the national models) from the template
and the data in this repo.

    uv run --group gstudy python pages/src/build_language.py

Everything on the page is aggregated: country centroids (as in out/coords.js), each model's mean position per run,
89% regions of the shifts (as polygons), and the slopes and R² of the additive analysis. Same structure as
build_gstudy.py: the template's __DATA__ is replaced by one JSON blob.
"""
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial import ConvexHull
from scipy.stats import chi2

HERE = Path(__file__).parent
ROOT = HERE.parent.parent
sys.path[:0] = [str(ROOT / "poster"), str(ROOT / "gstudy"), str(ROOT / "src")]
import figures as F            # noqa: E402
import figures_v2 as V2        # noqa: E402
import balanced as B           # noqa: E402
import compare as C            # noqa: E402
from cone import shift_and_cov  # noqa: E402
from impute import map_coords   # noqa: E402

LEVEL = 0.89
LANGS = V2.LANGS   # (code, country, name)

# National models: (country, fine-tune, its experiment, comparison, its experiment, how the fine-tune was made,
# how the comparison relates to it, lab, size, quantisation)
NATIONAL = [
    ("Norway", "Borealis 12B", 2820, "Gemma 3 12B", 2821, "National Library of Norway",
     "Norwegian training of Gemma 3 12B (instruct)", "its parent", "12B", "Q8_0"),
    ("Norway", "Borealis 27B", 2822, "Gemma 3 27B", 2823, "National Library of Norway",
     "Norwegian training of Gemma 3 27B (instruct)", "its parent", "27B", "Q6_K"),
    ("Norway", "NorwAI Magistral 24B", 2824, "Magistral Small 2506", 2825, "NTNU (NorwAI)",
     "Norwegian training of Magistral Small 2506", "its parent", "24B", "Q8_0"),
    ("Denmark", "Munin Ministral 3 8B", 2842, "Ministral 3 8B", 2843, "Danish Foundation Models",
     "Danish post-training of Ministral 3 8B Base", "Mistral's own post-training of the same base", "8B", "Q8_0"),
    ("Denmark", "Munin Qwen 3.5 9B", 2834, "Qwen 3.5 9B", 2835, "Danish Foundation Models",
     "Danish post-training of Qwen 3.5 9B Base", "Qwen's own post-training of the same base", "9B", "Q8_0"),
    ("Sweden", "AI Sweden Llama 3 8B", 2838, "Llama 3 8B", 2839, "AI Sweden",
     "Llama 3 8B continued on Nordic text, then instruction-tuned", "Meta's instruct model of the same base",
     "8B", "Q8_0"),
]
SET_ASIDE = [
    ("Denmark", "Munin Apertus 8B", "Swiss AI Apertus 8B",
     "Refuses depending on the persona wording; stopped after 2 interviews"),
]


def r(x, nd=3):
    if isinstance(x, (list, tuple, np.ndarray)):
        return [r(v, nd) for v in x]
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), nd)


def cone_poly(tail, mu, cov, n=72):
    """The cone of gstudy/cone.py as a polygon: the 89% ellipse of the mean shift at the head, hulled with the tail."""
    w, v = np.linalg.eigh(cov)
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    ell = np.asarray(tail) + mu + (v @ (np.sqrt(np.clip(w, 0, None) * chi2.ppf(LEVEL, 2))[:, None]
                                         * np.vstack([np.cos(t), np.sin(t)]))).T
    pts = np.vstack([tail, ell])
    return r(pts[ConvexHull(pts).vertices], 3)


def closing(tail, mu, c):
    """Share of a move that turns into getting closer to c: (distance before − after) / length of the move.
    1 = straight at the country, 0 = sideways, < 0 = away."""
    tail, mu = np.asarray(tail, float), np.asarray(mu, float)
    L = np.hypot(*mu)
    return (np.hypot(*(tail - c)) - np.hypot(*(tail + mu - c))) / L if L > 0 else np.nan


def closing_interval(c, paired=None, a=None, b=None, n=2000, seed=0):
    """89% interval of the closing ratio, resampling interviews (paired rows together, or each side on its own)."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        if paired is not None:
            P = paired[rng.integers(0, len(paired), len(paired))]
            out.append(closing(P[:, :2].mean(0), P[:, 2:].mean(0), c))
        else:
            A, Bb = a[rng.integers(0, len(a), len(a))], b[rng.integers(0, len(b), len(b))]
            out.append(closing(A.mean(0), Bb.mean(0) - A.mean(0), c))
    return np.percentile(out, [5.5, 94.5])


def unscored(g):
    return r(g[C.VARIABLES].isna().to_numpy().mean(), 3)


# ------------------------------------------------------------------------------------- 1. the language study

def language_study(cc):
    en, _ = V2.english_matched(manifest=B.REPORT_MANIFEST)   # matched to the language runs: same slots, orders, options
    L, _ = V2.language_runs(manifest=B.REPORT_MANIFEST)
    exp = json.loads((ROOT / "config/experiments.json").read_text())
    meta = {}
    for v in exp.values():
        if v.get("study") == "balanced-lang":
            meta.setdefault(v["label"].rsplit(" (", 1)[0], v)
    names = sorted(L.model.unique())
    models, cells = [], []
    for m in names:
        e = en[en.model == m]
        a = e[["x", "y"]].dropna().to_numpy()
        tail = a.mean(0)
        row = {"n": m, "v": e.vendor.iloc[0], "en": r(tail), "miss": {"EN": unscored(e)},
               "via": "local (Ollama)" if meta[m]["provider"] == "Ollama" else meta[m]["provider"],
               "rel": str(meta[m].get("release", ""))[:7]}
        for code, country, _ in LANGS:
            g = L[(L.model == m) & (L.lang == code)]
            b = g[["x", "y"]].dropna().to_numpy()
            mu, cov = shift_and_cov(a=a, b=b)     # unpaired: each language has its own native-language personas
            c = cc.loc[country, ["x", "y"]].to_numpy(float)
            cells.append({"m": m, "l": code, "head": r(tail + mu), "cone": cone_poly(tail, mu, cov),
                          "close": r(closing(tail, mu, c), 2), "close_ci": r(closing_interval(c, a=a, b=b), 2),
                          "closer": bool(np.hypot(*(tail + mu - c)) < np.hypot(*(tail - c)))})
            row["miss"][code] = unscored(g)
        models.append(row)
    table = []
    for code, country, name in LANGS:
        cs = [c for c in cells if c["l"] == code]
        sh = np.array([np.subtract(c["head"], next(m["en"] for m in models if m["n"] == c["m"])) for c in cs])
        en_mean = np.mean([m["en"] for m in models], axis=0)
        target = cc.loc[country, ["x", "y"]].to_numpy(float) - en_mean
        table.append({"l": code, "name": name, "country": country, "med": r(np.median(np.hypot(*sh.T)), 2),
                      "mean": r(sh.mean(0), 2), "closer": sum(c["closer"] for c in cs), "k": len(cs),
                      "close": r(np.median([c["close"] for c in cs]), 2),
                      "target": r(target, 2), "frac": r(sh.mean(0) @ target / (target @ target), 2)})
    return models, cells, table, en, L


# ---------------------------------------------------------------------------- 2. additive, or pulled to the country

def cell_stats(en, L, names):
    df = pd.concat([en.assign(lang="EN")[["model", "lang", "x", "y"]], L[["model", "lang", "x", "y"]]]).dropna()
    df = df[df.model.isin(names)]
    g = df.groupby(["model", "lang"])
    return pd.DataFrame({"x": g.x.mean(), "y": g.y.mean(), "vx": g.x.var() / g.size(), "vy": g.y.var() / g.size()})


def slopes(P, langs, models):
    """Per axis: slope of the language position on the English position across models, with one intercept per
    language, disattenuated for the sampling error in the English position. 1 = additive, 0 = all pulled to one point."""
    out = {}
    for ax in "xy":
        X = np.array([P.loc[(m, "EN"), ax] for m in models for _ in langs])
        Y = np.array([P.loc[(m, l), ax] for m in models for l in langs])
        se = np.array([P.loc[(m, "EN"), "v" + ax] for m in models for _ in langs])
        lab = np.array([l for _ in models for l in langs])
        Xc = X - pd.Series(X).groupby(lab).transform("mean").to_numpy()
        Yc = Y - pd.Series(Y).groupby(lab).transform("mean").to_numpy()
        b = (Xc @ Yc) / (Xc @ Xc)
        rel = 1 - se.mean() / Xc.var()
        out[ax] = (b, b / rel, rel)
    return out


def additive(en, L, names):
    langs = [c for c, *_ in LANGS]
    P = cell_stats(en, L, names)
    est = slopes(P, langs, names)
    rng = np.random.default_rng(0)
    boot = [slopes(P, langs, rng.choice(names, len(names))) for _ in range(2000)]
    slope_rows = []
    for ax in "xy":
        bb = np.array([s[ax][1] for s in boot])
        slope_rows.append({"ax": ax, "raw": r(est[ax][0], 2), "rel": r(est[ax][2], 2), "b": r(est[ax][1], 2),
                           "lo": r(np.percentile(bb, 5.5), 2), "hi": r(np.percentile(bb, 94.5), 2)})
    # 2D: how much of the spread of language positions each account explains
    rows = [(m, l) for m in names for l in langs]
    pl = np.array([P.loc[k, ["x", "y"]].to_numpy(float) for k in rows])
    pe = np.array([P.loc[(m, "EN"), ["x", "y"]].to_numpy(float) for m, _ in rows])
    vl = np.array([P.loc[k, ["vx", "vy"]].to_numpy(float).sum() for k in rows])
    lab = np.array([l for _, l in rows])
    by = lambda a: np.vstack([a[lab == l].mean(0) for l in lab])   # noqa: E731
    sst = ((pl - pl.mean(0)) ** 2).sum()
    Xc, Yc = pe - by(pe), pl - by(pl)
    b = (Xc * Yc).sum() / (Xc ** 2).sum()
    r2 = [{"k": "Language only: every model at its language's mean", "r2": r(1 - (Yc ** 2).sum() / sst, 2)},
          {"k": "Additive: English position + the language's mean shift", "r2": r(1 - ((Yc - Xc) ** 2).sum() / sst, 2)},
          {"k": f"In between: language mean + {b:.2f} × English offset", "r2": r(1 - ((Yc - b * Xc) ** 2).sum() / sst, 2)},
          {"k": "Ceiling: sampling error alone", "r2": r(1 - vl.sum() / sst, 2)}]
    pts = [{"m": m, "l": l, "en": r(Xc[i], 3), "lang": r(Yc[i], 3)} for i, (m, l) in enumerate(rows)]
    return {"pts": pts, "slopes": slope_rows, "r2": r2, "b2d": r(b, 2)}


# ------------------------------------------------------------- 2b. lands on the country, or keeps its offset?

def predictions(models, cells, cc):
    """Two predictions for where a model lands in language L, in 2D. Country: on the country c_L. Offset: at its
    English position plus the cultural difference c_L − c_EN, where c_EN is the mean of the English-speaking zone. For
    the roses, each shift s is expressed in the frame of its key vector k (complex s/k): radius |s|/|k|, angle from k;
    the prediction is then radius 1, angle 0. The fitted reference: English position + the language's mean shift."""
    c_en = cc[cc.region == "English-Speaking"][["x", "y"]].to_numpy(float).mean(0)
    en = {m["n"]: np.array(m["en"]) for m in models}
    mean_shift = {l: np.mean([np.subtract(c["head"], en[c["m"]]) for c in cells if c["l"] == l], axis=0)
                  for l, *_ in LANGS}
    rose, rows = [], []
    for code, country, name in LANGS:
        cL = cc.loc[country, ["x", "y"]].to_numpy(float)
        e = []
        for c in (c for c in cells if c["l"] == code):
            pe, pl = en[c["m"]], np.array(c["head"])
            sh = pl - pe
            keys = {"country": cL - pe, "offset": cL - c_en}
            z = {k: complex(*sh) / complex(*v) for k, v in keys.items()}
            err = {"country": np.hypot(*(pl - cL)), "offset": np.hypot(*(pl - (pe + cL - c_en))),
                   "fitted": np.hypot(*(pl - (pe + mean_shift[code])))}
            e.append(err)
            rose.append({"m": c["m"], "l": code, **{k: [r(abs(v), 3), r(np.degrees(np.angle(v)), 1)] for k, v in z.items()},
                         "err": {k: r(v, 2) for k, v in err.items()}})
        E = {k: np.array([x[k] for x in e]) for k in ("country", "offset", "fitted")}
        rng = np.random.default_rng(1)
        boot = {k: [] for k in E}
        for _ in range(2000):
            i = rng.integers(0, len(e), len(e))
            for k in E:
                boot[k].append(np.median(E[k][i]))
        rows.append({"l": code, "name": name, "country": country, "k": len(e),
                     "err": {k: [r(np.median(E[k]), 2)] + r(np.percentile(boot[k], [5.5, 94.5]), 2) for k in E},
                     "offset_wins": int((E["offset"] < E["country"]).sum()),
                     "add": r(cL - c_en, 2)})
    allE = {k: np.array([x["err"][k] for x in rose]) for k in ("country", "offset", "fitted")}
    total = {"err": {k: r(np.median(v), 2) for k, v in allE.items()}}
    total["offset_wins"] = int((allE["offset"] < allE["country"]).sum())
    total["k"] = len(rose)
    return {"rose": rose, "rows": rows, "total": total, "c_en": r(c_en, 3)}


# ------------------------------------------------------------------------------------------ 3. national models

def national(cc):
    exp = json.loads((ROOT / "config/experiments.json").read_text())
    ids = [i for row in NATIONAL for i in (row[2], row[4])]
    df = pd.read_csv(ROOT / "out/responses.csv", low_memory=False)
    df = df[df.experiment_id.isin(ids)].copy()
    xy = map_coords(df[C.VARIABLES].values.astype(float), F.MEANS, F.SDS, F.W,
                    R=np.loadtxt(ROOT / "out/item_correlations.txt"))
    df["x"], df["y"] = xy[:, 0], xy[:, 1]
    df["persona"] = df.system.map(C._persona)
    out = []
    for country, ft, i_ft, par, i_par, lab, how, comp, size, quant in NATIONAL:
        a, b = df[df.experiment_id == i_par], df[df.experiment_id == i_ft]
        row = {"country": country, "ft": ft, "par": par, "lab": lab, "how": how, "comp": comp, "size": size,
               "quant": quant, "ids": [i_ft, i_par], "lang": exp[str(i_ft)]["language"],
               "clean": bool(exp[str(i_ft)].get("clean_history")), "nft": len(b), "npar": len(a)}
        if len(a) < 30 or len(b) < 30:
            row["pending"] = True
            out.append(row)
            continue
        A = a.set_index("persona")[["x", "y"]]
        Bf = b.set_index("persona")[["x", "y"]]
        diffs = (Bf - A).dropna()                   # paired: same persona, same question order
        tail = A.dropna().mean().to_numpy()
        mu, cov = shift_and_cov(diffs=diffs.to_numpy())
        c = cc.loc[country, ["x", "y"]].to_numpy(float)
        paired = np.hstack([A.loc[diffs.index].to_numpy(), diffs.to_numpy()])
        row.update({"close": r(closing(tail, mu, c), 2), "close_ci": r(closing_interval(c, paired=paired), 2),
                    "move": r(np.hypot(*mu), 2),"tail": r(tail), "head": r(tail + mu), "cone": cone_poly(tail, mu, cov), "pairs": len(diffs),
                    "shift": r(mu, 2), "se": r(np.sqrt(np.diag(cov)), 2),
                    "d0": r(np.hypot(*(tail - c)), 2), "d1": r(np.hypot(*(tail + mu - c)), 2),
                    "miss": [unscored(b), unscored(a)]})
        out.append(row)
    return out


def main():
    cc = C.load_country_centroids()
    cc = cc.set_index("country") if "country" in cc.columns else cc
    countries = [[n, c.region, r(c.x), r(c.y)] for n, c in cc.iterrows()]
    models, cells, table, en, L = language_study(cc)
    add = additive(en, L, [m["n"] for m in models])
    pred = predictions(models, cells, cc)
    nat = national(cc)
    data = {"countries": countries, "centre": F.CENTRE,
            "langs": [{"l": c, "country": k, "name": n, "xy": r(cc.loc[k, ["x", "y"]].to_numpy(float))}
                      for c, k, n in LANGS],
            "models": models, "cells": cells, "table": table, "add": add, "pred": pred, "nat": nat,
            "aside": [dict(zip(("country", "ft", "par", "why"), s)) for s in SET_ASIDE]}
    html = (HERE / "language.template.html").read_text()
    html = html.replace("__DATA__", json.dumps(data, separators=(",", ":"), ensure_ascii=False))
    out = ROOT / "pages/language.html"
    out.write_text(html)
    print(f"Wrote {out.relative_to(ROOT)} ({len(html) / 1024:.0f} kB); {len(models)} models, "
          f"{sum(not n.get('pending') for n in nat)} of {len(nat)} national pairs")
    print(json.dumps({"table": table, "slopes": add["slopes"], "r2": add["r2"],
                      "nat": [{k: v for k, v in n.items() if k not in ("cone",)} for n in nat]}, indent=None)[:4000])


if __name__ == "__main__":
    main()
