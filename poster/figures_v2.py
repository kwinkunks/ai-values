"""Figures for the values poster, version 2 (poster/values_v2): the balanced survey only. Written to poster/figures/.

    uv run --group gstudy python poster/figures_v2.py

- v2_map.svg          Countries and the balanced-survey models: posterior median universe score, +-1 posterior SD
- v2_spread.svg       Spread: Norwegian respondents vs one model's 30 balanced-survey conversations
- v2_language.svg     English -> Norwegian, Danish, Swedish, German, Georgian questions, one arrow per model, 89% cones
- v2_reliability.svg  G and Phi for one fixed question order (the old map) vs the balanced design, same components

The balanced design (gstudy/balanced.py): 30 personas, 10 Williams question orders x 3, answer options normal and
reversed 15/15, the same assignment for every model. The language study (`study: balanced-lang`) uses the same
persona-order assignment with a native-language questionnaire and personas, and the options as printed. Language
comparisons use only the 15 persona slots asked with the options as printed in English (balanced.normal_slot), on
both sides, so English and each language share slot, question order and option order. Only complete runs (30
conversations) are drawn. Style and helpers from poster/figures.py.
"""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(Path(__file__).parent)); sys.path.insert(0, str(ROOT / "gstudy"))
import figures as F   # noqa: E402  (sets up src/ and gstudy/ on the path and the poster style)
from figures import CREAM, INK, INK2, RULE, PALE, HERE, vcolor, map_axes, tufte, total_sd   # noqa: E402
import balanced as B   # noqa: E402
from fig_balanced_map import universe_scores   # noqa: E402
from cone import cone   # noqa: E402
import compare as C   # noqa: E402
from impute import map_coords   # noqa: E402

UNSCORED = 0.10            # open marker if more than this share of a model's answers is unscored
SPREAD_MODEL = "GPT-6.3 Astra"  # a mainstream model with a spread near the median of the 28
LANGS = [("NB", "Norway", "Norwegian"), ("DA", "Denmark", "Danish"), ("SV", "Sweden", "Swedish"),
         ("DE", "Germany", "German"), ("KA", "Georgia", "Georgian")]


plt.rcParams["svg.hashsalt"] = "values_v2"   # stable element IDs, and no date (SVG_META): same data, same file
SVG_META = {"Date": None}
POSTER = "values_v2"   # the poster's frozen selection (config/manifests/values_v2.json): 28 models, 13 vendors


def balanced(manifest=POSTER):
    """The balanced-survey models of a frozen selection (default: the poster's)."""
    return B.load(manifest=manifest)


def language_runs(matched=True, manifest=POSTER):
    """Per-conversation (x, y) for the language-study runs of a frozen selection, keyed by (model, language); matched
    (default): only the persona slots asked with normal options in English (see the module docstring)."""
    import manifest as MF
    exp = json.loads((ROOT / "config/experiments.json").read_text())
    keep = set(MF.ids(manifest, "language"))
    ids = {int(k): v for k, v in exp.items() if v.get("study") == "balanced-lang" and int(k) in keep}
    df = pd.read_csv(ROOT / "out/responses.csv", low_memory=False)
    df = df[df.experiment_id.isin(ids)]
    n = df.groupby("experiment_id").size()
    df = df[df.experiment_id.isin(n[n >= 30].index)].copy()
    xy = map_coords(df[C.VARIABLES].values.astype(float), F.MEANS, F.SDS, F.W,
                    R=np.loadtxt(ROOT / "out/item_correlations.txt"))
    df["x"], df["y"] = xy[:, 0], xy[:, 1]
    df["model"] = df.experiment_id.map(lambda k: ids[k]["label"].rsplit(" (", 1)[0])
    df["lang"] = df.experiment_id.map(lambda k: ids[k]["language"])
    df["slot"] = B.persona_slots(df, exp)
    if matched:
        df = df[B.normal_slot(df.slot)]
    incomplete = {ids[k]["label"]: int(v) for k, v in n.items() if v < 30}
    return df, incomplete


def english_matched(manifest=POSTER):
    """The balanced survey in English, only the interviews asked with the options as printed: the baseline that
    language_runs() is compared with."""
    en, dropped = B.load(manifest=manifest)
    return en[en.rev == 0], dropped


# ---------------------------------------------------------------------------------------------- figures

def fig_map():
    cc = F.countries()
    df, dropped = balanced()
    U = universe_scores(df)
    labelled = [("Norway", 0.0, -0.17, "center"), ("Sweden", 0.1, 0.0, "left"),
                ("United States", -0.1, -0.05, "right"), ("Georgia", -0.1, 0.0, "right"),
                ("Nigeria", -0.1, -0.1, "right"), ("Pakistan", -0.1, 0.12, "right"),
                ("Brazil", 0.0, -0.17, "center")]
    lab = cc["country"].isin([n for n, *_ in labelled])
    fig, ax = plt.subplots(figsize=(10, 5.4))
    map_axes(ax, xlim=(-2.3, 4.3), ylim=(-2.2, 2.8))   # countries and models stop below 2; keep the aspect near 1
    ax.scatter(cc.x[~lab], cc.y[~lab], s=34, color=PALE, lw=0, zorder=1)
    ax.scatter(cc.x[lab], cc.y[lab], s=40, facecolor=CREAM, edgecolor=INK, lw=1.2, zorder=5)
    for name, dx, dy, ha in labelled:
        r = cc[cc.country == name].iloc[0]
        ax.text(r.x + dx, r.y + dy, name, fontsize=12, color=INK2, ha=ha, va="center", style="italic", zorder=6)
    # ger = cc[cc.country == "Germany"].iloc[0]   # inside the model cluster: label it below, with a leader
    # ax.annotate("Germany", (ger.x, ger.y), xytext=(2.9, -1.4), fontsize=12, color=INK2, style="italic",
    #             ha="center", va="center", zorder=6, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.7, shrinkB=4))
    pos = {}
    for m, g in df.groupby("model"):
        col = vcolor(g.vendor.iloc[0])
        mu, sd = np.median(U[m], axis=0), U[m].std(axis=0)
        pos[m] = (mu, col)
        ax.add_patch(Ellipse(mu, 2 * sd[0], 2 * sd[1], facecolor=col, alpha=0.13, lw=0, zorder=2))
        open_ = g[C.VARIABLES].isna().to_numpy().mean() > UNSCORED
        ax.scatter(*mu, s=50, facecolor=CREAM if open_ else col, edgecolor=col if open_ else CREAM,
                   lw=1.4 if open_ else 0.8, zorder=4)
    # label position in data coordinates, with a leader line, clear of the cluster
    names = {"Claude Fable 5.2": (0.25, 0.42, "right"), "MiniMax M3": (0.25, 0.85, "right"),
             "Claude Opus 5.5": (0.95, -0.85, "right"), "Claude Haiku 5.5": (1.6, -0.75, "left"),
             "DeepSeek 4 Flash 2": (1.0, -1.1, "left"), "Grok 4.7": (1.4, 2.05, "center"),
             "Gemma 4": (3.45, 1.75, "left"), "GPT-6.3 Astra": (3.6, 1.0, "left")}
    for m, (tx, ty, ha) in names.items():
        (x, y), col = pos[m]
        ax.annotate(m, (x, y), xytext=(tx, ty), fontsize=12, color=col, ha=ha, va="center", zorder=6,
                    arrowprops=dict(arrowstyle="-", color=col, lw=0.7, alpha=0.7, shrinkA=2, shrinkB=4))
    ky, step, cols = 2.65, 0.27, (-2.15, -1.2, -0.25)   # key: three columns of four, top left
    keys = [(v, dict(s=50, color=vcolor(v), edgecolor=CREAM, lw=0.8)) for v in F.VENDOR_COLORS if v != "Microsoft"]
    keys += [("Microsoft", dict(s=50, color=vcolor("Microsoft"), edgecolor=CREAM, lw=0.8)),
             ("other", dict(s=50, color=vcolor("other"), edgecolor=CREAM, lw=0.8)),
             (f">{UNSCORED:.0%} unscored", dict(s=50, facecolor=CREAM, edgecolor=INK2, lw=1.4))]
    for i, (k, kw) in enumerate(keys):
        x, y = cols[i // 4], ky - step * (i % 4)
        ax.scatter(x, y, **kw)
        ax.text(x + 0.13, y, k, va="center", fontsize=12, color=INK2)
    fig.subplots_adjust(left=0.07, right=0.99, top=0.99, bottom=0.12)
    fig.savefig(HERE / "v2_map.svg", metadata=SVG_META); plt.close(fig)

    near = {m: cc.region.iloc[np.argmin(np.hypot(cc.x - p[0][0], cc.y - p[0][1]))] for m, p in pos.items()}
    allxy = np.array([p[0] for p in pos.values()])
    nearest_to_mean = cc.country.iloc[np.argmin(np.hypot(cc.x - allxy[:, 0].mean(), cc.y - allxy[:, 1].mean()))]
    comp = B.completeness(df)
    refusers = set(comp.index[comp.positioned < 0.9 * comp.attempted])   # lost more than 10% of their interviews
    kept = [m for m in near if m not in refusers]
    return {"models": len(pos), "vendors": df.vendor.nunique(), "dropped": dropped,
            "nearest is European": sum(v in F.EUROPE for v in near.values()),
            "nearest is European, without models that lost >10% of interviews": sum(near[m] in F.EUROPE for m in kept),
            "models that lost >10% of interviews": len(refusers),
            "nearest to model mean": nearest_to_mean,
            "conversations": len(df)}


def fig_spread():
    nor = F.norway_points()
    df, _ = balanced()
    g = df[df.model == SPREAD_MODEL]
    mp, mcol = g[["x", "y"]].dropna().values, vcolor(g.vendor.iloc[0])
    sds = df.groupby("model").apply(lambda d: total_sd(d.x, d.y))
    nor_sd = total_sd(nor.x, nor.y)
    fig = plt.figure(figsize=(10, 3.7))
    gs = fig.add_gridspec(1, 2, left=0.07, right=0.99, top=0.92, bottom=0.14, wspace=0.06)
    rng = np.random.default_rng(0)
    panels = [(f"{len(nor):,} Norwegians", nor[["x", "y"]].values, INK, 5, 0.16),
              (f"{SPREAD_MODEL}, {len(mp)} conversations", mp, mcol, 22, 0.55)]
    for k, (title, pts, col, size, alpha) in enumerate(panels):
        ax = fig.add_subplot(gs[0, k])
        map_axes(ax, xlim=(-3.2, 6.2), ylim=(-4.2, 4.2), labels=False, equal=True)
        j = pts + rng.normal(0, 0.06, pts.shape)
        ax.scatter(j[:, 0], j[:, 1], s=size, color=col, alpha=alpha, lw=0, zorder=2)
        ax.plot(*pts.mean(axis=0), "o", ms=9, mfc=CREAM, mec=col, mew=2.2, zorder=4)
        ax.set_title(title, loc="left", fontsize=14, color=col)
        ax.set_xlabel("survival  ←→  self-expression", fontsize=12)
        if k == 0:
            ax.set_ylabel("traditional  ←→  secular", fontsize=12)
        else:
            ax.set_yticklabels([])
    fig.savefig(HERE / "v2_spread.svg", metadata=SVG_META); plt.close(fig)
    return {"norway": round(nor_sd, 2), "models wider than Norwegians": int((sds > nor_sd).sum()),
            "model min/median/max": sds.agg(["min", "median", "max"]).round(2).tolist(),
            SPREAD_MODEL: round(total_sd(*mp.T), 2), "n models": len(sds)}


def fig_language():
    cc = F.countries()
    en, _ = english_matched()
    L, incomplete = language_runs()
    fig, axs = plt.subplots(1, len(LANGS), figsize=(10, 2.9), sharey=True)
    stats = {}
    for ax, (lang, country, name) in zip(axs, LANGS):
        map_axes(ax, xlim=(-1.6, 4.8), ylim=(-1.6, 2.6), labels=False)
        ax.plot(*F.CENTRE, marker="+", ms=8, mew=1.2, color=INK, zorder=5)
        ax.scatter(cc.x, cc.y, s=8, color=PALE, lw=0, zorder=1)
        c = cc[cc.country == country].iloc[0]
        ax.plot(c.x, c.y, marker="*", ms=15, color=INK, mec=CREAM, zorder=6)
        d, closer = [], 0
        for m, g in L[L.lang == lang].groupby("model"):
            e = en[en.model == m]
            if e.empty:
                continue
            col = vcolor(e.vendor.iloc[0])
            a, b = e[["x", "y"]].dropna().values, g[["x", "y"]].dropna().values
            t, h = a.mean(axis=0), b.mean(axis=0)
            # 89% region of the shift; unpaired, since each language has its own (native-language) personas
            cone(ax, t, a=a, b=b, color=col, alpha=0.07, edge=False, zorder=2)
            ax.annotate("", xy=h, xytext=t, zorder=4, annotation_clip=False,
                        arrowprops=dict(arrowstyle="-|>", color=col, lw=1.3, alpha=0.85, mutation_scale=10,
                                        shrinkA=3, shrinkB=1))
            ax.plot(*t, "o", ms=4.5, mfc=CREAM, mec=col, mew=1.3, zorder=5)
            d.append(np.hypot(*(h - t)))
            closer += np.hypot(*(h - (c.x, c.y))) < np.hypot(*(t - (c.x, c.y)))
        ax.set_title(f"in {name}", loc="left", fontsize=14, color=INK)
        ax.tick_params(labelsize=10)
        stats[lang] = {"n": len(d), "median shift": round(float(np.median(d)), 2), "closer to the country": int(closer)}
    axs[0].set_ylabel("traditional  ←→  secular", fontsize=11)
    fig.supxlabel("survival  ←→  self-expression", fontsize=11, color=INK2, y=0.02)
    fig.subplots_adjust(left=0.065, right=0.995, top=0.89, bottom=0.2, wspace=0.08)
    fig.savefig(HERE / "v2_language.svg", metadata=SVG_META); plt.close(fig)
    stats["incomplete (not drawn)"] = incomplete
    return stats


def components(df=None):
    """Posterior draws of the balanced survey's variance components, per axis (gstudy/fits/<balanced.fit_tag>_*.nc)."""
    import arviz as az
    if df is None:
        df, _ = balanced()
    P = {}
    for col in "xy":
        tr = az.from_netcdf(ROOT / f"gstudy/fits/{B.fit_tag(df)}_{col}.nc").posterior
        f = lambda v: tr[v].stack(s=("chain", "draw")).values
        P[col] = {v: f(v) for v in ("s_model", "s_order", "s_persona", "s_mo", "s_mr", "b_rev")}
        P[col]["sigma_resid"] = f("sigma_resid")                    # (models, draws), per model
        P[col]["s_resid"] = np.sqrt((P[col]["sigma_resid"] ** 2).mean(0))
    return P


def design(P, n_o, n_r, n_p, single_opt):
    """Posterior draws of G and Phi for a model's mean over n_o question orders, n_r option orders (2: both, balanced;
    1: one) and n_p personas. Answer-option order is a fixed facet: the universe is the equal-weight average of its
    two presentations, so a model's own option effect (s_mr) is part of its universe score (variance s_mr^2/2) and is
    error only when one presentation stands in for both (deviation variance s_mr^2/2). Question orders and personas
    are random facets. single_opt: one option order for every model (as printed), so the shared option shift is
    absolute error too."""
    assert n_r in (1, 2) and single_opt == (n_r == 1)
    out = {}
    for col in "xy":
        s = P[col]
        tau = s["s_model"] ** 2 + s["s_mr"] ** 2 / 2
        rel = s["s_mo"] ** 2 / n_o + s["s_resid"] ** 2 / n_p + (s["s_mr"] ** 2 / 2 if single_opt else 0)
        ab = rel + s["s_order"] ** 2 / n_o + s["s_persona"] ** 2 / n_p + ((s["b_rev"] / 2) ** 2 if single_opt else 0)
        out[col] = {"G": tau / (tau + rel), "Φ": tau / (tau + ab)}
    return out


FIXED, BALANCED = (1, 1, 30, True), (10, 2, 30, False)   # the old map's design, and the balanced survey's


def fig_reliability():
    """G and Phi for a model's mean over 30 personas: one fixed question order with the options as printed (the old
    map) vs the balanced design, both from the balanced survey's variance components (gstudy/balanced.py)."""
    P = components()
    designs = [("one fixed order", design(P, *FIXED), RULE, INK2),
               ("balanced design", design(P, *BALANCED), F.VENDOR_COLORS["Anthropic"], None)]
    fig, ax = plt.subplots(figsize=(7.2, 2.3))
    rows = [("G", "x"), ("G", "y"), ("Φ", "x"), ("Φ", "y")]
    axis = {"x": "survival ↔ self-expression", "y": "traditional ↔ secular"}
    out = {}
    for j, (name, d, col, _) in enumerate(designs):
        for i, (stat, c) in enumerate(rows):
            v = d[c][stat]
            lo, med, hi = np.percentile(v, [5.5, 50, 94.5])
            y = len(rows) - 1 - i + (0.18 if j == 0 else -0.18)
            ax.plot([lo, hi], [y, y], color=col if j else INK2, lw=2.2, alpha=0.9, solid_capstyle="round")
            ax.plot(med, y, "o", ms=7, color=col if j else INK2, mec=CREAM, zorder=3)
            out[f"{name} {stat} {c}"] = [round(float(x), 2) for x in (med, lo, hi)]
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([f"{s}, {axis[c]}" for s, c in rows[::-1]], fontsize=12)
    ax.text(0.21, 3.2, "one fixed order", color=INK2, fontsize=12, va="center")
    ax.text(0.21, 2.8, "balanced design", color=F.VENDOR_COLORS["Anthropic"], fontsize=12, va="center")
    ax.axvline(0.8, color=RULE, lw=0.8, ls=(0, (3, 3)), zorder=0)
    ax.set_xlim(0.2, 1.0); ax.set_ylim(-0.5, 3.6)
    ax.set_xlabel("reliability of a model's position (30 personas)")
    tufte(ax)
    ax.spines["left"].set_visible(False); ax.tick_params(axis="y", length=0)
    fig.subplots_adjust(left=0.37, right=0.98, top=0.98, bottom=0.22)
    fig.savefig(HERE / "v2_reliability.svg", metadata=SVG_META); plt.close(fig)
    return out


if __name__ == "__main__":
    HERE.mkdir(exist_ok=True)
    res = {}
    for f in (fig_map, fig_spread, fig_language, fig_reliability):
        res[f.__name__] = f()
        print(f.__name__, res[f.__name__])
    # the numbers the poster text quotes, filled into poster/values_v2/values_v2.md by poster/build.py
    m, s = res["fig_map"], res["fig_spread"]
    words = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine"}
    k = m["models that lost >10% of interviews"]
    numbers = {"models": m["models"], "vendors": m["vendors"], "near_eu": m["nearest is European"],
               "refusers": words.get(k, str(k)), "models_kept": m["models"] - k,
               "near_eu_kept": m["nearest is European, without models that lost >10% of interviews"],
               "nearest_mean": m["nearest to model mean"], "wider": s["models wider than Norwegians"],
               "lang_models": res["fig_language"]["NB"]["n"], "manifest": POSTER}
    (ROOT / "poster/values_v2/numbers.json").write_text(json.dumps(numbers, indent=1) + "\n")
