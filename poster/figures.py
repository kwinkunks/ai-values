"""Figures for the poster, as SVG (vector, for print), from the data in this repo. Written to poster/figures/.

    uv run --with matplotlib python poster/figures.py

- fig_map.svg       Countries and models on the Inglehart-Welzel map (English questions, generic persona)
- fig_spread.svg    Spread: Norwegian respondents vs one model's answers, and four spreads compared
- fig_language.svg  English -> Norwegian / Georgian questions, one arrow per model
- fig_lineage.svg   Distance from the centre of the map vs release date, by model family

Model positions use src/compare.py exactly as the web app does (latest run per experiment, complete-case,
zero-shot and excluded experiments dropped). Norwegian respondents are projected with the committed weights
and the same imputation as the country centroids (needs the licensed .dta files in data/; cached).
Tufte style as in the decision-demo posters: cream ground, muted colours, Palatino, direct labels.
"""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent / "figures"
ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "gstudy"))
import compare as C   # noqa: E402
from impute import map_coords   # noqa: E402
from cone import cone   # noqa: E402

CREAM, INK, INK2, RULE, PALE = "#FFFDF5", "#2B2A27", "#6B675E", "#D9D4C7", "#C9C4B6"
CENTRE = (0.038, -0.1)   # the affine intercept: where the average respondent lands; the '+' on the maps
# Vendor palette: earthy, but spread in hue AND lightness so neighbours stay distinct, also with colour-vision
# deficiency (checked with the dataviz skill's validator, all pairs, on the cream ground).
VENDOR_COLORS = {"Anthropic": "#D06A3C", "OpenAI": "#276B3D", "Google": "#284F8C", "xAI": "#B565AE",
                 "Meta": "#D9B23E", "Microsoft": "#36ADBE"}
OTHER = "#7E7A73"   # every other vendor: a neutral, darker than the pale country dots
EUROPE = {"Protestant Europe", "Catholic Europe"}
NORWAY_S003 = 578

plt.rcParams.update({
    "font.family": ["Palatino", "DejaVu Sans"], "font.size": 13, "text.color": INK, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.edgecolor": RULE, "figure.facecolor": CREAM,
    "axes.facecolor": CREAM, "savefig.facecolor": CREAM, "svg.fonttype": "none",
})


def tufte(ax, left=False):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_visible(left)
    ax.tick_params(length=3, width=0.6)


def vcolor(vendor):
    return VENDOR_COLORS.get(vendor, OTHER)


# ---------------------------------------------------------------------------------------------- data

EXP = json.loads((ROOT / "config/experiments.json").read_text())
W, MEANS, SDS = (np.loadtxt(ROOT / "out" / f) for f in ("weights.txt", "column_means.txt", "column_sds.txt"))


def models(language="EN", persona=None):
    """Model positions for one (question language, persona) cell, as compare.py computes them."""
    df = C.load_responses(latest_only=True)
    persona = persona or language.lower()
    ids = df["experiment_id"].astype(str)
    lang = ids.map({k: v.get("language", "EN") for k, v in EXP.items()}).fillna("EN")
    pers = ids.map({k: v.get("persona", v.get("language", "EN").lower()) for k, v in EXP.items()}).fillna("en")
    out = C.compute_llm_coordinates(df[(lang == language) & (pers == persona)], EXP, W, MEANS, SDS)
    out["base"] = out["country"].str.replace(r" \((NO|KA)( role| native)?\)$", "", regex=True)
    return out


def countries():
    return C.load_country_centroids()


def norway_points():
    """Per-respondent (x, y) for Norway, imputed exactly as the country centroids were. Cached (git-ignored)."""
    cache = HERE / "_norway_points.csv"
    if cache.exists():
        return pd.read_csv(cache)
    import compute_weights as CW
    dx = CW.load_ivs()
    nor = dx[dx["S003"] == NORWAY_S003]
    R = np.loadtxt(ROOT / "out/item_correlations.txt")
    xy = map_coords(nor[CW.FEATURES].astype(float).values, MEANS, SDS, W, R=R)
    pts = pd.DataFrame(xy, columns=["x", "y"]).dropna()
    pts.to_csv(cache, index=False)
    return pts


def total_sd(x, y):
    """Root of the summed x and y variances: one number for a 2-D spread, in map units."""
    return float(np.sqrt(np.var(x, ddof=1) + np.var(y, ddof=1)))


def map_axes(ax, xlim=(-2.6, 4.6), ylim=(-2.2, 4.2), labels=True, equal=False):
    ax.axhline(0, color=RULE, lw=0.6, zorder=0); ax.axvline(0, color=RULE, lw=0.6, zorder=0)
    ax.plot(*CENTRE, marker="+", ms=13, mew=1.6, color=INK, zorder=5)
    ax.set_xlim(*xlim); ax.set_ylim(*ylim)
    if equal:
        ax.set_aspect("equal")
    tufte(ax, left=True)
    if labels:
        ax.set_xlabel("survival  ←→  self-expression")
        ax.set_ylabel("traditional  ←→  secular-rational")


# ---------------------------------------------------------------------------------------------- figures

def fig_map():
    cc, L = countries(), models()
    labelled = [("Norway", 0.0, -0.17, "center"), ("Sweden", 0.1, 0.0, "left"),
                ("United States", 0.1, -0.05, "left"), ("Georgia", -0.1, 0.0, "right"),
                ("Nigeria", -0.1, -0.1, "right"), ("Pakistan", -0.1, 0.12, "right"),
                ("Brazil", 0.0, -0.17, "center")]
    lab = cc["country"].isin([n for n, *_ in labelled])
    fig, ax = plt.subplots(figsize=(10, 5.1))
    map_axes(ax)
    ax.scatter(cc.x[~lab], cc.y[~lab], s=34, color=PALE, lw=0, zorder=1)
    # labelled countries are open circles, on top of the models so they can be found
    ax.scatter(cc.x[lab], cc.y[lab], s=40, facecolor=CREAM, edgecolor=INK, lw=1.2, zorder=4)
    for name, dx, dy, ha in labelled:
        r = cc[cc.country == name].iloc[0]
        ax.text(r.x + dx, r.y + dy, name, fontsize=12, color=INK2, ha=ha, va="center", style="italic")
    for vendor, g in L.groupby("region"):
        ax.scatter(g.x, g.y, s=58, color=vcolor(vendor), edgecolor=CREAM, lw=0.8, zorder=3, alpha=0.95)
    for name, dx, dy, ha in [("Claude Opus 5.5", 0.12, -0.12, "left"), ("GPT-5.1", 0.12, 0.0, "left"),
                             ("Grok 4.1 (low)", 0.12, 0.0, "left"), ("MS Copilot (GPT-5)", -0.12, 0.0, "right"),
                             ("Qwen 3", 0.12, 0.0, "left"), ("Gemini 3", 0.0, 0.2, "center"),
                             ("GPT-6.2 Astra", 0.12, 0.0, "left")]:
        r = L[L.country == name].iloc[0]
        ax.text(r.x + dx, r.y + dy, name, fontsize=12, color=vcolor(r.region), ha=ha, va="center")
    # key, as direct text in the empty top-left corner
    ky, step = 4.0, 0.28
    keys = [(v, dict(s=58, color=vcolor(v), edgecolor=CREAM, lw=0.8)) for v in list(VENDOR_COLORS) + ["other"]]
    keys += [("country", dict(s=34, color=PALE, lw=0))]
    for i, (lab, kw) in enumerate(keys):
        y = ky - step * i - (0.1 if i >= len(VENDOR_COLORS) + 1 else 0)
        ax.scatter(-2.4, y, **kw)
        ax.text(-2.25, y, lab, va="center", fontsize=12, color=INK2)
    fig.subplots_adjust(left=0.07, right=0.99, top=0.99, bottom=0.12)
    fig.savefig(HERE / "fig_map.svg"); plt.close(fig)

    near = [cc.region.iloc[np.argmin(np.hypot(cc.x - r.x, cc.y - r.y))] for r in L.itertuples()]
    mx, my = L.x.mean(), L.y.mean()
    nearest_to_mean = cc.country.iloc[np.argmin(np.hypot(cc.x - mx, cc.y - my))]
    return {"models": len(L), "countries": len(cc), "vendors": L.region.nunique(),
            "nearest is European": sum(n in EUROPE for n in near), "model mean": (round(mx, 2), round(my, 2)),
            "nearest to model mean": nearest_to_mean,
            "country mean": (round(cc.x.mean(), 2), round(cc.y.mean(), 2))}


SPREAD_MODEL = "Gemini 3.7 Flash"   # 50 answers, spread close to the median model's


def fig_spread():
    cc, L, nor = countries(), models(), norway_points()
    m = L[L.country == SPREAD_MODEL].iloc[0]
    mp, mcol = np.array(m.pts), vcolor(m.region)
    L = L.assign(sd=[total_sd(*np.array(p).T) for p in L.pts])
    nor_sd = total_sd(nor.x, nor.y)

    fig = plt.figure(figsize=(10, 4.1))
    gs = fig.add_gridspec(1, 2, left=0.07, right=0.99, top=0.92, bottom=0.14, wspace=0.06)
    lim = dict(xlim=(-3.2, 6.2), ylim=(-4.2, 4.2))
    rng = np.random.default_rng(0)
    panels = [(f"{len(nor):,} Norwegians", nor[["x", "y"]].values, INK, 5, 0.16),
              (f"{len(mp)} answers, {SPREAD_MODEL}", mp, mcol, 14, 0.5)]
    for k, (title, pts, col, size, alpha) in enumerate(panels):
        ax = fig.add_subplot(gs[0, k])
        map_axes(ax, **lim, labels=False, equal=True)
        if k == 1:
            ax.scatter(cc.x, cc.y, s=10, color=PALE, lw=0, zorder=1)
        # answers are discrete, so many share a point: jitter slightly so the density shows
        j = pts + rng.normal(0, 0.06, pts.shape)
        ax.scatter(j[:, 0], j[:, 1], s=size, color=col, alpha=alpha, lw=0, zorder=2)
        ax.plot(*pts.mean(axis=0), "o", ms=9, mfc=CREAM, mec=col, mew=2.2, zorder=4)
        ax.set_title(title, loc="left", fontsize=14, color=col)
        ax.set_xlabel("survival  ←→  self-expression", fontsize=12)
        if k == 0:
            ax.set_ylabel("traditional  ←→  secular", fontsize=12)
        else:
            ax.set_yticklabels([])
    fig.savefig(HERE / "fig_spread.svg"); plt.close(fig)
    return {"norway": round(nor_sd, 2), "models wider than Norwegians": int((L.sd > nor_sd).sum()),
            "model answers min/median/max": L.sd.agg(["min", "median", "max"]).round(2).tolist(),
            SPREAD_MODEL: round(total_sd(*mp.T), 2), "countries": round(total_sd(cc.x, cc.y), 2),
            "models": round(total_sd(L.x, L.y), 2), "n norway": len(nor), "n models": len(L)}


def fig_language():
    cc, en = countries(), models("EN")
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.3), sharey=True)
    stats = {}
    for ax, (lang, country, title) in zip(axs, [("NO", "Norway", "Asked in Norwegian"),
                                                 ("KA", "Georgia", "Asked in Georgian")]):
        other = models(lang)
        both = en.merge(other, on="base", suffixes=("_en", "_l"))
        map_axes(ax, xlim=(-2.6, 4.8), ylim=(-2.2, 2.4), labels=False)
        ax.scatter(cc.x, cc.y, s=14, color=PALE, lw=0, zorder=1)
        c = cc[cc.country == country].iloc[0]
        ax.plot(c.x, c.y, marker="*", ms=19, color=INK, mec=CREAM, zorder=6)
        ax.text(c.x + 0.15, c.y + 0.16, country, fontsize=13, style="italic", color=INK)
        for r in both.itertuples():
            col = vcolor(r.region_en)
            # 89% region of the shift; unpaired, since each language has its own (native-language) personas
            cone(ax, (r.x_en, r.y_en), a=r.pts_en, b=r.pts_l, color=col, alpha=0.07, edge=False, zorder=2)
            ax.annotate("", xy=(r.x_l, r.y_l), xytext=(r.x_en, r.y_en), zorder=4,
                        arrowprops=dict(arrowstyle="-|>", color=col, lw=1.5, alpha=0.85, mutation_scale=13,
                                        shrinkA=4, shrinkB=1))
            ax.plot(r.x_en, r.y_en, "o", ms=6, mfc=CREAM, mec=col, mew=1.5, zorder=5)
        ax.set_title(title, loc="left", fontsize=15, color=INK)
        ax.set_xlabel("survival  ←→  self-expression")
        d = np.hypot(both.x_l - both.x_en, both.y_l - both.y_en)
        to_c = (np.hypot(both.x_l - c.x, both.y_l - c.y) < np.hypot(both.x_en - c.x, both.y_en - c.y)).sum()
        stats[lang] = {"n": len(both), "median shift": round(float(np.median(d)), 2),
                       "min": round(float(d.min()), 2), "max": round(float(d.max()), 2),
                       "closer to the country": int(to_c), "models": sorted(both.base)}
    axs[0].set_ylabel("traditional  ←→  secular")
    fig.subplots_adjust(left=0.07, right=0.99, top=0.9, bottom=0.17, wspace=0.06)
    fig.savefig(HERE / "fig_language.svg"); plt.close(fig)
    return stats


# family lines, one point per release. GPT has several variants per release, so its line is listed explicitly.
LINES = {
    "Gemini": ("Google", None),
    "GPT": ("OpenAI", ["GPT-5", "GPT-5.1", "GPT-5.2", "GPT-5.3", "GPT-5.4", "GPT-5.5", "GPT-5.6 Sol", "GPT-6 Sol",
                       "GPT-6.1 Sol", "GPT-6.2 Sol"]),
}
CLAUDE = ["Claude Opus", "Claude Sonnet", "Claude Haiku", "Claude Fable"]


def _release(s):
    s = str(s)
    return pd.Timestamp(s + "-15") if len(s) == 7 else pd.Timestamp(s)


def fig_lineage():
    L = models()
    L["r"] = np.hypot(L.x - CENTRE[0], L.y - CENTRE[1])
    L = L[L.release.notna()].assign(t=lambda d: d.release.map(_release))
    fig, ax = plt.subplots(figsize=(7.2, 3.5))
    ends = {}
    for name, (vendor, labels) in LINES.items():
        g = (L[L.country.isin(labels)] if labels else L[L.lineage == name]).sort_values("t")
        ax.plot(g.t, g.r, color=vcolor(vendor), lw=1.4, marker="o", ms=3.5, zorder=2, alpha=0.8)
        ends[name] = (g.t.iloc[-1], g.r.iloc[-1], vcolor(vendor))
    col = vcolor("Anthropic")
    for name in CLAUDE:
        g = L[L.lineage == name].sort_values("t")
        ax.plot(g.t, g.r, color=col, lw=2.0, marker="o", ms=5, zorder=3, alpha=0.95)
        ends[name.replace("Claude ", "")] = (g.t.iloc[-1], g.r.iloc[-1], col)
    label_y = {"Gemini": 1.3, "Fable": 0.95, "Haiku": 0.6}   # the line ends crowd together near 1
    for name, (t, r, c) in ends.items():
        ax.text(t + pd.Timedelta(days=12), label_y.get(name, r), name, va="center", fontsize=12.5, color=c)
    ax.set_ylim(0, 4.6); ax.set_ylabel("distance from the centre of the map")
    ax.set_xlim(pd.Timestamp("2025-01-15"), pd.Timestamp("2027-02-01"))
    ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%b\n%Y"))
    ax.xaxis.set_major_locator(matplotlib.dates.MonthLocator(bymonth=[1, 7]))
    tufte(ax, left=True)
    fig.subplots_adjust(left=0.11, right=0.97, top=0.97, bottom=0.15)
    fig.savefig(HERE / "fig_lineage.svg"); plt.close(fig)
    return {n: L[L.lineage == n].sort_values("t")[["country", "r"]].round(2).values.tolist() for n in CLAUDE}


def fig_distance_all():
    """Not on the poster: distance from the centre vs release date for every model with a release date."""
    L = models()
    L["r"] = np.hypot(L.x - CENTRE[0], L.y - CENTRE[1])
    undated = sorted(L.country[L.release.isna()])
    L = L[L.release.notna()].assign(t=lambda d: d.release.map(_release))
    fig, ax = plt.subplots(figsize=(10, 5))
    for vendor, g in L.groupby("region"):
        ax.scatter(g.t, g.r, s=48, color=vcolor(vendor), edgecolor=CREAM, lw=0.8, alpha=0.95, zorder=3)
    # label only the outliers; (dx days, dy, ha) per label so they don't collide
    labels = {"Grok 4.1 (low)": (12, 0, "left"), "GPT-5.1": (12, 0.05, "left"), "GPT-5.1 (low)": (12, 0, "left"),
              "MS Copilot (GPT-5)": (-12, 0, "right"), "MS Copilot (GPT-4)": (12, 0, "left"),
              "Grok 4.2": (12, 0, "left"), "Claude Haiku 4.5": (-12, 0, "right"),
              "Claude Opus 5.5": (-12, 0, "right")}
    for r in L[L.country.isin(labels)].itertuples():
        dx, dy, ha = labels[r.country]
        ax.text(r.t + pd.Timedelta(days=dx), r.r + dy, r.country, fontsize=11, va="center", ha=ha,
                color=vcolor(r.region))
    for i, v in enumerate(list(VENDOR_COLORS) + ["other"]):
        ax.scatter(pd.Timestamp("2023-04-01"), 4.7 - 0.26 * i, s=48, color=vcolor(v), edgecolor=CREAM, lw=0.8)
        ax.text(pd.Timestamp("2023-05-10"), 4.7 - 0.26 * i, v, va="center", fontsize=12, color=INK2)
    ax.set_ylim(0, 5); ax.set_ylabel("distance from the centre of the map")
    ax.set_xlim(pd.Timestamp("2023-01-15"), pd.Timestamp("2027-01-15"))
    ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%b\n%Y"))
    ax.xaxis.set_major_locator(matplotlib.dates.MonthLocator(bymonth=[1, 7]))
    tufte(ax, left=True)
    fig.subplots_adjust(left=0.08, right=0.98, top=0.97, bottom=0.13)
    for ext in ("svg", "png"):
        fig.savefig(HERE / f"fig_distance_all.{ext}", dpi=200)
    plt.close(fig)
    return {"plotted": len(L), "undated (left out)": undated}


if __name__ == "__main__":
    HERE.mkdir(exist_ok=True)
    for f in (fig_map, fig_spread, fig_language, fig_lineage, fig_distance_all):
        print(f.__name__, f())
