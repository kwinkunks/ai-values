"""Main figures for the G-study write-up, from the Phase 3 matrix (7 languages, balanced (Williams) order) and the earlier English,
standard-order runs.

    uv run --group gstudy python gstudy/figures_main.py
        -> gstudy/figures/fig_language_panels.png   same models, different language, vs the people who answered in it
                                                    (balanced language study: 9 models x 5 languages + English, 30
                                                    interviews each; with --phase3, the Phase 3 matrix, to *_phase3.png)
           gstudy/figures/fig_rank_stability.png    do models keep their places across conditions?
           gstudy/figures/fig_consistency_lean.png  how noisy vs how atypical each model is

Individual respondents (for the population densities) are projected from the licensed WVS/EVS files exactly as the
country centroids are (imputed), and cached to gstudy/figures/_respondents.csv (git-ignored). Matched-language
comparison: a model asked in Norwegian is compared with Norway's respondents, and so on; English with the pooled
English-speaking countries (US, UK, Canada, Australia, New Zealand).
"""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde

HERE = Path(__file__).parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(HERE))
import compare as C   # noqa: E402
from report1 import VENDOR_COLORS, OTHER   # noqa: E402

FIGS = HERE / "figures"
CACHE = FIGS / "_respondents.csv"
INK, INK2, RULE, PALE = "#2B2A27", "#6B675E", "#D9D4C7", "#C9C4B6"
LANGS = ["EN", "NB", "DA", "SV", "FR", "DE", "KA"]
LNAME = {"EN": "English", "NB": "Norwegian", "DA": "Danish", "SV": "Swedish", "FR": "French", "DE": "German",
         "KA": "Georgian"}
# S003 codes of the matched populations
POP = {"EN": {"United States": 840, "Great Britain": 826, "Canada": 124, "Australia": 36, "New Zealand": 554},
       "NB": {"Norway": 578}, "DA": {"Denmark": 208}, "SV": {"Sweden": 752}, "FR": {"France": 250},
       "DE": {"Germany": 276}, "KA": {"Georgia": 268}}
POPNAME = {"EN": "English-speaking countries", "NB": "Norway", "DA": "Denmark", "SV": "Sweden", "FR": "France",
           "DE": "Germany", "KA": "Georgia"}


def respondents():
    if CACHE.exists():
        return pd.read_csv(CACHE)
    import compute_weights as CW
    from impute import map_coords
    codes = {c: lg for lg, d in POP.items() for c in d.values()}
    dx = CW.load_ivs()
    dx = dx[dx.S003.isin(codes)]
    W, M, S = (np.loadtxt(ROOT / "out" / f) for f in ("weights.txt", "column_means.txt", "column_sds.txt"))
    xy = map_coords(dx[CW.FEATURES].astype(float).values, M, S, W, R=np.loadtxt(ROOT / "out/item_correlations.txt"))
    out = pd.DataFrame({"S003": dx.S003.values, "lang": dx.S003.map(codes).values, "x": xy[:, 0], "y": xy[:, 1]})
    out = out.dropna()
    out.to_csv(CACHE, index=False)
    return out


def setup():
    plt.rcParams.update({"font.family": ["Palatino", "DejaVu Sans"], "font.size": 11, "axes.edgecolor": RULE,
                         "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2})


def tufte(ax, left=True):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_visible(left)


def matrix_means():
    import phase3 as P3
    df = P3.load()
    return df, df.groupby(["base", "lang"])[["x", "y"]].mean()


def density(ax, pts, color="#B9B2A3"):
    """Filled highest-density regions (50% and 80%) of a respondent cloud."""
    kde = gaussian_kde(pts.T)
    gx, gy = np.mgrid[-4:6.5:160j, -4:4.5:140j]
    z = kde(np.vstack([gx.ravel(), gy.ravel()])).reshape(gx.shape)
    zs = np.sort(kde(pts.T))
    levels = [zs[int(0.2 * len(zs))], zs[int(0.5 * len(zs))], z.max()]
    ax.contourf(gx, gy, z, levels=levels, colors=[color + "55", color + "AA"], zorder=1)


def fig_language_panels(df, mean, resp, cc, langs=LANGS, note=None, suffix=""):
    models = sorted(df.base.unique())
    vend = df.groupby("base").vendor.first()
    fig, axs = plt.subplots(2, 4, figsize=(16, 8.4), sharex=True, sharey=True)
    for ax in axs.flat[len(langs) + 1:]:
        ax.axis("off")
    for ax, lg in zip(axs.flat, langs):
        ax.scatter(cc.x, cc.y, s=6, color=PALE, lw=0, zorder=0)
        density(ax, resp[resp.lang == lg][["x", "y"]].to_numpy())
        for name in POP[lg]:
            if name in cc.index:
                ax.plot(cc.loc[name].x, cc.loc[name].y, "*", ms=11, color=INK, zorder=3)
        for m in models:
            if (m, lg) not in mean.index:
                continue
            x1, y1 = mean.loc[(m, lg)]
            col = VENDOR_COLORS.get(vend[m], OTHER)
            if lg != "EN" and (m, "EN") in mean.index:
                x0, y0 = mean.loc[(m, "EN")]
                ax.plot([x0, x1], [y0, y1], color=col, lw=0.6, alpha=0.35, zorder=2)
            ax.plot(x1, y1, "o", ms=5, color=col, mec="white", mew=0.6, zorder=4)
        ax.axhline(0, color=RULE, lw=0.5, zorder=0); ax.axvline(0, color=RULE, lw=0.5, zorder=0)
        ax.set_title(f"Asked in {LNAME[lg]}", loc="left", fontsize=12)
        ax.text(0.02, 0.03, f"shaded: people in {POPNAME[lg]}\n(50% / 80% of respondents)", transform=ax.transAxes,
                fontsize=8.5, color=INK2, va="bottom")
        ax.set_xlim(-3, 5.5); ax.set_ylim(-3.2, 3.6)
        tufte(ax)
    key = axs.flat[len(langs)]
    key.axis("off")
    present = [v for v in VENDOR_COLORS if v in set(vend.values)] + ["other"]
    for i, v in enumerate(present):
        key.plot(0.05, 0.92 - 0.09 * i, "o", ms=7, color=VENDOR_COLORS.get(v, OTHER), transform=key.transAxes)
        key.text(0.12, 0.92 - 0.09 * i, v, va="center", transform=key.transAxes, fontsize=11)
    key.text(0.05, 0.02, note or ("Dots: each model's mean position when asked\nin that language (25 models; balanced question\n"
             "order; 10 personas). Thin lines run from the\nmodel's English position. Stars: country\naverages "
             "(the five English-speaking\ncountries overlap)."), transform=key.transAxes, fontsize=9.5, color=INK2,
             va="bottom")
    for ax in axs[1][:len(langs) - 4]:
        ax.set_xlabel("survival ↔ self-expression")
    for ax in axs[0][max(0, len(langs) - 4):]:   # nothing drawn below: the x axis goes on this panel
        ax.set_xlabel("survival ↔ self-expression")
        ax.xaxis.set_tick_params(labelbottom=True)
    for ax in axs[:, 0]:
        ax.set_ylabel("traditional ↔ secular")
    fig.suptitle("Same models, different languages: where models land, against the people who answered in that "
                 "language", x=0.01, ha="left", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(FIGS / f"fig_language_panels{suffix}.png", dpi=170); plt.close(fig)


def fig_rank_stability(df, mean):
    """One row per model: its rank (1 = furthest toward self-expression / secular) under each of 8 conditions, joined by
    a bar showing the range. Short bars = a model that keeps its place; long bars = one that doesn't."""
    import phase1 as P1
    std = P1.load().groupby("model")[["x", "y"]].mean()
    models = [m for m in sorted(df.base.unique()) if m in std.index]
    vend = df.groupby("base").vendor.first()
    conds = ["EN std"] + LANGS
    fig, axs = plt.subplots(1, 2, figsize=(14, 8.5), sharey=False)
    out = {}
    for ax, col, title in zip(axs, ("x", "y"), ("survival ↔ self-expression\n(rank 1 = most self-expression)",
                                               "traditional ↔ secular\n(rank 1 = most secular)")):
        vals = pd.DataFrame({c: [std.loc[m, col] if c == "EN std" else mean.loc[(m, c), col] for m in models]
                             for c in conds}, index=models)
        ranks = vals.rank(ascending=False)
        med = ranks.median(axis=1).sort_values()
        for row, m in enumerate(med.index):
            colr = VENDOR_COLORS.get(vend[m], OTHER)
            r = ranks.loc[m]
            ax.plot([r.min(), r.max()], [row, row], color=colr, lw=5, alpha=0.25, solid_capstyle="round")
            ax.scatter(r.drop("EN std"), [row] * (len(conds) - 1), s=14, color=colr, zorder=3)
            ax.plot(r["EN std"], row, marker="D", ms=6, mfc="white", mec=colr, mew=1.5, zorder=4)
            ax.text(-0.5, row, m, ha="right", va="center", fontsize=9, color=colr)
        ax.set_ylim(len(models) - 0.4, -0.8); ax.set_yticks([])
        ax.set_xlim(-0.2, len(models) + 1); ax.set_xticks([1, 5, 10, 15, 20, 25])
        ax.set_xlabel("rank among the 25 models"); ax.set_title(title, loc="left", fontsize=11.5)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        rc = [ranks.iloc[:, i].corr(ranks.iloc[:, i + 1]) for i in range(len(conds) - 1)]
        out[col] = (ranks, rc)
    fig.text(0.01, 0.015, "Dots: rank when asked in each of the 7 languages (balanced (Williams) question order). Open diamond: "
             "English with the standard order (the map in the app). Bar: range of ranks. Sorted by median rank.",
             fontsize=9.5, color=INK2)
    fig.suptitle("Do models keep their places across languages and question orders?", x=0.01, ha="left", fontsize=13)
    fig.tight_layout(rect=(0.06, 0.04, 1, 0.95))
    fig.savefig(FIGS / "fig_rank_stability.png", dpi=170); plt.close(fig)
    return out


def fig_consistency_lean(df, mean, resp):
    import arviz as az
    models = sorted(df.base.unique())
    vend = df.groupby("base").vendor.first()
    import fitcache
    for c in ("x", "y"):
        fitcache.verify(HERE / f"fits/phase3_{c}.nc", df)       # df: phase3.load(), via matrix_means()
    sx = az.from_netcdf(HERE / "fits/phase3_x.nc").posterior["sigma_resid"].stack(s=("chain", "draw")).values
    sy = az.from_netcdf(HERE / "fits/phase3_y.nc").posterior["sigma_resid"].stack(s=("chain", "draw")).values
    noise = np.median(np.sqrt(sx ** 2 + sy ** 2), axis=1)               # model order = sorted base names (phase3.load)
    # lean: Mahalanobis distance of the model's mean position from the matched population, averaged over languages
    stats = {}
    for lg in LANGS:
        pts = resp[resp.lang == lg][["x", "y"]].to_numpy()
        stats[lg] = (pts.mean(0), np.linalg.inv(np.cov(pts.T)))
    lean = []
    for m in models:
        d = []
        for lg in LANGS:
            if (m, lg) in mean.index:
                mu, Si = stats[lg]
                v = mean.loc[(m, lg)].to_numpy() - mu
                d.append(np.sqrt(v @ Si @ v))
        lean.append(np.mean(d))
    lean = np.array(lean)
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.axvline(np.median(noise), color=RULE, lw=0.8, ls="--"); ax.axhline(np.median(lean), color=RULE, lw=0.8, ls="--")
    for i, m in enumerate(models):
        col = VENDOR_COLORS.get(vend[m], OTHER)
        ax.plot(noise[i], lean[i], "o", ms=8, color=col, mec="white", mew=0.8)
        off = {"Kimi K2.6": (5, 6), "GPT-6.2 Sol": (-8, -11), "Mistral L 3": (-8, 6), "GPT-5.6 Sol": (5, -10)}
        dx, dy = off.get(m, (5, 3))
        ax.annotate(m, (noise[i], lean[i]), fontsize=8, color=col, xytext=(dx, dy), textcoords="offset points",
                    ha="right" if dx < 0 else "left")
    kw = dict(transform=ax.transAxes, fontsize=10, color=INK2, style="italic")
    ax.text(0.02, 0.97, "consistent, atypical", va="top", **kw)
    ax.text(0.98, 0.97, "noisy, atypical", va="top", ha="right", **kw)
    ax.text(0.02, 0.02, "consistent, typical", **kw)
    ax.text(0.98, 0.02, "noisy, typical", ha="right", **kw)
    ax.set_xlabel("noise: SD of a single conversation's position around the model's own mean (map units)")
    ax.set_ylabel("lean: distance from the people who answered in the same language\n"
                  "(Mahalanobis, averaged over 7 languages; 1 ≈ one SD of that population)")
    ax.set_title("How noisy, and how atypical, is each model?", loc="left", fontsize=13)
    tufte(ax)
    fig.tight_layout(); fig.savefig(FIGS / "fig_consistency_lean.png", dpi=170); plt.close(fig)
    return pd.DataFrame({"model": models, "vendor": vend[models].values, "noise": noise.round(2), "lean": lean.round(2)})


def main():
    setup(); FIGS.mkdir(exist_ok=True)
    resp = respondents()
    cc = C.load_country_centroids().set_index("country")
    df, mean = matrix_means()
    if "--phase3" in sys.argv:
        fig_language_panels(df, mean, resp, cc, suffix="_phase3")
    else:
        import balanced as B
        bl = B.load_language(manifest=B.REPORT_MANIFEST)
        fig_language_panels(bl, bl.groupby(["base", "lang"])[["x", "y"]].mean(), resp, cc,
                            langs=["EN", "NB", "DA", "SV", "DE", "KA"],
                            note="Dots: each model's mean position with that\nlanguage's questionnaire and personas (9\nmodels; 15 interviews "
                                 "each: the persona\nslots with the options as printed in English,\nthe same slots and "
                                 "question orders in every\nlanguage). Thin lines run from the model's\nEnglish position. "
                                 "Stars: country averages\n(the English-speaking countries overlap).")
    rk = fig_rank_stability(df, mean)
    for col, (ranks, rc) in rk.items():
        print(col, "neighbour rank correlations:", [round(r, 2) for r in rc])
    t = fig_consistency_lean(df, mean, resp)
    print(t.sort_values("lean").to_string(index=False))


if __name__ == "__main__":
    main()
