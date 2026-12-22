"""How the question language moves models on the Inglehart-Welzel map. By default from the balanced language study
(9 models x 5 languages + English, 30 interviews each: 30 personas, 10 Williams question orders x 3; English is the
balanced survey); with --phase3, from the earlier Phase 3 matrix (25 models x 7 languages x 10 personas), written to
*_phase3.png. A model's position in a language = mean of its interviews; a shift = position in language L minus
position in English, in map units.

    uv run --group gstudy python gstudy/fig_language_shifts.py [--phase3]
        -> gstudy/figures/fig_language_shift_vectors.png  one panel per language, one arrow per model + the average
           gstudy/figures/fig_language_mean_shifts.png    average shift per language from a common origin, 89% bootstrap

Arrows are drawn in one colour rather than by vendor: with 25 arrows per panel and 7 vendors (10 OpenAI) the vendor
colours compete with the one thing to read (direction and length of the shift), and vendor is not the question here.
"""
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "src"))
import phase3 as P3   # noqa: E402
import compare as C   # noqa: E402
from cone import cone   # noqa: E402

INK, INK2, RULE, PALE = "#2B2A27", "#6B675E", "#D9D4C7", "#C9C4B6"
ARROW = "#4F6D8F"     # muted slate blue for individual models
LANGS = ["NB", "DA", "SV", "DE", "FR", "KA"]
PHASE3 = "--phase3" in sys.argv
if not PHASE3:
    LANGS = ["NB", "DA", "SV", "DE", "KA"]
SUFFIX = "_phase3" if PHASE3 else ""
LNAME = {"EN": "English", "NB": "Norwegian", "DA": "Danish", "SV": "Swedish", "FR": "French", "DE": "German",
         "KA": "Georgian"}
COUNTRY = {"NB": "Norway", "DA": "Denmark", "SV": "Sweden", "FR": "France", "DE": "Germany", "KA": "Georgia"}
EN_COUNTRIES = ["United States", "Great Britain", "Canada", "Australia", "New Zealand"]
FIGS = HERE / "figures"


def setup():
    plt.rcParams.update({"font.family": ["Palatino", "DejaVu Sans"], "font.size": 11, "axes.edgecolor": RULE,
                         "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2})


def tufte(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def data():
    if PHASE3:
        df = P3.load()
    else:
        import balanced as B
        df = B.load_language(manifest=B.REPORT_MANIFEST)
    pos = df.groupby(["base", "lang"])[["x", "y"]].mean()
    en = pos.xs("EN", level="lang")
    out = {L: (en, pos.xs(L, level="lang").loc[en.index]) for L in LANGS}
    return out, C.load_country_centroids().set_index("country")


def boot(d, n=10000, seed=1):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), (n, len(d)))
    return d[idx].mean(1)   # (n, 2)


def fmt(v):
    return f"{v:+.2f}".replace("-", "−")


def design_note(n):
    if PHASE3:
        return (f"{n} models; each arrow end = mean of 10 conversations (one per persona), conversation mode, "
                "balanced question order.")
    return (f"{n} models; each arrow end = mean of the 15 persona slots asked with the answer options as printed in "
            "English, in both languages (same slots, question orders and option order); native-language "
            "questionnaire and personas.")


def fig_vectors(D, cc):
    n = len(D[LANGS[0]][0])
    fig, axes = plt.subplots(2, 3, figsize=(13, 8.6), sharex=True, sharey=True)
    for ax in axes.flat[len(LANGS):]:
        ax.axis("off")
    for ax, L in zip(axes.flat, LANGS):
        en, la = D[L]
        ax.scatter(cc.x, cc.y, s=7, color=PALE, alpha=0.6, lw=0, zorder=0)
        ax.axhline(0, color=RULE, lw=0.4, zorder=0); ax.axvline(0, color=RULE, lw=0.4, zorder=0)
        for (x0, y0), (x1, y1) in zip(en.to_numpy(), la.to_numpy()):
            ax.annotate("", xy=(x1, y1), xytext=(x0, y0), zorder=3,
                        arrowprops=dict(arrowstyle="-|>", color=ARROW, alpha=0.75, lw=1.0, mutation_scale=8,
                                        shrinkA=0, shrinkB=0))
        m0, m1 = en.to_numpy().mean(0), la.to_numpy().mean(0)
        # 89% region of the average shift, over models (each model's shift = its language mean − its English mean)
        cone(ax, m0, diffs=la.to_numpy() - en.to_numpy(), color=INK, alpha=0.13, zorder=5)
        ax.annotate("", xy=m1, xytext=m0, zorder=7,
                    arrowprops=dict(arrowstyle="-|>", color=INK, lw=3.0, mutation_scale=18, shrinkA=0, shrinkB=0))
        ax.plot(*m0, "o", ms=6, mfc="white", mec=INK, mew=1.6, zorder=8)
        c = cc.loc[COUNTRY[L]]
        ax.plot(c.x, c.y, "*", ms=12, color=INK, mec="white", mew=0.8, zorder=9)
        ax.annotate(COUNTRY[L], (c.x, c.y), xytext=(7, -12), textcoords="offset points", fontsize=9.5, color=INK,
                    style="italic", zorder=9, path_effects=[pe.withStroke(linewidth=3, foreground="white")])
        d = m1 - m0
        ax.set_title(f"{LNAME[L]}: {fmt(d[0])} on x, {fmt(d[1])} on y", loc="left", fontsize=12, color=INK)
        tufte(ax)
        ax.tick_params(labelsize=8.5, length=2)
    ax = axes[0, 0]
    ax.set_xlim(-2.6, 4.6); ax.set_ylim(-2.4, 3.0)
    for ax in axes[1][:len(LANGS) - 3]:
        ax.set_xlabel("x: survival  ←→  self-expression", fontsize=10)
    if len(LANGS) < 6:   # the empty corner: x labels go on the panel above it
        for ax in axes[0][len(LANGS) - 3:]:
            ax.xaxis.set_tick_params(labelbottom=True)
            ax.set_xlabel("x: survival  ←→  self-expression", fontsize=10)
    for ax in axes[:, 0]:
        ax.set_ylabel("y: traditional  ←→  secular", fontsize=10)
    fig.suptitle("Asking in another language moves models: from English (arrow tail) to each language (arrow head)",
                 x=0.012, ha="left", fontsize=13.5, color=INK, y=0.985)
    fig.text(0.012, 0.012,
             design_note(n) + " Thin arrows: individual models.\nBold arrow: average over the " + str(n) + " models, from the average "
             "English position (open circle); shaded cone: 89% region of that average shift (over models).\nStar: the country whose language it is. "
             "Grey dots: countries. Shifts in map units; for scale, countries spread with SD 1.19 on x and 0.76 on y.",
             fontsize=8.8, color=INK2, va="bottom")
    fig.tight_layout(rect=(0, 0.065, 1, 0.96))
    out = FIGS / f"fig_language_shift_vectors{SUFFIX}.png"
    fig.savefig(out, dpi=170); plt.close(fig)
    print("wrote", out)


def fig_means(D, cc):
    fig, ax = plt.subplots(figsize=(11, 5.9))
    en_all = D[LANGS[0]][0].to_numpy().mean(0)
    en_ctry = cc.loc[EN_COUNTRIES][["x", "y"]].to_numpy().mean(0)
    ax.axhline(0, color=RULE, lw=0.6, zorder=0); ax.axvline(0, color=RULE, lw=0.6, zorder=0)
    # label positions in data coordinates (ha, va); leader lines for the crowded Nordic tips
    lab_at = {"SV": (2.02, 0.20, "left", "center"), "DA": (2.02, -0.05, "left", "center"),
              "NB": (2.02, -0.30, "left", "center"), "DE": (0.70, 0.50, "center", "bottom"),
              "FR": (0.98, -0.32, "center", "top"), "KA": (-0.95, -1.06, "center", "top")}
    if not PHASE3:   # the balanced study's shifts: German and Swedish labelled above their ellipses
        lab_at.update({"DE": (0.15, 0.84, "center", "bottom"), "SV": (2.45, 0.84, "right", "bottom"),
                       "DA": (2.1, 0.06, "left", "center"), "NB": (2.1, -0.22, "left", "center")})
    cty_off = {"NB": (6, 2), "DA": (6, -9), "SV": (6, 2), "DE": (6, -3), "FR": (6, -9), "KA": (6, -4)}
    rows = []
    for L in LANGS:
        en, la = D[L]
        d = (la.to_numpy() - en.to_numpy())
        mu, bs = d.mean(0), boot(d)
        lo, hi = np.percentile(bs, [5.5, 94.5], axis=0)
        rows.append((L, mu, lo, hi))
        # matched-country direction: from the average English model position to the country
        c = cc.loc[COUNTRY[L]][["x", "y"]].to_numpy().astype(float) - en_all
        ax.annotate("", xy=c, xytext=(0, 0), zorder=1,
                    arrowprops=dict(arrowstyle="-|>", color=PALE, lw=1.0, ls=(0, (3, 2)), mutation_scale=9,
                                    shrinkA=0, shrinkB=0))
        ax.plot(*c, "*", ms=8, color="#A9A395", mec="white", mew=0.5, zorder=1)
        ax.annotate(COUNTRY[L], c, xytext=cty_off[L], textcoords="offset points", fontsize=8.5, color="#8E897D",
                    style="italic", ha="right" if cty_off[L][0] < 0 else "left")
                # error cone: the 89% region of the mean shift over models (normal approximation; the bootstrap
        # interval printed below agrees), joined to the origin by its tangents
        cone(ax, (0, 0), diffs=d, color=ARROW, alpha=0.18, zorder=2)
        ax.annotate("", xy=mu, xytext=(0, 0), zorder=4,
                    arrowprops=dict(arrowstyle="-|>", color=INK, lw=2.0, mutation_scale=14, shrinkA=0, shrinkB=0))
        tx, ty, ha, va = lab_at[L]
        lead = dict(arrowstyle="-", color=INK2, lw=0.5, shrinkA=2, shrinkB=4) if L in ("SV", "DA", "NB", "FR") and (PHASE3 or L != "SV") else None
        ax.annotate(f"{LNAME[L]}: x {fmt(mu[0])}, y {fmt(mu[1])}", mu, xytext=(tx, ty), textcoords="data",
                    fontsize=10, color=INK, zorder=5, ha=ha, va=va, arrowprops=lead,
                    path_effects=[pe.withStroke(linewidth=3, foreground="white")])
    # where the English-speaking countries sit relative to the average English model position, for reference
    e = en_ctry - en_all
    ax.plot(*e, "*", ms=8, color="#A9A395", mec="white", mew=0.5, zorder=1)
    ax.annotate("English-speaking\ncountries (avg.)", e, xytext=(6, -10), textcoords="offset points", fontsize=8.5,
                color="#8E897D", style="italic")
    ax.plot(0, 0, "o", ms=6, mfc="white", mec=INK, mew=1.5, zorder=6)
    ax.annotate("English", (0, 0), xytext=(-8, 6), textcoords="offset points", fontsize=9.5, color=INK, ha="right")
    ax.set_aspect("equal")
    allp = np.vstack([r[1] for r in rows] + [cc.loc[COUNTRY[L]][["x", "y"]].to_numpy().astype(float) - en_all
                                             for L in LANGS] + [e])
    ax.set_xlim(allp[:, 0].min() - 0.25, 3.35)
    ax.set_ylim(allp[:, 1].min() - 0.25, 0.85 if PHASE3 else 1.05)
    ax.set_xlabel("shift on x (survival ←→ self-expression), map units")
    ax.set_ylabel("shift on y (traditional ←→ secular), map units")
    ax.set_title(f"Average shift from English, by question language ({len(D[LANGS[0]][0])} models)", loc="left", fontsize=13, color=INK)
    tufte(ax)
    fig.text(0.012, 0.012,
             f"Black arrows: mean over {len(D[LANGS[0]][0])} models of (position in language − position in English); shaded cone: "
             "89% region of the mean shift (over models).\nDashed grey: direction from the average English model "
             "position to the matched country. Scale: countries spread with SD 1.19 on x and 0.76 on y.",
             fontsize=8.6, color=INK2, va="bottom")
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    out = FIGS / f"fig_language_mean_shifts{SUFFIX}.png"
    fig.savefig(out, dpi=170, bbox_inches="tight", pad_inches=0.15); plt.close(fig)
    print("wrote", out)
    for L, mu, lo, hi in rows:
        print(f"{L}: x {mu[0]:+.2f} [{lo[0]:+.2f}, {hi[0]:+.2f}]   y {mu[1]:+.2f} [{lo[1]:+.2f}, {hi[1]:+.2f}]")
    print("avg EN model position", en_all.round(2), " EN-speaking countries avg", en_ctry.round(2))


def main():
    setup()
    D, cc = data()
    fig_vectors(D, cc)
    fig_means(D, cc)


if __name__ == "__main__":
    main()
