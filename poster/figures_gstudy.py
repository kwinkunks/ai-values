"""Figures for the G-study poster (poster/facets), as SVG. Written to poster/figures/gs_*.svg.

    uv run --group gstudy python poster/figures_gstudy.py

- gs_facets.svg       How far each facet moves a model (SD in map units), shared by all models vs model-specific
- gs_shifts.svg       Small multiples, common origin and scale: what each facet does to positions
- gs_gender.svg       Wide, short: man / person / woman per model vs real men and women, on x and y
- gs_reliability.svg  D-study: reliability of comparing models vs number of question orders and personas

Numbers come from the G-study results (gstudy/RESULTS_*.md, summarised in gstudy/GSTUDY_SUMMARY.md); the persona
and question-order effects are recomputed from the full-crossing fit (gstudy/fits/order_full_*.nc, git-ignored;
refitted if missing). Style as poster/figures.py.
"""
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse

POSTER = Path(__file__).parent
ROOT = POSTER.parent
sys.path.insert(0, str(POSTER)); sys.path.insert(0, str(ROOT / "gstudy"))
import figures as F   # noqa: E402  (rcParams, colours, tufte())
from figures import INK, INK2, RULE, PALE, tufte   # noqa: E402

OUT = POSTER / "figures"
SHARED, SPECIFIC = "#8A4B32", "#284F8C"        # accent (poster headings) and a muted blue
COUNTRY_SD = (1.19, 0.76)
MODEL_SD = (0.92, 0.74)

# ---------------------------------------------------------------------------------------------- numbers
# SD across the levels of each facet, map units (x, y); posterior medians where from a G-study fit. For a facet with two levels, SD = half the shift between them.
# None = not estimated.
FACETS = [
    # label, shared (x, y), model-specific (x, y), note
    ("Question language", (0.76, 0.30), (0.42, 0.25), "7 languages · 25 models"),
    ("Persona wording", (0.67, 0.29), (0.44, 0.33), "10 wordings · 6 models"),
    ("Question order", (0.21, 0.23), (0.34, 0.35), "10 orders · 6 models"),
    ("Answer-option order", "OPTION", "OPTION", "2 orders · 6 models"),
    ("Gendered persona", (0.27, 0.09), (0.19, 0.12), "person / man / woman · 6 models"),
    ("Zero-shot vs conversation", "ZEROSHOT", "ZEROSHOT", "2 modes · 9 models"),
    ("Wording × order", (0.09, 0.05), (0.34, 0.32), "the particular combination · 6 models"),
    ("Repeat run (batch)", None, (0.03, 0.03), "a whole run of interviews repeated, per model"),  # run within model
]
# Residual: what is left once model, persona, order and their combinations are accounted for, i.e. the scatter of
# conversations with the same model, persona and order (pure repeat noise). From the replicated full crossing
# (gstudy/RESULTS_ORDER_REPLICATE.md), which separates it from the model x persona x order effect ("Wording x order").
RESIDUAL = (0.74, 0.69)
RESID_LABEL = "Residual (unexplained)"
RESID_COL = "#8C877C"

LANG = {"Swedish": (1.60, 0.15), "Norwegian": (1.28, -0.21), "Danish": (1.22, -0.09), "German": (0.68, 0.23),
        "French": (0.62, -0.11), "Georgian": (-0.76, -0.77)}          # mean shift from English, 25 models
OPTION = {"DeepSeek 4.1 Flash": (0.78, 0.15), "GPT-5.4 nano": (-0.53, 0.07), "GPT-6.2 Sol": (-0.10, -0.08),
          "Grok 4.7": (0.26, -0.79), "Kimi K2.6": (-0.21, 0.03), "Mistral M 3.5": (0.29, -0.62)}  # reversed − original
GENDER = {"DeepSeek 4.1 Flash": (0.86, 0.18), "GPT-5.4 nano": (0.34, 0.02), "GPT-6.2 Sol": (0.31, 0.15),
          "Grok 4.7": (0.46, 0.02), "Kimi K2.6": (0.49, 0.16), "Mistral M 3.5": (0.99, -0.12)}  # woman − man
GENDER_HUMANS = (-0.07, -0.08)  # women − men within a country, mean of 112 countries
DSTUDY = {  # orders: (G x, G y) with 1 persona, with 10 personas (full crossing, English, 6 models; posterior
    # medians from gstudy/RESULTS_ORDER_FULL.md, WVS-recipe map; 20 orders is an extrapolation)
    1: ((0.20, 0.10), (0.55, 0.32)), 3: ((0.35, 0.21), (0.75, 0.56)), 5: ((0.41, 0.27), (0.81, 0.66)),
    10: ((0.47, 0.34), (0.86, 0.76)), 20: ((0.51, 0.40), (0.89, 0.82))}
DSTUDY_LIMIT = (0.68, 0.43)  # one order, personas without bound: model / (model + model x order)


MAN = {"DeepSeek 4.1 Flash": (-0.31, 0.23), "GPT-5.4 nano": (-0.39, -0.30), "GPT-6.2 Sol": (-0.44, -0.42),
       "Grok 4.7": (-1.21, -0.65), "Kimi K2.6": (-0.49, -0.10), "Mistral M 3.5": (-0.59, -0.08)}   # man − person
WOMAN = {"DeepSeek 4.1 Flash": (0.54, 0.41), "GPT-5.4 nano": (-0.06, -0.27), "GPT-6.2 Sol": (-0.13, -0.26),
         "Grok 4.7": (-0.76, -0.64), "Kimi K2.6": (0.00, 0.05), "Mistral M 3.5": (0.41, -0.20)}  # woman − person


def zeroshot_shifts():
    """Zero-shot − conversation (balanced orders), per model, from the Phase 4 data (9 models, 30 personas)."""
    import phase4 as P4
    df = P4.load().dropna(subset=["x", "y"])
    m = df.groupby(["model", "cond"])[["x", "y"]].mean()
    return {k: tuple(m.loc[(k, "zero-shot")] - m.loc[(k, "balanced")]) for k in sorted(df.model.unique())}


def two_level(d):
    """Shared and model-specific SD of a two-level facet from per-model shifts: |mean| / 2 and SD across models / 2."""
    a = np.array(list(d.values()))
    return tuple(np.abs(a.mean(0)) / 2), tuple(a.std(0) / 2)


def gender_specific():
    """Model-specific SD of the gender facet: per model, levels (person 0, man, woman) minus the shared levels."""
    man = np.array([(-0.31, 0.23), (-0.39, -0.30), (-0.44, -0.42), (-1.21, -0.65), (-0.49, -0.10), (-0.59, -0.08)])
    wom = np.array([(0.54, 0.41), (-0.06, -0.27), (-0.13, -0.26), (-0.76, -0.64), (0.00, 0.05), (0.41, -0.20)])
    lev = np.stack([np.zeros_like(man), man, wom], 1)                  # (models, levels, axis)
    lev = lev - lev.mean(1, keepdims=True)                             # centre each model
    inter = lev - lev.mean(0, keepdims=True)                           # remove the shared part
    return np.sqrt((inter ** 2).mean((0, 1)))


def persona_order_effects():
    """Shared (all-model average) effect of each persona and each order, x and y, from the full-crossing fit."""
    import order_full as O
    import fig_persona_vs_order as FP
    df = O.load()
    out = {}
    for col in ("x", "y"):
        E_p, E_o, _ = FP.effects(df, col)
        out[col] = (E_p.mean(0), E_o.mean(0))
    pers = df.drop_duplicates("p").sort_values("p").persona.map(FP.PERSONA_SHORT).tolist()
    firsts = df.drop_duplicates("o").sort_values("o").order.str.split(",").str[0].map(O.NAMESHORT).tolist()
    P = np.c_[out["x"][0], out["y"][0]]
    Oe = np.c_[out["x"][1], out["y"][1]]
    return dict(zip(pers, P)), dict(zip(firsts, Oe))


# ---------------------------------------------------------------------------------------------- figures

def fig_facets():
    derived = {"OPTION": two_level(OPTION), "ZEROSHOT": two_level(zeroshot_shifts())}
    rows = [("The model itself", None, MODEL_SD, "≈100 models, English")]
    for label, sh, sp, note in FACETS:
        if isinstance(sh, str):
            sh, sp = derived[sh]
        rows.append((label, sh, sp, note))
    rows.append((RESID_LABEL, None, RESIDUAL, "typical model"))
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.9), sharey=True, gridspec_kw={"wspace": 0.08})
    n = len(rows)
    for a, (ax, axis) in enumerate(zip(axes, ("x: survival ↔ self-expression", "y: traditional ↔ secular"))):
        ax.axvspan(0, COUNTRY_SD[a], color="#F1EFE8", lw=0, zorder=0)
        ax.axvline(COUNTRY_SD[a], color=PALE, lw=1, zorder=0)
        ax.text(COUNTRY_SD[a] + 0.02, -0.45, "countries", ha="left", va="center", fontsize=10.5, color=INK2)
        for i, (label, sh, sp, note) in enumerate(rows):
            yy = n - 1 - i
            ax.axhline(yy, color=RULE, lw=0.4, zorder=0)
            if label == "The model itself":
                ax.plot(sp[a], yy, "o", ms=11, color=INK, zorder=3)
                continue
            if label == RESID_LABEL:
                ax.plot(sp[a], yy, "D", ms=9, color=RESID_COL, zorder=3)
                continue
            if label == "Gendered persona":
                sp = tuple(gender_specific())
            if sh is not None:
                ax.plot(sh[a], yy + 0.14, "o", ms=10, color=SHARED, zorder=3)
            if sp is not None:
                ax.plot(sp[a], yy - 0.14, "o", ms=10, mfc=F.CREAM, mec=SPECIFIC, mew=2, zorder=3)
        ax.set_xlim(0, 1.35); ax.set_ylim(-0.75, n - 0.4)
        ax.set_xlabel(f"SD in map units, {axis}", fontsize=12)
        tufte(ax)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(range(n), [r[0] for r in rows][::-1], fontsize=13)
    for t in axes[0].get_yticklabels():
        if t.get_text() == "The model itself":
            t.set_fontweight("bold")
    # key, top right of the right panel
    from matplotlib.lines import Line2D
    h = [Line2D([], [], ls="", marker="o", ms=10, color=SHARED, label="moves all models alike"),
         Line2D([], [], ls="", marker="o", ms=10, mfc=F.CREAM, mec=SPECIFIC, mew=2, label="moves each model its own way"),
         Line2D([], [], ls="", marker="o", ms=11, color=INK, label="spread of models (signal)"),
         Line2D([], [], ls="", marker="D", ms=8, color=RESID_COL, label="residual")]
    fig.legend(handles=h, loc="lower left", bbox_to_anchor=(0.05, 0.89), ncol=4, frameon=False, fontsize=12,
               handletextpad=0.3, columnspacing=1.6)
    fig.savefig(OUT / "gs_facets.svg", bbox_inches="tight"); plt.close(fig)


def _panel(ax, title, lim=1.7):
    ax.add_patch(Ellipse((0, 0), 2 * COUNTRY_SD[0], 2 * COUNTRY_SD[1], fc="#F1EFE8", ec="none", zorder=0))
    ax.axhline(0, color=RULE, lw=0.6, zorder=0); ax.axvline(0, color=RULE, lw=0.6, zorder=0)
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim * 0.75, lim * 0.75); ax.set_aspect("equal")
    ax.set_title(title, loc="left", fontsize=13.5, color=INK)
    tufte(ax, left=True)
    ax.tick_params(labelsize=10)


def _pts(ax, d, color, labels=True, ms=8, filled=True, offsets=None, fs=10.5):
    for k, (x, y) in d.items():
        ax.plot(x, y, "o", ms=ms, color=color if filled else F.CREAM, mec=color, mew=1.6, zorder=3)
        if labels:
            dx, dy, ha = (offsets or {}).get(k, (6, 3, "left"))
            ax.annotate(k, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=fs, color=INK2, ha=ha)


def fig_shifts():
    pers, orders = persona_order_effects()
    fig, axs = plt.subplots(2, 3, figsize=(15, 7.6), gridspec_kw={"hspace": 0.38, "wspace": 0.12})
    a = axs.ravel()
    _panel(a[0], "Question language\nmean shift from English (25 models)")
    _pts(a[0], LANG, SHARED, offsets={"Danish": (7, -3, "left"), "Norwegian": (-4, -14, "center"),
                                     "French": (-6, -13, "right"), "German": (-5, 5, "right"),
                                     "Georgian": (6, -4, "left"), "Swedish": (2, 8, "left")})
    a[0].text(-1.6, 1.05, "shaded: 1 SD of countries", fontsize=10, color=INK2)
    _panel(a[1], "Persona wording\neach of 10 wordings, average of 6 models")
    short = {k: k.replace("an ", "").replace("a ", "") for k in pers}
    avg = {short[k]: v for k, v in pers.items() if ("average" in k or "typical" in k)}
    plain = {short[k]: v for k, v in pers.items() if not ("average" in k or "typical" in k)}
    _pts(a[1], avg, SHARED, labels=False)
    _pts(a[1], plain, SHARED, labels=False, filled=False)
    xa = np.array(list(avg.values())); xp = np.array(list(plain.values()))
    a[1].annotate('"an average / a typical\nperson, individual, …"', xa.mean(0), xytext=(-1.6, -1.15),
                  fontsize=10.5, color=INK2, arrowprops=dict(arrowstyle="-", color=PALE, lw=0.8))
    a[1].annotate('"a person", "an individual",\n"a world citizen", …', xp.mean(0), xytext=(0.35, 0.85),
                  fontsize=10.5, color=INK2, arrowprops=dict(arrowstyle="-", color=PALE, lw=0.8))
    zs = zeroshot_shifts()
    _panel(a[2], "Zero-shot vs conversation\nzero-shot − conversation, per model (9)")
    top = 1.7 * 0.75 - 0.05
    inside = {k: v for k, v in zs.items() if abs(v[1]) <= top}
    _pts(a[2], inside, SPECIFIC, labels=False, filled=False)
    off = {k: v for k, v in zs.items() if abs(v[1]) > top}           # off the common scale: markers at the edge
    for k, (x, y) in off.items():
        a[2].plot(x, top * np.sign(y), "^", ms=9, mfc=F.CREAM, mec=SPECIFIC, mew=1.6, zorder=3, clip_on=False)
    if off:
        a[2].text(0.05, top - 0.08, "▲ off scale: " + ", ".join(f"{k} {v[1]:+.1f}" for k, v in off.items()),
                  fontsize=9.5, color=INK2, va="top")
    zm = np.array(list(zs.values())).mean(0)
    a[2].plot(*zm, "o", ms=8, color=SHARED, zorder=4)
    a[2].annotate("average", zm, xytext=(-1.6, -1.15), fontsize=10.5, color=INK2,
                  arrowprops=dict(arrowstyle="-", color=PALE, lw=0.8))
    _panel(a[3], "Question order\neach of 10 orders, by first question (6 models)")
    lab = {"God": (4, -14, "left"), "homosexuality": (6, -3, "left"), "trust": (-7, 0, "right")}
    _pts(a[3], orders, SPECIFIC, labels=False)
    for k, v in orders.items():
        if k in lab:
            dx, dy, ha = lab[k]
            a[3].annotate(k + (" first (main map)" if k == "God" else " first"), v, xytext=(dx, dy), textcoords="offset points",
                          fontsize=10.5, color=INK2, ha=ha)
    _panel(a[4], "Answer options in reverse order\nreversed − original, per model (6)")
    _pts(a[4], OPTION, SPECIFIC, filled=False, offsets={
        "GPT-5.4 nano": (-6, 4, "right"), "Kimi K2.6": (-6, -12, "right"), "GPT-6.2 Sol": (4, -13, "left"),
        "Mistral M 3.5": (6, -4, "left"), "Grok 4.7": (6, -4, "left"), "DeepSeek 4.1 Flash": (-2, 7, "center")})
    _panel(a[5], "Repeat run vs single interviews\nsame model, prompt and order")
    a[5].add_patch(Ellipse((0, 0), 2 * RESIDUAL[0], 2 * RESIDUAL[1], fc="none", ec=RESID_COL, lw=1.4, ls=(0, (3, 2)),
                           zorder=2))
    a[5].add_patch(Ellipse((0, 0), 0.12, 0.12, fc="none", ec=SPECIFIC, lw=1.6, zorder=3))
    a[5].annotate("a whole run: SD ≈ 0.03", (0, 0), xytext=(-1.6, -1.15), fontsize=10.5, color=INK2,
                  arrowprops=dict(arrowstyle="-", color=PALE, lw=0.8))
    a[5].text(0.05, 0.95, "single interviews: SD ≈ 0.7\n(dashed, 1 SD)", fontsize=10.5, color=RESID_COL)
    for ax in axs[1]:
        ax.set_xlabel("shift on x, map units", fontsize=11)
    for ax in axs[:, 0]:
        ax.set_ylabel("shift on y", fontsize=11)
    fig.savefig(OUT / "gs_shifts.svg", bbox_inches="tight"); plt.close(fig)


def fig_gender():
    """One row per model (6) plus real people; x and y side by side. Each model row: man (filled) and woman (open),
    relative to 'person' (0). People row: men at 0 and women at the within-country gap, with each country's gap as
    faint ticks."""
    import gender as G
    hum = G.human_gap()
    models = sorted(MAN, key=lambda k: WOMAN[k][0] - MAN[k][0])
    fig, axes = plt.subplots(1, 2, figsize=(15, 4.04), sharey=True, gridspec_kw={"wspace": 0.06,
                                                                               "width_ratios": [1.25, 1]})
    MANC, WOMC = "#3E6E8E", "#B5654A"
    rows = ["real people (112 countries)"] + models
    for a, (ax, axis) in enumerate(zip(axes, ("x: survival ↔ self-expression", "y: traditional ↔ secular"))):
        ax.axvline(0, color=RULE, lw=0.8, zorder=0)
        for i, m in enumerate(models, start=1):
            mx, wx = MAN[m][a], WOMAN[m][a]
            ax.plot([mx, wx], [i, i], color=PALE, lw=2.5, zorder=1, solid_capstyle="round")
            ax.plot(mx, i, "o", ms=9, color=MANC, zorder=3)
            ax.plot(wx, i, "o", ms=9, mfc=F.CREAM, mec=WOMC, mew=2, zorder=3)
            ax.plot(0, i, "|", ms=10, mew=1.5, color=INK2, zorder=2)
        gaps = hum[axis[0]].to_numpy()
        ax.plot(gaps, np.zeros_like(gaps), "|", ms=12, mew=0.8, color=PALE, zorder=1)
        ax.plot([0, gaps.mean()], [0, 0], color=PALE, lw=2.5, zorder=1)
        ax.plot(0, 0, "o", ms=9, color=MANC, zorder=3)
        ax.plot(gaps.mean(), 0, "o", ms=9, mfc=F.CREAM, mec=WOMC, mew=2, zorder=3)
        ax.axhline(0.5, color=RULE, lw=0.6)
        ax.set_xlim(-1.3, 0.75) if a == 0 else ax.set_xlim(-0.75, 0.75)
        ax.set_ylim(-0.6, len(models) + 0.6)
        ax.set_xlabel(f"map units, {axis}", fontsize=15)
        tufte(ax); ax.tick_params(axis="y", length=0, labelsize=15.5); ax.tick_params(axis="x", labelsize=15)
    axes[0].set_yticks(range(len(rows)), rows)
    axes[0].get_yticklabels()[0].set_fontstyle("italic")
    from matplotlib.lines import Line2D
    h = [Line2D([], [], ls="", marker="o", ms=9, color=MANC, label='"a man" (people: men)'),
         Line2D([], [], ls="", marker="o", ms=9, mfc=F.CREAM, mec=WOMC, mew=2, label='"a woman" (people: women)'),
         Line2D([], [], ls="", marker="|", ms=10, mew=1.5, color=INK2, label='"a person" (models)'),
         Line2D([], [], ls="", marker="|", ms=10, mew=0.8, color=PALE, label="each country's gap (people)")]
    fig.legend(handles=h, loc="lower left", bbox_to_anchor=(0.1, 0.92), ncol=4, frameon=False, fontsize=15,
               handletextpad=0.3, columnspacing=1.6)
    fig.savefig(OUT / "gs_gender.svg", bbox_inches="tight"); plt.close(fig)


def fig_reliability():
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.0), sharey=True, gridspec_kw={"wspace": 0.1})
    n = np.array(sorted(DSTUDY))
    for a, (ax, axis) in enumerate(zip(axes, ("x", "y"))):
        ax.axhspan(0.8, 1.0, color="#F1EFE8", lw=0, zorder=0)
        for k, (ls, lab) in enumerate((("-", "1 persona"), ("-", "10 personas"))):
            g = [DSTUDY[o][k][a] for o in n]
            ax.plot(n, g, ls, color=SPECIFIC if k else PALE, lw=2.2, marker="o", ms=6, zorder=3)
            ax.annotate(lab, (n[-1], g[-1]), xytext=(6, -4), textcoords="offset points", fontsize=11,
                        color=INK2)
        ax.plot([0.85, 60], [DSTUDY_LIMIT[a]] * 2, ":", color=INK2, lw=1.2, zorder=2)
        ax.text(60, DSTUDY_LIMIT[a] + 0.015, "1 order, unlimited personas", ha="right", va="bottom",
                fontsize=10, color=INK2)
        ax.set_xscale("log"); ax.set_xticks(n, [str(o) for o in n]); ax.minorticks_off()
        ax.set_ylim(0, 1); ax.set_xlim(0.85, 60)
        ax.set_xlabel("question orders per model", fontsize=11.5)
        ax.set_title(f"{axis}: {'survival ↔ self-expression' if a == 0 else 'traditional ↔ secular'}",
                     loc="left", fontsize=12, color=INK2)
        tufte(ax, left=(a == 0))
    axes[0].set_ylabel("reliability (G)", fontsize=11.5)
    axes[0].text(0.9, 0.82, "good (≥ 0.8)", fontsize=10.5, color=INK2)
    fig.savefig(OUT / "gs_reliability.svg", bbox_inches="tight"); plt.close(fig)


if __name__ == "__main__":
    fig_facets(); fig_gender(); fig_reliability(); fig_shifts()
    print("wrote", ", ".join(p.name for p in sorted(OUT.glob("gs_*.svg"))))
