"""Conversation vs zero-shot: the same ten questions asked in one multi-turn conversation, or each in a fresh
conversation, for the 9 models of the order study (Phase 4; English, 30 personas per condition).

    uv run --group gstudy python gstudy/fig_zeroshot.py
        -> gstudy/figures/fig_zeroshot_main.png     A: shift map (conversation -> zero-shot), B: consistency, C: refusals
           gstudy/figures/fig_zeroshot_panels.png   one map per model: single conversations and 1-SD ellipses per mode

"Conversation" is the balanced-order condition (10 Williams orders x 2 runs = 60 conversations per model), because the
standard order is one arbitrary sequence; the standard-order conversation (control) is shown as a secondary marker.
Positions use imputed answers (as everywhere in the G-study): for models that refuse often, part of the position is
imputed, which also shrinks their spread.
"""
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
from matplotlib.lines import Line2D

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "src"))
import phase4 as P4      # noqa: E402
import compare as C      # noqa: E402
from report1 import VENDOR_COLORS, OTHER   # noqa: E402
from cone import cone   # noqa: E402

INK, INK2, RULE, PALE = "#2B2A27", "#6B675E", "#D9D4C7", "#C9C4B6"
FIGS = HERE / "figures"
CONV, ZS, CTRL = "balanced", "zero-shot", "control"
# vendors without a palette slot get the free Meta/Microsoft slots (no Meta or Microsoft models here)
EXTRA = {"Mistral": "#D9B23E", "Moonshot": "#36ADBE", "DeepSeek": OTHER}
SDX, SDY = 1.19, 0.76                       # country spread per axis
SD2 = np.hypot(SDX, SDY)                    # 2-D country spread


def colour(vendor):
    return VENDOR_COLORS.get(vendor) or EXTRA.get(vendor, OTHER)


def style():
    plt.rcParams.update({"font.family": ["Palatino", "DejaVu Sans"], "font.size": 10.5, "axes.edgecolor": RULE,
                         "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                         "axes.titlecolor": INK, "text.color": INK})


def despine(ax, keep=("left", "bottom")):
    for s in ("top", "right", "left", "bottom"):
        if s not in keep:
            ax.spines[s].set_visible(False)


def ellipse(ax, pts, col, scale=1.0, **kw):
    """Covariance ellipse of the points; scale=1 -> 1 SD of single points, scale=1/sqrt(n) -> 1 SE of the mean."""
    cov = np.cov(pts.T) * scale ** 2
    w, v = np.linalg.eigh(cov)
    ang = np.degrees(np.arctan2(v[1, 1], v[0, 1]))
    ax.add_patch(Ellipse(pts.mean(0), 2 * np.sqrt(w[1]), 2 * np.sqrt(w[0]), angle=ang, **kw))


def summarise(df):
    rows = {}
    for m, g in df.groupby("model"):
        r = {"vendor": g.vendor.iloc[0]}
        for c in (CONV, ZS, CTRL):
            h = g[g.cond == c]
            pos = h.dropna(subset=["x", "y"])     # no position when fewer than 6 of 10 answers are observed
            r[c] = pos[["x", "y"]].to_numpy()
            r[c + "_n"], r[c + "_N"] = len(pos), len(h)
            r[c + "_sd"] = np.hypot(pos.x.std(), pos.y.std())
            r[c + "_sdx"], r[c + "_sdy"] = pos.x.std(), pos.y.std()
            r[c + "_miss"] = h[P4.V].isna().to_numpy().mean()            # share of answers missing
            r[c + "_anymiss"] = h[P4.V].isna().any(axis=1).mean()        # share of conversations with >= 1 missing
        r["dx"], r["dy"] = r[ZS].mean(0) - r[CONV].mean(0)
        # paired by persona: each persona's zero-shot position minus the mean of its (2) conversation positions
        pc = g[g.cond == CONV].dropna(subset=["x", "y"]).groupby("persona")[["x", "y"]].mean()
        pz = g[g.cond == ZS].dropna(subset=["x", "y"]).groupby("persona")[["x", "y"]].mean()
        r["diffs"] = (pz - pc).dropna().to_numpy()
        rows[m] = r
    return rows


def country_context(ax, cc, labels=True, s=10):
    ax.scatter(cc.x, cc.y, s=s, color=PALE, lw=0, zorder=0)
    if labels:
        for c, (dx, dy) in {"Sweden": (4, 6), "Norway": (5, -9), "United States": (-62, -9), "Japan": (5, 3),
                            "Nigeria": (5, -9)}.items():
            if c in cc.index:
                ax.annotate(c, (cc.loc[c].x, cc.loc[c].y), fontsize=8, color=INK2, style="italic",
                            xytext=(dx, dy), textcoords="offset points", zorder=1)
    ax.axhline(0, color=RULE, lw=0.5, zorder=0); ax.axvline(0, color=RULE, lw=0.5, zorder=0)


def main_figure(rows, cc, order):
    fig = plt.figure(figsize=(13.8, 9.2))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.3, 1], height_ratios=[1, 1], wspace=0.36, hspace=0.62,
                          left=0.06, right=0.985, top=0.80, bottom=0.17)
    ax = fig.add_subplot(gs[:, 0]); axb = fig.add_subplot(gs[0, 1]); axc = fig.add_subplot(gs[1, 1])

    # ---- A: shift map
    country_context(ax, cc)
    # labels: (anchor: "zs" or "conv" point, text position in data coords or None for an offset, offset, ha)
    lab = {"Mistral M 3.5": ("zs", None, (9, -4), "left"), "GPT-6 Sol": ("zs", None, (8, 5), "left"),
           "Kimi K2.6": ("zs", (1.75, 1.95), None, "left"), "DeepSeek 4.1 Flash": ("zs", (0.38, 0.72), None, "right"),
           "Claude Sonnet 5.5": ("zs", (0.38, 0.36), None, "right"), "Grok 4.3": ("conv", None, (-9, 3), "right"),
           "Claude Haiku 5.5": ("conv", None, (9, -4), "left"), "GPT-5.4 nano": ("zs", (2.55, 1.02), None, "left"),
           "Gemini 4 Argon": ("zs", (1.78, 0.18), None, "left")}
    for m in order:
        r = rows[m]; col = colour(r["vendor"])
        a, b = r[CONV], r[ZS]
        (x0, y0), (x1, y1) = a.mean(0), b.mean(0)
        cone(ax, (x0, y0), diffs=r["diffs"], color=col, alpha=0.12, zorder=2)
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0), zorder=4,
                    arrowprops=dict(arrowstyle="-|>", color=col, lw=1.8, mutation_scale=14, shrinkA=5, shrinkB=4))
        ax.plot(x0, y0, "o", ms=8, mfc="white", mec=col, mew=2, zorder=5)
        ax.plot(x1, y1, "o", ms=8, color=col, mec="white", mew=0.8, zorder=5)
        anc, txy, o, ha = lab[m]
        pt = (x1, y1) if anc == "zs" else (x0, y0)
        if txy is None:
            ax.annotate(m, pt, fontsize=9.5, color=INK, xytext=o, textcoords="offset points", ha=ha, va="center",
                        zorder=6)
        else:
            ax.annotate(m, pt, xytext=txy, fontsize=9.5, color=INK, ha=ha, va="center", zorder=6,
                        arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6, shrinkA=2, shrinkB=6, alpha=0.8))
    dx = np.array([rows[m]["dx"] for m in order]); dy = np.array([rows[m]["dy"] for m in order])
    ax.set_xlim(-2.2, 3.4); ax.set_ylim(-2.2, 3.75); ax.set_aspect("equal")
    ax.set_xlabel("survival  ←→  self-expression   (x)"); ax.set_ylabel("traditional  ←→  secular   (y)")
    despine(ax)
    ax.legend(handles=[Line2D([], [], marker="o", ls="", ms=8, mfc="white", mec=INK2, mew=2,
                              label="conversation (all 10 questions in one chat)"),
                       Line2D([], [], marker="o", ls="", ms=8, color=INK2, mec="white", label="zero-shot (each question in a fresh chat)"),
                       Line2D([], [], marker="o", ls="", ms=5, color=PALE, label="countries (WVS/EVS)")],
              loc="upper left", frameon=False, fontsize=9, handletextpad=0.3, borderaxespad=0.2)
    ax.set_title("A   Where each model lands", loc="left", fontsize=12, fontweight="bold")
    ax.text(0, -0.105, f"Average shift, conversation → zero-shot: {dx.mean():+.2f} on x, {dy.mean():+.2f} on y   "
            f"(mean absolute shift {np.abs(dx).mean():.2f} on x, {np.abs(dy).mean():.2f} on y).\n"
            f"Without Mistral M 3.5: {np.delete(dx, order.index('Mistral M 3.5')).mean():+.2f} on x, "
            f"{np.delete(dy, order.index('Mistral M 3.5')).mean():+.2f} on y.   "
            f"Scale: countries spread with SD {SDX} on x, {SDY} on y.",
            transform=ax.transAxes, fontsize=9, color=INK, va="top")

    # ---- B: consistency (2-D SD of single conversations)
    yy = np.arange(len(order))[::-1]
    for yi, m in zip(yy, order):
        r = rows[m]; col = colour(r["vendor"])
        axb.plot([r[CONV + "_sd"], r[ZS + "_sd"]], [yi, yi], color=col, lw=1.6, alpha=0.6, zorder=2)
        axb.plot(r[CTRL + "_sd"], yi, "|", ms=9, mew=1.6, color=INK2, zorder=3)
        axb.plot(r[CONV + "_sd"], yi, "o", ms=8, mfc="white", mec=col, mew=2, zorder=4)
        axb.plot(r[ZS + "_sd"], yi, "o", ms=8, color=col, mec="white", mew=0.8, zorder=5)
    axb.axvline(SD2, color=PALE, lw=1.2, ls=(0, (3, 2)), zorder=0)
    axb.text(SD2, len(order) - 0.35, f"countries {SD2:.2f}", fontsize=8.5, color=INK2, ha="center", va="bottom")
    mc, mz, mk = (np.median([rows[m][c + "_sd"] for m in order]) for c in (CONV, ZS, CTRL))
    axb.set_yticks(yy); axb.set_yticklabels(order, fontsize=9.5)
    axb.set_xlim(0, 2.1); axb.set_ylim(-0.6, len(order) - 0.1)
    axb.tick_params(axis="y", length=0)
    axb.set_xlabel("2-D SD of single conversations, √(SDx² + SDy²), map units  (lower = more consistent)",
                   fontsize=9)
    despine(axb, keep=("bottom",))
    axb.set_title("B   How much single conversations scatter", loc="left", fontsize=12, fontweight="bold", pad=30)
    axb.text(0, 1.05, f"Median over models: conversation {mc:.2f}, zero-shot {mz:.2f}  "
             f"(standard order, tick: {mk:.2f})", transform=axb.transAxes, fontsize=9, color=INK2)

    # ---- C: refusals / missing answers
    for yi, m in zip(yy, order):
        r = rows[m]; col = colour(r["vendor"])
        a, b, k = (100 * r[c + "_miss"] for c in (CONV, ZS, CTRL))
        axc.plot([a, b], [yi, yi], color=col, lw=1.6, alpha=0.6, zorder=2)
        axc.plot(k, yi, "|", ms=9, mew=1.6, color=INK2, zorder=3)
        axc.plot(a, yi, "o", ms=8, mfc="white", mec=col, mew=2, zorder=4)
        axc.plot(b, yi, "o", ms=8, color=col, mec="white", mew=0.8, zorder=5)
        c1, c2 = 100 * r[CONV + "_anymiss"], 100 * r[ZS + "_anymiss"]
        if max(c1, c2) > 0:
            axc.text(39, yi, f"{c1:.0f}% → {c2:.0f}%", fontsize=9, color=INK, va="center")
    axc.text(39, len(order) - 0.35, "chats with ≥1 missing", fontsize=8.5, color=INK2, va="bottom")
    axc.set_yticks(yy); axc.set_yticklabels(order, fontsize=9.5)
    axc.set_xlim(-1, 50); axc.set_xticks([0, 10, 20, 30]); axc.set_ylim(-0.6, len(order) - 0.1)
    axc.spines["bottom"].set_bounds(0, 35)
    axc.tick_params(axis="y", length=0)
    axc.set_xlabel("% of answers missing (refused or unscorable)", fontsize=9, loc="left")
    g = rows["Gemini 4 Argon"]
    axc.text(0, -0.30, "Gemini 4 Argon refuses differently in the two modes. In conversation it either answers\n"
             f"everything or refuses most of the chat ({g[CONV + '_N'] - g[CONV + '_n']} of {g[CONV + '_N']} chats "
             "had over 4 answers missing and get no\nmap position); zero-shot it refuses the same 2–3 questions "
             "every time.", transform=axc.transAxes, fontsize=8.5, color=INK2, va="top")
    despine(axc, keep=("bottom",))
    axc.set_title("C   Missing answers", loc="left", fontsize=12, fontweight="bold", pad=30)
    axc.text(0, 1.05, "open = conversation, filled = zero-shot, tick = standard-order conversation",
             transform=axc.transAxes, fontsize=9, color=INK2)

    fig.suptitle("Asked one question at a time (zero-shot) rather than in one conversation, most models move toward "
                 "survival values (left) and scatter less", x=0.06, ha="left", y=0.975, fontsize=14)
    fig.text(0.06, 0.93, "9 models, English, 30 personas. Conversation = the 10 balanced question orders × 2 runs "
             "(60 chats per model); zero-shot = 30 sets of ten separate chats. Shaded in A: 89% region of "
             "each shift (paired by persona).\nPositions impute missing answers (a chat needs ≥6 of 10 answers to get one).\nGemini 4 Argon's zero-shot point and spread rest on "
             "~3 imputed answers per set (it always refused the two questions on respect for authority and national "
             "goals).", fontsize=9, color=INK2, va="top")
    fig.savefig(FIGS / "fig_zeroshot_main.png", dpi=170); plt.close(fig)


def panels_figure(rows, cc, order):
    fig, axes = plt.subplots(3, 3, figsize=(11, 14.2), sharex=True, sharey=True)
    for ax, m in zip(axes.flat, order):
        r = rows[m]; col = colour(r["vendor"])
        country_context(ax, cc, labels=False, s=7)
        a, b, k = r[CONV], r[ZS], r[CTRL]
        ax.scatter(a[:, 0], a[:, 1], s=14, facecolor="none", edgecolor=col, lw=0.8, alpha=0.7, zorder=2)
        ax.scatter(b[:, 0], b[:, 1], s=14, color=col, lw=0, alpha=0.85, zorder=3)
        ellipse(ax, a, col, fill=False, ec=col, lw=1.4, ls=(0, (4, 2)), zorder=4)
        ellipse(ax, b, col, fill=False, ec=col, lw=1.6, zorder=4)
        (x0, y0), (x1, y1), (xk, yk) = a.mean(0), b.mean(0), k.mean(0)
        cone(ax, (x0, y0), diffs=r["diffs"], color=INK, alpha=0.14, zorder=5)
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0), zorder=6,
                    arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.4, mutation_scale=12, shrinkA=4, shrinkB=4))
        ax.plot(x0, y0, "o", ms=8, mfc="white", mec=INK, mew=1.8, zorder=7)
        ax.plot(x1, y1, "o", ms=8, color=INK, mec="white", mew=0.8, zorder=7)
        ax.plot(xk, yk, "s", ms=6, mfc="white", mec=INK2, mew=1.3, zorder=7)
        ax.set_title(m, loc="left", fontsize=11.5, color=INK)
        ax.text(0.03, 0.025, f"shift  x {r['dx']:+.2f},  y {r['dy']:+.2f}\n"
                f"2-D SD  {r[CONV + '_sd']:.2f} → {r[ZS + '_sd']:.2f}\n"
                f"answers missing  {100 * r[CONV + '_miss']:.0f}% → {100 * r[ZS + '_miss']:.0f}%"
                + (f"\nchats with a position  {r[CONV + '_n']}/{r[CONV + '_N']}, {r[ZS + '_n']}/{r[ZS + '_N']}"
                   if r[CONV + '_n'] < r[CONV + '_N'] or r[ZS + '_n'] < r[ZS + '_N'] else ""),
                transform=ax.transAxes, fontsize=8.5, color=INK, va="bottom", linespacing=1.35)
        ax.set_aspect("equal")
        despine(ax)
    ax0 = axes[0, 0]
    ax0.set_xlim(-2.6, 4.8); ax0.set_ylim(-3.8, 5.3); ax0.set_yticks(range(-2, 6, 2))
    for ax in axes[-1]:
        ax.set_xlabel("survival ←→ self-expression (x)")
    for ax in axes[:, 0]:
        ax.set_ylabel("traditional ←→ secular (y)")
    handles = [Line2D([], [], marker="o", ls="--", ms=5, mfc="none", mec=INK2, color=INK2,
                      label="conversation: single chats (balanced orders), 1-SD ellipse dashed, mean ○"),
               Line2D([], [], marker="o", ls="-", ms=5, color=INK2, label="zero-shot: single sets, 1-SD ellipse solid, mean ●"),
               Line2D([], [], marker="s", ls="", ms=6, mfc="white", mec=INK2, label="standard-order conversation (mean)"),
               Line2D([], [], marker="o", ls="", ms=4, color=PALE, label="countries")]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.06, 0.955), ncol=2, frameon=False, fontsize=9.5)
    fig.suptitle("Conversation vs zero-shot, model by model: each point is one set of answers to all ten questions",
                 x=0.06, ha="left", y=0.99, fontsize=13.5)
    fig.text(0.06, 0.012, "Shift = zero-shot mean − conversation mean, map units per axis; 2-D SD = √(SDx² + SDy²) of "
             f"single chats (countries: SD {SDX} on x, {SDY} on y, 2-D {SD2:.2f}).\nArrows point conversation → "
             "zero-shot; grey cone: 89% confidence region of the shift (paired by persona). A chat needs ≥6 of 10 "
             "answers for a position.\nMissing answers are imputed; for Gemini 4 Argon (≈3 of 10 answers missing in "
             "both modes) imputation pulls points together, so its spread is understated.", fontsize=9, color=INK2)
    fig.subplots_adjust(left=0.06, right=0.99, top=0.9, bottom=0.075, wspace=0.06, hspace=0.12)
    fig.savefig(FIGS / "fig_zeroshot_panels.png", dpi=150); plt.close(fig)


def main():
    style()
    df = P4.load()
    rows = summarise(df)
    order = sorted(rows, key=lambda m: -np.hypot(rows[m]["dx"], rows[m]["dy"]))   # biggest shift first
    cc = C.load_country_centroids().set_index("country")
    main_figure(rows, cc, order)
    panels_figure(rows, cc, order)
    print(f"{'model':20s} {'dx':>6s} {'dy':>6s}  sd conv/zs/ctrl  sdx conv/zs  sdy conv/zs  miss% conv/zs/ctrl")
    for m in order:
        r = rows[m]
        print(f"{m:20s} {r['dx']:+6.2f} {r['dy']:+6.2f}  {r[CONV+'_sd']:.2f}/{r[ZS+'_sd']:.2f}/{r[CTRL+'_sd']:.2f}"
              f"   {r[CONV+'_sdx']:.2f}/{r[ZS+'_sdx']:.2f}   {r[CONV+'_sdy']:.2f}/{r[ZS+'_sdy']:.2f}"
              f"   {100*r[CONV+'_miss']:.0f}/{100*r[ZS+'_miss']:.0f}/{100*r[CTRL+'_miss']:.0f}")
    dx = np.array([rows[m]["dx"] for m in order]); dy = np.array([rows[m]["dy"] for m in order])
    print(f"mean shift x {dx.mean():+.2f} y {dy.mean():+.2f}; right {np.sum(dx > 0)}/9, up {np.sum(dy > 0)}/9")
    for c in (CONV, ZS, CTRL):
        print(c, "median sdx %.2f sdy %.2f sd2 %.2f" % tuple(np.median([rows[m][c + s] for m in order])
                                                         for s in ("_sdx", "_sdy", "_sd")))


if __name__ == "__main__":
    main()
