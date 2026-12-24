"""Map of the balanced survey: each model's mean over the 30-persona D-study design, with a 1-SE ellipse.

    uv run --group gstudy python gstudy/fig_balanced_map.py   -> gstudy/figures/fig_balanced_map.png
"""
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Ellipse

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "src"))
import compare as C   # noqa: E402
import balanced as B   # noqa: E402
from fig_zeroshot import style, country_context, INK2, RULE   # noqa: E402
from report1 import VENDOR_COLORS, OTHER   # noqa: E402

IMPUTED = 0.10          # open marker if more than this share of answers is unscored (position partly imputed)
# label positions in data coordinates (with a leader line) for the crowded middle; default: right of the point
POS = {"MAI Thinking 1": (0.85, 1.18, "right"), "Mistral L 3": (1.10, 1.62, "right"),
       "Muse Spark Open": (1.45, 1.82, "center"), "Muse Wonder 1.0": (1.92, 1.88, "center"),
       "Kimi K2.6": (2.18, 1.76, "center"), "Qwen 4 Max": (2.45, 1.62, "left"),
       "Mistral M 3.5.2": (2.45, 1.36, "left"), "Grok 4.7": (2.45, 1.23, "left"),
       "DeepSeek 4.1 Flash": (1.60, 1.12, "right"), "Muse Spark 1.3": (1.20, 0.78, "right"),
       "Claude Sonnet 5.5": (1.45, 0.78, "left"), "Claude Opus 5.5": (1.05, 0.40, "right"),
       "Gemini 4 Argon": (1.78, 0.49, "center"), "Amazon Ergo 1.0": (2.25, 0.62, "left"),
       "Gemini 4 Hydrogen": (2.25, 0.51, "left"), "Gemini 4 Carbon": (2.25, 0.40, "left"),
       "GLM 5.3": (2.48, 0.76, "right"), "Mistral L 4": (2.80, 0.74, "left"),
       "GPT-6 Luna": (2.70, 1.80, "right"), "GPT-6.1 Terra": (3.20, 1.64, "left"),
       "GPT-6.2 Sol": (3.10, 0.88, "left"), "GPT-6.3 Astra": (3.26, 1.12, "left")}


def universe_scores(df):
    """Posterior draws of each model's universe score per axis: mu + a[m] + b_rev/2 + the mean of the model's two
    option-order effects (answer-option order is a fixed facet: the universe is both presentations, weighted equally),
    plus a shared term for the finite sample of orders and personas.

    The shared term is added after the fit, not estimated in it. The fit's order and persona effects sum to zero over
    the 10 orders and 30 personas asked, so mu is the average over this sample. The average over all orders and
    personas differs from it by an amount with variance s_order^2/10 + s_persona^2/30 (the absolute-error terms of
    Phi). Every model got the same orders and personas, so that amount is the same for all models: one normal draw
    per posterior draw, added to every model. It widens each model's interval but not the differences between models.

    Axes are fitted separately, so the joint posterior has no x-y correlation. An ellipse with radii of one marginal
    posterior SD per axis is not a 68% joint region; for an uncorrelated bivariate normal it holds about 39%."""
    from order_full import fit_cached
    models = sorted(df.model.unique())
    k = len(models)
    out = {}
    rng = np.random.default_rng(1)
    for col in ("x", "y"):
        tr, _ = fit_cached(B.fit_tag(df), col, lambda: B.fit(df, col), df)
        f = lambda v: tr.posterior[v].stack(s=("chain", "draw")).values
        a = f("z_model") * f("s_model") / np.sqrt((k - 1) / k)               # (models, draws)
        shared = rng.standard_normal(a.shape[1]) * np.sqrt(f("s_order") ** 2 / B.N_O + f("s_persona") ** 2 / B.N_P)
        z_mr = f("z_mr") * f("s_mr")                                          # (model x option cells, draws)
        mr = np.stack([z_mr[np.unique(df.mr[df.model == m])].mean(axis=0) for m in models])
        out[col] = f("mu") + f("b_rev") / 2 + shared + a + mr
    return {m: np.column_stack([out["x"][i], out["y"][i]]) for i, m in enumerate(models)}


def colour(vendor):
    return VENDOR_COLORS.get(vendor, OTHER)


def main():
    df, dropped = B.load(manifest=B.REPORT_MANIFEST)
    cc = C.load_country_centroids()
    style()
    fig, ax = plt.subplots(figsize=(10, 7.2))
    country_context(ax, cc)
    U = universe_scores(df)
    for m, g in df.groupby("model"):
        col = colour(g.vendor.iloc[0])
        mu = np.median(U[m], axis=0)
        ax.add_patch(Ellipse(mu, 2 * U[m][:, 0].std(), 2 * U[m][:, 1].std(), facecolor=col, alpha=0.12, lw=0,
                             zorder=2))
        miss = g[C.VARIABLES].isna().to_numpy().mean()
        open_ = miss > IMPUTED
        ax.plot(*mu, "o", ms=8, mfc="white" if open_ else col, mec=col if open_ else "white", mew=1.6 if open_ else 1.2,
                zorder=4)
        if m in POS:
            tx, ty, ha = POS[m]
            ax.annotate(m, mu, xytext=(tx, ty), fontsize=8.5, color=INK2, ha=ha, va="center", zorder=5,
                        arrowprops=dict(arrowstyle="-", color=RULE, lw=0.7, shrinkA=0, shrinkB=5))
        else:
            ax.annotate(m, mu, xytext=(7, -3), textcoords="offset points", fontsize=8.5, color=INK2, zorder=5)
    ax.set_xlabel("survival  ↔  self-expression"); ax.set_ylabel("traditional  ↔  secular")
    ax.set_xlim(-1.0, 3.9); ax.set_ylim(-1.0, 2.0)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    n = df.model.nunique()
    ax.set_title(f"{n} recent models on the balanced survey: 30 personas, 10 question orders, answer options "
                 "normal and reversed", loc="left", fontsize=11.5)
    vendors = [v for v in df.vendor.unique() if v in VENDOR_COLORS]
    others = sorted(v for v in df.vendor.unique() if v not in VENDOR_COLORS)
    handles = [Line2D([], [], marker="o", ls="", ms=7, color=colour(v), mec="white", label=v) for v in sorted(vendors)]
    handles.append(Line2D([], [], marker="o", ls="", ms=7, color=OTHER, mec="white", label="other vendors"))
    handles.append(Line2D([], [], marker="o", ls="", ms=7, mfc="white", mec=INK2, label=f">{IMPUTED:.0%} unscored"))
    ax.legend(handles=handles, frameon=False, fontsize=8.5, loc="lower right", ncol=1)
    note = ("Point: posterior median of the model's universe score (over all question orders, personas and option "
            "orders); shaded: ±1 posterior SD per axis, including the shared uncertainty from sampling 10 orders and 30 personas. Grey dots: countries (World Values Survey).")
    if dropped:
        note += " Not shown (incomplete): " + ", ".join(f"{k} ({v}/30)" for k, v in dropped.items()) + "."
    fig.text(0.01, 0.01, note, fontsize=8.5, color=INK2, wrap=True)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    out = HERE / "figures/fig_balanced_map.png"
    fig.savefig(out, dpi=170); plt.close(fig)
    print(out)


if __name__ == "__main__":
    main()
