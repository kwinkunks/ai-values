"""Shift map: the same questions asked in the order that starts with God vs the order that starts with homosexuality
(two of the 10 balanced Williams orders), for the 6 models in the full order experiment (English, conversation mode,
10 personas per order).

    uv run --group gstudy python gstudy/fig_order_shift.py   -> gstudy/figures/fig_order_god_vs_homosexuality.png
"""
import json, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "src"))
import order_full as O   # noqa: E402
import compare as C      # noqa: E402
from report1 import VENDOR_COLORS, OTHER   # noqa: E402

INK, INK2, RULE, PALE = "#2B2A27", "#6B675E", "#D9D4C7", "#C9C4B6"


def se_ellipse(ax, pts, col):
    """1-SE ellipse of the mean of the points (how uncertain the plotted mean is)."""
    cov = np.cov(pts.T) / len(pts)
    w, v = np.linalg.eigh(cov)
    ang = np.degrees(np.arctan2(v[1, 1], v[0, 1]))
    ax.add_patch(Ellipse(pts.mean(0), 2 * np.sqrt(w[1]), 2 * np.sqrt(w[0]), angle=ang, color=col, alpha=0.12, lw=0))


def main():
    df = O.load()
    df["first"] = df.order.str.split(",").str[0]
    exp = json.loads((HERE.parent / "config/experiments.json").read_text())
    vend = {v["label"]: v["vendor"] for v in exp.values()}
    cc = C.load_country_centroids().set_index("country")
    plt.rcParams.update({"font.family": ["Palatino", "DejaVu Sans"], "font.size": 11, "axes.edgecolor": RULE,
                         "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2})
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.scatter(cc.x, cc.y, s=10, color=PALE, lw=0, zorder=0)
    for c, (dx, dy) in {"Norway": (6, -10), "Sweden": (6, 4), "Germany": (6, 4), "United States": (6, -10),
                        "Japan": (6, 4), "Georgia": (6, 4), "Nigeria": (6, 4)}.items():
        if c in cc.index:
            ax.annotate(c, (cc.loc[c].x, cc.loc[c].y), fontsize=8.5, color=INK2, style="italic",
                        xytext=(dx, dy), textcoords="offset points")
    ax.axhline(0, color=RULE, lw=0.5, zorder=0); ax.axvline(0, color=RULE, lw=0.5, zorder=0)
    shifts = []
    label_off = {"Mistral M 3.5": (8, -12), "Kimi K2.6": (-70, 10), "DeepSeek 4.1 Flash": (8, 4), "Grok 4.7": (8, -2),
                 "GPT-5.4 nano": (8, -4), "GPT-6.2 Sol": (-78, 4)}
    for m, g in df.groupby("model"):
        # the three "other"-vendor models would all be grey: give them distinct colours here (no Google, Meta or
        # Microsoft models in this figure, so their palette slots are free)
        col = {"DeepSeek": "#284F8C", "Mistral": "#D9B23E", "Moonshot": "#36ADBE"}.get(vend.get(m)) or \
            VENDOR_COLORS.get(vend.get(m), OTHER)
        a = g[g["first"] == "F063"][["x", "y"]].to_numpy()
        b = g[g["first"] == "F118"][["x", "y"]].to_numpy()
        se_ellipse(ax, a, col); se_ellipse(ax, b, col)
        (x0, y0), (x1, y1) = a.mean(0), b.mean(0)
        shifts.append((x1 - x0, y1 - y0))
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0), zorder=4,
                    arrowprops=dict(arrowstyle="-|>", color=col, lw=1.8, mutation_scale=14, shrinkA=5, shrinkB=4))
        ax.plot(x0, y0, "o", ms=8, mfc="white", mec=col, mew=2, zorder=5)
        ax.plot(x1, y1, "o", ms=8, color=col, mec="white", mew=0.8, zorder=5)
        ax.annotate(m, (x1, y1), fontsize=9.5, color=col, xytext=label_off.get(m, (8, 2)), textcoords="offset points")
    sh = np.array(shifts)
    ax.set_xlim(-2.2, 4.3); ax.set_ylim(-2.0, 3.2)
    ax.set_xlabel("survival  ←→  self-expression"); ax.set_ylabel("traditional  ←→  secular")
    ax.set_title("Same ten questions, two orders: God asked first (open circle) → homosexuality asked first (dot)\n"
                 f"Average shift: {sh[:, 0].mean():+.2f} on x, {sh[:, 1].mean():+.2f} on y "
                 "(countries spread with SD 1.19 on x, 0.76 on y)", loc="left", fontsize=11.5)
    ax.text(0.01, 0.01, "6 models, English, conversation mode. Each point = mean of 10 conversations (one per persona); "
            "shaded = ±1 standard error of that mean.\nThe two orders are two of the 10 balanced (Williams) orders; "
            "each is a full sequence, so the shift is not only the first question. Grey dots: countries.",
            transform=ax.transAxes, fontsize=8.5, color=INK2, va="bottom")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    out = HERE / "figures/fig_order_god_vs_homosexuality.png"
    fig.savefig(out, dpi=170); plt.close(fig)
    print("shifts per model (x, y):", {m: tuple(np.round(s, 2)) for m, s in zip(sorted(df.model.unique()), shifts)})


if __name__ == "__main__":
    main()
