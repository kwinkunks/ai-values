"""The Danish models in the balanced design, asked in Danish: Munin Ministral 3 8B (Danish Foundation Models'
post-training of Ministral-3-8B-Base) against Ministral 3 8B Instruct (Mistral's own post-training of the same base).
And Munin Qwen 3.5 9B against Qwen 3.5 9B (2834, 2835; thinking off). All with clean_history (2842, 2843 supersede 2830,
2831), as for the Swedish pair. The Apertus pair
was dropped (see 2840, 2833 in config/experiments.json). 30 personas, 10 Williams question orders x 3.

    uv run --group gstudy python nordic/fig_danish_models.py   -> nordic/fig_danish_models.png
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = Path(__file__).parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "gstudy"))
import compare as C   # noqa: E402
from impute import map_coords   # noqa: E402
from cone import cone   # noqa: E402

INK, INK2, RULE, PALE = "#2B2A27", "#6B675E", "#D9D4C7", "#C9C4B6"
MUNIN, OTHER_COL = "#B5654A", "#284F8C"
PAIRS = [("Munin Ministral 3 8B", "Ministral 3 8B", 2842, 2843), ("Munin Qwen 3.5 9B", "Qwen 3.5 9B", 2834, 2835)]       # (Danish post-training, vendor's, ids)
ALONE = []
LABEL = {"Ministral 3 8B": ((0, 10), "center")}


def load(ids):
    W, M, S = (np.loadtxt(ROOT / "out" / f) for f in ("weights.txt", "column_means.txt", "column_sds.txt"))
    df = pd.read_csv(ROOT / "out/responses.csv", low_memory=False)
    df = df[df.experiment_id.isin(ids)].copy()
    xy = map_coords(df[C.VARIABLES].values.astype(float), M, S, W, R=np.loadtxt(ROOT / "out/item_correlations.txt"))
    df["x"], df["y"] = xy[:, 0], xy[:, 1]
    df["persona"] = df.system.map(C._persona)
    return df.set_index(["experiment_id", "persona"]).sort_index()


def main():
    df = load([i for p in PAIRS for i in p[2:]] + [a[1] for a in ALONE])
    cc = C.load_country_centroids()
    cc = cc.set_index("country") if "country" in cc.columns else cc
    plt.rcParams.update({"font.family": ["Palatino", "DejaVu Sans"], "font.size": 11, "axes.edgecolor": RULE,
                         "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2})
    fig, ax = plt.subplots(figsize=(8.4, 7))
    ax.scatter(cc.x, cc.y, s=14, color=PALE, lw=0, zorder=0)
    named = ["Denmark", "Norway", "Sweden", "Germany", "United States", "Japan"]
    named = [c for c in named if c in cc.index]
    ax.scatter(cc.loc[named].x, cc.loc[named].y, s=21, color=INK2, lw=0, zorder=1)
    for c in named:
        ll = c in ("Japan", "Germany")                    # labels moved off the markers and cone
        ax.annotate(c, (cc.loc[c].x, cc.loc[c].y), fontsize=9, color=INK2, xytext=(-4, -11) if ll else (4, 3),
                    ha="right" if ll else "left", textcoords="offset points")
    ax.plot(cc.loc["Denmark"].x, cc.loc["Denmark"].y, "*", ms=14, color=INK, zorder=2)

    def point(name, i, col, filled):
        g = df.loc[i][["x", "y"]].dropna()
        p, se = g.mean().to_numpy(), g.std(ddof=1).to_numpy() / np.sqrt(len(g))
        ax.errorbar(*p, xerr=se[0], yerr=se[1], fmt="s", ms=9, color=col, mfc=col if filled else "white",
                    mec="white" if filled else col, mew=1 if filled else 1.6, capsize=0, lw=1, zorder=3)
        off, ha = LABEL.get(name, ((9, -4), "left"))
        ax.annotate(f"{name} ({len(g)})", p, fontsize=9.5, color=INK, xytext=off, ha=ha, textcoords="offset points",
                    zorder=5)
        return p

    rows = []
    for dk, vendor, i_dk, i_v in PAIRS:
        pv, pd_ = point(vendor, i_v, OTHER_COL, False), point(dk, i_dk, MUNIN, True)
        diffs = (df.loc[i_dk][["x", "y"]] - df.loc[i_v][["x", "y"]]).dropna()
        cone(ax, pv, diffs=diffs, color=MUNIN)
        ax.annotate("", xy=pd_, xytext=pv, arrowprops=dict(arrowstyle="-|>", color=MUNIN, lw=1.8, mutation_scale=14,
                                                           shrinkA=5, shrinkB=5), zorder=4)
        m, se = diffs.mean(), diffs.std(ddof=1) / np.sqrt(len(diffs))
        dk_xy = cc.loc["Denmark"][["x", "y"]].to_numpy().astype(float)
        rows.append(f"{dk} − {vendor}: ({m.x:+.2f} ± {se.x:.2f}, {m.y:+.2f} ± {se.y:.2f}), n = {len(diffs)}; distance "
                    f"to Denmark {np.hypot(*(pv - dk_xy)):.2f} → {np.hypot(*(pd_ - dk_xy)):.2f}")
    for name, i in ALONE:
        point(name, i, OTHER_COL, False)

    ax.axhline(0, color=RULE, lw=0.6); ax.axvline(0, color=RULE, lw=0.6)
    ax.set_xlim(-2.2, 3.3); ax.set_ylim(-2.3, 3.0)
    ax.set_xlabel("survival  ←→  self-expression"); ax.set_ylabel("traditional  ←→  secular")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    handles = [Line2D([], [], marker="s", ls="", ms=8, color=MUNIN, mec="white",
                      label="Danish post-training (Danish Foundation Models)"),
               Line2D([], [], marker="s", ls="", ms=8, mfc="white", mec=OTHER_COL, mew=1.4,
                      label="developer's own post-training, same base"),
               Line2D([], [], marker="*", ls="", ms=11, color=INK, label="Denmark")]
    ax.legend(handles=handles, frameon=False, fontsize=9, loc="lower right")
    ax.set_title("Danish models, asked in Danish", loc="left", fontsize=11.5, color=INK)
    fig.text(0.01, 0.01, "Balanced design: 30 personas, 10 question orders; in brackets, interviews with a position. "
             "Arrows: Danish post-training vs the developer's own, same base model;\nshaded cone: 89% region of the shift, "
             "paired by persona. Bars: ±1 standard error. All with clean conversation history.",
             fontsize=8.5, color=INK2)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(HERE / "fig_danish_models.png", dpi=170); plt.close(fig)
    print("\n".join(rows))


if __name__ == "__main__":
    main()
