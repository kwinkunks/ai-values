"""The effect of Norwegian fine-tuning, asked in Norwegian: each Norwegian model and the model it was built from, on
one map, in the style of fig_borealis_gemma.png. The NorwAI pair was interviewed with clean_history (2816, 2817);
the Borealis pairs were not (see REPORT.md).

    uv run --group gstudy python norwegian/fig_finetune_nb.py   -> norwegian/fig_finetune_nb.png
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import analysis as A   # noqa: E402  (same folder; sets up src/ and poster/ on the path)

# (fine-tune, parent, label suffix in config/experiments.json)
PAIRS = [("Borealis 12B", "Gemma 3 12B", " (NB)"), ("Borealis 27B", "Gemma 3 27B", " (NB)"),
         ("NorwAI Magistral 24B", "Magistral Small 2506", " (NB, clean history)")]
IDS = {"Borealis 12B": (2801, 2805), "Borealis 27B": (2809, 2811), "NorwAI Magistral 24B": (2816, 2817)}  # (ft, parent)
FT_COL, PARENT_COL = "#B5654A", "#284F8C"
# label offsets (points) and alignment, nudged where labels would overlap markers or country names
OFFSET = {"Gemma 3 12B": ((8, 5), "left"), "Magistral Small 2506": ((8, -14), "left"),
          "Borealis 12B": ((-9, -4), "right"), "NorwAI Magistral 24B": ((-9, 5), "right")}


def main():
    m = A.F.models("NB")
    P = {}
    for ft, parent, suf in PAIRS:
        for model in (ft, parent):
            pts = np.array(m[m.country == model + suf].iloc[0].pts)
            r = m[m.country == model + suf].iloc[0]
            P[model] = dict(x=r.x, y=r.y, se=pts.std(0, ddof=1) / np.sqrt(len(pts)))
    cc = A.C.load_country_centroids()
    nor = cc[cc.country == "Norway"][["x", "y"]].to_numpy()[0]

    plt.rcParams.update({"font.family": ["Palatino", "DejaVu Sans"], "font.size": 11, "axes.edgecolor": A.RULE,
                         "axes.labelcolor": A.INK2, "xtick.color": A.INK2, "ytick.color": A.INK2})
    fig, ax = plt.subplots(figsize=(8, 6.2))
    ax.scatter(cc.x, cc.y, s=14, color=A.PALE, lw=0, zorder=0)
    for c in ("Norway", "Sweden", "Germany", "United States", "China", "Japan"):
        r = cc[cc.country == c].iloc[0]
        ax.annotate(c, (r.x, r.y), fontsize=9, color=A.INK2, xytext=(4, 3), textcoords="offset points")
    ax.plot(*nor, "*", ms=14, color=A.INK, zorder=2)
    for ft, parent, _ in PAIRS:
        a, b = P[parent], P[ft]
        A.cone(ax, (a["x"], a["y"]), diffs=A.paired_diffs(*IDS[ft]), color=FT_COL)
        ax.annotate("", xy=(b["x"], b["y"]), xytext=(a["x"], a["y"]),
                    arrowprops=dict(arrowstyle="-|>", color=A.INK, lw=1.6, mutation_scale=14))
        for model, col in ((parent, PARENT_COL), (ft, FT_COL)):
            p = P[model]
            ax.errorbar(p["x"], p["y"], xerr=p["se"][0], yerr=p["se"][1], fmt="s", ms=9, color=col,
                        mec="white", mew=1, capsize=0, lw=1, zorder=3)
            off, ha = OFFSET.get(model, ((8, -4), "left"))
            ax.annotate(model, (p["x"], p["y"]), fontsize=9.5, color=A.INK, xytext=off, ha=ha,
                        textcoords="offset points")
    ax.axhline(0, color=A.RULE, lw=0.6); ax.axvline(0, color=A.RULE, lw=0.6)
    ax.set_xlim(-2.2, 3.3); ax.set_ylim(-2.3, 2.9)          # as fig_borealis_gemma.png
    ax.set_xlabel("survival  ←→  self-expression"); ax.set_ylabel("traditional  ←→  secular")
    ax.set_title("Asked in Norwegian", loc="left", fontsize=11.5, color=A.INK)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.suptitle("Norwegian fine-tunes (rust) and the models they were built from (blue), asked in Norwegian.\n"
                 "Black arrows: the effect of the Norwegian training. Bars: ±1 standard error over 28–30 interviews.\n"
                 "Shaded cones: 89% confidence region of each shift, paired by persona; the opening is the uncertainty in direction.",
                 x=0.01, ha="left", fontsize=11, color=A.INK)
    fig.tight_layout(); fig.savefig(A.HERE / "fig_finetune_nb.png", dpi=170); plt.close(fig)
    for ft, parent, _ in PAIRS:
        a, b = P[parent], P[ft]
        print(f"{ft} − {parent}: ({b['x'] - a['x']:+.2f}, {b['y'] - a['y']:+.2f}); distance to Norway "
              f"{np.hypot(a['x'] - nor[0], a['y'] - nor[1]):.2f} → {np.hypot(b['x'] - nor[0], b['y'] - nor[1]):.2f}")


if __name__ == "__main__":
    main()
