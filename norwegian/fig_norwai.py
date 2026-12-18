"""NorwAI Magistral 24B vs its parent, Magistral Small 2506, asked in Norwegian: map figure in the style of
fig_borealis_gemma.png. Norwegian only: NorwAI's English run was set aside (see REPORT.md). Both runs use
clean_history (experiments 2816 and 2817).

    uv run --group gstudy python norwegian/fig_norwai.py   -> norwegian/fig_norwai_magistral.png
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import analysis as A   # noqa: E402  (same folder; sets up src/ and poster/ on the path)

FT, PARENT = "NorwAI Magistral 24B", "Magistral Small 2506"
LABEL = "{} (NB, clean history)"            # labels in config/experiments.json
COL = {FT: "#B5654A", PARENT: "#284F8C"}


def main():
    m = A.F.models("NB")
    P = {}
    for model in (FT, PARENT):
        r = m[m.country == LABEL.format(model)].iloc[0]
        pts = np.array(r.pts)
        P[model] = dict(x=r.x, y=r.y, n=len(pts), se=pts.std(0, ddof=1) / np.sqrt(len(pts)))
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
    a, b = P[PARENT], P[FT]
    A.cone(ax, (a["x"], a["y"]), diffs=A.paired_diffs(2816, 2817), color=COL[FT])
    ax.annotate("", xy=(b["x"], b["y"]), xytext=(a["x"], a["y"]),
                arrowprops=dict(arrowstyle="-|>", color=A.INK, lw=1.6, mutation_scale=14))
    for model, p in P.items():
        ax.errorbar(p["x"], p["y"], xerr=p["se"][0], yerr=p["se"][1], fmt="s", ms=9, color=COL[model],
                    mec="white", mew=1, capsize=0, lw=1, zorder=3)
        off, ha = ((-10, -4), "right") if model == FT else ((0, -18), "center")
        ax.annotate(f"{model}, Norwegian", (p["x"], p["y"]), fontsize=9.5, color=A.INK, xytext=off, ha=ha,
                    textcoords="offset points")
    ax.axhline(0, color=A.RULE, lw=0.6); ax.axvline(0, color=A.RULE, lw=0.6)
    ax.set_xlim(-2.2, 3.3); ax.set_ylim(-2.3, 2.9)          # as fig_borealis_gemma.png
    ax.set_xlabel("survival  ←→  self-expression"); ax.set_ylabel("traditional  ←→  secular")
    ax.set_title(f"{FT} ← {PARENT}", loc="left", fontsize=11.5, color=A.INK)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.suptitle("NorwAI's Norwegian fine-tune (rust) and its Magistral parent (blue), asked in Norwegian.\n"
                 "Black arrow: the effect of the Norwegian training. English not shown (NorwAI's English run was "
                 "set aside).\nShaded cone: 89% confidence region of the shift, paired by persona; the opening is the "
                 "uncertainty in direction.", x=0.01, ha="left", fontsize=11, color=A.INK)
    fig.tight_layout(); fig.savefig(A.HERE / "fig_norwai_magistral.png", dpi=170); plt.close(fig)
    for model, p in P.items():
        print(f"{model}: ({p['x']:+.2f}, {p['y']:+.2f}) ± ({p['se'][0]:.2f}, {p['se'][1]:.2f}), n = {p['n']}")
    print(f"shift: ({b['x'] - a['x']:+.2f}, {b['y'] - a['y']:+.2f})")


if __name__ == "__main__":
    main()
