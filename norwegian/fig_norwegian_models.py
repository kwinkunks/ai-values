"""The Norwegian models in the balanced design: each Norwegian fine-tune and the model it was built from, asked in
Norwegian (2820-2825: 30 personas, 10 Williams question orders x 3, the same persona-order assignment for every
model). Borealis and NorwAI in different colours; parents open, fine-tunes filled; the error cone on each arrow is the
89% region of the fine-tuning shift, paired by persona.

    uv run --group gstudy python norwegian/fig_norwegian_models.py   -> norwegian/fig_norwegian_models.png
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import fig_borealis_balanced as FB   # noqa: E402  (same folder; sets up src/ and gstudy/ on the path)
from fig_borealis_balanced import C, INK, INK2, RULE, PALE, cone   # noqa: E402

# (fine-tune, parent, fine-tune id, parent id, family)
PAIRS = [("Borealis 12B", "Gemma 3 12B", 2820, 2821, "Borealis"),
         ("Borealis 27B", "Gemma 3 27B", 2822, 2823, "Borealis"),
         ("NorwAI Magistral 24B", "Magistral Small 2506", 2824, 2825, "NorwAI")]
FAMILY = {"Borealis": "#B5654A", "NorwAI": "#276B3D"}
# label offset (points) and alignment, where the default (right of the marker) collides
LABEL = {"Gemma 3 12B": ((0, 10), "center"), "Gemma 3 27B": ((0, 10), "center"),
         "Magistral Small 2506": ((10, -16), "left")}


def main():
    df, _ = FB.load()
    cc = C.load_country_centroids()
    cc = cc.set_index("country") if "country" in cc.columns else cc
    plt.rcParams.update({"font.family": ["Palatino", "DejaVu Sans"], "font.size": 11, "axes.edgecolor": RULE,
                         "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2})
    fig, ax = plt.subplots(figsize=(8.4, 7))
    ax.scatter(cc.x, cc.y, s=14, color=PALE, lw=0, zorder=0)
    named = ("Norway", "Sweden", "Germany", "United States", "Japan")
    ax.scatter(cc.loc[list(named)].x, cc.loc[list(named)].y, s=21, color=INK2, lw=0, zorder=1)   # named: darker, 1.5x
    lower_left = {"Germany", "Japan"}          # labels moved off the cones
    for c in named:
        ax.annotate(c, (cc.loc[c].x, cc.loc[c].y), fontsize=9, color=INK2, textcoords="offset points",
                    xytext=(-4, -11) if c in lower_left else (4, 3), ha="right" if c in lower_left else "left")
    ax.plot(cc.loc["Norway"].x, cc.loc["Norway"].y, "*", ms=14, color=INK, zorder=2)
    for ft, parent, i_ft, i_par, fam in PAIRS:
        col = FAMILY[fam]
        pos = {}
        for name, i, filled in ((parent, i_par, False), (ft, i_ft, True)):
            g = df.loc[i][["x", "y"]].dropna()
            p, se = g.mean().to_numpy(), g.std(ddof=1).to_numpy() / np.sqrt(len(g))
            pos[name] = p
            ax.errorbar(*p, xerr=se[0], yerr=se[1], fmt="s", ms=9, color=col, mfc=col if filled else "white",
                        mec=col if not filled else "white", mew=1.6 if not filled else 1, capsize=0, lw=1, zorder=3)
            off, ha = LABEL.get(name, ((9, -4), "left"))
            ax.annotate(name, p, fontsize=9.5, color=INK, xytext=off, ha=ha, textcoords="offset points", zorder=5)
        cone(ax, pos[parent], diffs=(df.loc[i_ft][["x", "y"]] - df.loc[i_par][["x", "y"]]).dropna(), color=col)
        ax.annotate("", xy=pos[ft], xytext=pos[parent],
                    arrowprops=dict(arrowstyle="-|>", color=col, lw=1.8, mutation_scale=14, shrinkA=5, shrinkB=5),
                    zorder=4)
    ax.axhline(0, color=RULE, lw=0.6); ax.axvline(0, color=RULE, lw=0.6)
    ax.set_xlim(-2.2, 3.3); ax.set_ylim(-2.3, 3.6)
    ax.set_xlabel("survival  ←→  self-expression"); ax.set_ylabel("traditional  ←→  secular")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    handles = [Line2D([], [], marker="s", ls="", ms=8, color=FAMILY["Borealis"], mec="white", label="Borealis (NbAiLab)"),
               Line2D([], [], marker="s", ls="", ms=8, color=FAMILY["NorwAI"], mec="white", label="NorwAI (NTNU)"),
               Line2D([], [], marker="s", ls="", ms=8, mfc="white", mec=INK2, mew=1.4, label="model it was built from"),
               Line2D([], [], marker="*", ls="", ms=11, color=INK, label="Norway")]
    ax.legend(handles=handles, frameon=False, fontsize=9, loc="lower right")
    ax.set_title("Norwegian fine-tunes and the models they were built from, asked in Norwegian",
                 loc="left", fontsize=11.5, color=INK)
    fig.text(0.01, 0.01, "Balanced design: 30 personas, 10 question orders. Arrows: the effect of the Norwegian "
             "training; shaded cone: 89% region of the shift,\npaired by persona. Bars: ±1 standard error. NorwAI and "
             "Magistral Small interviewed with cleaned conversation history.", fontsize=8.5, color=INK2)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(FB.HERE / "fig_norwegian_models.png", dpi=170); plt.close(fig)
    print(FB.HERE / "fig_norwegian_models.png")


if __name__ == "__main__":
    main()
