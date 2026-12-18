"""Norwegian fine-tunes vs their parents (Borealis vs Gemma 3, NorwAI vs Magistral Small; the Magistral pair with
clean_history), asked in Norwegian, in the standard question order (2801/2805/2809/2811) and in the balanced
design (2820-2825: 30 personas, 10 Williams question orders x 3, the same persona-order assignment for every model).

    uv run --group gstudy python norwegian/fig_borealis_balanced.py   -> norwegian/fig_borealis_balanced.png

The fine-tuning shift (Borealis - Gemma) is paired by persona: in each design the two models meet the same 30
personas (and, in the balanced design, the same question order per persona), so the SE is that of the mean paired
difference.
"""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "gstudy"))
import compare as C   # noqa: E402
from impute import map_coords   # noqa: E402
from cone import cone   # noqa: E402

INK, INK2, RULE, PALE = "#2B2A27", "#6B675E", "#D9D4C7", "#C9C4B6"
FT_COL, PARENT_COL = "#B5654A", "#284F8C"
# (fine-tune, parent): {design: (fine-tune id, parent id)}
PAIRS = {("Borealis 12B", "Gemma 3 12B"): {"standard": (2801, 2805), "balanced": (2820, 2821)},
         ("Borealis 27B", "Gemma 3 27B"): {"standard": (2809, 2811), "balanced": (2822, 2823)},
         ("NorwAI Magistral 24B", "Magistral Small 2506"): {"standard": (2816, 2817), "balanced": (2824, 2825)}}
LABEL = {("balanced", "Magistral Small 2506"): ((10, -16), "left"),   # label offset (points), alignment
         ("standard", "Magistral Small 2506"): ((10, -4), "left"), ("standard", "Borealis 12B"): ((-9, -4), "right")}
NAMESHORT = {"F063": "God", "Y003": "child qualities", "F120": "abortion", "G006": "national pride",
             "E018": "authority", "Y002": "national goals", "A008": "happiness", "F118": "homosexuality",
             "E025": "petition", "A165": "trust"}


def load():
    ids = [i for d in PAIRS.values() for p in d.values() for i in p]
    W, M, S = (np.loadtxt(ROOT / "out" / f) for f in ("weights.txt", "column_means.txt", "column_sds.txt"))
    df = pd.read_csv(ROOT / "out/responses.csv", low_memory=False)
    df = df[df.experiment_id.isin(ids)].copy()
    xy = map_coords(df[C.VARIABLES].values.astype(float), M, S, W, R=np.loadtxt(ROOT / "out/item_correlations.txt"))
    df["x"], df["y"] = xy[:, 0], xy[:, 1]
    df["persona"] = df.system.map(C._persona)
    Z = (df[C.VARIABLES].values - M) / S                    # answers in human-SD units
    for j, v in enumerate(C.VARIABLES):                      # each item's contribution to x and y (imputation aside)
        df["cx_" + v], df["cy_" + v] = 1.81 * Z[:, j] * W[j, 0], 1.61 * Z[:, j] * W[j, 1]
    return df.set_index(["experiment_id", "persona"]).sort_index(), (W, M, S)


def paired(df, ft, parent, cols):
    a, b = df.loc[ft][cols], df.loc[parent][cols]
    d = (a - b).dropna()
    return d.mean(), d.std(ddof=1) / np.sqrt(len(d)), len(d)


def main():
    df, _ = load()
    cc = C.load_country_centroids()
    cc = cc.set_index("country") if "country" in cc.columns else cc
    nor = cc.loc["Norway"][["x", "y"]].to_numpy().astype(float) if "Norway" in cc.index else None
    plt.rcParams.update({"font.family": ["Palatino", "DejaVu Sans"], "font.size": 11, "axes.edgecolor": RULE,
                         "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2})
    fig, axes = plt.subplots(1, 2, figsize=(13, 6.2), sharex=True, sharey=True)
    rows = []
    for ax, design in zip(axes, ("standard", "balanced")):
        ax.scatter(cc.x, cc.y, s=14, color=PALE, lw=0, zorder=0)
        for c in ("Norway", "Sweden", "Germany", "United States", "Japan"):
            if c in cc.index:
                ax.annotate(c, (cc.loc[c].x, cc.loc[c].y), fontsize=9, color=INK2, xytext=(4, 3),
                            textcoords="offset points")
        if nor is not None:
            ax.plot(*nor, "*", ms=14, color=INK, zorder=2)
        for (ft, parent), ids in PAIRS.items():
            i_ft, i_par = ids[design]
            pos = {}
            for name, i, col in ((parent, i_par, PARENT_COL), (ft, i_ft, FT_COL)):
                g = df.loc[i][["x", "y"]].dropna()
                p, se = g.mean().to_numpy(), g.std(ddof=1).to_numpy() / np.sqrt(len(g))
                pos[name] = p
                ax.errorbar(*p, xerr=se[0], yerr=se[1], fmt="s", ms=9, color=col, mec="white", mew=1, capsize=0,
                            lw=1, zorder=3)
                off, ha = LABEL.get((design, name), ((0, 10), "center") if name == parent else ((8, -4), "left"))
                ax.annotate(name, p, fontsize=9.5, color=INK, xytext=off, ha=ha, textcoords="offset points")
            cone(ax, pos[parent], diffs=(df.loc[i_ft][["x", "y"]] - df.loc[i_par][["x", "y"]]).dropna(),
                 color=FT_COL)
            ax.annotate("", xy=pos[ft], xytext=pos[parent],
                        arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.6, mutation_scale=14))
            m, se, n = paired(df, i_ft, i_par, ["x", "y"])
            dn = (np.hypot(*(pos[parent] - nor)), np.hypot(*(pos[ft] - nor))) if nor is not None else (np.nan,) * 2
            rows.append(dict(design=design, pair=f"{ft} − {parent}", dx=m.x, se_x=se.x, dy=m.y, se_y=se.y, n=n,
                             norway_parent=dn[0], norway_ft=dn[1]))
        ax.axhline(0, color=RULE, lw=0.6); ax.axvline(0, color=RULE, lw=0.6)
        ax.set_xlim(-2.2, 3.3); ax.set_ylim(-2.3, 3.4)
        ax.set_xlabel("survival  ←→  self-expression")
        ax.set_title({"standard": "Standard question order (old map)",
                      "balanced": "Balanced design: 10 question orders"}[design], loc="left", fontsize=11.5, color=INK)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_ylabel("traditional  ←→  secular")
    fig.suptitle("Norwegian fine-tunes (rust) and the models they were built from (blue), asked in Norwegian. "
                 "Arrows: the effect of the Norwegian training.\nShaded cone: 89% confidence region of the shift (paired by persona; its opening is the uncertainty in direction). Bars: ±1 SE. Star: Norway.", x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout(); fig.savefig(HERE / "fig_borealis_balanced.png", dpi=170); plt.close(fig)

    R = pd.DataFrame(rows)
    print(R.to_string(index=False, float_format="%.2f"))
    # per-question decomposition of the shift, balanced design
    cols = [f"c{a}_{v}" for a in "xy" for v in C.VARIABLES]
    for (ft, parent), ids in PAIRS.items():
        for design in ("standard", "balanced"):
            m, se, _ = paired(df, *ids[design], cols)
            t = pd.DataFrame({"x": [m[f"cx_{v}"] for v in C.VARIABLES], "y": [m[f"cy_{v}"] for v in C.VARIABLES]},
                             index=[NAMESHORT[v] for v in C.VARIABLES])
            t = t.reindex(t.abs().max(axis=1).sort_values(ascending=False).index).head(4)
            print(f"\n{ft} − {parent}, {design}: biggest contributions\n" + t.to_string(float_format="%+.2f"))


if __name__ == "__main__":
    main()
