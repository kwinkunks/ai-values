"""Old map vs balanced survey: each model's position on the main map (out/coords_fixed_order.js: one fixed question order, answer
options as printed) and its universe score from the balanced survey (gstudy/balanced.py).

    uv run --group gstudy python gstudy/fig_balanced_vs_old.py   -> gstudy/figures/fig_balanced_vs_old.png
"""
import json, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = Path(__file__).parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(ROOT / "src"))
import compare as C   # noqa: E402
import balanced as B   # noqa: E402
from fig_zeroshot import style, country_context, INK2, RULE   # noqa: E402
from fig_balanced_map import universe_scores, colour, POS, VENDOR_COLORS, OTHER   # noqa: E402


def old_positions():
    s = (ROOT / "out/coords_fixed_order.js").read_text()
    return {d["country"]: (d["x"], d["y"]) for d in json.loads(s[s.index("["):s.rindex("]") + 1]) if "ea" in d}


def main():
    df, _ = B.load(manifest=B.REPORT_MANIFEST)
    U = universe_scores(df)
    old = old_positions()
    vend = df.groupby("model").vendor.first()
    models = [m for m in sorted(U) if m in old]
    style()
    fig, ax = plt.subplots(figsize=(10, 7.2))
    country_context(ax, C.load_country_centroids(), labels=False)
    shifts = {}
    for m in models:
        col = colour(vend[m])
        o, n = np.array(old[m]), np.median(U[m], axis=0)
        shifts[m] = n - o
        ax.annotate("", n, o, arrowprops=dict(arrowstyle="-|>", color=col, lw=1.1, alpha=0.8, shrinkA=3, shrinkB=4,
                                              mutation_scale=9), zorder=3)
        ax.plot(*o, "o", ms=5, mfc="white", mec=col, mew=1.1, zorder=4)
        ax.plot(*n, "o", ms=7.5, color=col, mec="white", mew=1, zorder=4)
        if m in POS:
            tx, ty, ha = POS[m]
            ax.annotate(m, n, xytext=(tx, ty), fontsize=8.5, color=INK2, ha=ha, va="center", zorder=5,
                        arrowprops=dict(arrowstyle="-", color=RULE, lw=0.7, shrinkA=0, shrinkB=5))
        else:
            ax.annotate(m, n, xytext=(7, -3), textcoords="offset points", fontsize=8.5, color=INK2, zorder=5)
    ax.set_xlabel("survival  ↔  self-expression"); ax.set_ylabel("traditional  ↔  secular")
    ax.set_xlim(-1.0, 3.9); ax.set_ylim(-1.0, 2.0)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_title(f"{len(models)} models: old map (one fixed question order) → balanced survey", loc="left",
                 fontsize=11.5)
    vendors = sorted(v for v in vend[models].unique() if v in VENDOR_COLORS)
    others = sorted(v for v in vend[models].unique() if v not in VENDOR_COLORS)
    handles = [Line2D([], [], marker="o", ls="", ms=7, color=colour(v), mec="white", label=v) for v in vendors]
    handles.append(Line2D([], [], marker="o", ls="", ms=7, color=OTHER, mec="white", label="other vendors"))
    handles += [Line2D([], [], marker="o", ls="", ms=5, mfc="white", mec=INK2, label="old map"),
                Line2D([], [], marker="o", ls="", ms=7.5, color=INK2, mec="white", label="balanced survey")]
    ax.legend(handles=handles, frameon=False, fontsize=8.5, loc="lower right")
    fig.text(0.01, 0.01, "Old map: mean over personas in the standard question order, answer options as printed. "
             "Balanced survey: posterior median universe score (30 personas, 10 orders, options normal and reversed). "
             "Grey dots: countries.", fontsize=8.5, color=INK2, wrap=True)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    out = HERE / "figures/fig_balanced_vs_old.png"
    fig.savefig(out, dpi=170); plt.close(fig)
    d = np.array(list(shifts.values()))
    print(out)
    print(f"mean shift (x, y): ({d[:, 0].mean():+.2f}, {d[:, 1].mean():+.2f}); "
          f"median distance {np.median(np.hypot(*d.T)):.2f}")
    for m, v in sorted(shifts.items(), key=lambda kv: -np.hypot(*kv[1])):
        print(f"  {m:20s} {v[0]:+.2f} {v[1]:+.2f}  |{np.hypot(*v):.2f}|")
    # rank agreement
    from scipy.stats import spearmanr
    for i, ax_ in enumerate("xy"):
        r = spearmanr([old[m][i] for m in models], [np.median(U[m][:, i]) for m in models]).statistic
        print(f"Spearman {ax_}: {r:.2f}")


if __name__ == "__main__":
    main()
