"""Summary figure for the G-study: where the variance in a single conversation comes from, in each phase, and how
reliability grows with the design. Reads the posterior fits in gstudy/fits/ (regenerate with each phase's `fit`).

    uv run --group gstudy python gstudy/summary_figure.py   -> gstudy/figures/summary_facets.png, prints the shares
"""
from pathlib import Path
import numpy as np
import arviz as az
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

FITS, FIGS = Path(__file__).parent / "fits", Path(__file__).parent / "figures"
INK, INK2, RULE = "#2B2A27", "#6B675E", "#D9D4C7"
GROUPS = [("model (signal)", INK), ("language: all models alike", "#284F8C"), ("model × language", "#4C6A8A"),
          ("prompt: all models alike (persona, order)", "#8FA8A0"),
          ("prompt: model-specific (model × persona / order)", "#C08B5C"), ("run", "#B5654A"),
          ("residual (conversation to conversation)", RULE)]
# phase -> fit file stem and which components feed each group
PHASES = [
    ("Phase 1: English, standard order\n(97+ models)", "phase1",
     {"model (signal)": ["s_model"], "prompt: all models alike (persona, order)": ["s_persona"],
      "prompt: model-specific (model × persona / order)": ["s_mp"], "run": ["s_run"]}),
    ("Phase 4: English, balanced (Williams) order\n(9 models)", "phase4",
     {"model (signal)": ["s_model"], "prompt: all models alike (persona, order)": ["s_persona", "s_order"],
      "prompt: model-specific (model × persona / order)": ["s_mp", "s_mo"]}),
    ("Phase 2: English + Norwegian + Georgian\n(9 models)", "phase2",
     {"model (signal)": ["s_model"], "model × language": ["s_ml"],
      "prompt: all models alike (persona, order)": ["s_persona"],
      "prompt: model-specific (model × persona / order)": ["s_mp"], "run": ["s_run"]}),
    ("Phase 3 matrix: 7 languages, balanced (Williams) order\n(25 models)", "phase3",
     {"model (signal)": ["s_model"], "model × language": ["s_ml"],
      "prompt: all models alike (persona, order)": ["s_variant", "s_vl"],
      "prompt: model-specific (model × persona / order)": ["s_mv"]}),
]


def shares(stem, col, mapping):
    post = az.from_netcdf(FITS / f"{stem}_{col}.nc").posterior
    f = lambda v: post[v].stack(s=("chain", "draw")).values
    var = {g: sum(f(k) ** 2 for k in ks) for g, ks in mapping.items()}
    if "lambda" in post:   # fixed language shifts: their variance over the languages used (each weighted equally)
        var["language: all models alike"] = f("lambda").var(axis=0)
    var["residual (conversation to conversation)"] = (f("sigma_resid") ** 2).mean(axis=0)
    tot = sum(var.values())
    # Posterior mean shares, not medians: the bars stack, and mean shares sum to 1 while medians need not.
    return {g: float(np.mean(v / tot)) for g, v in var.items()}


def main():
    FIGS.mkdir(exist_ok=True)
    plt.rcParams.update({"font.family": ["Palatino", "DejaVu Sans"], "font.size": 11, "axes.edgecolor": RULE,
                         "xtick.color": INK2, "ytick.color": INK2})
    import fitcache, phase1 as P1, phase3 as P3
    for stem, df in (("phase1", P1.load(as_of=P1.DATA_CUTOFF)), ("phase3", P3.load())):   # current-map fits
        for c in ("x", "y"):
            fitcache.verify(FITS / f"{stem}_{c}.nc", df)
    fig, axs = plt.subplots(1, 2, figsize=(14, 4.8), sharey=True)
    for ax, col, title in zip(axs, ("x", "y"), ("survival ↔ self-expression (x)", "traditional ↔ secular (y)")):
        for i, (lab, stem, mapping) in enumerate(PHASES):
            sh = shares(stem, col, mapping)
            left = 0
            for g, c in GROUPS:
                w = sh.get(g, 0)
                if w:
                    ax.barh(i, w, left=left, color=c, height=0.62, edgecolor="white", lw=1.2)
                    if w > 0.06:
                        ax.text(left + w / 2, i, f"{w:.0%}", ha="center", va="center", fontsize=10,
                                color="white" if c in (INK, "#4C6A8A", "#284F8C") else INK)
                    left += w
            print(col, lab.split("\n")[0], {g: f"{v:.0%}" for g, v in sh.items()})
        ax.set_yticks(range(len(PHASES)), [p[0] for p in PHASES], fontsize=9.5)
        ax.invert_yaxis(); ax.set_xlim(0, 1); ax.set_xticks([])
        ax.set_title(title, loc="left", fontsize=12)
        for s in ax.spines.values():
            s.set_visible(False)
    fig.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c) for _, c in GROUPS], labels=[g for g, _ in GROUPS],
               ncol=3, frameon=False, fontsize=9.5, loc="lower center", bbox_to_anchor=(0.55, -0.02))
    fig.suptitle("Where the variance in a single conversation comes from", x=0.01, ha="left", fontsize=13)
    fig.tight_layout(rect=(0, 0.1, 1, 0.95))
    fig.savefig(FIGS / "summary_facets.png", dpi=180); plt.close(fig)


if __name__ == "__main__":
    main()
