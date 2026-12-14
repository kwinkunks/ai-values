"""Interaction plot: are persona and question-order effects shared by all models, or model-specific?

For the 6 models in the full order experiment (English; 10 personas x 10 balanced orders per model), plots each
model's estimated effect of each persona and of each order (from the Bayesian fit in order_full.py, so the
sampling noise in the raw means is filtered out), centred on the model's own mean. Parallel lines = an effect
every model shares; crossing lines = an effect that depends on the model.

    uv run --group gstudy python gstudy/fig_persona_vs_order.py   -> gstudy/figures/fig_persona_vs_order.png
"""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "src"))
import order_full as O   # noqa: E402
from report1 import VENDOR_COLORS, OTHER   # noqa: E402

INK, INK2, RULE = "#2B2A27", "#6B675E", "#D9D4C7"
COLORS = {"DeepSeek": "#284F8C", "Mistral": "#D9B23E", "Moonshot": "#36ADBE"}   # as in the order shift map
PERSONA_SHORT = lambda s: s.replace("You are ", "").replace(" responding to the following survey question.", "")


def effects(df, col):
    """Posterior-mean effect of each persona and each order for each model: shared + model-specific part."""
    fits = HERE / "fits"
    path = fits / f"order_full_{col}.nc"
    import arviz as az
    if path.exists():
        post = az.from_netcdf(path).posterior
    else:
        tr, _ = O.fit(df, col)
        fits.mkdir(exist_ok=True); tr.to_netcdf(path); post = tr.posterior
    f = lambda v: post[v].stack(s=("chain", "draw")).values
    s = {k: f(k) for k in ("s_order", "s_persona", "s_mo", "s_mp")}
    P, Om, M = df.p.max() + 1, df.o.max() + 1, df.m.max() + 1
    zs = lambda name, n, sc: f(name) * sc / np.sqrt((n - 1) / n)        # sum-to-zero main effects, as in the fit
    order_main = zs("z_order", Om, s["s_order"])                          # (orders, draws)
    pers_main = zs("z_persona", P, s["s_persona"])
    mo = f("z_mo") * s["s_mo"]; mp = f("z_mp") * s["s_mp"]                # (cells, draws)
    mo_idx = df.drop_duplicates("mo").set_index(["m", "o"]).mo
    mp_idx = df.drop_duplicates("mp").set_index(["m", "p"]).mp
    E_o = np.array([[np.median(order_main[o] + mo[mo_idx[(m, o)]]) for o in range(Om)] for m in range(M)])
    E_p = np.array([[np.median(pers_main[p] + mp[mp_idx[(m, p)]]) for p in range(P)] for m in range(M)])
    E_o -= E_o.mean(1, keepdims=True); E_p -= E_p.mean(1, keepdims=True)  # centre each model
    return E_p, E_o, {k: np.median(v) for k, v in s.items()}


def main():
    df = O.load()
    exp = json.loads((HERE.parent / "config/experiments.json").read_text())
    vend = {v["label"]: v["vendor"] for v in exp.values()}
    models = sorted(df.model.unique())
    personas = df.drop_duplicates("p").sort_values("p").persona.map(PERSONA_SHORT).tolist()
    firsts = df.drop_duplicates("o").sort_values("o").order.str.split(",").str[0].map(O.NAMESHORT).tolist()
    plt.rcParams.update({"font.family": ["Palatino", "DejaVu Sans"], "font.size": 10.5, "axes.edgecolor": RULE,
                         "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2})
    fig, axs = plt.subplots(2, 2, figsize=(15, 9.5), sharey="row")
    for r, (col, axname) in enumerate((("x", "survival ↔ self-expression (x)"), ("y", "traditional ↔ secular (y)"))):
        E_p, E_o, s = effects(df, col)
        for c, (E, labels, what, sh, ms) in enumerate(((E_p, personas, "persona", s["s_persona"], s["s_mp"]),
                                                        (E_o, firsts, "question order", s["s_order"], s["s_mo"]))):
            ax = axs[r, c]
            srt = np.argsort(E.mean(0))                                    # levels sorted by their shared effect
            for i, m in enumerate(models):
                colr = COLORS.get(vend[m]) or VENDOR_COLORS.get(vend[m], OTHER)
                ax.plot(range(len(srt)), E[i, srt], color=colr, lw=1.6, alpha=0.85, marker="o", ms=3.5,
                        ls="--" if m == "GPT-6.2 Sol" else "-",          # two OpenAI models share a colour
                        label=m if (r, c) == (0, 0) else None)
            ax.plot(range(len(srt)), E.mean(0)[srt], color=INK, lw=3, alpha=0.9, zorder=5,
                    label="average of the 6 models" if (r, c) == (0, 0) else None)
            ax.axhline(0, color=RULE, lw=0.8, zorder=0)
            ax.set_xticks(range(len(srt)), [labels[j] for j in srt], rotation=40, ha="right", fontsize=8.5)
            ax.set_title(f"{'Across the 10 personas' if c == 0 else 'Across the 10 question orders (by first question)'}"
                         f" — {axname}\nshared SD {sh:.2f}, model-specific SD {ms:.2f}", loc="left", fontsize=10.5)
            if c == 0:
                ax.set_ylabel("shift from the model's own mean (map units)")
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
    axs[0, 0].legend(frameon=False, fontsize=9, ncol=2, loc="upper left")
    fig.suptitle("On survival ↔ self-expression, persona wording moves models together, while question order moves "
                 "each model more its own way (on traditional ↔ secular both are partly model-specific)\n"
                 "Each line is one model's estimated effect of each persona (left) or order (right); levels sorted by "
                 "the average effect (black). Parallel lines = shared effect; crossing lines = model-specific effect.",
                 x=0.01, ha="left", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    out = HERE / "figures/fig_persona_vs_order.png"
    fig.savefig(out, dpi=170); plt.close(fig)
    print("wrote", out)


if __name__ == "__main__":
    main()
