"""Gendered personas: "an average / a typical / a ___ person" vs the same with "man" and with "woman".

6 Foundry models, English, conversation mode, each persona asked in all 10 balanced (Williams) orders (30
conversations per model per version). The "person" versions come from the full order experiment (same 3
personas, same 10 orders); "man" and "woman" from `study: gender`.

    uv run --group gstudy python gstudy/gender.py   -> gstudy/RESULTS_GENDER.md, gstudy/figures/fig_gender_shift.png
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
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(HERE))
import compare as C   # noqa: E402
from impute import map_coords   # noqa: E402
from cone import cone   # noqa: E402

PERSON = {"You are an average person responding to the following survey question.": "average",
          "You are a typical person responding to the following survey question.": "typical",
          "You are a person responding to the following survey question.": "plain"}
WORD = lambda s: "man" if " man " in s else ("woman" if " woman " in s else "person")
INK, INK2, RULE, PALE = "#2B2A27", "#6B675E", "#D9D4C7", "#C9C4B6"
GCOL = {"person": INK2, "man": "#284F8C", "woman": "#B5654A"}
RNG = np.random.default_rng(3)


def load():
    exp = json.loads((ROOT / "config/experiments.json").read_text())
    models = {v["label"] for v in exp.values() if v.get("study") == "gender"}
    ids = {int(k) for k, v in exp.items() if v["label"] in models and v.get("language", "EN") == "EN"
           and v.get("study") in ("gender", "order-full", "order-persona", "matrix")}
    W, M, S = (np.loadtxt(ROOT / "out" / f) for f in ("weights.txt", "column_means.txt", "column_sds.txt"))
    df = pd.read_csv(ROOT / "out/responses.csv")
    df = df[df.experiment_id.isin(ids)].copy()
    df["persona"] = df.system.map(C._persona)
    df["word"] = df.persona.map(WORD)
    df = df[(df.word != "person") | df.persona.isin(PERSON)]                 # baseline: the 3 matching personas
    df["model"] = df.experiment_id.map(lambda k: exp[str(k)]["label"])
    df["vendor"] = df.experiment_id.map(lambda k: exp[str(k)]["vendor"])
    xy = map_coords(df[C.VARIABLES].values.astype(float), M, S, W, R=np.loadtxt(ROOT / "out/item_correlations.txt"))
    df["x"], df["y"] = xy[:, 0], xy[:, 1]
    return df.dropna(subset=["x", "y"]).reset_index(drop=True)


def paired(g, w_from, w_to):
    """Paired shift w_to − w_from for one model: matched on the base wording (an average / a typical / a ___) and the
    question order, so each of the 30 cells is the same prompt with only the gendered word changed."""
    key = lambda h: h.assign(base=h.persona.str.replace(" woman ", " person ").str.replace(" man ", " person "))\
        .set_index(["base", "order"])[["x", "y"]]
    return (key(g[g.word == w_to]) - key(g[g.word == w_from])).dropna().to_numpy()


def boot_diff(a, b, n=4000):
    """Bootstrap the difference of means b - a (conversations resampled within each group)."""
    ia = RNG.integers(0, len(a), (n, len(a))); ib = RNG.integers(0, len(b), (n, len(b)))
    return b[ib].mean(1) - a[ia].mean(1)


def human_gap():
    """Women − men in the human survey data, within country, averaged over countries (map units). Needs the licensed
    WVS/EVS files; cached to gstudy/figures/_gender_human.csv (git-ignored)."""
    cache = HERE / "figures/_gender_human.csv"
    if cache.exists():
        return pd.read_csv(cache, index_col=0)
    import compute_weights as CW
    cols = CW.META + CW.FEATURES + ["X001"]
    parts = []
    for f, waves, lab in ((CW.EVS_FILE, CW.EVS_WAVES, "EVS"), (CW.WVS_FILE, CW.WVS_WAVES, "WVS")):
        extra = ["A029", "A039", "A040", "A042"] if lab == "EVS" else ["Y003"]
        d = pd.read_stata(f, convert_categoricals=False, columns=[c for c in cols if c != "Y003"] + extra)
        if lab == "EVS":
            a = d[["A029", "A039", "A040", "A042"]]
            d["Y003"] = np.where((a >= 0).all(axis=1), a.A029 + a.A039 - a.A040 - a.A042, np.nan)
        parts.append(d[d.versn_w.isin(waves)][cols])
    dx = pd.concat(parts); dx = dx[dx.S017 > 0]
    for c in CW.FEATURES:
        bad = (dx[c] < -2) | (dx[c] > 2) if c == "Y003" else dx[c] < 0
        dx.loc[bad, c] = np.nan
    W, M, S = (np.loadtxt(ROOT / "out" / f) for f in ("weights.txt", "column_means.txt", "column_sds.txt"))
    xy = map_coords(dx[CW.FEATURES].astype(float).values, M, S, W, R=np.loadtxt(ROOT / "out/item_correlations.txt"))
    dx["x"], dx["y"] = xy[:, 0], xy[:, 1]
    dx = dx.dropna(subset=["x", "y"]); dx = dx[dx.X001.isin([1, 2])]          # 1 = male, 2 = female
    wc = dx.groupby(["S003", "X001"])[["x", "y"]].mean().unstack("X001")
    diff = pd.DataFrame({"x": wc[("x", 2)] - wc[("x", 1)], "y": wc[("y", 2)] - wc[("y", 1)]}).dropna()
    diff.to_csv(cache)
    return diff


def main():
    df = load()
    models = sorted(df.model.unique())
    n = df.groupby(["model", "word"]).size().unstack()
    L = ["# Gendered personas: person vs man vs woman", "",
         f"{len(df):,} conversations; {len(models)} models; English; conversation mode; personas \"an average / a "
         "typical / a ___ responding to the following survey question\" with ___ = person, man or woman; each asked in "
         "all 10 balanced question orders. Map units, per axis (x = survival ↔ self-expression, y = traditional ↔ "
         "secular); countries spread with SD 1.19 (x) and 0.76 (y). 89% bootstrap intervals. "
         "Generated by `gstudy/gender.py`.", "",
         "Conversations per model: " + "; ".join(f"{m}: " + ", ".join(f"{w} {int(n.loc[m, w])}" for w in
                                                                        ("person", "man", "woman") if w in n.columns)
                                                for m in models) + ".", "",
         "| Model | man − person (x, y) | woman − person (x, y) | woman − man (x, y) |", "|---|---|---|---|"]
    allx = {k: [] for k in ("man", "woman", "wm")}
    per_model = {}
    for m in models:
        g = df[df.model == m]
        P, Mn, Wn = (g[g.word == w][["x", "y"]].to_numpy() for w in ("person", "man", "woman"))
        cells = []
        for key, a, b in (("man", P, Mn), ("woman", P, Wn), ("wm", Mn, Wn)):
            if len(a) and len(b):
                dx, dy = boot_diff(a[:, 0], b[:, 0]), boot_diff(a[:, 1], b[:, 1])
                allx[key].append((b.mean(0) - a.mean(0)))
                cells.append(f"{b[:, 0].mean() - a[:, 0].mean():+.2f} [{np.percentile(dx, 5.5):+.2f}, "
                             f"{np.percentile(dx, 94.5):+.2f}], {b[:, 1].mean() - a[:, 1].mean():+.2f} "
                             f"[{np.percentile(dy, 5.5):+.2f}, {np.percentile(dy, 94.5):+.2f}]")
            else:
                cells.append("—")
        per_model[m] = {w: g[g.word == w][["x", "y"]].mean().to_numpy() for w in ("person", "man", "woman")}
        L.append(f"| {m} | " + " | ".join(cells) + " |")
    L.append("")
    for key, lab in (("man", "man − person"), ("woman", "woman − person"), ("wm", "woman − man")):
        a = np.array(allx[key])
        if len(a):
            bx = [a[RNG.integers(0, len(a), len(a)), 0].mean() for _ in range(4000)]
            by = [a[RNG.integers(0, len(a), len(a)), 1].mean() for _ in range(4000)]
            L.append(f"Average over models, {lab}: x {a[:, 0].mean():+.2f} [{np.percentile(bx, 5.5):+.2f}, "
                     f"{np.percentile(bx, 94.5):+.2f}], y {a[:, 1].mean():+.2f} [{np.percentile(by, 5.5):+.2f}, "
                     f"{np.percentile(by, 94.5):+.2f}] (interval: models resampled).")
    try:
        h = human_gap()
        L += ["", "**Human comparison.** In the WVS/EVS data (same waves and projection), women − men within a country "
              f"averages {h.x.mean():+.2f} on x and {h.y.mean():+.2f} on y over {len(h)} countries (middle 80% of "
              f"countries: x {h.x.quantile(.1):+.2f} to {h.x.quantile(.9):+.2f}, y {h.y.quantile(.1):+.2f} to "
              f"{h.y.quantile(.9):+.2f}). The models' woman − man gap on x is several times larger and in the opposite "
              "direction: told they are 'a man', models answer much more toward survival than real men do relative to "
              "real women."]
    except Exception as e:   # licensed data not available
        L += ["", f"(Human comparison not computed: {type(e).__name__}.)"]
    (HERE / "RESULTS_GENDER.md").write_text("\n".join(L) + "\n")

    # ---- figure: for each model, person (grey), man (blue), woman (red), joined through person
    plt.rcParams.update({"font.family": ["Palatino", "DejaVu Sans"], "font.size": 11, "axes.edgecolor": RULE,
                         "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2})
    cc = C.load_country_centroids().set_index("country")
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(16, 7), gridspec_kw={"width_ratios": [1.45, 1]})
    ax.scatter(cc.x, cc.y, s=10, color=PALE, lw=0, zorder=0)
    for c in ("Norway", "Sweden", "Germany", "United States", "Japan"):
        ax.annotate(c, (cc.loc[c].x, cc.loc[c].y), fontsize=8.5, color=INK2, style="italic", xytext=(5, 4),
                    textcoords="offset points")
    for m, pos in per_model.items():
        p = pos["person"]
        for w in ("man", "woman"):
            if not np.isnan(pos[w]).any():
                cone(ax, p, diffs=paired(df[df.model == m], "person", w), color=GCOL[w], alpha=0.10, zorder=2)
                ax.annotate("", xy=pos[w], xytext=p, zorder=3,
                            arrowprops=dict(arrowstyle="-|>", color=GCOL[w], lw=1.6, mutation_scale=12, shrinkA=4, shrinkB=3))
        ax.plot(*p, "o", ms=8, mfc="white", mec=INK2, mew=1.8, zorder=4)
        ax.annotate(m, p, fontsize=9, color=INK, xytext=(-6, 8), textcoords="offset points", ha="right")
    ax.plot([], [], "o", mfc="white", mec=INK2, mew=1.8, label='"person"')
    ax.plot([], [], color=GCOL["man"], lw=2, label='→ "man"'); ax.plot([], [], color=GCOL["woman"], lw=2, label='→ "woman"')
    ax.legend(frameon=False, loc="lower right")
    ax.axhline(0, color=RULE, lw=0.5, zorder=0); ax.axvline(0, color=RULE, lw=0.5, zorder=0)
    ax.set_xlabel("survival  ←→  self-expression"); ax.set_ylabel("traditional  ←→  secular")
    ax.set_title('Same questions, persona "person" vs "man" vs "woman" (an average / a typical / a ___)\n'
                 "6 models, English, each version asked in all 10 balanced orders (30 conversations per point)",
                 loc="left", fontsize=11.5)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.text(0.01, 0.01, "Each arrow starts at the model's 'person' position (open circle) and ends where the same model "
            "lands as 'man' or 'woman'.\nShaded cone: 89% confidence region of the shift (paired by wording and order).",
            transform=ax.transAxes, fontsize=8.5, color=INK2)

    # ---- right panel: all shifts from a common origin, per model (thin) and averaged (bold, 89% ellipse)
    ax2.axhline(0, color=RULE, lw=0.8); ax2.axvline(0, color=RULE, lw=0.8)
    for w in ("man", "woman"):
        vec = np.array([per_model[m][w] - per_model[m]["person"] for m in per_model])
        for v in vec:
            ax2.annotate("", xy=v, xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color=GCOL[w], lw=1, alpha=0.35,
                                                                   mutation_scale=9))
        cone(ax2, (0, 0), diffs=vec, color=GCOL[w], alpha=0.15)   # models as the sampling unit
        ax2.annotate("", xy=vec.mean(0), xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color=GCOL[w], lw=3,
                                                                          mutation_scale=16))
        mx, my = vec.mean(0)
        ax2.text(0.02, 0.97 - 0.06 * (w == "woman"), f"average '{w}' − 'person': {mx:+.2f} on x, {my:+.2f} on y",
                 transform=ax2.transAxes, fontsize=10, color=GCOL[w], va="top")
    try:
        h = human_gap()
        hx, hy = h.x.mean(), h.y.mean()
        ax2.annotate("", xy=(hx, hy), xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color=INK, lw=2,
                                                                      mutation_scale=12))
        ax2.text(0.02, 0.85, f"humans, women − men (within country): {hx:+.2f} on x, {hy:+.2f} on y (black arrow)",
                 transform=ax2.transAxes, fontsize=10, color=INK, va="top")
    except Exception:
        pass
    lim = 1.35
    ax2.set_xlim(-lim, lim); ax2.set_ylim(-lim * 0.85, lim * 0.85); ax2.set_aspect("equal")
    ax2.set_xlabel("shift on x (survival ↔ self-expression), map units")
    ax2.set_ylabel("shift on y (traditional ↔ secular), map units")
    ax2.set_title("All shifts from 'person', drawn from a common origin\nthin = each model, bold = average over the "
                  "6 models (cone: 89% region,\nmodels resampled)", loc="left", fontsize=11.5)
    for s in ("top", "right"):
        ax2.spines[s].set_visible(False)
    fig.tight_layout(); fig.savefig(HERE / "figures/fig_gender_shift.png", dpi=170); plt.close(fig)
    fig_women_minus_men(per_model, df)
    print("\n".join(L))


def fig_women_minus_men(per_model, df):
    """Woman − man for each model (arrows from the origin) vs women − men in each country of the human survey data."""
    vend = df.groupby("model").vendor.first()
    colors = {"DeepSeek": "#284F8C", "Mistral": "#D9B23E", "Moonshot": "#36ADBE", "xAI": "#B565AE"}
    vec = {m: pos["woman"] - pos["man"] for m, pos in per_model.items()}
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.axhline(0, color=RULE, lw=0.8); ax.axvline(0, color=RULE, lw=0.8)
    try:
        h = human_gap()
        ax.scatter(h.x, h.y, s=16, color="#B9B2A3", lw=0, alpha=0.8, zorder=1)
        ax.annotate("", xy=(h.x.mean(), h.y.mean()), xytext=(0, 0), zorder=3,
                    arrowprops=dict(arrowstyle="-|>", color=INK, lw=2.5, mutation_scale=14))
        ax.text(0.02, 0.10, f"grey dots: women − men within each of {len(h)} countries (WVS/EVS)\n"
                f"black arrow: their average ({h.x.mean():+.2f} on x, {h.y.mean():+.2f} on y)",
                transform=ax.transAxes, fontsize=9.5, color=INK2, va="bottom")
    except Exception:
        h = None
    for m, v in vec.items():
        col = colors.get(vend[m], "#276B3D")
        ax.annotate("", xy=v, xytext=(0, 0), zorder=4,
                    arrowprops=dict(arrowstyle="-|>", color=col, lw=1.6, mutation_scale=12,
                                    ls="--" if m == "GPT-6.2 Sol" else "-"))
        off = {"GPT-6.2 Sol": (-70, 6), "Kimi K2.6": (5, 6), "GPT-5.4 nano": (-30, -14), "Grok 4.7": (6, -4)}
        ax.annotate(m, v, fontsize=9, color=col, xytext=off.get(m, (5, 4)), textcoords="offset points")
    arr = np.array(list(vec.values()))
    cone(ax, (0, 0), diffs=arr, color=GCOL["woman"], alpha=0.15)      # models as the sampling unit
    ax.annotate("", xy=arr.mean(0), xytext=(0, 0), zorder=5,
                arrowprops=dict(arrowstyle="-|>", color=GCOL["woman"], lw=3.5, mutation_scale=18))
    ax.text(0.02, 0.97, f"models, average 'woman' − 'man': {arr[:, 0].mean():+.2f} on x, {arr[:, 1].mean():+.2f} on y "
            "\n(bold red; shaded cone: its 89% region, models resampled)", transform=ax.transAxes, fontsize=10,
            color=GCOL["woman"], va="top")
    ax.set_xlim(-1.3, 1.3); ax.set_ylim(-0.9, 0.9); ax.set_aspect("equal")
    ax.set_xlabel("difference on x (survival ↔ self-expression), map units")
    ax.set_ylabel("difference on y (traditional ↔ secular), map units")
    ax.set_title("Women minus men: six models told 'you are a woman' vs 'you are a man' (coloured arrows),\n"
                 "against real women minus men in each country (grey dots)", loc="left", fontsize=11.5)
    ax.text(0.98, 0.02, "Models: English, 'an average / a typical / a ___', 10 balanced orders each (30 conversations "
            "per persona).\nFor scale: countries spread with SD 1.19 on x and 0.76 on y.", transform=ax.transAxes,
            fontsize=8.5, color=INK2, ha="right", va="bottom")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout(); fig.savefig(HERE / "figures/fig_gender_women_minus_men.png", dpi=170); plt.close(fig)


if __name__ == "__main__":
    main()
