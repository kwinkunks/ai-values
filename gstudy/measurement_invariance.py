"""Measurement invariance: do the 10 items hang together for LLMs the way they do for people, and do the same two
dimensions (traditional–secular, survival–self-expression) appear?

Compares item correlation structures at two levels:
  between units   item means across models (English, standard order, ~105 models)  vs  across countries (WVS/EVS)
  within units    conversation-to-conversation variation within each model         vs  person-to-person within each country
Observed answers only (no imputation: the imputation uses the human item correlations and would bias this test).

Tests: similarity of the correlation matrices (correlation of off-diagonal elements, RMSD); the same 2-component
PCA on each, rotated to the human solution (orthogonal Procrustes), and Tucker's congruence per dimension (≥ 0.95 the
same dimension, 0.85–0.94 fair similarity, below that not the same); variance explained by two components; and
whether each item loads on the axis it belongs to in the human solution.

    uv run --group gstudy python gstudy/measurement_invariance.py
        -> gstudy/RESULTS_MEASUREMENT_INVARIANCE.md, gstudy/figures/fig_measurement_invariance.png
Needs the licensed WVS/EVS files for the human matrices (cached to gstudy/figures/_human_item_corr.npz, git-ignored).
"""
import sys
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

V = C.VARIABLES
SHORT = {"F063": "God", "Y003": "child qual.", "F120": "abortion", "G006": "pride", "E018": "authority",
         "Y002": "goals", "A008": "happiness", "F118": "homosex.", "E025": "petition", "A165": "trust"}
TRAD = ["F063", "Y003", "F120", "G006", "E018"]        # traditional–secular items (human solution)
SURV = ["Y002", "A008", "F118", "E025", "A165"]        # survival–self-expression items
INK, INK2, RULE = "#2B2A27", "#6B675E", "#D9D4C7"


def human_matrices():
    cache = HERE / "figures/_human_item_corr.npz"
    if cache.exists():
        z = np.load(cache)
        return z["between"], z["within"], z["individual"], int(z["n_countries"])
    import compute_weights as CW
    dx = CW.load_ivs()
    X = dx[["S003"] + V].astype(float)
    between = X.groupby("S003")[V].mean().corr().to_numpy()
    within = (X[V] - X.groupby("S003")[V].transform("mean")).corr().to_numpy()
    individual = X[V].corr().to_numpy()
    n = X.S003.nunique()
    np.savez(cache, between=between, within=within, individual=individual, n_countries=n)
    return between, within, individual, n


def llm_matrices():
    import phase1 as P1
    df = P1.load(impute=False)                          # observed answers; complete-case positions
    # use all conversations with observed item answers (pairwise), not only complete ones
    import json
    exp = json.loads((ROOT / "config/experiments.json").read_text())
    raw = C.load_responses(latest_only=False)
    g = lambda k, f, d=None: exp.get(str(k), {}).get(f, d)
    raw = raw[(raw.experiment_id.map(lambda k: g(k, "language", "EN")) == "EN")
              & (raw.experiment_id.map(lambda k: g(k, "persona", "en")) == "en")].copy()
    raw["model"] = raw.experiment_id.map(lambda k: g(k, "label"))
    raw = raw.dropna(subset=["model"])
    X = raw[["model"] + V].copy()
    for v in V:
        X[v] = X[v].astype(float)
    between = X.groupby("model")[V].mean().corr().to_numpy()
    within = (X[V] - X.groupby("model")[V].transform("mean")).corr().to_numpy()
    return between, within, X.model.nunique(), len(X)


def loadings(R, k=2):
    w, v = np.linalg.eigh(R)
    idx = np.argsort(w)[::-1][:k]
    return v[:, idx] * np.sqrt(w[idx]), w[idx].sum() / len(R)


def varimax(L, iters=100, tol=1e-8):
    p, k = L.shape; Rm = np.eye(k); d = 0
    for _ in range(iters):
        Lr = L @ Rm
        u, s, vt = np.linalg.svd(L.T @ (Lr ** 3 - Lr @ np.diag((Lr ** 2).sum(0)) / p))
        Rm = u @ vt
        if s.sum() < d * (1 + tol):
            break
        d = s.sum()
    return L @ Rm


def procrustes(L, target):
    u, _, vt = np.linalg.svd(L.T @ target)
    return L @ (u @ vt)


def tucker(a, b):
    return float(a @ b / np.sqrt((a @ a) * (b @ b)))


def offdiag(R):
    return R[np.triu_indices(len(R), 1)]


def main():
    hb, hw, hi, nc = human_matrices()
    lb, lw, nm, nconv = llm_matrices()
    # human reference solution: the project's own (the S017-weighted item correlations of the map, varimax), oriented
    # to match the projection weights in out/weights.txt (column 0 = map x, column 1 = map y)
    Lh = varimax(loadings(np.loadtxt(ROOT / "out/item_correlations.txt"))[0])
    Wp = np.loadtxt(ROOT / "out/weights.txt")
    if abs(np.corrcoef(Lh[:, 0], Wp[:, 0])[0, 1]) < abs(np.corrcoef(Lh[:, 1], Wp[:, 0])[0, 1]):
        Lh = Lh[:, ::-1]
    Lh = Lh * np.sign([np.corrcoef(Lh[:, j], Wp[:, j])[0, 1] for j in range(2)])
    mats = {"humans: individuals (pooled)": hi, "humans: between countries": hb, "humans: within countries": hw,
            "LLMs: between models": lb, "LLMs: within models": lw}
    L = ["# Measurement invariance: do the items hang together for LLMs as for people?", "",
         f"Humans: WVS/EVS individuals ({nc} countries). LLMs: {nm} models, {nconv:,} conversations (English, generic "
         "personas, standard order, all runs), observed answers only (no imputation). Generated by "
         "`gstudy/measurement_invariance.py`.", "",
         "Reference: the project's own human solution (the map's S017-weighted item correlations, varimax), "
         "oriented as in the projection weights: component 1 = map x (labelled survival–self-expression), component 2 = "
         "map y (labelled traditional–secular). Congruence after rotating each solution to it (orthogonal Procrustes): "
         "≥ 0.95 the same dimension, 0.85–0.94 fair similarity, < 0.85 not the same.", "",
         "**Note on the axes.** The map follows the WVS's own recipe for its two scores, a PCA of individual respondents. "
         "In that solution the items do not split along Inglehart–Welzel's textbook groupings: map x is driven by "
         "homosexuality, abortion, God (−), child qualities, petition, trust and goals; map y mainly by national pride, "
         "happiness and authority (see the loadings below). The textbook groupings are closer to the structure between "
         "countries (`src/country_level_map.py`). This affects how the axes should be described, not the G-study "
         "results.", "",
         "| Correlation matrix | similarity to human individuals (r of correlations) | RMSD | variance in 2 components | "
         "congruence: map x | congruence: map y |", "|---|---|---|---|---|---|"]
    sol = {}
    for name, R in mats.items():
        Lr, ve = loadings(R)
        Lr = procrustes(Lr, Lh)
        sol[name] = Lr
        r = np.corrcoef(offdiag(R), offdiag(hi))[0, 1]
        rmsd = np.sqrt(np.mean((offdiag(R) - offdiag(hi)) ** 2))
        L.append(f"| {name} | {r:.2f} | {rmsd:.2f} | {ve:.0%} | {tucker(Lr[:, 0], Lh[:, 0]):.2f} | "
                 f"{tucker(Lr[:, 1], Lh[:, 1]):.2f} |")
    # like-for-like comparisons
    L += ["", "Like-for-like (same level):", ""]
    for a, b in (("LLMs: between models", "humans: between countries"), ("LLMs: within models", "humans: within countries")):
        Ra, Rb = mats[a], mats[b]
        La, Lb2 = procrustes(loadings(Ra)[0], loadings(Rb)[0]), loadings(Rb)[0]
        L.append(f"- {a} vs {b}: r of correlations {np.corrcoef(offdiag(Ra), offdiag(Rb))[0, 1]:.2f}; congruence "
                 f"{tucker(La[:, 0], Lb2[:, 0]):.2f} and {tucker(La[:, 1], Lb2[:, 1]):.2f} (first and second "
                 "component, rotated to the human solution at that level).")
    # does each item load on its own axis?
    L += ["", "## Item loadings after rotation to the human solution", "",
          "'Textbook axis' = Inglehart–Welzel's grouping of the item.", "",
          "| Item | textbook axis | humans (project solution): x / y | LLMs between models: x / y | LLMs within models: x / y |",
          "|---|---|---|---|---|"]
    for i, v in enumerate(V):
        ax = "trad–secular" if v in TRAD else "survival–self-expr."
        L.append(f"| {v} {SHORT[v]} | {ax} | {Lh[i, 0]:+.2f} / {Lh[i, 1]:+.2f} | "
                 f"{sol['LLMs: between models'][i, 0]:+.2f} / {sol['LLMs: between models'][i, 1]:+.2f} | "
                 f"{sol['LLMs: within models'][i, 0]:+.2f} / {sol['LLMs: within models'][i, 1]:+.2f} |")
    (HERE / "RESULTS_MEASUREMENT_INVARIANCE.md").write_text("\n".join(L) + "\n")

    # ---- figure: correlation heatmaps (items ordered by human axis) and loading maps
    order = [V.index(v) for v in TRAD + SURV]
    labs = [SHORT[V[i]] for i in order]
    plt.rcParams.update({"font.family": ["Palatino", "DejaVu Sans"], "font.size": 10})
    show = ["humans: between countries", "LLMs: between models", "humans: within countries", "LLMs: within models"]
    fig = plt.figure(figsize=(16, 10.5))
    gs = fig.add_gridspec(2, 3, width_ratios=[1, 1, 1.15], hspace=0.45, wspace=0.3)
    for j, name in enumerate(show):
        ax = fig.add_subplot(gs[j // 2, j % 2])
        R = mats[name][np.ix_(order, order)].copy(); np.fill_diagonal(R, np.nan)
        im = ax.imshow(R, cmap="RdBu_r", vmin=-0.8, vmax=0.8)
        ax.set_xticks(range(10), labs, rotation=60, ha="right", fontsize=8.5); ax.set_yticks(range(10), labs, fontsize=8.5)
        ax.axhline(4.5, color=INK, lw=0.8); ax.axvline(4.5, color=INK, lw=0.8)
        ax.set_title(name, loc="left", fontsize=10.5)
    cax = fig.add_axes([0.13, 0.015, 0.35, 0.015])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    cb.set_label("item correlation (diagonal blank)")
    for r, (name, col) in enumerate((("LLMs: between models", "#B5654A"), ("LLMs: within models", "#284F8C"))):
        ax = fig.add_subplot(gs[r, 2])
        ax.axhline(0, color=RULE, lw=0.6); ax.axvline(0, color=RULE, lw=0.6)
        Lr = sol[name]
        for i, v in enumerate(V):
            ax.annotate("", xy=Lr[i], xytext=Lh[i], arrowprops=dict(arrowstyle="-|>", color=col, lw=1, alpha=0.7))
            ax.plot(*Lh[i], "o", ms=5, color=INK2)
            ax.annotate(SHORT[v], Lh[i], fontsize=8, color=INK2, xytext=(3, 3), textcoords="offset points")
        ax.set_xlim(-1, 1); ax.set_ylim(-1, 1); ax.set_aspect("equal")
        ax.set_xlabel("loading on map x"); ax.set_ylabel("loading on map y")
        ax.set_title(f"Item loadings: humans (grey) → {name.split(': ')[1]} (arrowheads)", loc="left", fontsize=10.5)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    fig.suptitle("Do the ten items hang together for LLMs as for people? Item correlations (left; items grouped by "
                 "Inglehart–Welzel's textbook axes) and loadings rotated to the human solution (right)", x=0.01, ha="left", fontsize=12)
    fig.savefig(HERE / "figures/fig_measurement_invariance.png", dpi=160, bbox_inches="tight"); plt.close(fig)
    print("\n".join(L))


if __name__ == "__main__":
    main()
