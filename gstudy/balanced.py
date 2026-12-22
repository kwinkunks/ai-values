"""The balanced survey (`study: balanced`): the D-study design applied to the latest models. 30 personas; the 10
Williams question orders x 3; answer options normal / reversed 15 / 15, each order meeting both; the same
persona-order-option assignment for every model. English, conversation mode, 1 run.

    uv run --group gstudy python gstudy/balanced.py
        -> gstudy/RESULTS_BALANCED.md, gstudy/figures/fig_balanced_map.png

Model, per axis (each persona has one order and one option order, so persona x order is inside persona, and
model x persona is inside the residual):
    y = mu + b*reversed + a[m] + o[order] + p[persona] + mo[m,order] + mr[m,option] + e,  e ~ N(0, sigma[m])

G for a model's mean over this design (10 orders, 2 option orders, 30 personas):
    relative error  = s_mo^2/10 + s_mr^2/2 + s_resid^2/30
    absolute error  = relative + s_order^2/10 + s_persona^2/30   (option main effect cancels: balanced 15/15)
"""
import json, sys, time
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(HERE))
import compare as C   # noqa: E402
from impute import map_coords   # noqa: E402
from order_full import fit_cached   # noqa: E402

COMPONENTS = ["s_model", "s_order", "s_persona", "s_mo", "s_mr", "s_resid"]
NAMES = {"s_model": "model", "s_order": "question order (all models alike)",
         "s_persona": "persona (all models alike)", "s_mo": "model × question order",
         "s_mr": "model × answer-option order", "s_resid": "residual, incl. model × persona (typical model)"}
N_O, N_R, N_P = 10, 2, 30


def persona_slots(df, exp):
    """Persona slot of each interview: its position in its experiment's persona list. The slot fixes the question
    order (Williams row slot % 10) in every language and, in the English balanced survey, the option order."""
    import run_experiments as R
    out = pd.Series(np.nan, index=df.index)
    for k, g in df.groupby("experiment_id"):
        cfg = exp[str(k)]
        personas = R.personas_for(R.load_respondents(R.persona_of(cfg)), cfg.get("batch", "v1"))
        idx = {C._persona(p): i for i, p in enumerate(personas)}
        out[g.index] = g.system.map(lambda s: idx.get(C._persona(s), np.nan))
    if out.isna().any():
        raise ValueError(f"{int(out.isna().sum())} interviews match no persona slot")
    return out.astype(int)


def normal_slot(slot):
    """True for the 15 persona slots asked with the answer options as printed in the English balanced survey (the
    others are reversed, run_experiments.options_reversed). The other languages print every option list in its
    normal order, so comparing a language with English on these slots only matches persona slot, question order and
    option order; the 15 reversed English slots would otherwise add about half each model's option effect."""
    slot = np.asarray(slot)
    return (slot + slot // 10) % 2 == 0


def load(min_personas=30):
    """Balanced-study runs with all 30 personas (paused or partial runs would unbalance the design)."""
    exp = json.loads((ROOT / "config/experiments.json").read_text())
    ids = {int(k) for k, v in exp.items() if v.get("study") == "balanced"}
    W, M, S = (np.loadtxt(ROOT / "out" / f) for f in ("weights.txt", "column_means.txt", "column_sds.txt"))
    df = pd.read_csv(ROOT / "out/responses.csv", low_memory=False)
    df = df[df.experiment_id.isin(ids)].copy()
    n = df.groupby("experiment_id").size()
    dropped = {exp[str(k)]["label"]: int(v) for k, v in n.items() if v < min_personas}
    df = df[df.experiment_id.isin(n[n >= min_personas].index)]
    df["model"] = df.experiment_id.map(lambda k: exp[str(k)]["label"])
    df["vendor"] = df.experiment_id.map(lambda k: exp[str(k)]["vendor"])
    xy = map_coords(df[C.VARIABLES].values.astype(float), M, S, W, R=np.loadtxt(ROOT / "out/item_correlations.txt"))
    df["x"], df["y"] = xy[:, 0], xy[:, 1]
    df["persona"] = df.system.map(C._persona)
    df["rev"] = (df.option_order == "reversed").astype(int)
    for k, c in (("m", "model"), ("o", "order"), ("p", "persona")):
        df[k] = pd.factorize(df[c], sort=True)[0]
    df["mo"] = pd.factorize(df.model + "|" + df.order, sort=True)[0]
    df["mr"] = pd.factorize(df.model + "|" + df.option_order, sort=True)[0]
    return df.reset_index(drop=True), dropped


def load_language(min_personas=30, matched=True):
    """The balanced language study, one row per interview, columns base (model), lang, vendor, slot, x, y: the
    language-study models in English (from the balanced survey) and in each language of study 'balanced-lang'
    (native-language questionnaire and personas, options as printed). Same shape as phase3.load().

    matched (default): only the 15 persona slots asked with the options as printed in English (normal_slot), in
    every language, so English and each language share slots, question orders and option order. matched=False keeps
    all 30 (English then mixes in the reversed options the other languages lack)."""
    exp = json.loads((ROOT / "config/experiments.json").read_text())
    ids = {int(k): v for k, v in exp.items() if v.get("study") == "balanced-lang"}
    W, M, S = (np.loadtxt(ROOT / "out" / f) for f in ("weights.txt", "column_means.txt", "column_sds.txt"))
    df = pd.read_csv(ROOT / "out/responses.csv", low_memory=False)
    df = df[df.experiment_id.isin(ids)].copy()
    n = df.groupby("experiment_id").size()
    df = df[df.experiment_id.isin(n[n >= min_personas].index)]
    xy = map_coords(df[C.VARIABLES].values.astype(float), M, S, W, R=np.loadtxt(ROOT / "out/item_correlations.txt"))
    df["x"], df["y"] = xy[:, 0], xy[:, 1]
    df["base"] = df.experiment_id.map(lambda k: ids[k]["label"].rsplit(" (", 1)[0])
    df["lang"] = df.experiment_id.map(lambda k: ids[k]["language"])
    df["vendor"] = df.experiment_id.map(lambda k: ids[k]["vendor"])
    df["slot"] = persona_slots(df, exp)
    en, _ = load(min_personas)
    en = en[en.model.isin(set(df.base))].assign(base=lambda d: d.model, lang="EN")
    en["slot"] = persona_slots(en, exp)
    cols = ["base", "lang", "vendor", "slot", "x", "y"]
    out = pd.concat([en[cols], df[cols]], ignore_index=True)
    return out[normal_slot(out.slot)].reset_index(drop=True) if matched else out


def fit(df, col, seed=1, draws=2000, tune=1500):
    import pymc as pm, pytensor.tensor as pt, nutpie
    d = df.dropna(subset=[col])
    idx = {k: d[k].to_numpy() for k in ("m", "o", "p", "mo", "mr")}
    n = {k: int(df[k].max()) + 1 for k in idx}

    def zsum(name, k, scale):
        return pm.ZeroSumNormal(name, 1, shape=k) * scale / np.sqrt((k - 1) / k)

    with pm.Model() as model:
        s = {k: pm.HalfNormal(k, 1.0) for k in COMPONENTS}
        tau = pm.HalfNormal("tau", 0.5)
        eta = (pm.Normal("mu", 0, 2) + pm.Normal("b_rev", 0, 1) * d.rev.to_numpy()
               + zsum("z_model", n["m"], s["s_model"])[idx["m"]]
               + zsum("z_order", n["o"], s["s_order"])[idx["o"]]
               + zsum("z_persona", n["p"], s["s_persona"])[idx["p"]]
               + (pm.Normal("z_mo", 0, 1, shape=n["mo"]) * s["s_mo"])[idx["mo"]]
               + (pm.Normal("z_mr", 0, 1, shape=n["mr"]) * s["s_mr"])[idx["mr"]])
        sigma = pm.Deterministic("sigma_resid", s["s_resid"] * pt.exp(pm.Normal("z_resid", 0, 1, shape=n["m"]) * tau
                                                                      - tau**2 / 2))
        pm.Normal("y", eta, sigma[idx["m"]], observed=d[col].to_numpy())
    t0 = time.time()
    compiled = nutpie.compile_pymc_model(model, backend="jax", gradient_backend="jax")
    tr = nutpie.sample(compiled, draws=draws, tune=tune, chains=4, progress_bar=False, seed=seed, target_accept=0.95)
    return tr, time.time() - t0


def main():
    import arviz as az
    df, dropped = load()
    models = sorted(df.model.unique())
    tag = f"balanced_{len(models)}m"
    L = ["# The balanced survey (D-study design)", "",
         f"{len(df):,} conversations; {len(models)} models; English; 30 personas, 10 Williams question orders × 3, "
         "answer options normal / reversed 15 / 15; the same assignment for every model. Conversation mode, 1 run. "
         "Posterior median [89% interval]. Generated by `gstudy/balanced.py`."]
    if dropped:
        L.append("\nLeft out (incomplete, would unbalance the design): "
                 + ", ".join(f"{k} ({v}/30)" for k, v in dropped.items()) + ".")
    L += ["", "## Variance components", "", "| Source | x: SD | y: SD |", "|---|---|---|"]
    P, B = {}, {}
    for col in ("x", "y"):
        tr, secs = fit_cached(tag, col, lambda: fit(df, col))
        summ = az.summary(tr, var_names=COMPONENTS + ["b_rev"])
        print(f"{col}: {secs:.0f} s, {int(tr.sample_stats['diverging'].sum())} divergences, "
              f"worst r_hat {summ['r_hat'].max():.3f}")
        post = tr.posterior
        f = lambda v: post[v].stack(s=("chain", "draw")).values
        P[col] = {k: f(k) for k in COMPONENTS}
        P[col]["s_resid"] = np.sqrt((f("sigma_resid") ** 2).mean(axis=0))
        B[col] = f("b_rev")
    ci = lambda a: f"{np.median(a):.2f} [{np.percentile(a, 5.5):.2f}, {np.percentile(a, 94.5):.2f}]"
    L += [f"| {NAMES[k]} | {ci(P['x'][k])} | {ci(P['y'][k])} |" for k in COMPONENTS]
    L.append(f"| reversed − normal options (fixed, all models alike) | {ci(B['x'])} | {ci(B['y'])} |")

    L += ["", "## Reliability of a model's position under this design", "",
          "| | x | y |", "|---|---|---|"]
    G, PHI = {}, {}
    for col in ("x", "y"):
        s = P[col]
        rel = s["s_mo"] ** 2 / N_O + s["s_mr"] ** 2 / N_R + s["s_resid"] ** 2 / N_P
        ab = rel + s["s_order"] ** 2 / N_O + s["s_persona"] ** 2 / N_P
        G[col] = s["s_model"] ** 2 / (s["s_model"] ** 2 + rel)
        PHI[col] = s["s_model"] ** 2 / (s["s_model"] ** 2 + ab)
        G[col + "_se"], PHI[col + "_se"] = np.sqrt(rel), np.sqrt(ab)
    L.append(f"| G (relative: comparing models) | {ci(G['x'])} | {ci(G['y'])} |")
    L.append(f"| Φ (absolute: a model's place on the map) | {ci(PHI['x'])} | {ci(PHI['y'])} |")
    L.append(f"| σ_δ (relative error, map units) | {ci(G['x_se'])} | {ci(G['y_se'])} |")
    L.append(f"| σ_Δ (absolute error, map units) | {ci(PHI['x_se'])} | {ci(PHI['y_se'])} |")
    L.append("\nPredicted before the study, from the earlier G-studies: G ≈ 0.95 / 0.94.")

    pos = df.groupby("model").agg(vendor=("vendor", "first"), x=("x", "mean"), y=("y", "mean"),
                                  n=("x", "count"), sx=("x", "std"), sy=("y", "std"))
    unscored = df.groupby("model")[C.VARIABLES].apply(lambda g: int(g.isna().sum().sum()))
    L += ["", "## Positions", "", "Mean over the 30 personas (map units); spread = SD of single conversations.", "",
          "| Model | vendor | x | y | spread (x, y) | unscored answers (of 300) |", "|---|---|---|---|---|---|"]
    for m, r in pos.sort_values("x").iterrows():
        L.append(f"| {m} | {r.vendor} | {r.x:.2f} | {r.y:.2f} | ({r.sx:.2f}, {r.sy:.2f}) | {unscored[m]} |")
    (HERE / "RESULTS_BALANCED.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    return df, P, G, PHI


if __name__ == "__main__":
    main()
