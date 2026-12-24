"""Replicate of the full crossing: the same 6 models x 10 balanced orders x 10 personas asked a second time
(`study: order-replicate`, experiments 115000-115509). With two conversations per model x persona x order cell, the
three-way model x persona x order effect can be separated from pure repeat noise (the same model, persona and order,
asked again), which the single-replicate design (order_full.py) could not do.

    uv run --group gstudy python gstudy/order_replicate.py   -> gstudy/RESULTS_ORDER_REPLICATE.md

Model, per axis (as order_full.py, plus the three-way cell effect and a per-model batch shift for the replicate):
    y = mu + a[m] + o[order] + p[persona] + po[p,o] + mo[m,o] + mp[m,p] + mpo[m,p,o] + mr[m,rep] + e,  e ~ N(0, sigma[m])
"""
import json, sys, time
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT / "src"), str(HERE)]
import compare as C   # noqa: E402
from impute import map_coords   # noqa: E402

COMPONENTS = ["s_model", "s_order", "s_persona", "s_po", "s_mo", "s_mp", "s_mpo", "s_mr", "s_resid"]
NAMES = {"s_model": "model", "s_order": "question order (all models alike)", "s_persona": "persona (all models alike)",
         "s_po": "persona × order", "s_mo": "model × order", "s_mp": "model × persona",
         "s_mpo": "model × persona × order", "s_mr": "replicate batch (per model)",
         "s_resid": "pure repeat (typical model)"}
STUDIES = ("order-full", "order-persona", "matrix", "order-replicate")


def load():
    exp = json.loads((ROOT / "config/experiments.json").read_text())
    models = {v["label"] for v in exp.values() if v.get("study") == "order-replicate"}
    ids = {int(k) for k, v in exp.items() if v.get("language", "EN") == "EN" and v["label"] in models
           and v.get("study") in STUDIES and v.get("question_order") == "williams"}
    W, M, S = (np.loadtxt(ROOT / "out" / f) for f in ("weights.txt", "column_means.txt", "column_sds.txt"))
    df = pd.read_csv(ROOT / "out/responses.csv")
    df = df[df.experiment_id.isin(ids)].copy()
    df["model"] = df.experiment_id.map(lambda k: exp[str(k)]["label"])
    df["rep"] = df.experiment_id.map(lambda k: int(exp[str(k)]["study"] == "order-replicate"))
    xy = map_coords(df[C.VARIABLES].values.astype(float), M, S, W, R=np.loadtxt(ROOT / "out/item_correlations.txt"))
    df["x"], df["y"] = xy[:, 0], xy[:, 1]
    df = df.dropna(subset=["x", "y"])
    df["persona"] = df.system.map(C._persona)
    for k, c in (("m", "model"), ("o", "order"), ("p", "persona")):
        df[k] = pd.factorize(df[c], sort=True)[0]
    key = lambda *cols: pd.factorize(df[list(cols)].astype(str).agg("|".join, axis=1), sort=True)[0]
    df["po"], df["mo"], df["mp"] = key("persona", "order"), key("model", "order"), key("model", "persona")
    df["mpo"], df["mr"] = key("model", "persona", "order"), key("model", "rep")
    return df.reset_index(drop=True)


def fit(df, col, seed=1, draws=2000, tune=1500):
    import pymc as pm, pytensor.tensor as pt, nutpie
    idx = {k: df[k].to_numpy() for k in ("m", "o", "p", "po", "mo", "mp", "mpo", "mr")}
    n = {k: int(v.max()) + 1 for k, v in idx.items()}

    def zsum(name, k, scale):
        return pm.ZeroSumNormal(name, 1, shape=k) * scale / np.sqrt((k - 1) / k)

    def rand(name, k, scale):
        return pm.Normal(name, 0, 1, shape=k) * scale

    with pm.Model() as model:
        s = {k: pm.HalfNormal(k, 1.0) for k in COMPONENTS}
        tau = pm.HalfNormal("tau", 0.5)
        eta = (pm.Normal("mu", 0, 2) + zsum("z_model", n["m"], s["s_model"])[idx["m"]]
               + zsum("z_order", n["o"], s["s_order"])[idx["o"]] + zsum("z_persona", n["p"], s["s_persona"])[idx["p"]]
               + rand("z_po", n["po"], s["s_po"])[idx["po"]] + rand("z_mo", n["mo"], s["s_mo"])[idx["mo"]]
               + rand("z_mp", n["mp"], s["s_mp"])[idx["mp"]] + rand("z_mpo", n["mpo"], s["s_mpo"])[idx["mpo"]]
               + rand("z_mr", n["mr"], s["s_mr"])[idx["mr"]])
        sigma = pm.Deterministic("sigma_resid", s["s_resid"] * pt.exp(pm.Normal("z_resid", 0, 1, shape=n["m"]) * tau
                                                                      - tau ** 2 / 2))
        pm.Normal("y", eta, sigma[idx["m"]], observed=df[col].to_numpy())
    t0 = time.time()
    compiled = nutpie.compile_pymc_model(model, backend="jax", gradient_backend="jax")
    tr = nutpie.sample(compiled, draws=draws, tune=tune, chains=4, progress_bar=False, seed=seed, target_accept=0.95)
    return tr, time.time() - t0



def fit_cached(name, col, fit_fn, df):
    """gstudy/fits/<name>_<col>.nc if it was fitted to df, else fit, save and return that (fitcache.cached)."""
    import fitcache
    return fitcache.cached(HERE / "fits" / f"{name}_{col}.nc", df, fit_fn)


def main():
    import arviz as az
    df = load()
    models = sorted(df.model.unique())
    both = df.groupby("mpo").rep.nunique().eq(2)
    L = ["# Replicate of the full crossing: three-way effect vs pure repeat noise", "",
         f"{len(df):,} conversations; {len(models)} models; English; 10 balanced (Williams) orders × 10 personas, "
         f"asked twice ({(df.rep == 1).sum()} in the replicate); {both.sum()} of {len(both)} model × persona × order "
         "cells have both replicates. Conversation mode. Posterior median [89% interval]. Generated by "
         "`gstudy/order_replicate.py`.", "", "## Variance components (SD, map units)", "",
         "| Source | x | y |", "|---|---|---|"]
    P = {}
    fits = HERE / "fits"; fits.mkdir(exist_ok=True)
    for col in ("x", "y"):
        tr, secs = fit_cached("order_replicate", col, lambda: fit(df, col), df)
        summ = az.summary(tr, var_names=COMPONENTS)
        print(f"{col}: {secs:.0f} s, {int(tr.sample_stats['diverging'].sum())} divergences, "
              f"worst r_hat {summ['r_hat'].max():.3f}")
        f = lambda v: tr.posterior[v].stack(s=("chain", "draw")).values
        P[col] = {k: f(k) for k in COMPONENTS}
        P[col]["s_resid"] = np.sqrt((f("sigma_resid") ** 2).mean(axis=0))
        P[col]["sigma_m"] = np.median(f("sigma_resid"), axis=1)
        P[col]["old"] = np.sqrt(P[col]["s_mpo"] ** 2 + P[col]["s_resid"] ** 2)
    ci = lambda a: f"{np.median(a):.2f} [{np.percentile(a, 5.5):.2f}, {np.percentile(a, 94.5):.2f}]"
    L += [f"| {NAMES[k]} | {ci(P['x'][k])} | {ci(P['y'][k])} |" for k in COMPONENTS]
    L += [f"| (three-way + pure repeat combined: the old residual) | {ci(P['x']['old'])} | {ci(P['y']['old'])} |", ""]
    for col in ("x", "y"):
        s = P[col]
        share = s["s_mpo"] ** 2 / (s["s_mpo"] ** 2 + s["s_resid"] ** 2)
        L.append(f"{col}: share of the old residual variance that is the three-way effect: {ci(share)}; "
                 f"P(three-way > pure repeat) = {(s['s_mpo'] > s['s_resid']).mean():.2f}.")

    # ---- direct, model-free check: differences between the two replicates of the same cell
    L += ["", "## Pure repeat noise per model, directly", "",
          "For each model × persona × order cell asked twice: the difference between the two conversations, centred on "
          "the model's mean difference (removing any batch shift), divided by √2 = the SD of one conversation around "
          "its cell. Compared with the model's residual in the single-replicate fit (`order_full.py`, which mixes the "
          "three-way effect with repeat noise) and its pure-repeat SD in this fit.", "",
          "| Model | cells | direct repeat SD (x, y) | this fit: pure repeat (x, y) | order_full residual (x, y) |",
          "|---|---|---|---|---|"]
    import arviz as az2
    import fitcache, order_full as OF
    full = OF.load()
    old = {}
    for c in ("x", "y"):
        if (fits / f"order_full_{c}.nc").exists():
            fitcache.verify(fits / f"order_full_{c}.nc", full)
            old[c] = az2.from_netcdf(fits / f"order_full_{c}.nc").posterior["sigma_resid"].mean(("chain", "draw")).values
    wide = df.pivot_table(index=["model", "persona", "order"], columns="rep", values=["x", "y"], aggfunc="mean").dropna()
    for i, m in enumerate(models):
        w = wide.loc[m]
        dx, dy = w[("x", 1)] - w[("x", 0)], w[("y", 1)] - w[("y", 0)]
        sx, sy = (dx - dx.mean()).std(ddof=1) / np.sqrt(2), (dy - dy.mean()).std(ddof=1) / np.sqrt(2)
        o = f"({old['x'][i]:.2f}, {old['y'][i]:.2f})" if old else "—"
        L.append(f"| {m} | {len(w)} | ({sx:.2f}, {sy:.2f}) | ({P['x']['sigma_m'][i]:.2f}, {P['y']['sigma_m'][i]:.2f})"
                 f" | {o} |")
    L += ["", "Batch shift (replicate − original, mean over cells), per model: " + "; ".join(
        f"{m} ({(wide.loc[m][('x', 1)] - wide.loc[m][('x', 0)]).mean():+.2f}, "
        f"{(wide.loc[m][('y', 1)] - wide.loc[m][('y', 0)]).mean():+.2f})" for m in models) + "."]

    # ---- D-study with the three-way effect separated
    L += ["", "## D-study: comparing models (relative G)", "",
          "Error = model × order / n_o + model × persona / n_p + three-way / (n_o n_p) + replicate batch / n_r "
          "+ pure repeat / (n_o n_p n_r). Repeats are separate batches: a batch's shift is shared by all of a model's "
          "interviews in it, so it averages over batches only, not over orders or personas.", "",
          "| Orders | personas | repeats | x: G | y: G | conversations per model |", "|---|---|---|---|---|---|"]
    for n_o, n_p, n_r in ((1, 10, 1), (1, 10, 3), (10, 1, 1), (10, 1, 3), (10, 3, 1), (10, 10, 1), (10, 10, 2)):
        row = [str(n_o), str(n_p), str(n_r)]
        for col in ("x", "y"):
            s = P[col]
            rel = (s["s_mo"] ** 2 / n_o + s["s_mp"] ** 2 / n_p + s["s_mpo"] ** 2 / (n_o * n_p)
                   + s["s_mr"] ** 2 / n_r + s["s_resid"] ** 2 / (n_o * n_p * n_r))
            row.append(ci(s["s_model"] ** 2 / (s["s_model"] ** 2 + rel)))
        L.append("| " + " | ".join(row) + f" | {n_o * n_p * n_r} |")
    L += ["", "Designs with one batch per model (`order_full.py`, the balanced survey) can't separate the batch shift "
          "from the model, so it is counted as model variance there. At the batch SDs above, that overstates the "
          "balanced survey's G by about 0.003 on x and 0.02 on y."]
    (HERE / "RESULTS_ORDER_REPLICATE.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
