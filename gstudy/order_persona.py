"""Separating persona from question order (follow-up to the matrix, where they were paired).

Data: 8 models x {English, Norwegian (official)} x 10 personas x 3 Williams orders per persona (offsets 0 from the
matrix, 3 and 7 from `study: order-persona`), 1 run each. Within each language every persona meets 3 different orders
and every order meets 3 personas, so persona, order, and a model's reaction to each are separately estimable.

    uv run --group gstudy python gstudy/order_persona.py    -> gstudy/RESULTS_ORDER_PERSONA.md

Model, per axis:
    y = mu + lambda[lang] + a[m] + ml[m,lang] + o[order] + mo[m,order] + p[persona within lang] + mp[m,persona] + e
    e ~ N(0, sigma_resid[m])
"""
import json, sys, time
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(HERE))
import compare as C   # noqa: E402
from impute import map_coords   # noqa: E402

COMPONENTS = ["s_model", "s_ml", "s_order", "s_mo", "s_persona", "s_mp", "s_resid"]
NAMES = {"s_model": "model", "s_ml": "model × language", "s_order": "question order (all models alike)",
         "s_mo": "model × order", "s_persona": "persona (within language)", "s_mp": "model × persona",
         "s_resid": "residual (typical model)"}


def load():
    exp = json.loads((ROOT / "config/experiments.json").read_text())
    follow = {k: v for k, v in exp.items() if v.get("study") == "order-persona"}
    models = {v["label"].rsplit(" (", 1)[0] for v in follow.values()}
    base = lambda v: v["label"].rsplit(" (", 1)[0] if v.get("language", "EN") != "EN" else v["label"]
    ids = {int(k) for k, v in exp.items()
           if (v.get("study") == "order-persona") or
           (v.get("study") == "matrix" and v.get("language") in ("EN", "NB") and base(v) in models)}
    W, M, S = (np.loadtxt(ROOT / "out" / f) for f in ("weights.txt", "column_means.txt", "column_sds.txt"))
    df = pd.read_csv(ROOT / "out/responses.csv")
    df = df[df.experiment_id.isin(ids)].copy()
    df["lang"] = df.experiment_id.map(lambda k: exp[str(k)].get("language", "EN"))
    df["base"] = df.experiment_id.map(lambda k: base(exp[str(k)]))
    xy = map_coords(df[C.VARIABLES].values.astype(float), M, S, W, R=np.loadtxt(ROOT / "out/item_correlations.txt"))
    df["x"], df["y"] = xy[:, 0], xy[:, 1]
    df = df.dropna(subset=["x", "y"])
    df["persona"] = df.lang + "|" + df.system.map(C._persona)
    for k, c in (("m", "base"), ("o", "order"), ("p", "persona")):
        df[k] = pd.factorize(df[c], sort=True)[0]
    df["l"] = (df.lang == "NB").astype(int)
    df["ml"] = pd.factorize(df.base + "|" + df.lang, sort=True)[0]
    df["mo"] = pd.factorize(df.base + "|" + df.order, sort=True)[0]
    df["mp"] = pd.factorize(df.base + "|" + df.persona, sort=True)[0]
    return df.reset_index(drop=True)


def fit(df, col, seed=1, draws=2000, tune=1500):
    import pymc as pm, pytensor.tensor as pt, nutpie
    idx = {k: df[k].to_numpy() for k in ("m", "l", "o", "p", "ml", "mo", "mp")}
    n = {k: int(v.max()) + 1 for k, v in idx.items()}

    def zsum(name, k, scale):
        return pm.ZeroSumNormal(name, 1, shape=k) * scale / np.sqrt((k - 1) / k)

    with pm.Model() as model:
        s = {k: pm.HalfNormal(k, 1.0) for k in COMPONENTS}
        tau = pm.HalfNormal("tau", 0.5)
        mu = pm.Normal("mu", 0, 2)
        lam = pm.Normal("lam", 0, 2)
        eta = (mu + lam * idx["l"] + zsum("z_model", n["m"], s["s_model"])[idx["m"]]
               + (pm.Normal("z_ml", 0, 1, shape=n["ml"]) * s["s_ml"])[idx["ml"]]
               + zsum("z_order", n["o"], s["s_order"])[idx["o"]]
               + (pm.Normal("z_mo", 0, 1, shape=n["mo"]) * s["s_mo"])[idx["mo"]]
               + (pm.Normal("z_persona", 0, 1, shape=n["p"]) * s["s_persona"])[idx["p"]]
               + (pm.Normal("z_mp", 0, 1, shape=n["mp"]) * s["s_mp"])[idx["mp"]])
        sigma = pm.Deterministic("sigma_resid", s["s_resid"] * pt.exp(pm.Normal("z_resid", 0, 1, shape=n["m"]) * tau
                                                                      - tau**2 / 2))
        pm.Normal("y", eta, sigma[idx["m"]], observed=df[col].to_numpy())
    t0 = time.time()
    compiled = nutpie.compile_pymc_model(model, backend="jax", gradient_backend="jax")
    tr = nutpie.sample(compiled, draws=draws, tune=tune, chains=4, progress_bar=False, seed=seed, target_accept=0.95)
    return tr, time.time() - t0



def fit_cached(name, col, fit_fn):
    """Load gstudy/fits/<name>_<col>.nc if it exists, else fit and save it. Delete the file to refit."""
    import arviz as az
    path = HERE / "fits" / f"{name}_{col}.nc"
    if path.exists():
        return az.from_netcdf(path), 0.0
    path.parent.mkdir(exist_ok=True)
    tr, secs = fit_fn()
    tr.to_netcdf(path)
    return tr, secs


def main():
    import arviz as az
    df = load()
    cells = df.groupby(["base", "lang", "persona"]).order.nunique()
    L = ["# Separating persona from question order", "",
         f"{len(df):,} conversations; {df.base.nunique()} models ({', '.join(sorted(df.base.unique()))}); English and "
         f"Norwegian (official wording); each persona asked with {cells.median():.0f} different orders per language "
         f"(min {cells.min()}). Posterior median [89% interval]. Generated by `gstudy/order_persona.py`.", "",
         "| Source | x: SD | y: SD |", "|---|---|---|"]
    P = {}
    for col in ("x", "y"):
        tr, secs = fit_cached("order_persona", col, lambda: fit(df, col))
        summ = az.summary(tr, var_names=COMPONENTS)
        print(f"{col}: {secs:.0f} s, {int(tr.sample_stats['diverging'].sum())} divergences, "
              f"worst r_hat {summ['r_hat'].max():.3f}")
        post = tr.posterior
        f = lambda v: post[v].stack(s=("chain", "draw")).values
        P[col] = {k: f(k) for k in COMPONENTS}
        P[col]["s_resid"] = np.sqrt((f("sigma_resid") ** 2).mean(axis=0))
    ci = lambda a: f"{np.median(a):.2f} [{np.percentile(a, 5.5):.2f}, {np.percentile(a, 94.5):.2f}]"
    L += [f"| {NAMES[k]} | {ci(P['x'][k])} | {ci(P['y'][k])} |" for k in COMPONENTS]
    for col in ("x", "y"):
        s = P[col]
        L.append(f"\n{col}: P(model × order > model × persona) = {(s['s_mo'] > s['s_mp']).mean():.2f}; "
                 f"P(order > persona) = {(s['s_order'] > s['s_persona']).mean():.2f}.")
    L += ["", "Compare Phase 4 (English only, 9 models, 30 personas × 2 orders): model × order 0.43 / 0.40, "
          "model × persona 0.12 / 0.08; order 0.25 / 0.29, persona 0.45 / 0.14."]
    (HERE / "RESULTS_ORDER_PERSONA.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
