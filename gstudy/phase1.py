"""Phase 1 of the G-study: how much of the spread in LLM map positions is signal (the model) and how much is
noise (persona wording, repeat runs, residual)? See gstudy/PLAN.md.

    uv run --group gstudy python gstudy/phase1.py data        # describe the analysis data
    uv run --group gstudy python gstudy/phase1.py simulate    # simulate from known components and check recovery
    uv run --group gstudy python gstudy/phase1.py fit         # fit x and y, write gstudy/fits/phase1_{x,y}.nc
    uv run --group gstudy python gstudy/phase1.py fit-complete-case  # the same without imputation (sensitivity check)
    uv run --group gstudy python gstudy/phase1.py report      # quantities, D-study, distinguishability -> RESULTS_PHASE1.md

Design: persona crossed with model; runs nested in model. One observation = one conversation (model m, persona p,
run r), scored to a map coordinate (x or y; fitted separately):

    y = mu + a[m] + b[p] + c[m,p] + d[r] + e,   e ~ N(0, sigma_resid[m])

The model (a), persona (b), model x persona (c) and run (d) effects have standard deviations s_model, s_persona,
s_mp and s_run; sigma_resid[m] is lognormal around s_resid with spread tau (location-scale: some models answer
the same way every time, others don't). Bayesian, PyMC + nutpie on JAX, HalfNormal priors, sum-to-zero main
effects, following ../decision-demo/experiments/gstudy/simulate.py.
"""
import json, sys, time
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).parents[1]
HERE = Path(__file__).parent
FITS = HERE / "fits"
sys.path.insert(0, str(ROOT / "src"))
import compare as C   # noqa: E402
from impute import map_coords   # noqa: E402

COMPONENTS = ["s_model", "s_persona", "s_mp", "s_run", "s_resid"]
NAMES = {"s_model": "model (signal)", "s_persona": "persona", "s_mp": "model × persona",
         "s_run": "run (within model)", "s_resid": "residual"}


# ---------------------------------------------------------------------------------------------- data

# The Phase 1 population: English runs up to the first fit (5 December 2026; 105 models, 3,943 conversations).
# Refits (e.g. on a new map) and the report use this cutoff, so newer English runs don't change the population.
DATA_CUTOFF = "2026-12-05T10:31:45.878390+00:00"


def fit_time(path):
    """When a saved fit was made (the posterior's `created_at`), for load(as_of=...)."""
    import xarray as xr
    with xr.open_dataset(path, group="posterior") as ds:
        return ds.attrs["created_at"]


def load(impute=True, as_of=None):
    """English questions, generic personas, conversation mode, all runs. Missing answers are imputed as for the
    human respondents (src/impute.py) and conversations with fewer than 6 of 10 answers are dropped; impute=False
    gives complete-case. as_of (a timestamp, e.g. fit_time(...)) keeps only rows run up to then, so a report on a
    saved fit sees the data that fit saw, even after newer English runs have been added to responses.csv."""
    exp = json.loads((ROOT / "config/experiments.json").read_text())
    W, M, S = (np.loadtxt(ROOT / "out" / f) for f in ("weights.txt", "column_means.txt", "column_sds.txt"))
    df = C.load_responses(latest_only=False)          # drops excluded and zero-shot experiments
    g = lambda k, f, d=None: exp.get(str(k), {}).get(f, d)
    lang = df.experiment_id.map(lambda k: g(k, "language", "EN"))
    pers = df.experiment_id.map(lambda k: g(k, "persona", g(k, "language", "EN").lower()))
    df = df[(lang == "EN") & (pers == "en")].copy()
    if as_of is not None:
        ra = pd.to_datetime(df.run_at, utc=True, errors="coerce")
        df = df[ra.isna() | (ra <= pd.Timestamp(as_of))]
    R = np.loadtxt(ROOT / "out/item_correlations.txt") if impute else None
    xy = map_coords(df[C.VARIABLES].values.astype(float), M, S, W, R=R)   # complete-case when R is None
    df["x"], df["y"] = xy[:, 0], xy[:, 1]
    df = df.dropna(subset=["x", "y"])
    df["model"] = df.experiment_id.map(lambda k: g(k, "label"))
    df["vendor"] = df.experiment_id.map(lambda k: g(k, "vendor"))
    df = df.dropna(subset=["model"])   # rows from experiments no longer in the config (e.g. 3001-3005), as the app does
    df["persona"] = df.system.map(C._persona)
    df["run"] = df.experiment_id.astype(str) + "|" + df.run_at.fillna("na").astype(str)
    for k in ("model", "persona", "run"):
        df[k[0]] = pd.factorize(df[k], sort=True)[0]
    df["mp"] = pd.factorize(df.model + "||" + df.persona, sort=True)[0]   # observed model x persona cells only
    return df.reset_index(drop=True)


def describe(df):
    per = df.groupby("model").agg(personas=("p", "nunique"), runs=("r", "nunique"), rows=("r", "size"))
    print(f"{len(df):,} conversations; {df.m.nunique()} models; {df.p.nunique()} personas; {df.r.nunique()} runs; "
          f"{df.mp.nunique()} model x persona cells")
    print("personas per model:", per.personas.value_counts().sort_index().to_dict())
    print("runs per model:    ", per.runs.value_counts().sort_index().to_dict())
    print("rows per model x persona cell:", df.groupby("mp").size().describe().round(2).to_dict())
    print("raw SD x, y:", df.x.std().round(2), df.y.std().round(2))
    print("correlation of x and y within model x persona cells:",
          round(df.assign(rx=df.x - df.groupby("mp").x.transform("mean"),
                          ry=df.y - df.groupby("mp").y.transform("mean"))[["rx", "ry"]].corr().iloc[0, 1], 2))


# ---------------------------------------------------------------------------------------------- model

def fit(df, col, seed=1, draws=2000, tune=1500):
    import pymc as pm, pytensor.tensor as pt, nutpie
    m, p, r, mp = (df[k].to_numpy() for k in ("m", "p", "r", "mp"))
    M, P, R, MP = (int(v.max()) + 1 for v in (m, p, r, mp))
    y = df[col].to_numpy()

    def zsum(name, n, scale):
        # sum-to-zero main effect; dividing by sqrt((n-1)/n) keeps `scale` the facet's sd
        return pm.ZeroSumNormal(name, 1, shape=n) * scale / np.sqrt((n - 1) / n)

    with pm.Model() as model:
        sd = {k: pm.HalfNormal(k, 1.0) for k in COMPONENTS}
        tau = pm.HalfNormal("tau", 0.5)
        mu = pm.Normal("mu", 0, 2)
        a = pm.Deterministic("a", zsum("z_model", M, sd["s_model"]))
        b = zsum("z_persona", P, sd["s_persona"])
        c = pm.Normal("z_mp", 0, 1, shape=MP) * sd["s_mp"]            # non-centred: ~2 rows per cell
        d = pm.Normal("z_run", 0, 1, shape=R) * sd["s_run"]
        sigma = pm.Deterministic("sigma_resid", sd["s_resid"] * pt.exp(pm.Normal("z_resid", 0, 1, shape=M) * tau
                                                                       - tau**2 / 2))
        pm.Normal("y", mu + a[m] + b[p] + c[mp] + d[r], sigma[m], observed=y)
    t0 = time.time()
    compiled = nutpie.compile_pymc_model(model, backend="jax", gradient_backend="jax")
    tr = nutpie.sample(compiled, draws=draws, tune=tune, chains=4, progress_bar=False, seed=seed, target_accept=0.9)
    return tr, time.time() - t0


def check(tr, label):
    import arviz as az
    summ = az.summary(tr, var_names=["mu", "tau"] + COMPONENTS)
    div = int(tr.sample_stats["diverging"].sum())
    print(f"{label}: {div} divergences; worst r_hat {summ['r_hat'].max():.3f}; min ess_bulk {summ['ess_bulk'].min():.0f}")
    return summ


# ---------------------------------------------------------------------------------------------- simulation

TRUTH = {"mu": 1.5, "s_model": 0.9, "s_persona": 0.15, "s_mp": 0.5, "s_run": 0.2, "s_resid": 0.8, "tau": 0.5}


def simulate(df, t=TRUTH, seed=7):
    """New outcomes on the real design (same models, personas, runs and cells), from known components."""
    rng = np.random.default_rng(seed)
    M, P, R, MP = (df[k].max() + 1 for k in ("m", "p", "r", "mp"))
    a, b = rng.normal(0, t["s_model"], M), rng.normal(0, t["s_persona"], P)
    c, d = rng.normal(0, t["s_mp"], MP), rng.normal(0, t["s_run"], R)
    sig = t["s_resid"] * np.exp(rng.normal(0, 1, M) * t["tau"] - t["tau"] ** 2 / 2)
    m, p, r, mp = (df[k].to_numpy() for k in ("m", "p", "r", "mp"))
    return df.assign(sim=t["mu"] + a[m] + b[p] + c[mp] + d[r] + rng.normal(0, 1, len(df)) * sig[m])


# ---------------------------------------------------------------------------------------------- main

def main(cmd):
    df = load()
    if cmd == "data":
        describe(df)
    elif cmd == "simulate":
        tr, secs = fit(simulate(df), "sim", draws=500, tune=500)
        summ = check(tr, f"simulation ({secs:.0f} s)")
        cols = ["mean"] + [c for c in summ.columns if c.startswith(("hdi", "eti"))]
        out = summ.loc[["mu", "tau"] + COMPONENTS, cols].assign(
            truth=[TRUTH[k] for k in ["mu", "tau"] + COMPONENTS])
        print(out.round(3).to_string())
    elif cmd == "fit-complete-case":
        df = load(impute=False)
        print(f"complete-case: {len(df):,} conversations")
        FITS.mkdir(exist_ok=True)
        for col in ("x", "y"):
            tr, secs = fit(df, col)
            check(tr, f"{col} complete-case ({secs:.0f} s)")
            tr.to_netcdf(FITS / f"phase1_{col}_complete_case.nc")
    elif cmd == "fit":
        FITS.mkdir(exist_ok=True)
        df = load(as_of=DATA_CUTOFF)
        for col in ("x", "y"):
            tr, secs = fit(df, col)
            check(tr, f"{col} ({secs:.0f} s)")
            import fitcache
            fitcache.save(tr, FITS / f"phase1_{col}.nc", df)
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data")
