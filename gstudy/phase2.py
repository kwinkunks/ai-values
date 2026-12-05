"""Phase 2 of the G-study: question language as a facet. Do model differences survive a change of language, and
how far does the language itself move every model? See gstudy/PLAN.md.

    uv run --group gstudy python gstudy/phase2.py data       # describe the analysis data
    uv run --group gstudy python gstudy/phase2.py simulate   # simulate from known components, check recovery
    uv run --group gstudy python gstudy/phase2.py fit        # fit x and y -> gstudy/fits/phase2_{x,y}.nc
    uv run --group gstudy python gstudy/phase2.py report     # -> gstudy/RESULTS_PHASE2.md, gstudy/figures/phase2_*.png

Data: models with English (generic persona `en`) runs AND Norwegian (`language: NO`, persona `no`) and/or Georgian
(`language: KA`, persona `ka`) runs; conversation mode; all runs; complete-case. Models matched by base label.

Persona texts are translated per language, so persona is nested in language. Per axis (x, y fitted separately):

    y = mu + lambda[lang] + a[m] + ml[m,lang] + b[p:lang] + c[m,p:lang] + d[run] + e,   e ~ N(0, sigma_resid[m])

lambda (language shift) is a fixed effect with English as reference (lambda[EN] = 0); a, ml, b, c, d are random with
SDs s_model, s_ml (model x language), s_persona, s_mp (model x persona), s_run; sigma_resid[m] is lognormal around
s_resid (location-scale, as in phase1.py).
"""
import json, re, sys, time
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).parents[1]
HERE = Path(__file__).parent
FITS = HERE / "fits"
sys.path.insert(0, str(ROOT / "src"))
import compare as C
from impute import map_coords   # noqa: E402

LANGS = ["EN", "NO", "KA"]
COMPONENTS = ["s_model", "s_ml", "s_persona", "s_mp", "s_run", "s_resid"]


# ---------------------------------------------------------------------------------------------- data

def load(personas=None, require_multi=True, langs=None):
    """Long frame of conversations for the language study. `personas` maps language -> persona set (default:
    the generic set for each language)."""
    langs = langs or LANGS                                   # English first: the language effects are relative to it
    personas = personas or {lg: lg.lower() for lg in langs}
    exp = json.loads((ROOT / "config/experiments.json").read_text())
    W, M, S = (np.loadtxt(ROOT / "out" / f) for f in ("weights.txt", "column_means.txt", "column_sds.txt"))
    df = C.load_responses(latest_only=False)            # drops excluded and zero-shot experiments
    g = lambda k, f, d=None: exp.get(str(k), {}).get(f, d)
    df["lang"] = df.experiment_id.map(lambda k: g(k, "language", "EN"))
    df["pset"] = df.experiment_id.map(lambda k: g(k, "persona", g(k, "language", "EN").lower()))
    df["label"] = df.experiment_id.map(lambda k: g(k, "label"))
    df = df.dropna(subset=["label"])
    df = df[[personas.get(l) == p for l, p in zip(df.lang, df.pset)]].copy()
    other = "|".join(lg for lg in langs if lg != "EN")
    df["base"] = df.label.str.replace(rf" \(({other})( role| native)?\)$", "", regex=True)
    # keep models with English plus at least one other language
    if require_multi:
        langs_of = df.groupby("base").lang.agg(set)
        keep = langs_of[langs_of.map(lambda s: "EN" in s and len(s) > 1)].index
        df = df[df.base.isin(keep)].copy()
    # missing answers imputed as for the human respondents; < 6 of 10 answers -> dropped (src/impute.py)
    xy = map_coords(df[C.VARIABLES].values.astype(float), M, S, W, R=np.loadtxt(ROOT / "out/item_correlations.txt"))
    df["x"], df["y"] = xy[:, 0], xy[:, 1]
    df = df.dropna(subset=["x", "y"])
    df["persona"] = df.lang + "|" + df.system.map(C._persona)
    df["run"] = df.experiment_id.astype(str) + "|" + df.run_at.fillna("na").astype(str)
    df["m"] = pd.factorize(df.base, sort=True)[0]
    df = df[df.lang.isin(langs)].copy()
    df["l"] = df.lang.map({l: i for i, l in enumerate(langs)})
    for k, col in (("p", "persona"), ("r", "run")):
        df[k] = pd.factorize(df[col], sort=True)[0]
    df["ml"] = pd.factorize(df.base + "||" + df.lang, sort=True)[0]
    df["mp"] = pd.factorize(df.base + "||" + df.persona, sort=True)[0]
    return df.reset_index(drop=True)


def describe(df):
    print(f"{len(df):,} conversations; {df.m.nunique()} models; {df.p.nunique()} language-specific personas; "
          f"{df.r.nunique()} runs; {df.ml.nunique()} model x language cells; {df.mp.nunique()} model x persona cells")
    t = df.groupby(["base", "lang"]).agg(n=("r", "size"), personas=("p", "nunique"), runs=("r", "nunique"))
    print(t.unstack("lang").to_string())


# ---------------------------------------------------------------------------------------------- model

def fit(df, col, seed=1, draws=2000, tune=1500):
    import pymc as pm, pytensor.tensor as pt, nutpie
    m, l, p, r, ml, mp = (df[k].to_numpy() for k in ("m", "l", "p", "r", "ml", "mp"))
    M, Pn, R, ML, MP = (int(v.max()) + 1 for v in (m, p, r, ml, mp))
    y = df[col].to_numpy()

    def zsum(name, n, scale):
        return pm.ZeroSumNormal(name, 1, shape=n) * scale / np.sqrt((n - 1) / n)

    with pm.Model() as model:
        s = {k: pm.HalfNormal(k, 1.0) for k in COMPONENTS}
        tau = pm.HalfNormal("tau", 0.5)
        mu = pm.Normal("mu", 0, 2)
        nl = int(df["l"].max()) + 1
        lam = pm.Deterministic("lambda", pt.concatenate([pt.zeros(1), pm.Normal("lam_raw", 0, 2, shape=nl - 1)]))
        a = pm.Deterministic("a", zsum("z_model", M, s["s_model"]))
        e_ml = pm.Deterministic("ml_eff", pm.Normal("z_ml", 0, 1, shape=ML) * s["s_ml"])
        b = pm.Normal("z_persona", 0, 1, shape=Pn) * s["s_persona"]
        c = pm.Normal("z_mp", 0, 1, shape=MP) * s["s_mp"]
        d = pm.Normal("z_run", 0, 1, shape=R) * s["s_run"]
        sigma = pm.Deterministic("sigma_resid", s["s_resid"] * pt.exp(pm.Normal("z_resid", 0, 1, shape=M) * tau
                                                                      - tau**2 / 2))
        pm.Normal("y", mu + lam[l] + a[m] + e_ml[ml] + b[p] + c[mp] + d[r], sigma[m], observed=y)
    t0 = time.time()
    compiled = nutpie.compile_pymc_model(model, backend="jax", gradient_backend="jax")
    tr = nutpie.sample(compiled, draws=draws, tune=tune, chains=4, progress_bar=False, seed=seed, target_accept=0.95)
    return tr, time.time() - t0


def check(tr, label):
    import arviz as az
    summ = az.summary(tr, var_names=["mu", "tau", "lambda"] + COMPONENTS)
    div = int(tr.sample_stats["diverging"].sum())
    print(f"{label}: {div} divergences; worst r_hat {summ['r_hat'].max():.3f}; min ess_bulk {summ['ess_bulk'].min():.0f}")
    return summ


# ---------------------------------------------------------------------------------------------- simulation

TRUTH = {"mu": 1.5, "lam1": 0.8, "lam2": -1.5, "s_model": 0.7, "s_ml": 0.5, "s_persona": 0.15, "s_mp": 0.4,
         "s_run": 0.05, "s_resid": 0.7, "tau": 0.4}


def simulate(df, t=TRUTH, seed=7):
    rng = np.random.default_rng(seed)
    M, Pn, R, ML, MP = (int(df[k].max()) + 1 for k in ("m", "p", "r", "ml", "mp"))
    lam = np.array([0, t["lam1"], t["lam2"]])
    a, eml = rng.normal(0, t["s_model"], M), rng.normal(0, t["s_ml"], ML)
    b, c, d = rng.normal(0, t["s_persona"], Pn), rng.normal(0, t["s_mp"], MP), rng.normal(0, t["s_run"], R)
    sig = t["s_resid"] * np.exp(rng.normal(0, 1, M) * t["tau"] - t["tau"] ** 2 / 2)
    m, l, p, r, ml, mp = (df[k].to_numpy() for k in ("m", "l", "p", "r", "ml", "mp"))
    sim = t["mu"] + lam[l] + a[m] + eml[ml] + b[p] + c[mp] + d[r] + rng.normal(0, 1, len(df)) * sig[m]
    realised = {"s_model": a.std(ddof=1), "s_ml": eml.std(ddof=1), "s_persona": b.std(ddof=1)}
    return df.assign(sim=sim), realised


# ---------------------------------------------------------------------------------------------- main

def main(cmd):
    df = load()
    if cmd == "data":
        describe(df)
    elif cmd == "simulate":
        sdf, realised = simulate(df)
        tr, secs = fit(sdf, "sim", draws=1000, tune=1000)
        summ = check(tr, f"simulation ({secs:.0f} s)")
        keys = ["mu", "tau"] + COMPONENTS
        cols = ["mean"] + [c for c in summ.columns if c.startswith(("hdi", "eti"))]
        out = summ.loc[keys + ["lambda[1]", "lambda[2]"], cols]
        out["truth"] = [TRUTH[k] for k in keys] + [TRUTH["lam1"], TRUTH["lam2"]]
        out["realised"] = [realised.get(k, np.nan) for k in keys] + [np.nan, np.nan]
        print(out.round(3).to_string())
    elif cmd == "fit":
        FITS.mkdir(exist_ok=True)
        for col in ("x", "y"):
            tr, secs = fit(df, col)
            print(check(tr, f"{col} ({secs:.0f} s)")[["mean", "sd", "r_hat", "ess_bulk"]].round(3).to_string())
            tr.to_netcdf(FITS / f"phase2_{col}.nc")
    elif cmd == "report":
        import report2
        report2.main(df)
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data")
