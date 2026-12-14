"""Phase 1 extension: vendor, lineage and time. How much of the model signal is vendor, lineage, a trend over
release time within lineage, and model-specific scatter around that trend? Is that scatter smaller for some vendors
("organised" families)? Which lineages drift toward the centre of the map? See gstudy/PLAN.md.

    uv run --group gstudy python gstudy/lineage.py fit       # writes gstudy/fits/lineage_{x,y}.nc
    uv run --group gstudy python gstudy/lineage.py report    # writes gstudy/RESULTS_LINEAGE.md and figures

Same data and noise structure as phase1.py (persona, model x persona, run, per-model residual), but the model
effect is decomposed (per axis):

    a[m] = v[vendor] + l[lineage] + g[lineage] * t[m] + u[m]
    g[lineage] ~ N(g_v[vendor], s_slope),  g_v[vendor] ~ N(g0, s_slope_vendor)
    u[m] ~ N(0, s_scatter[vendor])         s_scatter[vendor] lognormal around s_scatter (partial pooling)

t is release date in years since 2026-01-01. Models with no lineage (effort and size variants) are their own
single-model lineage. The two models without a release date get their lineage's mean date (t has no effect on a
single-model lineage beyond its intercept).
"""
import json, sys, time
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import phase1 as P   # noqa: E402

T0 = pd.Timestamp("2026-01-01")
HYPER = ["s_vendor", "s_lineage", "s_scatter", "tau_scatter", "g0", "s_slope_vendor", "s_slope",
         "s_persona", "s_mp", "s_run", "s_resid"]


def release_years(s):
    s = str(s)
    ts = pd.Timestamp(s + "-15") if len(s) == 7 else pd.Timestamp(s)
    return (ts - T0).days / 365.25


def load(as_of=None):
    exp = json.loads((P.ROOT / "config/experiments.json").read_text())
    lab = {v["label"]: v for v in exp.values()}
    df = P.load(as_of=as_of)
    meta = pd.DataFrame({"model": sorted(df.model.unique())})       # index == df.m (factorized with sort=True)
    meta["vendor"] = meta.model.map(lambda m: lab[m]["vendor"])
    meta["lineage"] = meta.model.map(lambda m: lab[m].get("lineage") or m)    # blank -> own lineage
    meta["t"] = meta.model.map(lambda m: release_years(lab[m]["release"]) if lab[m].get("release") else np.nan)
    meta["t"] = meta.t.fillna(meta.groupby("lineage").t.transform("mean")).fillna(0.0)
    meta["dated"] = meta.model.map(lambda m: bool(lab[m].get("release")))
    meta["v"] = pd.factorize(meta.vendor, sort=True)[0]
    meta["l"] = pd.factorize(meta.lineage, sort=True)[0]
    lv = meta.groupby("l").v.first().sort_index().to_numpy()         # vendor of each lineage
    return df, meta, lv


def fit(df, meta, lv, col, seed=1, draws=3000, tune=2500):
    import pymc as pm, pytensor.tensor as pt, nutpie
    m, p, r, mp = (df[k].to_numpy() for k in ("m", "p", "r", "mp"))
    M, Pn, R, MP = (int(v.max()) + 1 for v in (m, p, r, mp))
    V, L = int(meta.v.max()) + 1, int(meta.l.max()) + 1
    vm, lm, tm = meta.v.to_numpy(), meta.l.to_numpy(), meta.t.to_numpy()
    y = df[col].to_numpy()

    def zsum(name, n, scale):
        return pm.ZeroSumNormal(name, 1, shape=n) * scale / np.sqrt((n - 1) / n)

    with pm.Model() as model:
        s = {k: pm.HalfNormal(k, 1.0) for k in ["s_vendor", "s_lineage", "s_scatter", "s_persona", "s_mp", "s_run",
                                               "s_resid"]}
        s["s_slope_vendor"] = pm.HalfNormal("s_slope_vendor", 0.5)
        s["s_slope"] = pm.HalfNormal("s_slope", 0.5)
        tau_sc = pm.HalfNormal("tau_scatter", 0.5)
        tau = pm.HalfNormal("tau", 0.5)
        mu = pm.Normal("mu", 0, 2)
        g0 = pm.Normal("g0", 0, 1)
        vend = zsum("z_vendor", V, s["s_vendor"])
        lin = pm.Normal("z_lineage", 0, 1, shape=L) * s["s_lineage"]
        g_v = pm.Deterministic("g_vendor", g0 + pm.Normal("z_gv", 0, 1, shape=V) * s["s_slope_vendor"])
        g_l = pm.Deterministic("g_lineage", g_v[lv] + pm.Normal("z_gl", 0, 1, shape=L) * s["s_slope"])
        sc_v = pm.Deterministic("s_scatter_vendor",
                                s["s_scatter"] * pt.exp(pm.Normal("z_scv", 0, 1, shape=V) * tau_sc - tau_sc**2 / 2))
        u = pm.Normal("z_u", 0, 1, shape=M) * sc_v[vm]
        pm.Deterministic("vendor_eff", vend)
        pm.Deterministic("lineage_eff", lin)
        pm.Deterministic("trend_eff", g_l[lm] * tm)
        pm.Deterministic("scatter_eff", u)
        a = pm.Deterministic("a", vend[vm] + lin[lm] + g_l[lm] * tm + u)
        b = zsum("z_persona", Pn, s["s_persona"])
        c = pm.Normal("z_mp", 0, 1, shape=MP) * s["s_mp"]
        d = pm.Normal("z_run", 0, 1, shape=R) * s["s_run"]
        sigma = pm.Deterministic("sigma_resid", s["s_resid"] * pt.exp(pm.Normal("z_resid", 0, 1, shape=M) * tau
                                                                      - tau**2 / 2))
        pm.Normal("y", mu + a[m] + b[p] + c[mp] + d[r], sigma[m], observed=y)
    t0 = time.time()
    compiled = nutpie.compile_pymc_model(model, backend="jax", gradient_backend="jax")
    tr = nutpie.sample(compiled, draws=draws, tune=tune, chains=4, progress_bar=False, seed=seed, target_accept=0.95)
    return tr, time.time() - t0


def check(tr, label):
    import arviz as az
    summ = az.summary(tr, var_names=HYPER)
    div = int(tr.sample_stats["diverging"].sum())
    print(f"{label}: {div} divergences; worst r_hat {summ['r_hat'].max():.3f}; min ess_bulk {summ['ess_bulk'].min():.0f}")
    print(summ[["mean", "sd", "r_hat", "ess_bulk"]].round(3).to_string())


def main(cmd):
    # a report uses the data as it was when the saved fit was made
    df, meta, lv = load(as_of=P.fit_time(P.FITS / "lineage_x.nc") if cmd == "report" else None)
    if cmd == "fit":
        P.FITS.mkdir(exist_ok=True)
        for col in ("x", "y"):
            tr, secs = fit(df, meta, lv, col)
            check(tr, f"{col} ({secs:.0f} s)")
            tr.to_netcdf(P.FITS / f"lineage_{col}.nc")
    elif cmd == "report":
        import report_lineage
        report_lineage.main(df, meta, lv)
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "fit")
