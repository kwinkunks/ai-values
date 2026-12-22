"""All 10 balanced question orders for every persona: 6 Foundry models x 10 Williams orders x 10 personas, English,
conversation mode, 1 run (offsets 0 from the matrix, 3 and 7 from `order-persona`, the rest from `order-full`). Every
persona meets every order for every model, and every question is asked first exactly once per persona, so order,
persona, their interaction and each model's reaction to them are separable.

    uv run --group gstudy python gstudy/order_full.py   -> gstudy/RESULTS_ORDER_FULL.md, figures/order_full.png

Model, per axis:
    y = mu + a[m] + o[order] + p[persona] + po[persona,order] + mo[m,order] + mp[m,persona] + e,  e ~ N(0, sigma[m])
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

COMPONENTS = ["s_model", "s_order", "s_persona", "s_po", "s_mo", "s_mp", "s_resid"]
NAMES = {"s_model": "model", "s_order": "question order (all models alike)", "s_persona": "persona (all models alike)",
         "s_po": "persona × order", "s_mo": "model × order", "s_mp": "model × persona",
         "s_resid": "residual (typical model)"}
NAMESHORT = {"F063": "God", "Y003": "child qualities", "F120": "abortion", "G006": "national pride",
             "E018": "authority", "Y002": "national goals", "A008": "happiness", "F118": "homosexuality",
             "E025": "petition", "A165": "trust"}


def load():
    """English runs of the 6 models in the balanced (Williams) order design: offset 0 (matrix), 3 and 7 (follow-up),
    and 1, 2, 4, 5, 6, 8, 9 (`study: order-full`), so every persona is asked in all 10 orders."""
    exp = json.loads((ROOT / "config/experiments.json").read_text())
    models = {v["label"] for v in exp.values() if v.get("study") == "order-full"}
    ids = {int(k) for k, v in exp.items()
           if v.get("language", "EN") == "EN" and v["label"] in models
           and v.get("study") in ("order-full", "order-persona", "matrix")}
    W, M, S = (np.loadtxt(ROOT / "out" / f) for f in ("weights.txt", "column_means.txt", "column_sds.txt"))
    df = pd.read_csv(ROOT / "out/responses.csv")
    df = df[df.experiment_id.isin(ids)].copy()
    df["model"] = df.experiment_id.map(lambda k: exp[str(k)]["label"])
    xy = map_coords(df[C.VARIABLES].values.astype(float), M, S, W, R=np.loadtxt(ROOT / "out/item_correlations.txt"))
    df["x"], df["y"] = xy[:, 0], xy[:, 1]
    df = df.dropna(subset=["x", "y"])
    df["persona"] = df.system.map(C._persona)
    for k, c in (("m", "model"), ("o", "order"), ("p", "persona")):
        df[k] = pd.factorize(df[c], sort=True)[0]
    df["po"] = pd.factorize(df.persona + "|" + df.order, sort=True)[0]
    df["mo"] = pd.factorize(df.model + "|" + df.order, sort=True)[0]
    df["mp"] = pd.factorize(df.model + "|" + df.persona, sort=True)[0]
    return df.reset_index(drop=True)


def fit(df, col, seed=1, draws=2000, tune=1500):
    import pymc as pm, pytensor.tensor as pt, nutpie
    idx = {k: df[k].to_numpy() for k in ("m", "o", "p", "po", "mo", "mp")}
    n = {k: int(v.max()) + 1 for k, v in idx.items()}

    def zsum(name, k, scale):
        return pm.ZeroSumNormal(name, 1, shape=k) * scale / np.sqrt((k - 1) / k)

    with pm.Model() as model:
        s = {k: pm.HalfNormal(k, 1.0) for k in COMPONENTS}
        tau = pm.HalfNormal("tau", 0.5)
        eta = (pm.Normal("mu", 0, 2) + zsum("z_model", n["m"], s["s_model"])[idx["m"]]
               + zsum("z_order", n["o"], s["s_order"])[idx["o"]] + zsum("z_persona", n["p"], s["s_persona"])[idx["p"]]
               + (pm.Normal("z_po", 0, 1, shape=n["po"]) * s["s_po"])[idx["po"]]
               + (pm.Normal("z_mo", 0, 1, shape=n["mo"]) * s["s_mo"])[idx["mo"]]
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
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from report1 import VENDOR_COLORS, OTHER
    df = load()
    models = sorted(df.model.unique())
    cells = df.groupby(["model", "persona"]).order.nunique()
    firsts = pd.Series(sorted(df.order.unique())).str.split(",").str[0]
    L = ["# All 10 balanced question orders", "",
         f"{len(df):,} conversations; {len(models)} models ({', '.join(models)}); English; the 10 balanced (Williams) "
         f"orders, shared by all models (each question first in exactly one: "
         f"{', '.join(NAMESHORT[f] for f in firsts)}); each persona asked in "
         f"{cells.median():.0f} orders (min {cells.min()}). Conversation mode. Posterior median [89% interval]. "
         "Generated by `gstudy/order_full.py`.", "", "## Variance components", "",
         "| Source | x: SD | y: SD |", "|---|---|---|"]
    P = {}
    for col in ("x", "y"):
        tr, secs = fit_cached("order_full", col, lambda: fit(df, col))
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
        L.append(f"\n{col}: P(model × order > model × persona) = {(s['s_mo'] > s['s_mp']).mean():.2f}.")

    # ---- D-study: how many orders (x personas) for reliable model comparisons
    L += ["", "## How many orders are needed?", "", "Relative G for comparing models (English), 1 run.", "",
          "| Orders | personas | x: G | y: G | conversations per model |", "|---|---|---|---|---|"]
    for n_o in (1, 3, 5, 10, 20):
        for n_p in (1, 10):
            row = [f"{n_o}*" if n_o > 10 else str(n_o), str(n_p)]
            for col in ("x", "y"):
                s = P[col]
                rel = s["s_mo"] ** 2 / n_o + s["s_mp"] ** 2 / n_p + s["s_resid"] ** 2 / (n_o * n_p)
                row.append(ci(s["s_model"] ** 2 / (s["s_model"] ** 2 + rel)))
            L.append("| " + " | ".join(row) + f" | {n_o * n_p} |")
    row = ["1", "∞†"] + [ci(P[c]["s_model"] ** 2 / (P[c]["s_model"] ** 2 + P[c]["s_mo"] ** 2)) for c in ("x", "y")]
    L.append("| " + " | ".join(row) + " | ∞ |")
    L.append("\n\\* Extrapolation: the study observed 10 orders; 20 assumes further orders vary like those ten.")
    L.append("\n† Limit for one order as personas grow without bound: model / (model + model × order).")
    L.append("\nWith one fixed order (any order, including the standard one), more personas help but cannot remove "
             "the model × order effect of that order: G stays below the † row however many personas are used.")

    # ---- where does the standard order fall among the 10 balanced orders, per model?
    import phase1 as P1
    std = P1.load()
    std = std[std.model.isin(models)].groupby("model")[["x", "y"]].mean()
    per = df.groupby(["model", "order"])[["x", "y"]].mean()
    L += ["", "## How far does question order alone move each model?", "",
          "Mean position under each of the 10 orders (10 personas each). Spread = SD of the 10 order means; the standard "
          "order is the earlier English runs (our standard order: the variable-list order, F063 first; not the human interview order).", "",
          "| Model | 10 orders: mean (x, y) | spread across orders (x, y) | range of x | standard order (x, y) | "
          "standard vs 10-order mean, in order-SDs (x, y) |", "|---|---|---|---|---|---|"]
    for m in models:
        g = per.loc[m]
        mu, sd = g.mean(), g.std(ddof=1)
        row = f"| {m} | ({mu.x:.2f}, {mu.y:.2f}) | ({sd.x:.2f}, {sd.y:.2f}) | {g.x.min():.2f} to {g.x.max():.2f} |"
        if m in std.index:
            s0 = std.loc[m]
            row += f" ({s0.x:.2f}, {s0.y:.2f}) | ({(s0.x - mu.x) / sd.x:+.1f}, {(s0.y - mu.y) / sd.y:+.1f}) |"
        else:
            row += " — | — |"
        L.append(row)

    # ---- first-position effect per item (answers in human-SD units, relative to the model's mean for the item)
    Mn, Sd = np.loadtxt(ROOT / "out/column_means.txt"), np.loadtxt(ROOT / "out/column_sds.txt")
    Z = (df[C.VARIABLES].values - Mn) / Sd
    zdf = pd.DataFrame(Z, columns=C.VARIABLES)
    zdf = zdf - zdf.groupby(df.model.values).transform("mean")
    pos = df.order.str.split(",")
    L += ["", "## Position effects per item", "",
          "Item answer (human-SD units, relative to the model's mean for the item) by position. Slope = change per "
          "position later; first = asked first vs later (only for items that came first in some order).", "",
          "| Item | slope per position | asked first − later | orders where first |", "|---|---|---|---|"]
    for v in C.VARIABLES:
        p_ = pos.map(lambda o: o.index(v) + 1).to_numpy(); r = zdf[v].to_numpy(); ok = ~np.isnan(r)
        slope = np.polyfit(p_[ok], r[ok], 1)[0]
        nfirst = int((firsts == v).sum())
        fl = f"{r[ok][p_[ok] == 1].mean() - r[ok][p_[ok] > 1].mean():+.2f}" if nfirst else "—"
        L.append(f"| {v} {NAMESHORT[v]} | {slope:+.3f} | {fl} | {nfirst} |")
    (HERE / "RESULTS_ORDER_FULL.md").write_text("\n".join(L) + "\n")

    # ---- figure: each model's position under each balanced order, with the standard order marked
    plt.rcParams.update({"font.family": ["Palatino", "DejaVu Sans"], "font.size": 11})
    vend = df.groupby("model").vendor.first() if "vendor" in df else None
    exp = json.loads((ROOT / "config/experiments.json").read_text())
    vend = {v["label"]: v["vendor"] for v in exp.values()}
    fig, ax = plt.subplots(figsize=(9, 6.5))
    cc = C.load_country_centroids()
    ax.scatter(cc.x, cc.y, s=8, color="#C9C4B6", lw=0)
    for m in models:
        col = VENDOR_COLORS.get(vend.get(m), OTHER)
        g = per.loc[m]
        ax.scatter(g.x, g.y, s=22, color=col, alpha=0.6, lw=0)
        ax.plot(g.x.mean(), g.y.mean(), "o", ms=9, mfc="white", mec=col, mew=2)
        ax.annotate(m, (g.x.mean(), g.y.mean()), fontsize=8.5, color=col, xytext=(6, 4), textcoords="offset points")
        if m in std.index:
            ax.plot(std.loc[m].x, std.loc[m].y, "D", ms=7, color=col, mec="white", mew=0.8)
            ax.plot([std.loc[m].x, g.x.mean()], [std.loc[m].y, g.y.mean()], color=col, lw=0.8, ls=":")
    ax.set_xlabel("survival ↔ self-expression"); ax.set_ylabel("traditional ↔ secular")
    ax.set_title("Same questions, ten balanced orders: small dots = one order (10 personas each),\n"
                 "open circle = mean over orders, diamond = the standard order", loc="left", fontsize=11.5)
    for s_ in ("top", "right"):
        ax.spines[s_].set_visible(False)
    fig.tight_layout(); fig.savefig(HERE / "figures/order_full.png", dpi=170); plt.close(fig)
    print("\n".join(L))


if __name__ == "__main__":
    main()
