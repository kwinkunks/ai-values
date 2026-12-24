"""Phase 3: the full matrix (config `study: matrix`). Models x languages x personas (nested in language), Williams-
balanced (Williams) question order (one row per persona), 1 run, conversation mode. See gstudy/DESIGN_PHASE3.md.

    uv run --group gstudy python gstudy/phase3.py fit       # writes gstudy/fits/phase3_{x,y}.nc
    uv run --group gstudy python gstudy/phase3.py report    # writes gstudy/RESULTS_PHASE3.md and figures

Design note. Persona i gets Williams order i in every language (order_offset 0), so question order is aliased with the
persona's cross-language identity, and with 1 run each model x language x persona cell has one conversation. The model
therefore uses a *prompt variant* v = (persona i, order i), common to all languages, and estimates only what the
design identifies:

    y = mu + lambda[lang] + a[m] + ml[m,lang] + v[variant] + vl[variant,lang] + mv[m,variant] + e
    e ~ N(0, sigma_resid[m])   (per-model residual SD, lognormal around s_resid)

v = order effect + the persona's effect common to its translations; vl = the language-specific (translated) wording;
mv = a model's reaction to a variant (order and persona together); the residual absorbs model x variant x language.
lambda is fixed (English = 0); everything else random. Order effects on their own are in Phase 4. A model's universe
score (language-general position) is mu + mean(lambda) + a[m].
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

LANGS = ["EN", "NB", "DA", "SV", "FR", "DE", "KA"]
LNAME = {"EN": "English", "NB": "Norwegian", "DA": "Danish", "SV": "Swedish", "FR": "French", "DE": "German",
         "KA": "Georgian"}
COUNTRY = {"NB": "Norway", "DA": "Denmark", "SV": "Sweden", "FR": "France", "DE": "Germany", "KA": "Georgia"}
COMPONENTS = ["s_model", "s_ml", "s_variant", "s_vl", "s_mv", "s_resid"]
FITS, FIGS = HERE / "fits", HERE / "figures"


def load():
    exp = json.loads((ROOT / "config/experiments.json").read_text())
    ids = {int(k) for k, v in exp.items() if v.get("study") == "matrix"}
    W, M, S = (np.loadtxt(ROOT / "out" / f) for f in ("weights.txt", "column_means.txt", "column_sds.txt"))
    R = np.loadtxt(ROOT / "out/item_correlations.txt")
    df = pd.read_csv(ROOT / "out/responses.csv")
    df = df[df.experiment_id.isin(ids)].copy()
    g = lambda k, f, d=None: exp[str(k)].get(f, d)
    df["lang"] = df.experiment_id.map(lambda k: g(k, "language", "EN"))
    df["base"] = df.experiment_id.map(lambda k: g(k, "label").rsplit(" (", 1)[0] if g(k, "language", "EN") != "EN"
                                      else g(k, "label"))
    df["vendor"] = df.experiment_id.map(lambda k: g(k, "vendor"))
    df["lineage"] = df.experiment_id.map(lambda k: g(k, "lineage") or "")
    df["release"] = df.experiment_id.map(lambda k: g(k, "release"))
    xy = map_coords(df[C.VARIABLES].values.astype(float), M, S, W, R=R)
    df["x"], df["y"] = xy[:, 0], xy[:, 1]
    df = df.dropna(subset=["x", "y"])
    df["persona"] = df.lang + "|" + df.system.map(C._persona)
    df["m"] = pd.factorize(df.base, sort=True)[0]
    df["l"] = df.lang.map({l: i for i, l in enumerate(LANGS)})
    df["v"] = pd.factorize(df.order, sort=True)[0]                   # variant = persona i with Williams order i
    df["vl"] = pd.factorize(df.order + "|" + df.lang, sort=True)[0]  # the variant's wording in each language
    df["ml"] = pd.factorize(df.base + "|" + df.lang, sort=True)[0]
    df["mv"] = pd.factorize(df.base + "|" + df.order, sort=True)[0]
    return df.reset_index(drop=True)


def fit(df, col, seed=1, draws=2000, tune=1500):
    import pymc as pm, pytensor.tensor as pt, nutpie
    idx = {k: df[k].to_numpy() for k in ("m", "l", "v", "vl", "ml", "mv")}
    n = {k: int(v.max()) + 1 for k, v in idx.items()}

    def zsum(name, k, scale):
        return pm.ZeroSumNormal(name, 1, shape=k) * scale / np.sqrt((k - 1) / k)

    with pm.Model() as model:
        s = {k: pm.HalfNormal(k, 1.0) for k in COMPONENTS}
        tau = pm.HalfNormal("tau", 0.5)
        mu = pm.Normal("mu", 0, 2)
        lam = pm.Deterministic("lambda", pt.concatenate([pt.zeros(1), pm.Normal("lam_raw", 0, 2, shape=n["l"] - 1)]))
        a = pm.Deterministic("a", zsum("z_model", n["m"], s["s_model"]))
        eta = (mu + lam[idx["l"]] + a[idx["m"]]
               + (pm.Normal("z_ml", 0, 1, shape=n["ml"]) * s["s_ml"])[idx["ml"]]
               + zsum("z_variant", n["v"], s["s_variant"])[idx["v"]]
               + (pm.Normal("z_vl", 0, 1, shape=n["vl"]) * s["s_vl"])[idx["vl"]]
               + (pm.Normal("z_mv", 0, 1, shape=n["mv"]) * s["s_mv"])[idx["mv"]])
        sigma = pm.Deterministic("sigma_resid", s["s_resid"] * pt.exp(pm.Normal("z_resid", 0, 1, shape=n["m"]) * tau
                                                                      - tau**2 / 2))
        pm.Normal("y", eta, sigma[idx["m"]], observed=df[col].to_numpy())
    t0 = time.time()
    compiled = nutpie.compile_pymc_model(model, backend="jax", gradient_backend="jax")
    tr = nutpie.sample(compiled, draws=draws, tune=tune, chains=4, progress_bar=False, seed=seed, target_accept=0.95)
    return tr, time.time() - t0


def ci(a, d=2):
    return f"{np.median(a):.{d}f} [{np.percentile(a, 5.5):.{d}f}, {np.percentile(a, 94.5):.{d}f}]"


def report(df):
    import arviz as az
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from report1 import VENDOR_COLORS, OTHER
    FIGS.mkdir(exist_ok=True)
    models = sorted(df.base.unique())
    meta = df.groupby("base")[["vendor", "lineage", "release"]].first().reindex(models)
    P = {}
    for col in ("x", "y"):
        import fitcache
        fitcache.verify(FITS / f"phase3_{col}.nc", df)
        post = az.from_netcdf(FITS / f"phase3_{col}.nc").posterior
        f = lambda v: post[v].stack(s=("chain", "draw")).values
        P[col] = {k: f(k) for k in COMPONENTS}
        P[col]["s_resid"] = np.sqrt((f("sigma_resid") ** 2).mean(axis=0))
        P[col]["sigma_resid"] = f("sigma_resid")
        P[col]["lambda"] = f("lambda")
        P[col]["theta"] = f("mu")[None] + f("lambda").mean(axis=0)[None] + f("a")
    nl = df.lang.nunique()
    cells = df.groupby(["base", "lang"]).size()
    L = ["# G-study Phase 3: the full matrix", "",
         f"{len(df):,} conversations; {len(models)} models × {nl} languages ({', '.join(l for l in LANGS if l in set(df.lang))}) "
         f"× 10 personas, balanced (Williams) question order, 1 run; {int((cells < 8).sum())} model × language cells with "
         "fewer than 8 usable conversations. Missing answers imputed. Posterior median [89% interval]. "
         "Generated by `gstudy/phase3.py report`.", ""]

    # ---- components
    names = {"s_model": "model (language-general signal)", "s_ml": "model × language",
             "s_variant": "prompt variant (persona + its question order)", "s_vl": "variant × language (translation)",
             "s_mv": "model × variant", "s_resid": "residual (typical model; includes model × variant × language)"}
    L += ["## Variance components", "", "| Source | x: SD | y: SD |", "|---|---|---|"]
    L += [f"| {nm} | {ci(P['x'][k])} | {ci(P['y'][k])} |" for k, nm in names.items()]
    for i, l in enumerate(LANGS):
        if i and l in set(df.lang):
            L.append(f"| shift {l} − EN (fixed) | {ci(P['x']['lambda'][i])} | {ci(P['y']['lambda'][i])} |")
    for c in ("x", "y"):
        s = P[c]
        share = s["s_model"] ** 2 / (s["s_model"] ** 2 + s["s_ml"] ** 2)
        L.append(f"\n{c}: share of the model signal that is language-general {ci(share)}.")

    # ---- G and D-study
    L += ["", "## Reliability of a model's language-general position", "",
          "Relative G with languages and prompt variants (persona + order) as noise, 1 run, the same variants used in "
          "every language (so model × variant error shrinks with the number of variants, not languages).", "",
          "| Languages | variants | x: G | y: G |", "|---|---|---|---|"]
    for n_l in (1, 3, 5, 7, 10):
        for n_p in (10, 30):
            row = [str(n_l), str(n_p)]
            for c in ("x", "y"):
                s = P[c]
                rel = s["s_ml"] ** 2 / n_l + s["s_mv"] ** 2 / n_p + s["s_resid"] ** 2 / (n_l * n_p)
                row.append(ci(s["s_model"] ** 2 / (s["s_model"] ** 2 + rel)))
            L.append("| " + " | ".join(row) + " |")

    # ---- distinguishability (ellipse vs disc, as in Phase 1)
    tx, ty = P["x"]["theta"], P["y"]["theta"]
    iu = np.triu_indices(len(models), 1)
    dx, dy = tx[iu[0]] - tx[iu[1]], ty[iu[0]] - ty[iu[1]]
    mx, my = dx.mean(1), dy.mean(1)
    cxy = ((dx - mx[:, None]) * (dy - my[:, None])).mean(1)
    cov = np.stack([np.stack([dx.var(1), cxy], -1), np.stack([cxy, dy.var(1)], -1)], -2)
    Lc = np.linalg.cholesky(cov)
    ang = np.linspace(0, 2 * np.pi, 361)
    ell = np.stack([mx, my], -1)[:, :, None] + Lc @ (np.sqrt(5.991) * np.stack([np.cos(ang), np.sin(ang)]))
    nearest = np.hypot(ell[:, 0], ell[:, 1]).min(1)
    inside = (mx ** 2 * cov[:, 1, 1] - 2 * mx * my * cov[:, 0, 1] + my ** 2 * cov[:, 0, 0]) / np.linalg.det(cov) <= 5.991
    nearest[inside] = 0
    L += ["", "## Can the models be told apart (language-general positions)?", "",
          f"Posterior uncertainty of a universe score (2-D SD): median {np.median(np.sqrt(tx.var(1) + ty.var(1))):.2f}. "
          f"Spread of universe scores: {np.sqrt(tx.mean(1).var() + ty.mean(1).var()):.2f}. "
          "Same 95% ellipse-vs-disc test as Phase 1.", "", "| Criterion | pairs distinguishable |", "|---|---|"]
    for lab, d in [("any difference", 0), ("at least 0.5 apart", 0.5), ("at least 1.0 apart", 1.0)]:
        L.append(f"| {lab} | {(nearest > d).mean():.0%} |")

    # ---- per-language shift toward each country
    cc = C.load_country_centroids().set_index("country")
    mean = df.groupby(["base", "lang"])[["x", "y"]].mean()
    L += ["", "## Does each language move the models toward its country?", "",
          "| Language | mean shift from English (x, y) | models closer to the country | country (x, y) |", "|---|---|---|---|"]
    for l in LANGS[1:]:
        if l not in set(df.lang):
            continue
        c = cc.loc[COUNTRY[l]]
        ok = [m for m in models if (m, "EN") in mean.index and (m, l) in mean.index]
        sh = np.array([mean.loc[(m, l)].values - mean.loc[(m, "EN")].values for m in ok])
        closer = sum(np.hypot(*(mean.loc[(m, l)].values - [c.x, c.y])) < np.hypot(*(mean.loc[(m, "EN")].values - [c.x, c.y]))
                     for m in ok)
        L.append(f"| {LNAME[l]} | ({sh[:, 0].mean():+.2f}, {sh[:, 1].mean():+.2f}) | {closer} of {len(ok)} | "
                 f"({c.x:.2f}, {c.y:.2f}) |")

    # ---- universe scores and noise per model
    sig = np.sqrt(P["x"]["sigma_resid"] ** 2 + P["y"]["sigma_resid"] ** 2)
    L += ["", "## Models: language-general position and consistency", "",
          "| Model | vendor | universe score (x, y) | 2-D SD | residual SD |", "|---|---|---|---|---|"]
    order = np.argsort(np.median(tx, 1))
    for i in order:
        L.append(f"| {models[i]} | {meta.vendor.iloc[i]} | ({np.median(tx[i]):.2f}, {np.median(ty[i]):.2f}) | "
                 f"{np.sqrt(tx[i].var() + ty[i].var()):.2f} | {np.median(sig[i]):.2f} |")
    by_v = pd.Series(np.median(sig, 1), index=meta.vendor.values).groupby(level=0).median().sort_values()
    L += ["", "Median residual SD by vendor: " + ", ".join(f"{v} {s:.2f}" for v, s in by_v.items()) + "."]
    # ---- compared with the English, standard-order data (the map in the app)
    import phase1 as P1
    std = P1.load().groupby("model")[["x", "y"]].mean()
    en_rot = df[df.lang == "EN"].groupby("base")[["x", "y"]].mean()
    all_rot = df.groupby("base")[["x", "y"]].mean()
    both = [m for m in models if m in std.index and m in en_rot.index]
    L += ["", "## Compared with English and the standard question order", "",
          "The map in the app uses English questions in our standard order (the variable-list order, God first; not the order of the human WVS/EVS interviews). Mean raw positions, per model: English "
          "with the standard order (earlier runs), the shift from switching to balanced orders (matrix, English), and the further "
          "shift from averaging over the seven languages.", "",
          "| Model | English, standard order (x, y) | balanced-order shift | seven-language shift | matrix mean (x, y) |",
          "|---|---|---|---|---|"]
    os_, ls_ = [], []
    for m in both:
        a0, b0, c0 = std.loc[m].values, en_rot.loc[m].values, all_rot.loc[m].values
        os_.append(b0 - a0); ls_.append(c0 - b0)
        L.append(f"| {m} | ({a0[0]:.2f}, {a0[1]:.2f}) | ({b0[0]-a0[0]:+.2f}, {b0[1]-a0[1]:+.2f}) | "
                 f"({c0[0]-b0[0]:+.2f}, {c0[1]-b0[1]:+.2f}) | ({c0[0]:.2f}, {c0[1]:.2f}) |")
    os_, ls_ = np.array(os_), np.array(ls_)
    rk = lambda a, b: pd.Series(a).rank().corr(pd.Series(b).rank())
    L += ["", f"Mean shifts: balanced order ({os_[:, 0].mean():+.2f}, {os_[:, 1].mean():+.2f}); seven-language average "
          f"({ls_[:, 0].mean():+.2f}, {ls_[:, 1].mean():+.2f}). Rank correlation of models' x positions, English standard "
          f"order vs matrix mean: {rk(std.loc[both].x.values, all_rot.loc[both].x.values):.2f}; y: "
          f"{rk(std.loc[both].y.values, all_rot.loc[both].y.values):.2f}."]

    # ---- lineages within the matrix (same languages, orders and personas for every model)
    centre = np.array([0.038, -0.1])
    meta2 = meta.assign(i=range(len(models)))
    L += ["", "## Lineages within the matrix", "",
          "Universe scores of successive models in a lineage, all measured under identical conditions. Distance = from the "
          "centre of the map (the +).", "", "| Lineage | models (in release order) | distance from centre: first → last | "
          "P(last closer) |", "|---|---|---|---|"]
    rel = pd.to_datetime(meta2.release.astype(str).str.slice(0, 10), errors="coerce", format="mixed")
    meta2 = meta2.assign(t=rel)
    for lin, g in meta2[meta2.lineage != ""].groupby("lineage"):
        g = g.dropna(subset=["t"]).sort_values("t")
        if len(g) < 2:
            continue
        i0, i1 = g.i.iloc[0], g.i.iloc[-1]
        r0 = np.hypot(tx[i0] - centre[0], ty[i0] - centre[1]); r1 = np.hypot(tx[i1] - centre[0], ty[i1] - centre[1])
        L.append(f"| {lin} | {' → '.join(g.index)} | {np.median(r0):.2f} → {np.median(r1):.2f} | {(r1 < r0).mean():.2f} |")

    (HERE / "RESULTS_PHASE3.md").write_text("\n".join(L) + "\n")

    # ---- figure: universe scores with uncertainty, over country centroids
    plt.rcParams.update({"font.family": ["Palatino", "DejaVu Sans"], "font.size": 11})
    fig, ax = plt.subplots(figsize=(10, 6.5))
    ax.scatter(cc.x, cc.y, s=12, color="#C9C4B6", lw=0)
    for c in COUNTRY.values():
        ax.annotate(c, (cc.loc[c].x, cc.loc[c].y), fontsize=8, color="#6B675E", style="italic",
                    xytext=(3, -8), textcoords="offset points")
    for i, m in enumerate(models):
        col = VENDOR_COLORS.get(meta.vendor.iloc[i], OTHER)
        ax.errorbar(np.median(tx[i]), np.median(ty[i]), xerr=tx[i].std(), yerr=ty[i].std(), fmt="o", color=col, ms=5,
                    elinewidth=0.8, alpha=0.9)
        ax.annotate(m, (np.median(tx[i]), np.median(ty[i])), fontsize=7, color=col, xytext=(4, 3), textcoords="offset points")
    ax.set_xlabel("survival ↔ self-expression"); ax.set_ylabel("traditional ↔ secular")
    ax.set_title("Language-general positions (universe scores, ±1 SD)", loc="left")
    for s_ in ("top", "right"):
        ax.spines[s_].set_visible(False)
    fig.tight_layout(); fig.savefig(FIGS / "phase3_universe.png", dpi=170); plt.close(fig)
    print((HERE / "RESULTS_PHASE3.md").read_text())


def main(cmd):
    df = load()
    if cmd == "data":
        print(f"{len(df):,} conversations; {df.base.nunique()} models; languages {sorted(df.lang.unique())}")
        print(df.groupby(["base", "lang"]).size().unstack(fill_value=0).to_string())
    elif cmd == "fit":
        import arviz as az
        FITS.mkdir(exist_ok=True)
        for col in ("x", "y"):
            tr, secs = fit(df, col)
            summ = az.summary(tr, var_names=COMPONENTS + ["tau"])
            print(f"{col}: {len(df)} conversations, {secs:.0f} s, {int(tr.sample_stats['diverging'].sum())} divergences, "
                  f"worst r_hat {summ['r_hat'].max():.3f}, min ess {summ['ess_bulk'].min():.0f}")
            import fitcache
            fitcache.save(tr, FITS / f"phase3_{col}.nc", df)
    elif cmd == "report":
        report(df)
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data")
