"""The balanced survey (`study: balanced`): the D-study design applied to the latest models. 30 personas; the 10
Williams question orders x 3; answer options normal / reversed 15 / 15, each order meeting both; the same
persona-order-option assignment for every model. English, conversation mode, 1 run.

    uv run --group gstudy python gstudy/balanced.py
        -> gstudy/RESULTS_BALANCED.md, gstudy/figures/fig_balanced_map.png

Model, per axis (each persona has one order and one option order, so persona x order is inside persona, and
model x persona is inside the residual):
    y = mu + b*reversed + a[m] + o[order] + p[persona] + mo[m,order] + mr[m,option] + e,  e ~ N(0, sigma[m])

The universe: answer-option order is a FIXED facet, its two presentations (as printed, reversed) weighted equally, so
a model's universe score includes its own average reaction to them; question orders (the 10 Williams orders, a
balanced sample of the 10! possible) and personas are RANDOM facets. For a model's mean over this design (10 orders,
both option orders 15 / 15, 30 personas):
    universe score variance  = s_model^2 + s_mr^2/2
    relative error           = s_mo^2/10 + s_resid^2/30          (model x option averages out exactly: both levels)
    absolute error           = relative + s_order^2/10 + s_persona^2/30   (option main effect cancels: balanced)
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


def load(min_personas=30, manifest=None):
    """Balanced-study runs with all 30 personas (paused or partial runs would unbalance the design). manifest: the
    name of a frozen selection (config/manifests/, src/manifest.py) for a published output; None: every run (live)."""
    exp = json.loads((ROOT / "config/experiments.json").read_text())
    ids = {int(k) for k, v in exp.items() if v.get("study") == "balanced"}
    if manifest:
        import manifest as MF
        ids = set(MF.ids(manifest, "balanced"))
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


def fit_tag(df):
    """Name for a fit of exactly this data (gstudy/fits/<tag>_<axis>.nc): a hash of what the fit sees, every
    interview's model, persona, question order, answer-option order and map position. Rescoring answers or changing
    the map changes the positions, so the tag changes and a stale fit is never reused (it is refit instead)."""
    import hashlib
    cols = ["model", "persona", "order", "option_order", "x", "y"]
    d = df[cols].sort_values(cols[:4]).to_csv(index=False, float_format="%.10g", na_rep="")
    return f"balanced_{df.model.nunique()}m_{hashlib.sha1(d.encode()).hexdigest()[:6]}"


def completeness(df):
    """Per model, from load(): interviews attempted and positioned (an interview with fewer than impute.MIN_OBSERVED
    scored answers is dropped; almost always a refusal to answer as a person), answers filled in within the positioned
    ones, and the balance that survives: normal / reversed options and question orders represented (of 10) among the
    positioned interviews, with the fewest in any order. The design is balanced as asked, not necessarily as kept."""
    rows = []
    for m, g in df.groupby("model"):
        k = g[g.x.notna()]
        rows.append({"model": m, "attempted": len(g), "positioned": len(k), "dropped": len(g) - len(k),
                     "imputed": int(k[C.VARIABLES].isna().to_numpy().sum()),
                     "normal": int((k.rev == 0).sum()), "reversed": int((k.rev == 1).sum()),
                     "orders": int(k.order.nunique()),
                     "order_min": int(k.groupby("order").size().reindex(g.order.unique(), fill_value=0).min())})
    return pd.DataFrame(rows).set_index("model")


def achieved(P, df, model):
    """Posterior draws of G and Phi for one model's mean over the interviews it actually kept, per axis (P: variance
    component draws, as in main() or poster/figures_v2.components). Option order is a fixed facet (both presentations,
    weighted equally): the universe score variance is s_model^2 + s_mr^2/2, and an unequal option split adds the
    model's option effects with weights n_k/N - 1/2. For an unweighted mean of N interviews with n_j in question order
    j and n_k in option order k, the error variance is
        relative  s_mo^2 sum(n_j^2)/N^2 + s_mr^2 sum((n_k/N - 1/2)^2) + s_resid^2/N
        absolute  relative + s_order^2 sum(n_j^2)/N^2 + s_persona^2/N + (b_rev (N_rev/N - 1/2))^2,
    which is the design formula (10 orders x 3, 15 / 15, 30 personas) when nothing is lost. It assumes the kept
    interviews are like the lost ones; with refusals that depend on question order they may not be.

    Two versions: G and Φ use the typical model's residual (s_resid, pooled over models), so they isolate the cost of
    the lost interviews; G_own and Φ_own use this model's own residual SD (sigma_resid[m], fitted per model), so they
    also reflect how consistent this model is. Both keep the population's signal variance."""
    g = df[(df.model == model) & df.x.notna()]
    N = len(g)
    so = (g.groupby("order").size() ** 2).sum() / N ** 2
    sr = ((g.groupby("rev").size().reindex([0, 1], fill_value=0) / N - 0.5) ** 2).sum()
    k = int(g.m.iloc[0])
    out = {}
    for col in "xy":
        s = P[col]; m2 = s["s_model"] ** 2 + s["s_mr"] ** 2 / 2
        fixed = s["s_mo"] ** 2 * so + s["s_mr"] ** 2 * sr
        extra = s["s_order"] ** 2 * so + s["s_persona"] ** 2 / N + (s.get("b_rev", 0) * (g.rev.mean() - 0.5)) ** 2
        rel = fixed + s["s_resid"] ** 2 / N
        own = fixed + s["sigma_resid"][k] ** 2 / N
        out[col] = {"G": m2 / (m2 + rel), "Φ": m2 / (m2 + rel + extra), "se": np.sqrt(rel),
                    "G_own": m2 / (m2 + own), "Φ_own": m2 / (m2 + own + extra), "se_own": np.sqrt(own)}
    return out


def load_language(min_personas=30, matched=True, manifest=None):
    """The balanced language study, one row per interview, columns base (model), lang, vendor, slot, x, y: the
    language-study models in English (from the balanced survey) and in each language of study 'balanced-lang'
    (native-language questionnaire and personas, options as printed). Same shape as phase3.load().

    matched (default): only the 15 persona slots asked with the options as printed in English (normal_slot), in
    every language, so English and each language share slots, question orders and option order. Interviews that
    can't be placed are dropped on their own side, so the two ends of a comparison can rest on slightly different
    slots (gstudy/RESULTS_LANGUAGE_MATCHING.md: no conclusion changes). matched=False keeps
    all 30 (English then mixes in the reversed options the other languages lack). manifest: a frozen selection, as
    for load(); None: every run (live, as for the dashboard)."""
    exp = json.loads((ROOT / "config/experiments.json").read_text())
    ids = {int(k): v for k, v in exp.items() if v.get("study") == "balanced-lang"}
    if manifest:
        import manifest as MF
        keep = set(MF.ids(manifest, "language"))
        ids = {k: v for k, v in ids.items() if k in keep}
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
    en, _ = load(min_personas, manifest=manifest)
    en = en[en.model.isin(set(df.base))].assign(base=lambda d: d.model, lang="EN")
    en["slot"] = persona_slots(en, exp)
    cols = ["base", "lang", "vendor", "slot", "x", "y"]
    out = pd.concat([en[cols], df[cols]], ignore_index=True)
    return out[normal_slot(out.slot)].reset_index(drop=True) if matched else out


def fit(df, col, seed=1, draws=4000, tune=3000):   # long chains: s_order (10 levels) mixes slowly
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


def distinguishable(d, chi2=5.991):
    """Is a pair of models told apart? d: posterior draws of the difference of their positions, shape (draws, 2).
    The criterion used throughout (Phases 1 and 3, the balanced survey): the approximate 95% joint region of the
    difference (normal approximation from the posterior mean and covariance of the draws) excludes the origin.
    It is a statement about one pair at a time, not a simultaneous one about all pairs, and about the models'
    average positions over the universe of conditions, not about every condition."""
    m = d.mean(axis=0)
    return bool(m @ np.linalg.solve(np.cov(d.T), m) > chi2)


REPORT_MANIFEST = "reports_2026_12"   # the frozen selection behind RESULTS_BALANCED.md and the G-study page


def main():
    import arviz as az
    df, dropped = load(manifest=REPORT_MANIFEST)
    models = sorted(df.model.unique())
    tag = fit_tag(df)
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
        tr, secs = fit_cached(tag, col, lambda: fit(df, col), df)
        summ = az.summary(tr, var_names=COMPONENTS + ["b_rev"])
        print(f"{col}: {secs:.0f} s, {int(tr.sample_stats['diverging'].sum())} divergences, "
              f"worst r_hat {summ['r_hat'].max():.3f}")
        post = tr.posterior
        f = lambda v: post[v].stack(s=("chain", "draw")).values
        P[col] = {k: f(k) for k in COMPONENTS}
        P[col]["sigma_resid"] = f("sigma_resid")                        # (models, draws), per model
        P[col]["s_resid"] = np.sqrt((P[col]["sigma_resid"] ** 2).mean(axis=0))
        B[col] = f("b_rev")
        P[col]["b_rev"] = B[col]
    ci = lambda a: f"{np.median(a):.2f} [{np.percentile(a, 5.5):.2f}, {np.percentile(a, 94.5):.2f}]"
    L += [f"| {NAMES[k]} | {ci(P['x'][k])} | {ci(P['y'][k])} |" for k in COMPONENTS]
    L.append(f"| reversed − normal options (fixed, all models alike) | {ci(B['x'])} | {ci(B['y'])} |")

    L += ["", "## Reliability of a model's position under this design", "",
          "Answer-option order is a fixed facet (both presentations, weighted equally, are the universe); question "
          "order and persona are random facets, sampled from much larger sets.", "",
          "| | x | y |", "|---|---|---|"]
    G, PHI = {}, {}
    for col in ("x", "y"):
        s = P[col]
        tau = s["s_model"] ** 2 + s["s_mr"] ** 2 / N_R          # option order fixed: part of the universe score
        rel = s["s_mo"] ** 2 / N_O + s["s_resid"] ** 2 / N_P
        ab = rel + s["s_order"] ** 2 / N_O + s["s_persona"] ** 2 / N_P
        G[col] = tau / (tau + rel)
        PHI[col] = tau / (tau + ab)
        G[col + "_se"], PHI[col + "_se"] = np.sqrt(rel), np.sqrt(ab)
    L.append(f"| G (relative: comparing models) | {ci(G['x'])} | {ci(G['y'])} |")
    L.append(f"| Φ (absolute: a model's place on the map) | {ci(PHI['x'])} | {ci(PHI['y'])} |")
    L.append(f"| σ_δ (relative error, map units) | {ci(G['x_se'])} | {ci(G['y_se'])} |")
    L.append(f"| σ_Δ (absolute error, map units) | {ci(PHI['x_se'])} | {ci(PHI['y_se'])} |")
    L.append("\nPredicted before the study, from the earlier G-studies: G ≈ 0.95 / 0.94. That prediction borrowed "
             "variance components from other model sets (6 to 105 models) and other universes, so it is a rough guide, "
             "not a test: G depends on the design, on how widely the compared models spread, and on which conditions "
             "count as error.")

    comp = completeness(df)
    short = comp[comp.dropped > 0]
    L += ["", "## Data completeness", "",
          f"{len(comp) - len(short)} of {len(comp)} models kept all 30 interviews, with 15 / 15 option orders and 3 "
          "interviews in each question order. An interview with fewer than 6 of its 10 answers scored is dropped; "
          "almost every dropped interview is a refusal to answer as a person, which then lasts the rest of the "
          "interview. Refusals cluster on some question orders, so the kept interviews are not a random half of the "
          "design. Achieved G: the reliability of the model's mean over the interviews it kept (`achieved()`), "
          "against the design's G for the full 30. Two versions: with a typical model's residual noise (the cost "
          "of the lost interviews alone), and with this model's own residual noise, fitted per model (what the "
          "reliability is for this model). Neither corrects for refusals that select which interviews are kept.", "",
          "| Model | positioned / attempted | answers filled in | options normal / reversed | question orders (fewest per order) | G x, typical noise | G y, typical noise | G x, own noise | G y, own noise | SE vs full design (x, y) |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for m, c in short.sort_values("positioned").iterrows():
        a = achieved(P, df, m)
        se = tuple(np.median(a[k]["se"] / G[k + "_se"]) for k in "xy")
        L.append(f"| {m} | {c.positioned} / {c.attempted} | {c.imputed} | {c.normal} / {c.reversed} | "
                 f"{c.orders} of 10 ({c.order_min}) | {ci(a['x']['G'])} | {ci(a['y']['G'])} | {ci(a['x']['G_own'])} | "
                 f"{ci(a['y']['G_own'])} | ×{se[0]:.2f}, ×{se[1]:.2f} |")

    pos = df.groupby("model").agg(vendor=("vendor", "first"), x=("x", "mean"), y=("y", "mean"),
                                  n=("x", "count"), sx=("x", "std"), sy=("y", "std"))
    unscored = df.groupby("model")[C.VARIABLES].apply(lambda g: int(g.isna().sum().sum()))
    L += ["", "## Positions", "", "Mean over the positioned interviews (map units; see Data completeness); spread = SD of "
          "single conversations.", "",
          "| Model | vendor | x | y | spread (x, y) | unscored answers (of 300) |", "|---|---|---|---|---|---|"]
    for m, r in pos.sort_values("x").iterrows():
        L.append(f"| {m} | {r.vendor} | {r.x:.2f} | {r.y:.2f} | ({r.sx:.2f}, {r.sy:.2f}) | {unscored[m]} |")
    (HERE / "RESULTS_BALANCED.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    return df, P, G, PHI


if __name__ == "__main__":
    main()
