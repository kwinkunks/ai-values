"""Phase 4 of the G-study: question order, the first answer, and conversation vs zero-shot. See gstudy/PLAN.md.

    uv run --group gstudy python gstudy/phase4.py fit       # Bayesian order facet, writes gstudy/fits/phase4_{x,y}.nc
    uv run --group gstudy python gstudy/phase4.py report    # writes gstudy/RESULTS_PHASE4.md and figures

Data: the order study (config `study: order`, experiments 2700-2735). Nine models x four conditions:
  control   conversation, standard order (F063 first), 1 run
  balanced   conversation, Williams-square order (every item in every position once; every item follows every other
            once), 2 runs with different order assignments
  zero-shot every question in a fresh conversation, 1 run
30 personas each.

Parts:
  1. Positions: each model's mean position per condition, shift from control (bootstrap over personas).
  2. Order as a facet (balanced-order runs): y = mu + a[m] + o[order] + mo[m,order] + b[p] + mp[m,p] + e (sd per model);
     how much variance the question order adds, compared with persona wording and residual.
  3. Item position effects: does an item's answer change when it is asked first, or later, in the conversation?
  4. Carry-over: are adjacent answers more alike than distant ones in the same conversation, and more than the
     same pair asked zero-shot? Is the first answer special?
  5. Missing answers (refusals, unscorable replies) by condition.
Positions use imputed answers (as everywhere); item-level parts use observed answers only.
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

V = C.VARIABLES
NAMES = {"F063": "God important", "Y003": "child qualities", "F120": "abortion", "G006": "national pride",
         "E018": "respect for authority", "Y002": "national goals", "A008": "happiness", "F118": "homosexuality",
         "E025": "petition", "A165": "trust"}
FITS = HERE / "fits"
FIGS = HERE / "figures"
RNG = np.random.default_rng(4)


def load():
    exp = json.loads((ROOT / "config/experiments.json").read_text())
    ids = {int(k) for k, v in exp.items() if v.get("study") == "order"}
    W, M, S = (np.loadtxt(ROOT / "out" / f) for f in ("weights.txt", "column_means.txt", "column_sds.txt"))
    R = np.loadtxt(ROOT / "out/item_correlations.txt")
    df = pd.read_csv(ROOT / "out/responses.csv")
    df = df[df.experiment_id.isin(ids)].copy()
    g = lambda k, f, d=None: exp[str(k)].get(f, d)
    df["model"] = df.experiment_id.map(lambda k: g(k, "label"))
    df["vendor"] = df.experiment_id.map(lambda k: g(k, "vendor"))
    df["cond"] = df.experiment_id.map(lambda k: "zero-shot" if g(k, "zero_shot") else
                                      ("balanced" if g(k, "question_order", "standard") != "standard" else "control"))
    df["persona"] = df.system.map(C._persona)
    df["order"] = df["order"].where(df.cond == "balanced", ",".join(V)) if "order" in df else ",".join(V)
    xy = map_coords(df[V].values.astype(float), M, S, W, R=R)
    df["x"], df["y"] = xy[:, 0], xy[:, 1]
    Z = (df[V].values - M) / S                                    # item answers in human-SD units
    for i, v in enumerate(V):
        df["z_" + v] = Z[:, i]
    return df.reset_index(drop=True)


def boot_mean(a, n=2000):
    a = np.asarray(a)
    idx = RNG.integers(0, len(a), (n, len(a)))
    return a[idx].mean(axis=1)


def fmt(x, lo, hi, d=2):
    return f"{x:.{d}f} [{lo:.{d}f}, {hi:.{d}f}]"


# ---------------------------------------------------------------------------------------------- part 2: Bayes

def fit_order(df, col, seed=1, draws=2000, tune=1500):
    import pymc as pm, pytensor.tensor as pt, nutpie
    d = df[(df.cond == "balanced")].dropna(subset=[col]).copy()
    for k, c in (("m", "model"), ("o", "order"), ("p", "persona")):
        d[k] = pd.factorize(d[c], sort=True)[0]
    d["mo"] = pd.factorize(d.model + "|" + d.order, sort=True)[0]
    d["mp"] = pd.factorize(d.model + "|" + d.persona, sort=True)[0]
    m, o, p, mo, mp = (d[k].to_numpy() for k in ("m", "o", "p", "mo", "mp"))
    Mn, On, Pn, MO, MP = (int(v.max()) + 1 for v in (m, o, p, mo, mp))

    def zsum(name, n, scale):
        return pm.ZeroSumNormal(name, 1, shape=n) * scale / np.sqrt((n - 1) / n)

    with pm.Model() as model:
        s = {k: pm.HalfNormal(k, 1.0) for k in ["s_model", "s_order", "s_mo", "s_persona", "s_mp", "s_resid"]}
        tau = pm.HalfNormal("tau", 0.5)
        mu = pm.Normal("mu", 0, 2)
        eta = (mu + zsum("z_model", Mn, s["s_model"])[m] + zsum("z_order", On, s["s_order"])[o]
               + (pm.Normal("z_mo", 0, 1, shape=MO) * s["s_mo"])[mo]
               + zsum("z_persona", Pn, s["s_persona"])[p] + (pm.Normal("z_mp", 0, 1, shape=MP) * s["s_mp"])[mp])
        sigma = s["s_resid"] * pt.exp(pm.Normal("z_resid", 0, 1, shape=Mn) * tau - tau**2 / 2)
        pm.Deterministic("sigma_resid", sigma)
        pm.Normal("y", eta, sigma[m], observed=d[col].to_numpy())
    t0 = time.time()
    compiled = nutpie.compile_pymc_model(model, backend="jax", gradient_backend="jax")
    tr = nutpie.sample(compiled, draws=draws, tune=tune, chains=4, progress_bar=False, seed=seed, target_accept=0.95)
    return tr, time.time() - t0, len(d)


# ---------------------------------------------------------------------------------------------- report

def residuals(df):
    """Item residuals: answer (z) minus that model's mean for the item within the condition."""
    zc = ["z_" + v for v in V]
    r = df[zc] - df.groupby(["model", "cond"])[zc].transform("mean")
    r.columns = V
    return r


def main_report(df):
    import arviz as az
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    FIGS.mkdir(exist_ok=True)
    models = sorted(df.model.unique())
    L = ["# G-study Phase 4: question order, the first answer, and conversation vs zero-shot", "",
         f"Data: {len(df):,} conversations from {len(models)} models (order study, experiments 2700–2735). "
         "Conditions: *control* (conversation, standard order, F063 first), *balanced* (conversation, Williams-square "
         "order, 2 runs), *zero-shot* (each question in a fresh conversation). 30 personas each. Positions use "
         "imputed answers; item-level results use observed answers. Bayesian estimates are posterior medians. Intervals are 89% (Bayesian) or 89% bootstrap "
         "over conversations. Generated by `gstudy/phase4.py report`.", ""]
    L += ["Conversations per model and condition:", "", "| Model | control | balanced | zero-shot |", "|---|---|---|---|"]
    n = df.groupby(["model", "cond"]).size().unstack(fill_value=0)
    L += [f"| {m} | {n.loc[m].get('control', 0)} | {n.loc[m].get('balanced', 0)} | {n.loc[m].get('zero-shot', 0)} |"
          for m in models]

    # ---- 1. positions by condition
    L += ["", "## 1. Positions by condition", "",
          "Mean position per condition, and the shift from control (2-D distance), bootstrap over conversations. "
          "Spread = 2-D SD of single conversations (lower = more consistent).", "",
          "| Model | control (x, y) | balanced-order shift | zero-shot shift | spread: control / balanced / zero-shot |",
          "|---|---|---|---|---|"]
    shifts = []
    for m in models:
        g = {c: df[(df.model == m) & (df.cond == c)].dropna(subset=["x"]) for c in ("control", "balanced", "zero-shot")}
        if any(len(v) < 5 for v in g.values()):
            continue
        bx = {c: boot_mean(v.x) for c, v in g.items()}
        by = {c: boot_mean(v.y) for c, v in g.items()}
        row = [m, f"({g['control'].x.mean():.2f}, {g['control'].y.mean():.2f})"]
        for c in ("balanced", "zero-shot"):
            d = np.hypot(bx[c] - bx["control"], by[c] - by["control"])
            row.append(fmt(np.hypot(g[c].x.mean() - g["control"].x.mean(), g[c].y.mean() - g["control"].y.mean()),
                           *np.percentile(d, [5.5, 94.5])))
            shifts.append((m, c, g[c].x.mean() - g["control"].x.mean(), g[c].y.mean() - g["control"].y.mean()))
        row.append(" / ".join(f"{np.sqrt(v.x.var() + v.y.var()):.2f}" for v in g.values()))
        L.append("| " + " | ".join(row) + " |")
    sh = pd.DataFrame(shifts, columns=["model", "cond", "dx", "dy"])
    for c in ("balanced", "zero-shot"):
        s = sh[sh.cond == c]
        L.append(f"\nAverage shift, {c} − control: x {s.dx.mean():+.2f}, y {s.dy.mean():+.2f} "
                 f"(models moving right: {(s.dx > 0).sum()} of {len(s)}; up: {(s.dy > 0).sum()} of {len(s)}).")
    L.append("\nNote: the bootstrap distance is biased upward when the true shift is near zero (both means are noisy), "
             "so small shifts with intervals near 0.1–0.2 are consistent with no shift.")

    # ---- 2. order as a facet
    if (FITS / "phase4_x.nc").exists():
        L += ["", "## 2. Question order as a facet (balanced-order runs)", "",
              "Variance components of single-conversation positions, with question order (10 Williams orders) "
              "crossed with model and persona.", "", "| Source | x: SD | y: SD |", "|---|---|---|"]
        comps = {}
        for col in ("x", "y"):
            tr = az.from_netcdf(FITS / f"phase4_{col}.nc").posterior
            f = lambda v: tr[v].stack(s=("chain", "draw")).values
            comps[col] = {k: f(k) for k in ["s_model", "s_order", "s_mo", "s_persona", "s_mp"]}
            comps[col]["s_resid"] = np.sqrt((f("sigma_resid") ** 2).mean(axis=0))
        for k, lab in [("s_model", "model"), ("s_order", "order (moves every model alike)"),
                       ("s_mo", "model × order"), ("s_persona", "persona"), ("s_mp", "model × persona"),
                       ("s_resid", "residual (typical model)")]:
            L.append(f"| {lab} | {fmt(np.median(comps['x'][k]), *np.percentile(comps['x'][k], [5.5, 94.5]))} | "
                     f"{fmt(np.median(comps['y'][k]), *np.percentile(comps['y'][k], [5.5, 94.5]))} |")
        for col in ("x", "y"):
            c = comps[col]
            rel = lambda n_o: (c["s_mo"] ** 2 / n_o + c["s_mp"] ** 2 / 30 + c["s_resid"] ** 2 / (30 * n_o))
            g1 = c["s_model"] ** 2 / (c["s_model"] ** 2 + c["s_mo"] ** 2 + c["s_mp"] ** 2 / 30 + c["s_resid"] ** 2 / 30)
            L.append(f"\n{col}: order-related share of single-conversation variance (order + model × order) "
                     f"{np.median((c['s_order']**2 + c['s_mo']**2) / sum(c[k]**2 for k in c)):.0%}; "
                     f"G for 30 personas all asked in one fixed order {np.median(g1):.2f} "
                     f"(the fixed order's model × order effect counts as error).")

    # ---- 3. item position effects
    rot = df[df.cond == "balanced"].copy()
    res = residuals(rot)
    pos = rot["order"].str.split(",")
    L += ["", "## 3. Does an item's answer depend on where it is asked?", "",
          "Balanced runs only. Item answer in human-SD units, relative to the model's mean for that item. "
          "First = asked first; slope = change per position later (1–10). Bootstrap over conversations.", "",
          "| Item | asked first vs later | slope per position |", "|---|---|---|"]
    rows = []
    for v in V:
        p = pos.map(lambda o: o.index(v) + 1).to_numpy()
        r = res[v].to_numpy()
        ok = ~np.isnan(r)
        p, r = p[ok], r[ok]
        idx = RNG.integers(0, len(r), (2000, len(r)))
        first = np.array([r[i][p[i] == 1].mean() - r[i][p[i] > 1].mean() for i in idx])
        slope = np.array([np.polyfit(p[i], r[i], 1)[0] for i in idx])
        f0 = r[p == 1].mean() - r[p > 1].mean(); s0 = np.polyfit(p, r, 1)[0]
        rows.append((v, f0, *np.percentile(first, [5.5, 94.5]), s0, *np.percentile(slope, [5.5, 94.5])))
        L.append(f"| {v} {NAMES[v]} | {fmt(f0, *np.percentile(first, [5.5, 94.5]))} | "
                 f"{fmt(s0, *np.percentile(slope, [5.5, 94.5]), 3)} |")
    clear = [r[0] for r in rows if r[2] > 0 or r[3] < 0]
    L.append(f"\nItems whose first-position interval excludes zero: {', '.join(clear) or 'none'}.")

    # ---- 3b. is the first answer a zero-shot answer?
    zs_ = df[df.cond == "zero-shot"]
    L += ["", "### Is an answer to the first question a zero-shot answer?", "",
          "The first question is answered with no earlier questions in the conversation, like a zero-shot question. "
          "Per item: mean shift from *asked later* (balanced-order runs) to *asked first*, and to *zero-shot*, averaged over "
          "models; and the correlation of the two shifts across models.", "",
          "| Item | first − later | zero-shot − later | correlation across models | models |", "|---|---|---|---|---|"]
    for v in V:
        p_ = pos.map(lambda o: o.index(v) + 1)
        z = rot["z_" + v]
        pairs = []
        for m in models:
            later = z[(rot.model == m) & (p_ > 1)].mean(); first = z[(rot.model == m) & (p_ == 1)].mean()
            zero = zs_.loc[zs_.model == m, "z_" + v].mean()
            if np.isfinite([later, first, zero]).all():
                pairs.append((first - later, zero - later))
        o = np.array(pairs)
        L.append(f"| {v} {NAMES[v]} | {o[:, 0].mean():+.2f} | {o[:, 1].mean():+.2f} | "
                 f"{np.corrcoef(o[:, 0], o[:, 1])[0, 1]:.2f} | {len(o)} |")

    # ---- 4. carry-over
    L += ["", "## 4. Carry-over between answers", "",
          "Does one answer pull the next one along? Measured as the correlation of item residuals within the same "
          "conversation, **minus the same item pair's correlation when asked zero-shot** (no conversation: shared "
          "persona only, so the zero-shot correlation is the pair's content baseline). This pair-matching matters: "
          "in a Williams square built by cyclic shifts, the distance between two items depends on which pair they are "
          "(e.g. every pair two positions apart is a pair that is adjacent in our standard order), so a raw "
          "correlation-by-distance mixes carry-over with content. Adjacent pairs (distance 1) are fully balanced: every "
          "ordered pair is adjacent exactly once.", ""]
    vi = {v: i for i, v in enumerate(V)}
    rr = res.to_numpy()
    oo = [[vi[v] for v in o] for o in pos]
    zs = df[df.cond == "zero-shot"]
    Rz = residuals(zs).corr().to_numpy()                          # content baseline per item pair
    by = {}                                                       # (pair, lag) -> lists of residual pairs
    for rv, o in zip(rr, oo):
        for a_ in range(10):
            for b_ in range(a_ + 1, 10):
                i, j = o[a_], o[b_]
                if np.isnan(rv[i]) or np.isnan(rv[j]):
                    continue
                key = (min(i, j), max(i, j), b_ - a_)
                by.setdefault(key, ([], []))
                by[key][0].append(rv[i] if i < j else rv[j]); by[key][1].append(rv[j] if i < j else rv[i])
    rows4 = []
    for (i, j, lag), (xa, xb) in by.items():
        if len(xa) >= 15 and np.std(xa) > 0 and np.std(xb) > 0 and not np.isnan(Rz[i, j]):
            rows4.append((lag, np.corrcoef(xa, xb)[0, 1] - Rz[i, j], len(xa)))
    T = pd.DataFrame(rows4, columns=["lag", "excess", "n"])
    T["band"] = pd.cut(T.lag, [0, 1, 2, 4, 9], labels=["1 (adjacent)", "2", "3–4", "5–9"])
    L += ["| Distance in the order | excess correlation over zero-shot (weighted mean) | item pairs × distances | conversations |",
          "|---|---|---|---|"]
    for band, g in T.groupby("band", observed=True):
        w = g.n / g.n.sum()
        boot = [np.average(g.excess.to_numpy()[ix], weights=g.n.to_numpy()[ix])
                for ix in RNG.integers(0, len(g), (2000, len(g)))]
        L.append(f"| {band} | {fmt((g.excess * w).sum(), *np.percentile(boot, [5.5, 94.5]), 3)} | {len(g)} | "
                 f"{int(g.n.sum()):,} |")
    ctl = df[df.cond == "control"]
    Rc = residuals(ctl).corr().to_numpy()
    adj = [(Rc[k, k + 1] - Rz[k, k + 1]) for k in range(9) if not np.isnan(Rc[k, k + 1] - Rz[k, k + 1])]
    L.append(f"\nControl (standard order), adjacent pairs: mean excess over zero-shot {np.mean(adj):+.3f} "
             f"({len(adj)} pairs). Interval for the balanced-order rows: bootstrap over item-pair × distance cells. "
             f"Carry-over would show as a positive excess that is largest for adjacent pairs.")

    # first answer special?
    infl = []
    for k in range(10):
        a, b = [], []
        for rv, o in zip(rr, oo):
            if np.isnan(rv[o[k]]):
                continue
            later = [rv[j] for j in o[k + 1:] if not np.isnan(rv[j])]
            if len(later) >= 3:
                a.append(rv[o[k]]); b.append(np.mean(later))
        if len(a) > 20:
            infl.append((k + 1, np.corrcoef(a, b)[0, 1], len(a)))
    L += ["", "Does the answer at position k predict the mean of the answers after it (balanced-order runs)?", "",
          "| Position k | correlation with later answers | conversations |", "|---|---|---|"]
    L += [f"| {k} | {r:+.3f} | {n} |" for k, r, n in infl]

    # ---- 5. missing answers
    L += ["", "## 5. Missing answers (refusals and unscorable replies)", "",
          "Share of conversations with at least one missing answer, and the most-missed items.", "",
          "| Model | control | balanced | zero-shot | most-missed items (zero-shot) |", "|---|---|---|---|---|"]
    for m in models:
        g = df[df.model == m]
        rate = g.groupby("cond")[V].apply(lambda x: x.isna().any(axis=1).mean())
        top = g[g.cond == "zero-shot"][V].isna().sum().sort_values(ascending=False)
        top = ", ".join(f"{NAMES[k]} {int(n)}" for k, n in top.items() if n > 0)
        L.append(f"| {m} | {rate.get('control', np.nan):.0%} | {rate.get('balanced', np.nan):.0%} | "
                 f"{rate.get('zero-shot', np.nan):.0%} | {top or '—'} |")

    (HERE / "RESULTS_PHASE4.md").write_text("\n".join(L) + "\n")

    # ---- figure: item position effects + carry-over by lag
    plt.rcParams.update({"font.family": ["Palatino", "DejaVu Sans"], "font.size": 11})
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4))
    for i, (v, f0, lo, hi, *_rest) in enumerate(rows):
        a1.plot([lo, hi], [i, i], color="#6B675E"); a1.plot(f0, i, "o", color="#2B2A27")
    a1.axvline(0, color="#D9D4C7"); a1.set_yticks(range(10), [f"{v} {NAMES[v]}" for v in V], fontsize=9)
    a1.set_xlabel("asked first − asked later (human SD units)"); a1.invert_yaxis()
    a1.set_title("Answer when asked first", loc="left")
    gT = T.groupby("lag").apply(lambda g: np.average(g.excess, weights=g.n), include_groups=False)
    a2.plot(gT.index, gT.values, "o-", color="#D06A3C")
    a2.axhline(0, color="#284F8C", ls="--", lw=0.8)
    a2.set_xlabel("distance between the two items in the order")
    a2.set_ylabel("correlation in excess of zero-shot")
    a2.set_title("Carry-over between answers (pair-matched)", loc="left")
    for a in (a1, a2):
        for s in ("top", "right"):
            a.spines[s].set_visible(False)
    fig.tight_layout(); fig.savefig(FIGS / "phase4_order.png", dpi=180); plt.close(fig)
    print((HERE / "RESULTS_PHASE4.md").read_text())


def main(cmd):
    df = load()
    if cmd == "fit":
        FITS.mkdir(exist_ok=True)
        import arviz as az
        for col in ("x", "y"):
            tr, secs, n = fit_order(df, col)
            summ = az.summary(tr, var_names=["s_model", "s_order", "s_mo", "s_persona", "s_mp", "s_resid", "tau"])
            print(f"{col}: {n} conversations, {secs:.0f} s, {int(tr.sample_stats['diverging'].sum())} divergences, "
                  f"worst r_hat {summ['r_hat'].max():.3f}, min ess {summ['ess_bulk'].min():.0f}")
            tr.to_netcdf(FITS / f"phase4_{col}.nc")
    elif cmd == "report":
        main_report(df)
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "report")
