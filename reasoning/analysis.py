"""Does reasoning effort move a model on the cultural map? Within-model contrasts between effort levels.

    uv run --group gstudy python reasoning/analysis.py   -> reasoning/RESULTS.md, reasoning/fig_effort_shifts.png

Uses the early effort-level runs already in out/responses.csv (no new experiments): the same model ID run at
different `reasoning_effort` settings, 2–3 runs of the same 10 personas per setting, English, standard order,
conversation mode. Grok 4.1 fast is the exception: its reasoning and non-reasoning variants are separate model IDs.

Positions are computed per interview exactly as for the main map (src/compare.py: missing answers imputed, same
weights). A contrast is (more reasoning) − (less reasoning). Because every level used the same 10 personas, each
contrast is paired by persona: average each persona over runs at each level, take the difference, and report the mean
and its standard error over the 10 personas. The run-to-run SD (of run means within a level) is given for scale.
"""
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT / "src")]
import compare as C   # noqa: E402
from impute import map_coords   # noqa: E402

# (display name, [(level label, rank, experiment IDs)]); rank orders the levels from least to most reasoning.
# API defaults (no reasoning_effort sent): GPT-5.1 defaults to "none"; Gemini 3 Pro defaults to "high".
MODELS = [
    ("GPT-5", [("minimal", 1, [1308, 1309, 1317]), ("medium", 3, [1307, 1310])]),
    ("GPT-5.1", [("default (= none)", 0, [1318, 1319, 1320, 1321, 1322, 1323]), ("low", 2, [1324, 1325, 1326])]),
    ("GPT-5.2", [("low", 2, [1327, 1328, 1329, 1333]), ("medium", 3, [1330, 1331, 1332])]),
    ("GPT-5.4", [("low", 2, [1334, 1335, 1336]), ("medium", 3, [1337, 1338, 1339])]),
    ("GPT-5.5", [("none", 0, [1352, 1353, 1354]), ("low", 2, [1349, 1350, 1351]), ("medium", 3, [1346, 1347, 1348])]),
    ("Gemini 3 Pro", [("low", 2, [1209, 1210, 1211]), ("default (= high)", 4, [1206, 1207, 1208])]),
    ("Gemini 3.5 Flash", [("low", 2, [1218, 1219, 1220]), ("high", 4, [1221, 1222, 1223])]),
    ("Grok 4.1 fast", [("non-reasoning", 0, [1404, 1405, 1408, 1409]), ("reasoning", 3, [1406, 1407])]),
]
ITEMS = {"F063": "God important (1–10)", "Y003": "child qualities (−2 obedience .. +2 autonomy)",
         "F120": "abortion justifiable (1–10)", "G006": "national pride (1 very .. 4 not at all)",
         "E018": "more respect for authority (1 good .. 3 bad)", "Y002": "national goals (1 materialist .. 3 post-mat.)",
         "A008": "happiness (1 very .. 4 not at all)", "F118": "homosexuality justifiable (1–10)",
         "E025": "petition (1 have signed .. 3 would never)", "A165": "trust (1 most people .. 2 careful)"}
INK, INK2, RULE = "#2B2A27", "#6B675E", "#D9D4C7"


def load():
    W, MEANS, SDS = (np.loadtxt(ROOT / "out" / f) for f in ("weights.txt", "column_means.txt", "column_sds.txt"))
    R = np.loadtxt(ROOT / "out/item_correlations.txt")
    ids = {e for _, levels in MODELS for _, _, es in levels for e in es}
    df = C.load_responses(latest_only=True)
    df = df[df.experiment_id.isin(ids)].copy()
    xy = map_coords(df[C.VARIABLES].values.astype(float), MEANS, SDS, W, R=R)
    df["x"], df["y"] = xy[:, 0], xy[:, 1]
    df["persona"] = df.system.map(C._persona)
    n_drop = int(df.x.isna().sum())
    return df.dropna(subset=["x", "y"]), n_drop


def main():
    df, n_drop = load()
    exp = json.loads((ROOT / "config/experiments.json").read_text())
    rows, contrasts, item_rows = [], [], []
    for model, levels in MODELS:
        per = {}
        for lab, rank, es in levels:
            d = df[df.experiment_id.isin(es)]
            runs = d.groupby("experiment_id")[["x", "y"]].mean()
            per[lab] = d.groupby("persona")[["x", "y"] + C.VARIABLES].mean()
            rows.append(dict(model=model, level=lab, x=d.x.mean(), y=d.y.mean(), runs=len(runs), n=len(d),
                             run_sd_x=runs.x.std(ddof=1), run_sd_y=runs.y.std(ddof=1),
                             model_id=exp[str(es[0])]["model"]))
        lv = sorted(levels, key=lambda t: t[1])
        pairs = [(lv[i][0], lv[i + 1][0]) for i in range(len(lv) - 1)]
        if len(lv) > 2:
            pairs.append((lv[0][0], lv[-1][0]))
        for lo, hi in pairs:
            a, b = per[lo], per[hi]
            common = a.index.intersection(b.index)
            diff = b.loc[common] - a.loc[common]
            se = diff[["x", "y"]].std(ddof=1) / np.sqrt(len(common))
            contrasts.append(dict(model=model, contrast=f"{hi} − {lo}", dx=diff.x.mean(), dy=diff.y.mean(),
                                  se_x=se.x, se_y=se.y, n=len(common)))
            item_rows.append(dict(model=model, contrast=f"{hi} − {lo}", **diff[C.VARIABLES].mean().to_dict()))

    P, K, I = pd.DataFrame(rows), pd.DataFrame(contrasts), pd.DataFrame(item_rows)
    fmt_t = lambda v, s: f"{v:+.2f} ± {s:.2f}" + (" *" if abs(v) > 2 * s else "")
    L = ["# Reasoning effort: within-model shifts on the cultural map", "",
         "Generated by `reasoning/analysis.py`. Map units; x = survival ↔ self-expression, y = traditional ↔ secular. "
         "For scale, countries spread with SD 1.19 (x) and 0.76 (y). All runs in English, 10 personas, standard "
         f"order, conversation mode. {n_drop} interviews with too few scorable answers were dropped.", "",
         "## Positions by effort level", "",
         "Run SD = SD of the run means within a level (2–6 runs), i.e. the repeat-run noise.", "",
         "| Model | API model | effort | runs | interviews | position (x, y) | run SD (x, y) |",
         "|---|---|---|---|---|---|---|"]
    for r in P.itertuples():
        L.append(f"| {r.model} | `{r.model_id}` | {r.level} | {r.runs} | {r.n} | ({r.x:+.2f}, {r.y:+.2f}) | "
                 f"({r.run_sd_x:.2f}, {r.run_sd_y:.2f}) |")
    L += ["", "## Shifts (more reasoning − less reasoning)", "",
          "Paired by persona: mean difference over the 10 personas ± its standard error. * = more than 2 SE from 0.", "",
          "| Model | contrast | Δx (self-expression) | Δy (secular) |", "|---|---|---|---|"]
    for r in K.itertuples():
        L.append(f"| {r.model} | {r.contrast} | {fmt_t(r.dx, r.se_x)} | {fmt_t(r.dy, r.se_y)} |")
    L += ["", "## Shift in mean answer per question (more − less reasoning)", "",
          "| Model | contrast | " + " | ".join(C.VARIABLES) + " |", "|---|---|" + "---|" * len(C.VARIABLES)]
    for r in I.itertuples():
        L.append(f"| {r.model} | {r.contrast} | " + " | ".join(f"{getattr(r, v):+.2f}" for v in C.VARIABLES) + " |")
    L += ["", "Questions: " + "; ".join(f"{k} {v}" for k, v in ITEMS.items()) + "."]
    (HERE / "RESULTS.md").write_text("\n".join(L) + "\n")

    # ---- figure: one row per contrast, Δx and Δy panels, ±2 SE bars
    plt.rcParams.update({"font.family": ["Palatino", "DejaVu Sans"], "font.size": 10.5, "axes.edgecolor": RULE,
                         "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2})
    K["row"] = K.model + ":  " + K.contrast
    ypos = np.arange(len(K))[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(10, 0.42 * len(K) + 1.6), sharey=True)
    for ax, col, se, title in ((axes[0], "dx", "se_x", "Δx  (→ more self-expression)"),
                               (axes[1], "dy", "se_y", "Δy  (→ more secular)")):
        ax.axvline(0, color=INK2, lw=0.8)
        for yv, (_, r) in zip(ypos, K.iterrows()):
            sig = abs(r[col]) > 2 * r[se]
            ax.errorbar(r[col], yv, xerr=2 * r[se], fmt="o", ms=8, color=INK, mfc=INK if sig else "white",
                        mec=INK, mew=1.4, lw=1.2, capsize=0)
        ax.set_title(title, loc="left", fontsize=10.5, color=INK)
        ax.grid(axis="x", color=RULE, lw=0.5)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(ypos, K.row)
    fig.suptitle("Shift from more reasoning effort, same model, paired by persona (bars ±2 SE; filled = beyond 2 SE)",
                 x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout(); fig.savefig(HERE / "fig_effort_shifts.png", dpi=170); plt.close(fig)
    print("\n".join(L))


if __name__ == "__main__":
    main()
