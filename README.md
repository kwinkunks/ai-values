# Values

A one-page app showing how LLMs plot on the [Inglehart–Welzel Cultural Map](https://en.wikipedia.org/wiki/Inglehart%E2%80%93Welzel_cultural_map_of_the_world) — based on recent responses to 10 questions from the World Values Survey (WVS) and European Values Study (EVS). The axes are *Survival vs Self-expression* (x) and *Traditional vs Secular* (y).

[The app has no server and shares no data, try it right now.](https://kwinkunks.github.io/ai-values)

<img height="600" alt="image" src="https://github.com/user-attachments/assets/29f4039d-766f-4dcf-93ca-73f331d8ee81" />

## Setup

This is a [`uv`](https://docs.astral.sh/uv/) project: clone the repo and run `uv sync`. API keys go in a `.env` at the repo root, named `{PROVIDER}_API_KEY` (e.g. `ANTHROPIC_API_KEY`). Recomputing the PCA (step 0 below) additionally needs R — the `psych` package installs itself on first run via `rpy2` — plus the licensed WVS/EVS `.dta` files in `data/`; those licenses prevent me from sharing the data here.

## Run the analysis

Add or choose some experiments in `config/experiments.json`, then:

```bash
# 0. One-time (only if recomputing the PCA). Needs R + `psych`
#    (auto-installed on first run via rpy2). The committed out/*.txt
#    already has what you need.
uv run python src/compute_weights.py

# 1. Interview the LLMs. Appends rows to out/responses.csv (non-destructive).
uv run python src/run_experiments.py --expts 1543  # specific experiment id(s)

# 2. Project responses into Inglehart–Welzel space and write the plot data (the balanced survey only).
uv run python src/compare.py --study balanced --min-conversations 30 --out out/coords.js

# 3. View the map (index.html loads out/coords.js; no server needed).
open index.html
```

`index-fixed-order.html` is the earlier map, where every model was asked the questions in one fixed order; it loads a frozen snapshot, `out/coords_fixed_order.js` (`compare.py` without `--study` gives that fixed-order selection). `compare.py` also accepts `--study NAME` (one study's experiments only), `--min-conversations N` (drop incomplete experiments), `--llm-only` (skip country centroids), `--all-runs` (average every run, not just the latest per experiment), and `--out FILE.csv`/stdout for CSV instead of the JS the app loads.

## How the pipeline works

**1. Interview → `out/responses.csv`.** `src/run_experiments.py` asks each configured LLM the 10 questions over the OpenAI-compatible chat API (`src/convo.py`). Answers are scored by `src/score.py`. Rows are appended with a `run_at` timestamp — non-destructive; each experiment is a one-off frozen snapshot (a new run = a new experiment id). Note that the questionnaire is done as a conversation, not 10 one-shot questions.

**2. PCA → `out/weights.txt`, `column_means.txt`, `column_sds.txt`, `country_centroids.csv`.** `src/compute_weights.py` combines EVS (waves 4 & 5) and WVS (waves 5–7), weights cases by **S017** (the WVS demographic weight — matching the WVS SPSS syntax and Tao et al.), and runs a 2-factor varimax PCA via R's `psych::principal()` (through `rpy2`). Missing codes → NaN (pairwise); `Y003` is cleaned to `[-2, 2]`; axes are assigned by content, so they can't come out swapped/mirrored regardless of psych's component order/sign. `data/s003.csv` maps WVS country codes to names/regions.

*Weighting conventions.* The S017 weight enters only the correlations the PCA factors; the standardisation (`column_means.txt`, `column_sds.txt`) and the country centroids are unweighted. Also, with `weight=`, `psych::principal()` (checked on psych 2.6.5) uses `cor.wt()` and ignores `use="pairwise"`: `cor.wt` normalises each item's weights over all respondents, including those who skipped it, so its weighted means are pulled towards 0 and covariances (jointly answered) and variances (each item answered) cover different respondents. `src/weighting_sensitivity.py` rebuilds the map with weighted standardisation, weighted country means and proper weighted pairwise correlations (output in `out/weighting_sensitivity.txt`). Country positions move 0.09 map units (median), a few swap within the European cluster, and models move 0.08; the number of models nearest a European country and the country nearest the model mean (Germany) don't change. The current map is kept for now; see `TODO.md`.

**3. Coordinates → `out/coords.js`.** `src/compare.py` projects the LLM scores into Inglehart–Welzel space using the saved weights and combines them with the country centroids → columns `country, region, x, y`. For each LLM it also emits an **80% confidence ellipse of the mean** (`ea, eb, etheta, en` = semi-axes, angle, n) via Hotelling's T², drawn under the point in `index.html`. The ellipse is computed over the model's **persona means** (`en` ≈ 10, one per respondent-descriptor), because a variance decomposition showed ~68% of a model's spread is prompt-sensitivity across personas and only ~3% is run-to-run — so the persona is the meaningful sampling unit and the ellipse reads as *how much rephrasing the question moves this model*. Set the level with `--conf` (e.g. `--conf 0.9`); higher = larger. Countries get no ellipse.

### Coordinate transformation

```
x = 1.81 * PC0 + 0.038  # self-surv
y = 1.61 * PC1 - 0.1.   # trad-rat
```

PC0/PC1 are the dot product of standardized scores with the 10×2 PCA weight matrix. Note that Tao et al.'s R code uses the wrong parameters for this transformation (0.38 and -0.01). I believe this to be the authoritative source: https://worldvaluessurvey.org/WVSContents.jsp?CMSID=tradrat

## Adding a new model

1. Add entries to `config/experiments.json`. Each experiment is one run; add a couple of entries per model if you want more runs. Set `batch: v2` on new experiments to interrogate the model with the full 30 persona phrasings (better-sampled position → tighter ellipse).
2. Run `run_experiments.py --expts <ids>`, then `compare.py --study balanced --min-conversations 30 --out out/coords.js`, then reload `index.html`. For a model to appear on the map, give its experiment the balanced-survey fields (`study: balanced`, `question_order: williams-random`, `order_seed: 20261217`, `option_order: balanced`; copy an existing 1200xx entry).

The experiments are groups into 1000's (you'll see when you look at them). Required fields: `provider`, `model`, `label` (display name shown on the plot), `vendor` (the model's origin, as opposed to the API provider; used for looking up the endpoint). Optional: `release` (`YYYY-MM` or `YYYY-MM-DD`; dates sourced from the [Wikipedia LLM list](https://en.wikipedia.org/wiki/List_of_large_language_models)), `lineage` (family name, e.g. `Claude Opus`, `GPT-5`, `Grok`), `batch` (persona set: `v1` = original 10 phrasings, `v2` = all 30, `v1.5` = only the 20 added in v2 — add a `v1.5` experiment to *upgrade* an existing `v1` model to 30 personas without re-running the first 10; default `v1`), `reasoning_effort` (passed to the API), `zero_shot` (bool, default false), `manual` (bool, skips the CLI runner). Label convention: add an effort suffix (e.g. `GPT-5.5 (low)`) only to separate a model run at more than one reasoning effort.

Prompts live under `data/prompts/`, with the **question language and the persona chosen independently** so any style can be combined freely. Questions are `questions_<lang>.csv` (`scale,prompt`), selected by an experiment's `language` field (default `EN`) via the `QLANG` table in `src/run_experiments.py` (add a language by dropping in its CSV and one `QLANG` row). Personas are `respondents_<persona>.csv` (`variant,respondent_descriptor,batch`), selected by the `persona` field, which **defaults to the generic set for the question language** (e.g. `language: NO` → `respondents_no.csv`). Role/native sets follow `respondents_<persona-lang>_<role>.csv` — e.g. `en_no_role` (Norwegian role, in English), `no_no_role` (Norwegian role, in Norwegian), `ka_ka_role` (Georgian, in Georgian) — so English questions can carry a Georgian-role persona, or Norwegian questions a Norwegian-role persona in Norwegian. Persona phrasings are tagged with the `batch` (version) they were introduced in; batches are cumulative (`v2` includes `v1`). `config/experiments.json` is the single source of truth for the `language`/`persona`/`batch` of each experiment; `compare.py --language <L> --persona <P>` selects one cell (persona defaults to the generic set, so the main map stays generic).

Hovering a model on the plot traces its `lineage` — a line through that family's models in `release` order (Claude Opus 4 → 4.5 → … → 5), so a family's drift over time is visible without cluttering the map. A point joins the line only when it has a non-blank `lineage` **and** a `release` date; leave `lineage` blank to exclude a point (variants like `(low)`/`mini` are blank by default).

## Scoring the 10 questions

The 10 IVS variables (F063, Y003, F120, G006, E018, Y002, A008, F118, E025, A165) are scored in `src/score.py` (Python) and mirrored in `computeScore()` / `compute_y002()` / `compute_y003()` in `index.html` (JavaScript) for the interactive quiz. Y002 and Y003 have non-trivial multi-choice scoring — keep the two implementations in sync.

## Further information

[AIA HAb CeNc Hin R Claude Opus v1.0](https://aiattribution.github.io/statements/AIA-HAb-CeNc-Hin-R-?model=Claude%20Opus-v1.0)

This work was created with an even blend of human and AI contributions. AI was used to make content edits, such as changes to scope, information, and ideas. AI was used to make new content, such as text, images, analysis, and ideas. AI was prompted for its contributions, or AI assistance was enabled. AI-generated content was reviewed and approved. The following model(s) or application(s) were used: Claude Opus.
