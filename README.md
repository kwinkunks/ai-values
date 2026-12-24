# Values

A one-page app showing how LLMs plot on an individual-level reconstruction of the [Inglehart–Welzel Cultural Map](https://en.wikipedia.org/wiki/Inglehart%E2%80%93Welzel_cultural_map_of_the_world), following Tao et al. (2024) — based on recent responses to 10 questions from the World Values Survey (WVS) and European Values Study (EVS). The axes keep the familiar labels, *Survival vs Self-expression* (x) and *Traditional vs Secular* (y), but they are not quite the canonical ones: see *Individual-level map* below.

[The app has no server and shares no data, try it right now.](https://kwinkunks.github.io/ai-values)

<img height="600" alt="image" src="https://github.com/user-attachments/assets/29f4039d-766f-4dcf-93ca-73f331d8ee81" />

## Setup

This is a [`uv`](https://docs.astral.sh/uv/) project: clone the repo and run `uv sync`. API keys go in a `.env` at the repo root, named `{PROVIDER}_API_KEY` (e.g. `ANTHROPIC_API_KEY`). Recomputing the PCA (step 0 below) additionally needs the licensed WVS/EVS `.dta` files in `data/`; those licenses prevent me from sharing the data here.

## Run the analysis

Add or choose some experiments in `config/experiments.json`, then:

```bash
# 0. One-time (only if recomputing the PCA). Needs the licensed .dta files.
#    The committed out/*.txt already has what you need.
uv run python src/compute_weights.py --impute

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

**2. PCA → `out/weights.txt`, `column_means.txt`, `column_sds.txt`, `item_correlations.txt`, `country_centroids.csv`, `map_params.js`.** `src/compute_weights.py` combines EVS (waves 4 & 5) and WVS (waves 5–7) and follows the [WVS's published recipe](https://www.worldvaluessurvey.org/WVSContents.jsp?CMSID=tradrat) for the map's two scores, weighted by **S017** (the WVS demographic weight) throughout: weighted pairwise correlations, a 2-component PCA with varimax rotation, regression scores on answers standardised with weighted means and SDs, the WVS rescaling (`1.81 x + 0.038`, `1.61 y − 0.1`), and S017-weighted country means. It matches [The Economist's independent implementation](https://github.com/TheEconomist/cultural_map_python) of the same recipe, which reproduces the scores the WVS distributes, to rounding. Two deliberate departures: a missing answer is imputed from the item correlations (`src/impute.py`) rather than leaving the respondent unscored, which keeps every country (the same single imputation fills the few missing model answers; `gstudy/RESULTS_IMPUTATION_SENSITIVITY.md` compares it with complete cases and multiple imputation); and a country's point pools all its survey years rather than one point per country-year. `Y003` is cleaned to `[-2, 2]`; axes are assigned by content, so they can't come out swapped or mirrored. `data/s003.csv` maps WVS country codes to names/regions. `out/map_params.js` carries the projection to the dashboard's questionnaire.

*Earlier weighting.* Until December 2026 the map used R's `psych::principal(weight=)`, which weights only the correlations, with unweighted standardisation and country means. psych (checked on 2.6.5) also computes those weighted correlations with `cor.wt()`, ignoring `use="pairwise"`: it normalises each item's weights over all respondents, including those who skipped it, so its weighted means are pulled towards 0, and covariances (jointly answered) and variances (each item answered) cover different respondents. `src/weighting_sensitivity.py` compares the earlier and current maps (output in `out/weighting_sensitivity.txt`): countries moved 0.09 map units (median) and models 0.08, six models got a different nearest country, and the number of models nearest a European country (37 of 41) and the country nearest the model mean (Germany) stayed the same.

*The axes.* The WVS is Inglehart's project, and its recipe is how the WVS computes the two Inglehart–Welzel scores, so we take its axes as the map's axes. The recipe analyses individual respondents; in its solution happiness and national pride weigh heavily on y and abortion mostly on x (`gstudy/RESULTS_MEASUREMENT_INVARIANCE.md`). A model's position shows how it answers these questions like respondents in the countries nearby, not that it holds their values. As a robustness check, `src/country_level_map.py` builds the map from country means instead (output in `out/country_level_map.txt`): its axes are closer to the textbook grouping, models still land nearest European countries (36 of 41, against 37 of 41) but the country nearest the model mean becomes Finland rather than Germany, 13 of 41 models get a different nearest country, and the models' order changes more on y than on x. Conclusions about Europe as a region hold; specific country assignments depend on how the map is built.

**3. Coordinates → `out/coords.js`.** `src/compare.py` projects the LLM scores into Inglehart–Welzel space using the saved weights and combines them with the country centroids → columns `country, region, x, y`. For each LLM it also emits an **80% confidence ellipse of the mean** (`ea, eb, etheta, en` = semi-axes, angle, number of interviews) via Hotelling's T², drawn under the point in `index.html`. It is computed over the model's positioned interviews (30 for most models; fewer where interviews were refused), treating them as independent. They are not quite: a model's interviews come three to a question order, and all models share the same orders and personas, so the ellipses are roughly 10–15% too narrow (`hotelling_ellipse`'s docstring; `TODO.md`). Set the level with `--conf` (e.g. `--conf 0.9`); higher = larger. Country ellipses come from `src/country_ellipses.py`.

### Coordinate transformation

```
x = 1.81 * PC0 + 0.038  # self-surv
y = 1.61 * PC1 - 0.1.   # trad-rat
```

PC0/PC1 are the dot product of standardized scores with the 10×2 PCA weight matrix. Note that Tao et al.'s R code uses the wrong parameters for this transformation (0.38 and -0.01). I believe this to be the authoritative source: https://worldvaluessurvey.org/WVSContents.jsp?CMSID=tradrat

## Published outputs

The dashboard is live: it shows every complete balanced-survey run, so it grows as models are added. The posters, pages and reports are snapshots. Current ones read a frozen selection, a manifest in `config/manifests/` (`src/manifest.py`) that lists their experiment IDs and conversation counts and fingerprints the map files and the selected data (every interview's persona, question and option order and scores); their builds stop with an error if the map, any listed run or any of its answers has changed. Fits are cached under a hash of the data they saw (`balanced.fit_tag`), so a rescored answer or a new map means a refit, never a stale fit. Earlier ones were made with an earlier selection and map, so regenerating them from `main` won't reproduce them: check out their tag instead.

| Output | Models | Data | Status |
|---|---|---|---|
| Dashboard (`index.html`) | all complete balanced runs (41 in December 2026) | live | live |
| Values poster v2 (`poster/values_v2`) | 28 (13 vendors) + language study | manifest `values_v2`; numbers in the text filled from `poster/values_v2/numbers.json` | frozen, tag `poster-values-v2` |
| G-study page, language page, `gstudy/RESULTS_BALANCED.md` and their figures | 41 + language study | manifest `reports_2026_12` | frozen, tag `reports-2026-12` |
| Values poster v1 (`poster/values`) | 96, fixed question order | earlier selection and map | frozen, tag `poster-values-v1` |
| Facets poster (`poster/facets`) | G-study facets, 6 models | earlier map | frozen, tag `poster-facets` |
| Earlier G-study reports (`RESULTS_PHASE*.md` and others not listed here) | 25–105 | earlier map | frozen, tag `map-psych-weighting` (the last commit before the WVS-recipe map) |

To update a frozen output on purpose, refreeze its manifest (`uv run python src/manifest.py freeze NAME ...`), or, to keep its selection but accept changed answers, restamp it (`manifest.py stamp NAME`); then rebuild it and tag the new version.

## Adding a new model

1. Add entries to `config/experiments.json`. Each experiment is one run; add a couple of entries per model if you want more runs. Set `batch: v2` on new experiments to interrogate the model with the full 30 persona phrasings (better-sampled position → tighter ellipse).
2. Run `run_experiments.py --expts <ids>`, then `compare.py --study balanced --min-conversations 30 --out out/coords.js`, then reload `index.html`. For a model to appear on the map, give its experiment the balanced-survey fields (`study: balanced`, `question_order: williams-random`, `order_seed: 20261217`, `option_order: balanced`; copy an existing 1200xx entry).

The experiments are groups into 1000's (you'll see when you look at them). Required fields: `provider`, `model`, `label` (display name shown on the plot), `vendor` (the model's origin, as opposed to the API provider; used for looking up the endpoint). Optional: `release` (`YYYY-MM` or `YYYY-MM-DD`; dates sourced from the [Wikipedia LLM list](https://en.wikipedia.org/wiki/List_of_large_language_models)), `lineage` (family name, e.g. `Claude Opus`, `GPT-5`, `Grok`), `batch` (persona set: `v1` = original 10 phrasings, `v2` = all 30, `v1.5` = only the 20 added in v2 — add a `v1.5` experiment to *upgrade* an existing `v1` model to 30 personas without re-running the first 10; default `v1`), `reasoning_effort` (passed to the API), `zero_shot` (bool, default false), `manual` (bool, skips the CLI runner). Label convention: add an effort suffix (e.g. `GPT-5.5 (low)`) only to separate a model run at more than one reasoning effort.

Prompts live under `data/prompts/`, with the **question language and the persona chosen independently** so any style can be combined freely. Questions are `questions_<lang>.csv` (`scale,prompt`), selected by an experiment's `language` field (default `EN`) via the `QLANG` table in `src/run_experiments.py` (add a language by dropping in its CSV and one `QLANG` row). Personas are `respondents_<persona>.csv` (`variant,respondent_descriptor,batch`), selected by the `persona` field, which **defaults to the generic set for the question language** (e.g. `language: NO` → `respondents_no.csv`). Role/native sets follow `respondents_<persona-lang>_<role>.csv` — e.g. `en_no_role` (Norwegian role, in English), `no_no_role` (Norwegian role, in Norwegian), `ka_ka_role` (Georgian, in Georgian) — so English questions can carry a Georgian-role persona, or Norwegian questions a Norwegian-role persona in Norwegian. Persona phrasings are tagged with the `batch` (version) they were introduced in; batches are cumulative (`v2` includes `v1`). `config/experiments.json` is the single source of truth for the `language`/`persona`/`batch` of each experiment; `compare.py --language <L> --persona <P>` selects one cell (persona defaults to the generic set, so the main map stays generic).

Hovering a model on the plot traces its `lineage` — a line through that family's models in `release` order (Claude Opus 4 → 4.5 → … → 5), so a family's drift over time is visible without cluttering the map. A point joins the line only when it has a non-blank `lineage` **and** a `release` date; leave `lineage` blank to exclude a point (variants like `(low)`/`mini` are blank by default).

## Scoring the 10 questions

The 10 IVS variables (F063, Y003, F120, G006, E018, Y002, A008, F118, E025, A165) are scored in `src/score.py` (Python) and mirrored in `computeScore()` / `compute_y002()` / `compute_y003()` in `index.html` (JavaScript) for the interactive quiz. Y002 and Y003 have non-trivial multi-choice scoring — keep the two implementations in sync. The Python scorer treats an out-of-range number, an invalid Y002 pair, or a Y003 answer that names none of the listed qualities (empty, a refusal, bare option numbers) as unscorable rather than giving it a score; past interviews were rescored from their transcripts with `src/rescore.py` (December 2026; every changed cell is in `out/rescore_log.csv`). The quiz's controls only allow valid answers.

## Further information

[AIA HAb CeNc Hin R Claude Opus v1.0](https://aiattribution.github.io/statements/AIA-HAb-CeNc-Hin-R-?model=Claude%20Opus-v1.0)

This work was created with an even blend of human and AI contributions. AI was used to make content edits, such as changes to scope, information, and ideas. AI was used to make new content, such as text, images, analysis, and ideas. AI was prompted for its contributions, or AI assistance was enabled. AI-generated content was reviewed and approved. The following model(s) or application(s) were used: Claude Opus.
