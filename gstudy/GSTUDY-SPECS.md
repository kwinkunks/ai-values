# A G-study library for testing AI systems: assessment and specification

December 2026. Written after the G-study in this repo (`gstudy/`), as input for a possible separate library. Not
built here.

## Should there be a library at all?

**The statistical core already exists; the missing parts are design, the G-theory algebra, and the bookkeeping
around probing AI systems.** A library is worth writing only for those parts, as a thin layer over existing estimators.

### What existing tools already do well

| Need | Existing option | Verdict |
|---|---|---|
| Crossed / nested random effects | **PyMC** (what we used), **bambi** (formula interface over PyMC: `y ~ (1|model) + (1|persona) + (1|model:persona)`), **lme4** in R (via `pymer4` / `rpy2`) | Solved. No need to reimplement estimation. |
| Heteroscedastic residuals (per-model noise) | PyMC by hand; bambi distributional models (`sigma ~ (1|model)`); lme4 can't easily | Solved in PyMC / bambi. |
| Frequentist variance components | `statsmodels` `MixedLM` (crossed effects only through one dummy group plus `vc_formula`; slow, fragile, no per-group residual SD); lme4 is better | Usable for simple, balanced designs only. |
| ICCs | `pingouin.intraclass_corr` (one- and two-way only) | Too limited for multi-facet designs. |
| G-theory proper | R: `gtheory`, `gtheory`-style ANOVA (expected mean squares, balanced designs); Python: little beyond scripts | Gap: nothing handles unbalanced, crossed/nested, Bayesian G/Φ/D-studies over a declared design. |
| Sampling noise of LLMs (one item, many orderings) | `determinate` (option orderings `rot`/`rot2`/`perms`/`sample`, repeats, calls) | Adjacent, not the same problem: it stabilises one answer; it doesn't estimate facet variances. |

### What we had to hand-write, and what went wrong

Each phase (`phase1.py`, `phase2.py`, `phase3.py`, `phase4.py`, `order_full.py`, …) re-implemented the same pieces:

1. **The design.** Which conditions to run, how to assign question orders to personas, how to keep it balanced.
   **The costliest mistake of the study was a design error**: persona *i* always got question order *i* in every
   language, so persona and order were aliased and could only be estimated as one "prompt variant". Nothing checked
   the design before 1,750 conversations were run. Similarly, early designs gave each persona only 2–3 orders, which
   partly entangled persona and order effects and led to a wrong conclusion that a full crossing later reversed.
2. **The model.** A PyMC model per design (zero-sum main effects scaled to keep the facet SD, non-centred
   interactions, per-model residual SD), re-typed each time.
3. **The G-theory algebra.** Which components count as relative vs absolute error, G and Φ per posterior draw,
   D-study formulas for the specific nesting/crossing (e.g. model × variant error shrinks with variants, not languages,
   when the same variants recur in every language). Re-derived each time; easy to get wrong.
4. **Distinguishability.** Pairwise "are these two objects different" tests on 2-D universe scores. A naive
   P(distance > δ) is biased upward; we needed an ellipse-vs-disc test.
5. **Reporting.** Variance shares, effects in outcome units and relative to reference spreads, per axis.
6. **Running the probes.** Prompt assembly per facet level, scoring, re-asking empty or verbose replies, refusals,
   content-filter blocks, transcripts, resume after failures, cost.

**Presentation facets matter, and mostly in model-specific ways.** Two of them turned out to be among the
larger facets: the order of the questions (a model's own reaction SD ≈ 0.35 map units) and the order of the answer
options within each question (reversing them moved individual models by 0.3–0.8 map units in different directions,
with almost no average effect). Both are invisible in a design that keeps one fixed presentation, and both mainly
disturb comparisons between the objects being measured. A library should make presentation facets first-class,
cheap to add, and paired by default.

Items 1, 3 and 4 are where a library adds real value: they are generic, error-prone and not covered by existing
packages. Item 2 should be delegated to PyMC/bambi. Item 6 is valuable but AI-specific; it can live in an optional
module (or be left to tools like `determinate` and project code).

**Recommendation:** build a small library (working name `gstudy`) with a design layer, a thin estimation layer on
PyMC/bambi, and the G-theory/D-study layer. Keep the AI-probing layer optional and separate.

## Requirements

**Design**
- R1. Declare facets (random or fixed), crossed or nested, with levels; declare the object of measurement.
- R2. Generate run plans: full crossing, fractional/balanced crossings, Latin squares, **Williams designs** (balanced
  for position and first-order carry-over; not cyclic rotations), and randomised balanced assignment (e.g. shuffle
  Williams rows per block), with seeds.
- R2a. **Presentation facets as first-class facets:** question order and **answer-option order** (per item: original,
  reversed, cyclic rotations, rotations plus reversals, all permutations, or random samples, as in `determinate`'s
  `rot` / `rot2` / `perms` / `sample`), scale direction, and wording variants. Each is crossed with the object of
  measurement, and option orderings can be assigned independently of question orders and personas.
- R2b. **Paired plans:** generate a new condition (e.g. reversed options) as matched pairs of existing observations
  (same object, persona, question order), so a small add-on experiment can reuse earlier data as its baseline; record
  the pairing so the analysis can use paired differences.
- R3. **Check identifiability before running**: report aliased or confounded components (e.g. "persona and order
  are aliased: every persona meets one order"), components with one observation per cell (indistinguishable from the
  residual), and facets with too few levels. Fail loudly or warn.
- R4. Simulate data from assumed components on the actual plan, fit, and report recovery (bias, interval coverage),
  so a design can be judged before money is spent.
- R5. Support merging data from several runs/plans into one analysis (e.g. matrix + follow-ups), checking that the
  combined design is what the user thinks it is.

**Estimation**
- R6. Fit crossed/nested random-effects models from the declared design, without hand-written model code; Bayesian
  by default (PyMC/bambi; nutpie sampler), optional REML (lme4 via pymer4, or statsmodels for simple designs).
- R7. Heteroscedastic residuals by a chosen facet (location-scale), and structural zeros for facets known to be
  constant (as in decision-demo's `prepare`).
- R8. Fixed facets (e.g. language) estimated as effects, with an option to report their variance across the levels
  used alongside the random components.
- R9. Multivariate outcomes: fit per dimension and combine draws, or a correlated multivariate model.
- R10. Convergence diagnostics surfaced by default (divergences, R-hat, ESS) and stored with the result.

**G-theory**
- R11. Variance components and shares, with intervals, for single observations.
- R12. G (relative) and Φ (absolute) for any measurement design (numbers of levels per facet), derived automatically
  from the declared design: which components are error, and how each is divided.
- R13. D-study: G/Φ over a grid, and an optimiser for the cheapest design meeting a target, with per-facet costs
  (e.g. a language costs more than a persona) and constraints.
- R14. Universe scores per object of measurement, with intervals; pairwise distinguishability at a threshold δ
  (2-D ellipse-vs-disc test, or 1-D); rank stability across conditions.
- R15. Report effects in outcome units and relative to user-supplied reference spreads ("1.0 map unit ≈ the spread
  of models"), always labelled by dimension.

**AI probing (optional module)**
- R16. Instruments: items, prompt templates per facet level (persona, language, order, option order, mode
  conversation/zero-shot), scorers returning value or missing-with-reason.
- R16a. **Items with structured answer options**, so options can be re-ordered programmatically. Two layouts:
  *code-preserving* (options listed in a new order but keep their original numbers/letters, so the scorer is
  unchanged; what this study used) and *relabelled* (options renumbered in their new order, with the instrument
  mapping answers back to the original codes before scoring). The scorer always receives the mapping, so a
  re-ordering can never silently mis-score. Scale items can also flip their direction, with reverse scoring.
- R17. Clients: OpenAI-compatible and native SDKs; retries; re-ask policies (empty, unparseable, too long); refusal
  and content-filter classification; transcripts; resume; concurrency; cost and token accounting.
- R18. Missingness as data: refusal rates per facet level as outputs, imputation options for the outcome.

## Proposed API

```python
from gstudy import Facet, Design, plans, fit

design = Design(
    object="model",                                   # object of measurement
    facets=[
        Facet("language", levels=["EN", "NB", "DA", "SV", "FR", "DE", "KA"], kind="fixed"),
        Facet("persona", levels=10, nested_in="language"),   # translated wording differs per language
        Facet("order", levels=plans.williams(10)),           # 10 balanced question orders
        Facet("options", levels=plans.option_orders("rot2")),  # answer-option orderings per item (code-preserving)
        Facet("run", levels=1),
    ],
    interactions="all-with-object",                   # model × language, model × persona, model × order, ...
)

# a small add-on condition, paired with observations already collected
reversed_options = design.paired_plan(existing=plan_v1, change={"options": "reversed"},
                                      match=["object", "persona", "order"])

plan = design.plan(
    objects=models,                                   # 25 models
    assign={"order": plans.balanced_random(within=["object", "language"], seed=1)},  # not persona i ↔ order i
)
plan.check()            # -> IdentifiabilityReport: aliased pairs, singleton cells, df per component
plan.cost(per_unit={"conversation": 0.02})
sim = plan.simulate(components={"model": 0.5, "model:language": 0.4, "order": 0.2, "model:order": 0.35,
                                "persona": 0.6, "model:persona": 0.4, "residual": 0.8}, n_rep=20)
sim.recovery()          # bias and coverage per component

data = plan.join(results_df, outcome=["x", "y"])      # results from your own runner, or gstudy.probe
g = fit(data, design, engine="pymc", residual_by="object", draws=2000)
g.diagnostics()
g.components()          # tidy table: component, dimension, SD, interval
g.shares()              # share of single-observation variance, incl. fixed-facet spread if asked
g.coefficients(n={"language": 7, "persona": 10, "order": 10})        # G and Φ with intervals
g.dstudy(grid={"language": [1, 3, 5, 7, 10], "persona": [5, 10, 30]}, target=0.9,
         cost={"language": 5.0, "persona": 1.0})                     # table + cheapest design
g.universe_scores()     # per object, per dimension, with intervals
g.distinguishable(delta=0.5)                                         # pairwise, 2-D
g.rank_stability(by="language")
g.report(units={"x": "map units", "y": "map units"}, reference={"countries": (1.19, 0.76)})
g.plot.facets(); g.plot.dstudy(); g.plot.interaction("persona", "order")  # parallel vs crossing lines
```

Optional probing module:

```python
from gstudy.probe import Instrument, Client, Runner

inst = Instrument.from_csv(items="questions_{lang}.csv", personas="respondents_{lang}.csv",
                           scorer=score_wvs, mode="conversation",
                           options="items_options.yaml", option_layout="code-preserving")  # or "relabelled"
runner = Runner(clients={"foundry": Client.openai_compatible(...), "anthropic": Client.anthropic()},
                reask=["empty", "too_long"], transcripts="out/transcripts/", resume=True)
results = runner.run(plan, inst)        # one row per observation, with missingness reasons
```

## Core classes

| Class | Responsibility |
|---|---|
| `Facet` | Name, levels, random/fixed, nesting; ordering facets (question order, answer-option order) carry the actual sequences. |
| `Design` | Object of measurement, facets, interactions; builds the model specification. |
| `Plan` | Concrete list of observations to collect; `check()`, `cost()`, `simulate()`, `join()`. |
| `IdentifiabilityReport` | Aliasing, confounding, singleton cells, degrees of freedom per component. |
| `GStudy` (fit result) | Posterior draws of components; shares, G/Φ, D-study, universe scores, distinguishability, plots. |
| `DStudy` | Grid evaluation and constrained cost optimisation. |
| `probe.Instrument`, `probe.Client`, `probe.Runner` | Optional: prompts, API calls, scoring, re-asks, transcripts. |

## Reusable pieces

- **From this repo:** the PyMC model patterns (`gstudy/phase3.py`, `order_full.py`: zero-sum main effects with SD
  rescaling, non-centred interactions, location-scale residuals); the distinguishability test (`report1.py`); the
  D-study formulas; Williams-square generation and order assignment (`src/run_experiments.py`); re-ask and transcript
  logic (`src/run_experiments.py`); imputation (`src/impute.py`).
- **From decision-demo:** `simulate.py` (simulate-and-recover, structural zeros via `prepare`, interval-censored
  likelihood), `report.py` (`quantities`, `d_study` search with costs).
- **From determinate:** ordering schemes (`rot`, `rot2`, `perms`, `sample`) and the repeat/calls machinery, as
  plan generators for the answer-option-order facet (directly relevant: in this study reversing the options moved
  individual models by up to 0.8 map units); client wrappers for decision models.
- **From this repo (option order):** the reversed-options instrument (`data/prompts/questions_en_reversed.csv`) and
  the paired analysis (`gstudy/option_order.py`).

## Out of scope (initially)

- Item response theory and ordinal item-level models (outcomes here are continuous projections).
- Causal claims about why systems differ; ecological validity (whether test answers predict behaviour).
- A hosted service or UI.
