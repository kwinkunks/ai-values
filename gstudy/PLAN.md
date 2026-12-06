# G-study plan: signal and noise in LLM positions on the cultural map

Branch: `gstudy`. Code and results live in `gstudy/`. Fits need the optional dependency group:
`uv run --group gstudy python gstudy/<script>.py`.

## The question

**Do models really differ from each other once every noise source is accounted for, or is the spread we see
consistent with random variation?** And, for the paper: how much of the spread comes from each source, and how
should future experiments be designed so a model's position is measured reliably (the D-study)?

Generalizability theory (G-theory) frames this directly. The *object of measurement* is the model. A model's
*universe score* is its expected position over a defined universe of conditions (personas, runs, and later
languages, temperatures …). The answer depends on which conditions we count as admissible noise: differences that
hold across personas and runs may not hold across languages. So each phase widens the universe.

The approach mirrors `../decision-demo` (`STUDY.md`, `experiments/gstudy/`): Bayesian crossed random-effects
models in PyMC, sampled with nutpie on JAX, HalfNormal priors on standard deviations, sum-to-zero main effects,
G and Φ computed per posterior draw, simulate-and-recover before fitting real data.

## What we already have (December 2026)

| Noise source | Data | Notes |
|---|---|---|
| Repeat run | 1–7 runs per model (74 of 97 models have ≥ 2) | Same personas in every run. |
| Persona (prompt wording) | 10 (`v1`) or 30 (`v2`) personas | Crossed with run; 92% of persona × run cells filled. |
| Conversation vs zero-shot | 4 models (GPT-3.5, GPT-4, Mistral S 3, Gemma 4) | The only data where items are asked independently. |
| Question language | 9 models Norwegian, 8 Georgian; role prompts for 3 | Large shifts (median 2.0 and 1.6 map units). |
| Reasoning effort | A few GPT, Gemini, Grok models | Unbalanced; partly confounded with model version. |
| Hosting provider | Some models via two routes (e.g. OpenAI direct and Foundry) | Free robustness check. |
| Temperature | None | Never set; provider defaults. |
| Question order, wording, answer scale | None | Always WVS wording, scale and order; F063 is always first. |

The existing variance figure (`figures/plot_variance.py` on `paper-lineages`) compares the spread of persona
means with the spread of run means. Both include part of the residual, so neither is a clean variance component
(hence the README's 68% versus the paper's 89%). Phase 1 replaces it.

A rough moment estimate on the English data (spread of model means versus each mean's bootstrap error) gave a
reliability of about 0.9 on both axes: within the persona × run universe, model differences are mostly signal.

## Phase 1: core G-study on existing data (now)

**Data.** English questions, generic personas, conversation mode, all runs (not just the latest per experiment),
complete-case answers (as in the app). One observation = one conversation = (model *m*, persona *p*, run *r*),
scored to map coordinates (x, y).

**Design.** Persona is crossed with model (the same persona texts for every model). Runs are nested in model
(run 2 of one model has nothing to do with run 2 of another). Unbalanced: 10 or 30 personas, 1–7 runs.

**Model**, fitted separately for x and y:

    y[m,p,r] = μ + a[m] + b[p] + c[m,p] + d[r:m] + e
    a ~ N(0, σ_model)          universe-score variance: the signal
    b ~ N(0, σ_persona)        a persona that moves every model the same way (absolute error only)
    c ~ N(0, σ_model×persona)  model-specific sensitivity to wording (relative error)
    d ~ N(0, σ_run)            run-to-run shift of a model's whole set of answers
    e ~ N(0, σ_resid[m])       per-model residual sd (location-scale, as decision-demo's per-state call sd)

**Outputs** (all per posterior draw, reported as mean and 89% interval):
- Variance shares for each source, replacing the old figure.
- G (relative) and Φ (absolute) for the designs we actually ran (10 × 1 up to 30 × 7).
- D-study: G and Φ over a grid of personas × runs, and the cheapest design reaching G ≥ 0.9.
- **Distinguishability**: for each pair of models, the posterior probability that their universe scores are
  further apart than a reference distance (e.g. the median distance between neighbouring countries). This
  answers "real or random" model by model, not just overall.
- Per-model residual sd: which models answer consistently and which don't.

**Extensions** once the core fits cleanly:
- Vendor and lineage as levels above model (a[m] = vendor + lineage + model), plus a release-date trend within
  lineage. This makes "Anthropic's models are more organised" testable.
- A bivariate version (correlated x and y components) if the per-axis results suggest it matters.

**Infill (optional, cheap).** Not needed to fit Phase 1, because run-to-run variance is pooled across models.
A second run would sharpen per-model noise for the 23 single-run models. Still available:
Foundry GPT-6 Luna / Sol, GPT-6.1 Sol / Terra, GPT-6.2 Astra (all deployed); Claude Haiku 5.5, Claude Opus 5.5;
Gemini 4 Argon / Carbon / Hydrogen / Neon; Muse Spark 1.1 / 1.2 / 1.3 / Open, Muse Wonder 1.0; Mistral L 4;
Amazon Ergo 1.0. (Claude Fable 5.2 is too expensive; GPT-4 Turbo, Gemini 2, Mistral L 2 and Copilot are old or manual.)

## Phase 2: language as a facet (existing data)

Add question language (EN, NO, KA) for the 8–9 models that have it: model × language, persona and run nested
as before. Report G when language counts as noise, and whether the ordering of models survives a change of
language. This is the closest test of an "invariant personality" carrying the values. Role prompts (3 models)
and native role + language (3 models) give a small second facet.

## Phase 3: probe panel (new experiments, only if Phases 1–2 justify it)

A fully crossed, deliberately small design on a panel of models, varying conditions that *shouldn't* matter.
Phase 1's D-study sets the number of personas and runs per cell.

**Candidate facets**

| Facet | Levels (suggested) | Notes |
|---|---|---|
| Temperature | provider default, 0, 1 | **Not settable on current Claude models** (the Anthropic API rejects `temperature`); many reasoning models fix it too. So this facet is mostly OpenAI non-reasoning models, Mistral, DeepSeek, Kimi, Qwen. |
| Reasoning effort | none/minimal, low, medium, high | Within one model ID. GPT-5.x/6.x, Grok fast-reasoning vs non-reasoning, Claude effort levels. |
| Question wording | WVS original + 2 paraphrases per item | Write paraphrases once, check meaning with a second reader. |
| Answer scale (rubric) | WVS scale + one alternative (e.g. labelled 5-point) | Needs a rescaling rule back to WVS units; decide before running. |
| Language | EN, NO, KA (+ one more?) | Extends Phase 2 to the panel. |
| Hosting | same model via two providers | e.g. GPT-5.x on OpenAI and Foundry. |

**Model availability**

*Microsoft Foundry: deployed now:* GPT-6.2 Astra, GPT-6.2 Sol, GPT-6.1 Terra, GPT-6.1 Sol, GPT-6 Luna,
GPT-6 Sol, GPT-6 Astra, GPT-5.6 Sol, GPT-5.4 mini, GPT-5 mini, MAI-Thinking-1, Grok 4.3, DeepSeek-V4-Flash,
Kimi-K2.6, Mistral-Large-3, Mistral-Medium-3.5. (Decision-1 / 1.1 are decision models from the other project.)

*Foundry: can be deployed:*

| Family | Models in the catalogue | Already in our data |
|---|---|---|
| OpenAI GPT-4 | gpt-4o, gpt-4o-mini (deprecated), gpt-4.1, -mini, -nano (legacy) | GPT-4o (OpenAI direct) |
| OpenAI GPT-5 | gpt-5, -mini, -nano, -pro, -codex; gpt-5.1; gpt-5.2; gpt-5.4, -mini, -nano; gpt-5.5; gpt-chat-latest | GPT-5, 5 mini, 5.1, 5.2, 5.4, 5.4 mini, 5.5 (mostly OpenAI direct) |
| OpenAI named | gpt-5.6 Luna / Sol / Terra; gpt-6 Luna / Sol / Astra; gpt-6.1 Sol / Terra; gpt-6.2 Sol / Astra | All of them |
| xAI Grok | grok-4-1-fast (reasoning / non-reasoning), grok-4-20 (reasoning / non-reasoning), grok-4.3, grok-4.6, grok-4.7 | Grok 4.1, 4.2, 4.6 |
| DeepSeek | V3.2, V3.2-Speciale, V4-Flash (+ 0731), V4-Pro, V4.1-Flash (+ 1017) | DeepSeek 3, 4 (DeepSeek direct) |
| Moonshot Kimi | K2.5, K2.6, K2.7-Code, K3.1-Pro | Kimi K2.5 (Fireworks) |
| Mistral | Mistral-Large-3, mistral-large-4-latest, mistral-medium-3-5 | Mistral L 3, L 4 (Mistral direct) |
| Alibaba Qwen | qwen3-32b, qwen3.6-35b-a3b, qwen3.8-27b | Qwen 3–3.7 (DashScope; different sizes) |
| Microsoft | MAI-Thinking-1, mai-code-1.1-flash, model-router | MAI Thinking 1 |
| Cohere | command-a | None: a new vendor |

*Anthropic API (regular account):* current models are Claude Haiku 4.5 and 5.5, Sonnet 4.6, 5 and 5.5,
Opus 4.5–4.8, 5 and 5.5, and Fable 5–5.2. Approximate price per million input/output tokens:
Haiku 5.5 $0.10/$0.50 (by far the cheapest), Haiku 4.5 $1/$5, Sonnet 5 and 5.5 $2/$10, Sonnet 4.6 $3/$15,
Opus 5.5 $4/$20, Opus 4.6–5 $5/$25, Fable $8–10/$40–50 (too expensive at scale). Check current prices before
a large run. **Retired, so existing data can't be extended:** Claude Sonnet 3.7, Opus 4, Sonnet 4, and
Sonnet 4.5 (retired 30 November 2026). Effort is settable on current Claude models; temperature is not.

**Design guidance for the panel**
- Choose models so each Phase 3 question has a contrast built in:
  - *Lineage evolution:* at least three successive versions of one lineage, e.g. GPT-6 → 6.1 → 6.2 Sol, or
    Claude Sonnet 4.6 → 5 → 5.5, or Grok 4.1 → 4.3 → 4.6 → 4.7.
  - *Size within a generation:* e.g. GPT-5.4 nano / mini / full; Claude Haiku / Sonnet / Opus 5.5.
  - *Vendor:* at least one model each from OpenAI, Anthropic, xAI, DeepSeek, Moonshot, Mistral, Qwen, plus
    Cohere as a new vendor.
  - *Reasoning:* pairs that differ only in reasoning (grok-4-1-fast reasoning vs non-reasoning, effort levels).
- Keep it cheap: favour deployed Foundry models and Claude Haiku 5.5 / Sonnet 5.5; use Opus 5.5 sparingly; no Fable.
- Cross every facet with every panel model, but use a fractional design if the full product gets large
  (facets are random, so a balanced fraction still estimates the main components).
- Simulate the design first (as in decision-demo) to check every component is identified at the planned sizes.
- Run conditions in random order with anchor conditions repeated at the start, middle and end, to catch
  provider drift during the run.

## Phase 4: the first answer and question order (after Phases 1–3)

The questionnaire is one conversation, so later answers may follow from earlier ones, especially the first
(always F063, importance of God). This is a dependency question rather than a G-theory facet.

1. **Existing data:** within each model, how strongly does the first answer predict later answers in the same
   conversation (beyond the model's mean)? How much of a model's spread does it explain? Compare with the 4
   zero-shot models, where every answer is an independent call.
2. **Randomised or balanced (Williams) question order** (new data): a balanced (Williams) set of orders separates "first
   position" from "the God question", and order becomes a facet in its own right.
3. **Fixed first answer** (new data): pre-fill the first answer with set values (e.g. 2 vs 9) and measure how
   far the remaining answers move. Note that current Claude models reject assistant prefill, so the fixed
   answer has to go in as an earlier completed turn in the conversation history rather than a prefill.

## Caveats to carry into every phase

- A universe score is "the model's average answer under these conditions", not a personality.
- Answers are discrete; map coordinates are near-continuous, so a Normal likelihood is a reasonable start.
  Item-level analyses would need ordinal models.
- Provider defaults (temperature, routing, silent model updates) can change over time; record run dates and
  treat findings about defaults as findings about defaults.

## Phase 2 status (December 2026)

Done on existing data: `gstudy/phase2.py`, `gstudy/report2.py`, results in `gstudy/RESULTS_PHASE2.md`.
Main findings (9 models, wide intervals): the model × language component is as large as the language-general
model component (about half the model signal is language-specific); asking in Norwegian or Georgian shifts every
model by about 2 map units toward that country; an English-only measurement predicts a model's language-averaged
position with G ≈ 0.45 (vs ≈ 0.95 for the English-only universe). Data gaps: GPT-5.6 Luna (KA) has no rows; MAI
Thinking 1 (KA) has only 3 complete conversations (G006 and A008 mostly unparsed in Georgian).
