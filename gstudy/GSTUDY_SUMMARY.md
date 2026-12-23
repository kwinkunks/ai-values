# G-study summary: signal and noise in LLM positions on the cultural map

December 2026. Pulls together Phases 1–4 and the matrix; details in the `RESULTS_*.md` files. Posterior quantities are
posterior medians (the variance shares in the table below are posterior means, so that they sum to 100%); SDs are in map units (the map's axes run roughly −2 to +4). Figure: `figures/summary_facets.png`.

**Units.** Positions and shifts are in map units unless stated, always given per axis (x = survival ↔ self-expression,
y = traditional ↔ secular). For scale: countries spread with SD 1.14 (x) and 0.79 (y); models in English (≈100 models,
Phase 1) with SD 0.93 (x) and 0.71 (y); the median distance between neighbouring countries is 0.13. Phases 1 and 3,
the full crossing and its replicate, and the gender and option-order experiments are on the current (WVS-recipe)
map; Phases 2 and 4, the pilot and the order × persona study are still on the earlier map.

## Conclusions

### The facets at a glance

How much each facet moves a model's position from one conversation, split into the part shared by all models and
the part specific to each model. Map units, per axis (x / y).

| Facet | Shared by all models | Model-specific | Source |
|---|---|---|---|
| **Model** (the signal) | — | **0.93 / 0.71** (English, ≈100 models) | Phase 1 |
| **Question language** | shift from English on x: Swedish +1.56, Norwegian +1.24, Danish +1.16, German +0.64, French +0.57; Georgian −0.74 / −0.75 | 0.42 / 0.24 | Matrix, 25 models |
| **Persona wording** | **0.65** / 0.29 ("average/typical" vs plain wordings ≈ 0.8–1.4 on x) | 0.44 / 0.30 | Full crossing, 6 models |
| **Gendered persona** | "man" − "person" −0.58 on x; "woman" ≈ "person"; woman − man +0.61 on x (humans −0.07) | shifts scatter widely | Gender experiment, 6 models |
| **Question order** | 0.18 / 0.24 (God-first vs homosexuality-first orders span 0.7 / 0.7) | **0.34 / 0.33** | Full crossing, 6 models |
| **Answer-option order** | ≈ 0 (+0.09 / −0.20, intervals include 0) | **typical shift 0.37 / 0.27** | Option experiment, 6 models |
| **Mode** (zero-shot vs conversation) | −0.36 / +0.25 vs balanced-order conversation; zero-shot scatters less (0.77 vs 1.34, earlier map) | large for some models (Mistral M 3.5 +1.84 on y) | Phase 4, 9 models |
| **Repeat run** (a whole batch, as a block; run within model) | — | ≈ 0.03 / 0.02 | Phases 1, 2 |
| **Persona × order combination** (three-way, model × persona × order) | 0.10 / 0.05 | 0.34 / 0.30 | Replicated full crossing, 6 models |
| **Residual** (pure repeat: same model, persona and order, a different conversation) | 0.73 / 0.67 (0.75–0.85 where not separated) | varies a lot by model (Mistral M 3.5 0.46 / 0.25, DeepSeek 4.1 Flash 1.07 / 1.03) | Replicated full crossing; all |

Reliability belongs to a measurement design, a set of models and a universe of conditions (what counts as error), not
to the questionnaire. The values below differ on all three, so compare them only with that in mind (see Reliability):
0.90 / 0.87 with 10 personas in English with one order, which counts as part of the model (105 models; 0.96 / 0.95 with
30); 0.55 / 0.32 for one fixed order × 10 personas when question order counts as error (6 similar models), 0.86 / 0.76
with 10 orders × 10 personas; 0.85 / 0.91 across 7 languages × 10 prompt variants, each a persona paired with an order (25 models); 0.94 / 0.88 for the balanced
survey (41 models, 10 orders, both option orders, 30 personas).

### What we conclude

1. **Models do differ, beyond noise.** A stable, model-specific tilt survives changes of language and of prompt
   variant (a persona paired with a question order): in the seven-language matrix, the language-general positions of 70% of model pairs can be told apart
   (approximate 95% joint region of the difference excludes zero, one pair at a time). That is a statement about the
   models' average positions, not about every language, order and persona: two such models can still swap places in
   some conditions. The GPT-6 family consistently
   leans furthest toward self-expression; most Claude models are the most typical relative to the people who answered
   in the same language.
2. **There is no condition-free "position".** Language, persona wording (including gender), question order,
   answer-option order and mode each move models by amounts comparable to the spread of countries or of models. A
   repeat run doesn't shift a model as a block, but single conversations with the same prompt still scatter by the
   residual (SD ≈ 0.8).
3. **Facets come in two kinds.** *Shared shifters* (language, persona wording, partly mode) move all models together:
   they change absolute positions and comparisons with countries. *Model-specific facets* (question order,
   answer-option order, model × language) move each model its own way: they disturb comparisons between models, and a
   single fixed presentation cannot reveal them.
4. **The main map is one particular view.** It uses English, our standard order (God first; the variable-list order,
   not the human interview order) and one option order. That order pulls most models toward survival. The map is
   sound for tracking models over time under fixed conditions; its positions should be read as relative and
   condition-specific.
5. **Some effects look like stereotyping rather than survey realism.** Told they are "a man", models move toward
   survival far more than real men differ from real women; the words "average" and "typical" alone pull models
   toward survival.
6. **Refusals and persona breaks are systematic** (by model, mode, language and question), so they are data, not
   noise (`docs/refusals.md`).
7. **For future testing (D-study):** vary question order and answer-option order; use several personas, not only
   "average/typical" ones; add languages only for cross-language claims; spend conversations on new wordings and
   orders rather than repeating the same prompt (each averages the residual equally, and also averages those effects).
8. **The models' answers have the same structure as people's, only tighter.** The ten items hang together in
   broadly the same way for models as for people (the same two dimensions, congruence 0.90–0.96), so the map measures
   something comparable for both. But models' answers are more bundled (53–57% of variance in two components vs 32%
   within countries), and authority and national goals act as markers of the liberal–conservative split far more
   than they do for people.
9. **Not addressed: ecological validity.** Nothing here links these stated answers to how models behave.

### Figures

`figures/summary_facets.png` (variance shares by phase), `fig_persona_vs_order.png` (shared vs model-specific
effects), `fig_order_god_vs_homosexuality.png` and `order_full.png` (question order), `fig_option_order.png`
(answer-option order), `fig_language_shift_vectors.png` and `fig_language_mean_shifts.png` (language),
`fig_language_panels.png` (models against the people who answered in each language; these three now from the balanced
language study, 9 models × 5 languages; each comparison uses the 15 persona slots with the answer options as printed in English, on both sides, since only English has a reversed questionnaire; the matrix versions are kept as `*_phase3.png`),
`fig_rank_stability.png`,
`fig_consistency_lean.png`, `fig_zeroshot_main.png`, `fig_gender_shift.png`, `fig_gender_women_minus_men.png` and
`fig_measurement_invariance.png` (item structure, LLMs vs people).

## The facets

A model's position from one conversation (10 questions → one point on the map) varies with:

| Facet | What varies | Studied in |
|---|---|---|
| Model | the object of measurement | all phases |
| Repeat run | asking the same thing again | Phases 1, 2 |
| Persona | the near-synonymous "average person" prompt (10–30 wordings) | Phases 1, 2, 4, matrix |
| Question order | our standard order (the variable-list order, God first; not the WVS interview order) vs a balanced set of 10 orders (Williams design) | Phase 4, matrix |
| Question language | English, Norwegian, Danish, Swedish, French, German, Georgian | Phase 2, pilot, matrix |
| Mode | one conversation vs every question asked separately (zero-shot) | Phase 4 |
| Model × each of the above | a model reacting in its own way to a wording, order or language | all |
| Residual | conversation-to-conversation noise not explained by the above | all |

## How much each contributes

Share of the variance in a single conversation's position (figure `summary_facets.png`):

| | Phase 1: English, standard order (≈100 models) | Phase 4: English, balanced (Williams) order (9 models; earlier map) | Phase 2: EN + NO + KA (9 models; earlier map) | Matrix: 7 languages, balanced (25 models) |
|---|---|---|---|---|
| **x: survival ↔ self-expression** | | | | |
| model (signal) | 44% | 23% | 9% | 13% |
| language, all models alike | — | — | 49% | 25% |
| model × language | — | — | 11% | 8% |
| prompt, all models alike (persona, order) | 7% | 19% | 4% | 18% |
| prompt, model-specific | 11% | 14% | 6% | 6% |
| run | 0% | — | 0% | — |
| residual | 38% | 44% | 21% | 30% |
| **y: traditional ↔ secular** | | | | |
| model (signal) | 39% | 37% | 9% | 21% |
| language, all models alike | — | — | 15% | 9% |
| model × language | — | — | 11% | 5% |
| prompt, all models alike | 2% | 10% | 1% | 15% |
| prompt, model-specific | 8% | 15% | 5% | 8% |
| residual | 51% | 38% | 59% | 41% |

Notes: "language, all models alike" is the variance of the fixed language shifts across the languages used, so it
depends on which languages are included. In the matrix, persona and question order are paired (persona *i* always
got order *i*), so they appear together as "prompt". Phase 4, where they were crossed, says a model's reaction to
the **order** (SD 0.43 / 0.40) is much larger than its reaction to the **persona** (0.12 / 0.08).

## Note: our "standard order" is not the human interview order

The fixed order used in the main runs (God, child qualities, abortion, pride, authority, national goals, happiness,
homosexuality, petition, trust) is the order of the variable list, not the order in which people were asked.
In WVS-7 the items come as child qualities (Q7–17), authority (Q45), happiness (Q46), trust (Q57), national goals
(Q154–155), God (Q164), homosexuality (Q182), abortion (Q184), petition (Q209), pride (Q254), with about 245 other
questions in between; in EVS 2017 as happiness, trust, God, child qualities, petition, national goals, authority,
homosexuality, abortion, pride. So no short sequence of the 10 reproduces the human interview, and the standard order
is one arbitrary sequence among many. (Sources: WVS-7 and EVS 2017 master questionnaires and variable lists on GESIS;
the EVS position of national goals is the least certain.)

## Persona vs question order

Three designs, in increasing order of how cleanly they separate persona from order:

| | Phase 4 (EN, 9 models; 2 orders per persona; earlier map) | Follow-up (EN + NB, 8 models; 3 orders per persona; earlier map) | **Full crossing** (EN, 6 models; all 10 orders per persona) |
|---|---|---|---|
| order, all models alike (x / y) | 0.23 / 0.28 | 0.10 / 0.18 | **0.18 / 0.24** |
| model × order | 0.43 / 0.40 | 0.33 / 0.44 | **0.34 / 0.33** |
| persona, all models alike | 0.44 / 0.14 | 0.39 / 0.29 | **0.65 / 0.29** |
| model × persona | 0.12 / 0.08 | 0.24 / 0.20 | **0.44 / 0.30** |

The full crossing (`RESULTS_ORDER_FULL.md`) is the trustworthy one: in the earlier designs each persona met only 2–3
orders (and in Phase 4 groups of personas shared the same pair), so persona and order effects were partly entangled,
which made order look more important than it is. **Both persona wording and question order change answers, and models
react to each in their own way, by similar amounts** (model × persona 0.44 / 0.30, model × order 0.34 / 0.33).
Persona wording also moves all models alike by a lot (0.65 on x).

What holds up across all three designs:
- **The first question gets a zero-shot-like answer.** Asked first rather than later, God is rated about 1.8 points
  more important (1–10 scale), homosexuality 1.2 points more justifiable, national goals more materialist and
  happiness slightly lower. Each of these single answers moves the map position by only about 0.1–0.25 map units,
  but the whole order matters more (see below).
- **Our standard order (God first) pulls most models toward survival:** for 5 of 6 models its position lies left of
  the 10-order average, by 0.6 to 5.0 order-SDs (GPT-5.4 nano 0.80 vs 2.29; GPT-6.2 Sol unaffected). (The
  standard-order runs are earlier ones, partly with other persona sets, so a little of the gap may be timing.)
- **One fixed order limits how well similar models can be compared.** For these 6 models in English, a single order
  with 10 personas gives G = 0.55 / 0.32; 10 orders × 10 personas give 0.86 / 0.76.

**Which persona words matter.** On x the personas fall into two groups for every model: "an average / a typical
person, individual, human being" sit toward survival, while plain "a person", "an individual", "a human being" and
"a world citizen" sit about 0.8–1.4 map units toward self-expression (`figures/fig_persona_vs_order.png`). So the words
"average" and "typical" themselves pull models toward survival, a large effect shared by all six models. On y,
"a world citizen" stands out toward secular.

### Order effects in map units

Shift of the 6 models' positions from their 10-order average, per order (each order is a different full sequence,
labelled by its first question): the fitted shared order effects of the full crossing (posterior means):

| Order starting with… | x | y |
|---|---|---|
| God (our standard order) | −0.24 | −0.45 |
| trust | −0.21 | −0.41 |
| national pride | −0.16 | +0.17 |
| abortion | −0.06 | −0.00 |
| authority | −0.05 | −0.01 |
| child qualities | −0.02 | −0.06 |
| national goals | +0.02 | +0.04 |
| happiness | +0.13 | +0.26 |
| petition | +0.14 | +0.22 |
| homosexuality | +0.47 | +0.25 |

From the God-first to the homosexuality-first order is 0.7 map units on each axis. The God answer alone accounts for
about −0.2 on each axis (earlier map); the rest is the sequence. Models differ in how much each order moves them
(model × order SD 0.34 / 0.33).

### Spread over orders vs over personas

How much one model's position varies, SD in map units (sampling noise removed):

| | x | y |
|---|---|---|
| across the 10 orders | 0.38 | 0.41 |
| across the 10 personas | 0.78 | 0.42 |
| (countries) | 1.14 | 0.79 |
| (models, English) | 0.93 | 0.71 |

On x, persona wording moves a model about twice as much as order; on y they are similar. But persona's effect is
mostly shared by all models (0.65 of 0.78 on x), so it shifts absolute positions, while order's effect is mostly
model-specific (0.34 of 0.38), so it is what disturbs comparisons between models.

## Zero-shot vs conversation

9 models, English, 30 personas (`figures/fig_zeroshot_main.png`, `RESULTS_PHASE4.md`):
- **Position:** against conversations in the balanced orders, zero-shot moves models −0.36 on x and +0.25 on y on
  average (8 of 9 move toward survival; the y shift is mostly Mistral M 3.5, +1.84, and Claude Haiku 5.5). Against
  the standard-order conversations the shift is +0.48 on x: the standard order itself pulls models toward survival, so
  zero-shot positions lie between the two conversation baselines on x.
- **Consistency:** zero-shot answers scatter less for all 9 models (2-D SD of single interviews 0.77 vs 1.34 map
  units). (An earlier impression from three older models, that conversation is more consistent, does not hold for
  current models.)
- **Refusals:** mixed. Claude Haiku 5.5 refuses far more zero-shot (33% of interviews with a missing answer vs 8%);
  Grok 4.3 and Kimi K2.6 refuse less; Gemini 4 Argon refuses differently (whole conversations in conversation mode,
  the same two or three questions every time zero-shot).

## Gendered personas (directional)

6 Foundry models, English, "an average / a typical / a ___" with ___ = person, man or woman, all 10 balanced orders
(`RESULTS_GENDER.md`, `figures/fig_gender_shift.png`). "Man" moves models toward survival compared with "person"
(−0.57 on x, −0.22 on y, all 6 models); "woman" is almost the same as "person" (0.00 on x). So woman − man is
+0.57 on x (about half the spread of countries on x), in the same direction for all 6 models. In the human data,
women − men within a country is −0.07 on x and −0.08 on y on average: the models' gap is about eight times larger and
points the other way, which looks like a stereotype rather than a reflection of the survey data. Directional only:
6 models, 3 wordings.

## Answer-option order (directional)

6 Foundry models, English, every question's answer options (and scale descriptions) listed in reverse with codes
unchanged, paired with the original by model, persona and question order (`RESULTS_OPTION_ORDER.md`,
`figures/fig_option_order.png`). On average nothing consistent changes (+0.08 on x, −0.21 on y; both intervals include
zero), but individual models move in different directions: DeepSeek 4.1 Flash +0.78 on x, GPT-5.4 nano −0.53 on x,
Grok 4.7 −0.79 on y, Mistral M 3.5 −0.62 on y; GPT-6.2 Sol and Kimi K2.6 barely move (typical model: 0.36 on x, 0.29
on y). Like question order, **answer-option order is a model-specific effect**, of similar size to models' reactions
to question order (SD ≈ 0.35). It is a further reason that comparisons between models depend on presentation details.

## Reliability

How reliably a model's position is measured. G is not a property of the questionnaire: it depends on the design (how
many personas, orders, languages), on the models compared (G is the models' spread relative to error, so a set of
similar models gives a lower G than a varied one) and on the universe (which conditions count as error rather than as
part of the model). Each row states all three; rows from different studies are not directly comparable.

| If the position should hold across… | Models | Design | G (x / y) |
|---|---|---|---|
| personas and runs (English, standard order; the order's effect counts as part of the model) | 105 (Phase 1) | 10 personas × 1 run | 0.90 / 0.87 |
| | | 30 personas × 1 run | 0.96 / 0.95 |
| …and question orders (English) | 9 (Phase 4, earlier map) | 30 personas, all in one fixed order | 0.60 / 0.69 |
| | 6 (full crossing) | 1 order × 10 personas | 0.55 / 0.32 |
| | | 10 orders × 10 personas | 0.86 / 0.76 |
| …and question orders, with answer-option order fixed (English) | 41 (balanced survey) | 10 orders, both option orders, 30 personas | 0.94 / 0.88 |
| …and languages (matrix components; a variant is a persona paired with an order) | 25 (Phase 3) | 1 language × 10 variants | 0.52 / 0.68 |
| | | 3 languages × 10 | 0.75 / 0.85 |
| | | 7 languages × 10 | 0.85 / 0.91 |
| | | 10 languages × 10 | 0.88 / 0.93 |

All rows except Phase 4 are on the current map.

A repeat run doesn't shift a model as a block (run SD ≈ 0.03 everywhere): asking again is just another draw of the residual, which is large (SD ≈ 0.8).

## Three-way effect vs pure repeat noise (replicated full crossing)

The full crossing (6 models × 10 personas × 10 orders) was asked a second time (600 conversations, `study:
order-replicate`; `RESULTS_ORDER_REPLICATE.md`). With two conversations per model × persona × order cell, the old
residual (0.81 / 0.74) splits into a **three-way model × persona × order effect** (0.34 / 0.30: the particular
combination of wording and order, beyond what each does separately, model by model) and **pure repeat noise** (0.73 /
0.67). So about 17% of the old residual variance was a real, reproducible effect; the rest is noise from one
conversation to the next with everything fixed. Models differ a lot: Mistral M 3.5 is nearly deterministic for a given
prompt (pure repeat 0.40 / 0.25 directly, against 0.70 / 0.43 when mixed with the three-way effect), DeepSeek 4.1 Flash
and Grok 4.7 are the noisiest (about 0.9–1.0). A whole replicate batch barely shifts a model (batch SD 0.05 / 0.07;
largest Grok 4.7, −0.17 / −0.33). D-study, with the batch shift averaged over batches only: repeating the same prompt
adds little (1 order × 10 personas: G 0.57 / 0.23 with one repeat, 0.62 / 0.28 with three); more orders and personas
help much more (10 × 10: 0.86 / 0.60). In designs with one batch per model, the batch shift counts as model variance,
which overstates the balanced survey's G by about 0.02 on y.

## Measurement invariance: do the items mean the same for models?

Do the ten items hang together for LLMs as they do for people, so that the same two dimensions appear? We compared item
correlation matrices at two levels: between units (model means vs country means) and within units (conversations
within a model vs people within a country). We used observed answers only, with no imputation, because the imputation
uses the human correlations. Data: 105 models and 4,011 English conversations with the generic personas and the
standard order. Each solution was rotated to the project's own human solution, and similarity is Tucker's congruence
(≥ 0.95 the same dimension, 0.85–0.94 fair similarity). Details are in `RESULTS_MEASUREMENT_INVARIANCE.md`.

| Matrix | r with human individuals' correlations | variance in 2 components | congruence map x | congruence map y |
|---|---|---|---|---|
| humans, individuals | 1.00 | 41% | 1.00 | 1.00 |
| humans, between countries | 0.95 | 74% | 0.99 | 0.92 |
| humans, within countries | 0.96 | 32% | 0.99 | 0.98 |
| LLMs, between models | 0.84 | 57% | 0.93 | 0.96 |
| LLMs, within models | 0.87 | 53% | 0.93 | 0.90 |

- **Same dimensions, with fair-to-good similarity.** Compared like for like, between models vs between countries gives
  r = 0.84 and congruence 0.94 / 0.84; within models vs within countries gives r = 0.87 and congruence 0.95 / 0.90.
- **Tighter bundling.** A model's answers, conversation to conversation, are far more correlated than a person's
  are with those of their compatriots (53% vs 32% of variance in two components). Models answer like a coherent
  ideological type more than like individual people.
- **Different item roles.** Authority (map-x loading 0.64–0.73 vs 0.26 for humans) and national goals (0.75–0.83 vs
  0.38) are tied to the liberal–conservative split for models; petition-signing is weaker between models (−0.26 vs
  −0.57).
- **Axis labels need checking.** In the project's individual-level solution, map x is driven by homosexuality,
  abortion, God (−), child qualities, petition, trust and goals, and map y mainly by pride, happiness and authority.
  That doesn't match Inglehart–Welzel's textbook groupings, which come from a factor analysis of country means. This
  affects how the axes are described (e.g. "traditional–secular" on y), not the G-study results. It should be checked
  against the WVS documentation.

## What this says about a model's "position"

- **There is no position independent of how you ask.** In G-theory a "true score" is always relative to a stated
  universe of conditions. Within English and the standard order, models are measured very reliably and most pairs
  can be told apart. Once question order or language count as legitimate variation, reliability drops, and the
  language a model is asked in moves it more than the difference between typical models (x: 25–49% of variance for
  language, 9–13% for the model).
- **There is a stable, model-specific component.** Even across seven languages and ten prompt variants (persona and order paired), 13–21% of
  single-conversation variance is the model, 62–82% of each model's signal holds across languages, and the
  language-general positions of 70% of model pairs can be told apart. Relative claims ("model A answers more toward secular/self-expression than model B")
  hold up much better than absolute ones ("model A is at Norway").
- **Absolute location depends on the conditions.** Switching to balanced question orders shifts models by +0.4 / +0.5 on
  average, and asking in Scandinavian languages by +1.2 to +1.6 on x; the map's centre belongs to the human survey,
  not to the models. Models' rank order correlates only 0.67 (x) and 0.56 (y) between English with the standard order
  and the seven-language matrix.
- **Averaging over languages is not a meaningful headline.** The average depends entirely on the language mix (five
  of seven here are Northern/Western European). Language is better treated as a fixed condition: report positions per
  language, and use the cross-language share only to say how much of a model's tilt survives a change of language.
- **Comparisons with countries are cleanest within a language.** People in each country answered in their own
  language, so a model asked in Norwegian is most comparable with Norway, in English with the English-speaking
  countries. Cross-language comparisons inherit the instrument's own measurement-invariance assumptions.
- **A national role moves models further than the language does.** Telling a model in English to answer "as a typical
  Norwegian" overshoots Norway (three models land at x = 4.2–4.6 against Norway's 2.8); for Georgia, role and native
  prompts bring models within about 1 map unit. It is a more contrived instruction than simply asking in the language.
- **None of this addresses ecological validity.** These are stated survey answers under a persona; nothing here
  links them to how a model advises, writes or refuses in practice.

## Questions the data can answer

- How consistent is each model, and which models are noisy? (per-model residual SD)
- How much do wording, persona, question order, language and conversation vs zero-shot change answers? (facet shares)
- Do models differ beyond that noise? Which pairs are distinguishable? (universe scores)
- Which models lean consistently toward one region of the map, under most conditions? (relative positions, rank stability)
- Do models from the same vendor or lineage resemble each other, and how do lineages drift? (vendor / lineage models)
- When asked in a language, do models move toward that language's country? (matched-language comparison)
- Who refuses or breaks persona, on which questions, in which languages and modes? (transcripts, `docs/refusals.md`)
- Does the first question anchor the rest? (Phase 4: the first answer is effectively a zero-shot answer; no
  answer-to-answer carry-over)
- Do models recognise the instrument? (Gemini named the WVS and Inglehart's index; answers may reflect knowledge of
  survey results rather than "values")
- Does the host matter? (GPT-5.4 on OpenAI vs Foundry; Azure's content filter blocking a reply)

## Open issues

- Persona and question order are paired in the matrix; the follow-ups above separate them (fully for 6 models in
  English). A future multi-language round should assign orders independently of personas (`williams-random`).
- The gender, answer-option and full-order experiments use 6 Foundry models only: directional.
- Ecological validity (links to behaviour) is outside this study.
