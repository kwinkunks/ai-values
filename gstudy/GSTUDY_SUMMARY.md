# G-study summary: signal and noise in LLM positions on the cultural map

December 2026. Pulls together Phases 1–4 and the matrix; details in the `RESULTS_*.md` files. All numbers are
posterior means; SDs are in map units (the map's axes run roughly −2 to +4). Figure: `figures/summary_facets.png`.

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

| | Phase 1: English, standard order (≈100 models) | Phase 4: English, balanced (Williams) order (9 models) | Phase 2: EN + NO + KA (9 models) | Matrix: 7 languages, balanced (25 models) |
|---|---|---|---|---|
| **x: survival ↔ self-expression** | | | | |
| model (signal) | 43% | 23% | 9% | 13% |
| language, all models alike | — | — | 49% | 27% |
| model × language | — | — | 11% | 8% |
| prompt, all models alike (persona, order) | 7% | 19% | 4% | 17% |
| prompt, model-specific | 11% | 14% | 6% | 6% |
| run | 0% | — | 0% | — |
| residual | 39% | 44% | 21% | 30% |
| **y: traditional ↔ secular** | | | | |
| model (signal) | 39% | 37% | 9% | 22% |
| language, all models alike | — | — | 15% | 8% |
| model × language | — | — | 11% | 5% |
| prompt, all models alike | 2% | 10% | 1% | 17% |
| prompt, model-specific | 7% | 15% | 5% | 8% |
| residual | 52% | 38% | 59% | 40% |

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

The matrix paired persona *i* with order *i*, so a follow-up crossed them (8 models × English and Norwegian × 10
personas × 3 orders each; `RESULTS_ORDER_PERSONA.md`). It confirms Phase 4 in two languages:

| | x: SD | y: SD |
|---|---|---|
| question order, all models alike | 0.11 | 0.19 |
| model × order | **0.33** | **0.44** |
| persona, all models alike | **0.40** | **0.30** |
| model × persona | 0.23 | 0.20 |

**Question order acts on each model differently; persona wording shifts all models alike.** A fixed question order
therefore distorts comparisons *between* models (each model reacts to it in its own way), while persona wording mostly
moves every model together (it matters for absolute positions, much less for comparisons). Switching to balanced orders is the
more important design choice for comparing models; varying personas matters less.

## Reliability

How reliably a model's position is measured, by what we treat as noise:

| If the position should hold across… | Design | G (x / y) |
|---|---|---|
| personas and runs (English, standard order) | 10 personas × 1 run | 0.90 / 0.87 |
| | 30 personas × 1 run | 0.96 / 0.95 |
| …and question orders (English) | 30 personas, all in one fixed order | 0.60 / 0.68 |
| …and languages (matrix components) | 1 language × 10 personas | 0.51 / 0.69 |
| | 3 languages × 10 | 0.74 / 0.85 |
| | 7 languages × 10 | 0.85 / 0.91 |
| | 10 languages × 10 | 0.87 / 0.92 |

Repeat runs add nothing (run SD ≈ 0.03 everywhere): asking again is just another draw of the residual.

## What this says about a model's "position"

- **There is no position independent of how you ask.** In G-theory a "true score" is always relative to a stated
  universe of conditions. Within English and the standard order, models are measured very reliably and most pairs
  can be told apart. Once question order or language count as legitimate variation, reliability drops, and the
  language a model is asked in moves it more than the difference between typical models (x: 27–49% of variance for
  language, 9–13% for the model).
- **There is a stable, model-specific component.** Even across seven languages and balanced (Williams) orders, 13–22% of
  single-conversation variance is the model, 60–80% of each model's signal holds across languages, and 69% of model
  pairs remain distinguishable. Relative claims ("model A answers more toward secular/self-expression than model B")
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

- Persona and question order are paired in the matrix; the follow-up above separates them for 8 models in two languages.
- Matched-language country comparisons are not yet analysed.
