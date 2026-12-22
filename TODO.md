# TODO

## Language study: balanced answer-option order in every language

**Why.** The English balanced survey reverses the answer options in 15 of its 30 persona slots, but the other
languages print them in their normal order. Comparing the full 30 on each side therefore adds about half of each
model's reversed-minus-normal effect to the language shift: up to 0.7 on an axis (`gstudy/language_option_check.py`).
For now every language comparison uses only the 15 slots with normal options in English, on both sides
(`gstudy/balanced.normal_slot`). That removes the bias but halves the data. Re-running with a balanced option order
in every language restores the full design, and also measures the option effect in each language.

1. [ ] A native speaker checks the Georgian reversed draft (`data/prompts/questions_ka_reversed.csv`). Read the
   Norwegian, Danish, Swedish and German drafts too, since they edit official wording.
   (Drafts: `src/make_reversed_questionnaires.py`.)
2. [ ] Runner: allow `option_order: balanced` for NB, DA, SV, DE and KA. This needs a QLANG entry for each reversed
   draft. `options_reversed` currently raises for languages other than English, and `run_experiment` should take
   the reversed questionnaire of the experiment's own language.
3. [ ] Run the 15 persona slots that were reversed in English (slot i with (i + i // 10) odd), using the reversed
   questionnaire and the same `order_seed`, for the 7 non-Google models × 5 languages: 525 interviews. Either add a
   way to run only those slots, or rerun all 30 slots balanced. Gemini 4 Hydrogen and Gemma 4 are out of budget, so
   they keep the matched-15 comparison.
4. [ ] Rebuild everything on the balanced cells: `out/coords_lang.js` (`src/make_language_coords.py`), the language
   page, the G-study language figures and the poster's language figure. Drop the matched-15 restriction where a
   cell is balanced, and update the captions and the language page's caveat ("planned").
5. [ ] Report the reversed-minus-normal effect per language next to the English one.

## Other

- [ ] The poster's map, spread and reliability figures still show the earlier set of balanced-survey models
  (`poster/figures_v2.py` would redraw them with all 41). Refresh them, and the poster's model counts, or keep the
  poster as is?
- [x] The G-study page (`pages/gstudy.html`) rebuilt with all 41 balanced-survey models (with the data-completeness
  table for remark 2).

## Map weighting (review remark 3)

The map's PCA is S017-weighted but its standardisation and country means are not, and psych's `cor.wt()` mishandles
missing answers (see README, step 2). `src/weighting_sensitivity.py` compares the variants; the findings hold, but some
nearest-country assignments change. Do this together with the language rerun, so everything is rebuilt once:

- [ ] Switch `src/compute_weights.py` to variant D: weighted means and SDs over each item's respondents, weighted
  pairwise correlations over jointly observed respondents (computed in Python, then `principal()` on the matrix),
  S017-weighted country means.
- [ ] Rebuild everything downstream: `out/` coordinates, centroids, correlations and country ellipses,
  `out/coords.js`, `out/coords_lang.js`, the pages, the poster figures, and the G-study fits (positions change).
- [ ] Update the README, the G-study page's map note and the `compute_weights.py` docstring, which describe the
  current conventions.

## Refusals (review remark 2)

Some models decline to answer as a person, and the refusal lasts the rest of the interview. It depends on the
question order (orders opening with national pride or respect for authority), so the balanced design is balanced as
asked but not as kept. Gemini 4 Argon and Carbon kept 17 of 30, Muse Spark Open 25 of 30.

- [ ] Decide a policy for future runs: re-ask a refused interview with a fresh conversation (same slot, same order),
  up to a fixed number of tries, and record that it was re-asked; or keep the refusal and report it.
- [ ] Report the refusal rate as its own measure per model (and per question order), e.g. on the dashboard and the
  G-study page, instead of only as missing data. Check transcripts so that unscorable answers (format failures) are
  counted apart from refusals.
- [ ] Optionally weight kept interviews so each question order and option order counts equally, and report how far
  positions move (Argon, Carbon and Spark Open move by about 0.1 map units).
