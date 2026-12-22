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
- [ ] The G-study page (`pages/gstudy.html`) still uses the 30-model fit. Rebuild it with 41 models?
