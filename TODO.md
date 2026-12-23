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
   cell is balanced, and update the captions and the language page's caveat ("planned"). The pages and poster read frozen
   manifests (`reports_2026_12`, `values_v2`): make new ones that include the new runs, and tag the new versions.
5. [ ] Report the reversed-minus-normal effect per language next to the English one.

## Other

- [ ] The poster keeps its 28 balanced-survey models (manifest `values_v2`). Redraw it with all 41 (refreeze the
  manifest; the text's numbers follow from `numbers.json`), or keep the 28?
- [ ] Manifests freeze the posters, pages and reports (README, *Published outputs*). Sections 3–5 of the G-study page
  and the facets poster still read older studies directly; give them a manifest when they are rerun.
- [x] The G-study page (`pages/gstudy.html`) rebuilt with all 41 balanced-survey models (with the data-completeness
  table for remark 2).
- [ ] Dashboard uncertainty: the model ellipses (Hotelling, `src/compare.py`) treat a model's 30 interviews as
  independent, but they come three to a question order, so they are roughly 10-15% too narrow. Replace them with
  ellipses that account for the shared orders: posterior ones from the balanced fit, or ones clustered by order. The
  country ellipses (`src/country_ellipses.py`) ignore the surveys' clustering, strata and waves; a design-based
  variance needs the WVS/EVS design variables.
- [ ] Scoring of invalid answers (`src/score.py`, inherited from the original port, not the last-line fallback,
  which only accepts in-range answers and never scored a refusal). Audit of the transcripts (December 2026; frozen
  poster and report sets, 2,580 interviews):
  - numeric items clamp out-of-range answers (0 → 1, 11 → 10): 3 answers (16 of 52,824 overall);
  - Y002 scores any other pair of integers as 2 (e.g. "7,1"): none in the frozen sets (3 overall);
  - Y003 scores 0 when no scored quality is named, which is right for a choice of other qualities but also catches
    empty answers (7, all MAI-Thinking-1), bare option numbers (14: the options are unnumbered, and positions differ
    in the reversed questionnaire; Mistral Medium 3.5 ×10) and refusals (6; Muse Spark Open ×3). MAI-Thinking-1 and
    Mistral Medium 3.5 each have Y003 = 0 invented in 10 of 30 interviews; one Muse Spark interview is placed only
    because of it. No negated qualities found.

  Fix: out-of-range and invalid pairs → missing; Y003 valid only if it names at least one of the 11 listed qualities
  (stems from each language's questionnaire), else missing. Rescore `responses.csv` from `out/transcripts/` (log
  every changed cell), clear the fit cache (`fit_tag` keys on experiment IDs only, so stale fits would be reused),
  refit, rebuild reports, pages and posters, and refreeze. The fix turns about 30 invented Y003 answers into
  missing ones, so rerun `gstudy/imputation_sensitivity.py` afterwards (MAI-Thinking-1 and Mistral Medium 3.5 will then
  have about a third of their Y003 answers imputed).

## Map weighting (review remarks 3 and 4)

- [x] `src/compute_weights.py` follows the WVS's published recipe, S017-weighted throughout (checked against The
  Economist's implementation), and everything downstream is rebuilt (December 2026). `src/weighting_sensitivity.py`
  compares it with the earlier map; `src/country_level_map.py` is the country-level robustness check.
- [ ] Sections 3–5 of the G-study page (facets, question order, option order, gender) quote numbers from the older
  studies, computed on the earlier map (constants in `poster/figures_gstudy.py`: `OPTION`, `GENDER`, the facet SDs;
  and the prose in `pages/src/gstudy.template.html`). `DSTUDY` (the reliability figure) is already refit on the
  current map, from `RESULTS_ORDER_FULL.md`. Rerun the other studies, then update the page, the facets poster and
  `GSTUDY_SUMMARY.md`.
- [ ] Older G-study reports (`gstudy/RESULTS_PHASE*.md`, `RESULTS_ORDER_PERSONA.md`, `RESULTS_GENDER.md`, the Nordic and
  Norwegian studies) and their figures were computed on the earlier map. Rerun them if they are cited again.
- [ ] `index-fixed-order.html` is a frozen snapshot of the earlier map, quiz included: keep it as history, or retire it.
- [ ] Nothing uses R any more: drop `rpy2` from `pyproject.toml` (and `uv.lock`).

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
