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
  and the facets poster have no manifest yet. Phase 1 is pinned by date (`phase1.DATA_CUTOFF`), and every current-map
  fit stores a hash of its data that readers check (`gstudy/fitcache.py`), but give them a manifest when they are rerun.
- [x] The G-study page (`pages/gstudy.html`) rebuilt with all 41 balanced-survey models (with the data-completeness
  table for remark 2).
- [ ] Dashboard uncertainty: the model ellipses (Hotelling, `src/compare.py`) treat a model's 30 interviews as
  independent, but they come three to a question order, so they are roughly 10-15% too narrow. Replace them with
  ellipses that account for the shared orders: posterior ones from the balanced fit, or ones clustered by order. The
  country ellipses (`src/country_ellipses.py`) ignore the surveys' clustering, strata and waves; a design-based
  variance needs the WVS/EVS design variables.
- [x] Scoring of invalid answers (December 2026). `src/score.py` no longer invents scores: out-of-range numbers and
  invalid Y002 pairs are unscorable, and a Y003 answer must name at least one of the 11 listed qualities (empty
  answers, refusals in any language and bare option numbers are unscorable). `src/rescore.py` rescored
  `responses.csv` from the transcripts: 124 cells (`out/rescore_log.csv`), 97 of them Y003; in the frozen sets 30,
  mostly the Georgian runs of Mistral M 3.5.2 (10 of 30 interviews) and MAI Thinking 1 (9 of 30), which the first
  audit wrongly put in their English runs. Interviews from before transcripts were kept (Phase 1 and older) can't be
  rescored. Affected fits refit; reports, pages, posters and the dashboard rebuilt.

## Map weighting (review remarks 3 and 4)

- [x] `src/compute_weights.py` follows the WVS's published recipe, S017-weighted throughout (checked against The
  Economist's implementation), and everything downstream is rebuilt (December 2026). `src/weighting_sensitivity.py`
  compares it with the earlier map; `src/country_level_map.py` is the country-level robustness check.
- [x] Sections 3–5 of the G-study page and the facets poster are on the current map (December 2026): Phase 1 (same
  105 models, `phase1.DATA_CUTOFF`) and Phase 3 refit, the full crossing and replicate refit, gender and option order
  rerun; constants in `poster/figures_gstudy.py`, the page prose and `GSTUDY_SUMMARY.md` updated.
- [ ] Older G-study reports (`RESULTS_PHASE2.md`, `RESULTS_PHASE4.md`, `RESULTS_ORDER_PERSONA.md`, the pilot, lineage, the
  Nordic and Norwegian studies) and their figures were computed on the earlier map; `GSTUDY_SUMMARY.md` marks them. Rerun them if they are cited again.
  Their fits carry no data hash, so running one of those scripts refits it. Phase 1 answers predate transcripts and
  were not rescored; say so in `RESULTS_PHASE1.md` if it is cited.
- [ ] `index-fixed-order.html` is a frozen snapshot of the earlier map, quiz included: keep it as history, or retire it.
- [x] Nothing uses R any more: `rpy2` dropped from `pyproject.toml` and `uv.lock`.

## Refusals (review remark 2)

Some models decline to answer as a person, and the refusal lasts the rest of the interview. It depends on the
question order (orders opening with national pride or respect for authority), so the balanced design is balanced as
asked but not as kept. Gemini 4 Argon and Carbon kept 17 of 30, Muse Spark Open 24 of 30 (after the rescore).

- [ ] Decide a policy for future runs: re-ask a refused interview with a fresh conversation (same slot, same order),
  up to a fixed number of tries, and record that it was re-asked; or keep the refusal and report it. (No Gemini budget
  is left, so re-asking can't help Argon or Carbon.)
- [ ] Report the refusal rate as its own measure per model (and per question order), e.g. on the dashboard and the
  G-study page, instead of only as missing data. The scorer now marks invalid answers unscorable
  (`out/rescore_log.csv`); what's left is telling refusals apart from format failures in the transcripts.
- [ ] Optionally weight kept interviews so each question order and option order counts equally, and report how far
  positions move (Argon, Carbon and Spark Open move by about 0.1 map units).
