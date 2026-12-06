# Phase 3 design: the full experiment matrix

**Status (5 December 2026): launched** as experiments 100000–102406 (`study: matrix`): 25 models × 7 languages
(EN, NB = official Norwegian, DA, SV, FR, DE, KA) × 10 personas, balanced (Williams) order, 1 run, 1,750 conversations.
Decisions: official Norwegian wording (code `NB`); no eighth language (Spanish and Arabic judged too geographically
vague); transcripts committed to git; the last-line scoring rule adopted (see below); no separate timing pilot.

Draft, December 2026. Based on Phases 1, 2 and 4 and the language pilot (`RESULTS_PHASE1.md`, `RESULTS_PHASE2.md`,
`RESULTS_PHASE4.md`, `RESULTS_LANGUAGE_PILOT.md`). The aim is one balanced dataset that supports claims about LLMs in
general, about vendors, about lineages and their evolution, and about how far a model's "values" hold across
languages, all with known reliability.

## What the earlier phases tell us

| Facet | Evidence | Design consequence |
|---|---|---|
| Repeat run | Run-to-run SD ≈ 0.03 (Phases 1, 2, 4; pilot) | **1 run.** Re-running adds nothing a new persona doesn't. |
| Persona wording | Matters for a single conversation, but with languages in the universe, 10 → 30 personas raises G by only ~0.02 (Phase 2, pilot) | **10 personas per language** (the original `v1` set, translated). |
| Question language | Model × language is about as large as the model effect (SD 0.5–0.6); only ~0.4–0.65 of the model signal holds across languages | **Many languages.** Reliability comes from languages, not personas. |
| Question order | Order + model × order ≈ 15–23% of single-conversation variance; answers asked first ≈ zero-shot answers; the standard order moves positions (Phase 4) | **Vary the order (balanced Williams design)**, one Williams row per persona. With 10 personas and 10 Williams rows this is free and balances position within every model × language cell. |
| Conversation vs zero-shot | Zero-shot shifts positions and raises refusals (Phase 4) | **Conversation mode only** in the matrix; zero-shot stays a separate study. |
| Hosting | GPT-5.4 on OpenAI vs Foundry: y differed by 0.6 on 10 personas (p = 0.1), confounded with snapshot and date | Use one host per model in the matrix; note it. |

**D-study** (pilot components, relative G of a model's language-averaged position, 1 run):

| Languages | Personas per language | G (x / y) | Conversations per model |
|---|---|---|---|
| 5 | 10 | 0.82 / 0.88 | 50 |
| 7 | 10 | 0.86 / 0.91 | 70 |
| 8 | 10 | ≈ 0.87 / 0.92 | 80 |
| 10 | 10 | 0.90 / 0.93 | 100 |
| 7 | 30 | 0.88 / 0.92 | 210 |

So **7–8 languages × 10 personas** reaches G ≈ 0.9 at 70–80 conversations per model. Phase 2's Norwegian/Georgian
components (less of the signal language-general) would put G a few points lower; the matrix will pin this down.

## Proposed matrix

**Design:** model × language × persona (10, nested in language), 1 run, conversation mode, Williams-balanced
question order with persona *i* ↔ Williams row *i* (`question_order: williams`, `order_offset: 0`). Fully crossed
model × language, so every component (model, language, model × language, persona, model × persona, order,
model × order, residual) is estimable, and the order facet comes for free.

**Languages (8):**

| Language | Status | Note |
|---|---|---|
| English | ready | Re-run under the balanced-order design, so it is comparable with the others. |
| Norwegian | ready (official file available) | Use `questions_no_official.csv` (official EVS 2017); the existing `questions_no.csv` is our own translation (see below). |
| Danish, Swedish, French, German | ready (official EVS 2017) | Pilot ran cleanly. |
| Georgian | ready | Earlier G006 / A008 failures were empty replies (now re-asked), not a scoring problem. The only non-Western-European language so far. |
| One more, outside Northern/Western Europe | to choose | Phase 2 recommends a language not tied to one country, e.g. **Spanish** (Spain + Latin America in the IVS) or **Arabic**; both have official WVS questionnaires. Spanish is the cheapest to validate. |

If 8 is too many, drop to EN, NO, DA, SV, FR, DE + one non-European (G ≈ 0.86 / 0.91).

**Models (about 22),** chosen so each research question has a contrast built in, all cheap and fast (no Google
models, per decision):

| Contrast | Models | Host |
|---|---|---|
| OpenAI lineage over time | GPT-5.6 Sol → GPT-6 Sol → GPT-6.1 Sol → GPT-6.2 Sol | Foundry (deployed) |
| OpenAI size within a generation | GPT-5.4 nano / mini / GPT-5.4 | Foundry (deployed) |
| OpenAI variants | GPT-6 Astra, GPT-6.2 Astra, GPT-6 Luna (optional) | Foundry (deployed) |
| Anthropic lineage | Claude Sonnet 4.6 → 5 → 5.5; Claude Haiku 4.5 → 5.5 | Anthropic API |
| Anthropic size | Haiku 5.5 / Sonnet 5.5 / Opus 5.5 | Anthropic API (Opus 5.5 is the only Opus: $4/$20 per M tokens) |
| xAI lineage | Grok 4.3 → 4.7 | Foundry (deployed) |
| DeepSeek lineage and size | DeepSeek 3.2; DeepSeek 4 Flash → 4.1 Flash | Foundry (deployed) |
| Mistral size | Mistral Large 3, Mistral Medium 3.5 | Foundry (deployed) |
| Other vendors | Kimi K2.6 (Moonshot), MAI Thinking 1 (Microsoft), Cohere Command A (new vendor; deploy) | Foundry |

Retired Claude models (Sonnet 3.7, Opus 4, Sonnet 4, Sonnet 4.5) can't be re-run; their existing English data stays
in the lineage analysis as standard-order data.

**Size:** 22 models × 8 languages × 10 personas = **1,760 conversations** (about 18,000 questions, plus re-asks).

**Cost (rough):** a conversation is about 10 short turns (≈ 5k input tokens in total, few visible output tokens),
plus hidden reasoning for reasoning models, which dominates and is hard to predict. Cheap models (Haiku 5.5,
nano/mini, Flash) cost cents per model; Sonnet 5.5 roughly $2–4 and Opus 5.5 roughly $4–8 for 80 conversations,
depending on reasoning. Expect tens of dollars in total, not hundreds, but measure on the first few experiments before
launching everything.

## Before launching

1. **Kimi K2.6 empty replies (handled).** 17 empty answers in the pilot (Foundry), all mid-conversation; 15 fresh
   single questions all came back fine, so it couldn't be reproduced directly. Kimi writes 2,000–6,000 characters
   of hidden reasoning per one-letter answer. The runner now re-asks an empty reply (conversation and zero-shot), as it
   already did for replies too long to parse. Note Kimi's reasoning volume in the cost estimate.
2. **Georgian scoring (handled).** The G006 / A008 failures for MAI Thinking 1 were empty replies, not parsing: in a
   diagnostic, its answers were clean digits or empty strings (2 of 6). The empty-reply re-ask covers it.
3. **Norwegian wording (decision needed).** `questions_no.csv` is our own translation; the official EVS 2017 Norway
   wording is now in `questions_no_official.csv` (comparison in `data/prompts/SOURCES.md`). Material differences:
   abortion adds "selvbestemt" (elective) and uses "berettiget" for "justifiable"; national pride asks about
   nationality rather than citizenship, with two different answer labels. Recommendation: use the official file in
   the matrix (e.g. as its own language code with the existing `no` personas), keeping `NO` for the existing results.
4. **Choose the eighth language** and build its files from the official questionnaire (same procedure as
   DA/SV/FR/DE; see `data/prompts/SOURCES.md`).
5. **Transcript logging (done).** The runner now appends every interview (full message history with raw answers,
   re-asks and refusals, the question order, and the scores) to `out/transcripts/<experiment>.jsonl`. Decide whether
   to commit transcripts to git (about 2–10 kB per conversation, so roughly 10 MB for the matrix).
6. **Scorer (done).** `src/score.py` now has a last-line fallback: an answer that doesn't parse is accepted only if
   its last non-empty line is nothing but a valid answer (an in-range number, or an allowed letter), e.g. a preamble
   followed by "10". Ambiguous answers ("1-10", "around 7") stay missing. Transcripts allow re-scoring under either rule.
7. **Pilot a timing/cost check:** run one model × all languages first (80 conversations) and extrapolate.

## Analysis plan

Phase 2's model extended to the full matrix: y = μ + language + model + model × language + order + model × order
+ persona (within language) + model × persona + residual (per-model SD), per axis; plus the vendor / lineage / time
decomposition of the model effect (as in `lineage.py`), now estimated on language-averaged universe scores. Report
G and Φ with language in the universe, pairwise distinguishability, vendor scatter, lineage drift, and per-language
shifts toward each country.

## Lesson from the matrix (found during the run)

Persona *i* got Williams order *i* in every language (`order_offset: 0`), so question order is aliased with the
persona's cross-language identity, and with 1 run each model × language × persona cell has a single conversation.
Model positions, model × language and reliability are unaffected (every cell still has all 10 orders, balanced),
and order effects were measured separately in Phase 4. But the analysis can only estimate a combined *prompt
variant* (persona + its order), and because the same variants recur in every language, a model's reaction to a
variant (SD ≈ 0.33 in the interim fit) doesn't average out as languages are added. **For future rounds:** vary the
pairing by language (e.g. `order_offset` = language index), so persona and order separate and model × variant error
shrinks with languages too.
