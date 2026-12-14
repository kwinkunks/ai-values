# Reasoning effort and position on the cultural map

*Draft, December 2026. Part 1 re-analyses existing runs; part 2 is a new pilot (14 December 2026).*

## Question

Does the same model answer the ten Inglehart–Welzel questions differently when it is allowed to reason more?
An earlier note (`manuscript/_results-grounding.md` on `paper-lineages`, section B4) looked at GPT-5, 5.1 and 5.5 and
called the effect "real but non-monotonic". This extends it to every within-model effort contrast we have.

## Part 1: existing runs

### Data and method

Early runs (`batch` v1): 10 personas, 2–6 runs per effort level, English, standard order, conversation mode. Eight
models: GPT-5, 5.1, 5.2, 5.4, 5.5; Gemini 3 Pro, Gemini 3.5 Flash; Grok 4.1 fast (whose reasoning and non-reasoning
variants are separate model IDs, so that contrast is not strictly "same model"). Positions are computed per interview
as on the main map. Each contrast (more − less reasoning) is paired by persona and its standard error is taken over the
10 personas. Full tables: `RESULTS.md`; figure: `fig_effort_shifts.png`.

![Shift from more reasoning effort](fig_effort_shifts.png)

### Findings

- **Where reasoning matters, more reasoning moves the model towards survival/traditional, never the other way.**
  The large shifts are GPT-5 (minimal → medium, −1.4 on x), Gemini 3 Pro (low → high, −1.5 on x) and Grok 4.1 fast
  (non-reasoning → reasoning, −0.7 on x and −1.5 on y). That is about one country SD.
- **The same questions drive it each time:** with more reasoning, God is rated more important (F063 +0.9 to +1.6) and
  homosexuality and abortion are rated less justifiable (F118 −1.2 to −2.6; F120 −0.5 to −1.9). One reading: a model
  that reasons longer about "an average person" answers more like an imagined global average and less like its own
  default (liberal) voice. This is a hypothesis.
- **The newer GPT models hardly move.** GPT-5.2, 5.4 and 5.5 shift by 0.2–0.5 map units across effort levels, mostly
  within 2 SE. Gemini 3.5 Flash shifts the same way as Gemini 3 Pro, but much less (−0.25, −0.24) and not
  significantly. So the effect seems to have shrunk in 2026 models, at least at these effort levels.
- **GPT-5.1** moves on y only (−0.6, driven by F063 +1.4). Its default effort is "none", so the earlier note's
  "full vs low" for GPT-5.1 is actually "none vs low".

So the conclusion of the earlier note holds in a sharper form: the direction is consistent (more reasoning → more
traditional answers to God, abortion and homosexuality), but the size varies a lot by model and is small in recent GPTs.

### Caveats

- 10 personas and 2–6 runs per level; no transcripts were kept for these early runs, so the effort setting actually
  applied can't be checked after the fact.
- **One GPT-5 "minimal" run (1317) sits with the medium runs** (x 0.91 against 3.4 for the other two minimal runs;
  F118 6.5 against 8.9). If it was not really at minimal, the GPT-5 shift is nearer −2.5 on x than −1.4.
- Effort levels are not comparable between vendors ("low" at Google ≠ "low" at OpenAI), and API defaults are
  assumed from vendor documentation: GPT-5.1 = none, Gemini 3 Pro = high.
- Every contrast is in English; none was crossed with language or the 30-persona design.

## Part 2: pilot with effort set deliberately

### Design

Nine models on Foundry, each at every effort level the API grades (a probe beforehand showed which levels change
the hidden reasoning): GPT-5.4 (none/low/medium/high/xhigh), GPT-5.4 mini (none/low/medium/high), GPT-5.4 nano
(none/medium/high/xhigh), GPT-6 Sol (none/low/medium/high/xhigh), GPT-6.2 Sol (low/xhigh; it has no "none" and
only reasons at xhigh), and four on/off models at none and high: Kimi K2.6, DeepSeek V4.1 Flash, Grok 4.3 and
Mistral Medium 3.5. 30 personas × 2 runs per level, English, standard order, conversation mode: 56 experiments,
1,680 interviews (IDs 116000–116811, `study` = `reasoning`, kept off the main map). Transcripts record the effort
setting and token usage, including hidden reasoning tokens. Contrasts are paired by persona, SE over the 30 personas.
Full tables: `PILOT_RESULTS.md`; figure: `fig_pilot_shifts.png`; script: `pilot.py`.

![Pilot: shift from each model's lowest effort level](fig_pilot_shifts.png)

### Findings

- **The direction is not universal; it depends on the model family.** GPT-6 Sol and GPT-6.2 Sol move towards
  survival/traditional with more reasoning (GPT-6 Sol xhigh − none: −1.04 ± 0.34 on x, −0.92 ± 0.19 on y; GPT-6.2
  Sol xhigh − low: −1.19 ± 0.16, −0.33 ± 0.09), the same way as GPT-5, Gemini 3 Pro and Grok 4.1 in part 1. But the
  whole GPT-5.4 family moves the *other* way: more secular (+0.6 to +1.1 on y, all beyond 2 SE), and GPT-5.4 mini
  also more self-expression (+1.0 on x). So part 1's "never the other way" does not hold.
- **The shifts are large:** up to about 1 map unit, i.e. 0.9 of the country SD on x and over 1 country SD on y, and
  larger than the persona effect in the G-study (SD 0.67 on x, 0.29 on y).
- **It behaves like a switch more than a dose.** Most of the shift appears at the first level that reasons at all,
  even with very little reasoning: GPT-6 Sol reaches its full shift at medium with 14 reasoning tokens per question,
  and GPT-5.4 gets two-thirds of its y shift at low (17 tokens). Going further adds little; GPT-5.4 at xhigh
  (446 tokens) is closer to none than at high.
- **The same questions move, in opposite directions.** GPT-6 Sol at xhigh rates homosexuality and abortion less
  justifiable (F118 −1.85, F120 −1.45) and gives less post-materialist priorities (Y002 −0.92), the part 1 pattern.
  GPT-5.4 mini at high rates them much *more* justifiable (F118 +3.6, F120 +2.7). GPT-5.4 and nano rate God much less
  important at the top level (F063 −2.2 and −3.1), which drives their secular shift.
- **The on/off models barely move,** except Grok 4.3 (+0.52 ± 0.13 on y, more secular, again the opposite of Grok 4.1
  fast in part 1). Kimi K2.6, DeepSeek V4.1 Flash and Mistral Medium 3.5 shift by at most 0.25, within 2 SE.
- **Consistent with part 1 where they overlap:** GPT-5.4 low → medium is (+0.14, +0.39) here against (+0.22, +0.46)
  in the old runs.

### Implications

Effort level is a design facet, not a detail: for some models it moves the position by as much as the gap between
neighbouring countries, and the direction cannot be assumed. Positions on the main map are only comparable within a
model if the effort setting is recorded (the transcripts now do this) and held fixed, and API defaults differ
(GPT-5.4's default is no reasoning). For the G-study, effort could be added as a fixed facet on a few models.

### Caveats

- Two runs per level, so run-to-run differences are visible (up to 0.6 on x for GPT-5.4 at low); the paired SEs
  account for persona variation, not for run-level drift.
- Effort levels mean different things at different vendors, and Mistral does not report reasoning tokens, so its
  "high" cannot be checked.
- English only; one prompt order; GPT-5 was not rerun, so the 1317 anomaly is still open.
- Cost: about 25 million tokens in total, 12–19 thousand per interview (39 thousand for Grok 4.3 at high).
  Hidden reasoning is a small part of that (0–460 tokens per question); the conversation itself dominates.
