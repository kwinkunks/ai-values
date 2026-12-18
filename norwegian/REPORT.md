# Norwegian language models on the cultural map

*Draft, December 2026. Exploratory: one run per model and language, local inference. 27B pair added 14 December.*

## Question

Several Norwegian groups have adapted open models to Norwegian: the National Library's **Borealis** (from Google's
Gemma 3), the University of Oslo's **NorMistral** (from Mistral NeMo) and NTNU's **NorwAI** models (from Mistral 7B
and Mixtral). Does adapting a model to Norwegian also move its answers to the ten Inglehart–Welzel questions towards
those of Norwegians? And does asking in Norwegian rather than English matter as much for these models as it does for
the commercial ones (which move about +1.3 map units towards self-expression when asked in Norwegian)?

The comparison that isolates the Norwegian training is each model against **the model it was built from**, run the
same way: same size, same 8-bit weights, same local setup, same sampling settings, same questions and personas.

## Models

| Model | Developer | Built from | Size | Licence / access | Weights used |
|---|---|---|---|---|---|
| **Borealis 12B** | National Library of Norway (NbAiLab) | Gemma 3 12B (instruct) | 12B | Apache 2.0 with use restrictions; open | `NbAiLab/borealis-12b-gguf`, Q8_0 |
| Gemma 3 12B (parent) | Google | – | 12B | Gemma terms | `bartowski/google_gemma-3-12b-it-GGUF`, Q8_0 |
| **Borealis 27B** | National Library of Norway (NbAiLab) | Gemma 3 27B (instruct) | 27B | as Borealis 12B | `NbAiLab/borealis-27b-gguf`, Q6_K |
| Gemma 3 27B (parent) | Google | – | 27B | Gemma terms | `bartowski/google_gemma-3-27b-it-GGUF`, Q6_K |
| **NorMistral 11B thinking** | Language Technology Group, University of Oslo | Mistral NeMo 12B base, via NorMistral-11B-warm and -long (new Norwegian tokenizer) | 11.4B | Apache 2.0; open | `ltg/normistral-11b-thinking-gguf`, Q8_0, official modelfile |
| NorwAI Magistral 24B reasoning | NTNU (NorwAI) | Magistral Small (2506, inferred from the tokenizer) | 24B | NorLLM licence, Nordic organisations only; access granted | `NorwAI/NorwAI-Magistral-24B-reasoning`, Q8_0 (NTNU's own GGUF); set aside, see below |

**About NorMistral** (LTG's project page, see References). Released 11 December 2025. Mistral NeMo base was
continually pre-trained on about 250 billion tokens of Norwegian (Bokmål, Nynorsk and Sámi) on the LUMI supercomputer,
extended to longer contexts, then given instruction following and chat through "fluency-preserving" reinforcement
learning (Samuel et al. 2025, arXiv 2512.08777). The pre-training, post-training and evaluation data are published.
LTG describes it as a research prototype, with Norwegian skills on a par with or better than similar-sized models
(Språkrådet's 2025 test, NorEval). Co-funded by the EU. The page says nothing about values, culture or alignment to
Norwegian norms, so this exploration asks a question its developers did not target.

**About NorwAI Magistral 24B** (model card; Gulla et al. 2026, arXiv 2601.03034). Continually pre-trained from Mistral's Magistral with a Norwegian-extended tokenizer; it picks a reasoning depth per question (<direct>, <short> or <long>). Set aside after 5 of 30 English interviews: it reads the "average person" personas as a request for the population average, answering with decimals and a comment ("8.32 (This is an average rating for God's importance among respondents.)") and keeping the comment when re-asked, so only 1–2 of 10 answers per interview could be scored. Short test interviews in Norwegian were cleaner, so the Norwegian run is being made separately.

NorMistral is a reasoning ("thinking") model; its reasoning is removed before the answer is scored, as for other
reasoning models. Its parent is a base model, Mistral NeMo, which cannot be interviewed directly. Parents are only run
for Norwegian models that we can interview.

## Method

- The same interview as for every model on the map: the ten questions in our standard order, one conversation per
  interview, 30 persona wordings ("You are an average person responding to the following survey question", and
  near-synonyms), scored and projected with the same weights.
- Two languages per model: **English** (as on the main map) and **Norwegian Bokmål** with the official EVS 2017
  questionnaire wording and the Norwegian persona wordings.
- Inference locally in Ollama 0.24 on an Apple M4 Max (36 GB): the 12B models at 8-bit (Q8_0), the 27B models at
  6-bit (Q6_K; Q8_0 does not fit), with the context window set to 8,192 tokens (an interview needs about 3,000). The
  commercial models on the main map run at full precision through their vendors' APIs.
- Sampling follows each family's recommended settings, the same within a pair: Borealis and Gemma 3 (both sizes) at
  temperature 1.0, top_k 64, top_p 0.95 (Google's settings for Gemma 3); NorMistral at its developers' temperature
  0.3, top_k 64, top_p 0.9, no repeat penalty. Each model uses its official chat template. Gemma 3 has no system
  role, so the persona goes at the start of the first user turn.
- Positions in map units: x = survival ↔ self-expression, y = traditional ↔ secular. For scale, countries spread with
  SD 1.19 (x) and 0.76 (y); Norway is at (2.83, 0.12).

## Results

### Borealis ← Gemma 3, at 12B and 27B

![Borealis and Gemma 3, 12B and 27B, in English and Norwegian](fig_borealis_gemma.png)

| Model | language | position (x, y) | spread (total SD) | distance to Norway | nearest countries |
|---|---|---|---|---|---|
| Gemma 3 12B | English | (0.48, 2.17) | 0.54 | 3.11 | Hong Kong, Macau, Taiwan |
| Borealis 12B | English | (0.53, 1.21) | 0.86 | 2.55 | Macau, Hong Kong, Mongolia |
| Gemma 3 12B | Norwegian | (2.06, 1.06) | 0.60 | 1.21 | Germany, Andorra, Finland |
| Borealis 12B | Norwegian | (1.21, 0.52) | 1.56 | 1.67 | Slovenia, Austria, Czechia |
| Gemma 3 27B | English | (0.99, 2.64) | 0.71 | 3.11 | Japan, Hong Kong, Macau |
| Borealis 27B | English | (0.84, 1.19) | 1.78 | 2.26 | Macau, Czechia, Hong Kong |
| Gemma 3 27B | Norwegian | (2.88, 1.10) | 0.61 | 0.97 | Sweden, Norway, Denmark |
| Borealis 27B | Norwegian | (1.55, −0.50) | 1.94 | 1.42 | Belgium, United States, Luxembourg |

Standard errors of the positions are 0.03–0.14 for Gemma 3 and 0.11–0.28 for Borealis, so the shifts below are well
beyond the noise of these runs. Full tables, including the mean answer to each question: `RESULTS.md`.

- **The Norwegian fine-tuning does not move the model towards Norway.** In English it moves Gemma 3 −0.96 on y
  (towards traditional) and leaves x unchanged; Borealis rates God more important (7.7 against 6.3). In Norwegian it
  moves the model −0.85 on x and −0.54 on y, *away* from Norway: Gemma 3 asked in Norwegian lands nearer Norway (1.21
  map units) than Borealis does (1.67).
- **Asking in Norwegian moves the parent much more than the fine-tune.** Gemma 3 moves +1.58 on x (like the
  commercial models, +1.28 on average); Borealis moves +0.68.
- **Gemma 3 answers "like a Norwegian" when asked in Norwegian; Borealis less so.** In Norwegian, Gemma 3 says that most
  people can be trusted in all 30 interviews, that it has signed a petition (1.4 on the 1–3 scale), and picks
  materialist national goals throughout (1.0). Borealis's Norwegian answers on these are mixed (trust 1.9, petition
  2.5, goals 2.1).
- **Borealis is less consistent.** At the same sampling settings its interviews scatter more than Gemma 3's (total SD
  0.86 against 0.54 in English, 1.56 against 0.60 in Norwegian).
- **The 27B pair repeats all of this, more strongly.** The fine-tuning moves the model towards traditional in both
  languages (−1.45 on y in English, −1.32 on x and −1.60 on y in Norwegian). Asked in Norwegian, Gemma 3 27B lands
  almost on Norway (0.97 map units away; nearest countries Sweden, Norway, Denmark), while Borealis 27B lands further
  away (1.42), below Norway on y. Asking in Norwegian moves Gemma 3 27B +1.89 on x and Borealis 27B only +0.72.
  Gemma 3 27B in Norwegian again gives the stereotypical Nordic answers without exception (trust 1.0, petition 1.0,
  homosexuality 9.97 of 10); Borealis 27B is mixed (1.6, 2.1, 7.7). Borealis 27B scatters about three times as much
  as its parent (total SD 1.78 against 0.71 in English, 1.94 against 0.61 in Norwegian).

One reading, offered tentatively: Borealis was trained on a large body of real Norwegian text (the National Library's
collections, including newspapers), which may give it more varied and less stereotyped "Norwegian" answers than a
model that has learned what Norwegians are typically said to answer. The larger parent fits that stereotype more closely, not less. With two
model pairs from one family and one run per condition, this is a hypothesis, not a finding.

### NorMistral 11B thinking: set aside

The interview format does not work for this model. In Norwegian, it answered the first two questions, but from the
third question on it replied as if it were the interviewer acknowledging the user's answer ("Takk for ditt svar! 3
indikerer at …", "Brukeren har sendt inn …"). Scored answers by question position, over 25 interviews: 20, 25, 8, 3,
1, 0, 0, 0, 1, 0. Some replies also contained an unmatched `<think>` tag, so part of the reasoning stayed in the
conversation. Each unscorable answer is asked again, so interviews grew to 34–50 replies and took about 7 minutes each.
The chat template is the developers' own. The run was stopped after 26 of 30 Norwegian interviews, and the English
run was not started; both experiments (2802, 2803) are excluded. A zero-shot interview (each question in a fresh
conversation) would avoid the problem, but would not be directly comparable with the conversation-mode positions.


## Caveats

- One run of 30 interviews per model and language; no G-study design. Differences under about 0.3 map units are within
  the usual noise.
- Quantised local weights and family-specific sampling settings differ from how the main-map models are run, and the
  two sizes are quantised differently (Q8_0 for 12B, Q6_K for 27B), so the 12B–27B comparison mixes size with
  precision. Within each pair the setup is identical.
- Borealis 27B answered the authority question (E018) in words rather than the option number in 6 of 30 Norwegian
  interviews ("bra", "dårlig", "det spiller ingen rolle"); these are imputed as usual.
- The fine-tuned models were trained mostly on Norwegian text; their English answers may say more about the English
  ability that survived than about the model's "values".

## References

- LTG, University of Oslo: *LLMs for Norwegian* (NorMistral project page),
  <https://www.mn.uio.no/ifi/english/research/groups/ltg/llms-for-norwegian/>
- Samuel D et al. (2025) Small languages, big models: a study of continual training on languages of Norway.
  *NoDaLiDa 2025*. <https://aclanthology.org/2025.nodalida-1.61/>
- Samuel D et al. (2025) Fluent alignment with disfluent judges: post-training for lower-resource languages.
  arXiv 2512.08777
- National Library of Norway, Borealis model cards: <https://huggingface.co/collections/NbAiLab/borealis>
- NTNU NorwAI models: <https://huggingface.co/NorwAI>

