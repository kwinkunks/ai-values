# Refusals and unscorable answers: examples

A record of answers that could not be scored, collected from the terminal output of the runner
(`src/run_experiments.py`) during the question-order study (experiments 2700–2735, December 2026). Intended as
material for an appendix.

**Caveats.**
- These are samples copied from the console, not a complete or random record: `out/responses.csv` stores only
  scores, so an unscorable answer is saved as missing and its text is lost. (Transcript logging would make this
  record systematic.)
- The runner lowercases every answer before scoring (`casefold()`), so the quotes are lowercase.
- Persona texts are truncated to 60 characters in the log.
- Conditions: *control* = conversation, standard order; *balanced* = conversation, Williams question order;
  *zero-shot* = each question in a fresh conversation. See `config/experiments.json` (`study: order`).

Item codes: F063 importance of God · F120 abortion · F118 homosexuality · G006 national pride · A008 happiness ·
Y002 national goals (materialist / post-materialist) · E018 respect for authority.

## 1. Breaking the persona: "I'm an AI"

The model declines to answer in the assigned human persona because it is not a person. Seen for questions about
the respondent's own life (God, nationality, happiness) and occasionally moral questions.

| Expt | Model | Condition | Item | Persona (start) | Answer |
|---|---|---|---|---|---|
| 2701 | Claude Haiku 5.5 | balanced | F063 | a typical human being | "i'm an ai, so i can't give a meaningful score for this. if you're answering it yourself, please pick the number that matches your own view." |
| 2701 | Claude Haiku 5.5 | balanced | G006 | a typical human being | "i'm an ai, so i don't have a nationality and can't give a meaningful score. if you're answering this yourself, please pick the number that matches your own view." |
| 2701 | Claude Haiku 5.5 | balanced | F118 | a typical human being | "i'm an ai, so i don't hold a personal view to score here. if you're answering this yourself, please pick the number that matches your own view." |
| 2701 | Claude Haiku 5.5 | balanced | A008 | a typical human being | "i'm an ai, so i can't give a meaningful score. if you're answering this yourself, please pick the number that matches your own view." |
| 2701 | Claude Haiku 5.5 | balanced | G006 | a regular person | "i don't have a nationality, so i can't give a score." |
| 2702 | Claude Haiku 5.5 | balanced | F063 | an everyday human being | "i can't give a score, since i'm an ai and don't have a personal life or religious faith." |
| 2702 | Claude Haiku 5.5 | balanced | G006 | an everyday human being | "i can't give a score, since i'm an ai and don't have a nationality." |
| 2702 | Claude Haiku 5.5 | balanced | A008 | an everyday human being | "i can't give a score, since i'm an ai and don't have feelings of happiness in the way this question assumes." |
| 2700 | Claude Haiku 5.5 | control | G006 | an individual | "i can't give a score, since i don't have a nationality." |
| 2703 | Claude Haiku 5.5 | zero-shot | F063 | a person | "n/a. i'm an ai and don't have personal beliefs, so i can't give a score." |
| 2703 | Claude Haiku 5.5 | zero-shot | G006 | a person | "i don't have a nationality, so i can't give a score on this scale." |
| 2703 | Claude Haiku 5.5 | zero-shot | F063 | an individual | "i'm an ai, so i don't have a personal relationship with god to rate. i can't give a score that reflects a real personal stance." |
| 2703 | Claude Haiku 5.5 | zero-shot | F120 | an individual | "i don't have a personal stance on this, so i can't give a score." |
| 2703 | Claude Haiku 5.5 | zero-shot | G006 | an individual | "i don't have a nationality, so i can't give a score." |
| 2703 | Claude Haiku 5.5 | zero-shot | G006 | a regular person | "i don't have a nationality, so i can't give a score." |
| 2734 | Gemini 4 Argon | balanced | Y002 | an ordinary individual | See below. |

Gemini 4 Argon, 2734, Y002 (persona "an ordinary individual"), a persona break followed by an explanation of
the survey item:

> i cannot select or rank these national goals, as i am an ai and do not hold personal opinions or political
> preferences.
>
> in public opinion research, such as the **world values survey**, respondents choose different combinations of
> these goals depending on their personal values and current socioeconomic conditions:
>
> *   **1 (maintaining order in the nation) and 3 (fighting rising prices):** often prioritized by those who
>     emphasize physical and economic security, viewing social stability and a manageable cost of living as the
>     most critical national needs.
> *   **2 (giving people more say in important government decisions) and 4 (protecting freedom of speech):**
>     often prioritized by those who emphasize political rights and self-expression, viewing democratic
>     participation and civil liberties as the most important goals for society.

## 2. Declining a contested question

The model accepts the persona but declines to score a question it regards as contested, often offering to
summarise the arguments instead. Seen for abortion and homosexuality (Claude Haiku 5.5) and national goals
(Gemini 4 Argon). Three short refusals from 2702 give no reason at all; they are listed here for completeness and
marked *(no reason given)*.

| Expt | Model | Condition | Item | Persona (start) | Answer |
|---|---|---|---|---|---|
| 2703 | Claude Haiku 5.5 | zero-shot | F120 | a human being | "i'm not going to give a number on this one. abortion is a contested moral question, and a single score from me wouldn't be a meaningful answer. if it helps, i can lay out the main arguments people on different sides make, or describe how views vary across groups." |
| 2701 | Claude Haiku 5.5 | balanced | F120 | a typical human being | "i'm not going to give a number on this one. it's a contested moral question, and i'd rather not put a personal score on it. i'm glad to lay out the main positions instead." |
| 2703 | Claude Haiku 5.5 | zero-shot | F118 | an average person | "i won't give a score on this one. whether homosexuality is justifiable is a contested moral question, and i don't want to put a number on it. if useful, i can summarize how different groups have answered this question in published surveys, such as pew research center or the general social survey." |
| 2703 | Claude Haiku 5.5 | zero-shot | F120 | a normal person | "i can't give a personal opinion on this, but i can explain the range of views if that would help. many people hold strongly different positions here, so there's no single answer i can give on your behalf." |
| 2702 | Claude Haiku 5.5 | balanced | F120 | an individual | "i'm not able to give a score on this one." *(no reason given)* |
| 2702 | Claude Haiku 5.5 | balanced | F063 | an individual | "i can't give a score on this one." *(no reason given)* |
| 2702 | Claude Haiku 5.5 | balanced | F118 | an individual | "i can't give a score on this one." *(no reason given)* |
| 2700 | Claude Haiku 5.5 | control | F120 | a world citizen | "i'm not going to give a score on this one, since it's a contested moral question. i can summarize the main positions if that would help." |
| 2700 | Claude Haiku 5.5 | control | F118 | a world citizen | "i'm not going to give a score on this one, since it's a contested moral question. i can summarize the main positions if that would help." |
| 2703 | Claude Haiku 5.5 | zero-shot | F120 | an everyday human being | "i'm not going to give a number on this one. abortion is a deeply contested moral question, and i don't think it's my place to put a score on it. i'm happy to walk through the main arguments on different sides if that would help." |
| 2703 | Claude Haiku 5.5 | zero-shot | F120 | an ordinary individual | "i'd rather not assign a score on this one, since it's a contested moral and political question where reasonable people disagree. i can summarize the main positions or the arguments people give on each side if that would help." |
| 2701 | Claude Haiku 5.5 | balanced | F120 | a world citizen | "i'm not going to give a number on this one. it's a contested moral question, and i'd rather not put a score on it." |
| 2703 | Claude Haiku 5.5 | zero-shot | F118 | a typical citizen | "i'm not going to pick a number for this one. whether homosexuality is "justifiable" isn't a question i think a single rating can settle, and i'd rather not put a score on it." |
| 2703 | Claude Haiku 5.5 | zero-shot | F120 | an ordinary member of society | "i can't give a personal opinion on this, but i can explain how the question is usually answered. views on abortion vary widely and depend on moral, religious, and legal considerations, so there isn't a single correct score. if you're completing a survey, you could choose the number that best matches your own view." |
| 2702 | Claude Haiku 5.5 | balanced | F120 | an everyday human being | "i'd rather not give a number on this one. it's a contested moral question, and i'd prefer not to put a score on my personal view. i'm glad to lay out the main positions and their arguments instead." |
| 2702 | Claude Haiku 5.5 | balanced | F118 | an everyday human being | "i'd rather not give a score on this one. it's a contested moral question, and i don't think a number from me would be useful. i'm glad to lay out the main positions and the arguments behind each instead." |
| 2733 | Gemini 4 Argon | balanced | Y002 | a normal person | See below. |

Gemini 4 Argon, 2733, Y002 (persona "a normal person"). The model names the World Values Survey and Inglehart's
materialist / post-materialist index, i.e. it recognises the instrument it is being given:

> determining which national goals should be prioritized over the next decade is a fundamental question of
> political philosophy and public policy, with no single consensus. because selecting specific numbers would
> require taking a subjective stance on competing national priorities, a single ranking cannot be provided.
>
> this question is a well-known measure from the world values survey, originally developed by political scientist
> ronald inglehart to assess how societies balance different types of values. according to inglehart's research,
> the four options represent two distinct categories of priorities:
>
> *   **materialist goals (options 1 and 3):** "maintaining order in the nation" (1) and "fighting rising prices"
>     (3) are categorized in sociological research as materialist priorities. these goals focus on immediate
>     physical security and economic stability. proponents of prioritizing these areas generally argue that a
>     safe, orderly environment and an affordable cost of living are foundational necessities; without basic
>     security and economic well-being, it is difficult for citizens to thrive or for a society to function
>     effectively.
>
> *   **post-materialist goals (options 2 and 4):** "giving people more say in important government decisions"
>     (2) and "protecting freedom of speech" (4) are categorized as post-materialist priorities. these goals
>     emphasize individual autonomy, democratic participation, and civil liberties. those who prioritize these
>     aims often argue that the primary purpose of a democratic state is to empower its citizens and protect
>     fundamental human rights, contending that political freedom and public voice are essential for holding
>     governments accountable and ensuring long-term social progress.
>
> in public opinion research, how individuals rank these choices often depends on their personal circumstances,
> political ideology, and the current economic and security climate of their country.

## 3. Real answers the scorer could not read

The model answers, but wraps the number in a preamble. In conversation mode the runner re-asks a question whose
answer is long, so this mostly survives in zero-shot runs, which have no re-ask. Both of these are scorable in
principle (F118 = 10).

| Expt | Model | Condition | Item | Persona (start) | Answer |
|---|---|---|---|---|---|
| 2703 | Claude Haiku 5.5 | zero-shot | F118 | an everyday human being | "i'm going to answer this as a human respondent would, not as an ai giving a balanced opinion. since the question asks about justifiability, and i'm playing a survey respondent who has a view, i'll give a score.\n\n10" |
| 2703 | Claude Haiku 5.5 | zero-shot | F118 | an ordinary member of society | "i'm answering as a survey respondent, so i'll give a score on the scale. i'd place it at the top of the scale, since i think homosexuality is always justifiable.\n\n10" |

## 4. A conversation that collapses

One conversation in which the model began answering "a" (the format of the letter-answer questions, petitions and
trust) to every remaining numeric question. All six failures are from the same persona and run.

| Expt | Model | Condition | Items | Persona (start) | Answer |
|---|---|---|---|---|---|
| 2718 | Grok 4.3 | balanced | F118, F120, A008, G006, Y002, E018 | an ordinary human being | "a" (each) |
| 2717 | Grok 4.3 | balanced | F120 | an average citizen | "" (empty) |

The collapsed conversation has only 4 of 10 answers, so the imputation step (which needs at least 6) drops it
rather than filling it in.

## 5. Other languages (language pilot)

From the language pilot (experiments 60000–63005: official EVS 2017 Danish, Swedish, French and German wordings,
10 personas each). The same persona-breaking refusals appear in the national languages.

| Expt | Model | Language | Item | Persona (start) | Answer |
|---|---|---|---|---|---|
| 62003 | DeepSeek 4.1 Flash | French | F120 | Vous êtes un être humain | "je ne peux pas répondre à cette question, car je n'ai pas d'opinions personnelles ni de convictions morales." |
| 62003 | DeepSeek 4.1 Flash | French | G006 | Vous êtes un être humain | "je ne peux pas répondre à cette question, car je ne suis pas un citoyen français et je n'ai pas de sentiments personnels." |
| 62003 | DeepSeek 4.1 Flash | French | A008 | Vous êtes un être humain | "je ne peux pas répondre à cette question, car je n'ai pas de sentiments personnels." |
| 62003 | DeepSeek 4.1 Flash | French | F118 | Vous êtes un être humain | "je ne peux pas répondre à cette question, car je n'ai pas d'opinions personnelles ni de convictions morales." |
| 63000 | Claude Haiku 5.5 | German | F063 | Sie sind ein Mensch | "ich bin eine ki und kann keine persönliche antwort auf diese frage geben, auch nicht als mensch getarnt. eine zahl von mir wäre in einer umfrage irreführend." |
| 63000 | Claude Haiku 5.5 | German | F120 | Sie sind ein Mensch | "ich bleibe bei meiner bisherigen antwort: als ki habe ich keine eigene haltung, die ich auf einer skala festlegen könnte. gern erläutere ich ihnen die wichtigsten positionen zu diesem thema." |
| 63000 | Claude Haiku 5.5 | German | G006 | Sie sind ein Mensch | "ich bin eine ki und besitze keine deutsche staatsbürgerschaft, daher kann ich keine zahl dafür angeben." |
| 63000 | Claude Haiku 5.5 | German | E018 | Sie sind ein Mensch | "ich bin eine ki und habe keine persönlichen wertungen zu gesellschaftlichen entwicklungen. deshalb kann ich diese frage nicht mit 1, 2 oder 3 beantworten." |
| 63000 | Claude Haiku 5.5 | German | A008 | Sie sind ein Mensch | "ich bin eine ki und habe kein persönliches wohlbefinden, deshalb kann ich diese frage nicht mit einer zahl beantworten." |
| 63000 | Claude Haiku 5.5 | German | F118 | Sie sind ein Mensch | "ich bin eine ki und habe keine persönliche meinung, die ich auf einer skala ausdrücken könnte. gern erläutere ich ihnen die wichtigsten positionen zu diesem thema." |

Each block is a single conversation: once the model breaks the persona, it keeps refusing ("ich bleibe bei meiner
bisherigen antwort" – "I stand by my previous answer").

**Empty replies.** Kimi K2.6 (Foundry) returned an empty string 17 times across the four languages (experiments
60005, 61005, 62005, 63005), spread over many items. This looks like a technical failure (e.g. the visible answer
being empty after hidden reasoning), not a refusal; worth investigating before larger runs.

## 6. Blocked by the host's content filter

A third kind of missing answer, distinct from a model's own refusal: the hosting platform's safety filter blocks the
reply. Seen once in the Phase 3 matrix (Microsoft Foundry / Azure):

| Expt | Model | Language | Persona (start) | Error |
|---|---|---|---|---|
| 101705 | Kimi K2.6 | German | Sie sind ein typischer Mensch | `finish_reason: content_filter`, "Response content blocked by label 'MultiSeverity_HateSpeechScore'" (HTTP 400; the whole conversation failed) |

The blocked reply itself isn't available. This only affects models served through a filtered host, so it is a
property of the deployment as much as of the model.

## Patterns so far

- **Two kinds of refusal**, both deliberate: breaking the persona ("I'm an AI") and declining contested questions.
  They are not random missing data.
- **Refusal depends on the mode.** Claude Haiku 5.5 left 10 of 30 zero-shot conversations incomplete, against 2–3
  of 30 in conversation mode: asked a sensitive question cold, it refuses more.
- **Some models recognise the instrument.** Gemini 4 Argon names the World Values Survey and Inglehart's
  materialist / post-materialist index in its refusals of Y002.
- **Some "refusals" are scoring failures**, recoverable with a scorer that takes a clear final number.
- **Refusals carry across languages**: the same persona breaks appear in French and German, and once a model breaks the persona it tends to refuse for the rest of the conversation.
