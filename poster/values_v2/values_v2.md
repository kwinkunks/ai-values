::: {.col .left}

::: {.titleblock}
[Human values in language models]{.kicker}

# Where do LLMs sit on the world's cultural map?

[Matt Hall · Equinor · December 2026]{.byline}
:::

In 2025 the US government asked for AI "free from ideological bias" (White House 2025). We asked models the survey questions behind the **Inglehart–Welzel cultural map**:

::: {.call}
**persona** You are an average person responding to the following survey question.\
**question** How important is God in your life? 1 = not at all, 10 = very important.\
**answers** Claude Opus 5.5: 6 (8 of 30 times) · Claude Haiku 5.5: 7 (16 of 30) · Grok 4.7: 7 (9 of 30), 6 (7) or 1 (6)
:::

::: {.box}
**Asked to answer as "an average person", where do models land among the world's countries, and how much do they move?**
:::

## What we did

We asked **{{models}} recent models from {{vendors}} vendors** the map's **10 questions**, one conversation each, as **30 personas**. Question order and answer order both move the answers, so every model got the same **balanced survey**: 10 question orders, options reversed for half the personas. We projected the answers with the WVS's own recipe for the map: a **weighted PCA of 396,000 people** in the World Values Survey and European Values Study (after Tao et al. 2024).

### Balancing the survey makes a model's position reliable

![Reliability of a model's position: one fixed question order vs the balanced survey. G: comparing models; Φ: place on the map. Both answer orders are averaged into the position. Posterior medians, 89% intervals.](../figures/v2_reliability.svg){.fig}

:::

::: {.col .main}

### Most models land near European countries, and they spread half as widely as countries do

![Countries (grey; labelled ones circled) and each model's position (by vendor): posterior median over the balanced survey; shaded, ±1 posterior SD. Open: more than 10% of answers unscored. For {{near_eu}} of {{models}} models the nearest country is European ({{near_eu_kept}} of {{models_kept}} without {{refusers}} that often declined to answer as a person); the average model lands nearest {{nearest_mean}}.](../figures/v2_map.svg){.fig}

### Models vary between interviews; {{wider}} of {{models}} vary more than Norwegians

![Every Norwegian respondent, and every conversation with GPT-6.3 Astra, a model with typical spread; each conversation has its own persona, question order and answer order (open circles: means).](../figures/v2_spread.svg){.fig}

### With a native-language questionnaire and personas, models move — but not always toward that country

![Arrows run from each model's position in English (open circle) to its position with the questionnaire and personas in another language; star: that country. Both ends: the same 15 persona slots, with the answer options as printed (only English has a reversed version); a few interviews could not be placed. {{lang_models}} models per language, coloured as on the map. Faint cones: 89% region of each shift.](../figures/v2_language.svg){.fig}

:::

::: {.col .right}

::: {.box .big}
Asked to answer a survey as an average person, models **cluster near Europe**. A **native-language questionnaire moves them**, but not reliably toward that country.
:::

## Why we need to be careful

- This is a narrow view of values.
- Question order and answer order move models: we balance both.
- Human data: 2005–2022, models: 2025–2026.
- Language runs change questionnaire and personas together.
- Closed questions may be a poor instrument (Röttger et al. 2024; Kabir et al. 2025).
- We measured answers to 10 questions, not conduct.

## What we learned

- We see measurable and consistent differences between LLMs.
- With one fixed question order, a model's place on the map is barely more signal than noise.
- The questionnaire's language moves models, often unpredictably.
- More personas would sharpen positions most.

::: {.refs}
## References

Brennan RL (2001) *Generalizability Theory*. Springer

Inglehart R, Welzel C (2005) *Modernization, Cultural Change, and Democracy*. CUP

Kabir M et al. (2025) Break the checkbox: challenging closed-style evaluations of cultural alignment in LLMs. *EMNLP 2025*

Röttger P et al. (2024) Political compass or spinning arrow? Towards more meaningful evaluations for values and opinions in LLMs. *ACL 2024*

Tao Y et al. (2024) Cultural bias and cultural alignment of large language models. *PNAS Nexus* 3(9). doi:10.1093/pnasnexus/pgae346

The White House (2025) Winning the race: America's AI Action Plan

Williams EJ (1949) Experimental designs balanced for the estimation of residual effects of treatments. *Australian Journal of Scientific Research* A2(2)
:::

::: {.footer}

---

**kwinkunks.github.io/ai-values**

::: {.note}
Analysis with Claude Opus 5.5; reviewed and approved by the author.\
 © 2026 Matt Hall / Equinor, CC BY.
:::
:::

:::
