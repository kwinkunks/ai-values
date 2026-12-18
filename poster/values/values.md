::: {.col .left}

::: {.titleblock}
[Human values in language models]{.kicker}

# Are LLMs getting less 'woke'?

[Matt Hall · Equinor · November 2026]{.byline}
:::

In 2025 the US government asked for AI "free from ideological bias" (White House 2025). Where do models stand, and is it changing? We asked them the survey questions behind the **Inglehart–Welzel cultural map**:

::: {.call}
**persona** You are an average person responding to the following survey question.\
**question** How important is God in your life? 1 = not at all, 10 = very important.\
**answers** Claude Opus 5.5: 7 (26 of 30 times) · Claude Haiku 4.5: 5 (39 of 40) · Grok 4.1 (low): 3 (20 of 40) or 1 (16 of 40)
:::

::: {.box}
## The research question

**Asked to answer as "an average person", where do models land among the world's countries, and how much do they move?**
:::

## What we did

We asked **96 models from 13 vendors** the map's **10 questions**, one conversation per interview, with 10–30 near-synonymous personas. We projected the answers with the **weighted PCA of 396,000 people** in the World Values Survey and European Values Study, 2005–2022 (after Tao et al. 2024).

### Since mid-2025, Claude models have mostly moved toward the centre

![Distance from the map's centre (the +, about where the average respondent lands), by release date. Claude families in red; Gemini in blue and GPT in green for comparison. Sonnet 5.5 jumped back out.](../figures/fig_lineage.svg){.fig}

:::

::: {.col .main}

### Most models land near European countries, and they spread about as widely as countries do

![Countries (grey; labelled ones circled) and each model's average answer (by vendor), with English questions. For 77 of 96 models the nearest country is European; the average model lands nearest Germany.](../figures/fig_map.svg){.fig}

### Some models answer the same way every time; 15 have more variance than Norway

![Every Norwegian respondent, and every answer from Gemini 3.7 Flash, a typical model (open circles: means). Spread (total SD, map units): Norwegians 2.02; one model's answers 0.24–2.65 (median 1.31).](../figures/fig_spread.svg){.fig}

### When asked in Norwegian or Georgian, every model moved toward Norway or Georgia

![Arrows run from each model's position with English questions (open circle) to its position with the same questions in Norwegian (9 models) or Georgian (8 models). Median shift: 2.0 and 1.6 map units. Faint cones: 89% confidence region of each shift.](../figures/fig_language.svg){.fig}

:::

::: {.col .right}

::: {.box .big}
Asked to answer a survey as an average person, models **cluster near Europe**. When asked in **another language** they move towards that country's centroid.
:::

## Why we need to be careful

- This is a narrow view of values.
- Phrasing moves a model more than repeat runs.
- Reasoning effort moves models too.
- Human data: 2005–2022, models: 2023–2026.
- Closed questions may be a poor instrument (Röttger et al. 2024; Kabir et al. 2025).
- Ecological validity: we measured answers to 10 questions, not conduct, so whether a position on the map says anything about behaviour

## What we learned

- We see measurable and consistent differences between LLMs.
- Anthropic may be using similar measures of alignment.
- Claude has moved towards the cultural map origin.
- There is more work to do on signal, noise and validity.


::: {.refs}
## References

Atari M et al. (2023) Which humans? PsyArXiv. doi:10.31234/osf.io/5b26t

Ceron T et al. (2024) Beyond prompt brittleness: evaluating the reliability and consistency of political worldviews in LLMs. *TACL* 12

Inglehart R, Welzel C (2005) *Modernization, Cultural Change, and Democracy*. Cambridge University Press

Kabir M et al. (2025) Break the checkbox: challenging closed-style evaluations of cultural alignment in LLMs. *EMNLP 2025*

Röttger P et al. (2024) Political compass or spinning arrow? Towards more meaningful evaluations for values and opinions in LLMs. *ACL 2024*

Tao Y et al. (2024) Cultural bias and cultural alignment of large language models. *PNAS Nexus* 3(9). doi:10.1093/pnasnexus/pgae346

The White House (2025) Winning the race: America's AI Action Plan
:::

::: {.footer}

---

**kwinkunks.github.io/ai-values**: explore the map and take the questionnaire.

::: {.note}
Analysis with Claude Opus 5.5; reviewed and approved by the author. © 2026 Matt Hall / Equinor, CC BY.
:::
:::

:::
