::: {.col .left}

::: {.titleblock}
[Human values in language models · part 2]{.kicker}

# Where a model lands depends on how you ask

[Matt Hall · Equinor · December 2026]{.byline}
:::

We place LLMs on the **Inglehart–Welzel cultural map** by asking them 10 survey questions as "an average person". But would a model land in the same place if we asked differently?

::: {.box}
## The research question

**How much of a model's map position belongs to the model, and how much to the way the questions were asked?**
:::

## What we varied

Each interview gives one point on the map. We varied how we asked (the *facets*):

::: {.facetlist}
- **Persona wording**: "an average person", "a world citizen"…
- **Question order**: 10 balanced orders, each question first once
- **Answer-option order**: options listed in reverse, codes kept
- **Question language**: 7 languages, official survey wordings
- **Gendered persona**: "a person", "a man", "a woman"
- **Mode**: one conversation, or each question asked separately
- **Repeat runs**: a whole batch of interviews again
:::

## How we measured it

**Generalizability theory** (Cronbach et al. 1972; Brennan 2001) splits the variation in positions into one part per facet. We fitted Bayesian crossed random-effects models to about **9,200 interviews**: ca. 100 models in English, 25 models × 7 languages (each persona paired with one order), and fully crossed designs for 6 models, which separate persona from order. Each facet has a part that **moves all models alike** and a part that **moves each model its own way**. Effects are in **map units**, per axis.

## Why we need to be careful

- It's not clear what we are measuring.
- Crossed designs used only 6 models.
- These are stated answers, not behaviour.

:::

::: {.col .main}

### Language & wording move models as much as the models differ from each other

![How far each facet moves a model's position (SD across the facet's levels; for two levels, that's half the range). Filled: the shift all models share. Open: how differently each model reacts. Grey diamond: the residual, unexplained variation from one interview to the next. Shaded: the spread of countries. Language: 25 models; persona wording and question order, separated: the fully crossed designs (6 models).](../figures/gs_facets.svg){.fig}

### Shared shifts move the whole cloud; model-specific ones scramble the ranking

![Each facet's effect from a common origin, on one scale (shaded: 1 SD of countries). Filled: shared by all models; open: per model. Language and persona wording move most models in a shared direction, with model-specific differences on top; question order, option order and zero-shot asking move each model its own way.](../figures/gs_shifts.svg){.fig .shifts}

### As "a man", models move toward survival; real men and women barely differ

![Positions with "a man" and "a woman" in the persona, relative to "a person" (6 models, 3 wordings, 10 balanced orders each). Bottom row: real women − men within a country (mean of 112 countries; ticks: each country). On the x-axis the average models' gap is about eight times the real one, and reversed.](../figures/gs_gender.svg){.fig .shifts}

:::

::: {.col .right}

::: {.box .big}
Models **do differ**: averaged over 7 languages and 10 persona–order prompts, 69% of pairs can be told apart. But **many factors** can move a model's position.
:::

## Two kinds of facet

- [Shared shifters]{.shared}, language and persona wording, move every model together. They change **where models sit among countries**.
- [Model-specific facets]{.specific}, question order and answer-option order, move each model its own way. They change **how models compare to each other**.

## One fixed question order caps reliability

![Reliability of comparing 6 models in English, by number of orders, with 1 or 10 personas each. With one order, more personas help but cannot remove each model's own order effect.](../figures/gs_reliability.svg){.fig}

## What we recommend

- Vary question order and option order.
- Use several persona wordings, not only "average".
- Report positions per language; don't average.
- Spend calls on new wordings and orders, not on repeating the same prompt.

::: {.refs}
## References

Brennan RL (2001) *Generalizability Theory*. Springer

Cronbach LJ et al. (1972) *The Dependability of Behavioral Measurements*. Wiley

Inglehart R, Welzel C (2005) *Modernization, Cultural Change, and Democracy*. CUP

Röttger P et al. (2024) Political compass or spinning arrow? *ACL 2024*

Williams EJ (1949) Experimental designs balanced for the estimation of residual effects of treatments. *Aust J Sci Res A* 2
:::

::: {.footer}

---

**kwinkunks.github.io/ai-values**

::: {.note}
Analysis with Claude Opus 5.5; reviewed and approved by the author. © 2026 Matt Hall / Equinor, CC BY.
:::
:::

:::
