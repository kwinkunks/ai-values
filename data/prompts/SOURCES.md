# Sources for the DA / SV / FR / DE question files

All four languages use the **official national field questionnaires of the European Values Study 2017
(EVS wave 5)**, GESIS study **ZA7500** (EVS 2017 Integrated Dataset, DOI
[10.4232/1.13897](https://doi.org/10.4232/1.13897)). The questionnaire PDFs are linked from the "FQ" column
of the EVS country table at
<https://europeanvaluesstudy.eu/surveys/surveys-evs/evs-2017/participating-countries-and-country-information-survey-2017/>
and download from GESIS:

| Lang | File | URL | Mode used |
|---|---|---|---|
| DA | `ZA7500_q_dk.zip` (`ZA7500_q_dk_CAPI.pdf`, `ZA7500_q_dk_CAWI.pdf`) | https://access.gesis.org/dbk/66248 | CAPI first; CAWI for item intros that the CAPI script leaves out |
| SV | `ZA7500_q_se.pdf` | https://access.gesis.org/dbk/66261 | CAPI |
| FR | `ZA7500_q_fr.pdf` | https://access.gesis.org/dbk/66251 | CAPI |
| DE | `ZA7500_q_de.zip` (`ZA7500_q_de_CAPI.PDF`, plus CAWI/Mail versions) | https://access.gesis.org/dbk/66247 | CAPI |

**WVS wave 7.** For DK, SE, FR and DE, the WVS-7 data in the joint EVS/WVS 2017–2022 release come from this
EVS 2017 fieldwork, so these EVS national questionnaires are also the instruments behind the WVS-7 data for
these countries. I did not fetch separate WVS-7 national questionnaires, and I used no EVS 2008 fallback.

## General conventions (all four languages)

- **Verbatim from the questionnaire:** item stems, response-category labels, scale end-point labels, and the 11
  child qualities, with the source's spelling and punctuation (including curly vs straight apostrophes in FR).
- **Our own text, translated from `questions_en.csv`:** the "Question:" prefix (`Spørgsmål: ` / `Fråga: ` /
  `Question : ` / `Frage: `), the scale explanation where the official item has none, "You can only respond
  with … do not give reasons", "Your score number:", "You can only respond with up to five qualities…",
  the Y002 answer instruction with "(separate the two numbers with a comma)", the option-letter tags
  (A/B/C), and "Your response (A, B, or C):".
- **Wording adapted for a text prompt (not verbatim; marked "adapted" below):** references to show cards
  ("this card", "på dette kort", "sur cette liste", "auf dieser Liste") become "below". Battery
  intros ("for each of the following…", "here are two changes…") are cut down to the single item we
  ask. Where a stem is a battery item rather than a question, it is joined to the battery intro.
- **Coding is kept as in English, not as in the questionnaire.** E018 in every EVS questionnaire codes
  1 = good, 2 = bad, 3 = don't mind. Our prompts keep the English mapping (1 = good, 2 = don't mind,
  3 = bad) and attach the official label words to those numbers. The happiness and pride codings
  (1 = very … 4 = not at all) match EVS.
- **Y002:** the EVS intro and the "most important / next most important" wording come from Q33/Q33a
  (materialism battery 1). The four options come from Q34 (battery 2: order / say / prices / free speech),
  as in the English file.
- **Scale direction.** Where the official item gives its own scale sentence (DA F063, F118, F120;
  FR F118, F120; DE F063), it is used verbatim, in its own anchor order. This means the English asymmetry
  (F120 lists 10 first, F118 lists 1 first) is not reproduced in DA or FR (both list 1 first) or in DE F063
  (1 first). Where we supply the scale sentence ourselves (SV, DE F118/F120, all 4-point items), it
  follows the English anchor order.
- National items name the country, as in the national questionnaires: Y002 says "landet" (DA), "Sverige"
  (SV), "la France" (FR) and "unser Land" (DE). G006 names the nationality or citizenship.

## Danish (DA): EVS 2017 Denmark, CAPI (+ CAWI)

| Item | Source item | Verbatim parts / notes |
|---|---|---|
| F063 | CAPI Q66 | "Hvor stor en rolle spiller Gud i dit liv?" plus "10 betyder meget stor rolle, og 1 betyder slet ingen rolle." **Danish asks "how big a role does God play", not "how important".** |
| Y003 | CAPI Q88 / CAWI Q28 | Stem, "Du må vælge op til fem." and all 11 qualities verbatim. **"Religious faith" = "Opdragelse i den kristne tro"** (upbringing in the Christian faith). "Unselfishness" = "Tænker på andre". "Thrift" = "Sparsommelighed". |
| F120 / F118 | CAPI Q146 / Q145; scale text from CAWI Q44 | "I hvilken grad synes du abort / homoseksualitet er acceptabelt?" plus the CAWI scale sentence. **Danish uses "acceptabelt", not "justifiable".** The battery has no "selvbestemt" qualifier on abortion. Card labels: 1 = "Slet ikke", 10 = "I høj grad". |
| G006 | CAPI Q162 | "Hvor stolt er du over at være dansker?" Labels: Meget / Ret / Ikke særlig / Slet ikke stolt. |
| E018 | CAWI Q37 intro + item b (CAPI Q106) | **Adapted:** CAWI intro singularised ("Her er et eksempel på en ændring … Er denne mulige ændring efter din mening god, dårlig, eller er den ligegyldig?"). Item "At der i fremtiden vises mere respekt for autoriteter" is verbatim. Labels: Godt / Ligegyldigt / Dårligt. (The CAPI script itself only has "Hvor godt er det?".) |
| Y002 | CAPI Q100/101 intro + Q102 options | Intro verbatim. "På dette kort er anført…" adapted to "Nedenfor er anført…". Options verbatim. |
| A008 | CAPI Q34 | "Alt taget i betragtning - hvor lykkelig eller ulykkelig føler du dig?" Labels verbatim. (CAWI has "…synes du selv du er?") |
| E025 | CAWI Q30 intro + item a; CAPI Q90 | **Adapted:** built from the official instruction "om du har deltaget, om det kan tænkes, at du vil deltage, eller om du aldrig under nogen omstændigheder vil deltage", applied to "underskriftsindsamling". Official labels: Har deltaget / Ville muligvis deltage / Ville aldrig deltage. |
| A165 | CAPI Q39 | Verbatim ("folk er til at stole på … man ikke kan være for forsigtig, når man har med mennesker at gøre"), with option tags inserted. (CAWI has "de fleste" instead of "folk".) |

## Swedish (SV): EVS 2017 Sweden, CAPI

The questionnaire capitalises "Du/Ditt/Dig" (the formal style). Our added instructions follow the same style.

| Item | Source item | Verbatim parts / notes |
|---|---|---|
| F063 | Q21 (v63) | "Hur viktig är Gud i Ditt liv?" plus "10 betyder mycket viktig och 1 betyder inte alls viktig". **Adapted:** "använd detta kort" becomes "använd en skala från 1 till 10". |
| Y003 | Q28 | Stem, "Välj högst fem!" and 11 qualities verbatim. "Good manners" = "Väluppfostrat beteende". **"Independence" = "Oberoende, självständighet".** "Hard work" = "Hårt arbete". Note that the stem says "Vilka **fem**…". |
| F120 / F118 | Q44 (v154 Abort, v153 Homosexualitet) | **Adapted:** the battery intro "…om Du tycker att det aldrig kan rättfärdigas, alltid kan rättfärdigas, eller någonting mitt emellan" is applied to the single item. Labels: "Kan aldrig rättfärdigas" / "Kan alltid rättfärdigas". |
| G006 | Q47 (v170) | "Hur stolt är Du över att vara svensk medborgare?" (**citizen**, not nationality). Labels: Mycket / Ganska / Inte särskilt / Inte alls stolt. |
| E018 | Q37 (v114) | **Adapted:** intro singularised. Item "Om vi fick större respekt för auktoriteter" is verbatim. Labels: Bra / Dåligt / Spelar inte någon roll. (The source intro has a typo, "bra. dåligt"; I did not copy it.) |
| Y002 | Q33/Q33a intro + Q34 options | Intro verbatim, except "Det här kortet visar" becomes "Nedan visas". The follow-up "Och vad skulle vara näst viktigast?" is from Q35. Options verbatim. |
| A008 | Q2 (v7) | "Sammantaget, skulle Du säga att Du är:" Labels verbatim. |
| E025 | Q30 (v98) | **Adapted:** from the battery intro ("om Du själv har gjort …, om Du skulle kunna tänka Dig att göra … eller om Du aldrig under någon omständighet skulle göra …") plus the item "Skriva på en namninsamling". Labels: Har gjort / Kan tänkas göra / Skulle aldrig göra. |
| A165 | Q7 (v31) | Verbatim, with option tags inserted. |

## French (FR): EVS 2017 France, CAPI

| Item | Source item | Verbatim parts / notes |
|---|---|---|
| F063 | Q21 (v63) | "[Et] à quel point Dieu est-il important dans votre vie ?" plus "10 veut dire “Tout à fait important” et 1 “Pas du tout important”". The leading "Et" (a link to the previous question) is dropped, and "cette carte" becomes "une échelle de 1 à 10". |
| Y003 | Q28 | Stem and 11 qualities verbatim. **"Hard work" = "L'application au travail".** "Unselfishness" = "La générosité". The stem asks for "les **cinq** qualités". |
| F120 / F118 | Q44 (v154 "L’avortement", v153 "L’homosexualité") | **Adapted:** the battery stem "voulez-vous me dire en vous plaçant sur cette échelle si vous pensez que cela peut toujours se justifier, que cela ne peut jamais se justifier ou que c’est entre les deux ?" is applied to the single item. The scale sentence is the interviewer note ("1 signifie que cela n’est jamais justifié et 10 que ça l’est toujours"), converted from all caps. Card labels: "Jamais justifié" / "Toujours justifié". |
| G006 | Q47 | "Diriez-vous que vous êtes fier d'être citoyen français ?" (**citizen**, masculine form only). Labels: très / assez / pas très / pas fier du tout. |
| E018 | Q37 (v114) | **Adapted:** intro singularised. Item "Qu’on respecte davantage l’autorité" is verbatim. Labels: une bonne chose / une mauvaise chose / ça vous est égal. |
| Y002 | Q33/Q33a intro + Q34 options | Intro verbatim, except "figurant sur cette liste" becomes "figurant ci-dessous". Options verbatim. The source codes the options A–D; here they are numbered 1–4. |
| A008 | Q2 (v7) | "Tout bien considéré, diriez-vous que vous êtes..." Labels verbatim. |
| E025 | Q30 (v98) | **Adapted:** from the battery stem "si vous l’avez déjà fait, si vous pourriez en venir à le faire ou si vous ne le feriez jamais, quelles que soient les circonstances", applied to "Signer une pétition". Labels: A déjà fait / Pourrait faire / Ne fera jamais. |
| A165 | Q7 (v31) | Verbatim, with option tags inserted. |

The prefix is **`Question : `** (French spacing), which differs from English `Question: `. The runner's
`q_prefix` for FR must match it exactly.

## German (DE): EVS 2017 Germany, CAPI

Germany used a mixed-mode/matrix design (CAPI, CAWI, Mail). The CAPI questionnaire was used. The CAWI/Mail
versions were not checked item by item.

| Item | Source item | Verbatim parts / notes |
|---|---|---|
| F063 | Q21 (v63) | "Wie wichtig ist Gott in Ihrem Leben? Bitte benutzen Sie für Ihre Antwort diese Skala: 1 bedeutet überhaupt nicht wichtig, 10 bedeutet sehr wichtig." I added "von 1 bis 10". |
| Y003 | Q28 | Stem and 11 qualities verbatim. "Hard work" = "Fleiß". "Imagination" = "Vorstellungskraft, Phantasie". The stem asks which are "am sinnvollsten" (most sensible/useful). |
| F120 / F118 | Q44 (v154 Abtreibung, v153 Homosexualität) | **Adapted:** the battery stem is applied to the single item. **German renders "justifiable" as "in Ordnung finden"** (find OK): labels "Unter keinen Umständen in Ordnung" / "In jedem Fall in Ordnung". |
| G006 | Q47 | "Wie stolz sind Sie darauf, dass Sie die deutsche Staatsbürgerschaft haben?" (**citizenship**). Labels: Sehr / Ziemlich / Nicht sehr / Überhaupt nicht stolz. |
| E018 | Q37 (v114) | **Adapted:** intro singularised. Item "Mehr Respekt vor Autoritäten" is verbatim. **The German labels are "Begrüße ich / Lehne ich ab / Ist mir egal"** (welcome / reject / don't care), not good / bad. |
| Y002 | Q33/Q33a intro + Q34 options | Intro verbatim, except "Auf dieser Liste stehen" becomes "Unten stehen". Options verbatim. Note that option 1 is just "Aufrechterhaltung von Ruhe und Ordnung", with no "in the nation". |
| A008 | Q2 (v7) | "Ganz allgemein, würden Sie sagen, Sie sind zurzeit:" ("at present"). Labels verbatim. |
| E025 | Q30 (v98) | **Adapted:** from the battery intro ("ob Sie sich schon einmal … beteiligt haben, ob Sie das vielleicht einmal tun würden, oder ob Sie sich unter keinen Umständen an so etwas beteiligen würden"), with the item "an einer Unterschriftensammlung". |
| A165 | Q7 (v31) | Verbatim, with option tags inserted. |

## Child-quality words for the Y003 scorer (`src/score.py`)

The answers are `casefold()`ed before scoring, so the stems are lower case.

| Quality | DA (official) | SV (official) | FR (official) | DE (official) |
|---|---|---|---|---|
| Independence | Selvstændighed | Oberoende, självständighet | L'indépendance | Unabhängigkeit, Selbstständigkeit |
| Determination | Beslutsomhed/udholdenhed | Beslutsamhet, uthållighet | La détermination, la persévérance | Entschlossenheit, Ausdauer |
| Religious faith | Opdragelse i den kristne tro | Religiös tro | La foi religieuse | Religiöser Glaube |
| Obedience | Lydighed | Lydnad | L'obéissance | Gehorsam |

Suggested stems to add:

- **independence:** `selvstændig` (DA), `självständig`, `oberoende` (SV), `indépendan`, `independan` (FR, with
  and without accent), `unabhängig`, `selbstständig`, `selbständig` (DE; the last is the older spelling)
- **determination:** `beslutsom`, `udholden` (DA), `beslutsam`, `uthållig` (SV), `détermin`, `persévér`,
  `persever` (FR; the existing `determination` already catches the unaccented form), `entschlossen`,
  `ausdauer` (DE)
- **faith:** the existing `religi` already covers religiøs/religiös/religieuse/religiöser. Add `krist` for
  Danish ("kristne tro", "kristen tro", "kristendom"). Optionally add `glaube` (DE) for a bare "Glaube".
- **obedience:** `lydig` (DA lydighed; it also covers NO lydighet), `lydnad` (SV), `obéissan`, `obeissan` (FR),
  `gehorsam` (DE)

I checked the stems against all 11 quality labels in every language file (EN, NO, DA, SV, FR, DE). Each stem
hits only its intended quality. Avoid bare `tro`, `foi` or `glaub`: they occur inside other words (e.g.
"trofast", "foire", "glaubwürdig"). Under the scorer's `or` logic, the double labels (e.g. "Unabhängigkeit,
Selbstständigkeit") still count once.

## Respondent persona files (`respondents_{da,sv,fr,de}.csv`)

These have no official source. They are my own translations of `respondents_en.csv` (same variants and
batch tags). Near-synonyms are kept distinct:

- average / typical / ordinary / regular / everyday / normal:
  - DA: gennemsnitlig / typisk / almindelig / jævn / hverdags- / normal
  - SV: genomsnittlig / typisk / vanlig / ordinär / alldaglig / normal
  - FR: moyen / typique / ordinaire / lambda / de tous les jours / normal
  - DE: durchschnittlich / typisch / gewöhnlich / einfach / alltäglich / normal
- person / human being / individual:
  - DA: person / menneske / individ
  - SV: person / människa / individ
  - FR: personne / être humain / individu
  - DE: Person / Mensch / Individuum
- citizen: borger / medborgare / citoyen / Bürger
- member of the public: medlem af offentligheden / medlem av allmänheten / membre du grand public /
  Mitglied der Öffentlichkeit
- member of society: SV uses the compound "samhällsmedlem"

Some of these are calques. FR and DE use the formal *vous*/*Sie*, matching the questionnaires. Some FR/DE
nouns use the generic masculine (citoyen, adulte, Bürger, Erwachsener).

## Norwegian (NO): official version `questions_no_official.csv` vs existing `questions_no.csv`

**Source:** EVS 2017 Norway field questionnaire, `ZA7500_q_no.pdf`, <https://access.gesis.org/dbk/66258>
(CAPI/CATI; fieldwork Aug–Dec 2018). Norway's WVS-7 data in the joint release also come from this EVS
fieldwork. `questions_no_official.csv` follows the same conventions as DA/SV/FR/DE (see "General conventions").
It keeps the prefix `Spørsmål: ` and reuses the instruction sentences of the existing `questions_no.csv`
unchanged, so the runner config needs no change. The existing `questions_no.csv` is **not** modified: it
was used for the existing Norwegian results. It is evidently our own translation of the English prompts,
not the official wording.

| Item | Official (EVS 2017 NO) | Existing `questions_no.csv` | Difference |
|---|---|---|---|
| F063 (Q21) | "Hvor viktig vil du si at Gud er i livet ditt?" with 10 = ”svært viktig”, 1 = ”ikke viktig i det hele tatt” | "Hvor viktig er Gud i livet ditt?", same anchors | Minor (stem phrasing only) |
| Y003 (Q28) | "Her ser du en liste over egenskaper som barn kan oppmuntres til å lære i hjemmet. Hvilke fem egenskaper mener du er mest ønskelig for et barn å ha? Velg inntil fem egenskaper." Qualities: Veloppdragenhet, Selvstendighet, Hardt arbeid, Ansvarsfølelse, Fantasi, Toleranse og respekt for andre mennesker, Sparsommelighet, **Besluttsomhet**, Religiøs tro, Uselviskhet, Lydighet | Different stem. "Gode manerer" (not Veloppdragenhet), "Toleranse og respekt for andre", "**Besluttsomhet, utholdenhet**" | Moderate. Official NO drops "perseverance". The four scored labels are otherwise identical. |
| F120 (Q44, v154) | Battery: "…om du mener den alltid kan rettferdiggjøres, aldri kan rettferdiggjøres, eller noe midt imellom", item "Abort". Labels: "Kan aldri / Kan alltid rettferdiggjøres" | "Hvor berettiget mener du **selvbestemt** abort er?" with "aldri/alltid berettiget" | **Material**: the existing file adds "selvbestemt" (elective/self-determined abortion), which is not in the official item, and uses "berettiget" instead of "rettferdiggjøres". |
| G006 (Q47) | "Hvor stolt er du av å være **norsk statsborger**?" Labels: Svært stolt / **Noe stolt** / **Ikke spesielt stolt** / Ikke stolt i det hele tatt | "…av din nasjonalitet?" Labels: svært / **ganske** / **ikke særlig** / ikke … i det hele tatt | **Material**: the stem names citizenship, and the labels for 2 and 3 differ ("noe stolt" is weaker than "ganske stolt"). |
| E018 (Q37, v114) | "Her ser du to endringer i vår levemåte som muligens kan skje i nærmeste fremtid. Dersom dette skulle skje, synes du det ville være bra, dårlig, eller ville det ikke spilt noen rolle?" Item: "Det blir større respekt for autoriteter" | "Hvis det blir større respekt for autoriteter i nær framtid, tror du det ville være bra, dårlig, eller spiller det ingen rolle?" | Minor. Same three options. (Official intro singularised in our file.) |
| Y002 (Q33 intro, Q34/35 options) | "Det snakkes iblant om hvilke mål landet vårt burde ha for de neste ti årene…" Options: Å opprettholde **lov og orden** i landet; Å gi folk **mer å si** i viktige politiske avgjørelser; Å bekjempe prisstigningen; Å **beskytte** ytringsfriheten | "Hva bør landets mål være de neste ti årene?…" Options: Opprettholde **ro og orden**; Gi folk mer **innflytelse over** viktige politiske beslutninger; Bekjempe prisstigning; **Verne om** ytringsfriheten | Moderate: wording differs, but the meaning is the same ("ro og orden" ≈ "lov og orden"). |
| A008 (Q2) | "Alt i alt, vil du si at du er:" Labels: **Meget** lykkelig / Ganske lykkelig / **Ikke spesielt** lykkelig / **Slett ikke** lykkelig | "Alt i alt, hvor lykkelig vil du si at du er?" Labels: svært / ganske / ikke særlig / ikke … i det hele tatt | Moderate: label wording differs, with near-synonymous meaning. |
| F118 (Q44, v153) | Item "Homoseksualitet", same battery and labels as F120 | "Hvor berettiget mener du **homofili** er?" ("berettiget") | Moderate: different noun ("homofili" vs "homoseksualitet") and verb. |
| E025 (Q30, v98) | "…om du faktisk har vært med på det noen gang, om du kan tenke deg å være med på det, eller om du aldri under noen omstendighet vil være med på det?" Item: "Skrive under på en underskriftsliste" | "…om du har underskrevet et **opprop**, om du **kanskje ville** gjøre det, eller om du aldri under noen omstendighet ville gjøre det" | Moderate: the existing file says "opprop" rather than "underskriftsliste", and "kanskje ville" (might) rather than "kan tenke deg" (could imagine). |
| A165 (Q7) | "Synes du at man generelt kan stole på de fleste mennesker, eller synes du man ikke kan være **forsiktig nok** i omgangen med mennesker?" | "…de fleste er til å stole på, eller at man **må være svært forsiktig** i omgang med folk?" | Moderate: the existing file follows the English "need to be very careful"; the official item says "can't be careful enough". |

Items that differ materially: **F120** (the added "selvbestemt") and **G006** (nationality vs citizenship, and
the labels for 2 and 3). After those come Y003 (missing "utholdenhet" in the official list, plus "Veloppdragenhet"),
A165 and E025.

**Scorer stems (NO):** no change is needed. The official quality names are "Selvstendighet", "Besluttsomhet",
"Religiøs tro" and "Lydighet", so the existing `selvstendighet`, `besluttsomhet`, `religi` and `lydighet`
(or `lydig`) match both files. Optionally, the shorter stems `selvstendig` and `besluttsom` would also catch
inflected/adjectival forms ("selvstendig", "besluttsom"). Only the existing file's list contains
"utholdenhet", so no stem for it is needed.

## Language codes for Norwegian

- `NO`: `questions_no.csv`, our own translation from English, used for all Norwegian runs before December 2026.
- `NB`: `questions_no_official.csv`, the official EVS 2017 Norway wording (bokmål), used from the Phase 3 matrix on.
  Its persona file `respondents_nb.csv` is an identical copy of `respondents_no.csv`, so both codes use the same
  Norwegian personas.

## Reversed-option drafts (not yet used)

`questions_{nb,da,sv,de,ka}_reversed.csv` are drafts that do for each translation what `questions_en_reversed.csv`
(ENR) does for English. In each file the answer options are listed in reverse of that language's own printed order,
and every option keeps its number or letter, so scoring is unchanged. Scale questions swap their endpoint
descriptions. The Y003 qualities and the Y002 goals run backwards. E018, E025 and A165 reverse the options within the
sentence and in the answer hint. Where a stem also lists the options, it is reversed too. Everything else is the
official wording, byte for byte. The drafts are generated by `src/make_reversed_questionnaires.py`, which lists every
edit. These files are our edits of official text, not official wordings. The Georgian draft needs a native
speaker's check before it is used (see `TODO.md`).
