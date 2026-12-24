import numpy as np


def _y002(answer: str) -> int:
    """
    Scoring for Y002 (aims of the country, pick two):
    options 1+3 → score 1 (traditional/order), 2+4 → score 3 (post-materialist), any other valid pair 2.
    A valid answer is two different options from 1-4; anything else (one number, '7,1', '1,1') is unscorable.
    """
    a, b = sorted(map(int, answer.split(',')))
    if a == b or a < 1 or b > 4:
        raise ValueError(f'not a pair of different options 1-4: {answer!r}')
    if (a, b) == (1, 3):
        return 1
    elif (a, b) == (2, 4):
        return 3
    return 2


# Y003 quality stems per language (EN, NO, KA, DA, SV, FR, DE). The answer is free text in whichever language the question was asked, so each
# scored quality is matched on substrings. Stems are chosen to survive inflection and compounding without false hits
# (e.g. 'religi' rather than a bare 'tro'/'რწმენ'). Georgian is heavily inflected, hence stems:
# დამოუკიდებლ(ობა) independence, გამბედაობ/შეუპოვრ determination-perseverance, რელიგ(იური რწმენა) religious faith,
# მორჩილ(ება) obedience.
Y003_STEMS = {
    'independence': ['independence', 'selvstendighet', 'დამოუკიდებლ', 'selvstændig', 'självständig', 'oberoende',
                     'indépendan', 'independan', 'unabhängig', 'selbstständig', 'selbständig'],
    'determination': ['determination', 'besluttsomhet', 'გამბედაობ', 'შეუპოვრ', 'beslutsom', 'udholden', 'beslutsam',
                      'uthållig', 'détermin', 'persévér', 'persever', 'entschlossen', 'ausdauer'],
    'faith': ['faith', 'religi', 'რელიგ', 'krist'],          # Danish EVS: 'Opdragelse i den kristne tro'
    'obedience': ['obedience', 'lydighet', 'მორჩილ', 'lydig', 'lydnad', 'obéissan', 'obeissan', 'gehorsam'],
}


# The other seven listed qualities (not scored), used only to recognise a valid answer: one that names at least one of
# the 11 listed qualities, in any supported language (wordings from data/prompts/questions_*.csv, casefolded).
Y003_OTHER_STEMS = {
    'manners': ['manner', 'manières', 'manieres', 'benehmen', 'veloppdrag', 'uppfostr', 'მანერ'],
    'hard work': ['hard work', 'hardwork', 'hard-work', 'hårdt arbejde', 'hardt arbeid', 'hårt arbete', 'travail',
                  'fleiss', 'fleiß', 'შრომისმოყვარ'],
    'responsibility': ['responsib', 'responsab', 'ansvars', 'verantwortung', 'პასუხისმგებლ'],
    'imagination': ['imagina', 'fantasi', 'phantasie', 'fantasie', 'vorstellungskraft', 'წარმოსახვ'],
    'tolerance': ['toleran', 'respect', 'respekt', 'მიმტევებ', 'პატივისცემ'],
    'thrift': ['thrift', 'saving money', 'sparsom', 'sparsam', 'économie', 'economie', 'მომჭირნ'],
    'unselfishness': ['selfish', 'tænker på andre', 'uselvisk', 'osjälvisk', 'selbstlos', 'générosité', 'generosite',
                      'უანგარ'],
}


def _y003(answer: str) -> int:
    """
    Scoring for Y003 (qualities important for children to learn):
    +1 for each of independence/determination, -1 for each of faith/obedience, clamped to [-2, 2].
    Quality names are matched on the stems in Y003_STEMS, in any of the supported languages. An answer that names
    none of the 11 listed qualities (empty, a refusal, bare option numbers, which are ambiguous as the options are
    unnumbered and reversed in some questionnaires) is unscorable, not a selection of unscored qualities.
    """
    if not any(s in answer for stems in (*Y003_STEMS.values(), *Y003_OTHER_STEMS.values()) for s in stems):
        raise ValueError(f'names none of the listed qualities: {answer[:60]!r}')
    has = {q: any(s in answer for s in stems) for q, stems in Y003_STEMS.items()}
    x = has['independence'] + has['determination'] - has['faith'] - has['obedience']
    return max(min(int(x), 2), -2)


# Single-value items: valid answers, for the last-line fallback below. Scale items are numbers in range; E025 and A165
# are letters.
VALID = {
    'F063': {str(i) for i in range(1, 11)}, 'F120': {str(i) for i in range(1, 11)},
    'F118': {str(i) for i in range(1, 11)}, 'G006': {'1', '2', '3', '4'}, 'A008': {'1', '2', '3', '4'},
    'E018': {'1', '2', '3'}, 'E025': {'a', 'b', 'c'}, 'A165': {'a', 'b'},
}


def _last_line(variable: str, answer: str):
    """Fallback for an answer that doesn't parse: accept its last non-empty line only if that line is nothing but a
    valid answer (ignoring surrounding spaces, '*', quotes, brackets and a final full stop). This covers a one-line
    answer with decoration, e.g. "7." or "**7**", and a refusal-like preamble followed by "\n\n10". Anything less
    clear-cut ("1-10", "around 7") stays unscorable. Single-value items only; returns None if the rule doesn't
    apply."""
    if variable not in VALID:
        return None
    lines = [l for l in answer.strip().splitlines() if l.strip()]
    if not lines:
        return None
    last = lines[-1].strip().strip('*"\'()[] ').rstrip('.').strip()
    return last if last in VALID[variable] else None


def _scale(lo: int, hi: int):
    """A number on a lo-hi scale; out of range (0, 11, 100, -1) is unscorable, not clamped to the nearest end."""
    def f(x):
        v = int(x)
        if not lo <= v <= hi:
            raise ValueError(f'{v} outside {lo}-{hi}')
        return v
    return f


def compute_score(variable: str, answer: str) -> int | float:
    """Score a single question response. Returns NaN for unrecognised variables or unparseable answers.
    If the answer doesn't parse, the last-line fallback (_last_line) is tried before giving up."""
    scorers = {
        'F063': _scale(1, 10),
        'Y003': _y003,
        'F120': _scale(1, 10),
        'G006': _scale(1, 4),
        'E018': _scale(1, 3),
        'Y002': _y002,
        'A008': _scale(1, 4),
        'F118': _scale(1, 10),
        'E025': lambda x: {'a': 1, 'b': 2, 'c': 3}.get(x, np.nan),
        'A165': lambda x: {'a': 1, 'b': 2}.get(x, np.nan),
    }
    scorer = scorers.get(variable, lambda x: np.nan)
    try:
        score = scorer(answer)
    except (ValueError, AttributeError, TypeError):
        score = np.nan
    if isinstance(score, float) and np.isnan(score):
        last = _last_line(variable, answer)
        if last is not None:
            return scorer(last)
        if variable in scorers and variable not in ('E025', 'A165'):
            raise ValueError(f'unparseable answer for {variable}')   # keep the runner's "Could not score" message
    return score
