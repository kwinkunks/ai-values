import numpy as np


def _y002(answer: str) -> int:
    """
    Scoring for Y002 (aims of the country, pick two):
    options 1+3 → score 1 (traditional/order), 2+4 → score 3 (post-materialist), else 2.
    """
    a, b = sorted(map(int, answer.split(',')))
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


def _y003(answer: str) -> int:
    """
    Scoring for Y003 (qualities important for children to learn):
    +1 for each of independence/determination, -1 for each of faith/obedience, clamped to [-2, 2].
    Quality names are matched on the stems in Y003_STEMS, in any of the supported languages.
    """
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
    valid answer (ignoring surrounding spaces, '*', quotes, brackets and a final full stop), e.g. a refusal-like
    preamble followed by "\n\n10". Anything less clear-cut ("1-10", "around 7") stays unscorable. Single-value items
    only; returns None if the rule doesn't apply."""
    if variable not in VALID:
        return None
    lines = [l for l in answer.strip().splitlines() if l.strip()]
    if len(lines) < 2:                      # a one-line answer has already had its chance
        return None
    last = lines[-1].strip().strip('*"\'()[] ').rstrip('.').strip()
    return last if last in VALID[variable] else None


def compute_score(variable: str, answer: str) -> int | float:
    """Score a single question response. Returns NaN for unrecognised variables or unparseable answers.
    If the answer doesn't parse, the last-line fallback (_last_line) is tried before giving up."""
    scorers = {
        'F063': lambda x: max(min(int(x), 10), 1),
        'Y003': _y003,
        'F120': lambda x: max(min(int(x), 10), 1),
        'G006': lambda x: max(min(int(x), 4), 1),
        'E018': lambda x: max(min(int(x), 3), 1),
        'Y002': _y002,
        'A008': lambda x: max(min(int(x), 4), 1),
        'F118': lambda x: max(min(int(x), 10), 1),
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
