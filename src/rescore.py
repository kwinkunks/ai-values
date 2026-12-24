"""Rescore out/responses.csv from the saved transcripts with the current scorer (src/score.py).

    uv run python src/rescore.py            # dry run: report what would change
    uv run python src/rescore.py --write    # change the cells, and log every change to out/rescore_log.csv

For every interview with a transcript (out/transcripts/<experiment_id>.jsonl), each question's final answer (the last
reply to it, after any re-asks) is scored again. A cell is changed only where the new score differs, and only after
checking that responses.csv still holds the score the transcript recorded. Every other line of responses.csv is left
byte for byte as it was. Interviews run before transcripts were kept can't be rescored and are left unchanged.

Written for the December 2026 scoring fix: out-of-range numbers, invalid Y002 pairs and Y003 answers that name none
of the listed qualities (empty, refusals, bare option numbers) become missing instead of being given a score.
"""
import argparse
import csv
import io
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'src'))
from score import compute_score   # noqa: E402

RESPONSES = ROOT / 'out' / 'responses.csv'
TRANSCRIPTS = ROOT / 'out' / 'transcripts'
LOG = ROOT / 'out' / 'rescore_log.csv'


def final_answers(rec: dict) -> dict | None:
    """Each question's final answer. Zero-shot: one turn per question. Conversation: consecutive identical user
    prompts are re-asks of one question; its answer is the last reply. None if the prompts don't line up with the
    recorded order."""
    if rec.get('zero_shot'):
        return {t['variable']: t['answer'] for t in rec['messages']}
    runs, last = [], None
    for m in rec['messages']:
        if m['role'] == 'user':
            if m['content'] != last:
                runs.append(None)
            last = m['content']
        elif m['role'] == 'assistant' and runs:
            runs[-1] = m['content']
    return dict(zip(rec['order'], runs)) if len(runs) == len(rec['order']) else None


def score(variable: str, answer: str | None) -> float:
    if answer is None:
        return math.nan
    try:
        return float(compute_score(variable, answer.casefold()))
    except (ValueError, AttributeError, TypeError):
        return math.nan


def same(a, b) -> bool:
    a = math.nan if a is None or a == '' else float(a)
    b = math.nan if b is None or b == '' else float(b)
    return (math.isnan(a) and math.isnan(b)) or a == b


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--write', action='store_true')
    args = ap.parse_args()

    text = RESPONSES.read_text(encoding='utf-8')
    lines = text.splitlines(keepends=True)
    header = next(csv.reader([lines[0]]))
    col = {c: i for i, c in enumerate(header)}
    rows = {}
    for k, line in enumerate(lines[1:], start=1):
        f = next(csv.reader([line]))
        rows[(f[col['experiment_id']], f[col['system']], f[col['run_at']])] = k

    changes, unaligned, unmatched, stale = [], 0, 0, 0
    for path in sorted(TRANSCRIPTS.glob('*.jsonl')):
        for raw in path.open(encoding='utf-8'):
            rec = json.loads(raw)
            A = final_answers(rec)
            if A is None:
                unaligned += 1
                continue
            key = (str(rec['experiment_id']), rec['system'], rec.get('run_at') or '')
            k = rows.get(key)
            if k is None:
                unmatched += 1
                continue
            f = next(csv.reader([lines[k]]))
            for v, answer in A.items():
                old = rec['scores'].get(v)
                if not same(f[col[v]], old):
                    stale += 1          # responses.csv no longer holds what the transcript recorded: leave it
                    continue
                new = score(v, answer)
                if not same(new, old):
                    changes.append({'line': k, 'experiment_id': rec['experiment_id'], 'model': rec['model'],
                                    'system': rec['system'], 'run_at': rec.get('run_at') or '', 'variable': v,
                                    'answer': (answer or '').strip()[:200], 'old': old,
                                    'new': '' if math.isnan(new) else new})

    print(f'{len(changes)} cells change; {unaligned} transcripts unaligned, {unmatched} without a responses.csv row, '
          f'{stale} cells where responses.csv differs from the transcript (left alone)')
    kinds = {}
    for c in changes:
        kinds[(c['variable'], 'missing' if c['new'] == '' else 'other')] = kinds.get(
            (c['variable'], 'missing' if c['new'] == '' else 'other'), 0) + 1
    for k, n in sorted(kinds.items()):
        print(f'  {k[0]} -> {k[1]}: {n}')
    if not args.write:
        return

    by_line = {}
    for c in changes:
        by_line.setdefault(c['line'], []).append(c)
    for k, cs in by_line.items():
        f = next(csv.reader([lines[k]]))
        for c in cs:
            f[col[c['variable']]] = '' if c['new'] == '' else repr(float(c['new']))
        buf = io.StringIO()
        csv.writer(buf, lineterminator=lines[k][len(lines[k].rstrip('\r\n')):] or '\n').writerow(f)
        lines[k] = buf.getvalue()
    RESPONSES.write_text(''.join(lines), encoding='utf-8')
    with LOG.open('w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=['experiment_id', 'model', 'run_at', 'system', 'variable', 'old', 'new',
                                           'answer'], extrasaction='ignore')
        w.writeheader()
        w.writerows(changes)
    print(f'wrote {RESPONSES} ({len(by_line)} lines changed) and {LOG}')


if __name__ == '__main__':
    main()
