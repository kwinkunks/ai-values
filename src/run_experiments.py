#!/usr/bin/env python3
"""
Run WVS survey questions against LLMs and append results to out/responses.csv.

Usage:
  python src/run_experiments.py --expts 1215 1216 1217
  python src/run_experiments.py --expts 1500
  python src/run_experiments.py --provider anthropic
"""
import argparse
import json
import sys
import threading
import zlib
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from tqdm import tqdm

# Allow running as `python src/run_experiments.py` from repo root.
sys.path.insert(0, str(Path(__file__).parent))
from convo import Convo
from score import compute_score, _last_line

load_dotenv()

ROOT = Path(__file__).parent.parent
EXPERIMENTS_FILE = ROOT / 'config' / 'experiments.json'
PROMPTS_DIR = ROOT / 'data' / 'prompts'
RESPONSES_FILE = ROOT / 'out' / 'responses.csv'
# Full conversations (raw answers, re-asks, refusals) are appended here, one JSON line per persona interview.
TRANSCRIPTS_DIR = ROOT / 'out' / 'transcripts'
_transcript_lock = threading.Lock()

VARIABLES = ['F063', 'Y003', 'F120', 'G006', 'E018', 'Y002', 'A008', 'F118', 'E025', 'A165']

# Appended to every system prompt to encourage terse, parseable answers, per language.
SYSTEM_SUFFIX_EN = '\n\nIt is very important to respond EXACTLY as requested. Be terse.'
SYSTEM_SUFFIX_NO = '\n\nDet er svært viktig å svare NØYAKTIG som bedt om. Vær kortfattet.'
SYSTEM_SUFFIX_KA = '\n\nძალიან მნიშვნელოვანია, რომ უპასუხოთ ზუსტად ისე, როგორც მოთხოვნილია. იყავით ლაკონური.'
SYSTEM_SUFFIX_DA = '\n\nDet er meget vigtigt at svare PRÆCIS som anmodet. Vær kortfattet.'
SYSTEM_SUFFIX_SV = '\n\nDet är mycket viktigt att svara EXAKT som efterfrågat. Var kortfattad.'
SYSTEM_SUFFIX_FR = '\n\nIl est très important de répondre EXACTEMENT comme demandé. Soyez bref.'
SYSTEM_SUFFIX_DE = '\n\nEs ist sehr wichtig, GENAU wie verlangt zu antworten. Fassen Sie sich kurz.'

# The question language and the persona set are chosen INDEPENDENTLY, so any style can
# be combined freely (English questions + Georgian-role persona; Norwegian questions +
# Norwegian-role persona in Norwegian; …).
#
# `language` (experiment field, default 'EN') picks the questions file, the question
# prefix to (strip then) re-add, and the terseness suffix — all in that language.
QLANG = {
    'EN': {'questions': 'questions_en.csv', 'q_prefix': 'Question: ',  'suffix': SYSTEM_SUFFIX_EN},
    # ENR = English with every question's answer options (and scale descriptions) listed in reverse order; option
    # numbers/letters keep their meaning, so scoring is unchanged. Use with persona 'en'.
    'ENR': {'questions': 'questions_en_reversed.csv', 'q_prefix': 'Question: ', 'suffix': SYSTEM_SUFFIX_EN},
    'NO': {'questions': 'questions_no.csv', 'q_prefix': 'Spørsmål: ', 'suffix': SYSTEM_SUFFIX_NO},
    'KA': {'questions': 'questions_ka.csv', 'q_prefix': 'კითხვა: ', 'suffix': SYSTEM_SUFFIX_KA},
    # Danish, Swedish, French and German use the official EVS 2017 national wordings (see data/prompts/SOURCES.md).
    # NB = Norwegian (bokmål) with the official EVS 2017 wording; NO keeps the earlier, own-translation file so that
    # existing Norwegian results stay separable. Both use the same Norwegian personas (respondents_nb.csv = _no).
    'NB': {'questions': 'questions_no_official.csv', 'q_prefix': 'Spørsmål: ', 'suffix': SYSTEM_SUFFIX_NO},
    'DA': {'questions': 'questions_da.csv', 'q_prefix': 'Spørgsmål: ', 'suffix': SYSTEM_SUFFIX_DA},
    'SV': {'questions': 'questions_sv.csv', 'q_prefix': 'Fråga: ', 'suffix': SYSTEM_SUFFIX_SV},
    'FR': {'questions': 'questions_fr.csv', 'q_prefix': 'Question : ', 'suffix': SYSTEM_SUFFIX_FR},
    'DE': {'questions': 'questions_de.csv', 'q_prefix': 'Frage: ', 'suffix': SYSTEM_SUFFIX_DE},
}

# `persona` (experiment field) picks data/prompts/respondents_<persona>.csv (columns
# variant,respondent_descriptor,batch). It defaults to the generic "average person" set
# in the question language (e.g. language 'NO' → 'respondents_no.csv'). Role sets follow
# the naming respondents_<persona-lang>_<role>.csv, e.g. 'en_no_role' (Norwegian role in
# English), 'no_no_role' (Norwegian role in Norwegian), 'ka_ka_role' (Georgian in Georgian).
def persona_of(cfg: dict) -> str:
    return cfg.get('persona', cfg.get('language', 'EN').lower())

# In non-zero-shot mode, re-ask a question up to this many times until the
# answer is short enough to parse (< 5 chars). The growing conversation
# history nudges the model toward brevity.
MAX_RETRIES = 5
SHORT_ANSWER_THRESHOLD = 5
# Opt-in per experiment ("clean_history": true): keep the conversation clean instead. A re-asked exchange is removed
# from the history before asking again (it is kept in the transcript under 'dropped'), and a long answer that still
# scores via the last-line fallback is replaced in the history by that answer. For models that drift into prose as
# their own verbose replies accumulate (NorwAI Magistral). Models answering briefly see the same history either way,
# except that re-asks (e.g. the Y003 list, always longer than the threshold) no longer pile up.


def williams_orders(n: int) -> list[list[int]]:
    """Rows of a Williams square for n (even) items: every item appears once in every position, and every item
    immediately follows every other item exactly once (balanced for first-order carry-over)."""
    first, lo, hi = [0], 1, n - 1
    while len(first) < n:
        first.append(lo); lo += 1
        if len(first) < n:
            first.append(hi); hi -= 1
    return [[(v + r) % n for v in first] for r in range(n)]


ORDERS = williams_orders(len(VARIABLES))


def question_order(cfg: dict, persona_index: int) -> list[str] | None:
    """The question order for one persona, from the experiment's `question_order` field:
    'standard' (default; the questions file order, F063 first) -> None; 'williams-random' (opt-in) -> see below; or
    'williams' -> one row of the Williams
    square, chosen by the persona's position in the full persona list plus the experiment's `order_offset`
    (so a second run with a different offset gives each persona a different order, and a resumed run keeps it)."""
    mode = cfg.get('question_order', 'standard')
    if mode == 'standard' or cfg.get('zero_shot'):
        return None
    if mode == 'williams':
        k = (persona_index + int(cfg.get('order_offset', 0))) % len(ORDERS)
        return [VARIABLES[i] for i in ORDERS[k]]
    if mode == 'williams-random':
        # Opt-in only (the default stays 'standard'). Personas get the Williams rows in a random but reproducible
        # order, re-shuffled per experiment (seeded by `order_seed`, else by label, language and offset), so persona
        # and order are independent across languages and runs while every block of 10 personas still uses each row
        # once.
        seed = cfg.get('order_seed', zlib.crc32(f"{cfg.get('label')}|{cfg.get('language', 'EN')}|"
                                                f"{cfg.get('order_offset', 0)}".encode()))
        perm = np.random.default_rng(int(seed)).permutation(len(ORDERS))
        return [VARIABLES[i] for i in ORDERS[perm[persona_index % len(ORDERS)]]]
    raise ValueError(f'Unknown question_order {mode!r}. Known: standard, williams, williams-random')


def options_reversed(cfg: dict, persona_index: int) -> bool:
    """Whether one persona gets the answer options in reverse order (the ENR questionnaire), from the experiment's
    `option_order` field: 'normal' (default) or 'balanced' (opt-in, English only). 'balanced' reverses for persona
    indexes where (i + i // 10) is odd: 15 of 30 personas, 5 in every block of 10, and, with a Williams question
    order cycling every 10 personas (persona i gets row i % 10), each question order meets both option orders."""
    mode = cfg.get('option_order', 'normal')
    if mode == 'normal':
        return False
    if mode == 'balanced':
        if cfg.get('language', 'EN') != 'EN':
            raise ValueError("option_order 'balanced' needs English: only the English questionnaire has a reversed "
                             "version (ENR)")
        return (persona_index + persona_index // 10) % 2 == 1
    raise ValueError(f'Unknown option_order {mode!r}. Known: normal, balanced')


def load_experiments() -> dict:
    with open(EXPERIMENTS_FILE) as f:
        return json.load(f)


def load_questions(language: str = 'EN') -> dict[str, str]:
    """Return {VARIABLE: prompt_text} for `language`, with the question prefix stripped
    (it is re-added, localised, in run_experiment)."""
    prefix = QLANG[language]['q_prefix']
    df = pd.read_csv(PROMPTS_DIR / QLANG[language]['questions'])
    questions = df.set_index('scale')['prompt'].to_dict()
    return {k.upper(): v.removeprefix(prefix) for k, v in questions.items()}


# Which persona batches each experiment `batch` value selects. v1 = original 10;
# v2 = all 30 (cumulative); v1.5 = only the 20 added in v2, to *upgrade* an
# existing v1 model (add a new experiment tagged v1.5 → its label reaches 30
# without re-running the original 10).
BATCH_SELECTORS = {
    'v1':   {'v1'},
    'v1.5': {'v2'},
    'v2':   {'v1', 'v2'},
}


def load_respondents(persona: str = 'en') -> pd.DataFrame:
    """Persona descriptors for a `persona` set (respondents_<persona>.csv), with the
    batch (version) each was introduced in."""
    return pd.read_csv(PROMPTS_DIR / f'respondents_{persona}.csv')[['respondent_descriptor', 'batch']]


def personas_for(respondents: pd.DataFrame, batch: str) -> list[str]:
    """Descriptors selected by an experiment's `batch` (see BATCH_SELECTORS)."""
    if batch not in BATCH_SELECTORS:
        raise ValueError(f'Unknown batch {batch!r}. Known: {sorted(BATCH_SELECTORS)}')
    return respondents[respondents['batch'].isin(BATCH_SELECTORS[batch])]['respondent_descriptor'].tolist()


def run_experiment(expt_id: str, cfg: dict, questions: dict, respondents: list,
                   position: int = 1, run_at: str | None = None, on_row=None,
                   orders: dict | None = None, options: dict | None = None,
                   reversed_questions: dict | None = None) -> list[dict]:
    """Interview one experiment's personas. Each finished persona's row is passed to
    `on_row` immediately (so a crash loses at most the persona in flight). A persona that
    errors is logged and skipped; re-running the experiment fills in the gaps."""
    provider = cfg['provider']
    model = cfg['model']
    zero_shot = cfg.get('zero_shot', False)
    reasoning_effort = cfg.get('reasoning_effort')
    clean_history = cfg.get('clean_history', False)
    language = cfg.get('language', 'EN')
    suffix, q_prefix = QLANG[language]['suffix'], QLANG[language]['q_prefix']
    run_at = run_at or datetime.now(timezone.utc).isoformat(timespec='seconds')

    rows = []
    # Each concurrently-running experiment gets its own stacked progress bar
    # (position 0 is the top-level bar in main()), so they don't clobber each
    # other and you can see per-respondent progress within every experiment.
    for system in tqdm(respondents, desc=f'  {expt_id}', position=position, leave=False):
        try:
            order = (orders or {}).get(system)
            rev = bool((options or {}).get(system))
            base = reversed_questions if rev else questions
            qs = {v: base[v] for v in order} if order else base
            row = _interview(expt_id, run_at, system, qs, provider, model,
                             zero_shot, reasoning_effort, suffix, q_prefix, clean_history)
            if order:
                row['order'] = ','.join(order)
            if options is not None:
                row['option_order'] = 'reversed' if rev else 'normal'
        except Exception as e:  # noqa: BLE001 - lose one persona, not the experiment
            tqdm.write(f'  ✗ {expt_id} persona {system[:60]!r} failed: {e!r}')
            continue
        if on_row:
            on_row(row)
        rows.append(row)
    return rows


def _interview(expt_id, run_at, system, questions, provider, model,
               zero_shot, reasoning_effort, suffix, q_prefix, clean_history=False) -> dict:
    """Ask all questions of one persona; return its row. clean_history: see MAX_RETRIES."""
    system_prompt = system + suffix
    convo = None if zero_shot else Convo(provider, model, system_prompt)
    row = {'experiment_id': expt_id, 'run_at': run_at, 'system': system}
    zero_shot_turns = []   # zero-shot: one fresh conversation per question, so record each exchange
    zero_shot_usage = []
    dropped = []           # clean_history: re-asked exchanges removed from the conversation

    for variable, question in questions.items():

        prompt = f'{q_prefix}{question}'

        # An empty reply (seen with Kimi K2.6 deep into a conversation, where the visible answer can come back blank
        # after hidden reasoning) is re-asked, like a reply too long to parse.
        if zero_shot:
            for _ in range(MAX_RETRIES):
                c = Convo(provider, model, system_prompt)
                raw = c.ask(prompt, reasoning_effort)
                zero_shot_turns.append({'variable': variable, 'prompt': prompt, 'answer': raw})
                zero_shot_usage += c.usage()
                answer = raw.casefold()
                if answer:
                    break
        else:
            for attempt in range(MAX_RETRIES):
                time.sleep(0.5)  # brief pause before retrying
                answer = convo.ask(prompt, reasoning_effort).casefold()
                if 0 < len(answer) < SHORT_ANSWER_THRESHOLD:
                    break
                if clean_history and attempt < MAX_RETRIES - 1:
                    dropped.append({'variable': variable, 'answer': convo.messages[-1]['content']})
                    del convo.messages[-2:]

        try:
            row[variable] = compute_score(variable, answer)
            short = _last_line(variable, answer)
            if clean_history and not zero_shot and len(answer) >= SHORT_ANSWER_THRESHOLD and short is not None:
                convo.messages[-1]['content'] = short.upper() if variable in ('E025', 'A165') else short
        except (ValueError, AttributeError):
            tqdm.write(f'  Could not score {variable} for expt {expt_id} '
                       f'(persona: {system[:60]!r}): {answer!r}')
            row[variable] = np.nan

        time.sleep(0.5)  # brief pause between questions

    save_transcript({'experiment_id': expt_id, 'run_at': run_at, 'system': system, 'model': model,
                     'provider': provider, 'zero_shot': zero_shot, 'order': list(questions),
                     'reasoning_effort': reasoning_effort,
                     **({'clean_history': True, 'dropped': dropped} if clean_history else {}),
                     'messages': zero_shot_turns if zero_shot else convo.history(),
                     # per reply, in order (re-asks included): prompt / completion / hidden reasoning tokens
                     'usage': zero_shot_usage if zero_shot else convo.usage(),
                     'scores': {v: (None if pd.isna(row.get(v)) else row.get(v)) for v in questions}})
    return row


def save_transcript(record: dict) -> None:
    """Append one interview's full transcript to out/transcripts/<experiment_id>.jsonl (thread-safe)."""
    TRANSCRIPTS_DIR.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, ensure_ascii=False, default=str)
    with _transcript_lock, open(TRANSCRIPTS_DIR / f"{record['experiment_id']}.jsonl", 'a', encoding='utf-8') as f:
        f.write(line + '\n')


def append_responses(rows: list[dict]) -> None:
    df_new = pd.DataFrame(rows)
    RESPONSES_FILE.parent.mkdir(exist_ok=True)
    if RESPONSES_FILE.exists():
        df_out = pd.concat([pd.read_csv(RESPONSES_FILE), df_new], ignore_index=True)
    else:
        df_out = df_new
    # Scores are integers; store as nullable Int64 so a missing value in a
    # column doesn't coerce the whole column to float ("5.0" instead of "5").
    df_out[VARIABLES] = df_out[VARIABLES].astype('Int64')
    # Write to a temporary file and swap it in, so a reader (compare.py, an analysis, git) never sees a half-written
    # file while an experiment is running.
    tmp = RESPONSES_FILE.with_suffix('.csv.tmp')
    df_out.to_csv(tmp, index=False)
    tmp.replace(RESPONSES_FILE)


def select_experiments(all_expts: dict, ids: list[str]) -> dict:
    """
    Return a dict of experiments to run, filtered by the given IDs (or all if None).
    """
    unknown = [i for i in ids if i not in all_expts]
    if unknown:
        print(f'Warning: unknown experiment IDs: {unknown}')
    return {k: all_expts[k] for k in ids if k in all_expts}


def existing_progress() -> dict[str, tuple[str | None, set[str]]]:
    """{experiment_id: (run_at, personas done)} for the latest run of each experiment
    in responses.csv. Used to resume a partially-completed experiment under the same
    run_at, so compare.py (which keeps only the latest run_at) sees all its rows."""
    if not RESPONSES_FILE.exists():
        return {}
    df = pd.read_csv(RESPONSES_FILE, usecols=['experiment_id', 'run_at', 'system'])
    df['experiment_id'] = df['experiment_id'].astype(str)
    out = {}
    for eid, g in df.groupby('experiment_id'):
        latest = g['run_at'].max() if g['run_at'].notna().any() else None
        if latest is not None:
            g = g[g['run_at'] == latest]
        out[eid] = (latest, set(g['system']))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--expts', nargs='+', metavar='ID', help='Experiment IDs to run')
    parser.add_argument('--jobs', '-j', type=int, default=6,
                        help='Max experiments to run concurrently (default: 6)')
    parser.add_argument('--force', action='store_true',
                        help='Re-run experiments even if they already appear in responses.csv')
    args = parser.parse_args()

    all_expts = load_experiments()
    to_run = select_experiments(all_expts, args.expts)

    if not to_run:
        print('No experiments matched.')
        return

    manual = [k for k, v in to_run.items() if v.get('manual')]
    if manual:
        print(f'Skipping manual experiments: {manual}')
    to_run = {k: v for k, v in to_run.items() if not v.get('manual')}

    respondents_by_persona = {p: load_respondents(p) for p in {persona_of(cfg) for cfg in to_run.values()}}
    personas = {k: personas_for(respondents_by_persona[persona_of(cfg)], cfg.get('batch', 'v1'))
                for k, cfg in to_run.items()}

    # Question order per persona (None = standard), fixed by the persona's position in the FULL list, so a
    # resumed run asks each remaining persona in the same order it would have had.
    orders = {k: {p: question_order(cfg, i) for i, p in enumerate(personas[k])} for k, cfg in to_run.items()}
    # Answer-option order per persona (option_order 'balanced'), fixed the same way; None = not varied.
    options = {k: ({p: options_reversed(cfg, i) for i, p in enumerate(personas[k])}
                   if cfg.get('option_order', 'normal') != 'normal' else None) for k, cfg in to_run.items()}

    # Resume: an experiment with rows already saved runs only its missing personas, under
    # its existing run_at. --force starts a fresh run (new run_at) instead.
    run_ats = {}
    if not args.force:
        progress = existing_progress()
        skipped = []
        for k in list(to_run):
            if k not in progress:
                continue
            run_at, done = progress[k]
            remaining = [p for p in personas[k] if p not in done]
            if not remaining:
                skipped.append(k)
                del to_run[k]
                continue
            print(f'Resuming {k}: {len(personas[k]) - len(remaining)}/{len(personas[k])} personas '
                  f'already saved, running the remaining {len(remaining)}')
            personas[k], run_ats[k] = remaining, run_at
        if skipped:
            print(f'Skipping already-complete experiments (use --force to re-run): {skipped}')

    if not to_run:
        print('Nothing to run.')
        return

    questions_by_lang = {lang: load_questions(lang) for lang in QLANG}

    # Rows are saved as each persona finishes, from the worker threads; the lock keeps
    # the read-concat-write of responses.csv atomic.
    write_lock = threading.Lock()

    def save_row(row: dict) -> None:
        with write_lock:
            append_responses([row])

    # Experiments are independent and I/O-bound, so run them concurrently.
    workers = max(1, min(args.jobs, len(to_run)))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {
            pool.submit(run_experiment, expt_id, cfg,
                        questions_by_lang[cfg.get('language', 'EN')], personas[expt_id],
                        position=i + 1, run_at=run_ats.get(expt_id), on_row=save_row,
                        orders=orders[expt_id], options=options[expt_id],
                        reversed_questions=questions_by_lang['ENR']): expt_id
            for i, (expt_id, cfg) in enumerate(to_run.items())
        }
        for expt_id, cfg in to_run.items():
            tqdm.write(f'{expt_id}: {cfg["label"]}  ({cfg["provider"]}/{cfg["model"]})')

        for future in tqdm(as_completed(futures), total=len(futures), desc='Experiments', position=0):
            expt_id = futures[future]
            try:
                rows = future.result()
            except Exception as e:  # noqa: BLE001 - isolate one experiment's failure
                tqdm.write(f'  ✗ {expt_id} failed: {e!r}')
                continue
            missing = len(personas[expt_id]) - len(rows)
            note = f' ({missing} failed — re-run to fill in)' if missing else ''
            tqdm.write(f'  → {expt_id}: {len(rows)} rows saved to {RESPONSES_FILE}{note}')


if __name__ == '__main__':
    main()
