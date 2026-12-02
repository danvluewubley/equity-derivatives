"""Persistent, directory-local paper execution interlock. No broker calls.
All three supported CLI submit paths must use this same module/directory.
An unresolved attempt requires human reconciliation; never auto-break a lock.
"""
import json
import os
import sys
import tempfile
from pathlib import Path
from equity_derivatives.paths import RUNTIME_DIR
from datetime import datetime, timezone
from contextlib import contextmanager

BASE = RUNTIME_DIR
NAME = 'paper_execution.interlock'
JOURNALS = {
    'entry': 'live_order_manager_journal.jsonl',
    'hedge': 'live_hedge_execution_journal.jsonl',
    'exit': 'live_exit_execution_journal.jsonl',
}


def inspect(base):
    """Read local evidence; fail closed on malformed or unresolved submissions."""
    base = Path(base)
    problems = []
    for kind in ('hedge', 'exit'):
        marker = base / f'live_{kind}_execution.pending'
        if marker.exists():
            problems.append(f'Pending marker: {marker.name}')
    entry_attempts = set()
    for kind, filename in JOURNALS.items():
        path = base / filename
        attempts, final = {}, {}
        if path.exists():
            for number, line in enumerate(path.read_text(encoding='utf-8').splitlines(), 1):
                if not line.strip(): continue
                try:
                    row = json.loads(line)
                    if not isinstance(row, dict): raise ValueError('Expected object')
                except Exception as e:
                    raise ValueError(f'Malformed journal {filename}:{number}') from e
                event = row.get('event')
                if event not in ('submission_attempt', 'submitted', 'reconciliation', 'uncertain_order_state'): continue
                cid = row.get('client_order_id')
                if not isinstance(cid, str) or not cid:
                    raise ValueError(f'Missing client ID in {filename}:{number}')
                if event == 'submission_attempt':
                    if cid in attempts: problems.append(f'Duplicate attempt: {cid}')
                    attempts[cid] = row
                    final.pop(cid, None)
                elif cid not in attempts:
                    problems.append(f'Order event without attempt: {cid}')
                elif event in ('reconciliation', 'uncertain_order_state'):
                    final[cid] = row
        for cid in attempts:
            r = final.get(cid, {})
            ok = r.get('event') == 'reconciliation' and (
                (r.get('reconciled') is True and r.get('status') in ('filled','canceled','expired','rejected')) if kind == 'hedge'
                else (r.get('complete') is True and r.get('status') == 'filled'))
            if not ok: problems.append(f'Unresolved {kind} attempt: {cid}')
        if kind == 'entry': entry_attempts = set(attempts)
    for path in base.glob('fly-*.attempt'):
        if path.stem not in entry_attempts:
            problems.append(f'Entry marker without journal attempt: {path.name}')
    return problems


@contextmanager
def submission_guard(kind, base=BASE):
    if kind not in JOURNALS: raise ValueError('Unknown execution module')
    base = Path(base)
    lock = base / NAME
    # Atomic exclusive creation on the same local filesystem. Persistent on crash.
    try:
        f = lock.open('x', encoding='utf-8')
    except FileExistsError as e:
        raise RuntimeError(f'Submission blocked: {lock.name} already exists. Inspect broker and journals; do not blindly delete.') from e
    with f:
        json.dump(dict(kind=kind, pid=os.getpid(), started_at=datetime.now(timezone.utc).isoformat()), f)
        f.flush(); os.fsync(f.fileno())
    try:
        issues = inspect(base)
        if issues: raise RuntimeError('; '.join(issues))
        yield
        issues = inspect(base)
        if issues:
            print('EXECUTION INTERLOCK RETAINED:', '; '.join(issues))
        else:
            lock.unlink()
    except BaseException:
        print('EXECUTION INTERLOCK RETAINED. Review broker state and local journals before recovery.')
        raise


def self_test():
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        with submission_guard('entry', base):
            try:
                with submission_guard('hedge', base): raise AssertionError('Second lock acquired')
            except RuntimeError: pass
        assert not (base / NAME).exists()
        with submission_guard('hedge', base): pass
        assert not (base / NAME).exists()
        with submission_guard('entry', base):
            (base / JOURNALS['entry']).write_text(json.dumps(dict(event='submission_attempt',client_order_id='fly-test'))+'\n')
        assert (base / NAME).exists()
        assert inspect(base)
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        try:
            with submission_guard('exit', base): raise RuntimeError('simulated failure')
        except RuntimeError: pass
        assert (base / NAME).exists()
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        (base/'live_exit_execution.pending').write_text('exit-test')
        assert inspect(base)
        (base/JOURNALS['entry']).write_text('not json')
        try: inspect(base)
        except ValueError: pass
        else: raise AssertionError('Malformed journal accepted')
    with tempfile.TemporaryDirectory() as tmp:
        base=Path(tmp)
        with submission_guard('entry',base):
            rows=[dict(event='submission_attempt',client_order_id='fly-test'),dict(event='reconciliation',client_order_id='fly-test',complete=True,status='filled')]
            (base/JOURNALS['entry']).write_text('\n'.join(map(json.dumps,rows))+'\n')
            (base/'fly-test.attempt').touch()
        assert not (base/NAME).exists()
    print('SELF TEST PASS: mutual exclusion, normal release, unresolved retention, exception retention, pending markers, malformed journal and completed fill. No broker access.')


if __name__ == '__main__':
    if '--self-test' in sys.argv: self_test()
    else:
        print('Interlock:', (BASE/NAME).read_text() if (BASE/NAME).exists() else 'not held')
        try:
            issues = inspect(BASE)
            print('\n'.join(issues) if issues else 'No unresolved local journal evidence detected. Broker state not checked.')
        except Exception as e: print('BLOCKED:', e); sys.exit(1)
