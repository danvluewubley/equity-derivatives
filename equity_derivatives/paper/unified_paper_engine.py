"""Read-only launcher for the SPY paper research desk. No order transmission."""
import argparse
import json
import subprocess
import sys
import time
from datetime import date, datetime, timezone
from pathlib import Path
from equity_derivatives.paths import PROJECT_ROOT, RUNTIME_DIR
from tempfile import TemporaryDirectory

BASE = PROJECT_ROOT
MODULES = {
    'signal': 'scripts/live_volatility_signal.py',
    'structure': 'scripts/live_iron_butterfly.py',
    'risk': 'scripts/live_portfolio_risk.py',
    'entry': 'scripts/live_iron_butterfly_execution.py',
    'orders': 'scripts/live_order_manager.py',
    'hedge': 'scripts/live_portfolio_hedging.py',
    'monitor': 'scripts/live_risk_monitor.py',
    'exit': 'scripts/live_portfolio_exit.py',
}
JOURNALS = {
    'signal': 'live_signal_journal.jsonl',
    'structure': 'live_structure_journal.jsonl',
    'risk': 'live_risk_journal.jsonl',
    'entry': 'live_execution_journal.jsonl',
    'hedge': 'live_portfolio_hedge_journal.jsonl',
    'monitor': 'live_risk_monitor_journal.jsonl',
    'exit': 'live_exit_review_journal.jsonl',
}
TESTS = ('orders', 'hedge', 'monitor', 'exit')


def command(stage, opra=False, legacy_entry=None, test=False):
    cmd = [sys.executable, str(BASE / MODULES[stage])]
    if test:
        if stage not in TESTS:
            raise ValueError('No offline self-test for ' + stage)
        return cmd + ['--self-test']
    if opra:
        cmd.append('--opra')
    if stage == 'exit' and legacy_entry:
        cmd.extend(['--legacy-entry', str(legacy_entry)])
    return cmd


def run_stage(stage, args, test=False):
    path = BASE / MODULES[stage]
    if not path.is_file():
        print('MISSING MODULE:', path.name, flush=True)
        return False
    print('\n====== ENGINE:', stage.upper(), '======', flush=True)
    # Fixed allowlist of arguments: no --submit-paper or arbitrary pass-through.
    result = subprocess.run(command(stage, args.opra, args.legacy_entry, test), cwd=BASE)
    if result.returncode:
        print(f'{stage}: FAILED (exit {result.returncode})', flush=True)
        return False
    return True  # Process success is NOT trade eligibility.


def run_sequence(stages, args, stop_on_error=False):
    result = True
    for stage in stages:
        ok = run_stage(stage, args)
        result = result and ok
        if not ok and stop_on_error:
            print('Downstream stages skipped; refusing to reuse old journal inputs.')
            break
    return result


def scan_window():
    # Never write a new signal during the next-session entry window.
    import pandas as pd
    import pandas_market_calendars as mcal
    now = pd.Timestamp.now(tz='UTC')
    today = now.tz_convert('America/New_York').date()
    schedule = mcal.get_calendar('NYSE').schedule(start_date=today, end_date=today)
    if schedule.empty:
        return False
    close = schedule.iloc[0]['market_close']
    return close - pd.Timedelta(minutes=5) <= now <= close


def latest(path):
    if not path.exists():
        return None
    with path.open(encoding='utf-8') as f:
        lines = [line for line in f if line.strip()]
    if not lines:
        return None
    # Fail on a corrupt final line rather than silently promoting an older record.
    rec = json.loads(lines[-1])
    if not isinstance(rec, dict):
        raise ValueError('Journal row is not an object')
    return rec


def stamp_age(record, now):
    raw = record.get('observed_at') or record.get('at')
    if not raw:
        raise ValueError('Missing observation timestamp')
    stamp = datetime.fromisoformat(raw.replace('Z', '+00:00'))
    if stamp.tzinfo is None:
        raise ValueError('Timestamp is timezone-naive')
    return (now - stamp).total_seconds()


def dashboard(root=RUNTIME_DIR):
    print('\n====== DESK DASHBOARD (CACHED JOURNALS) ======')
    print('Not a synchronized snapshot. Never an execution authorization.')
    now = datetime.now(timezone.utc)
    for stage, filename in JOURNALS.items():
        try:
            rec = latest(root / filename)
            if rec is None:
                print(f'{stage:12} NO SNAPSHOT'); continue
            age = stamp_age(rec, now)
            checks = rec.get('checks', {})
            passed = bool(checks) and all(v is True for v in checks.values())
            quality = 'STALE / INVALID TIME' if not -2 <= age <= 120 else 'CHECKS PASS' if passed else 'CHECKS FAIL'
            print(f'\n{stage.upper()} | age {age:.0f}s | {quality}')
            fields = {'signal': ['signal_date','planned_entry','forecast_volatility','mid_iv','mid_edge','status'],
                      'structure': ['expiration','metrics','status'],
                      'risk': ['nav','unit_stress','existing_book_stress','qualified_contracts'],
                      'entry': ['qualified_contracts'], 'hedge': ['greeks','plan','status'],
                      'monitor': ['nav','daily_equity_change','observed_drawdown_pct','expanded_joint','expanded_reserve','greeks','alerts'],
                      'exit': ['reviews']}[stage]
            for field in fields:
                if field in rec:
                    print(f'  {field}: {json.dumps(rec[field], default=str)}')
            failed = [k for k,v in checks.items() if v is not True]
            if failed:
                print('  failed checks:', ', '.join(failed))
        except (OSError, ValueError, TypeError, AttributeError) as exc:
            print(f'{stage}: UNAVAILABLE ({exc})')
    print('\nREAD ONLY. No orders submitted by this dashboard.')


def self_test(args):
    for stage in MODULES:
        assert (BASE / MODULES[stage]).is_file(), f'Missing {MODULES[stage]}'
        assert '--submit-paper' not in command(stage, True, date(2026,12,2))
    assert command('exit', False, date(2026,12,2))[-2:] == ['--legacy-entry','2026-12-02']
    assert '--legacy-entry' not in command('monitor', False, date(2026,12,2))
    with TemporaryDirectory() as folder:
        path = Path(folder) / 'test.jsonl'
        assert latest(path) is None
        path.write_text('{"checks":{"ok":true}}\n', encoding='utf-8')
        assert latest(path)['checks']['ok'] is True
        path.write_text('{}\ninvalid\n', encoding='utf-8')
        try: latest(path)
        except ValueError: pass
        else: raise AssertionError('Corrupt record accepted')
    print('Launcher command routing and journal safety tests PASS.')
    ok = True
    for stage in TESTS:
        ok = run_stage(stage, args, test=True) and ok
    print('OFFLINE SELF TEST:', 'PASS' if ok else 'FAILED')
    return ok


def main():
    p = argparse.ArgumentParser(description=__doc__)
    modes = p.add_mutually_exclusive_group()
    for mode in ('scan','entry','monitor','hedge','exit','watch','dashboard','self-test'):
        modes.add_argument('--'+mode, action='store_true')
    p.add_argument('--opra', action='store_true', help='Request SIP/OPRA; requires entitlement')
    p.add_argument('--legacy-entry', type=date.fromisoformat, help='Confirmed existing straddle entry date')
    p.add_argument('--interval', type=int, default=300)
    args = p.parse_args()
    if args.interval < 60: p.error('Minimum watch interval is 60 seconds')
    if args.self_test: return 0 if self_test(args) else 1
    if args.dashboard: dashboard(); return 0
    if args.scan:
        if not scan_window():
            print('SCAN BLOCKED: run during final five minutes of NYSE regular session. Frozen signal journal left unchanged.')
            return 1
        ok = run_sequence(('signal','structure','risk'), args, stop_on_error=True)
    elif args.entry:
        # No scan here: must consume yesterday\'s signal, never overwrite it.
        ok = run_sequence(('orders',), args, stop_on_error=True)
    elif args.monitor: ok = run_sequence(('monitor',), args)
    elif args.hedge: ok = run_sequence(('hedge',), args)
    elif args.exit: ok = run_sequence(('exit',), args)
    elif args.watch:
        while True:
            ok = run_sequence(('monitor','hedge','exit'), args)
            if not ok: print('One or more reviews unavailable; no action authorized.')
            time.sleep(args.interval)
    else: ok = run_sequence(('monitor','hedge','exit'), args)
    print('\nENGINE COMPLETE' if ok else '\nENGINE COMPLETED WITH ERRORS')
    print('Read-only. Process completion does not mean trade eligibility.')
    return 0 if ok else 1


if __name__ == '__main__':
    try: sys.exit(main())
    except KeyboardInterrupt: print('\nEngine stopped. No order submitted.'); sys.exit(130)
    except Exception as exc: print(f'ENGINE UNAVAILABLE: {exc}'); sys.exit(1)
