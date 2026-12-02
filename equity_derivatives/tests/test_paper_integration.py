"""Offline integration checks for the paper desk. Copies source files only into
an isolated temporary folder. Never reads real journals, credentials or broker state.
No submission modes are invoked. Run: py scripts/test_paper_integration.py
"""
import ast
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from equity_derivatives.paths import PROJECT_ROOT, RUNTIME_DIR
from types import SimpleNamespace as NS

BASE=PROJECT_ROOT
REQUIRED='''live_volatility_signal live_iron_butterfly live_stress_model live_portfolio_risk live_iron_butterfly_execution live_order_manager live_portfolio_hedging live_risk_monitor live_portfolio_exit live_hedge_execution live_exit_execution live_execution_interlock live_trade_ledger unified_paper_engine unified_paper_dashboard test_expanded_risk greeks pricing'''.split()


def require(condition, message):
    if not condition: raise AssertionError(message)


def fixture():
    runtime = RUNTIME_DIR
    runtime.mkdir(parents=True, exist_ok=True)
    import equity_derivatives.live.live_order_manager as entry
    import equity_derivatives.live.live_hedge_execution as hedge
    import equity_derivatives.live.live_exit_execution as exitmod
    import equity_derivatives.live.live_execution_interlock as lock
    import equity_derivatives.live.live_trade_ledger as ledger
    from equity_derivatives.live.live_stress_model import expanded_grid, grid_loss
    from datetime import datetime, timezone, timedelta
    syms=['SPY261231P00702000','SPY261231P00739000','SPY261231C00739000','SPY261231C00776000']
    sides=['buy','sell','sell','buy']
    legs=[dict(symbol=s,side=d,ratio_qty=1) for s,d in zip(syms,sides)]
    signed=[1,-1,-1,1]
    pos=[NS(symbol=s,qty=q) for s,q in zip(syms,signed)]
    ticket=dict(quantity=1,initial_hedge_shares_per_lot=10,legs=legs,paper_only=True,minimum_credit_per_share=20,ticket_id='a'*20,expires_at=(datetime.now(timezone.utc)+timedelta(minutes=1)).isoformat())
    entry.validate(ticket)
    bad=dict(ticket,minimum_credit_per_share=40)
    try: entry.validate(bad)
    except ValueError: pass
    else: raise AssertionError('Impossible credit accepted')
    def option_order(ls,prices,status='filled'):
        return NS(status=status,legs=[NS(symbol=l['symbol'],side=l['side'],filled_qty=1,filled_avg_price=p) for l,p in zip(ls,prices)])
    order=option_order(legs,[2,12,12,2]); result=entry.reconcile(order,ticket)
    require(result['complete'] and result['net_credit']==2000,'Entry reconciliation')
    require(not entry.reconcile(option_order(legs,[2,12,12,2],'partially_filled'),ticket)['complete'],'Partial entry accepted')
    with lock.submission_guard('entry',runtime):
        entry.log('submission_attempt',client_order_id='fly-fixture',ticket=ticket,account_id='fixture',positions_before=[])
        entry.log('reconciliation',client_order_id='fly-fixture',**result)
    require(not (runtime/lock.NAME).exists(),'Entry lock retained unexpectedly')
    records=[json.loads(x) for x in entry.JOURNAL.read_text().splitlines()]
    require(hedge.managed_book(pos,records),'Entry journal incompatible with hedge')
    require(not hedge.managed_book(pos+[NS(symbol='SPY261231C00741000',qty=1)],records),'Mixed legacy book accepted')
    require(exitmod.identify(pos,records,[])[0]=='fly-fixture','Entry journal incompatible with exit')
    print('PASS: validated ticket, entry fills, legacy exclusion, cross-module recognition')
    # Risk repricing and two reconciled hedge transactions (synthetic prices).
    g=expanded_grid([dict(kind=s[9],strike=int(s[10:])/1000,T=29/365,iv=.2,quantity=q) for s,q in zip(syms,signed)],739,10)
    require(len(g)==168 and grid_loss(g)>=0,'Stress grid invalid')
    for cid,change,before,after,p in [('hedge-a',10,0,10,700),('hedge-b',-10,10,0,701)]:
        holdings=pos+([NS(symbol='SPY',qty=before)] if before else [])
        t=dict(account_id='fixture',positions=hedge.fingerprint(holdings),plan=dict(adjustment=change))
        r=hedge.fill_report(NS(status='filled',filled_qty=10,filled_avg_price=p),change,before,after)
        require(r['reconciled'],'Hedge fill not reconciled')
        with lock.submission_guard('hedge',runtime):
            hedge.log('submission_attempt',client_order_id=cid,ticket=t)
            hedge.log('reconciliation',client_order_id=cid,**r)
    rows,issues=ledger.build(ledger.read(runtime))
    require(not issues and rows[0]['status']=='OPEN' and rows[0]['net_pnl_estimate'] is None,'Open trade reported as realized')
    require(rows[0]['stock_cash_flow']==10 and rows[0]['stock_shares']==0,'Stock accounting mismatch')
    print('PASS: 168 stress scenarios, hedge fills, open ledger accounting')
    closing=[dict(symbol=l['symbol'],side='sell' if l['side']=='buy' else 'buy') for l in legs]
    t=dict(account_id='fixture',entry_id='fly-fixture',quantity=1,positions=exitmod.fingerprint(pos),legs=closing)
    r=exitmod.reconcile(option_order(closing,[1,8,8,1]),t,[])
    require(r['complete'] and r['net_debit']==1400,'Exit debit reconciliation')
    with lock.submission_guard('exit',runtime):
        exitmod.LOCK.write_text('exit-fixture',encoding='utf-8')
        exitmod.log('submission_attempt',client_order_id='exit-fixture',ticket=t)
        exitmod.log('reconciliation',client_order_id='exit-fixture',entry_id='fly-fixture',**r)
    require((runtime/lock.NAME).exists(),'Post-exit review lock should be retained')
    require(any('Pending marker' in v for v in lock.inspect(runtime)),'Missing post-exit marker alert')
    rows,issues=ledger.build(ledger.read(runtime))
    require(not issues and len(rows)==1 and rows[0]['status']=='LOCALLY_RECONCILED','Lifecycle accounting failed')
    require(abs(rows[0]['net_pnl_estimate']-604.8)<1e-8,'Net P&L mismatch')
    print('PASS: closing fills, $604.80 synthetic net P&L, post-exit review lock')
    # Corrupt duplicate evidence must invalidate net P&L.
    exitmod.log('reconciliation',client_order_id='exit-fixture',entry_id='fly-fixture',**r)
    rows,issues=ledger.build(ledger.read(runtime))
    require(bool(issues) and rows[0]['net_pnl_estimate'] is None,'Duplicate reconciliation accepted')
    print('PASS: duplicate evidence blocks realized P&L')


def main():
    missing=[m+'.py' for m in REQUIRED if not (BASE/'scripts'/(m+'.py')).is_file()]
    if missing:
        print('MISSING REQUIRED FILES:',', '.join(missing)); return 1
    for m in REQUIRED: ast.parse((BASE/'scripts'/(m+'.py')).read_text(encoding='utf-8-sig'))
    print('PASS: required files and syntax',flush=True)
    jobs=[('test_expanded_risk.py',[]),('unified_paper_engine.py',['--self-test']),('unified_paper_dashboard.py',['--self-test']),('live_hedge_execution.py',['--self-test']),('live_exit_execution.py',['--self-test']),('live_execution_interlock.py',['--self-test']),('live_trade_ledger.py',['--self-test']),('test_paper_integration.py',['--isolated-fixture'])]
    failures=[]
    with tempfile.TemporaryDirectory(prefix='paper-integration-') as tmp:
        root=Path(tmp)
        shutil.copytree(BASE/'equity_derivatives',root/'equity_derivatives',ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
        shutil.copytree(BASE/'scripts',root/'scripts',ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
        # Prevent network access in Python subprocesses, including their child tests.
        (root/'sitecustomize.py').write_text('import socket\ndef blocked(*a, **k): raise RuntimeError("Network disabled in integration tests")\nsocket.socket.connect=blocked\nsocket.socket.connect_ex=blocked\nsocket.create_connection=blocked\n',encoding='utf-8')
        env={k:v for k,v in os.environ.items() if not any(s in k.upper() for s in ('ALPACA','APCA','API_KEY','SECRET','TOKEN'))}
        env['PYTHONPATH']=str(root)
        # Do not inherit an optimized interpreter that disables asserts in old tests.
        env.pop('PYTHONOPTIMIZE',None)
        for script,args in jobs:
            print('\n====== '+script+' ======',flush=True)
            try:
                r=subprocess.run([sys.executable,str(root/'scripts'/script),*args],cwd=root,env=env,timeout=90)
                if r.returncode: failures.append(script)
            except subprocess.TimeoutExpired: failures.append(script+' (timeout)')
    print('\n====== FINAL INTEGRATION STATUS ======')
    print('FAILED: '+', '.join(failures) if failures else 'PASS: all offline integration checks')
    print('No broker validation. No real journals or positions modified. Synthetic P&L is not performance.')
    return int(bool(failures))

if __name__=='__main__':
    if sys.argv[1:]==['--isolated-fixture']:
        if not BASE.name.startswith('paper-integration-') or not (BASE/'sitecustomize.py').exists(): raise SystemExit('Fixture must run in isolated test directory')
        fixture()
    elif len(sys.argv)==1: sys.exit(main())
    else: raise SystemExit('Usage: py scripts/test_paper_integration.py')
