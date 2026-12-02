"""Read-only local paper journal accounting. No broker calls or lock recovery.
One exclusive butterfly lifecycle at a time; no inferred shared hedge allocation.
Actual fill prices include spread/slippage; fees are estimates, not broker fees.
"""
import argparse, csv, json, math, tempfile
from datetime import datetime
from pathlib import Path
from equity_derivatives.paths import RUNTIME_DIR

BASE=RUNTIME_DIR
FILES={'entry':'live_order_manager_journal.jsonl','hedge':'live_hedge_execution_journal.jsonl','exit':'live_exit_execution_journal.jsonl'}
TERMINAL={'filled','canceled','expired','rejected'}

def number(x, positive=False):
    x=float(x)
    if not math.isfinite(x) or (positive and x<=0): raise ValueError('Invalid numerical fill')
    return x

def timestamp(r):
    t=datetime.fromisoformat(r['at'].replace('Z','+00:00'))
    if t.tzinfo is None: raise ValueError('Missing timezone')
    return t

def read(base):
    events=[]
    for kind,name in FILES.items():
        p=base/name
        if not p.exists(): continue
        for i,line in enumerate(p.read_text(encoding='utf-8').splitlines(),1):
            if not line.strip(): continue
            r=json.loads(line)
            if not isinstance(r,dict): raise ValueError(f'{name}:{i}: not an object')
            if r.get('event') in ('submission_attempt','submitted','reconciliation','uncertain_order_state'):
                if not r.get('client_order_id'): raise ValueError(f'{name}:{i}: missing ID')
                events.append((timestamp(r),kind,r))
    return sorted(events,key=lambda e:e[0])

def option_fills(r,t):
    if r.get('complete') is not True or r.get('status')!='filled': raise ValueError('Option fill not complete')
    expected={l['symbol']:l['side'] for l in t['legs']}; n=number(t['quantity'],True)
    if len(expected)!=4 or not n.is_integer() or set(expected)!=set(r['fills']): raise ValueError('Option legs mismatch')
    cash=0; signed={}
    for s,f in r['fills'].items():
        q=number(f['quantity'],True); p=number(f['price'],True); side=f['side']
        if q!=n or side!=expected[s] or side not in ('buy','sell'): raise ValueError('Option fill mismatch')
        signed[s]=q if side=='buy' else -q; cash-=signed[s]*p*100
    return cash,signed,4*n

def stock_qty(snapshot):
    return sum(number(q) for s,q in snapshot if s=='SPY')

def build(events, option_fee=.65, stock_fee=0.):
    attempts={}; finalized=set(); rows=[]; issues=[]; active=None
    for at,kind,r in events:
        cid=r['client_order_id']; key=(kind,cid); event=r['event']
        if event=='submission_attempt':
            if key in attempts: issues.append(f'Duplicate attempt {cid}')
            else: attempts[key]=r
            continue
        if key not in attempts: issues.append(f'Orphan event {cid}'); continue
        if event=='submitted': continue
        if event=='uncertain_order_state': issues.append(f'Uncertain state {cid}'); continue
        if key in finalized: issues.append(f'Duplicate reconciliation {cid}'); continue
        finalized.add(key); a=attempts[key]; t=a.get('ticket',{})
        try:
            if kind=='entry':
                cash,legs,count=option_fills(r,t)
                if active is not None: raise ValueError('Overlapping lifecycle: stock allocation ambiguous')
                # New entry manager records actual pre-submit positions and account.
                snap=a.get('positions_before'); account=a.get('account_id')
                clean=isinstance(snap,list) and not snap and bool(account)
                active=dict(entry_id=cid,entry_at=at.isoformat(),account_id=account,contracts=t['quantity'],entry_credit=cash,exit_debit=None,option_pnl=None,stock_cash_flow=0.,stock_shares=0.,estimated_fees=count*option_fee,net_pnl_estimate=None,status='OPEN',allocation_verified=clean,legs=legs,hedge_fills=0)
                rows.append(active)
            elif kind=='hedge':
                if active is None: raise ValueError('No exclusive active butterfly for hedge')
                if r.get('reconciled') is not True or r.get('status') not in TERMINAL: raise ValueError('Unreconciled hedge')
                change=number(t['plan']['adjustment']); q=number(r['filled_qty']); before=number(r['stock_before']); after=number(r['stock_after'])
                if not change or not 0<=q<=abs(change) or not q.is_integer() or (r['status']=='filled' and q!=abs(change)): raise ValueError('Invalid hedge quantity')
                signed=math.copysign(q,change) if q else 0.
                if abs(after-before-signed)>1e-8: raise ValueError('Stock fill mismatch')
                if before!=active['stock_shares'] or t.get('account_id')!=active['account_id']: active['allocation_verified']=False
                snapshot=t.get('positions',[])
                if stock_qty(snapshot)!=before or {s:number(v) for s,v in snapshot if s!='SPY'}!=active['legs']: active['allocation_verified']=False
                active['stock_cash_flow']-=signed*number(r['filled_avg_price'],True) if q else 0.
                active['stock_shares']=after; active['estimated_fees']+=q*stock_fee; active['hedge_fills']+=bool(q)
            else:
                if active is None or r.get('entry_id')!=active['entry_id'] or t.get('entry_id')!=active['entry_id']: raise ValueError('Exit entry ID mismatch')
                cash,legs,count=option_fills(r,t)
                if legs!={s:-q for s,q in active['legs'].items()}: raise ValueError('Exit does not offset opening legs')
                active['exit_debit']=-cash; active['option_pnl']=active['entry_credit']+cash; active['estimated_fees']+=count*option_fee
                active['exit_at']=at.isoformat()
                remaining=r.get('remaining_stock'); snapshot=t.get('positions',[])
                if not isinstance(remaining,list): raise ValueError('Missing stock reconciliation')
                if t.get('account_id')!=active['account_id'] or stock_qty(snapshot)!=active['stock_shares'] or stock_qty(remaining)!=active['stock_shares'] or {s:number(v) for s,v in snapshot if s!='SPY'}!=active['legs']: active['allocation_verified']=False
                if stock_qty(remaining)!=0: active['status']='OPTIONS_CLOSED_STOCK_OPEN'
                elif not active['allocation_verified']: active['status']='OPTIONS_CLOSED_ALLOCATION_UNVERIFIED'
                else:
                    active['status']='LOCALLY_RECONCILED'; active['net_pnl_estimate']=active['option_pnl']+active['stock_cash_flow']-active['estimated_fees']; active=None
        except (ValueError,KeyError,TypeError,AttributeError) as e:
            issues.append(f'{cid}: {e}')
    for key in attempts.keys()-finalized: issues.append(f'Unresolved attempt {key[1]}')
    if issues:
        for row in rows:
            row['net_pnl_estimate']=None
            row['status']='REVIEW_REQUIRED_'+row['status']
    return rows,issues

def run(base,option_fee,stock_fee):
    if not all(math.isfinite(x) and x>=0 for x in (option_fee,stock_fee)): raise ValueError('Invalid fee assumptions')
    rows,issues=build(read(base),option_fee,stock_fee)
    print('====== TRADE LIFECYCLE LEDGER ======')
    for row in rows: print(json.dumps({k:v for k,v in row.items() if k!='legs'},indent=2,allow_nan=False))
    if not rows: print('No confirmed butterfly entries in local journals. Legacy straddle excluded.')
    print('====== LEDGER AUDIT ======')
    for issue in issues: print('REVIEW:',issue)
    print(f'Entries: {len(rows)} | Locally reconciled: {sum(r["status"]=="LOCALLY_RECONCILED" for r in rows)} | Issues: {len(issues)}')
    print('Fee assumptions: option $%.2f/contract/side; stock $%.4f/share. No additional spread charges.'%(option_fee,stock_fee))
    print('Local evidence only; not broker-verified. No orders or lock changes.')
    fields=['entry_id','entry_at','exit_at','account_id','contracts','status','entry_credit','exit_debit','option_pnl','stock_cash_flow','stock_shares','estimated_fees','net_pnl_estimate','allocation_verified','hedge_fills']
    with (base/'live_trade_ledger.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore'); w.writeheader(); w.writerows(rows)
    (base/'live_trade_ledger_audit.json').write_text(json.dumps({'issues':issues,'rows':len(rows)},indent=2),encoding='utf-8')

def self_test():
    syms=['P1','P2','C2','C3']; sides=['buy','sell','sell','buy']; legs=dict(zip(syms,[1,-1,-1,1])); snap=list(legs.items()); events=[]
    def add(kind,cid,t,r,**extra):
        for ev,fields in [('submission_attempt',dict(ticket=t,**extra)),('reconciliation',r)]:
            row=dict(at=f'2026-12-02T15:00:{len(events):02d}+00:00',event=ev,client_order_id=cid,**fields); events.append((timestamp(row),kind,row))
    def opts(side,price): return dict(complete=True,status='filled',fills={s:dict(side=d,quantity=1,price=p) for s,d,p in zip(syms,side,price)})
    add('entry','fly-test',dict(quantity=1,legs=[dict(symbol=s,side=d) for s,d in zip(syms,sides)]),opts(sides,[2,12,12,2]),positions_before=[],account_id='test')
    for cid,change,before,after,p in [('h1',10,0,10,700),('h2',-10,10,0,701)]:
        add('hedge',cid,dict(account_id='test',positions=snap+([('SPY',before)] if before else []),plan=dict(adjustment=change)),dict(reconciled=True,status='filled',filled_qty=10,filled_avg_price=p,stock_before=before,stock_after=after))
    reverse=['sell','buy','buy','sell']; exit=opts(reverse,[1,8,8,1]); exit.update(entry_id='fly-test',remaining_stock=[])
    add('exit','x',dict(account_id='test',entry_id='fly-test',quantity=1,positions=snap,legs=[dict(symbol=s,side=d) for s,d in zip(syms,reverse)]),exit)
    rows,issues=build(events); assert not issues and rows[0]['status']=='LOCALLY_RECONCILED' and abs(rows[0]['net_pnl_estimate']-604.8)<1e-8
    assert build(events[:-1])[1]
    assert build(events+[events[-1]])[1]
    events[0][2].pop('positions_before'); assert build(events)[0][0]['net_pnl_estimate'] is None
    with tempfile.TemporaryDirectory() as d: assert read(Path(d))==[]
    print('SELF TEST PASS: option and stock cash flows, fees, incomplete/duplicate orders, unverified allocation, empty journals. No broker access.')

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--self-test',action='store_true'); p.add_argument('--option-fee',type=float,default=.65); p.add_argument('--stock-fee',type=float,default=0.); args=p.parse_args()
    if args.self_test: self_test()
    else: run(BASE,args.option_fee,args.stock_fee)
