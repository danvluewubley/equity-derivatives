"""Paper-only four-leg order manager. Default preview; no automatic stock orders."""
import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from equity_derivatives.paths import PROJECT_ROOT, RUNTIME_DIR
from datetime import datetime, timezone
from types import SimpleNamespace

BASE = PROJECT_ROOT
JOURNAL = RUNTIME_DIR / 'live_order_manager_journal.jsonl'
TERMINAL = {'filled', 'canceled', 'expired', 'rejected', 'done_for_day'}

def log(event, **fields):
    with JOURNAL.open('a', encoding='utf-8') as f:
        f.write(json.dumps(dict(at=datetime.now(timezone.utc).isoformat(), event=event, **fields), default=str, allow_nan=False)+'\n')
        f.flush(); os.fsync(f.fileno())

def fresh_ticket(opra):
    path = RUNTIME_DIR / 'live_execution_journal.jsonl'
    before = path.stat().st_size if path.exists() else 0
    cmd = [sys.executable, str(BASE/'scripts'/'live_iron_butterfly_execution.py')]
    if opra: cmd.append('--opra')
    p = subprocess.run(cmd, cwd=BASE, check=False)
    if p.returncode or not path.exists(): return None
    with path.open('rb') as f:
        f.seek(before); rows = [json.loads(x) for x in f if x.strip()]
    if len(rows)!=1: return None
    r=rows[0]; t=r.get('ticket'); checks=r.get('checks',{})
    if not t or not checks or not all(v is True for v in checks.values()): return None
    if r.get('risk_model')!='expanded-168-v1' or r.get('scenario_count')!=168 or t.get('risk_model')!='expanded-168-v1': return None
    if r.get('qualified_contracts')!=t.get('quantity'): return None
    validate(t)
    return t

def validate(t):
    if t.get('paper_only') is not True: raise ValueError('Not paper-only')
    n=t['quantity']; c=float(t['minimum_credit_per_share'])
    if type(n) is not int or not 1<=n<=5 or not math.isfinite(c) or c<=0: raise ValueError('Invalid size or credit')
    if datetime.fromisoformat(t['expires_at'])<=datetime.now(timezone.utc): raise ValueError('Expired ticket')
    import re
    if not re.fullmatch('[0-9a-f]{20}',t['ticket_id']): raise ValueError('Invalid ID')
    legs=t['legs']; parsed=[]
    for l in legs:
        m=re.fullmatch(r'SPY(\d{6})([CP])(\d{8})',l['symbol'])
        if not m or l['ratio_qty']!=1 or l['side'] not in ('buy','sell'): raise ValueError('Invalid leg')
        parsed.append((m[1],m[2],int(m[3]),l['side']))
    if len(parsed)!=4 or len(set(parsed))!=4 or len({x[0] for x in parsed})!=1: raise ValueError('Invalid package')
    p=sorted((x[2],x[3]) for x in parsed if x[1]=='P'); q=sorted((x[2],x[3]) for x in parsed if x[1]=='C')
    if len(p)!=2 or len(q)!=2 or [x[1] for x in p]!=['buy','sell'] or [x[1] for x in q]!=['sell','buy'] or p[1][0]!=q[0][0] or p[1][0]-p[0][0]!=q[1][0]-q[0][0]: raise ValueError('Not a symmetric iron butterfly')
    if c >= (p[1][0]-p[0][0])/1000: raise ValueError('Invalid credit vs width')

def status(x): return str(getattr(x,'value',x)).lower()

def reconcile(order,t):
    expected={l['symbol']:(l['side'],t['quantity']) for l in t['legs']}
    legs=getattr(order,'legs',None) or []
    fills={l.symbol:dict(side=status(l.side),quantity=float(l.filled_qty or 0),price=float(l.filled_avg_price or 0)) for l in legs}
    complete=(status(order.status)=='filled' and len(legs)==4 and set(fills)==set(expected) and all(fills[s]['side']==side and fills[s]['quantity']==n and math.isfinite(fills[s]['price']) and fills[s]['price']>0 for s,(side,n) in expected.items()))
    credit=sum((1 if l['side']=='sell' else -1)*l['price']*l['quantity']*100 for l in fills.values()) if complete else None
    return dict(status=status(order.status),complete=complete,fills=fills,net_credit=credit,hedge_preview=t['initial_hedge_shares_per_lot']*t['quantity'] if complete else None)

def self_test():
    t=dict(quantity=1,initial_hedge_shares_per_lot=14,legs=[dict(symbol=s,side=side) for s,side in [('P702','buy'),('P739','sell'),('C739','sell'),('C776','buy')]])
    legs=[SimpleNamespace(symbol=l['symbol'],side=l['side'],filled_qty=1,filled_avg_price=p) for l,p in zip(t['legs'],[3.78,12.25,11.71,.88])]
    o=SimpleNamespace(status='filled',legs=legs)
    r=reconcile(o,t); assert r['complete'] and abs(r['net_credit']-1930)<1e-6 and r['hedge_preview']==14
    o.status='partially_filled'; assert not reconcile(o,t)['complete']
    o.status='filled'; o.legs=legs[:-1]; assert not reconcile(o,t)['complete']
    print('SELF TEST: full fill, partial fill, missing leg PASS. No broker access.')

def _main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--opra',action='store_true'); p.add_argument('--submit-paper',action='store_true'); p.add_argument('--self-test',action='store_true'); p.add_argument('--inspect-order'); a=p.parse_args()
    if a.self_test: self_test(); return
    if a.inspect_order:
        client=paper_client(); o=client.get_order_by_client_id(a.inspect_order); print(o); return
    t=fresh_ticket(a.opra)
    print('\n====== ORDER MANAGER ======')
    if t is None: print('BLOCKED / NO VALID TICKET / NO ORDER SUBMITTED'); return
    print(json.dumps(t,indent=2))
    if not a.submit_paper: print('PREVIEW ONLY / NO ORDER SUBMITTED'); return
    if not a.opra: raise ValueError('OPRA required')
    if input('Type SUBMIT PAPER to authorize this exact package: ')!='SUBMIT PAPER': print('Canceled'); return
    refreshed=fresh_ticket(True)
    if refreshed is None: raise ValueError('Revalidation failed')
    for k in ('ticket_id','quantity','legs','initial_hedge_shares_per_lot'):
        if refreshed[k]!=t[k]: raise ValueError('Ticket changed; rerun for approval')
    if refreshed['minimum_credit_per_share']<t['minimum_credit_per_share']: raise ValueError('Credit deteriorated; rerun')
    t=refreshed
    client=paper_client()
    from alpaca.trading.requests import LimitOrderRequest, OptionLegRequest, GetOrdersRequest
    from alpaca.trading.enums import OrderClass, OrderSide, TimeInForce, PositionIntent, QueryOrderStatus
    from alpaca.common.exceptions import APIError
    cid='fly-'+t['ticket_id']; lock=RUNTIME_DIR/(cid+'.attempt')
    try: client.get_order_by_client_id(cid)
    except APIError as e:
        if getattr(e,'status_code',None)!=404: raise
    else: raise ValueError('Client ID already exists; inspect existing order')
    if client.get_orders(filter=GetOrdersRequest(status=QueryOrderStatus.OPEN)): raise ValueError('Open orders detected')
    if set(l['symbol'] for l in t['legs']) & {p.symbol for p in client.get_all_positions()}: raise ValueError('Existing leg overlap')
    clock=client.get_clock()
    if not clock.is_open: raise ValueError('Market closed')
    validate(t)
    req=LimitOrderRequest(qty=t['quantity'],order_class=OrderClass.MLEG,time_in_force=TimeInForce.DAY,limit_price=-t['minimum_credit_per_share'],client_order_id=cid,legs=[OptionLegRequest(symbol=l['symbol'],ratio_qty=1,side=OrderSide.BUY if l['side']=='buy' else OrderSide.SELL,position_intent=PositionIntent.BUY_TO_OPEN if l['side']=='buy' else PositionIntent.SELL_TO_OPEN) for l in t['legs']])
    # Permanent attempt marker: uncertain network outcomes must never be blindly retried.
    with lock.open('x') as f: f.write(cid); f.flush(); os.fsync(f.fileno())
    log('submission_attempt',client_order_id=cid,ticket=t,account_id=str(client.get_account().id),positions_before=sorted((p.symbol,float(p.qty)) for p in client.get_all_positions()))
    try:
        validate(t); o=client.submit_order(order_data=req); log('submitted',client_order_id=cid,order_id=str(o.id))
        for _ in range(12):
            o=client.get_order_by_client_id(cid)
            if status(o.status) in TERMINAL: break
            time.sleep(2)
        if status(o.status) not in TERMINAL:
            client.cancel_order_by_id(o.id)
            for _ in range(10):
                time.sleep(1); o=client.get_order_by_client_id(cid)
                if status(o.status) in TERMINAL: break
        r=reconcile(o,t); log('reconciliation',client_order_id=cid,**r); print(json.dumps(r,indent=2))
        print('No stock order submitted. Confirm current positions and recalculate hedge before manual action.')
        if not r['complete']: print('Incomplete/unverified fill: inspect broker positions and order status before any further orders.')
    except Exception:
        log('uncertain_order_state',client_order_id=cid)
        print('Order state uncertain. Do not retry. Inspect:',cid); raise

def paper_client():
    from dotenv import load_dotenv
    from alpaca.trading.client import TradingClient
    load_dotenv(); key=os.getenv('ALPACA_API_KEY'); secret=os.getenv('ALPACA_SECRET_KEY')
    if not key or not secret: raise ValueError('Missing paper credentials')
    return TradingClient(key,secret,paper=True)

def main():
    import sys
    from equity_derivatives.live.live_execution_interlock import submission_guard
    if '--submit-paper' in sys.argv and '--self-test' not in sys.argv:
        with submission_guard('entry'):
            return _main()
    return _main()

if __name__=='__main__':
    try: main()
    except Exception as e: print('BLOCKED OR REVIEW REQUIRED:',e); sys.exit(1)
