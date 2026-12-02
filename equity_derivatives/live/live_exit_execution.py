"""Paper-only iron butterfly close. Preview default. Single fully reconciled fly only.
Never closes legacy straddles or stock. After an exit, reconcile remaining stock manually.
Requires expanded_risk_update and live_hedge_execution.
"""
import argparse
import hashlib
import json
import math
import os
import time
from datetime import datetime, timezone
from decimal import Decimal, ROUND_CEILING
from pathlib import Path
from equity_derivatives.paths import RUNTIME_DIR
from types import SimpleNamespace
from equity_derivatives.live.live_portfolio_exit import parse_symbol, classify

BASE=RUNTIME_DIR
JOURNAL=BASE/'live_exit_execution_journal.jsonl'
LOCK=BASE/'live_exit_execution.pending'
TERMINAL={'filled','canceled','expired','rejected','done_for_day'}

def log(event,**data):
    with JOURNAL.open('a',encoding='utf-8') as f:
        f.write(json.dumps(dict(at=datetime.now(timezone.utc).isoformat(),event=event,**data),allow_nan=False,default=str)+'\n')
        f.flush(); os.fsync(f.fileno())

def records(path):
    return [json.loads(l) for l in path.read_text(encoding='utf-8').splitlines() if l.strip()] if path.exists() else []

def fingerprint(positions):
    return sorted((p.symbol,float(p.qty)) for p in positions)

def identify(positions,entries,exits):
    # Restrict to one complete entry and exact option holdings. No inferred allocations.
    attempts={r.get('client_order_id'):r for r in entries if r.get('event')=='submission_attempt'}
    closed={r.get('entry_id') for r in exits if r.get('event')=='reconciliation' and r.get('complete') is True}
    active=[r for r in entries if r.get('event')=='reconciliation' and r.get('complete') is True and r.get('client_order_id') not in closed]
    if len(active)!=1: raise ValueError('Requires exactly one journal-confirmed open butterfly')
    r=active[0]; cid=r.get('client_order_id'); fills=r.get('fills',{})
    if not cid or cid not in attempts or len(fills)!=4: raise ValueError('Missing entry evidence')
    expected={}; legs=[]
    for symbol,v in fills.items():
        q=float(v['quantity']); price=float(v['price']); side=v['side']
        if not math.isfinite(q) or q<=0 or not q.is_integer() or not math.isfinite(price) or price<=0 or side not in ('buy','sell'): raise ValueError('Invalid entry fill')
        q=q if side=='buy' else -q
        expiry,kind,strike=parse_symbol(symbol)
        expected[symbol]=q; legs.append(dict(symbol=symbol,expiry=expiry,kind=kind,strike=strike,qty=q))
    actual={p.symbol:float(p.qty) for p in positions if p.symbol!='SPY'}
    if actual!=expected or classify(legs)!='Iron butterfly': raise ValueError('Holdings do not match single journal butterfly; legacy or other holdings protected')
    return cid,legs,attempts[cid]

def limit_debit(legs):
    # Positive = debit; negative = credit. Round upward to avoid overstating credit.
    values=[]
    for l in legs:
        bid,ask=float(l['bid']),float(l['ask'])
        if not math.isfinite(bid) or not math.isfinite(ask) or not 0<bid<=ask: raise ValueError('Invalid quote')
        values.append(Decimal(str(ask if l['qty']<0 else -bid)))
    debit=sum(values).quantize(Decimal('.01'),rounding=ROUND_CEILING)
    width=max(l['strike'] for l in legs)-min(l['strike'] for l in legs)
    if not 0<debit<=Decimal(str(width/2)): raise ValueError('Nonpositive or implausible package debit; manual review')
    return float(debit)

def reconcile(order,ticket,positions):
    status=str(getattr(order.status,'value',order.status)).lower()
    legs=getattr(order,'legs',None) or []
    fills={l.symbol:dict(side=str(getattr(l.side,'value',l.side)).lower(),quantity=float(l.filled_qty or 0),price=float(l.filled_avg_price or 0)) for l in legs}
    expected={l['symbol']:l['side'] for l in ticket['legs']}
    full=status=='filled' and len(legs)==4 and set(fills)==set(expected) and all(v['side']==expected[s] and v['quantity']==ticket['quantity'] and math.isfinite(v['price']) and v['price']>0 for s,v in fills.items())
    # Stock must be unchanged and all options gone.
    same_stock=all(s=='SPY' for s,q in fingerprint(positions)) and fingerprint(positions)==[(s,q) for s,q in ticket['positions'] if s=='SPY']
    complete=full and same_stock
    debit=sum((1 if v['side']=='buy' else -1)*v['quantity']*v['price']*100 for v in fills.values()) if full else None
    return dict(status=status,complete=complete,fills=fills,net_debit=debit,remaining_stock=[(s,q) for s,q in fingerprint(positions) if s=='SPY'])

def snapshot(opra,manual_review):
    import pandas as pd
    from equity_derivatives.live.live_order_manager import paper_client
    from equity_derivatives.live.live_volatility_signal import NY,MAX_AGE,MAX_SKEW,MAX_SPREAD,quote_values
    from alpaca.trading.requests import GetOrdersRequest
    from alpaca.trading.enums import QueryOrderStatus
    from alpaca.data.requests import OptionLatestQuoteRequest,StockLatestQuoteRequest
    from alpaca.data.enums import OptionsFeed,DataFeed
    from equity_derivatives.core.options_data import client as options
    from equity_derivatives.core.marketprice import client as stocks
    b=paper_client(); account=b.get_account(); positions=b.get_all_positions()
    entry_id,legs,attempt=identify(positions,records(BASE/'live_order_manager_journal.jsonl'),records(JOURNAL))
    # Older entry logs do not bind an account ID: verify order on this broker account.
    entry=b.get_order_by_client_id(entry_id)
    entry_legs=getattr(entry,'legs',None) or []
    original={l['symbol']:('buy' if l['qty']>0 else 'sell',abs(l['qty'])) for l in legs}
    verified=str(getattr(entry.status,'value',entry.status)).lower()=='filled' and len(entry_legs)==4 and {l.symbol:(str(getattr(l.side,'value',l.side)).lower(),float(l.filled_qty or 0)) for l in entry_legs}==original
    if not verified: raise ValueError('Entry not verified on current paper account')
    syms=[l['symbol'] for l in legs]
    raw=options.get_option_latest_quote(OptionLatestQuoteRequest(symbol_or_symbols=syms,feed=OptionsFeed.OPRA if opra else OptionsFeed.INDICATIVE))
    sq=quote_values(stocks.get_stock_latest_quote(StockLatestQuoteRequest(symbol_or_symbols='SPY',feed=DataFeed.SIP if opra else DataFeed.IEX))['SPY'])
    quotes=[sq]
    for l in legs:
        q=quote_values(raw[l['symbol']]); quotes.append(q); l.update(bid=q['bid'],ask=q['ask'])
    now=pd.Timestamp.now(tz='UTC'); today=now.tz_convert(NY).date(); dte=(legs[0]['expiry']-today).days
    stamps=[q['timestamp'] for q in quotes]; ages=[(now-t).total_seconds() for t in stamps]
    debit=limit_debit(legs)
    checks=dict(real_time_feeds=opra,market_open=bool(b.get_clock().is_open),fresh_quotes=all(-2<=x<=MAX_AGE for x in ages),synchronized_quotes=(max(stamps)-min(stamps)).total_seconds()<=MAX_SKEW,spreads_ok=all((q['ask']-q['bid'])/q['mid']<=MAX_SPREAD for q in quotes),no_open_orders=not b.get_orders(filter=GetOrdersRequest(status=QueryOrderStatus.OPEN)),account_not_blocked=not bool(account.trading_blocked),exit_review_due=0<=dte<=1 or (manual_review and dte>=0),no_pending_hedge=not (BASE/'live_hedge_execution.pending').exists(),no_pending_exit=not LOCK.exists())
    return dict(account_id=str(account.id),entry_id=entry_id,observed_at=str(now),positions=fingerprint(positions),quantity=int(abs(legs[0]['qty'])),maximum_debit=debit,dte=dte,legs=[dict(symbol=l['symbol'],side='sell' if l['qty']>0 else 'buy') for l in legs],checks=checks)

def qualifies(t): return bool(t['checks']) and all(v is True for v in t['checks'].values())

def same_approval(old,new):
    return qualifies(new) and all(old[k]==new[k] for k in ('account_id','entry_id','positions','quantity','legs')) and new['maximum_debit']<=old['maximum_debit']

def execute(t):
    from equity_derivatives.live.live_order_manager import paper_client
    from alpaca.trading.requests import LimitOrderRequest,OptionLegRequest,GetOrdersRequest
    from alpaca.trading.enums import OrderClass,OrderSide,TimeInForce,PositionIntent,QueryOrderStatus
    b=paper_client()
    if str(b.get_account().id)!=t['account_id'] or fingerprint(b.get_all_positions())!=t['positions'] or not b.get_clock().is_open or b.get_orders(filter=GetOrdersRequest(status=QueryOrderStatus.OPEN)): raise ValueError('Account state changed')
    cid='exit-'+hashlib.sha256((t['account_id']+t['entry_id']+t['observed_at']).encode()).hexdigest()[:24]
    request=LimitOrderRequest(qty=t['quantity'],order_class=OrderClass.MLEG,time_in_force=TimeInForce.DAY,limit_price=t['maximum_debit'],client_order_id=cid,legs=[OptionLegRequest(symbol=l['symbol'],ratio_qty=1,side=OrderSide.BUY if l['side']=='buy' else OrderSide.SELL,position_intent=PositionIntent.BUY_TO_CLOSE if l['side']=='buy' else PositionIntent.SELL_TO_CLOSE) for l in t['legs']])
    with LOCK.open('x') as f: f.write(cid); f.flush(); os.fsync(f.fileno())
    log('submission_attempt',client_order_id=cid,ticket=t)
    try:
        order=b.submit_order(order_data=request); log('submitted',client_order_id=cid,order_id=str(order.id))
        for _ in range(12):
            order=b.get_order_by_client_id(cid)
            if str(getattr(order.status,'value',order.status)).lower() in TERMINAL: break
            time.sleep(2)
        if str(getattr(order.status,'value',order.status)).lower() not in TERMINAL:
            b.cancel_order_by_id(order.id)
            for _ in range(10):
                time.sleep(1); order=b.get_order_by_client_id(cid)
                if str(getattr(order.status,'value',order.status)).lower() in TERMINAL: break
        result=reconcile(order,t,b.get_all_positions()); log('reconciliation',client_order_id=cid,entry_id=t['entry_id'],**result); print(json.dumps(result,indent=2))
        # Keep marker even on success: stock and lifecycle journal need separate reconciliation.
        print('REVIEW REQUIRED: pending marker retained. Reconcile stock and lifecycle before further orders. No stock order submitted.')
    except Exception:
        log('uncertain_order_state',client_order_id=cid); print('DO NOT RETRY; inspect broker order:',cid); raise

def self_test():
    syms=['SPY261231P00702000','SPY261231P00739000','SPY261231C00739000','SPY261231C00776000']; sides=['buy','sell','sell','buy']
    fills={s:dict(side=side,quantity=1,price=2) for s,side in zip(syms,sides)}
    pos=[SimpleNamespace(symbol=s,qty=1 if side=='buy' else -1) for s,side in zip(syms,sides)]
    entry=[dict(event='submission_attempt',client_order_id='test'),dict(event='reconciliation',client_order_id='test',complete=True,fills=fills)]
    _,legs,_=identify(pos,entry,[])
    for l in legs: l.update(bid=1 if l['qty']>0 else 9,ask=2 if l['qty']>0 else 10)
    assert limit_debit(legs)==18
    try: identify(pos[:-1],entry,[])
    except ValueError: pass
    else: raise AssertionError('Incomplete structure accepted')
    t=dict(quantity=1,positions=fingerprint(pos)+[('SPY',14)],legs=[dict(symbol=s,side='sell' if side=='buy' else 'buy') for s,side in zip(syms,sides)])
    o=SimpleNamespace(status='filled',legs=[SimpleNamespace(symbol=l['symbol'],side=l['side'],filled_qty=1,filled_avg_price=2) for l in t['legs']]); stock=[SimpleNamespace(symbol='SPY',qty=14)]
    assert reconcile(o,t,stock)['complete']; assert not reconcile(o,t,[])['complete']; o.status='partially_filled'; assert not reconcile(o,t,stock)['complete']
    print('SELF TEST PASS: recognition, debit, incomplete holdings, full/partial fill and stock reconciliation. No broker access.')

def _main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--self-test',action='store_true'); p.add_argument('--opra',action='store_true'); p.add_argument('--submit-paper',action='store_true'); p.add_argument('--manual-review',action='store_true',help='Explicit review of early exit; does not override quote or account checks'); a=p.parse_args()
    if a.self_test: self_test(); return
    print('====== EXIT EXECUTION PREVIEW ======')
    try: t=snapshot(a.opra,a.manual_review)
    except Exception as e: print('BLOCKED / NO EXIT ORDER SUBMITTED:',e); return
    print(json.dumps(t,indent=2)); log('preview',ticket=t)
    if not qualifies(t) or not a.submit_paper: print('NO EXIT ORDER SUBMITTED'); return
    if input('Type SUBMIT PAPER EXIT to approve: ')!='SUBMIT PAPER EXIT': return
    new=snapshot(True,a.manual_review)
    if not same_approval(t,new): raise ValueError('Revalidation changed approved exit')
    execute(new)

def main():
    import sys
    from equity_derivatives.live.live_execution_interlock import submission_guard
    if '--submit-paper' in sys.argv and '--self-test' not in sys.argv:
        with submission_guard('exit'):
            return _main()
    return _main()

if __name__=='__main__': main()
