"""Paper-only, manually approved SPY limit hedge. Preview is default.
Requires expanded_risk_update.zip modules. Never manages the legacy long straddle.
"""
import argparse
import hashlib
import json
import math
import time
from datetime import datetime, timezone
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR
from pathlib import Path
from equity_derivatives.paths import RUNTIME_DIR
from types import SimpleNamespace

BASE=RUNTIME_DIR
JOURNAL=BASE/'live_hedge_execution_journal.jsonl'
LOCK=BASE/'live_hedge_execution.pending'
TERMINAL={'filled','canceled','expired','rejected'}

def log(event, **fields):
    import os
    with JOURNAL.open('a',encoding='utf-8') as f:
        f.write(json.dumps(dict(at=datetime.now(timezone.utc).isoformat(),event=event,**fields),default=str,allow_nan=False)+'\n')
        f.flush(); os.fsync(f.fileno())

def fingerprint(positions):
    return sorted((p.symbol,float(p.qty)) for p in positions)

def managed_book(positions, records):
    # Only permit a book consisting entirely of reconciled new fly entries.
    # No exit allocation is inferred; a mismatch requires manual review.
    expected={}; seen=set()
    for r in records:
        if r.get('event')!='reconciliation' or r.get('complete') is not True: continue
        cid=r.get('client_order_id'); fills=r.get('fills',{})
        if not cid or cid in seen or len(fills)!=4: return False
        seen.add(cid)
        for s,v in fills.items():
            q=float(v['quantity']); side=v['side']
            if not math.isfinite(q) or q<=0 or not q.is_integer() or side not in ('buy','sell'): return False
            expected[s]=expected.get(s,0)+(q if side=='buy' else -q)
    actual={p.symbol:float(p.qty) for p in positions if p.symbol!='SPY'}
    return bool(actual) and actual=={s:q for s,q in expected.items() if q}

def order_limit(bid,ask,change):
    if not all(math.isfinite(x) for x in (bid,ask,change)) or not 0<bid<=ask or not change: raise ValueError('Invalid quote/change')
    return float(Decimal(str(ask if change>0 else bid)).quantize(Decimal('.01'),rounding=ROUND_CEILING if change>0 else ROUND_FLOOR))

def fill_report(order, requested, before, after):
    status=str(getattr(order.status,'value',order.status)).lower()
    filled=float(order.filled_qty or 0); price=float(order.filled_avg_price or 0)
    signed=math.copysign(filled,requested) if filled else 0
    verified=(status in TERMINAL and 0<=filled<=abs(requested) and filled.is_integer() and (not filled or math.isfinite(price) and price>0) and (status!='filled' or filled==abs(requested)) and abs(after-before-signed)<1e-8)
    return dict(status=status,filled_qty=filled,filled_avg_price=price,stock_before=before,stock_after=after,reconciled=verified)

def snapshot(opra):
    import pandas as pd
    from equity_derivatives.live.live_volatility_signal import NY,MAX_AGE,MAX_SKEW,MAX_SPREAD,quote_values
    from equity_derivatives.live.live_portfolio_risk import existing_book,HEDGE_LIMIT,BOOK_LIMIT,STOCK_COST
    from equity_derivatives.live.live_portfolio_hedging import exposures,hedge_plan
    from equity_derivatives.live.live_stress_model import expanded_grid,grid_loss,reserve,full_horizon,RISK_MODEL
    from equity_derivatives.live.live_order_manager import paper_client
    from alpaca.trading.requests import GetOrdersRequest
    from alpaca.trading.enums import QueryOrderStatus
    from alpaca.data.requests import StockLatestQuoteRequest,OptionLatestQuoteRequest
    from alpaca.data.enums import DataFeed,OptionsFeed
    from equity_derivatives.core.marketprice import client as stocks
    from equity_derivatives.core.options_data import client as options
    broker=paper_client(); a=broker.get_account(); positions=broker.get_all_positions()
    orders=broker.get_orders(filter=GetOrdersRequest(status=QueryOrderStatus.OPEN)); clock=broker.get_clock()
    sq=quote_values(stocks.get_stock_latest_quote(StockLatestQuoteRequest(symbol_or_symbols='SPY',feed=DataFeed.SIP if opra else DataFeed.IEX))['SPY'])
    syms=[p.symbol for p in positions if p.symbol!='SPY']
    raw=options.get_option_latest_quote(OptionLatestQuoteRequest(symbol_or_symbols=syms,feed=OptionsFeed.OPRA if opra else OptionsFeed.INDICATIVE)) if syms else {}
    now=pd.Timestamp.now(tz='UTC'); today=now.tz_convert(NY).tz_localize(None).normalize()
    spot=sq['mid']; legs,shares,stamps,_=existing_book(positions,raw,spot,today)
    plan=hedge_plan(sum(l['delta'] for l in exposures(legs,spot)),shares); change=plan['adjustment']; target=plan['target_shares']
    nav=float(a.equity); bp=float(a.buying_power)
    if not all(math.isfinite(x) for x in (nav,bp)) or nav<=0 or bp<0: raise ValueError('Invalid account')
    stamps=[sq['timestamp']]+stamps; ages=[(now-t).total_seconds() for t in stamps]
    quotes=[sq]+[quote_values(raw[s]) for s in syms]
    limit=order_limit(sq['bid'],sq['ask'],change) if change else None
    friction=abs(change)*(abs(limit-spot)+spot*STOCK_COST) if change else 0.
    before=reserve(legs,spot,shares,expanded_grid); after=reserve(legs,spot,target,expanded_grid)+friction
    joint_before=grid_loss(expanded_grid(legs,spot,shares)); joint_after=grid_loss(expanded_grid(legs,spot,target))+friction
    path=BASE/'live_order_manager_journal.jsonl'
    records=[json.loads(l) for l in path.read_text(encoding='utf-8').splitlines() if l.strip()] if path.exists() else []
    checks=dict(real_time_feeds=opra,market_open=bool(clock.is_open),fresh_quotes=all(-2<=x<=MAX_AGE for x in ages),synchronized_quotes=(max(stamps)-min(stamps)).total_seconds()<=MAX_SKEW,spreads_ok=all((q['ask']-q['bid'])/q['mid']<=MAX_SPREAD for q in quotes),managed_fly_book=managed_book(positions,records),no_open_orders=not orders,account_not_blocked=not bool(a.trading_blocked),full_stress_horizon=full_horizon(legs),hedge_notional_ok=abs(target)*spot<=nav*HEDGE_LIMIT,reserve_ok=after<=nav*BOOK_LIMIT,buying_power_estimate=abs(change)*(limit or spot)+friction<=bp,whole_stock_shares=shares.is_integer(),no_pending_attempt=not LOCK.exists())
    # Require joint stress not to increase for this experimental execution path.
    checks['joint_stress_not_increased']=joint_after<=joint_before+1e-8
    return dict(account_id=str(a.id),observed_at=str(now),risk_model=RISK_MODEL,positions=fingerprint(positions),plan=plan,limit=limit,nav=nav,standalone_before=before,standalone_after=after,joint_before=joint_before,joint_after=joint_after,checks=checks)

def qualifies(t):
    return bool(t['plan']['adjustment']) and bool(t['checks']) and all(v is True for v in t['checks'].values())

def same_approval(old,new):
    return qualifies(new) and all(old[k]==new[k] for k in ('account_id','positions','risk_model')) and old['plan']['adjustment']==new['plan']['adjustment'] and (new['limit']<=old['limit'] if new['plan']['adjustment']>0 else new['limit']>=old['limit'])

def execute(t):
    import os
    from equity_derivatives.live.live_order_manager import paper_client
    from alpaca.trading.requests import LimitOrderRequest,GetOrdersRequest
    from alpaca.trading.enums import OrderSide,TimeInForce,QueryOrderStatus
    broker=paper_client(); change=t['plan']['adjustment']; before=t['plan']['current_shares']
    if str(broker.get_account().id)!=t['account_id'] or fingerprint(broker.get_all_positions())!=t['positions'] or broker.get_orders(filter=GetOrdersRequest(status=QueryOrderStatus.OPEN)) or not broker.get_clock().is_open: raise ValueError('Account state changed')
    cid='hedge-'+hashlib.sha256((t['account_id']+t['observed_at']).encode()).hexdigest()[:24]
    request=LimitOrderRequest(symbol='SPY',qty=abs(change),side=OrderSide.BUY if change>0 else OrderSide.SELL,time_in_force=TimeInForce.DAY,limit_price=t['limit'],client_order_id=cid)
    with LOCK.open('x') as f:
        f.write(cid); f.flush(); os.fsync(f.fileno())
    log('submission_attempt',client_order_id=cid,ticket=t)
    try:
        order=broker.submit_order(order_data=request); log('submitted',client_order_id=cid,order_id=str(order.id))
        for _ in range(12):
            order=broker.get_order_by_client_id(cid)
            if str(getattr(order.status,'value',order.status)).lower() in TERMINAL: break
            time.sleep(2)
        if str(getattr(order.status,'value',order.status)).lower() not in TERMINAL:
            broker.cancel_order_by_id(order.id)
            for _ in range(10):
                time.sleep(1); order=broker.get_order_by_client_id(cid)
                if str(getattr(order.status,'value',order.status)).lower() in TERMINAL: break
        positions=broker.get_all_positions(); after=sum(float(p.qty) for p in positions if p.symbol=='SPY')
        result=fill_report(order,change,before,after)
        result['reconciled']=result['reconciled'] and [(s,q) for s,q in fingerprint(positions) if s!='SPY']==[(s,q) for s,q in t['positions'] if s!='SPY']
        log('reconciliation',client_order_id=cid,**result); print(json.dumps(result,indent=2))
        if result['reconciled']: LOCK.unlink()
        else: print('UNRESOLVED: retain pending marker; inspect broker order and positions before any further orders.')
    except Exception:
        log('uncertain_order_state',client_order_id=cid); print('DO NOT RETRY. Inspect broker order:',cid); raise

def self_test():
    assert order_limit(738.87,738.881,5)==738.89
    assert order_limit(738.879,738.89,-5)==738.87
    o=SimpleNamespace(status='filled',filled_qty=5,filled_avg_price=739)
    assert fill_report(o,-5,0,-5)['reconciled']
    assert not fill_report(o,-5,0,5)['reconciled']
    o.status='canceled'; o.filled_qty=2
    assert fill_report(o,5,0,2)['reconciled']
    assert not managed_book([SimpleNamespace(symbol='SPY261231C00741000',qty=1)],[])
    fills={s:dict(quantity=1,side=side) for s,side in [('P1','buy'),('P2','sell'),('C2','sell'),('C3','buy')]}
    assert managed_book([SimpleNamespace(symbol=s,qty=1 if v['side']=='buy' else -1) for s,v in fills.items()],[dict(event='reconciliation',complete=True,client_order_id='test',fills=fills)])
    print('SELF TEST PASS: limit rounding, full/partial fill, mismatch, managed book. No broker access.')

def _main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--self-test',action='store_true'); p.add_argument('--opra',action='store_true'); p.add_argument('--submit-paper',action='store_true'); a=p.parse_args()
    if a.self_test: self_test(); return
    t=snapshot(a.opra); print('====== HEDGE EXECUTION PREVIEW ======'); print(json.dumps(t,indent=2)); log('preview',ticket=t)
    if not qualifies(t): print('BLOCKED / NO HEDGE ORDER SUBMITTED'); return
    if not a.submit_paper: print('PREVIEW ONLY / NO ORDER SUBMITTED'); return
    if input('Type SUBMIT PAPER HEDGE to approve: ')!='SUBMIT PAPER HEDGE': print('Canceled'); return
    new=snapshot(True)
    if not same_approval(t,new): raise ValueError('Revalidation changed approved order')
    execute(new)

def main():
    import sys
    from equity_derivatives.live.live_execution_interlock import submission_guard
    if '--submit-paper' in sys.argv and '--self-test' not in sys.argv:
        with submission_guard('hedge'):
            return _main()
    return _main()

if __name__=='__main__':
    main()
