"""Read-only paper exit review. Never submits or cancels an order."""
import argparse
import json
import math
import re
from pathlib import Path
from equity_derivatives.paths import RUNTIME_DIR
from datetime import date, datetime, timezone
from collections import defaultdict

BASE = RUNTIME_DIR
JOURNAL = BASE / 'live_exit_review_journal.jsonl'


def parse_symbol(symbol):
    m = re.fullmatch(r'SPY(\d{6})([CP])(\d{8})', symbol)
    if not m:
        raise ValueError('Unsupported holding: ' + symbol)
    return datetime.strptime(m[1], '%y%m%d').date(), m[2], int(m[3])/1000


def classify(legs):
    if not legs or len({l['expiry'] for l in legs}) != 1:
        return 'Unreconciled'
    p = sorted((l['strike'], l['qty']) for l in legs if l['kind']=='P')
    c = sorted((l['strike'], l['qty']) for l in legs if l['kind']=='C')
    if len(p)==len(c)==1 and p==c and p[0][1]>0:
        return 'Long straddle'
    if len(p)==len(c)==2:
        (lo,n),(k,s)=p; (kc,sc),(hi,nc)=c
        if n>0 and n==nc==-s==-sc and k==kc and k-lo==hi-k and lo<k<hi:
            return 'Iron butterfly'
    return 'Unreconciled'


def economics(legs):
    entry=sum(100*l['qty']*l['entry'] for l in legs)
    mid=sum(100*l['qty']*(l['bid']+l['ask'])/2 for l in legs)
    side=sum(100*l['qty']*(l['bid'] if l['qty']>0 else l['ask']) for l in legs)
    fees=sum(abs(l['qty'])*.65 for l in legs)
    return dict(entry_signed=entry,mid_value=mid,liquidation_cash=side,option_pnl=side-entry-fees,estimated_exit_commission=fees)


def review_rules(kind,dte,holding_sessions,legacy_return):
    reasons=[]
    if dte<=0: reasons.append('EXPIRATION / settlement reconciliation required')
    if kind=='Long straddle':
        if dte<=14: reasons.append('Legacy DTE <= 14')
        if holding_sessions is not None and holding_sessions>=7: reasons.append('Legacy seven-session holding limit review')
        if legacy_return is not None:
            if legacy_return>=.30: reasons.append('Legacy profit threshold review')
            if legacy_return<=-.20: reasons.append('Legacy stop threshold review')
        # The original position manager remains authoritative for realized hedge P&L and exact counting.
    elif kind=='Iron butterfly':
        if dte<=1: reasons.append('Pre-expiration liquidation review (<=1 calendar day)')
    else: reasons.append('Unreconciled holdings: manual review only')
    return reasons


def self_test():
    e=date(2026,12,31)
    def leg(k,typ,q,entry,bid,ask): return dict(expiry=e,strike=k,kind=typ,qty=q,entry=entry,bid=bid,ask=ask)
    a=[leg(739,'P',1,12,13,14),leg(739,'C',1,12,10,11)]
    assert classify(a)=='Long straddle'
    assert abs(economics(a)['option_pnl']-(-101.3))<1e-8
    b=[leg(702,'P',1,4,2,3),leg(739,'P',-1,12,8,9),leg(739,'C',-1,12,8,9),leg(776,'C',1,1,.5,1)]
    assert classify(b)=='Iron butterfly' and abs(economics(b)['liquidation_cash']+1550)<1e-8
    assert classify(b[:-1])=='Unreconciled'
    assert review_rules('Long straddle',14,7,-.21) and review_rules('Iron butterfly',1,None,None)
    print('SELF TEST PASS: package recognition, signed liquidation, incomplete package, exit rules. No broker access.')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--self-test',action='store_true'); p.add_argument('--opra',action='store_true')
    p.add_argument('--legacy-entry',type=date.fromisoformat,help='Confirmed legacy long-straddle entry date; no inference from broker cost basis')
    a=p.parse_args()
    if a.self_test: self_test(); return
    import pandas as pd
    import pandas_market_calendars as mcal
    from equity_derivatives.live.live_volatility_signal import NY, MAX_AGE, MAX_SKEW, MAX_SPREAD, quote_values
    from equity_derivatives.live.live_order_manager import paper_client
    from alpaca.trading.requests import GetOrdersRequest
    from alpaca.trading.enums import QueryOrderStatus
    from alpaca.data.requests import StockLatestQuoteRequest, OptionLatestQuoteRequest
    from alpaca.data.enums import DataFeed, OptionsFeed
    from equity_derivatives.core.marketprice import client as stocks
    from equity_derivatives.core.options_data import client as options
    broker=paper_client(); account=broker.get_account(); positions=broker.get_all_positions(); clock=broker.get_clock()
    orders=broker.get_orders(filter=GetOrdersRequest(status=QueryOrderStatus.OPEN))
    syms=[x.symbol for x in positions if x.symbol!='SPY']
    for s in syms: parse_symbol(s)
    sq=quote_values(stocks.get_stock_latest_quote(StockLatestQuoteRequest(symbol_or_symbols='SPY',feed=DataFeed.SIP if a.opra else DataFeed.IEX))['SPY'])
    raw=options.get_option_latest_quote(OptionLatestQuoteRequest(symbol_or_symbols=syms,feed=OptionsFeed.OPRA if a.opra else OptionsFeed.INDICATIVE)) if syms else {}
    now=pd.Timestamp.now(tz='UTC'); today=now.tz_convert(NY).date()
    groups=defaultdict(list); quotes=[sq]; shares=0.; stock_preview=0.
    for x in positions:
        qty=float(x.qty); entry=float(x.avg_entry_price)
        if not math.isfinite(qty) or not math.isfinite(entry) or entry<=0: raise ValueError('Invalid broker quantity or basis')
        if x.symbol=='SPY':
            shares+=qty; stock_preview+=qty*((sq['bid'] if qty>0 else sq['ask'])-entry); continue
        expiry,kind,strike=parse_symbol(x.symbol)
        if not qty.is_integer() or qty==0: raise ValueError('Invalid option quantity')
        q=quote_values(raw[x.symbol]); quotes.append(q)
        groups[expiry].append(dict(symbol=x.symbol,expiry=expiry,kind=kind,strike=strike,qty=qty,entry=entry,bid=q['bid'],ask=q['ask']))
    stamps=[q['timestamp'] for q in quotes]; ages=[(now-t).total_seconds() for t in stamps]
    checks=dict(real_time_feeds=a.opra,market_open=bool(clock.is_open),fresh_quotes=all(-2<=x<=MAX_AGE for x in ages),synchronized_quotes=(max(stamps)-min(stamps)).total_seconds()<=MAX_SKEW,spreads_ok=all((q['ask']-q['bid'])/q['mid']<=MAX_SPREAD for q in quotes),no_open_orders=not orders,account_not_blocked=not bool(account.trading_blocked))
    print('====== EXIT PORTFOLIO ======'); print(f'Equity: ${float(account.equity):,.2f} | SPY: {sq["mid"]:.2f} | Shares: {shares:g} | Open orders: {len(orders)}')
    print(f'Stock open-position liquidation P&L estimate: ${stock_preview:,.2f} (not cumulative hedge P&L)')
    print('\n====== POSITION EXIT REVIEW ======'); reviews=[]
    for expiry,legs in sorted(groups.items()):
        kind=classify(legs); dte=(expiry-today).days; eco=economics(legs); held=None
        if kind=='Long straddle' and a.legacy_entry and a.legacy_entry<=today:
            held=max(0,len(mcal.get_calendar('NYSE').schedule(start_date=a.legacy_entry,end_date=today))-1)
        proxy=eco['option_pnl']/eco['entry_signed'] if kind=='Long straddle' and eco['entry_signed']>0 else None
        reasons=review_rules(kind,dte,held,proxy)
        if kind=='Long straddle': reasons.append('Use existing exit manager for exact cumulative hedge P&L and legacy rule decision')
        if any(l['qty']<0 for l in legs): reasons.append('Short option assignment / dividend exposure review')
        if kind=='Iron butterfly': reasons.append('Broker shape only; reconcile entry journal and fills before exit approval')
        rec=dict(structure=kind,expiry=str(expiry),dte=dte,holding_sessions_proxy=held,option_return_proxy=proxy,**eco,reasons=reasons,legs=[dict(symbol=l['symbol'],quantity=abs(l['qty']),side='sell_to_close' if l['qty']>0 else 'buy_to_close') for l in legs])
        reviews.append(rec); print(json.dumps(rec,indent=2))
    print('\n====== EXIT CHECKS ======')
    for k,v in checks.items(): print(f'{k}: {"PASS" if v else "FAIL"}')
    if not all(checks.values()): print('UNVERIFIED PREVIEW: no executable exit ticket')
    else: print('MANUAL REVIEW ONLY: no executable exit ticket')
    print('No stock hedge allocation inferred. No orders submitted. Existing exit manager remains authoritative.')
    with JOURNAL.open('a',encoding='utf-8') as f: f.write(json.dumps(dict(at=str(now),account_id=str(account.id),checks=checks,reviews=reviews,shares=shares,stock_open_pnl=stock_preview,orders_enabled=False),allow_nan=False)+'\n')

if __name__=='__main__':
    try: main()
    except Exception as e: raise SystemExit(f'EXIT REVIEW UNAVAILABLE: {e}. No orders submitted.')
