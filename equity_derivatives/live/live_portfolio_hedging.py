"""Read-only SPY paper book hedge preview. Never sends orders.
Five-share absolute portfolio threshold is illustrative; existing strategy rules remain unchanged.
"""
import argparse
import json
import math
import os
import pandas as pd
from equity_derivatives.live.live_volatility_signal import BASE, NY, MAX_AGE, MAX_SKEW, MAX_SPREAD, R, Q, quote_values, bsm
from equity_derivatives.live.live_portfolio_risk import existing_book, stress_grid, loss, HEDGE_LIMIT, BOOK_LIMIT, STOCK_COST
from equity_derivatives.core.greeks import call_delta, put_delta, gamma, vega, call_theta, put_theta

from equity_derivatives.live.live_stress_model import expanded_grid

THRESHOLD = 5


def exposures(legs, spot):
    result=[]
    for l in legs:
        args=(spot,l['strike'],l['T'],R,l['iv'],Q)
        scale=100*l['quantity']
        result.append(dict(**l,delta=float(scale*(call_delta if l['kind']=='C' else put_delta)(*args)),
            gamma=float(scale*gamma(*args)),vega=float(scale*vega(*args)),
            theta=float(scale*(call_theta if l['kind']=='C' else put_theta)(*args))))
    return result


def hedge_plan(delta, shares):
    if not all(math.isfinite(x) for x in (delta,shares)):
        raise ValueError('Nonfinite delta or shares')
    net=delta+shares
    change=int(round(-net)) if abs(net)>=THRESHOLD else 0
    return dict(option_delta=delta,current_shares=shares,net_delta=net,
                target_shares=shares+change,adjustment=change,residual_delta=net+change)


def self_test():
    assert hedge_plan(5,-5)['adjustment']==0
    assert hedge_plan(-14.24,0)['adjustment']==14
    assert hedge_plan(10,-5)['adjustment']==-5
    assert hedge_plan(4.99,0)['adjustment']==0
    legs=[dict(symbol='C',quantity=1,strike=740,kind='C',T=30/365,iv=.2),dict(symbol='P',quantity=-1,strike=740,kind='C',T=30/365,iv=.2)]
    rows=exposures(legs,740)
    assert all(abs(sum(l[g] for l in rows))<1e-10 for g in ('delta','gamma','vega','theta'))
    print('SELF TEST PASS: threshold, signs, rounding, Greek offsets. No broker access.')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--opra',action='store_true'); p.add_argument('--self-test',action='store_true')
    a=p.parse_args()
    if a.self_test: self_test(); return
    from dotenv import load_dotenv
    from alpaca.trading.client import TradingClient
    from alpaca.trading.requests import GetOrdersRequest
    from alpaca.trading.enums import QueryOrderStatus
    from alpaca.data.requests import StockLatestQuoteRequest, OptionLatestQuoteRequest
    from alpaca.data.enums import DataFeed, OptionsFeed
    from equity_derivatives.core.marketprice import client as stocks
    from equity_derivatives.core.options_data import client as options
    load_dotenv(); key=os.getenv('ALPACA_API_KEY'); secret=os.getenv('ALPACA_SECRET_KEY')
    if not key or not secret: raise ValueError('Missing credentials')
    broker=TradingClient(key,secret,paper=True)
    account=broker.get_account(); positions=broker.get_all_positions()
    orders=broker.get_orders(filter=GetOrdersRequest(status=QueryOrderStatus.OPEN))
    clock=broker.get_clock()
    nav=float(account.equity); bp=float(account.buying_power)
    if not math.isfinite(nav) or nav<=0 or not math.isfinite(bp): raise ValueError('Invalid account values')
    sq=quote_values(stocks.get_stock_latest_quote(StockLatestQuoteRequest(symbol_or_symbols='SPY',feed=DataFeed.SIP if a.opra else DataFeed.IEX))['SPY'])
    spot=sq['mid']; syms=[p.symbol for p in positions if p.symbol!='SPY']
    raw=options.get_option_latest_quote(OptionLatestQuoteRequest(symbol_or_symbols=syms,feed=OptionsFeed.OPRA if a.opra else OptionsFeed.INDICATIVE)) if syms else {}
    now=pd.Timestamp.now(tz='UTC'); today=now.tz_convert(NY).tz_localize(None).normalize()
    legs,shares,stamps,_=existing_book(positions,raw,spot,today)
    rows=exposures(legs,spot)
    totals={g:sum(l[g] for l in rows) for g in ('delta','gamma','vega','theta')}
    plan=hedge_plan(totals['delta'],shares); change=plan['adjustment']; target=plan['target_shares']
    stamps=[sq['timestamp']]+stamps
    ages=[(now-t).total_seconds() for t in stamps]; skew=(max(stamps)-min(stamps)).total_seconds()
    quotes=[sq]+[quote_values(raw[s]) for s in syms]
    spreads=[(q['ask']-q['bid'])/q['mid'] for q in quotes]
    # Compare joint scenario risks, as well as the conservative standalone book reserve.
    current=loss(expanded_grid(legs,spot,shares)); proposed=loss(expanded_grid(legs,spot,target))
    option_reserve=sum(loss(expanded_grid([l],spot,0)) for l in legs)
    standalone_before=option_reserve+loss(expanded_grid([],spot,shares))
    standalone_after=option_reserve+loss(expanded_grid([],spot,target))
    cost=abs(change)*spot*STOCK_COST
    checks=dict(real_time_feeds=a.opra,market_open=bool(clock.is_open),fresh_quotes=all(-2<=x<=MAX_AGE for x in ages),
        synchronized_quotes=skew<=MAX_SKEW,spreads_ok=max(spreads)<=MAX_SPREAD,
        options_present=bool(legs),no_open_orders=not orders,account_not_blocked=not bool(account.trading_blocked),
        hedge_notional_ok=abs(target)*spot<=nav*HEDGE_LIMIT,
        reserve_ok=standalone_after+cost<=nav*BOOK_LIMIT,
        buying_power_estimate=abs(change)*spot+cost<=bp)
    print('\n====== PORTFOLIO GREEKS ======')
    print(f'SPY: {spot:.2f} | Equity: ${nav:,.2f} | Shares: {shares:g}')
    if rows: print(pd.DataFrame(rows)[['symbol','quantity','iv','delta','gamma','vega','theta']].round(4).to_string(index=False))
    print({k:round(v,4) for k,v in totals.items()})
    print('\n====== HEDGE PREVIEW ======')
    for k,v in plan.items(): print(f'{k}: {v:.4f}')
    print(f'Estimated hedge cost: ${cost:.2f} | Quote ages: {[round(x,1) for x in ages]} | Skew: {skew:.1f}s')
    print('\n====== HEDGE STRESS COMPARISON ======')
    print(f'Joint stress loss before/after: ${current:,.2f} / ${proposed:,.2f} (before execution costs)')
    print(f'Standalone reserve before/after: ${standalone_before:,.2f} / ${standalone_after+cost:,.2f}')
    print('\n====== HEDGE CHECKS ======')
    for k,v in checks.items(): print(f'{k}: {"PASS" if v else "FAIL"}')
    status='NO HEDGE NEEDED' if not change else 'HEDGE REVIEW ONLY' if all(checks.values()) else 'BLOCKED / PREVIEW ONLY'
    print(status+' / NO ORDER SUBMITTED')
    record=dict(observed_at=str(now),spot=spot,nav=nav,legs=rows,greeks=totals,plan=plan,checks=checks,status=status,
                joint_stress_before=current,joint_stress_after=proposed,standalone_before=standalone_before,standalone_after=standalone_after+cost,orders_enabled=False)
    with (BASE/'live_portfolio_hedge_journal.jsonl').open('a',encoding='utf-8') as f: f.write(json.dumps(record,allow_nan=False,default=str)+'\n')

if __name__=='__main__':
    try: main()
    except Exception as e:
        print(f'HEDGE BLOCKED: {type(e).__name__}: {e}'); raise SystemExit(1)
