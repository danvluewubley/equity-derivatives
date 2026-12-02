"""Read-only paper-account risk snapshots. No trading or automatic liquidation."""
import argparse
import json
import math
import os
import time
import re
import pandas as pd
from equity_derivatives.live.live_volatility_signal import BASE, NY, MAX_AGE, MAX_SKEW, MAX_SPREAD, bsm, quote_values
from equity_derivatives.live.live_portfolio_risk import existing_book, stress_grid, loss, BOOK_LIMIT, HEDGE_LIMIT
from equity_derivatives.live.live_portfolio_hedging import exposures

from equity_derivatives.live.live_stress_model import expanded_grid, reserve, SPOT, IV, DAYS, IV_FLOOR
JOURNAL = BASE/'live_risk_monitor_journal.jsonl'


def self_test():
    legs=[dict(kind=k,strike=740,T=29/365,iv=.2,quantity=1) for k in ('C','P')]
    g=expanded_grid(legs,740,0)
    assert len(g)==168
    assert abs(g.query('spot_shock==0 and iv_shock==0 and days==0').stress_pnl.iloc[0])<1e-8
    assert g.query('spot_shock==0 and iv_shock==-.10 and days==7').stress_pnl.iloc[0]<0
    assert abs(loss(expanded_grid([],740,-5))-740*.2*5)<1e-7
    assert len(expanded_grid([dict(legs[0],T=1/365)],740,0))==84
    assert reserve(legs,740,0,expanded_grid)>=loss(g)-1e-8
    print('SELF TEST PASS: 168 scenarios, volatility crush, time decay, stock signs, expiry truncation, reserves. No broker access.')


def snapshot(opra):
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
    account=broker.get_account(); holdings=broker.get_all_positions(); clock=broker.get_clock()
    orders=broker.get_orders(filter=GetOrdersRequest(status=QueryOrderStatus.OPEN))
    nav=float(account.equity); previous=float(account.last_equity)
    if not all(math.isfinite(x) and x>0 for x in (nav,previous)): raise ValueError('Invalid account equity')
    sq=quote_values(stocks.get_stock_latest_quote(StockLatestQuoteRequest(symbol_or_symbols='SPY',feed=DataFeed.SIP if opra else DataFeed.IEX))['SPY'])
    syms=[p.symbol for p in holdings if p.symbol!='SPY']
    raw=options.get_option_latest_quote(OptionLatestQuoteRequest(symbol_or_symbols=syms,feed=OptionsFeed.OPRA if opra else OptionsFeed.INDICATIVE)) if syms else {}
    now=pd.Timestamp.now(tz='UTC'); today=now.tz_convert(NY).tz_localize(None).normalize(); spot=sq['mid']
    legs,shares,stamps,slots=existing_book(holdings,raw,spot,today)
    quotes=[sq]+[quote_values(raw[s]) for s in syms]; stamps=[sq['timestamp']]+stamps
    ages=[(now-t).total_seconds() for t in stamps]; skew=(max(stamps)-min(stamps)).total_seconds()
    rows=exposures(legs,spot); greeks={k:sum(l[k] for l in rows) for k in ('delta','gamma','vega','theta')}; greeks['net_delta']=greeks['delta']+shares
    old=stress_grid(legs,spot,shares); grid=expanded_grid(legs,spot,shares)
    joint=loss(grid); standalone=reserve(legs,spot,shares,expanded_grid); oldreserve=reserve(legs,spot,shares,stress_grid)
    worst=grid.loc[grid.stress_pnl.idxmin()].to_dict(); dtes=[round(l['T']*365) for l in legs]
    # Drawdown only from previously observed broker NAVs; external flows not adjusted.
    peak=nav
    if JOURNAL.exists():
        with JOURNAL.open(encoding='utf-8') as f:
            for line in f:
                try:
                    rec=json.loads(line)
                    if rec.get('account_id')==str(account.id): peak=max(peak,float(rec['nav']))
                except (ValueError,KeyError,TypeError): continue
    checks=dict(real_time_feeds=opra,market_open=bool(clock.is_open),fresh_quotes=all(-2<=a<=MAX_AGE for a in ages),synchronized_quotes=skew<=MAX_SKEW,spreads_ok=all((q['ask']-q['bid'])/q['mid']<=MAX_SPREAD for q in quotes),no_open_orders=not orders,account_not_blocked=not bool(account.trading_blocked))
    alerts=[]
    if standalone>nav*BOOK_LIMIT: alerts.append('EXPANDED STANDALONE RESERVE ABOVE 5% NAV')
    if abs(shares)*spot>nav*HEDGE_LIMIT: alerts.append('STOCK NOTIONAL ABOVE 50% NAV')
    if abs(greeks['net_delta'])>=5: alerts.append('DELTA REVIEW: absolute delta >= 5 shares')
    if dtes and min(dtes)<=7: alerts.append('EXPIRATION REVIEW: <= 7 calendar days')
    if any(l['quantity']<0 for l in legs): alerts.append('SHORT OPTION ASSIGNMENT EXPOSURE: review separately')
    if len(grid)<168: alerts.append('STRESS HORIZONS TRUNCATED AT FIRST EXPIRATION')
    if not all(checks.values()): alerts.append('UNVERIFIED SNAPSHOT: data/account checks failed')
    print('\n====== BOOK RISK SNAPSHOT ======')
    print(f'Equity: ${nav:,.2f} | Daily equity change: ${nav-previous:,.2f} | Observed NAV drawdown: {(nav/peak-1)*100:.3f}%')
    print(f'SPY: {spot:.2f} | Shares: {shares:g} | Holdings: {len(holdings)} | Open orders: {len(orders)} | Conservative slots: {slots}')
    print({k:round(v,4) for k,v in greeks.items()})
    print('\n====== EXPANDED STRESS RISK ======')
    print(f'Scenarios: {len(grid)} / 168 | Original joint loss: ${loss(old):,.2f} | Expanded joint loss: ${joint:,.2f}')
    print(f'Original standalone reserve: ${oldreserve:,.2f} | Expanded standalone reserve: ${standalone:,.2f} | Budget: ${nav*BOOK_LIMIT:,.2f}')
    print('Worst joint scenario:',worst)
    print(grid.groupby(['days']).stress_pnl.min().rename('worst_pnl').round(2).to_string())
    print('\n====== MONITOR CHECKS AND ALERTS ======')
    for k,v in checks.items(): print(f'{k}: {"PASS" if v else "FAIL"}')
    for msg in alerts: print('ALERT:',msg)
    print('Read-only / no order submitted. Model stress is not maximum loss.')
    record=dict(observed_at=str(now),account_id=str(account.id),nav=nav,daily_equity_change=nav-previous,observed_drawdown_pct=(nav/peak-1)*100,spot=spot,shares=shares,greeks=greeks,original_joint=loss(old),expanded_joint=joint,original_reserve=oldreserve,expanded_reserve=standalone,worst_scenario=worst,scenario_count=len(grid),checks=checks,alerts=alerts,orders_enabled=False)
    with JOURNAL.open('a',encoding='utf-8') as f: f.write(json.dumps(record,allow_nan=False,default=str)+'\n')
    grid.to_csv(BASE/'live_risk_monitor_scenarios.csv',index=False)


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--opra',action='store_true'); p.add_argument('--self-test',action='store_true'); p.add_argument('--watch',action='store_true'); p.add_argument('--interval',type=int,default=300); a=p.parse_args()
    if a.self_test: self_test(); return
    if a.interval<60: p.error('Interval must be at least 60 seconds')
    while True:
        try: snapshot(a.opra)
        except Exception as e:
            print(f'RISK SNAPSHOT UNAVAILABLE: {type(e).__name__}: {e}. No orders submitted.',flush=True)
            if not a.watch: raise SystemExit(1)
        if not a.watch: return
        time.sleep(a.interval)

if __name__=='__main__':
    try: main()
    except KeyboardInterrupt: print('\nMonitor stopped. No orders submitted.')
