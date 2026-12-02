"""Next-session paper order ticket, read-only. Never submits or hedges orders."""
import argparse
import json
import math
import hashlib
import pandas as pd
from equity_derivatives.live.live_volatility_signal import BASE, NY, TICKER, MAX_AGE, MAX_SKEW, MAX_SPREAD, MIN_EDGE, quote_values, straddle_iv
from equity_derivatives.live.live_iron_butterfly import leg_specs, analyze_leg, package_metrics
from equity_derivatives.live.live_portfolio_risk import (stress_grid, loss, existing_book, TRADE_LIMIT, BOOK_LIMIT,
                                 HEDGE_LIMIT, MAX_POSITIONS, MAX_CONTRACTS, STOCK_COST)

from equity_derivatives.live.live_stress_model import expanded_grid, reserve, entry_risk, full_horizon, RISK_MODEL

ENTRY_WINDOW_MIN = 15  # practical approximation to historical next-open execution


def latest_signal():
    with (BASE/'live_signal_journal.jsonl').open(encoding='utf-8') as f:
        rows = [json.loads(x) for x in f if x.strip()]
    if not rows:
        raise ValueError('Empty signal journal')
    return rows[-1]


def signal_checks(s, now, schedule):
    today = now.tz_convert(NY).tz_localize(None).normalize()
    origin = pd.Timestamp(s['signal_date'])
    planned = pd.Timestamp(s['planned_entry'])
    sessions = schedule.index
    following = sessions[sessions > origin]
    obs = pd.Timestamp(s['observed_at'])
    close = schedule.loc[origin,'market_close'] if origin in sessions else None
    opening = schedule.loc[today,'market_open'] if today in sessions else None
    expected = ('near_regular_close','fresh_quotes','quote_synchrony','center_spreads',
                'mid_edge','bid_edge','opra_and_sip_requested')
    return dict(original_signal_pass=all(s['checks'].get(k) is True for k in expected),
                original_feed=s.get('stock_feed')=='sip' and s.get('option_feed')=='opra',
                original_close_window=bool(close is not None and close-pd.Timedelta(minutes=5)<=obs<=close),
                planned_next_session=bool(len(following) and planned==following[0]),
                entry_session_current=bool(today==planned),
                entry_open_window=bool(opening is not None and opening<=now<=opening+pd.Timedelta(minutes=ENTRY_WINDOW_MIN)),
                original_edge=float(s['mid_edge'])>=MIN_EDGE and float(s['bid_edge'])>=MIN_EDGE)


def record(result):
    with (BASE/'live_execution_journal.jsonl').open('a',encoding='utf-8') as f:
        f.write(json.dumps(result,allow_nan=False,default=str)+'\n')


def show(checks):
    print('\n====== EXECUTION CHECKS ======')
    for k,v in checks.items(): print(f'{k}: {"PASS" if v else "FAIL"}')


def main():
    import pandas_market_calendars as mcal
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--opra',action='store_true')
    args=parser.parse_args()
    now=pd.Timestamp.now(tz='UTC'); today=now.tz_convert(NY).tz_localize(None).normalize()
    s=latest_signal()
    start=min(today,pd.Timestamp(s['signal_date']))-pd.Timedelta(days=7)
    schedule=mcal.get_calendar('NYSE').schedule(start_date=start,end_date=today+pd.Timedelta(days=7))
    checks=signal_checks(s,now,schedule)
    checks['live_feeds_requested']=args.opra
    result=dict(risk_model=RISK_MODEL,observed_at=str(now),signal_observed_at=s['observed_at'],checks=checks,
                qualified_contracts=0,orders_enabled=False)
    print('====== EXECUTION SIGNAL ======')
    print(f"Signal: {s['signal_date']} | Planned entry: {s['planned_entry']} | Today: {today.date()}")
    if not all(checks.values()):
        show(checks); record(result)
        print('BLOCKED / NO ORDER TICKET / NO ORDER SUBMITTED'); return
    # Only access broker and fresh market data after the frozen signal passes.
    import os
    from dotenv import load_dotenv
    from alpaca.trading.client import TradingClient
    from alpaca.trading.requests import GetOrdersRequest
    from alpaca.trading.enums import QueryOrderStatus
    from alpaca.data.requests import StockLatestQuoteRequest, OptionLatestQuoteRequest
    from alpaca.data.enums import DataFeed, OptionsFeed
    from equity_derivatives.core.marketprice import client as stocks
    from equity_derivatives.core.options_data import client as options
    load_dotenv(); key=os.getenv('ALPACA_API_KEY'); secret=os.getenv('ALPACA_SECRET_KEY')
    if not key or not secret: raise ValueError('Missing Alpaca credentials')
    trading=TradingClient(key,secret,paper=True)
    account=trading.get_account(); positions=trading.get_all_positions()
    orders=trading.get_orders(filter=GetOrdersRequest(status=QueryOrderStatus.OPEN))
    nav=float(account.equity); bp=float(account.buying_power)
    obp=float(account.options_buying_power or 0)
    if not all(math.isfinite(x) for x in (nav,bp,obp)) or nav<=0: raise ValueError('Invalid account values')
    K=float(s['strike']); expiry=pd.Timestamp(s['expiration']); T=(expiry-today).days/365
    if T<=0: raise ValueError('Invalid expiration')
    width,specs=leg_specs(K,expiry)
    symbols=[l['symbol'] for l in specs]
    existing_symbols=[p.symbol for p in positions if p.symbol!='SPY']
    sq=quote_values(stocks.get_stock_latest_quote(StockLatestQuoteRequest(symbol_or_symbols=TICKER,feed=DataFeed.SIP))[TICKER])
    raw=options.get_option_latest_quote(OptionLatestQuoteRequest(symbol_or_symbols=list(set(symbols+existing_symbols)),feed=OptionsFeed.OPRA))
    spot=sq['mid']; legs=[analyze_leg(l,quote_values(raw[l['symbol']]),spot,T) for l in specs]
    m=package_metrics(legs,width); hedge=m['initial_hedge_shares']
    book,shares,stamps,slots=existing_book(positions,raw,spot,today)
    now=pd.Timestamp.now(tz='UTC'); stamps=[sq['timestamp']]+[l['timestamp'] for l in legs]+stamps
    center=[l for l in legs if l['quantity']==-1]
    mid=straddle_iv(sum(l['mid'] for l in center),spot,K,T)
    bid=straddle_iv(sum(l['bid'] for l in center),spot,K,T)
    forecast=float(s['forecast_volatility'])
    checks.update(signal_checks(s,now,schedule))
    checks.update(fresh_quotes=all(-2<=(now-t).total_seconds()<=MAX_AGE for t in stamps),
                  quote_synchrony=(max(stamps)-min(stamps)).total_seconds()<=MAX_SKEW,
                  spreads=all(l['relative_spread']<=MAX_SPREAD for l in legs),
                  refreshed_mid_edge=mid-forecast>=MIN_EDGE,refreshed_bid_edge=bid-forecast>=MIN_EDGE,
                  credit_plausible=0<m['side_credit']<=m['mid_credit']<width*100 and m['max_option_profit']>0,
                  account_not_blocked=not bool(account.trading_blocked),no_open_orders=not orders,
                  no_existing_leg_overlap=not bool(set(symbols)&set(existing_symbols)))
    proposed=[dict(l,T=T) for l in legs]
    grid,unit=entry_risk(proposed,spot,hedge,m,STOCK_COST)
    book_risk=reserve(book,spot,shares,expanded_grid)
    checks['expanded_full_horizon']=len(grid)==168 and full_horizon(book)
    checks['existing_spreads']=all((quote_values(raw[s])['ask']-quote_values(raw[s])['bid'])/quote_values(raw[s])['mid']<=MAX_SPREAD for s in existing_symbols)
    capacity=0
    for n in range(1,MAX_CONTRACTS+1):
        cash=n*m['max_option_loss']
        if (n*unit<=nav*TRADE_LIMIT and book_risk+n*unit<=nav*BOOK_LIMIT and
            (abs(shares)+n*abs(hedge))*spot<=nav*HEDGE_LIMIT and slots<MAX_POSITIONS and
            cash<=obp and cash+n*abs(hedge)*spot<=bp): capacity=n
    checks['risk_capacity']=capacity>0
    show(checks)
    print('\n====== REFRESHED ENTRY RISK ======')
    print(f'Expanded scenarios: {len(grid)}/168')
    print(f'NAV: {nav:.2f} | Unit stress: {unit:.2f} | Existing reserve: {book_risk:.2f} | Capacity: {capacity}')
    result.update(scenario_count=len(grid),observed_at=str(now),checks=checks,unit_stress=unit,existing_book_stress=book_risk)
    if not all(checks.values()):
        record(result); print('BLOCKED / NO ORDER TICKET / NO ORDER SUBMITTED'); return
    ticket_id=hashlib.sha256(f"{s['signal_date']}|{expiry.date()}|{K}|5pct".encode()).hexdigest()[:20]
    # Round minimum credit up, never relax the observed side credit. Broker tick rules still need validation.
    credit=math.ceil((m['side_credit']/100-1e-9)*100)/100
    ticket=dict(risk_model=RISK_MODEL,ticket_id=ticket_id,quantity=capacity,minimum_credit_per_share=credit,
                legs=[dict(symbol=l['symbol'],side='buy' if l['quantity']>0 else 'sell',ratio_qty=1) for l in legs],
                initial_hedge_shares_per_lot=hedge,expiry=str(expiry.date()),spot=spot,
                expires_at=str(min(stamps)+pd.Timedelta(seconds=MAX_AGE)),
                paper_only=True,transmission_enabled=False)
    result.update(qualified_contracts=capacity,ticket=ticket)
    record(result)
    print('\n====== PAPER ORDER TICKET (PREVIEW) ======')
    print(json.dumps(ticket,indent=2))
    print('NO ORDER SUBMITTED. Revalidation required before future transmission.')

if __name__=='__main__':
    try: main()
    except Exception as exc:
        print(f'EXECUTION BLOCKED: {type(exc).__name__}: {exc}'); raise SystemExit(1)
