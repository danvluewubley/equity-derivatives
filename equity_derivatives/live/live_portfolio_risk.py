"""Read-only paper account risk preview. No order submission or position changes.
Uses latest live_structure_journal.jsonl; run live_iron_butterfly.py first.
"""
import argparse
import json
import math
import os
import re
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from equity_derivatives.live.live_volatility_signal import BASE, NY, MAX_AGE, MAX_SKEW, bsm, quote_values

from equity_derivatives.live.live_stress_model import expanded_grid, reserve, entry_risk, full_horizon, RISK_MODEL

SPOT_SHOCKS = (-.20,-.10,-.05,0,.05,.10,.20)
IV_SHOCKS = (0,.05,.10,.20)
TRADE_LIMIT, BOOK_LIMIT, HEDGE_LIMIT = .02,.05,.50
MAX_POSITIONS, MAX_CONTRACTS = 3,5
STOCK_COST = .00015


def stress_grid(legs, spot, shares):
    """legs: signed contracts, strike, kind, T, iv. Fixed stock hedge."""
    if not math.isfinite(spot) or spot <= 0: raise ValueError('Invalid spot')
    for l in legs:
        if not all(math.isfinite(float(l[k])) for k in ('quantity','strike','T','iv')) or min(l['strike'],l['T'],l['iv'])<=0:
            raise ValueError('Invalid leg inputs')
    def value(s,dv):
        return 100*sum(l['quantity']*bsm(s,l['strike'],l['T'],l['iv']+dv,l['kind']) for l in legs)
    base=value(spot,0)
    rows=[]
    for ds in SPOT_SHOCKS:
        for dv in IV_SHOCKS:
            shocked=spot*(1+ds)
            rows.append(dict(spot_shock=ds,iv_shock=dv,stress_pnl=float(value(shocked,dv)-base+shares*(shocked-spot))))
    return pd.DataFrame(rows)


def loss(grid):
    return max(0.,-float(grid.stress_pnl.min()))


def latest_structure():
    with (BASE/'live_structure_journal.jsonl').open(encoding='utf-8') as f:
        lines=[x for x in f if x.strip()]
    if not lines: raise ValueError('Empty structure journal')
    return json.loads(lines[-1])


def existing_book(positions, quotes, spot, today):
    legs=[]; shares=0.; stamps=[]; groups=set()
    for p in positions:
        s=p.symbol; qty=float(p.qty)
        if not math.isfinite(qty): raise ValueError('Invalid position quantity')
        if s=='SPY': shares+=qty; continue
        match=re.fullmatch(r'SPY(\d{6})([CP])(\d{8})',s)
        if not match: raise ValueError('Unsupported existing holding: '+s)
        expiry=pd.to_datetime(match[1],format='%y%m%d'); kind=match[2]; K=int(match[3])/1000
        T=(expiry-today).days/365
        if T<=0 or not qty.is_integer(): raise ValueError('Expired/same-day or fractional option: '+s)
        q=quote_values(quotes[s]); stamps.append(q['timestamp'])
        iv=float(brentq(lambda v:bsm(spot,K,T,v,kind)-q['mid'],.0001,5.))
        legs.append(dict(symbol=s,quantity=qty,strike=K,kind=kind,T=T,iv=iv))
        groups.add((str(expiry.date()),K))
    # Each expiry/strike group counts as a slot until a strategy journal can reconcile packages.
    # A pre-existing four-leg fly can count as three slots: deliberately conservative.
    return legs,shares,stamps,len(groups)+(1 if shares and not groups else 0)


def main():
    from dotenv import load_dotenv
    from alpaca.trading.client import TradingClient
    from alpaca.trading.requests import GetOrdersRequest
    from alpaca.trading.enums import QueryOrderStatus
    from alpaca.data.requests import StockLatestQuoteRequest, OptionLatestQuoteRequest
    from alpaca.data.enums import DataFeed, OptionsFeed
    from equity_derivatives.core.marketprice import client as stocks
    from equity_derivatives.core.options_data import client as options
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--opra',action='store_true')
    args=parser.parse_args(); load_dotenv()
    key=os.getenv('ALPACA_API_KEY'); secret=os.getenv('ALPACA_SECRET_KEY')
    if not key or not secret: raise ValueError('Missing Alpaca credentials')
    trading=TradingClient(key,secret,paper=True)
    account=trading.get_account(); positions=trading.get_all_positions()
    orders=trading.get_orders(filter=GetOrdersRequest(status=QueryOrderStatus.OPEN))
    nav=float(account.equity); bp=float(account.buying_power)
    obp_raw=getattr(account,'options_buying_power',None)
    obp=float(obp_raw) if obp_raw is not None else None
    if not np.isfinite([nav,bp]).all() or nav<=0: raise ValueError('Invalid account equity or buying power')
    rec=latest_structure(); spot=float(rec['spot']); metrics=rec['metrics']
    now=pd.Timestamp.now(tz='UTC'); today=now.tz_convert(NY).tz_localize(None).normalize()
    T=(pd.Timestamp(rec['expiration'])-today).days/365
    proposed=[dict(l,T=T) for l in rec['legs']]
    hedge=int(metrics['initial_hedge_shares']); width=float(rec['wing_width'])
    if len(proposed)!=4 or sorted(l['quantity'] for l in proposed)!=[-1,-1,1,1]: raise ValueError('Unexpected structure')
    original_grid=stress_grid(proposed,spot,hedge)
    grid,unit_loss=entry_risk(proposed,spot,hedge,metrics,STOCK_COST)
    original_unit=max(loss(original_grid)-float(grid.entry_adjusted_pnl.iloc[0]-grid.stress_pnl.iloc[0]),float(metrics['max_option_loss']))
    print('\n====== PAPER ACCOUNT ======')
    print(f'Equity: ${nav:,.2f} | Buying power: ${bp:,.2f} | Options buying power: {obp}')
    print(f'Existing holdings: {len(positions)} | Open orders: {len(orders)}')
    for p in positions: print(f'  {p.symbol}: {p.qty}')
    print('\n====== PROPOSED POSITION STRESS ======')
    print(grid.groupby(['spot_shock','iv_shock']).entry_adjusted_pnl.min().unstack().round(2).to_string())
    print(f'Original 28-scenario reserve: ${original_unit:,.2f} | Expanded scenarios: {len(grid)}/168 (worst across time horizons)')
    print(f'One-lot stress reserve: ${unit_loss:,.2f} | Position budget: ${nav*TRADE_LIMIT:,.2f}')
    # Reprice existing positions against the candidate spot; require fresh synchronized quotes for qualification.
    book_ok=False; book_loss=None; shares=0.; slots=MAX_POSITIONS; book_error=None; stamps=[]; legs=[]; original_book_loss=None
    try:
        syms=[p.symbol for p in positions if p.symbol!='SPY']
        raw=options.get_option_latest_quote(OptionLatestQuoteRequest(symbol_or_symbols=syms,feed=OptionsFeed.OPRA if args.opra else OptionsFeed.INDICATIVE)) if syms else {}
        legs,shares,stamps,slots=existing_book(positions,raw,spot,today)
        # Conservative sum of individual option leg and stock losses: no offset credit.
        original_book_loss=reserve(legs,spot,shares,stress_grid)
        book_loss=reserve(legs,spot,shares,expanded_grid)
        book_ok=True
    except Exception as e: book_error=f'{type(e).__name__}: {e}'
    now=pd.Timestamp.now(tz='UTC')
    age=(now-pd.Timestamp(rec['observed_at'])).total_seconds()
    candidate_stamps=[pd.Timestamp(l['timestamp']) for l in proposed]
    # The original structure records stock age rather than its timestamp.
    candidate_stamps.append(pd.Timestamp(rec['observed_at'])-pd.Timedelta(seconds=float(rec['quote_ages_seconds'][0])))
    all_stamps=candidate_stamps+stamps
    fresh=all(-2<=(now-t).total_seconds()<=MAX_AGE for t in all_stamps)
    sync=(max(all_stamps)-min(all_stamps)).total_seconds()<=MAX_SKEW
    options_bp_ok=obp is not None and math.isfinite(obp) and obp>=0
    checks=dict(structure_pass=bool(rec['checks']) and all(rec['checks'].values()),
        journal_recent=0<=age<=MAX_AGE, fresh_quotes=fresh, quote_synchrony=sync,
        feeds=args.opra and rec['stock_feed']=='sip' and rec['option_feed']=='opra',
        expanded_full_horizon=full_horizon(proposed) and book_ok and full_horizon(legs),
        existing_book_priced=book_ok, no_open_orders=not orders,
        account_not_blocked=not bool(account.trading_blocked),
        options_buying_power_available=options_bp_ok)
    # Preview sizing uses conservative standalone reserve, no offsets or net hedge credit.
    limits=[]
    for n in range(1,MAX_CONTRACTS+1):
        hedge_notional=(abs(shares)+n*abs(hedge))*spot
        option_cash=n*float(metrics['max_option_loss'])
        limits.append(dict(contracts=n,trade_risk=n*unit_loss,
            book_risk=(book_loss+n*unit_loss) if book_ok else None,
            gross_hedge_notional=hedge_notional,
            trade_ok=n*unit_loss<=nav*TRADE_LIMIT,
            book_ok=book_ok and book_loss+n*unit_loss<=nav*BOOK_LIMIT,
            hedge_ok=hedge_notional<=nav*HEDGE_LIMIT,
            slot_ok=slots<MAX_POSITIONS,
            bp_ok=options_bp_ok and option_cash<=obp and option_cash+n*abs(hedge)*spot<=bp))
    capacity=max([r['contracts'] for r in limits if all(r[k] for k in ('trade_ok','book_ok','hedge_ok','slot_ok','bp_ok'))],default=0)
    qualified=capacity if all(checks.values()) else 0
    print('\n====== EXISTING BOOK RISK ======')
    print(f'Original standalone reserve: {original_book_loss}')
    print(f'Standalone stress reserve: {book_loss} | SPY shares: {shares} | Conservative occupied slots: {slots}')
    if book_error: print('Book pricing blocked:',book_error)
    print('\n====== POSITION SIZING ======')
    print(pd.DataFrame(limits).round(2).to_string(index=False))
    print(f'Illustrative capacity: {capacity} | Qualified contracts: {qualified}')
    print('\n====== RISK CHECKS ======')
    for k,v in checks.items(): print(f'{k}: {"PASS" if v else "FAIL"}')
    print('RISK SCREEN ONLY / NO ORDER SUBMITTED' if qualified else 'PREVIEW / NO QUALIFIED ORDER')
    print('Buying power is an estimate, not broker margin approval. Existing book reserve sums standalone losses; no netting benefit.')
    record=dict(risk_model=RISK_MODEL,scenario_count=len(grid),original_unit_stress=original_unit,original_book_stress=original_book_loss,observed_at=str(now),structure_observed_at=rec['observed_at'],nav=nav,buying_power=bp,options_buying_power=obp,unit_stress=unit_loss,existing_book_stress=book_loss,checks=checks,limits=limits,preview_capacity=capacity,qualified_contracts=qualified,orders_enabled=False)
    with (BASE/'live_risk_journal.jsonl').open('a',encoding='utf-8') as f: f.write(json.dumps(record,allow_nan=False,default=lambda x:x.item() if isinstance(x,np.generic) else str(x))+'\n')

if __name__=='__main__':
    try: main()
    except Exception as e:
        print(f'RISK BLOCKED: {type(e).__name__}: {e}'); raise SystemExit(1)
