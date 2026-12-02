"""Read-only four-leg preview using the latest live volatility signal journal.
Run live_volatility_signal.py first. Never submits orders.
"""
import argparse
import json
import math
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from equity_derivatives.live.live_volatility_signal import (BASE, TICKER, R, Q, NY, MIN_EDGE,
    MAX_AGE, MAX_SKEW, MAX_SPREAD, bsm, straddle_iv, symbol, quote_values)
from equity_derivatives.core.greeks import call_delta, put_delta, gamma, vega, call_theta, put_theta

WIDTH_PCT = .05
M = 100
OPTION_COST = 4 * (M * .05 + .65)  # entry only


def load_signal():
    with (BASE / 'live_signal_journal.jsonl').open(encoding='utf-8') as f:
        lines = [line for line in f if line.strip()]
    if not lines:
        raise ValueError('Signal journal is empty; run live_volatility_signal.py')
    return json.loads(lines[-1])


def leg_specs(K, expiry):
    width = max(1, math.floor(K * WIDTH_PCT + .5))
    if K <= width:
        raise ValueError('Invalid strike')
    specs = [('Wing put', 'P', K-width, 1), ('Center put', 'P', K, -1),
             ('Center call', 'C', K, -1), ('Wing call', 'C', K+width, 1)]
    return width, [dict(name=n, kind=k, strike=s, quantity=q,
                       symbol=symbol(expiry,k,s)) for n,k,s,q in specs]


def analyze_leg(spec, quote, S, T):
    K, kind, qty = spec['strike'], spec['kind'], spec['quantity']
    iv = float(brentq(lambda v: bsm(S,K,T,v,kind)-quote['mid'], .0001, 5.))
    args = (S,K,T,R,iv,Q)
    scale = qty*M
    return dict(**spec, **quote, iv=iv,
        relative_spread=(quote['ask']-quote['bid'])/quote['mid'],
        delta=scale*(call_delta if kind=='C' else put_delta)(*args),
        gamma=scale*gamma(*args), vega=scale*vega(*args),
        theta=scale*(call_theta if kind=='C' else put_theta)(*args))


def package_metrics(legs, width):
    mid_credit = -M*sum(l['quantity']*l['mid'] for l in legs)
    side_credit = -M*sum(l['quantity']*(l['ask'] if l['quantity']>0 else l['bid']) for l in legs)
    exposures = {g:float(sum(l[g] for l in legs)) for g in ('delta','gamma','vega','theta')}
    hedge = int(round(-exposures['delta']))
    return dict(mid_credit=mid_credit, side_credit=side_credit,
        estimated_entry_cost=OPTION_COST,
        max_option_profit=side_credit-OPTION_COST,
        max_option_loss=width*M-side_credit+OPTION_COST,
        initial_hedge_shares=hedge, residual_delta=exposures['delta']+hedge, **exposures)


def main():
    import pandas_market_calendars as mcal
    from alpaca.data.requests import StockLatestQuoteRequest, OptionLatestQuoteRequest
    from alpaca.data.enums import DataFeed, OptionsFeed
    from equity_derivatives.core.marketprice import client as stocks
    from equity_derivatives.core.options_data import client as options
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--opra',action='store_true',help='Request OPRA and SIP; requires entitlements')
    args=parser.parse_args()
    signal=load_signal()
    K=float(signal['strike']); expiry=pd.Timestamp(signal['expiration'])
    width,specs=leg_specs(K,expiry)
    sf=DataFeed.SIP if args.opra else DataFeed.IEX
    of=OptionsFeed.OPRA if args.opra else OptionsFeed.INDICATIVE
    sq=quote_values(stocks.get_stock_latest_quote(StockLatestQuoteRequest(symbol_or_symbols=TICKER,feed=sf))[TICKER])
    symbols=[l['symbol'] for l in specs]
    raw=options.get_option_latest_quote(OptionLatestQuoteRequest(symbol_or_symbols=symbols,feed=of))
    missing=[s for s in symbols if s not in raw]
    if missing: raise ValueError('Missing wing or center quote: '+', '.join(missing))
    quotes=[quote_values(raw[s]) for s in symbols]
    now=pd.Timestamp.now(tz='UTC'); today=now.tz_convert(NY).tz_localize(None).normalize()
    T=(expiry-today).days/365
    if T<=0: raise ValueError('Expired or same-day structure; run a fresh signal')
    S=sq['mid']; legs=[analyze_leg(l,q,S,T) for l,q in zip(specs,quotes)]
    metrics=package_metrics(legs,width)
    center=[l for l in legs if l['quantity']==-1]
    forecast=float(signal['forecast_volatility'])
    mid_iv=straddle_iv(sum(l['mid'] for l in center),S,K,T)
    bid_iv=straddle_iv(sum(l['bid'] for l in center),S,K,T)
    stamps=[sq['timestamp']]+[l['timestamp'] for l in legs]
    ages=[(now-t).total_seconds() for t in stamps]
    skew=(max(stamps)-min(stamps)).total_seconds()
    schedule=mcal.get_calendar('NYSE').schedule(start_date=today,end_date=today)
    near_close=False
    if not schedule.empty:
        close=schedule.iloc[0]['market_close']; near_close=close-pd.Timedelta(minutes=5)<=now<=close
    age_signal=(now-pd.Timestamp(signal['observed_at'])).total_seconds()
    checks=dict(signal_session_current=str(today.date())==signal['signal_date'],
        original_center_pass=bool(signal['checks']) and all(signal['checks'].values()),
        signal_recent=0<=age_signal<=MAX_AGE, near_regular_close=bool(near_close),
        fresh_quotes=all(-2<=a<=MAX_AGE for a in ages), quote_synchrony=skew<=MAX_SKEW,
        four_leg_spreads=all(l['relative_spread']<=MAX_SPREAD for l in legs),
        mid_edge=mid_iv-forecast>=MIN_EDGE, bid_edge=bid_iv-forecast>=MIN_EDGE,
        plausible_credit=0<metrics['side_credit']<width*M and 0<metrics['mid_credit']<width*M,
        positive_credit_after_entry_cost=metrics['max_option_profit']>0,
        opra_and_sip_requested=args.opra)
    checks={k:bool(v) for k,v in checks.items()}
    status='PASS STRUCTURE SCREEN ONLY' if all(checks.values()) else 'PREVIEW / NO QUALIFIED STRUCTURE'
    print('\n====== LIVE IRON BUTTERFLY LEGS ======')
    print(f'SPY: {S:.2f} | Expiry: {expiry.date()} | Center: {K:g} | Wings: {K-width:g}/{K+width:g}')
    print(pd.DataFrame(legs)[['name','symbol','quantity','bid','ask','iv','delta','gamma','vega','theta','relative_spread']].round(4).to_string(index=False))
    print('\n====== STRUCTURE ECONOMICS AND GREEKS ======')
    for key,val in metrics.items(): print(f'{key}: {val:.4f}')
    print(f'Forecast: {forecast:.2%} | Center mid edge: {(mid_iv-forecast)*100:+.2f} pts | Bid edge: {(bid_iv-forecast)*100:+.2f} pts')
    print(f'Quote ages (seconds): {[round(a,1) for a in ages]} | Skew: {skew:.1f}s')
    print('\n====== STRUCTURE CHECKS ======')
    for key,ok in checks.items(): print(f'{key}: {"PASS" if ok else "FAIL"}')
    print(status)
    print('Read-only. Option payoff limits exclude stock hedging, exit costs and assignment risk. No order submitted.')
    record=dict(observed_at=str(now), signal=signal, spot=S, expiration=str(expiry.date()),
        strike=K, wing_width=width, wing_width_pct=WIDTH_PCT, T=T, legs=[{**l,'timestamp':str(l['timestamp'])} for l in legs],
        metrics=metrics, checks=checks, status=status, orders_enabled=False,
        stock_feed=sf.value, option_feed=of.value, quote_ages_seconds=ages, quote_skew_seconds=skew)
    with (BASE/'live_structure_journal.jsonl').open('a',encoding='utf-8') as f:
        f.write(json.dumps(record,allow_nan=False,default=lambda x: x.item() if isinstance(x,np.generic) else str(x))+'\n')

if __name__=='__main__':
    try: main()
    except Exception as exc:
        print(f'NO STRUCTURE: {type(exc).__name__}: {exc}')
        raise SystemExit(1)
