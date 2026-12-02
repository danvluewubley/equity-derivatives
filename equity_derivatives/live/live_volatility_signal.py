"""Read-only prospective SPY volatility signal. Never submits orders.
Run near the regular equity session close; all other runs are previews.
"""
import argparse
import json
import math
import os
from pathlib import Path
from equity_derivatives.paths import RUNTIME_DIR

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import norm

BASE = RUNTIME_DIR
TICKER = 'SPY'
TRAIN = 756
HORIZON = 21
MIN_EDGE = .05
R, Q = .04, .012
MAX_AGE = 120  # seconds; indicative previews may need a longer limit
MAX_SKEW = 60
MAX_SPREAD = .05
NY = 'America/New_York'


def bsm(S, K, T, vol, kind):
    d1 = (math.log(S/K)+(R-Q+vol*vol/2)*T)/(vol*math.sqrt(T))
    d2 = d1-vol*math.sqrt(T)
    if kind == 'C':
        return S*math.exp(-Q*T)*norm.cdf(d1)-K*math.exp(-R*T)*norm.cdf(d2)
    return K*math.exp(-R*T)*norm.cdf(-d2)-S*math.exp(-Q*T)*norm.cdf(-d1)


def straddle_iv(price, S, K, T):
    if not all(np.isfinite(x) and x > 0 for x in (price,S,K,T)):
        raise ValueError('Invalid straddle pricing input')
    return float(brentq(lambda v: bsm(S,K,T,v,'C')+bsm(S,K,T,v,'P')-price, .0001, 5.))


def forecast(returns):
    from arch import arch_model
    if len(returns) != TRAIN or not np.isfinite(returns).all():
        raise ValueError('Expected exactly 756 valid daily returns')
    fit = arch_model(returns*100, mean='Zero', vol='GARCH', p=1,o=1,q=1,dist='normal').fit(disp='off')
    if fit.convergence_flag != 0:
        raise RuntimeError('GJR-GARCH fit did not converge')
    variance = fit.forecast(horizon=HORIZON, method='analytic', reindex=False).variance.iloc[-1].to_numpy()/10000
    if not np.isfinite(variance).all() or (variance <= 0).any():
        raise ValueError('Invalid conditional variance forecast')
    return float(np.sqrt(252*variance.mean()))


def symbol(expiry, kind, strike):
    return f'{TICKER}{expiry:%y%m%d}{kind}{int(round(strike*1000)):08d}'


def quote_values(quote):
    bid, ask = float(quote.bid_price), float(quote.ask_price)
    if not np.isfinite([bid,ask]).all() or bid <= 0 or ask < bid:
        raise ValueError('Missing or crossed quote')
    stamp = pd.Timestamp(quote.timestamp)
    if stamp.tzinfo is None:
        raise ValueError('Quote timestamp has no timezone')
    return {'bid':bid,'ask':ask,'mid':(bid+ask)/2,'timestamp':stamp.tz_convert('UTC')}


def main():
    import pandas_market_calendars as mcal
    from alpaca.data.requests import StockBarsRequest, StockLatestQuoteRequest, OptionLatestQuoteRequest
    from alpaca.data.enums import DataFeed, Adjustment, OptionsFeed
    from alpaca.data.timeframe import TimeFrame
    from equity_derivatives.core.marketprice import client as stocks
    from equity_derivatives.core.options_data import client as options

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--opra', action='store_true', help='Requires OPRA and live SIP entitlements')
    args = parser.parse_args()
    now = pd.Timestamp.now(tz='UTC')
    today = now.tz_convert(NY).tz_localize(None).normalize()
    cal = mcal.get_calendar('NYSE')
    schedule = cal.schedule(start_date=today-pd.Timedelta(days=1500), end_date=today+pd.Timedelta(days=60))
    # Historical protocol: forecast on D0, signal on D1, execution D2.
    # On a non-session use the most recent session for preview only.
    sessions = schedule.index.normalize()
    signal_date = sessions[sessions<=today][-1]
    forecast_date = sessions[sessions<signal_date][-1]
    next_session = sessions[sessions>signal_date][0]
    realization_date = sessions[sessions>forecast_date][HORIZON-1]
    expected = sessions[sessions<=forecast_date][-TRAIN-1:]
    start = expected[0].tz_localize(NY).tz_convert('UTC')
    end = (forecast_date+pd.Timedelta(days=1)).tz_localize(NY).tz_convert('UTC')
    def prices(adjustment, begin):
        frame = stocks.get_stock_bars(StockBarsRequest(symbol_or_symbols=TICKER,timeframe=TimeFrame.Day,start=begin.to_pydatetime(),end=end.to_pydatetime(),adjustment=adjustment,feed=DataFeed.SIP)).df
        if frame.empty:
            raise ValueError('No SIP daily history returned')
        close = frame.xs(TICKER,level='symbol')['close'].copy()
        close.index = pd.DatetimeIndex(close.index).tz_convert(NY).tz_localize(None).normalize()
        if close.index.has_duplicates:
            raise ValueError('Duplicate daily sessions')
        return close.sort_index()
    adjusted = prices(Adjustment.ALL,start).reindex(expected)
    if len(adjusted)!=TRAIN+1 or not np.isfinite(adjusted).all() or (adjusted<=0).any():
        raise ValueError('Incomplete adjusted SIP history; do not substitute IEX daily bars')
    raw = prices(Adjustment.RAW,forecast_date.tz_localize(NY).tz_convert('UTC'))
    ref = float(raw.loc[forecast_date])
    if not np.isfinite(ref) or ref<=0: raise ValueError('Invalid reference close')
    vol = forecast(np.log(adjusted/adjusted.shift()).dropna())
    # Match the historical whole-dollar strike and Friday-first expiry rule.
    K = math.floor(ref+.5)
    expiries = [d for d in sessions if 25 <= (d-signal_date).days <= 35 and d>=realization_date]
    if not expiries: raise ValueError('No calendar expiry candidate')
    expiry = min(expiries,key=lambda d:(d.weekday()!=4,abs((d-signal_date).days-30),d))
    symbols = [symbol(expiry,k,K) for k in ('C','P')]
    option_feed = OptionsFeed.OPRA if args.opra else OptionsFeed.INDICATIVE
    stock_feed = DataFeed.SIP if args.opra else DataFeed.IEX
    sq = quote_values(stocks.get_stock_latest_quote(StockLatestQuoteRequest(symbol_or_symbols=TICKER,feed=stock_feed))[TICKER])
    raw_quotes = options.get_option_latest_quote(OptionLatestQuoteRequest(symbol_or_symbols=symbols,feed=option_feed))
    legs = [quote_values(raw_quotes[s]) for s in symbols]
    observed = pd.Timestamp.now(tz='UTC')
    stamps = [sq['timestamp']]+[l['timestamp'] for l in legs]
    ages = [(observed-t).total_seconds() for t in stamps]
    skew = (max(stamps)-min(stamps)).total_seconds()
    close_time = schedule.loc[signal_date,'market_close']
    near_close = signal_date==today and close_time-pd.Timedelta(minutes=5)<=observed<=close_time
    T = (expiry-signal_date).days/365
    mid = straddle_iv(sum(l['mid'] for l in legs),sq['mid'],K,T)
    bid = straddle_iv(sum(l['bid'] for l in legs),sq['mid'],K,T)
    edge = mid-vol
    bid_edge = bid-vol
    checks = {
        'near_regular_close':bool(near_close),
        'fresh_quotes':bool(all(-2<=a<=MAX_AGE for a in ages)),
        'quote_synchrony':bool(skew<=MAX_SKEW),
        'center_spreads':bool(all((l['ask']-l['bid'])/l['mid']<=MAX_SPREAD for l in legs)),
        'mid_edge':bool(edge>=MIN_EDGE),
        'bid_edge':bool(bid_edge>=MIN_EDGE),
        'opra_and_sip_requested':bool(args.opra),
    }
    status = 'PASS CENTER SCREEN ONLY' if all(checks.values()) else 'PREVIEW / NO QUALIFIED CENTER SIGNAL'
    record = dict(observed_at=str(observed),forecast_date=str(forecast_date.date()),signal_date=str(signal_date.date()),planned_entry=str(next_session.date()),forecast_realization=str(realization_date.date()),expiration=str(expiry.date()),training_returns=TRAIN,forecast_volatility=vol,reference_close=ref,spot=sq['mid'],strike=K,call_symbol=symbols[0],put_symbol=symbols[1],call_bid=legs[0]['bid'],call_ask=legs[0]['ask'],put_bid=legs[1]['bid'],put_ask=legs[1]['ask'],mid_iv=mid,bid_iv=bid,mid_edge=edge,bid_edge=bid_edge,stock_feed=stock_feed.value,option_feed=option_feed.value,quote_ages_seconds=ages,quote_skew_seconds=skew,quote_timestamps=[str(t) for t in stamps],checks=checks,status=status,orders_enabled=False)
    print('\n====== LIVE GJR-GARCH FORECAST ======')
    print(f'Forecast origin: {forecast_date.date()} | Signal session: {signal_date.date()} | Planned entry: {next_session.date()}')
    print(f'Training returns: {TRAIN} | Horizon: {HORIZON} | Forecast: {vol:.2%}')
    print('\n====== CENTER STRADDLE SIGNAL ======')
    print(f'SPY: {sq["mid"]:.2f} | Reference close: {ref:.2f} | Strike: {K} | Expiry: {expiry.date()}')
    print(f'Call: {symbols[0]} | Put: {symbols[1]}')
    print(f'Mid IV: {mid:.2%} | Bid IV: {bid:.2%} | Mid edge: {edge*100:+.2f} pts | Bid edge: {bid_edge*100:+.2f} pts')
    print(f'Feeds: {stock_feed.value}/{option_feed.value} | Quote ages: {ages} | Skew: {skew:.1f}s')
    print('\n====== SIGNAL CHECKS ======')
    for key, ok in checks.items(): print(f'{key}: {"PASS" if ok else "FAIL"}')
    print(status)
    print('Read-only. No wing, portfolio risk, buying power or execution approval yet.')
    with (BASE/'live_signal_journal.jsonl').open('a',encoding='utf-8') as f:
        f.write(json.dumps(record,allow_nan=False)+'\n')


if __name__=='__main__':
    try:
        main()
    except Exception as exc:
        print(f'NO SIGNAL: {type(exc).__name__}: {exc}')
        raise SystemExit(1)
