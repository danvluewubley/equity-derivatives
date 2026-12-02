"""Paired expiry-held SPY straddle / iron butterfly research. No orders."""
from pathlib import Path
from equity_derivatives.paths import DATA_DIR
import math
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import norm
import pandas_market_calendars as mcal
from equity_derivatives.historical.historical_options_backtest import (load_data, MIN_VOL_EDGE, STOCK_COST_BPS,
    OPTION_COST_PER_SHARE, OPTION_COMMISSION, CONTRACT_MULTIPLIER)
from equity_derivatives.historical.historical_options_data import (download_option_bars, download_stock_history,
    build_option_symbol)

BASE = DATA_DIR
WIDTHS = (0.02, 0.03, 0.05, 0.07)
POLICIES = ('Unhedged', 'Threshold 5', 'Daily')
R, Q = 0.04, 0.012
M = CONTRACT_MULTIPLIER
# Fixed before the comparison: use whole-dollar strike increments, symmetric wings.
# Missing contracts are audited, not replaced with strikes chosen using future data.


def positive(x):
    return np.isfinite(x) and x > 0


def bsm(S, K, T, iv, kind):
    d1 = (np.log(S/K) + (R-Q+iv*iv/2)*T)/(iv*np.sqrt(T))
    d2 = d1 - iv*np.sqrt(T)
    if kind == 'C':
        return S*np.exp(-Q*T)*norm.cdf(d1)-K*np.exp(-R*T)*norm.cdf(d2)
    return K*np.exp(-R*T)*norm.cdf(-d2)-S*np.exp(-Q*T)*norm.cdf(-d1)


def implied_iv(price, S, K, T, kind):
    if not all(positive(x) for x in (price, S, K, T)):
        return np.nan
    try:
        return brentq(lambda v: bsm(S,K,T,v,kind)-price, 0.0001, 5.0)
    except ValueError:
        return np.nan


def delta(S,K,T,iv,kind):
    if not all(positive(x) for x in (S,K,T,iv)):
        return np.nan
    d1 = (np.log(S/K)+(R-Q+iv*iv/2)*T)/(iv*np.sqrt(T))
    return np.exp(-Q*T)*(norm.cdf(d1)-(kind=='P'))


def intrinsic(S,K,kind):
    return max(S-K,0.) if kind=='C' else max(K-S,0.)


def sessions_between(start,end):
    return pd.DatetimeIndex(mcal.get_calendar('NYSE').schedule(
        start_date=start, end_date=end).index).normalize()


def bars(symbol,start,end,index):
    raw = download_option_bars(symbol,start,end)
    if raw.empty:
        return pd.DataFrame(index=index,columns=['open','close'],dtype=float)
    return raw[['open','close']].reindex(index)


def prepare_center(hist, expiry):
    """Keep existing center-leg observations; request only the missing tail."""
    signal = hist.iloc[0]
    start = pd.Timestamp(signal.date)
    idx = sessions_between(start,expiry)
    if len(idx)<3 or idx[0]!=start or idx[-1]!=expiry:
        raise ValueError('Invalid session calendar or expiry')
    cols = ['stock_open','stock_close','call_open','call_close','put_open','put_close']
    h = hist.set_index('date')[cols].copy()
    last = h.index.max()
    if last<expiry:
        tail_start = last+pd.Timedelta(days=1)
        tail_idx = idx[idx>last]
        s = download_stock_history(tail_start,expiry).reindex(tail_idx)
        extra = s[['open','close']].rename(columns={'open':'stock_open','close':'stock_close'})
        for leg in ('call','put'):
            b = bars(signal[f'{leg}_symbol'],tail_start,expiry,tail_idx)
            extra = extra.join(b.add_prefix(leg+'_'))
        h = pd.concat([h,extra])
    h = h.reindex(idx)
    if not all(positive(v) for v in h[['stock_open','stock_close']].to_numpy().ravel()):
        raise ValueError('Missing underlying session prices')
    K = float(signal.strike)
    h.loc[expiry,'call_close'] = intrinsic(h.loc[expiry,'stock_close'],K,'C')
    h.loc[expiry,'put_close'] = intrinsic(h.loc[expiry,'stock_close'],K,'P')
    return h


def add_wings(center,K,expiry,width_pct):
    width = max(1,math.floor(K*width_pct+0.5))
    low, high = K-width,K+width
    if low<=0:
        raise ValueError('Invalid lower strike')
    h = center.copy()
    for name, strike, kind in [('wing_put',low,'P'),('wing_call',high,'C')]:
        symbol = build_option_symbol('SPY',expiry,kind,strike)
        b = bars(symbol,h.index[0],expiry,h.index)
        h = h.join(b.add_prefix(name+'_'))
        h.loc[expiry,name+'_close'] = intrinsic(h.loc[expiry,'stock_close'],strike,kind)
    return h,width


def position_deltas(h,K,expiry,width):
    """Previous-close BSM delta; same-side center IV proxy for missing wing IV.
    Missing center IV uses the opposite center leg. If no center IV is available,
    the entire target is unavailable. Never impute traded prices.
    """
    values, proxy = [], []
    for date,row in h.iterrows():
        S = row.stock_close
        T = (expiry-date).days/365
        ci = implied_iv(row.call_close,S,K,T,'C')
        pi = implied_iv(row.put_close,S,K,T,'P')
        used = not (positive(ci) and positive(pi))
        if not positive(ci): ci = pi
        if not positive(pi): pi = ci
        d = -M*(delta(S,K,T,ci,'C')+delta(S,K,T,pi,'P'))
        if width:
            wi = implied_iv(row.wing_call_close,S,K+width,T,'C')
            wp = implied_iv(row.wing_put_close,S,K-width,T,'P')
            if not positive(wi): wi=ci; used=True
            if not positive(wp): wp=pi; used=True
            d += M*(delta(S,K+width,T,wi,'C')+delta(S,K-width,T,wp,'P'))
        values.append(d)
        proxy.append(used and np.isfinite(d))
    return pd.Series(values,index=h.index),pd.Series(proxy,index=h.index)


def stock_cost(shares,S):
    return abs(shares)*S*STOCK_COST_BPS/10000


def simulate(h,K,expiry,width,policy,deltas,proxy):
    """Signal close, next session open entry, lagged-delta hedge, expiry close."""
    legs = {'call':-1,'put':-1}
    if width: legs.update(wing_call=1,wing_put=1)
    entry = h.iloc[1]
    if not all(positive(h.iloc[0][leg+'_close']) for leg in legs):
        return None,[],'Missing signal close'
    if not all(positive(entry[leg+'_open']) for leg in legs):
        return None,[],'Missing entry open'
    if not np.isfinite(deltas.iloc[0]):
        return None,[],'Missing initial delta'
    credit = -M*sum(qty*entry[leg+'_open'] for leg,qty in legs.items())
    if credit<=0 or (width and credit>=M*width):
        return None,[],'Implausible entry credit (asynchronous bars)'
    # Fees are separate cash expenses; no assumed exit commission at settlement.
    opt_cost = len(legs)*(M*OPTION_COST_PER_SHARE+OPTION_COMMISSION)
    cash = credit-opt_cost
    shares = 0
    stock_fees = 0.
    turnover = rebalances = missed = 0
    records = []
    for i in range(1,len(h)):
        date,row = h.index[i],h.iloc[i]
        old_delta = deltas.iloc[i-1]
        if policy!='Unhedged':
            if np.isfinite(old_delta):
                threshold = 5 if policy=='Threshold 5' else 0
                change = int(np.rint(-old_delta))-shares
                if change and (i==1 or abs(old_delta+shares)>=threshold):
                    fee = stock_cost(change,row.stock_open)
                    cash -= change*row.stock_open+fee
                    stock_fees += fee
                    turnover += abs(change)
                    shares += change
                    rebalances += int(i>1)
            else:
                missed += 1
        # Option trade prices must be observed; only expiration is intrinsic.
        valid_mark = all((np.isfinite(row[leg+'_close']) and
                          (row[leg+'_close']>=0 if date==expiry else row[leg+'_close']>0))
                         for leg in legs)
        option_value = M*sum(qty*row[leg+'_close'] for leg,qty in legs.items()) if valid_mark else np.nan
        close_delta = deltas.iloc[i]+shares if np.isfinite(deltas.iloc[i]) else np.nan
        held = shares
        if date==expiry:
            fee = stock_cost(shares,row.stock_close)
            cash += shares*row.stock_close-fee
            stock_fees += fee
            turnover += abs(shares)
            shares=0
        pnl = cash+shares*row.stock_close+option_value if valid_mark else np.nan
        records.append(dict(date=date,pnl=pnl,close_delta=close_delta,
                            hedge_shares=held,proxy_iv=bool(proxy.iloc[i]),complete_mark=valid_mark))
    if h.index[-1]!=expiry or not np.isfinite(records[-1]['pnl']):
        return None,records,'Unresolved expiry'
    final_option_pnl=credit+option_value-opt_cost
    observed=np.r_[0.,[x['pnl'] for x in records if np.isfinite(x['pnl'])]]
    net=records[-1]['pnl']
    dd=np.array([x['close_delta'] for x in records],float)
    valid_delta=dd[np.isfinite(dd)]
    result=dict(entry_credit=credit,option_cost=opt_cost,stock_cost=stock_fees,
        option_only_pnl=final_option_pnl,net_pnl=net,
        hedge_pnl=net-final_option_pnl+stock_fees,
        option_max_loss=(width*M-credit+opt_cost if width else np.inf),
        turnover=turnover,rebalances=rebalances,missed_rebalances=missed,
        delta_sq_sum=np.sum(valid_delta**2),delta_count=len(valid_delta),
        max_abs_delta=np.max(np.abs(valid_delta)) if len(valid_delta) else np.nan,
        observed_drawdown=np.min(observed-np.maximum.accumulate(observed)),
        sessions=len(records),mark_count=len(observed)-1,
        proxy_delta_count=sum(x['proxy_iv'] for x in records))
    return result,records,None


def summarize(pairs,cohort):
    rows=[]
    for (w,p),g in pairs.groupby(['width_pct','policy'],sort=True):
        x=g.fly_pnl; y=g.straddle_pnl
        k=max(1,int(np.ceil(len(g)*.05)))
        rows.append(dict(sample=cohort,width_pct=w,policy=p,trades=len(g),
            mean_fly_pnl=x.mean(),mean_straddle_pnl=y.mean(),mean_difference=(x-y).mean(),
            fly_win_rate=100*(x>0).mean(),straddle_win_rate=100*(y>0).mean(),
            fly_worst=x.min(),straddle_worst=y.min(),fly_tail_5=x.nsmallest(k).mean(),
            straddle_tail_5=y.nsmallest(k).mean(),mean_net_credit=g.fly_credit.mean(),
            mean_option_max_loss=g.fly_option_max_loss.mean(),
            fly_worst_drawdown=g.fly_drawdown.min(),straddle_worst_drawdown=g.straddle_drawdown.min(),
            fly_rms_delta=np.sqrt(g.fly_delta_sq.sum()/g.fly_delta_count.sum()) if g.fly_delta_count.sum() else np.nan,
            straddle_rms_delta=np.sqrt(g.straddle_delta_sq.sum()/g.straddle_delta_count.sum()) if g.straddle_delta_count.sum() else np.nan,
            fly_mark_coverage=100*g.fly_mark_count.sum()/g.sessions.sum(),
            straddle_mark_coverage=100*g.straddle_mark_count.sum()/g.sessions.sum(),
            mean_fly_stock_cost=g.fly_stock_cost.mean(),mean_straddle_stock_cost=g.straddle_stock_cost.mean()))
    return pd.DataFrame(rows)


def main():
    df=load_data()
    cutoff=df.date.max()
    audit=[]; trades=[]; daily=[]; pairs=[]
    def log(tid,width,reason):
        audit.append(dict(trade_id=tid,width_pct=width,reason=reason))
    groups=list(df.groupby('trade_id',sort=False))
    selected=[]
    for tid,hist in groups:
        hist=hist.sort_values('date').reset_index(drop=True)
        s=hist.iloc[0]
        if str(s.valid_iv).lower()=='true' and s.straddle_iv_edge>=MIN_VOL_EDGE:
            selected.append((tid,hist))
    print(f'GJR short candidate signals: {len(selected)} | data cutoff: {cutoff.date()}')
    for n,(tid,hist) in enumerate(selected,1):
        s=hist.iloc[0]; K=float(s.strike); expiry=pd.Timestamp(s.expiration)
        print(f'{n}/{len(selected)} {tid}',flush=True)
        if expiry>cutoff:
            log(tid,np.nan,'Expiry beyond research data cutoff'); continue
        try:
            center=prepare_center(hist,expiry)
            cd,cp=position_deltas(center,K,expiry,0)
        except Exception as exc:
            log(tid,np.nan,f'Center data error: {exc}'); continue
        ref={}
        for policy in POLICIES:
            result,rec,error=simulate(center,K,expiry,0,policy,cd,cp)
            if error:
                log(tid,0,f'{policy}: {error}'); continue
            ref[policy]=result
            trades.append(dict(trade_id=tid,width_pct=0,wing_width=0,policy=policy,
                signal_date=s.date,entry_date=center.index[1],expiration=expiry,**result))
            daily.extend(dict(trade_id=tid,width_pct=0,policy=policy,**r) for r in rec)
        if len(ref)!=len(POLICIES): continue
        for w in WIDTHS:
            try:
                h,width=add_wings(center,K,expiry,w)
                ds,ps=position_deltas(h,K,expiry,width)
            except Exception as exc:
                log(tid,w,f'Wing data error: {exc}'); continue
            for policy in POLICIES:
                result,rec,error=simulate(h,K,expiry,width,policy,ds,ps)
                if error:
                    log(tid,w,f'{policy}: {error}'); continue
                b=ref[policy]
                trades.append(dict(trade_id=tid,width_pct=w,wing_width=width,policy=policy,
                    signal_date=s.date,entry_date=h.index[1],expiration=expiry,**result))
                daily.extend(dict(trade_id=tid,width_pct=w,policy=policy,**r) for r in rec)
                pairs.append(dict(trade_id=tid,width_pct=w,wing_width=width,policy=policy,
                    fly_pnl=result['net_pnl'],straddle_pnl=b['net_pnl'],fly_credit=result['entry_credit'],
                    fly_option_max_loss=result['option_max_loss'],fly_drawdown=result['observed_drawdown'],
                    straddle_drawdown=b['observed_drawdown'],fly_delta_sq=result['delta_sq_sum'],
                    straddle_delta_sq=b['delta_sq_sum'],fly_delta_count=result['delta_count'],
                    straddle_delta_count=b['delta_count'],fly_mark_count=result['mark_count'],
                    straddle_mark_count=b['mark_count'],sessions=result['sessions'],
                    fly_stock_cost=result['stock_cost'],straddle_stock_cost=b['stock_cost']))
    p=pd.DataFrame(pairs); a=pd.DataFrame(audit)
    for name,data in [('trades',pd.DataFrame(trades)),('daily',pd.DataFrame(daily)),('pairs',p),('audit',a)]:
        data.to_csv(BASE/f'iron_butterfly_{name}.csv',index=False)
    if p.empty:
        print('No paired results. Inspect iron_butterfly_audit.csv.'); return
    common_ids=p.groupby('trade_id').size()
    common=p[p.trade_id.isin(common_ids[common_ids==len(WIDTHS)*len(POLICIES)].index)]
    summary=pd.concat([summarize(p,'Per-width matched'),summarize(common,'All widths matched')],ignore_index=True)
    summary.to_csv(BASE/'iron_butterfly_summary.csv',index=False)
    econ=['sample','width_pct','policy','trades','mean_fly_pnl','mean_straddle_pnl','mean_difference','fly_win_rate','mean_net_credit','mean_option_max_loss']
    risk=['sample','width_pct','policy','trades','fly_worst','straddle_worst','fly_tail_5','straddle_tail_5','fly_worst_drawdown','straddle_worst_drawdown','fly_rms_delta','straddle_rms_delta','fly_mark_coverage']
    print('\n====== IRON BUTTERFLY ECONOMICS ======\n'+summary[econ].round(3).to_string(index=False))
    print('\n====== IRON BUTTERFLY RISK ======\n'+summary[risk].round(3).to_string(index=False))
    print('\n====== WING DATA AUDIT ======')
    print(f'Signals: {len(selected)} | Paired IDs: {p.trade_id.nunique()} | All-width matched IDs: {common.trade_id.nunique()}')
    print(a.reason.value_counts().to_string() if not a.empty else 'No audit exceptions')
    print('\nStatus: RESEARCH ONLY')


if __name__=='__main__':
    main()
