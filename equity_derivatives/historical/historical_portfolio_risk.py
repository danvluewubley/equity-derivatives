"""Research-only entry stress sizing and overlapping portfolio replay.
Uses the expiry-held iron butterfly experiment's cached histories and functions.
No brokerage calls or orders. Entry limits are not continuous margin controls.
"""
from pathlib import Path
from equity_derivatives.paths import DATA_DIR
import math
import numpy as np
import pandas as pd
from equity_derivatives.historical.historical_iron_butterfly import (load_data, prepare_center, add_wings,
    position_deltas, simulate, implied_iv, bsm, positive, M, stock_cost,
    MIN_VOL_EDGE, sessions_between)

BASE = DATA_DIR
NAV0 = 100_000.
TRADE_LIMIT = .02
BOOK_LIMIT = .05
HEDGE_LIMIT = .50
MAX_POSITIONS = 3
MAX_CONTRACTS = 5
SPOT_SHOCKS = (-.20,-.10,-.05,0,.05,.10,.20)
IV_SHOCKS = (0,.05,.10,.20)
POLICY = 'Threshold 5'
STRUCTURES = {'Short Straddle': 0., 'Iron Butterfly 5%': .05}


def stress(row, K, expiry, date, width, shares):
    """Instantaneous BSM change relative to model baseline, hedge held fixed."""
    S = float(row.stock_close)
    T = (expiry-date).days/365
    legs = [('call',K,'C',-1),('put',K,'P',-1)]
    if width:
        legs += [('wing_call',K+width,'C',1),('wing_put',K-width,'P',1)]
    inputs = []
    for name,k,kind,qty in legs:
        iv = implied_iv(row[name+'_close'], S,k,T,kind)
        if not positive(iv):
            raise ValueError('Invalid observed signal IV for '+name)
        inputs.append((k,kind,qty,iv))
    baseline = M*sum(q*bsm(S,k,T,iv,kind) for k,kind,q,iv in inputs)
    grid=[]
    for ds in SPOT_SHOCKS:
        for dv in IV_SHOCKS:
            shocked=S*(1+ds)
            value=M*sum(q*bsm(shocked,k,T,iv+dv,kind) for k,kind,q,iv in inputs)
            pnl=value-baseline+shares*(shocked-S)
            grid.append(dict(spot_shock=ds,iv_shock=dv,stress_pnl=pnl))
    worst=max(0.,-min(r['stress_pnl'] for r in grid))
    return worst,grid


def prepare(df):
    cutoff=df.date.max(); candidates=[]; audit=[]; scenarios=[]
    for tid,hist in df.groupby('trade_id',sort=False):
        hist=hist.sort_values('date').reset_index(drop=True); s=hist.iloc[0]
        if str(s.valid_iv).lower()!='true' or s.straddle_iv_edge<MIN_VOL_EDGE: continue
        K=float(s.strike); expiry=pd.Timestamp(s.expiration)
        if expiry>cutoff:
            audit.append(dict(trade_id=tid,structure='Both',reason='Expiry after cutoff')); continue
        try:
            center=prepare_center(hist,expiry)
        except Exception as e:
            audit.append(dict(trade_id=tid,structure='Both',reason=str(e))); continue
        for name,w in STRUCTURES.items():
            try:
                h,width=add_wings(center,K,expiry,w) if w else (center,0)
                ds,proxy=position_deltas(h,K,expiry,width)
                if not np.isfinite(ds.iloc[0]): raise ValueError('Missing initial delta')
                shares=int(np.rint(-ds.iloc[0]))
                loss,grid=stress(h.iloc[0],K,expiry,h.index[0],width,shares)
                # Add a conservative entry cost buffer; not a worst-case guarantee.
                fees=(4 if width else 2)*5.65+2*stock_cost(shares,h.iloc[0].stock_close)
                reserve=loss+fees
                if width:
                    # Also reserve the signal-mark option expiry loss, before stock P&L.
                    credit=M*(h.iloc[0].call_close+h.iloc[0].put_close-h.iloc[0].wing_call_close-h.iloc[0].wing_put_close)
                    reserve=max(reserve,width*M-credit+fees)
                result,records,error=simulate(h,K,expiry,width,POLICY,ds,proxy)
                # Entry failures are applied only at execution, not signal selection.
                if error and error not in ('Missing entry open','Implausible entry credit (asynchronous bars)'):
                    raise ValueError(error)
                for r in grid: scenarios.append(dict(trade_id=tid,structure=name,**r))
                candidates.append(dict(trade_id=tid,structure=name,signal_date=h.index[0],entry_date=h.index[1],
                    expiration=expiry,reserve=reserve,shares=shares,signal_spot=h.iloc[0].stock_close,
                    entry_spot=h.iloc[1].stock_open,result=result,error=error,
                    path=pd.DataFrame(records).set_index('date') if records else None))
            except Exception as e:
                audit.append(dict(trade_id=tid,structure=name,reason=str(e)))
    return candidates,audit,scenarios


def replay(candidates, dates, structure):
    """Close-based decisions, next-open entry, realized/observed NAV accounting.
    Reserve is frozen at signal and summed without offsets. Gross hedge cap is
    checked at signal/entry and monitored at closes, not forced liquidation.
    Each contract is a replicated one-lot path (5-share threshold per lot).
    """
    cs=[c for c in candidates if c['structure']==structure]
    signals={d:sorted([c for c in cs if c['signal_date']==d],key=lambda c:c['trade_id']) for d in {c['signal_date'] for c in cs}}
    active=[]; pending=[]; realized=0.; last_nav=NAV0; ledger=[]; curve=[]
    for date in dates:
        # Execute yesterday's fixed order size. No re-sizing with today's close.
        for c,n in pending:
            if c['entry_date']!=date: raise ValueError('Nonconsecutive entry date')
            if c['error'] or c['result'] is None:
                ledger.append(dict(trade_id=c['trade_id'],structure=structure,date=date,status='Rejected at entry',reason=c['error'],contracts=0)); continue
            gross=sum(a['last_gross'] for a in active)+n*abs(c['shares'])*c['entry_spot']
            if gross>HEDGE_LIMIT*last_nav:
                ledger.append(dict(trade_id=c['trade_id'],structure=structure,date=date,status='Rejected at entry',reason='Opening hedge limit',contracts=0)); continue
            active.append(dict(c=c,n=n,last_gross=n*abs(c['shares'])*c['entry_spot']))
            ledger.append(dict(trade_id=c['trade_id'],structure=structure,date=date,status='Entered',contracts=n,reserve=n*c['reserve']))
        pending=[]; marks=[]; survivors=[]; gross=0.
        for a in active:
            c,n=a['c'],a['n']; path=c['path']
            r=path.loc[date]; pnl=float(r.pnl)
            # Expiry-held simulator produces complete underlying data; use daily spot map below.
            a['last_gross']=n*abs(r.hedge_shares)*SPOTS[date]
            if date==c['expiration']:
                if not np.isfinite(pnl): raise ValueError('Unresolved settlement')
                realized+=n*pnl
                ledger.append(dict(trade_id=c['trade_id'],structure=structure,date=date,status='Closed',contracts=n,net_pnl=n*pnl)); continue
            survivors.append(a); marks.append(n*pnl); gross+=a['last_gross']
        active=survivors
        complete=all(np.isfinite(marks))
        nav=NAV0+realized+sum(marks) if complete else np.nan
        if complete: last_nav=nav
        reserve=sum(a['n']*a['c']['reserve'] for a in active)
        curve.append(dict(date=date,structure=structure,nav=nav,realized_pnl=realized,positions=len(active),reserved_stress=reserve,
                          gross_hedge=gross,mark_complete=complete,
                          hedge_limit_breach=complete and gross>HEDGE_LIMIT*nav,
                          reserve_limit_breach=complete and reserve>BOOK_LIMIT*nav))
        for c in signals.get(date,[]):
            reason=''; n=0
            if not complete or nav<=0: reason='NAV unavailable or nonpositive'
            elif len(active)+len(pending)>=MAX_POSITIONS: reason='Position limit'
            else:
                per=c['reserve']; hedge=abs(c['shares'])*c['signal_spot']
                n=min(MAX_CONTRACTS,math.floor(TRADE_LIMIT*nav/per),math.floor(max(0,BOOK_LIMIT*nav-reserve)/per))
                if hedge: n=min(n,math.floor(max(0,HEDGE_LIMIT*nav-gross)/hedge))
                if n<1: reason='Risk budget below one contract'
            if n<1:
                ledger.append(dict(trade_id=c['trade_id'],structure=structure,date=date,status='Rejected at signal',reason=reason,contracts=0,reserve=c['reserve'])); continue
            pending.append((c,n)); reserve+=n*c['reserve']; gross+=n*abs(c['shares'])*c['signal_spot']
    if active or pending: raise ValueError('Replay ended with open/pending positions')
    return pd.DataFrame(curve),pd.DataFrame(ledger)


def main():
    global SPOTS
    df=load_data(); candidates,audit,scenarios=prepare(df)
    # Underlying closes from original dataset; fill any expiry extension from cached center history.
    SPOTS=df.drop_duplicates('date').set_index('date').stock_close.to_dict()
    dates=sessions_between(df.date.min(),df.date.max())
    for c in candidates:
        if c['path'] is None: continue
        missing=[d for d in c['path'].index if d not in SPOTS or not positive(SPOTS[d])]
        if missing:
            from equity_derivatives.historical.historical_options_data import download_stock_history
            SPOTS.update(download_stock_history(min(missing),max(missing)).close.to_dict())
    curves=[]; logs=[]; summary=[]
    for name in STRUCTURES:
        curve,log=replay(candidates,dates,name); curves.append(curve); logs.append(log)
        observed=curve.nav.dropna(); closed=log[log.status=='Closed'] if not log.empty else log
        dd=observed/observed.cummax()-1
        summary.append(dict(structure=name,closed_positions=len(closed),contracts=closed.contracts.sum() if len(closed) else 0,
            net_pnl=curve.realized_pnl.iloc[-1],return_pct=100*curve.realized_pnl.iloc[-1]/NAV0,
            observed_drawdown_pct=100*dd.min(),nav_coverage_pct=100*curve.mark_complete.mean(),
            max_positions=curve.positions.max(),hedge_breach_days=curve.hedge_limit_breach.sum(),reserve_breach_days=curve.reserve_limit_breach.sum()))
    summary=pd.DataFrame(summary); ledger=pd.concat(logs,ignore_index=True); curve=pd.concat(curves,ignore_index=True)
    print('\n====== PORTFOLIO PERFORMANCE ======\n'+summary.round(3).to_string(index=False))
    print('\n====== POSITION SIZING AUDIT ======')
    if not ledger.empty: print(ledger.groupby(['structure','status']).size().to_string())
    risk=pd.DataFrame([{k:v for k,v in c.items() if k not in ('path','result','error')} for c in candidates])
    print('\n====== ENTRY STRESS RISK ======')
    if not risk.empty: print(risk.groupby('structure').reserve.agg(['count','min','median','max']).round(2).to_string())
    for name,table in [('summary',summary),('ledger',ledger),('daily',curve),('stress',pd.DataFrame(scenarios)),('entry_risk',risk),('data_audit',pd.DataFrame(audit))]:
        table.to_csv(BASE/f'portfolio_risk_{name}.csv',index=False)
    print('\nStatus: RESEARCH ONLY')


if __name__=='__main__':
    main()
