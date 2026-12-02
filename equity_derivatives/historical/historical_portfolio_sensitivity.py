"""Research-only sensitivity of expiry-held portfolio replay; no orders.
Fixed entry stress reserves, not continuous risk limits or broker margin.
"""
from itertools import product
from pathlib import Path
from equity_derivatives.paths import DATA_DIR
import numpy as np
import pandas as pd
import equity_derivatives.historical.historical_portfolio_risk as risk
import equity_derivatives.historical.historical_iron_butterfly as fly

BASE = DATA_DIR
NAVS = (50_000, 100_000, 250_000, 500_000, 1_000_000)
TRADE_LIMITS = (.01, .02, .03, .05)
BOOK_LIMITS = (.03, .05, .10)
COST_MULTIPLIERS = (1, 2, 3)
STRUCTURES = {'Short Straddle': 0., 'Iron Butterfly 3%': .03,
              'Iron Butterfly 5%': .05, 'Iron Butterfly 7%': .07}


def summarize(curve, ledger, name, nav, trade_limit, book_limit, cost, cohort, eligible):
    marks = np.r_[nav, curve.nav.dropna().to_numpy()]
    dd = marks / np.maximum.accumulate(marks) - 1
    closed = ledger[ledger.status == 'Closed'] if not ledger.empty else ledger
    pnl = float(curve.realized_pnl.iloc[-1])
    return dict(structure=name, cohort=cohort, initial_nav=nav,
                trade_limit_pct=100*trade_limit, book_limit_pct=100*book_limit,
                cost_multiplier=cost, eligible=eligible,
                closed_positions=len(closed),
                contracts=int(closed.contracts.sum()) if len(closed) else 0,
                net_pnl=pnl, return_pct=100*pnl/nav,
                observed_drawdown_pct=100*dd.min(),
                nav_coverage_pct=100*curve.mark_complete.mean(),
                max_positions=curve.positions.max(),
                hedge_breach_days=curve.hedge_limit_breach.sum(),
                reserve_breach_days=curve.reserve_limit_breach.sum(),
                rejected_at_signal=int((ledger.status=='Rejected at signal').sum()) if len(ledger) else 0,
                rejected_at_entry=int((ledger.status=='Rejected at entry').sum()) if len(ledger) else 0)


def main():
    original = (risk.NAV0,risk.TRADE_LIMIT,risk.BOOK_LIMIT,risk.STRUCTURES,
                fly.STOCK_COST_BPS,fly.OPTION_COST_PER_SHARE,fly.OPTION_COMMISSION)
    base_stock, base_option, base_commission = original[4:]
    df = risk.load_data()
    dates = risk.sessions_between(df.date.min(),df.date.max())
    risk.SPOTS = df.drop_duplicates('date').set_index('date').stock_close.to_dict()
    rows=[]; audits=[]; entry_risk=[]
    try:
        risk.STRUCTURES = STRUCTURES
        for cost in COST_MULTIPLIERS:
            print(f'Preparing histories and paths: {cost}x costs',flush=True)
            fly.STOCK_COST_BPS=base_stock*cost
            fly.OPTION_COST_PER_SHARE=base_option*cost
            fly.OPTION_COMMISSION=base_commission*cost
            candidates,audit,_=risk.prepare(df)
            audits.extend(dict(cost_multiplier=cost,**a) for a in audit)
            for c in candidates:
                # Existing risk.prepare scales stock costs through fly.stock_cost,
                # but its option reserve buffer is hardcoded at $5.65 per leg.
                # Add the missing incremental option buffer (same in both reserve branches).
                legs=2 if c['structure']=='Short Straddle' else 4
                c['reserve']+=(cost-1)*legs*5.65
                entry_risk.append(dict(cost_multiplier=cost,structure=c['structure'],trade_id=c['trade_id'],reserve=c['reserve'],execution_error=c['error']))
                if c['path'] is not None:
                    missing=[d for d in c['path'].index if not fly.positive(risk.SPOTS.get(d,np.nan))]
                    if missing:
                        from equity_derivatives.historical.historical_options_data import download_stock_history
                        risk.SPOTS.update(download_stock_history(min(missing),max(missing)).close.to_dict())
            # All-structure common sample uses only information available at signal
            # (execution failures are still processed at the next open).
            ids={name:{c['trade_id'] for c in candidates if c['structure']==name} for name in STRUCTURES}
            common=set.intersection(*ids.values())
            print(f'Common prepared IDs: {len(common)}',flush=True)
            for cohort, subset in [('Available',candidates),('Common signal IDs',[c for c in candidates if c['trade_id'] in common])]:
                for nav,tl,bl in product(NAVS,TRADE_LIMITS,BOOK_LIMITS):
                    risk.NAV0=nav; risk.TRADE_LIMIT=tl; risk.BOOK_LIMIT=bl
                    for name in STRUCTURES:
                        eligible=sum(c['structure']==name for c in subset)
                        curve,ledger=risk.replay(subset,dates,name)
                        rows.append(summarize(curve,ledger,name,nav,tl,bl,cost,cohort,eligible))
            print(f'Completed {cost}x cost scenarios',flush=True)
    finally:
        (risk.NAV0,risk.TRADE_LIMIT,risk.BOOK_LIMIT,risk.STRUCTURES,
         fly.STOCK_COST_BPS,fly.OPTION_COST_PER_SHARE,fly.OPTION_COMMISSION)=original
    out=pd.DataFrame(rows)
    base=out[(out.cohort=='Available') & (out.initial_nav==100000) & (out.trade_limit_pct==2) & (out.book_limit_pct==5)]
    def report(title,frame):
        cols=['structure','cohort','initial_nav','trade_limit_pct','book_limit_pct','cost_multiplier','eligible','closed_positions','contracts','net_pnl','return_pct','observed_drawdown_pct','hedge_breach_days','reserve_breach_days']
        print('\n====== '+title+' ======\n'+frame[cols].round(3).to_string(index=False))
    report('BASELINE AND COST SENSITIVITY',base)
    report('NAV SENSITIVITY',out[(out.cohort=='Available') & (out.trade_limit_pct==2) & (out.book_limit_pct==5) & (out.cost_multiplier==1)])
    report('POSITION RISK SENSITIVITY',out[(out.cohort=='Available') & (out.initial_nav==100000) & (out.book_limit_pct==5) & (out.cost_multiplier==1)])
    report('AGGREGATE RISK SENSITIVITY',out[(out.cohort=='Available') & (out.initial_nav==100000) & (out.trade_limit_pct==2) & (out.cost_multiplier==1)])
    report('COMMON SAMPLE BASELINE',out[(out.cohort=='Common signal IDs') & (out.initial_nav==100000) & (out.trade_limit_pct==2) & (out.book_limit_pct==5) & (out.cost_multiplier==1)])
    out.to_csv(BASE/'portfolio_sensitivity_results.csv',index=False)
    pd.DataFrame(audits).to_csv(BASE/'portfolio_sensitivity_audit.csv',index=False)
    pd.DataFrame(entry_risk).to_csv(BASE/'portfolio_sensitivity_entry_risk.csv',index=False)
    print(f'\nTotal scenarios: {len(out)} | Status: RESEARCH ONLY')


if __name__=='__main__':
    main()
