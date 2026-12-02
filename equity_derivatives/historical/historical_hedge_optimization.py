"""Paired historical short-straddle hedge policy comparison; research only."""
from pathlib import Path
from equity_derivatives.paths import DATA_DIR
import numpy as np
import pandas as pd
from equity_derivatives.historical.historical_options_backtest import load_data, simulate_trade, valid_price, MIN_VOL_EDGE
from equity_derivatives.historical.historical_exit_fallback import extend_history

BASE = DATA_DIR
POLICIES = ['Unhedged', 'Static', 'Daily', 'Threshold 5', 'Threshold 10',
            'Threshold 15', 'Threshold 20', 'Weekly']


def main():
    df = load_data()
    results, audit = [], []
    groups = df.groupby('trade_id', sort=False)
    for n, (tid, hist) in enumerate(groups, 1):
        hist = hist.sort_values('date').reset_index(drop=True)
        signal = hist.iloc[0]
        if n % 50 == 0:
            print(f'Candidates: {n}/{groups.ngroups}', flush=True)
        if not bool(signal['valid_iv']) or len(hist) < 3:
            audit.append(dict(trade_id=tid, reason='Invalid signal or history'))
            continue
        if not all(valid_price(hist.iloc[1][c]) for c in ['stock_open','call_open','put_open']):
            audit.append(dict(trade_id=tid, reason='Missing execution price'))
            continue
        try:
            hist = extend_history(hist, data_cutoff=df['date'].max())
        except Exception as exc:
            audit.append(dict(trade_id=tid, reason=f'Fallback error: {exc}'))
        for policy in POLICIES:
            trade, records, error = simulate_trade(hist, 'Short', hedge_policy=policy)
            if trade is None:
                audit.append(dict(trade_id=tid, policy=policy, reason=error))
                continue
            daily = pd.DataFrame(records)
            daily = daily.loc[~daily['pre_entry']].copy()
            # At the close, before any liquidation: estimated residual delta in shares.
            delta = daily['short_delta'] + daily['intraday_hedge_shares']
            pnl = daily['total_pnl'].dropna().to_numpy()
            equity = np.r_[0., pnl]
            trade.update(policy=policy, selective=signal['straddle_iv_edge'] >= MIN_VOL_EDGE,
                         delta_sq_sum=(delta**2).sum(), delta_count=delta.notna().sum(),
                         delta_max=delta.abs().max(), sessions=len(daily),
                         observed_drawdown=(equity-np.maximum.accumulate(equity)).min(),
                         mark_count=len(pnl))
            results.append(trade)
    raw = pd.DataFrame(results)
    if raw.empty:
        raise RuntimeError('No trades simulated')
    # Same closed trade IDs for each policy: no differences caused by missing exits.
    closed = raw.loc[(raw.status == 'CLOSED') & raw.net_pnl.notna()].copy()
    ids = closed.groupby('trade_id').policy.nunique()
    paired = closed.loc[closed.trade_id.isin(ids[ids == len(POLICIES)].index)].copy()
    if paired.empty:
        raise RuntimeError('No fully paired closed trades')
    daily_ref = paired.loc[paired.policy == 'Daily', ['trade_id','net_pnl']].rename(columns={'net_pnl':'daily_pnl'})
    paired = paired.merge(daily_ref, on='trade_id', validate='many_to_one')
    paired['pnl_vs_daily'] = paired.net_pnl - paired.daily_pnl
    rows = []
    for cohort, data in [('Unconditional', paired), ('GJR Short', paired.loc[paired.selective])]:
        for policy in POLICIES:
            g = data.loc[data.policy == policy]
            if g.empty:
                continue
            x = g.net_pnl
            k = max(1, int(np.ceil(len(x)*.05)))
            rows.append(dict(Cohort=cohort, Policy=policy, Trades=len(g),
                Mean_PnL=x.mean(), Mean_vs_Daily=g.pnl_vs_daily.mean(),
                Win_Rate=100*(x>0).mean(), Worst=x.min(), CVaR_5=x.nsmallest(k).mean(),
                Mean_Stock_Cost=g.stock_cost.mean(), Mean_Turnover=g.hedge_turnover.mean(),
                Mean_Rebalances=g.rebalances.mean(), Missed_Rebalances=g.missed_rebalances.sum(),
                RMS_Close_Delta=np.sqrt(g.delta_sq_sum.sum()/g.delta_count.sum()) if g.delta_count.sum() else np.nan,
                Max_Close_Delta=g.delta_max.max(), Delta_Coverage=100*g.delta_count.sum()/g.sessions.sum(),
                Worst_Observed_Drawdown=g.observed_drawdown.min(), Mark_Coverage=100*g.mark_count.sum()/g.sessions.sum()))
    summary = pd.DataFrame(rows)
    print('\n====== HEDGE POLICY ECONOMICS ======')
    print(summary[['Cohort','Policy','Trades','Mean_PnL','Mean_vs_Daily','Win_Rate','Worst','CVaR_5','Mean_Stock_Cost','Mean_Turnover']].round(3).to_string(index=False))
    print('\n====== HEDGE POLICY RISK ======')
    print(summary[['Cohort','Policy','Mean_Rebalances','Missed_Rebalances','RMS_Close_Delta','Max_Close_Delta','Delta_Coverage','Worst_Observed_Drawdown','Mark_Coverage']].round(3).to_string(index=False))
    print('\n====== PAIRED SAMPLE AUDIT ======')
    print(raw.groupby(['policy','status']).size().to_string())
    print(f'Paired closed trade IDs: {paired.trade_id.nunique()}')
    print(f'Excluded simulated IDs: {raw.trade_id.nunique()-paired.trade_id.nunique()}')
    if audit:
        print(pd.DataFrame(audit).reason.value_counts().to_string())
    for name, data in [('summary',summary),('trades',raw),('paired',paired),('audit',pd.DataFrame(audit))]:
        data.to_csv(BASE / f'historical_hedge_{name}.csv', index=False)
    print('\nStatus: RESEARCH ONLY')


if __name__ == '__main__':
    main()
