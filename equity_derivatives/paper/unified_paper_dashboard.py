"""Read-only Streamlit viewer for the unified paper engine's local journals."""
import json
import math
from pathlib import Path
from equity_derivatives.paths import RUNTIME_DIR
from datetime import datetime, timezone

BASE = RUNTIME_DIR
JOURNALS = {
    'Monitor': 'live_risk_monitor_journal.jsonl',
    'Signal': 'live_signal_journal.jsonl',
    'Structure': 'live_structure_journal.jsonl',
    'Entry risk': 'live_risk_journal.jsonl',
    'Execution': 'live_execution_journal.jsonl',
    'Hedge': 'live_portfolio_hedge_journal.jsonl',
    'Exit': 'live_exit_review_journal.jsonl',
    'Orders': 'live_order_manager_journal.jsonl',
}


def read_rows(path):
    if not path.exists():
        return [], 'No journal yet'
    rows, invalid = [], 0
    try:
        with path.open(encoding='utf-8') as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                    if not isinstance(row, dict):
                        raise ValueError('Not an object')
                    rows.append(row)
                except ValueError:
                    invalid += 1
    except OSError as exc:
        return [], str(exc)
    return rows, f'{invalid} malformed row(s); latest valid record may be incomplete' if invalid else ''


def age(row, now=None):
    try:
        stamp = datetime.fromisoformat((row.get('observed_at') or row.get('at') or '').replace('Z', '+00:00'))
        if stamp.tzinfo is None:
            return None
        return ((now or datetime.now(timezone.utc))-stamp).total_seconds()
    except (ValueError, TypeError, AttributeError):
        return None


def quality(row, warning='', now=None):
    if not row:
        return 'NO SNAPSHOT'
    a = age(row, now)
    if warning or a is None or not 0 <= a <= 120:
        return 'STALE / UNVERIFIED'
    checks = row.get('checks')
    if not isinstance(checks, dict) or not checks:
        return 'RECORDED EVENT / NOT VALIDATED'
    return 'CHECKS PASS' if all(v is True for v in checks.values()) else 'CHECKS FAIL'


def number(value, fmt=',.2f', prefix='', suffix=''):
    try:
        if value is None or not math.isfinite(float(value)):
            return 'N/A'
        return prefix + format(float(value), fmt) + suffix
    except (ValueError, TypeError):
        return 'N/A'


def pct(value):
    try: return number(float(value)*100, '.2f', suffix='%')
    except (ValueError, TypeError): return 'N/A'


def self_test():
    import tempfile
    now = datetime.now(timezone.utc)
    row = {'observed_at': now.isoformat(), 'checks': {'fresh': True}}
    assert quality(row, now=now) == 'CHECKS PASS'
    assert quality({**row, 'checks': {'fresh': False}}, now=now) == 'CHECKS FAIL'
    assert quality(row, 'broken', now) == 'STALE / UNVERIFIED'
    assert quality({'at': 'bad'}) == 'STALE / UNVERIFIED'
    with tempfile.TemporaryDirectory() as d:
        path = Path(d)/'test.jsonl'
        assert read_rows(path)[0] == []
        path.write_text(json.dumps(row)+'\n{bad\n', encoding='utf-8')
        rows, warn = read_rows(path)
        assert rows == [row] and warn
    assert pct(.05) == '5.00%'
    assert number(None) == 'N/A'
    print('PASS: journal parsing, malformed rows, timestamps, checks and display units. No broker access.')


def main():
    import pandas as pd
    import streamlit as st
    st.set_page_config(page_title='Equity Derivatives Desk', layout='wide')
    st.title('Equity Derivatives | Paper Desk')
    st.caption('READ ONLY · Cached journal observations · No broker connection or order controls')
    st.sidebar.button('Refresh cached journals')
    st.sidebar.caption('Run scripts/unified_paper_engine.py separately to collect new observations. Refresh does not fetch quotes.')
    snapshots = {k: read_rows(BASE/v) for k,v in JOURNALS.items()}
    latest = {k: rows[-1] if rows else {} for k,(rows,_) in snapshots.items()}
    def source(k):
        r = latest[k]; a = age(r)
        st.caption(f"{k} · {r.get('observed_at',r.get('at','No timestamp'))} · {quality(r,snapshots[k][1])} · age {number(a,'.0f',suffix='s')}")
        if snapshots[k][1]: st.warning(snapshots[k][1])
    def metrics(items):
        for col,(label,value) in zip(st.columns(len(items)),items): col.metric(label,value)
    def checks(r):
        if r.get('checks'):
            st.dataframe(pd.DataFrame([{'Check':k,'Result':'PASS' if v is True else 'FAIL'} for k,v in r['checks'].items()]), hide_index=True, use_container_width=True)
    m=latest['Monitor']; g=m.get('greeks',{})
    st.subheader('Portfolio overview'); source('Monitor')
    metrics([('Paper equity',number(m.get('nav'),prefix='$')),('Daily equity change',number(m.get('daily_equity_change'),prefix='$')),('Observed drawdown',number(m.get('observed_drawdown_pct'),suffix='%')),('Net delta (shares)',number(g.get('net_delta')))])
    if quality(m,snapshots['Monitor'][1]) != 'CHECKS PASS': st.warning('Portfolio snapshot not verified for execution. Values are historical observations, not current executable prices.')
    tabs=st.tabs(['Risk & NAV','Volatility & structure','Entry & orders','Hedges & exits','Journal health'])
    with tabs[0]:
        nav=m.get('nav'); reserve=m.get('expanded_reserve')
        metrics([('Expanded joint loss',number(m.get('expanded_joint'),prefix='$')),('Standalone reserve',number(reserve,prefix='$')),('5% book budget',number(nav*.05 if isinstance(nav,(int,float)) else None,prefix='$')),('Scenarios',number(m.get('scenario_count'),'.0f'))])
        if isinstance(nav,(int,float)) and nav>0 and isinstance(reserve,(int,float)):
            utilization=reserve/(nav*.05)
            st.progress(max(0.,min(1.,utilization)),text=f'Standalone reserve utilization: {utilization:.1%}')
        for alert in m.get('alerts',[]): st.warning(str(alert))
        st.write('Worst recorded scenario',m.get('worst_scenario',{}))
        rows=snapshots['Monitor'][0]
        hist=pd.DataFrame([r for r in rows if r.get('account_id')==m.get('account_id') and r.get('account_id') and 'nav' in r])
        if not hist.empty:
            hist['time']=pd.to_datetime(hist['observed_at'],utc=True,errors='coerce')
            hist['nav']=pd.to_numeric(hist['nav'],errors='coerce')
            hist=hist.dropna(subset=['time','nav']).sort_values('time').set_index('time')
            if not hist.empty: st.line_chart(hist['nav']); st.caption('Observed equity, including unverified observations; not a strategy-only return series.')
        # Scenario CSV has no snapshot identifier: do not silently attach it to the latest journal row.
        path=BASE/'live_risk_monitor_scenarios.csv'
        if path.exists():
            with st.expander('Latest scenario CSV (independent timestamp; not reconciled to journal)'):
                try:
                    st.caption(datetime.fromtimestamp(path.stat().st_mtime,timezone.utc).isoformat())
                    df=pd.read_csv(path)
                    for days,part in df.groupby('days'):
                        st.write(f'{days:g} calendar days')
                        st.dataframe(part.pivot(index='spot_shock',columns='iv_shock',values='stress_pnl').round(2),use_container_width=True)
                except (OSError,ValueError,KeyError) as e: st.warning(f'Scenario CSV unavailable: {e}')
        checks(m)
    with tabs[1]:
        s=latest['Signal']; source('Signal')
        metrics([('Forecast IV',pct(s.get('forecast_volatility'))),('Mid IV',pct(s.get('mid_iv'))),('Mid edge',pct(s.get('mid_edge'))),('Bid edge',pct(s.get('bid_edge')))])
        st.write('Signal status:',s.get('status','N/A')); checks(s)
        b=latest['Structure']; source('Structure'); bm=b.get('metrics',{})
        metrics([('Side credit',number(bm.get('side_credit'),prefix='$')),('Max option loss',number(bm.get('max_option_loss'),prefix='$')),('Initial hedge shares',number(bm.get('initial_hedge_shares'),'.0f'))])
        if b.get('legs'): st.dataframe(pd.DataFrame(b['legs']),hide_index=True,use_container_width=True)
        checks(b)
    with tabs[2]:
        r=latest['Entry risk']; source('Entry risk')
        metrics([('One-lot stress',number(r.get('unit_stress'),prefix='$')),('Existing reserve',number(r.get('existing_book_stress'),prefix='$')),('Recorded qualified quantity',number(r.get('qualified_contracts'),'.0f'))])
        if r.get('limits'): st.dataframe(pd.DataFrame(r['limits']),hide_index=True,use_container_width=True)
        checks(r); source('Execution'); checks(latest['Execution']); source('Orders')
        if snapshots['Orders'][0]: st.json(snapshots['Orders'][0][-10:])
        st.caption('Recorded qualification is not authorization to submit an order.')
    with tabs[3]:
        h=latest['Hedge']; source('Hedge'); p=h.get('plan',{})
        metrics([('Recorded adjustment',number(p.get('adjustment'),'.0f')),('Residual delta',number(p.get('residual_delta'))),('Standalone after',number(h.get('standalone_after'),prefix='$'))]); checks(h)
        e=latest['Exit']; source('Exit')
        for review in e.get('reviews',[]):
            with st.expander(str(review.get('structure','Position'))+' · '+str(review.get('expiry','Unknown expiry')),expanded=True): st.json(review)
        checks(e); st.caption('Legacy exit manager remains authoritative; no cumulative hedge P&L inferred.')
    with tabs[4]:
        st.dataframe(pd.DataFrame([{'Journal':k,'Rows':len(rows),'Status':quality(latest[k],warn),'Timestamp':latest[k].get('observed_at',latest[k].get('at')),'Warning':warn} for k,(rows,warn) in snapshots.items()]),hide_index=True,use_container_width=True)
        st.caption('Journals have independent timestamps; this is not a synchronized book snapshot.')

if __name__=='__main__':
    import sys
    if '--self-test' in sys.argv: self_test()
    else: main()
