from equity_derivatives.live.live_stress_model import expanded_grid, reserve, entry_risk, full_horizon, grid_loss
from equity_derivatives.live.live_portfolio_risk import stress_grid, loss

def main():
    legs=[dict(kind=k,strike=740,T=29/365,iv=.2,quantity=1) for k in ('C','P')]
    g=expanded_grid(legs,740,-5)
    assert len(g)==168 and grid_loss(g)>loss(stress_grid(legs,740,-5))
    for row in stress_grid(legs,740,-5).itertuples():
        got=g[(g.spot_shock==row.spot_shock)&(g.iv_shock==row.iv_shock)&(g.days==0)].stress_pnl.iloc[0]
        assert abs(got-row.stress_pnl)<1e-7
    assert reserve(legs,740,-5,expanded_grid)>=reserve(legs,740,-5,stress_grid)-1e-7
    fly=[dict(kind=k,strike=s,T=29/365,iv=.2,quantity=q) for k,s,q in [('P',703,1),('P',740,-1),('C',740,-1),('C',777,1)]]
    m=dict(mid_credit=1900,side_credit=1850,estimated_entry_cost=22.6,max_option_loss=1872.6)
    f,unit=entry_risk(fly,740,14,m,.00015)
    assert len(f)==168 and unit>=m['max_option_loss']
    assert abs(f.entry_adjusted_pnl.min()+unit)<1e-7 or unit==m['max_option_loss']
    assert not full_horizon([dict(legs[0],T=1/365)]) and full_horizon(legs)
    print('PASS: expanded grid, original scenario reconciliation, reserve monotonicity, entry friction, expiration coverage. No broker access.')
if __name__=='__main__': main()
