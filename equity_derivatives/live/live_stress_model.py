"""Shared read-only stress calculations; no broker access."""
import math
import pandas as pd
from equity_derivatives.live.live_volatility_signal import bsm

SPOT = (-.20,-.10,-.05,0,.05,.10,.20)
IV = (-.10,-.05,0,.05,.10,.20)
DAYS = (0,1,3,7)
IV_FLOOR = .0001


def expanded_grid(legs, spot, shares):
    if not math.isfinite(spot) or spot<=0 or not math.isfinite(shares):
        raise ValueError('Invalid spot or shares')
    for l in legs:
        if l['kind'] not in ('C','P') or not all(math.isfinite(float(l[k])) for k in ('quantity','strike','T','iv')) or min(l['strike'],l['T'],l['iv'])<=0:
            raise ValueError('Invalid option inputs')
    def value(s,dv,days):
        total=0.
        for l in legs:
            # Stop at expiration; do not invent a post-expiration settlement path.
            remaining=l['T']-days/365
            if remaining < -1e-10: return None
            k=l['strike']; kind=l['kind']
            price=(max(s-k,0) if kind=='C' else max(k-s,0)) if remaining<=1e-10 else bsm(s,k,remaining,max(IV_FLOOR,l['iv']+dv),kind)
            total+=100*l['quantity']*price
        return total
    base=value(spot,0,0)
    rows=[]
    for ds in SPOT:
        s=spot*(1+ds)
        for dv in IV:
            for days in DAYS:
                v=value(s,dv,days)
                if v is not None:
                    rows.append(dict(spot_shock=ds,iv_shock=dv,days=days,stress_pnl=float(v-base+shares*(s-spot))))
    return pd.DataFrame(rows)


def reserve(legs,spot,shares,grid_fn):
    return sum(grid_loss(grid_fn([l],spot,0)) for l in legs)+grid_loss(grid_fn([],spot,shares))


RISK_MODEL = "expanded-168-v1"

def grid_loss(grid):
    if grid.empty or not all(math.isfinite(float(v)) for v in grid.stress_pnl):
        raise ValueError("Invalid stress grid")
    return max(0., -float(grid.stress_pnl.min()))

def entry_risk(legs, spot, hedge, metrics, stock_cost):
    grid = expanded_grid(legs, spot, hedge)
    friction = max(0., float(metrics['mid_credit'])-float(metrics['side_credit'])) + float(metrics['estimated_entry_cost']) + 2*abs(hedge)*spot*stock_cost
    if not math.isfinite(friction) or friction < 0:
        raise ValueError('Invalid friction')
    grid['entry_adjusted_pnl'] = grid.stress_pnl-friction
    unit = max(grid_loss(grid)+friction, float(metrics['max_option_loss']))
    if not math.isfinite(unit): raise ValueError('Invalid unit risk')
    return grid, unit

def full_horizon(legs):
    return all(float(l['T']) >= max(DAYS)/365 - 1e-10 for l in legs)
