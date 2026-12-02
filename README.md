# Equity Derivatives

**Systematic SPY options research, volatility forecasting, dynamic hedging, and paper-trading risk management.**

A Python research platform investigating whether differences between market-implied and forecast realized volatility can be translated into risk-controlled options strategies. The project connects historical research to a read-only paper-desk workflow, with separately gated paper execution tools.

## Research objective

Evaluate whether selective short-volatility exposure, informed by GJR-GARCH forecasts, improves on unconditional short-straddle selling, and whether protective wings make that exposure feasible under portfolio stress constraints.

The research progresses from option pricing and volatility forecasting to historical execution, Greek P&L attribution, hedge-frequency optimization, defined-risk structures, and portfolio construction.

## Architecture

```mermaid
flowchart TD
    A[Historical SPY and options data] --> B[Volatility forecasts and implied volatility]
    B --> C[Signal generation]
    C --> D[Historical backtests and attribution]
    D --> E[Portfolio construction and stress testing]
    B --> F[Prospective signal scanner]
    F --> G[Iron butterfly construction]
    G --> H[Pre-trade risk and entry validation]
    H --> I[Manually approved paper execution]
    I --> J[Hedge and exit review]
    J --> K[Execution journals and P&L ledger]
    H --> L[Read-only risk monitor and dashboard]
    K --> L
```

## Quantitative methodology

| Component | Method |
|---|---|
| Pricing | Black-Scholes-Merton; numerical implied-volatility inversion; analytical Greeks |
| Forecasting | Historical volatility, EWMA, GARCH, GJR-GARCH, EGARCH and HAR-family models |
| Model evaluation | Walk-forward forecasts, QLIKE, forecast-error diagnostics and statistical comparison |
| Signal | Central straddle implied volatility minus forecast realized volatility |
| Historical execution | Observed daily option prices, next-session entry, explicit transaction-cost assumptions |
| Hedging | Daily, static, weekly and delta-threshold policies; lagged Greeks |
| Attribution | Delta, gamma, theta, vega, execution costs and residual P&L |
| Portfolio risk | Full option repricing across spot, IV and time-decay shocks; stress-based sizing |
| Execution controls | Manual approval, fill reconciliation, persistent interlock and journal-based accounting |

### Frozen prospective research configuration

| Parameter | Setting |
|---|---|
| Underlying | SPY |
| Forecast | GJR-GARCH(1,1,1), 756 completed daily returns |
| Forecast horizon | 21 trading sessions |
| Short-volatility signal | Implied volatility minus forecast ≥ 5 volatility points |
| Structure | Short iron butterfly with symmetric wings approximately 5% from central strike |
| Target expiration | Approximately 30 calendar days |
| Hedge rule | Five-share delta threshold (historical one-lot tests; live portfolio threshold is absolute) |
| Reference portfolio NAV | $100,000 |
| Position / aggregate stress budget | 2% / 5% of NAV |
| Gross stock hedge limit | 50% of NAV |
| Position limits | Three concurrent positions and five contracts per position in historical simulations |

These parameters were selected during exploratory historical research and are not independently validated optimal settings. Live quote-quality checks, next-session revalidation, and pre-expiration exit review introduce operational differences from historical simulations.

## Selected historical results

All results below are historical research outputs, not actual broker fills or prospective investment performance. Dollar P&L is net of modeled costs unless otherwise noted.

### Volatility signal and hedge policy

The historical dataset contains 690 straddle histories. The paired hedge comparison includes 644 closed unconditional short-straddle trades and 19 qualifying GJR short signals.

| Short-straddle sample | Closed trades | Mean P&L (daily hedge) | Win rate |
|---|---:|---:|---:|
| Unconditional | 644 | $63.06 | 66.61% |
| GJR-selected | 19 | $385.65 | 100.00% |

On the selected sample, a five-share hedge threshold produced mean P&L of $390.33 versus $385.65 for daily hedging, while reducing mean hedge adjustments from 17.84 to 11.74 (34.22%). RMS closing delta was similar: 15.19 versus 15.08 shares. The small P&L difference does not establish superiority. The 19 signals overlapped substantially and yielded only two non-overlapping short trades in the original backtest.

### Defined-risk structures

Protective wings reduce the option package's terminal loss exposure but consume premium and do not cap the losses of a dynamically hedged strategy. In a separate expiration-held experiment, the five common trade IDs across all tested wing widths produced the following results under five-share hedging:

| Structure | Mean P&L | RMS closing delta | Mean maximum option loss |
|---|---:|---:|---:|
| Short straddle | $484.68 | 15.56 | Unbounded on upside |
| 5% iron butterfly | $320.27 | 9.26 | $989.00 |

The iron butterfly retained approximately 66% of mean P&L while reducing RMS delta by approximately 40%. Its worst observed intratrade drawdown was larger than the matched straddle's. The holding period differs from the original historical straddle comparison.

### Portfolio construction

At a $100,000 starting NAV, 2% individual stress budget and 5% aggregate budget, the original historical portfolio experiment produced:

| Metric | Short straddle | 5% iron butterfly |
|---|---:|---:|
| Eligible signals with data | 19 | 14 |
| Closed positions | 0 | 2 |
| Net P&L | $0.00 | $536.93 |
| Portfolio return | 0.00% | 0.537% |
| Observed drawdown | 0.00% | -0.514% |
| Median entry stress loss | $11,115.88 | $2,364.26 |
| Hedge-notional breach days | 0 | 0 |

The median modeled entry stress loss fell by 78.73%, across different available samples. The short straddle was rejected under the chosen risk limits, not because its historical per-contract P&L was necessarily inferior. Only two butterflies were admitted, so the result does not establish a persistent trading edge.

An additional 1,440 portfolio sensitivity simulations varied starting NAV, individual and aggregate risk budgets, wing widths, and execution costs across available and common-signal samples. Higher costs can change trade selection and therefore portfolio P&L; fixed-trade cost comparisons must be distinguished from adaptive portfolio simulations.

## Risk and paper-trading infrastructure

The current shared live stress model evaluates 168 combinations of seven spot shocks (-20%, -10%, -5%, 0%, +5%, +10%, +20%), six IV shocks (-10, -5, 0, +5, +10, +20 volatility points), and four elapsed-time horizons (0, 1, 3, 7 calendar days). The original historical portfolio experiment used 28 scenarios and fixed entry reserves; its results should not be interpreted as validation of the expanded live model.

The paper desk includes signal scanning, four-leg construction, risk-constrained sizing, manual paper-order approval, fill reconciliation, portfolio Greek aggregation, hedge and exit reviews, persistent execution locks, a realized P&L ledger, and a Streamlit journal dashboard. The unified engine is read-only with respect to broker orders. Separate execution paths are intentionally gated and remain subject to broker validation.

## Start here

The implementation lives in `equity_derivatives/`, grouped by domain. Command-line entry points are collected in `scripts/`.

- `scripts/main.py` — interactive historical and simulated market analysis.
- `scripts/unified_paper_engine.py` — unified paper-desk orchestration.
- `scripts/unified_paper_dashboard.py` — Streamlit viewer for cached paper-desk journals.
- `scripts/test_paper_integration.py` — offline, isolated paper-desk integration checks.
- `scripts/test_expanded_risk.py` — focused expanded-risk stress test.

Run package modules directly with `py -m equity_derivatives.<area>.<module>`, or use the corresponding script in `scripts/`.

## Setup

Create and activate a virtual environment, then install dependencies (Windows PowerShell):

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
py -m pip install -r requirements.txt
```

Copy `.env.example` to `.env` only when market-data or Alpaca paper credentials are required. `.env` is ignored by Git. Never commit credentials. Appropriate OPRA/SIP entitlements are required for execution-qualified market data; indicative or stale data is preview-only.

## Key commands

Run interactive research analysis (fetches market data; paper submission is disabled by default):

```powershell
py scripts/main.py
```

Run offline checks (no broker access or order submission):

```powershell
py scripts/test_paper_integration.py
py scripts/test_expanded_risk.py
py scripts/unified_paper_engine.py --self-test
py scripts/unified_paper_dashboard.py --self-test
```

Run the read-only paper-desk workflow:

```powershell
py scripts/unified_paper_engine.py --scan
py scripts/unified_paper_engine.py --entry
py scripts/unified_paper_engine.py --monitor
py scripts/unified_paper_engine.py --hedge
py scripts/unified_paper_engine.py --exit
py scripts/unified_paper_engine.py --dashboard
```

These stages preview and record observations; they do not submit orders. `--scan` is restricted to the final five minutes of the NYSE regular session. Entry eligibility is reviewed during the following session's opening window.

Start the repeated monitor/hedge/exit review loop (stop with Ctrl+C):

```powershell
py scripts/unified_paper_engine.py --watch --interval 300
```

Launch the read-only Streamlit dashboard:

```powershell
py -m streamlit run scripts/unified_paper_dashboard.py
```

## Repository areas

| Path | Responsibility |
|---|---|
| `equity_derivatives/core/` | Pricing, market data, portfolio, valuation and P&L primitives |
| `equity_derivatives/live/` | Live observations, paper execution, hedging and risk |
| `equity_derivatives/paper/` | Paper-desk orchestration, journals and dashboards |
| `equity_derivatives/historical/` | Historical data, backtests, attribution, diagnostics and calibration |
| `equity_derivatives/research/` | Forecasting, volatility, signals and quantitative research |
| `equity_derivatives/tests/` | Offline and isolated test scripts |
| `equity_derivatives/paths.py` | Shared repository-root paths |
| `scripts/` | Command-line entry points |
| `data/` | Local datasets, research outputs and option cache |
| `reports/` | Generated charts and text reports |
| `runtime/` | Journals, execution markers, ledger exports and database |

Local data, reports, runtime files and `.env` are Git-ignored.

## Validation and limitations

The offline end-to-end integration suite passed with synthetic fills and without broker access or modifications to actual journals or positions. Successful four-leg broker fills, hedge and exit execution, and post-exit recovery remain unvalidated. Prospective performance has not been established.

- Historical signals and trades overlap; selected samples are small and not independent. Strategy selection and sensitivity tests reuse historical data.
- Daily option bars may be missing or asynchronous. Modeled execution prices and costs do not guarantee executable fills.
- European Black-Scholes-Merton pricing approximates American-style SPY options; early assignment, dividends, financing, borrow and broker margin are not fully modeled.
- Stress scenarios hold stock exposure fixed and are not maximum-loss guarantees. Historical risk reserves are fixed at entry; the live monitor uses expanded repricing scenarios.
- Protective wings cap the option package's expiration loss, not the combined dynamically hedged strategy's loss.
- Shared stock hedge allocation, actual fees, and post-exit reconciliation require further operational validation.
- Live data and journal snapshots may be stale or asynchronous; failed validation blocks new execution.

**Research and paper trading only.** This project does not establish profitable live trading or constitute investment advice.
#   e q u i t y - d e r i v a t i v e s  
 #   e q u i t y - d e r i v a t i v e s  
 