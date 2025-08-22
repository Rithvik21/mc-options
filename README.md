# Monte Carlo Option Pricing

Implements:
- European options (Monte Carlo + Black-Scholes check)
- Variance reduction (antithetic, control variate)
- American options via Longstaff-Schwartz (LSM)
- Scenario analysis and basic sensitivities

Quickstart:
    python scripts/run_pricer.py --kind european --option call --S0 100 --K 100 --r 0.05 --sigma 0.2 --T 1 --paths 200000 --steps 1 --vr antithetic
    python scripts/run_pricer.py --kind american --option put --S0 100 --K 100 --r 0.05 --sigma 0.2 --T 1 --paths 100000 --steps 50
    python scripts/scenario_analysis.py --S0 100 --K 100 --r 0.05 --sigma 0.2 --T 1 --paths 100000
