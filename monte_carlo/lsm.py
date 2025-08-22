
import numpy as np
from dataclasses import dataclass
from typing import Literal

OptionType = Literal["call", "put"]

@dataclass
class LSMParams:
    S0: float
    K: float
    r: float
    sigma: float
    T: float
    paths: int = 100_000
    steps: int = 50
    seed: int | None = 42
    poly_degree: int = 2  # degree for regression basis

def lsm_american(params: LSMParams, option: OptionType) -> tuple[float, float]:
    """Longstaff-Schwartz for American options (no dividends)."""
    if params.seed is not None:
        np.random.seed(params.seed)

    dt = params.T / params.steps
    disc = np.exp(-params.r * dt)

    # Simulate paths
    S = np.empty((params.steps + 1, params.paths), dtype=np.float64)
    S[0] = params.S0
    drift = (params.r - 0.5 * params.sigma**2) * dt
    vol = params.sigma * np.sqrt(dt)
    for t in range(1, params.steps + 1):
        z = np.random.randn(params.paths)
        S[t] = S[t-1] * np.exp(drift + vol * z)

    if option == "call":
        payoff = np.maximum(S - params.K, 0.0)
    else:
        payoff = np.maximum(params.K - S, 0.0)

    # Cashflows at maturity
    CF = payoff[-1].copy()

    # Backward induction
    for t in range(params.steps - 1, 0, -1):
        itm = payoff[t] > 0
        X = S[t, itm]
        Y = CF[itm] * disc  # discounted continuation values

        if X.size == 0:
            CF *= disc
            continue

        # Basis: [1, S, S^2, ...] up to poly_degree
        A = np.vstack([X**k for k in range(params.poly_degree + 1)]).T
        coeff, *_ = np.linalg.lstsq(A, Y, rcond=None)
        continuation = A @ coeff

        exercise = payoff[t, itm] > continuation
        exercised_idx = np.where(itm)[0][exercise]
        continued_idx = np.where(itm)[0][~exercise]

        CF[exercised_idx] = payoff[t, itm][exercise]
        CF[continued_idx] *= disc

        non_itm_idx = np.where(~itm)[0]
        CF[non_itm_idx] *= disc

    price = np.mean(CF) * np.exp(-params.r * dt)  # discount from t=1 to t=0
    stderr = np.std(CF, ddof=1) / np.sqrt(params.paths) * np.exp(-params.r * dt)
    return price, stderr
