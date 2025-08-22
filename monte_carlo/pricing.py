
import numpy as np
from dataclasses import dataclass
from typing import Literal, Tuple

OptionType = Literal["call", "put"]

@dataclass
class MCParams:
    S0: float
    K: float
    r: float
    sigma: float
    T: float
    paths: int = 100_000
    steps: int = 1
    seed: int | None = 42

def _payoff(ST: np.ndarray, K: float, option: OptionType) -> np.ndarray:
    if option == "call":
        return np.maximum(ST - K, 0.0)
    else:
        return np.maximum(K - ST, 0.0)

def black_scholes_price(S0: float, K: float, r: float, sigma: float, T: float, option: OptionType) -> float:
    """Closed-form Black-Scholes price for European options (no dividends)."""
    from math import erf
    if T <= 0 or sigma <= 0:
        if option == "call":
            return max(0.0, S0 - K) * np.exp(-r*T)
        else:
            return max(0.0, K - S0) * np.exp(-r*T)

    d1 = (np.log(S0 / K) + (r + 0.5 * sigma * sigma) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)

    def phi(x: float) -> float:
        return 0.5 * (1.0 + erf(x / np.sqrt(2.0)))

    if option == "call":
        return S0 * phi(d1) - K * np.exp(-r * T) * phi(d2)
    else:
        return K * np.exp(-r * T) * phi(-d2) - S0 * phi(-d1)

def mc_european(params: MCParams, option: OptionType) -> Tuple[float, float]:
    """Plain Monte Carlo for European options using GBM (vectorized). Returns (price, std_error)."""
    if params.seed is not None:
        np.random.seed(params.seed)

    dt = params.T / params.steps
    drift = (params.r - 0.5 * params.sigma**2) * dt
    vol = params.sigma * np.sqrt(dt)

    S = np.full((params.paths,), params.S0, dtype=np.float64)
    for _ in range(params.steps):
        z = np.random.randn(params.paths)
        S = S * np.exp(drift + vol * z)

    payoffs = _payoff(S, params.K, option)
    disc = np.exp(-params.r * params.T)
    price = disc * np.mean(payoffs)
    stderr = disc * np.std(payoffs, ddof=1) / np.sqrt(params.paths)
    return price, stderr

def mc_european_antithetic(params: MCParams, option: OptionType) -> Tuple[float, float]:
    """Monte Carlo with antithetic variates (variance reduction)."""
    if params.seed is not None:
        np.random.seed(params.seed)

    half = params.paths // 2
    dt = params.T / params.steps
    drift = (params.r - 0.5 * params.sigma**2) * dt
    vol = params.sigma * np.sqrt(dt)

    S_plus = np.full((half,), params.S0, dtype=np.float64)
    S_minus = np.full((half,), params.S0, dtype=np.float64)

    for _ in range(params.steps):
        z = np.random.randn(half)
        S_plus = S_plus * np.exp(drift + vol * z)
        S_minus = S_minus * np.exp(drift - vol * z)

    pay_plus = _payoff(S_plus, params.K, option)
    pay_minus = _payoff(S_minus, params.K, option)
    payoffs = 0.5 * (pay_plus + pay_minus)

    disc = np.exp(-params.r * params.T)
    price = disc * np.mean(payoffs)
    stderr = disc * np.std(payoffs, ddof=1) / np.sqrt(half)
    return price, stderr

def mc_european_control_variate(params: MCParams, option: OptionType) -> Tuple[float, float]:
    """Control variate using terminal S_T as control with known mean E[S_T] = S0*exp(rT)."""
    if params.seed is not None:
        np.random.seed(params.seed)

    dt = params.T / params.steps
    drift = (params.r - 0.5 * params.sigma**2) * dt
    vol = params.sigma * np.sqrt(dt)

    S = np.full((params.paths,), params.S0, dtype=np.float64)
    for _ in range(params.steps):
        z = np.random.randn(params.paths)
        S = S * np.exp(drift + vol * z)

    Y = _payoff(S, params.K, option)
    X = S
    X_mean = params.S0 * np.exp(params.r * params.T)

    cov = np.cov(Y, X, ddof=1)
    beta = cov[0, 1] / cov[1, 1] if cov[1,1] > 0 else 0.0

    Y_cv = Y - beta * (X - X_mean)

    disc = np.exp(-params.r * params.T)
    price = disc * np.mean(Y_cv)
    stderr = disc * np.std(Y_cv, ddof=1) / np.sqrt(params.paths)
    return price, stderr
