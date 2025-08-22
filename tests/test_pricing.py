from monte_carlo.pricing import MCParams, mc_european, mc_european_antithetic, mc_european_control_variate, black_scholes_price

def test_european_mc_close_to_bs():
    params = MCParams(S0=100, K=100, r=0.05, sigma=0.2, T=1.0, paths=200000, steps=1, seed=1)
    for option in ["call", "put"]:
        mc, se = mc_european(params, option)
        bs = black_scholes_price(100, 100, 0.05, 0.2, 1.0, option)
        assert abs(mc - bs) < max(0.02, 5 * se)

def test_variance_reduction_antithetic():
    params = MCParams(S0=100, K=100, r=0.05, sigma=0.2, T=1.0, paths=100000, steps=1, seed=2)
    mc_plain, se_plain = mc_european(params, "call")
    mc_anti, se_anti = mc_european_antithetic(params, "call")
    assert se_anti < se_plain * 0.85

def test_variance_reduction_control():
    params = MCParams(S0=100, K=100, r=0.05, sigma=0.2, T=1.0, paths=100000, steps=1, seed=3)
    mc_plain, se_plain = mc_european(params, "call")
    mc_cv, se_cv = mc_european_control_variate(params, "call")
    assert se_cv < se_plain * 0.85
