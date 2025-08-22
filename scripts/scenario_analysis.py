import argparse
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from monte_carlo.pricing import MCParams, mc_european, black_scholes_price

def main():
    p = argparse.ArgumentParser(description="Scenario analysis for a European option")
    p.add_argument("--S0", type=float, required=True)
    p.add_argument("--K", type=float, required=True)
    p.add_argument("--r", type=float, required=True)
    p.add_argument("--sigma", type=float, required=True)
    p.add_argument("--T", type=float, required=True)
    p.add_argument("--paths", type=int, default=100000)
    p.add_argument("--steps", type=int, default=1)
    p.add_argument("--option", choices=["call","put"], default="call")
    args = p.parse_args()

    os.makedirs("outputs", exist_ok=True)

    S0s = np.linspace(args.S0 * 0.8, args.S0 * 1.2, 9)
    sigmas = np.linspace(0.1, 0.5, 9)

    rows = []
    for S0 in S0s:
        for s in sigmas:
            params = MCParams(S0=S0, K=args.K, r=args.r, sigma=s, T=args.T, paths=args.paths, steps=args.steps, seed=123)
            price, se = mc_european(params, args.option)
            bs = black_scholes_price(S0, args.K, args.r, s, args.T, args.option)
            rows.append({"S0": S0, "sigma": s, "mc_price": price, "mc_se": se, "bs_price": bs})

    import pandas as pd
    df = pd.DataFrame(rows)
    csv_path = os.path.join("outputs", "scenario_grid.csv")
    df.to_csv(csv_path, index=False)
    print(f"Wrote {csv_path}")

    S0s_curve = np.linspace(args.S0 * 0.8, args.S0 * 1.2, 41)
    mc_curve = []
    bs_curve = []
    for S0 in S0s_curve:
        params = MCParams(S0=S0, K=args.K, r=args.r, sigma=args.sigma, T=args.T, paths=args.paths, steps=args.steps, seed=321)
        p_mc, _ = mc_european(params, args.option)
        p_bs = black_scholes_price(S0, args.K, args.r, args.sigma, args.T, args.option)
        mc_curve.append(p_mc)
        bs_curve.append(p_bs)

    plt.figure()
    plt.plot(S0s_curve, mc_curve, label="MC")
    plt.plot(S0s_curve, bs_curve, label="Black-Scholes", linestyle="--")
    plt.xlabel("Spot price S0")
    plt.ylabel("Option price")
    plt.title(f"MC vs Black-Scholes ({args.option}, T={args.T}, sigma={args.sigma})")
    plt.legend()
    plot_path = os.path.join("outputs", "mc_vs_bs.png")
    plt.savefig(plot_path, bbox_inches="tight", dpi=150)
    print(f"Wrote {plot_path}")

if __name__ == "__main__":
    main()
