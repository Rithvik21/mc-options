import argparse
from monte_carlo.pricing import MCParams, mc_european, mc_european_antithetic, mc_european_control_variate, black_scholes_price
from monte_carlo.lsm import LSMParams, lsm_american

def main():
    p = argparse.ArgumentParser(description="Monte Carlo Option Pricer")
    p.add_argument("--kind", choices=["european","american"], required=True)
    p.add_argument("--option", choices=["call","put"], required=True)
    p.add_argument("--S0", type=float, required=True)
    p.add_argument("--K", type=float, required=True)
    p.add_argument("--r", type=float, required=True)
    p.add_argument("--sigma", type=float, required=True)
    p.add_argument("--T", type=float, required=True)
    p.add_argument("--paths", type=int, default=100000)
    p.add_argument("--steps", type=int, default=50)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--vr", choices=["none","antithetic","control"], default="none", help="variance reduction")
    args = p.parse_args()

    if args.kind == "european":
        params = MCParams(S0=args.S0, K=args.K, r=args.r, sigma=args.sigma, T=args.T, paths=args.paths, steps=args.steps, seed=args.seed)
        if args.vr == "antithetic":
            price, se = mc_european_antithetic(params, args.option)
        elif args.vr == "control":
            price, se = mc_european_control_variate(params, args.option)
        else:
            price, se = mc_european(params, args.option)
        bs = black_scholes_price(args.S0, args.K, args.r, args.sigma, args.T, args.option)
        print(f"[European {args.option}] MC Price = {price:.4f} (SE {se:.4f}) | Black-Scholes = {bs:.4f}")
    else:
        params = LSMParams(S0=args.S0, K=args.K, r=args.r, sigma=args.sigma, T=args.T, paths=args.paths, steps=args.steps, seed=args.seed)
        price, se = lsm_american(params, args.option)
        print(f"[American {args.option}] LSM Price = {price:.4f} (SE {se:.4f})")

if __name__ == "__main__":
    main()
