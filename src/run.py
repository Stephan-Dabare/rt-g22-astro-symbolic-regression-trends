import argparse
import time
import tomllib
from pathlib import Path

import pandas as pd

import equations
import evaluate

ROOT = Path(__file__).resolve().parents[1]
RESULTS_ROOT = ROOT / "results"
def load_pysr():
    from methods import pysr_gp
    return pysr_gp
METHODS = {
    "pysr": None,
}


def main():
    with open(ROOT / "config.toml", "rb") as f:
        cfg = tomllib.load(f)
    parser = argparse.ArgumentParser()
    parser.add_argument("method", choices=METHODS)
    parser.add_argument("equation", choices=cfg["equations"])
    args = parser.parse_args()

    eq = equations.load(cfg["equations"][args.equation])
    X, y, symbols = eq["X"], eq["y"], eq["symbols"]
    split = evaluate.split_outer(X, y, cfg["test_fraction"])
    method = (
        load_pysr()
        if args.method == "pysr"
        else METHODS[args.method]
    )

    params = cfg["methods"][args.method]

    rows = []
    for seed in range(cfg["seeds"]):
        def fit(X_fit, y_fit):
            return method.fit(X_fit, y_fit, seed, symbols, params)

        start = time.perf_counter()
        expr, predict, tried = fit(split[0], split[1])
        runtime = time.perf_counter() - start
        y_cv = evaluate.cv_predictions(fit, X, y, cfg["cv_folds"])

        row = {"method": args.method, "equation": args.equation, "seed": seed}
        row |= evaluate.score(expr, predict, symbols, eq, split, y_cv, y, cfg["simplify_max_nodes"])
        row |= {"runtime_s": round(runtime, 2), "equations_tried": tried}
        rows.append(row)
        print(f"seed={seed:2d} recovered={row['recovered']!s:5s} nmse={row['nmse']:.4g} {row['simplified']}")

    df = pd.DataFrame(rows)
    summary = evaluate.summarise(df)
    RESULTS = RESULTS_ROOT / args.method
    RESULTS.mkdir(parents=True, exist_ok=True)
    df.to_csv(RESULTS / f"{args.method}_{args.equation}.csv", index=False)
    summary.to_frame().T.assign(method=args.method, equation=args.equation).to_csv(
        RESULTS / f"{args.method}_{args.equation}_summary.csv", index=False
    )
    print(summary.to_string())


if __name__ == "__main__":
    main()
