import argparse
import time
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd
import sympy as sp

import equations
from methods import gplearn_gp

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
METHODS = {"gplearn": gplearn_gp}


def split_outer(X, y, test_fraction):
    order = np.argsort(X[:, 0])
    n_test = round(len(y) * test_fraction)
    train, test = order[:-n_test], order[-n_test:]
    return X[train], y[train], X[test], y[test]


def check_translation(expr, symbols, X, y_pred):
    if expr.has(sp.zoo, sp.nan):
        return False
    with np.errstate(all="ignore"):
        values = sp.lambdify(symbols, expr, "numpy")(*X.T) * np.ones(len(X))
    return bool(np.allclose(values, y_pred, rtol=1e-6, atol=1e-9))


def fitted_constant(expr, law):
    rest = sp.simplify(expr / law)
    return float(rest) if rest.is_number and rest.is_finite and rest != 0 else np.nan


def run_one(method, params, split, symbols, law, seed, simplify_max_length):
    X_train, y_train, X_test, y_test = split

    start = time.perf_counter()
    expr, length, predict = method.fit(X_train, y_train, seed, symbols, params)
    runtime = time.perf_counter() - start

    simplified, constant = "", np.nan
    if not check_translation(expr, symbols, X_train, predict(X_train)):
        simplified = "<translation mismatch>"
    elif length <= simplify_max_length:
        simplified = str(sp.simplify(expr))
        constant = fitted_constant(expr, law)

    return {
        "seed": seed,
        "expression": str(expr),
        "simplified": simplified,
        "length": length,
        "train_error": float(np.mean(np.abs(predict(X_train) - y_train))),
        "test_rel_error": float(np.mean(np.abs(predict(X_test) - y_test) / np.abs(y_test))),
        "fitted_constant": constant,
        "runtime_s": round(runtime, 2),
        "recovered": not np.isnan(constant),
    }


def main():
    with open(ROOT / "config.toml", "rb") as f:
        cfg = tomllib.load(f)
    parser = argparse.ArgumentParser()
    parser.add_argument("method", choices=METHODS)
    parser.add_argument("equation", choices=cfg["equations"])
    args = parser.parse_args()

    X, y, symbols, law = equations.load(cfg["equations"][args.equation])
    split = split_outer(X, y, cfg["test_fraction"])
    method, params = METHODS[args.method], cfg["methods"][args.method]
    rows = []
    for seed in range(cfg["seeds"]):
        row = {"method": args.method, "equation": args.equation}
        row |= run_one(method, params, split, symbols, law, seed, cfg["simplify_max_length"])
        rows.append(row)
        print(f"seed={seed:2d} recovered={row['recovered']!s:5s} {row['simplified']}")

    df = pd.DataFrame(rows)
    RESULTS.mkdir(exist_ok=True)
    df.to_csv(RESULTS / f"{args.method}_{args.equation}.csv", index=False)
    print(f"recovered {df['recovered'].sum()}/{len(df)}")
    print(df[["length", "test_rel_error", "fitted_constant"]].median())


if __name__ == "__main__":
    main()
