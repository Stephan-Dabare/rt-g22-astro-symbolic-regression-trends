"""Koza (1992)-style GP re-run: rediscover Kepler's third law with gplearn."""

import time
from pathlib import Path

import numpy as np
import pandas as pd
import sympy as sp
from gplearn.genetic import SymbolicRegressor

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RESULTS = ROOT / "results"
SEEDS = range(5)

x = sp.Symbol("x", positive=True)
SYMPY_FUNCS = {
    "add": lambda a, b: a + b,
    "sub": lambda a, b: a - b,
    "mul": lambda a, b: a * b,
    "div": lambda a, b: a / b,
    # gplearn's protected sqrt is sqrt(|u|)
    "sqrt": lambda a: sp.sqrt(sp.Abs(a)),
    "X0": x,
}


def load_pmlb_kepler():
    df = pd.read_csv(DATA / "first_principles_kepler.tsv.gz", sep="\t")
    return df["a"].to_numpy(), df["target"].to_numpy()


def make_synthetic(n=50, noise=0.01, seed=42):
    rng = np.random.default_rng(seed)
    a = np.sort(rng.uniform(0.3, 10.0, n))
    p = np.sqrt(a**3) * (1 + noise * rng.standard_normal(n))
    pd.DataFrame({"a": a, "target": p}).to_csv(DATA / "synthetic_kepler.csv", index=False)
    return a, p


def to_sympy(program):
    return sp.simplify(sp.sympify(str(program), locals=SYMPY_FUNCS))


def matches_law(expr, log_space, slope_tol=0.02):
    """Raw: P = c * a^(3/2) for some constant c. Log: log P = 1.5 log a + c."""
    if log_space:
        slope = sp.diff(expr, x)
        return bool(slope.free_symbols == set() and slope.is_finite and abs(float(slope) - 1.5) <= slope_tol * 1.5)
    ratio = sp.simplify(expr / x ** sp.Rational(3, 2))
    return ratio.free_symbols == set() and bool(ratio.is_finite) and ratio != 0


def koza_regressor(seed):
    return SymbolicRegressor(
        population_size=1000,
        generations=30,
        function_set=("add", "sub", "mul", "div", "sqrt"),
        const_range=(-1.0, 1.0),
        init_depth=(2, 6),
        init_method="half and half",
        tournament_size=7,
        p_crossover=0.7,
        p_subtree_mutation=0.1,
        p_hoist_mutation=0.0,
        p_point_mutation=0.1,
        parsimony_coefficient=0.01,
        metric="mse", # Mean Squared Error
        random_state=seed,
        n_jobs=1,
    )


def run_one(dataset, transform, a, p, seed):
    X, y = (np.log(a), np.log(p)) if transform == "log" else (a, p)
    model = koza_regressor(seed)
    start = time.perf_counter()
    model.fit(X.reshape(-1, 1), y)
    runtime = time.perf_counter() - start
    prog = model._program
    try:
        expr = to_sympy(prog)
        simplified, recovered = str(expr), matches_law(expr, transform == "log")
    except Exception as e:
        simplified, recovered = f"<sympy error: {e}>", False
    return {
        "dataset": dataset,
        "transform": transform,
        "seed": seed,
        "program": str(prog),
        "simplified": simplified,
        "length": prog.length_,
        "train_mse": float(np.mean((model.predict(X.reshape(-1, 1)) - y) ** 2)),
        "runtime_s": round(runtime, 2),
        "recovered": recovered,
    }


def main():
    RESULTS.mkdir(exist_ok=True)
    datasets = {"pmlb_kepler": load_pmlb_kepler(), "synthetic": make_synthetic()}
    rows = []
    for name, (a, p) in datasets.items():
        for transform in ("raw", "log"):
            for seed in SEEDS:
                row = run_one(name, transform, a, p, seed)
                rows.append(row)
                print(f"{name:12s} {transform:4s} seed={seed} recovered={row['recovered']!s:5s} {row['simplified']}")
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "historical_test.csv", index=False)
    print(df.groupby(["dataset", "transform"])["recovered"].agg(["sum", "count"]))


if __name__ == "__main__":
    main()
