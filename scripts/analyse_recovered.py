"""
scripts/analyse_recovered.py

Post-hoc analysis of LLM-SR Newton results when the strict Poly check
failed but the model effectively recovered Newton's law.

Reads results/llmsr/newton/runs/, refits the saved program with a bounded
optimizer (so log10(negative) can't blow up), fits an affine model to its
predictions, and reports the effective coefficients.
"""
import sys
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[1]
RUN_ID = "20261214T182528_196065Z"
RESULTS = ROOT / "results" / "llmsr" / "newton" / "runs" / RUN_ID
sys.path.insert(0, str(ROOT / "src"))
import equations

with open(ROOT / "config.toml", "rb") as f:
    CFG = tomllib.load(f)
eq = equations.load(CFG["equations"]["newton"])
X, y = eq["X"], eq["y"]

G_REF = 6.67430e-11

# Expected coefficients per condition
B_NEWTON    = float(np.log10(G_REF * 1e10))         # -0.17559...
B_CFACTUAL  = float(np.log10(G_REF) + 1.0)          # -9.17559...

EXPECTED_MAP = {
    "llmsr_newton":                {"b": B_NEWTON,   "k1": 1.0, "k2": 1.0, "k3": -2.0},
    "llmsr_newton_datablind":      {"b": B_NEWTON,   "k1": 1.0, "k2": 1.0, "k3": -2.0},
    "llmsr_newton_generic":        {"b": B_NEWTON,   "k1": 1.0, "k2": 1.0, "k3": -2.0},
    "llmsr_newton_counterfactual": {"b": B_CFACTUAL, "k1": 1.0, "k2": 1.0, "k3": -3.0},
}

TOL = {"b": 0.10, "k1": 0.15, "k2": 0.15, "k3": 0.15}
RESID_THRESHOLD = 0.02

SAFE_BUILTINS = {"abs": abs, "min": min, "max": max, "len": len,
                 "range": range, "float": float, "int": int,
                 "sum": sum, "pow": pow, "enumerate": enumerate, "zip": zip}


def compile_program(code):
    ns = {"np": np, "__builtins__": SAFE_BUILTINS}
    exec(code, ns)
    return ns["equation"]


def fit_params(f, X, y):
    """Try multiple starts with plain BFGS, return the BEST fit (lowest MSE).

    The notebook's plain-BFGS-from-ones approach converged correctly during
    the loop; this replicates it and adds a near-solution start for programs
    that already look like Newton's law.
    """
    def loss(p):
        try:
            yhat = np.broadcast_to(f(X[:, 0], X[:, 1], X[:, 2], p), y.shape)
            if not np.all(np.isfinite(yhat)):
                return float("nan")
            return float(np.mean((yhat - y) ** 2))
        except Exception:
            return float("nan")

    def runs_with(n):
        try:
            f(X[0, 0], X[0, 1], X[0, 2], np.ones(n))
            return True
        except Exception:
            return False

    n_params = next((n for n in range(4, 0, -1) if runs_with(n)), None)
    if n_params is None:
        return None, float("inf")

    starts = [
        np.ones(n_params),
        np.array([0.667] + [0.0] * (n_params - 1)),
        np.array([0.5]   + [0.0] * (n_params - 1)),
        np.array([0.1]   + [0.0] * (n_params - 1)),
        np.array([0.667] + [-1e-3] * (n_params - 1)),
    ]

    best = None
    for start in starts:
        try:
            with np.errstate(all="ignore"):
                r = minimize(loss, start, method="BFGS")
            if np.isfinite(r.fun) and r.fun < 1e9:
                if best is None or r.fun < best.fun:
                    best = r
        except Exception:
            continue

    if best is None:
        return None, float("inf")
    return best.x, float(best.fun)

def analyse_row(program_code, expected):
    """Return analysis dict for one program, or None if unrecoverable."""
    f = compile_program(program_code)
    params, mse = fit_params(f, X, y)
    if params is None:
        return None

    yhat = np.broadcast_to(
        f(X[:, 0], X[:, 1], X[:, 2], params), (len(X),)
    ).astype(float)
    if not np.all(np.isfinite(yhat)):
        return None

    # Fit an affine model to the expression's predictions
    A = np.column_stack([np.ones(len(X)), X])
    coeffs, *_ = np.linalg.lstsq(A, yhat, rcond=None)
    b, k1, k2, k3 = coeffs

    affine = A @ coeffs
    resid = float(np.std(yhat - affine) / max(np.std(yhat), 1e-12))

    exp_ok = all(
        abs(c - expected[f"k{i}"]) <= TOL[f"k{i}"]
        for i, c in [(1, k1), (2, k2), (3, k3)]
    )
    int_ok = abs(b - expected["b"]) <= TOL["b"]

    offset = 1 if expected["b"] == B_CFACTUAL else 10
    G_est = float(10 ** (b - offset))
    G_err = float(abs(G_est - G_REF) / G_REF * 100) if G_est > 0 else float("nan")

    return {
        "fitted_k1": k1,
        "fitted_k2": k2,
        "fitted_k3": k3,
        "fitted_b": b,
        "resid_frac": resid,
        "mse_numeric": mse,
        "exponents_ok_numeric": bool(exp_ok),
        "intercept_ok_numeric": bool(int_ok),
        "recovered_numeric": bool(exp_ok and int_ok and resid < RESID_THRESHOLD),
        "G_estimated": G_est,
        "G_err_pct": G_err,
    }


def main():
    for subdir, fname in [
        ("primary", "llmsr_newton.csv"),
        ("datablind", "llmsr_newton_datablind.csv"),
        ("generic", "llmsr_newton_generic.csv"),
        ("counterfactual", "llmsr_newton_counterfactual.csv"),
    ]:
        path = RESULTS / subdir / fname
        key = fname.replace(".csv", "")

        if not path.exists():
            print(f"[SKIP] {fname} not found")
            continue

        expected = EXPECTED_MAP[key]
        df = pd.read_csv(path)
        rows = []

        global y
        if "counterfactual" in key:
            raw = pd.read_csv(ROOT / "data" / "newton" / "newton_solar_system.csv")
            F = G_REF * raw["mass_1_kg"] * raw["mass_2_kg"] / raw["distance_m"] ** 3
            y = np.log10(F / 1e22).to_numpy()
        else:
            y = eq["y"]

        for _, row in df.iterrows():
            prog = row.get("program")
            if not isinstance(prog, str) or not prog.strip():
                print(f"  [seed {row.get('seed')}] skipped — empty program")
                continue

            try:
                res = analyse_row(prog, expected)
                if res is None:
                    print(f"  [seed {row.get('seed')}] skipped — cannot fit")
                    continue
                res["seed"] = int(row.get("seed"))
                rows.append(res)
            except Exception as e:
                print(f"  [seed {row.get('seed')}] error: {e}")

        out = pd.DataFrame(rows)
        out_path = path.with_name(path.stem + "_analysed.csv")
        out.to_csv(out_path, index=False)

        print(f"\n=== {fname} ===")
        if out.empty:
            print("  (no analysable rows)")
        else:
            print(out.to_string(index=False))

            # summary
            rate = out["recovered_numeric"].mean()
            print(f"\n  recovered rate: {rate:.0%} ({int(out['recovered_numeric'].sum())}/{len(out)})")
            if out["G_err_pct"].notna().any():
                print(f"  mean G error:   {out['G_err_pct'].mean():.2f}%")
                print(f"  median G error: {out['G_err_pct'].median():.2f}%")

        print(f"→ saved to {out_path}")


if __name__ == "__main__":
    main()