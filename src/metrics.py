"""Shared evaluation metrics for symbolic-regression experiments (GP, PySR, LLM-SR).

Every method must be scored with these exact functions so results are comparable.
Equations are always passed in as SymPy expressions (convert gplearn / PySR / LLM-SR
output to SymPy first, then call canonicalize()).
"""
from __future__ import annotations

import numpy as np
import sympy as sp

# Canonical variable used when comparing equations (semi-major axis, AU)
X = sp.Symbol("a", positive=True)


# --------------------------------------------------------------------------- #
# Expression helpers
# --------------------------------------------------------------------------- #
def canonicalize(expr, var: sp.Symbol = X) -> sp.Expr:
    """Rename the single free symbol (x0, a, ...) to the canonical symbol."""
    expr = sp.sympify(expr)
    free = list(expr.free_symbols)
    if len(free) == 1:
        expr = expr.subs(free[0], var)
    return expr


def round_constants(expr: sp.Expr, ndigits: int = 2) -> sp.Expr:
    """Round every float constant and turn it into an exact rational (3.0001 -> 3)."""
    expr = sp.sympify(expr)
    rep = {f: sp.nsimplify(round(float(f), ndigits), rational=True) for f in expr.atoms(sp.Float)}
    return sp.simplify(expr.xreplace(rep))


def count_nodes(expr: sp.Expr) -> int:
    """Node count of the SymPy tree after simplification (one shared definition of complexity)."""
    expr = sp.simplify(sp.sympify(expr))
    return sum(1 for _ in sp.preorder_traversal(expr))


# --------------------------------------------------------------------------- #
# 1. Recovery
# --------------------------------------------------------------------------- #
def is_recovered(expr, true_expr, var: sp.Symbol = X, ndigits: int = 2,
                 allow_additive: bool = False) -> bool:
    """True if `expr` equals `true_expr` up to a free multiplicative constant
    (optionally also an additive constant, as in SRBench), after rounding constants.

    Example: 1.0002*a**3.0001 -> rounds to a**3 -> recovered for true_expr = a**3.
    """
    try:
        e = round_constants(canonicalize(expr, var), ndigits)
        t = sp.simplify(true_expr)
        if e == 0 or not e.has(var):
            return False
        ratio = sp.simplify(e / t)
        if not ratio.has(var) and ratio != 0 and ratio.is_finite:
            return True
        if allow_additive:
            diff = sp.simplify(e - t)
            return not diff.has(var)
    except Exception:
        pass
    return False


# --------------------------------------------------------------------------- #
# 2/3. Accuracy metrics
# --------------------------------------------------------------------------- #
def nmse(y_true, y_pred) -> float:
    """Sum of squared errors scaled by the spread of the true values."""
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    denom = np.sum((y_true - y_true.mean()) ** 2)
    return float(np.sum((y_true - y_pred) ** 2) / denom) if denom > 0 else float("nan")


def r2(y_true, y_pred) -> float:
    return 1.0 - nmse(y_true, y_pred)


def acc_tau(y_true, y_pred, tau: float = 0.1) -> bool:
    """Acc_tau: pass if the largest relative error is below tau."""
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    if not np.all(np.isfinite(y_pred)):
        return False
    return bool(np.max(np.abs((y_pred - y_true) / y_true)) < tau)


# --------------------------------------------------------------------------- #
# 5. Constant accuracy
# --------------------------------------------------------------------------- #
def power_law_terms(expr, var: sp.Symbol = X):
    """Return (coefficient, exponent) if expr is a single monomial c*var**p, else None."""
    e = sp.simplify(canonicalize(expr, var))
    coeff, exp = e.as_coeff_exponent(var)
    if coeff.has(var) or sp.simplify(exp).has(var) or coeff == 0:
        return None
    return float(coeff), float(exp)


def pct_error(value: float, reference: float) -> float:
    return abs(value - reference) / abs(reference) * 100.0


# --------------------------------------------------------------------------- #
# 10. Units check (Kepler)
# --------------------------------------------------------------------------- #
def kepler_units_ok(expr, var: sp.Symbol = X, expected_exponent: float = 3.0, ndigits: int = 1) -> bool:
    """T^2 [yr^2] vs a [AU]: dimensionally valid iff the equation is a single power law
    c * a**3 (the constant c absorbs yr^2/AU^3). Sums of different powers mix units -> fail."""
    try:
        terms = power_law_terms(round_constants(canonicalize(expr, var), ndigits), var)
    except Exception:
        return False
    return terms is not None and abs(terms[1] - expected_exponent) < 1e-9


# --------------------------------------------------------------------------- #
# 5b. Exponent of the dominant power-law term (added in v2)
# --------------------------------------------------------------------------- #
def dominant_exponent(expr, var: sp.Symbol = X):
    """Largest exponent among the terms of a polynomial-like expression c1*var**p1 + c2*var**p2 + ...

    Lets `0.7776*a**2.9968 - 0.0008` be scored on its exponent (2.9968) even though it is not a pure
    power law. Returns None if any term is not a monomial in `var` (exp, ratios, nested powers, ...).
    """
    try:
        e = sp.expand(canonicalize(expr, var))
        exps, mags = [], []
        for t in sp.Add.make_args(e):
            coeff, exp = t.as_coeff_exponent(var)
            exp = sp.sympify(exp)
            if coeff.has(var) or exp.has(var) or not exp.is_number:
                return None
            exps.append(float(exp))
            mags.append(abs(float(coeff)) * 10.0 ** float(exp))   # size of the term at var = 10 (inside both the raw and rescaled data ranges)
        # the term that contributes most, not the highest power: `1.006*a**3 - 0.0019*a**4` is a cubic law
        return exps[mags.index(max(mags))] if exps else None
    except Exception:
        return None
