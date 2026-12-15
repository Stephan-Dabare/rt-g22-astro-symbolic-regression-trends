import numpy as np
import pandas as pd
import sympy as sp


def nmse(y_pred, y):
    return float(np.mean((y_pred - y) ** 2) / np.var(y))


def split_outer(X, y, test_fraction):
    order = np.argsort(X[:, 0])
    n_test = round(len(y) * test_fraction)
    train, test = order[:-n_test], order[-n_test:]
    return X[train], y[train], X[test], y[test]


def cv_predictions(fit, X, y, folds):
    order = np.random.default_rng(0).permutation(len(y))
    y_pred = np.empty(len(y))
    for test in np.array_split(order, min(folds, len(y))):
        train = np.setdiff1d(order, test)
        y_pred[test] = fit(X[train], y[train])[1](X[test])
    return y_pred


def check_translation(expr, symbols, X, y_pred):
    if expr.has(sp.zoo, sp.nan):
        return False
    with np.errstate(all="ignore"):
        values = sp.lambdify(symbols, expr, "numpy")(*X.T) * np.ones(len(X))
    return bool(np.allclose(values, y_pred, rtol=1e-6, atol=1e-9))


def node_count(expr):
    return sum(1 for _ in sp.preorder_traversal(expr))


def matches_law(expr, law):
    rest = sp.simplify(expr / law)
    return bool(rest.is_number and rest.is_finite and rest != 0)


def match_template(expr, template, symbols):
    wilds = {s: sp.Wild(s.name, exclude=symbols) for s in template.free_symbols - set(symbols)}
    found = expr.match(template.xreplace(wilds)) or {}
    values = [found.get(w) for w in wilds.values()]
    if any(v is None or not (v.is_real and v.is_finite) for v in values):
        return {}
    return {s.name: float(found[w]) for s, w in wilds.items()}


def score(expr, predict, symbols, eq, split, y_cv, y, max_nodes):
    X_train, _, X_test, y_test = split
    valid = check_translation(expr, symbols, X_train, predict(X_train))
    nodes = node_count(expr)
    simplified = sp.simplify(expr) if valid and nodes <= max_nodes else None
    fitted = match_template(simplified, eq["template"], symbols) if simplified is not None else {}
    reference = eq["reference"]
    errors = [abs(fitted[k] - v) / abs(v) * 100 for k, v in reference.items() if k in fitted]
    nmse_cv = nmse(y_cv, y)
    return {
        "expression": str(expr),
        "simplified": str(simplified) if simplified is not None else "",
        "translation_ok": valid,
        "complexity": node_count(simplified) if simplified is not None else nodes,
        "recovered": simplified is not None and matches_law(simplified, eq["law"]),
        "nmse": nmse_cv,
        "r2": 1 - nmse_cv,
        "extrapolation_nmse": nmse(predict(X_test), y_test),
        **{f"fitted_{k}": fitted.get(k, np.nan) for k in reference},
        "constant_error_pct": float(np.mean(errors)) if len(errors) == len(reference) else np.nan,
    }


def summarise(df):
    return pd.Series({
        "recovery_rate": df["recovered"].mean(),
        "nmse": df["nmse"].median(),
        "r2": df["r2"].median(),
        "extrapolation_nmse": df["extrapolation_nmse"].median(),
        "complexity": df["complexity"].median(),
        "constant_error_pct": df["constant_error_pct"].median(),
        "nmse_std": df["nmse"].std(),
        "distinct_equations": df["simplified"].where(df["simplified"] != "", df["expression"]).nunique(),
        "runtime_s": df["runtime_s"].median(),
        "equations_tried": df["equations_tried"].median(),
    })
