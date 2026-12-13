
import numpy as np
import sympy as sp
from pysr import PySRRegressor


def fit(X, y, seed, symbols, params):
    """
    Fit a PySR symbolic regression model.

    Uses the same interface as the existing
    gplearn implementation.
    """

    X = np.asarray(X)
    y = np.asarray(y).reshape(-1)

    # Internal variable names used by PySR
    variable_names = [
        f"x{i}" for i in range(X.shape[1])
    ]

    # Create the symbolic regression model
    model = PySRRegressor(
        **params,
        random_state=seed,
        deterministic=True,
        parallelism="serial",
        progress=False,
        verbosity=0,
    )

    # Discover equations from training data
    model.fit(
        X,
        y,
        variable_names=variable_names,
    )

    # Obtain the discovered mathematical expression
    expr = model.sympy()

    # Convert PySR variable names to the project's
    # existing mathematical symbols
    symbol_mapping = dict(zip(variable_names, symbols))

    expr = expr.xreplace({
        s: symbol_mapping[s.name]
        for s in expr.free_symbols
        if s.name in symbol_mapping
    }) 

    # Total equation evaluations are not yet measured.
    # Do not confuse the hall of fame with search cost.
    tried = np.nan

    return expr, model.predict, tried
