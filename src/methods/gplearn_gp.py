import numpy as np
import sympy as sp
from gplearn.genetic import SymbolicRegressor

# gplearn's sqrt is sqrt(|u|); its protected div is caught by run.check_translation.
SYMPY_FUNCS = {
    "add": lambda a, b: a + b,
    "sub": lambda a, b: a - b,
    "mul": lambda a, b: a * b,
    "div": lambda a, b: a / b,
    "sqrt": lambda a: sp.sqrt(sp.Abs(a)),
    "sin": sp.sin,
    "cos": sp.cos,
}


def to_sympy(program, symbols):
    nodes = iter(program.program)

    def build():
        node = next(nodes)
        if isinstance(node, (int, np.integer)):
            return symbols[node]
        if isinstance(node, float):
            return sp.Float(node)
        return SYMPY_FUNCS[node.name](*[build() for _ in range(node.arity)])

    return build()


def fit(X, y, seed, symbols, params):
    # gplearn rejects lists for tuple params such as init_depth; TOML only has lists.
    params = {k: tuple(v) if isinstance(v, list) else v for k, v in params.items()}
    model = SymbolicRegressor(**params, random_state=seed)
    model.fit(X, y)
    return to_sympy(model._program, symbols), model._program.length_, model.predict
