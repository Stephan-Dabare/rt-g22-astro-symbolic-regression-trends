from pathlib import Path

import pandas as pd
import sympy as sp

DATA = Path(__file__).resolve().parents[1] / "data"


def load(cfg):
    df = pd.read_csv(DATA / cfg["file"])
    if "sample" in cfg:
        df = df.sample(cfg["sample"], random_state=0)
    symbols = sp.symbols(list(cfg["inputs"]), positive=True)
    names = dict(zip(cfg["inputs"], symbols))
    return {
        "X": df[list(cfg["inputs"].values())].to_numpy(),
        "y": df.eval(cfg["target"]).to_numpy(),
        "symbols": symbols,
        "law": sp.sympify(cfg["law"], locals=names),
        "template": sp.sympify(cfg["template"], locals=names),
        "reference": cfg["reference"],
    }
