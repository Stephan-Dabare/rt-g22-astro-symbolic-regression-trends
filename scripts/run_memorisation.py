"""
scripts/run_memorisation.py

Run the four Newton memorisation conditions sequentially in a single
process. Uses Qwen2.5-Coder via Ollama.

python scripts/run_memorisation.py --seeds 1 --rounds 20

Usage:
    python scripts/run_memorisation.py                       # all four, 1 seed × 20 rounds
    python scripts/run_memorisation.py --seeds 3 --rounds 20
    python scripts/run_memorisation.py --conditions primary  # single condition
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd

# Reuse the working comparison machinery
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.compare_models_llmsr import (
    CFG, ROOT, RESULTS_DIR,
    compile_program, create_client, evaluate_candidate,
    fit_params, initial_program, llmsr_search,
    newton_recovery, predictor, to_sympy, MODELS,
)

# ---- Override the model to always use Qwen ----
MODEL_KEY = "qwen"
MODEL_NAME = MODELS[MODEL_KEY]["name"]
MODEL_MAX_TOKENS = MODELS[MODEL_KEY]["max_tokens"]

import scripts.compare_models_llmsr as cmp
cmp.MODELS[MODEL_KEY]["name"] = MODEL_NAME

CONDITIONS = {
    "primary":        dict(DATA_PREVIEW=True,  DESCRIPTION_MODE="newton",  COUNTERFACTUAL=False),
    "datablind":      dict(DATA_PREVIEW=False, DESCRIPTION_MODE="newton",  COUNTERFACTUAL=False),
    "generic":        dict(DATA_PREVIEW=True,  DESCRIPTION_MODE="generic", COUNTERFACTUAL=False),
    "counterfactual": dict(DATA_PREVIEW=True,  DESCRIPTION_MODE="newton",  COUNTERFACTUAL=True),
}

OUT_DIR = ROOT / "results"
OUT_DIR.mkdir(exist_ok=True)


def run_condition(name, cfg_overrides, seeds, iterations):
    print(f"\n{'='*70}")
    print(f"CONDITION: {name}")
    print(f"  DATA_PREVIEW     = {cfg_overrides['DATA_PREVIEW']}")
    print(f"  DESCRIPTION_MODE = {cfg_overrides['DESCRIPTION_MODE']}")
    print(f"  COUNTERFACTUAL   = {cfg_overrides['COUNTERFACTUAL']}")
    print(f"  Model            = {MODEL_NAME}")
    print(f"  Seeds            = {seeds}")
    print(f"  Rounds           = {iterations}")
    print(f"{'='*70}")

    # Inject the switch settings into the notebook-global cfg via monkey-patch
    # (the compare_models module reads these module-level constants)
    cmp.DATA_PREVIEW     = cfg_overrides["DATA_PREVIEW"]
    cmp.DESCRIPTION_MODE = cfg_overrides["DESCRIPTION_MODE"]
    cmp.COUNTERFACTUAL   = cfg_overrides["COUNTERFACTUAL"]

    # Adjust the expected coefficients for counterfactual
    if cfg_overrides["COUNTERFACTUAL"]:
        cmp.EXPECTED = {
            "k1": 1.0, "k2": 1.0, "k3": -3.0,
            "b": float(__import__("numpy").log10(6.67430e-11) + 1.0),
        }
    else:
        cmp.EXPECTED = {
            "k1": 1.0, "k2": 1.0, "k3": -2.0,
            "b": float(__import__("numpy").log10(6.67430e-11 * 1e10)),
        }

    # Load data
    eq = cmp.equations.load(CFG["equations"]["newton"])
    X, y, symbols = eq["X"], eq["y"], eq["symbols"]

    # Counterfactual: rebuild y
    if cfg_overrides["COUNTERFACTUAL"]:
        import numpy as np
        raw = pd.read_csv(ROOT / "data" / "newton" / "newton_solar_system.csv")
        G_REF = 6.67430e-11
        F_cf = G_REF * raw["mass_1_kg"] * raw["mass_2_kg"] / raw["distance_m"] ** 3
        y = np.log10(F_cf / 1e22).to_numpy()

    split = cmp.evaluate.split_outer(X, y, CFG["test_fraction"])
    X_train, y_train, X_test, y_test = split

    # Run each seed
    from scripts.compare_models_llmsr import create_logger
    rows = []
    for seed in range(seeds):
        t0 = time.perf_counter()
        logger = create_logger(f"memorisation_{name}", seed)
        best, candidates, samples, stats = llmsr_search(
            MODEL_KEY, X_train, y_train, symbols, iterations, seed, logger
        )
        runtime = time.perf_counter() - t0

        if best is None:
            row = {"condition": name, "seed": seed, "recovered": False,
                   "runtime_s": runtime, **stats}
        else:
            ev = evaluate_candidate(best, X, y, symbols, split, quick=False)
            row = {"condition": name, "seed": seed, "runtime_s": runtime,
                   "model": MODEL_KEY, "model_name": MODEL_NAME,
                   **stats, **ev}

        rows.append(row)
        print(f"  seed={seed}  recovered={row['recovered']}  "
              f"G_err={row.get('G_relative_error_pct', float('nan')):.2f}%")

    df = pd.DataFrame(rows)
    out_path = OUT_DIR / f"llmsr_newton_{name}.csv" if name != "primary" else OUT_DIR / "llmsr_newton.csv"
    df.to_csv(out_path, index=False)
    print(f"\nSaved → {out_path}")
    return df


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, default=1)
    p.add_argument("--rounds", type=int, default=20)
    p.add_argument("--conditions", default="primary,datablind,generic,counterfactual")
    args = p.parse_args()

    wanted = [c.strip() for c in args.conditions.split(",") if c.strip()]
    for name in wanted:
        if name not in CONDITIONS:
            print(f"[SKIP] unknown condition: {name}")
            continue
        try:
            run_condition(name, CONDITIONS[name], args.seeds, args.rounds)
        except Exception as e:
            print(f"[ERROR] {name}: {e}")
            import traceback; traceback.print_exc()

    # Final summary if all four exist
    from scripts.compare_models_llmsr import run_comparison  # not used, just ensure module loads
    all_files = {
        "primary": "llmsr_newton.csv",
        "datablind": "llmsr_newton_datablind.csv",
        "generic": "llmsr_newton_generic.csv",
        "counterfactual": "llmsr_newton_counterfactual.csv",
    }
    summary = []
    for name, fname in all_files.items():
        p = OUT_DIR / fname
        if p.exists():
            df = pd.read_csv(p)
            summary.append({
                "condition": name,
                "recovery_rate": df["recovered"].mean(),
                "median_G_err_pct": df.get("G_relative_error_pct", pd.Series([float("nan")])).median(),
                "median_nmse": df.get("nmse", pd.Series([float("nan")])).median(),
                "median_nodes": df.get("complexity", pd.Series([float("nan")])).median(),
            })
    if summary:
        summ = pd.DataFrame(summary)
        summ.to_csv(OUT_DIR / "llmsr_newton_memorisation_summary.csv", index=False)
        print("\n" + "="*70)
        print("MEMORISATION SUMMARY")
        print("="*70)
        print(summ.to_string(index=False))


if __name__ == "__main__":
    main()