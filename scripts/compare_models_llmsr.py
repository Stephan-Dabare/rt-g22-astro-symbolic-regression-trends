from __future__ import annotations

import argparse
import ast
import builtins
import logging
import re
import subprocess
import sys
import time
import tomllib

from pathlib import Path
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd
import sympy as sp

from dotenv import load_dotenv
from openai import OpenAI
from scipy.optimize import minimize


# ---------------------------------------------------------
# PROJECT PATHS
# ---------------------------------------------------------

ROOT = next(
    (
        path
        for path in [Path.cwd(), *Path.cwd().parents]
        if (path / "config.toml").is_file()
    ),
    None,
)

if ROOT is None:
    raise FileNotFoundError(
        "Could not locate config.toml. "
        "Run this script from inside the project directory."
    )

sys.path.insert(0, str(ROOT / "src"))

import equations
import evaluate

with open(ROOT / "config.toml", "rb") as file:
    cfg = tomllib.load(file)

load_dotenv(ROOT / ".env")

DATA_DIR = ROOT / "data" / "newton"
RESULTS_DIR = ROOT / "results" / "llmsr" / "model_comparison"

RAW_DIR = RESULTS_DIR / "raw"
SUMMARY_DIR = RESULTS_DIR / "summary"
REPORT_DIR = RESULTS_DIR / "reports"
LOG_DIR = RESULTS_DIR / "logs"


# ---------------------------------------------------------
# EXPERIMENT CONFIGURATION
# ---------------------------------------------------------

DEFAULT_ITERATIONS = 40
SAMPLES_PER_PROMPT = 4
EXAMPLES_PER_PROMPT = 2

EXAMPLE_TEMPERATURE = 3.0
TEMPERATURE = 0.8

MAX_PARAMS = 4
INITIAL_PROGRAM = "constant"

DESCRIPTION_MODE = "newton"
DATA_PREVIEW = True
COUNTERFACTUAL = False

REQUEST_TIMEOUT = 120

DEFAULT_SEEDS = 5

G_REF = 6.67430e-11

B_NEWTON = float(np.log10(G_REF * 1e10))

EXPECTED = {
    "k1": 1.0,
    "k2": 1.0,
    "k3": -2.0,
    "b": B_NEWTON,
}

TOLERANCES = {
    "k1": 0.15,
    "k2": 0.15,
    "k3": 0.15,
    "b": 0.10,
}


# ---------------------------------------------------------
# MODEL CONFIGURATION
# ---------------------------------------------------------

MODELS = {
    "qwen": {
        "name": "qwen2.5-coder:7b",
        "max_tokens": 4096,
    },
    "llama": {
        "name": "llama3.1:8b",
        "max_tokens": 4096,
    },
    "deepseek": {
        "name": "deepseek-r1:8b",
        "max_tokens": 2048,
    },
}

OLLAMA_BASE_URL = "http://localhost:11434/v1"
OLLAMA_API_KEY = "ollama"


# ---------------------------------------------------------
# OUTPUT DIRECTORIES
# ---------------------------------------------------------

def create_output_directories():
    for directory in [
        RAW_DIR,
        SUMMARY_DIR,
        REPORT_DIR,
        LOG_DIR,
    ]:
        directory.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------
# LOGGING
# ---------------------------------------------------------

def create_logger(model: str, seed: int):
    logger = logging.getLogger(f"{model}_seed_{seed}")

    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(message)s"
    )

    log_path = LOG_DIR / f"{model}_seed{seed}.log"

    file_handler = logging.FileHandler(
        log_path,
        encoding="utf-8",
    )

    file_handler.setFormatter(formatter)

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)

    logger.addHandler(file_handler)
    logger.addHandler(console_handler)

    return logger


# ---------------------------------------------------------
# OLLAMA MODEL VALIDATION
# ---------------------------------------------------------

def get_installed_models():
    try:
        result = subprocess.run(
            ["ollama", "list"],
            capture_output=True,
            text=True,
            timeout=30,
            check=True,
        )

        installed = set()

        for line in result.stdout.splitlines()[1:]:
            parts = line.split()

            if parts:
                installed.add(parts[0])

        return installed

    except FileNotFoundError:
        raise RuntimeError(
            "Ollama was not found. Make sure it is installed "
            "and available in your PATH."
        )

    except subprocess.TimeoutExpired:
        raise RuntimeError("Ollama model listing timed out.")

    except subprocess.CalledProcessError as error:
        raise RuntimeError(
            f"Could not retrieve Ollama models: {error.stderr}"
        )


def validate_models(requested_models):
    installed = get_installed_models()

    available = []
    missing = []

    for key in requested_models:
        expected_tag = MODELS[key]["name"]

        if expected_tag in installed:
            available.append(key)
            print(f"[AVAILABLE] {key}: {expected_tag}")
        else:
            missing.append(key)
            print(f"[MISSING] {key}: {expected_tag}")

    return available, missing


# ---------------------------------------------------------
# DATA LOADING
# ---------------------------------------------------------

def load_newton_data():
    """
    Returns (dataset, X, y, symbols, split) where split is the
    4-tuple (X_train, y_train, X_test, y_test) from evaluate.split_outer.
    """
    print("\nLoading Newton dataset...")

    equation_config = cfg["equations"]["newton"]

    dataset = equations.load(equation_config)

    X = dataset["X"]
    y = dataset["y"]
    symbols = dataset["symbols"]

    split = evaluate.split_outer(
        X,
        y,
        cfg["test_fraction"],
    )

    X_train, y_train, X_test, y_test = split

    print(f"Dataset shape: {X.shape}")
    print(f"Target shape: {y.shape}")
    print(f"Training samples: {len(X_train)}")
    print(f"Test samples: {len(X_test)}")

    return dataset, X, y, symbols, split


# ---------------------------------------------------------
# NEWTON EQUATION RECOVERY
# ---------------------------------------------------------

def linear_coeffs(expr, symbols):
    try:
        poly = sp.Poly(
            sp.expand(expr),
            *symbols,
        )

        if poly.total_degree() > 1:
            return None

        coefficients = {}

        for symbol in symbols:
            coefficients[str(symbol)] = float(
                poly.coeff_monomial(symbol)
            )

        coefficients["b"] = float(
            poly.coeff_monomial(1)
        )

        return coefficients

    except (sp.PolynomialError, TypeError, ValueError):
        return None


def newton_recovery(expr, symbols):
    coefficients = linear_coeffs(expr, symbols)

    if coefficients is None:
        return {
            "recovered": False,
            "exponents_ok": False,
            "intercept_ok": False,
            "coefficients": None,
        }

    names = ["k1", "k2", "k3"]

    actual = {
        name: coefficients[str(symbol)]
        for name, symbol in zip(names, symbols)
    }

    actual["b"] = coefficients["b"]

    exponents_ok = all(
        abs(actual[name] - EXPECTED[name]) <= TOLERANCES[name]
        for name in names
    )

    intercept_ok = (
        abs(actual["b"] - EXPECTED["b"])
        <= TOLERANCES["b"]
    )

    return {
        "recovered": exponents_ok and intercept_ok,
        "exponents_ok": exponents_ok,
        "intercept_ok": intercept_ok,
        "coefficients": actual,
    }


# ---------------------------------------------------------
# PROGRAM SIGNATURES
# ---------------------------------------------------------

def signature(name="equation"):
    return (
        f"def {name}(x1, x2, x3, params):\n"
        f"    \"\"\"Predict log_force from log_m1, log_m2, "
        f"log_r and fitted parameters.\"\"\"\n"
        f"    return ...\n"
    )


def initial_program():
    return (
        "def equation(x1, x2, x3, params):\n"
        "    return np.zeros_like(x1) + params[0]\n"
    )


def full_docstring():
    return """
    Discover a mathematical equation describing Newton's law
    of universal gravitation in logarithmic form.

    Inputs:
        x1: log10 of the first mass
        x2: log10 of the second mass
        x3: log10 of the distance

    Output:
        Predicted log10 gravitational force.

    The equation should be affine in the three input variables.
    Numerical constants should be represented using fitted
    parameters where appropriate.
    """


# ---------------------------------------------------------
# PROMPT VERSIONING
# ---------------------------------------------------------

def versioned(text, iteration):
    return (
        f"# Candidate generation iteration: {iteration}\n\n"
        f"{text}"
    )


# ---------------------------------------------------------
# DATASET PREVIEW
# ---------------------------------------------------------

def data_block(X, y, symbols, preview=True):
    names = [str(symbol) for symbol in symbols]

    lines = [
        "Dataset information:",
        f"Input variables: {', '.join(names)}",
        f"Number of observations: {len(y)}",
        "Target variable: log_force",
    ]

    if preview:
        lines.append("\nExample observations:")

        count = min(5, len(y))

        for index in range(count):
            inputs = ", ".join(
                f"{name}={X[index, j]:.5f}"
                for j, name in enumerate(names)
            )

            lines.append(
                f"{inputs}, log_force={y[index]:.5f}"
            )

    return "\n".join(lines)


# ---------------------------------------------------------
# PROMPT CONSTRUCTION
# ---------------------------------------------------------

def build_prompt(
    X,
    y,
    symbols,
    iteration,
    previous_candidates=None,
):
    prompt = f"""
{full_docstring()}

{data_block(X, y, symbols, DATA_PREVIEW)}

Your task:
1. Propose a mathematical expression for log_force.
2. Use x1, x2 and x3 as the input variables.
3. Use params for numerical constants.
4. Return valid Python code.
5. Implement the function named equation.
6. Return a NumPy-compatible prediction.

Required function signature:

{signature()}

Initial program:

{initial_program()}

Restrictions:
- Do not import modules.
- Do not access files or the operating system.
- Do not use loops or external functions.
- Use only NumPy operations and the supplied inputs.
- Do not hardcode individual training observations.
- Keep the equation mathematically interpretable.

Return only the Python function implementation.
"""

    if previous_candidates:
        prompt += "\nPreviously discovered candidates:\n"

        for candidate in previous_candidates:
            prompt += f"\n{candidate}\n"

    return versioned(prompt, iteration)


# ---------------------------------------------------------
# DEEPSEEK THINKING BLOCK
# ---------------------------------------------------------

def strip_think(text):
    return re.sub(
        r"<think>.*?</think>",
        "",
        text,
        flags=re.S,
    )


def think_length(text):
    blocks = re.findall(
        r"<think>(.*?)</think>",
        text,
        flags=re.S,
    )

    return sum(len(block) for block in blocks)


# ---------------------------------------------------------
# AST VALIDATION
# ---------------------------------------------------------

FORBIDDEN_NODES = (
    ast.Import,
    ast.ImportFrom,
    ast.While,
    ast.Global,
    ast.Nonlocal,
    ast.With,
    ast.AsyncWith,
)

SAFE_BUILTINS = {
    "abs": builtins.abs,
    "min": builtins.min,
    "max": builtins.max,
    "float": builtins.float,
    "int": builtins.int,
    "len": builtins.len,
    "range": builtins.range,
    "sum": builtins.sum,
}


def is_safe(tree):
    for node in ast.walk(tree):

        if isinstance(node, FORBIDDEN_NODES):
            return False

        if isinstance(node, ast.Attribute):
            if node.attr.startswith("_"):
                return False

        if isinstance(node, ast.Name):
            if node.id.startswith("__"):
                return False

    return True


# ---------------------------------------------------------
# RESPONSE EXTRACTION
# ---------------------------------------------------------

def extract(text, target="equation"):
    raw_length = len(text)
    thinking_length = think_length(text)

    cleaned = strip_think(text)

    candidates = re.findall(
        r"```(?:python)?\s*(.*?)```",
        cleaned,
        flags=re.S | re.I,
    )

    if not candidates:
        candidates = [cleaned]

    for candidate in candidates:
        try:
            tree = ast.parse(candidate)

        except SyntaxError:
            continue

        if not is_safe(tree):
            continue

        functions = [
            node
            for node in tree.body
            if isinstance(node, ast.FunctionDef)
        ]

        selected = next(
            (
                function
                for function in functions
                if function.name == target
            ),
            None,
        )

        if selected is None and functions:
            selected = functions[-1]

        if selected is None:
            continue

        selected.name = "equation"

        # Retain only the selected function.
        tree.body = [selected]

        normalized = ast.unparse(tree)

        return {
            "code": normalized,
            "raw_response_length": raw_length,
            "response_length": len(cleaned),
            "think_length": thinking_length,
            "extracted": True,
        }

    return {
        "code": None,
        "raw_response_length": raw_length,
        "response_length": len(cleaned),
        "think_length": thinking_length,
        "extracted": False,
    }


# ---------------------------------------------------------
# COMPILE GENERATED PROGRAM
# ---------------------------------------------------------

def compile_program(code, numpy_module=np):
    """
    Compile generated code with a given `numpy` module.
    For normal evaluation pass the default (real numpy).
    For symbolic conversion pass an instance of SympyNumpy.
    """
    tree = ast.parse(code)

    if not is_safe(tree):
        raise ValueError("Generated program failed AST validation.")

    namespace = {
        "np": numpy_module,
        "__builtins__": SAFE_BUILTINS,
    }

    compiled = compile(
        tree,
        filename="<llm_generated_equation>",
        mode="exec",
    )

    exec(compiled, namespace)

    if "equation" not in namespace:
        raise ValueError("Generated code has no equation function.")

    return namespace["equation"]


# ---------------------------------------------------------
# CANDIDATE EXECUTION CHECK
# ---------------------------------------------------------

def runs_with(function, X, params):
    try:
        predictions = np.asarray(
            function(
                X[:, 0],
                X[:, 1],
                X[:, 2],
                np.asarray(params, dtype=float),
            ),
            dtype=float,
        )

        if predictions.ndim == 0:
            predictions = np.full(len(X), predictions.item())

        if predictions.shape != (len(X),):
            return False

        return bool(np.all(np.isfinite(predictions)))

    except Exception:
        return False


# ---------------------------------------------------------
# PARAMETER FITTING
# ---------------------------------------------------------

def fit_params(function, X, y, max_params=MAX_PARAMS):
    y = np.asarray(y, dtype=float)

    best_result = None

    for count in range(max_params, 0, -1):
        initial = np.ones(count, dtype=float)

        def objective(params):
            try:
                predictions = np.asarray(
                    function(
                        X[:, 0],
                        X[:, 1],
                        X[:, 2],
                        params,
                    ),
                    dtype=float,
                )

                if predictions.ndim == 0:
                    predictions = np.full(
                        len(y),
                        predictions.item(),
                    )

                if predictions.shape != y.shape:
                    return 1e100

                if not np.all(np.isfinite(predictions)):
                    return 1e100

                return float(np.mean((predictions - y) ** 2))

            except Exception:
                return 1e100

        try:
            result = minimize(
                objective,
                initial,
                method="BFGS",
                options={"maxiter": 1000},
            )

            if (
                np.isfinite(result.fun)
                and result.fun < 1e99
                and runs_with(function, X, result.x)
            ):
                candidate = {
                    "params": np.asarray(result.x, dtype=float),
                    "mse": float(result.fun),
                    "n_params": count,
                    "success": bool(result.success),
                }

                if (
                    best_result is None
                    or candidate["mse"] < best_result["mse"]
                ):
                    best_result = candidate

        except Exception:
            continue

    return best_result


# ---------------------------------------------------------
# PREDICTOR
# ---------------------------------------------------------

def predictor(function, params):
    params = np.asarray(params, dtype=float)

    def predict(X):
        X = np.asarray(X, dtype=float)

        predictions = function(
            X[:, 0],
            X[:, 1],
            X[:, 2],
            params,
        )

        predictions = np.asarray(predictions, dtype=float)

        if predictions.ndim == 0:
            predictions = np.full(len(X), predictions.item())

        return predictions

    return predict


# ---------------------------------------------------------
# SYMPY CONVERSION
# ---------------------------------------------------------

class SympyNumpy:
    """
    A NumPy-shaped shim backed by SymPy.

    When the LLM-generated code is re-executed with this object
    as `np`, every call produces a SymPy expression instead of
    a NumPy array. This is the same mechanism the notebook uses.
    """

    ALIASES = {
        # core scalar functions
        "power":   lambda a, b: a ** b,
        "abs":     sp.Abs,
        "absolute": sp.Abs,
        "arcsin":  sp.asin,
        "arccos":  sp.acos,
        "arctan":  sp.atan,
        "square":  lambda x: x ** 2,
        "log10":   lambda x: sp.log(x, 10),
        "e":       sp.E,
        # array-like helpers
        "array":      lambda x, *a, **k: x,
        "asarray":    lambda x, *a, **k: x,
        "zeros_like": lambda x, *a, **k: sp.Integer(0),
        "ones_like":  lambda x, *a, **k: sp.Integer(1),
        "full_like":  lambda x, v, *a, **k: v,
        "sum":        lambda x, axis=None: sp.Add(*x) if hasattr(x, "__iter__") else x,
        "maximum":    lambda a, b: sp.Max(a, b),
        "minimum":    lambda a, b: sp.Min(a, b),
        "ndarray":    object,
    }

    def __getattr__(self, name):
        if name in self.ALIASES:
            return self.ALIASES[name]
        # Fall through to SymPy for anything else (exp, log, sqrt, sin, cos, ...)
        return getattr(sp, name)


def to_sympy(code, params, symbols):
    """
    Re-execute `code` with a SymPy-backed `np` module and return
    a SymPy expression representing the candidate equation.

    Returns None if the code cannot be executed symbolically.
    """
    try:
        f = compile_program(code, SympyNumpy())

        sym_params = np.array(
            [sp.Float(p) for p in params],
            dtype=object,
        )

        result = f(*symbols, sym_params)

        return sp.sympify(result)

    except Exception:
        return None


# ---------------------------------------------------------
# CANDIDATE SELECTION
# ---------------------------------------------------------

def select_best(candidates, X, y):
    valid = []

    # Constant baseline
    baseline_value = float(np.mean(y))

    baseline_expr = sp.Float(baseline_value)

    baseline_predictions = np.full(
        len(y),
        baseline_value,
    )

    baseline_mse = float(
        np.mean((baseline_predictions - y) ** 2)
    )

    valid.append({
        "code": None,
        "function": None,
        "params": np.array([]),
        "expr": baseline_expr,
        "mse": baseline_mse,
        "complexity": 1,
        "baseline": True,
    })

    for candidate in candidates:
        expr = candidate.get("expr")

        if expr is None:
            continue

        mse = candidate.get("mse")

        if mse is None or not np.isfinite(mse):
            continue

        valid.append(candidate)

    if not valid:
        return None

    # Remove candidates dominated by another candidate
    # with both lower complexity and lower/equal MSE.
    pareto = []

    for candidate in valid:
        dominated = False

        for other in valid:
            if candidate is other:
                continue

            if (
                other["complexity"] <= candidate["complexity"]
                and other["mse"] <= candidate["mse"]
                and (
                    other["complexity"] < candidate["complexity"]
                    or other["mse"] < candidate["mse"]
                )
            ):
                dominated = True
                break

        if not dominated:
            pareto.append(candidate)

    # Prefer lower error, then lower complexity.
    return min(
        pareto,
        key=lambda item: (
            item["mse"],
            item["complexity"],
        ),
    )


# ---------------------------------------------------------
# OLLAMA CLIENT
# ---------------------------------------------------------

def create_client():
    return OpenAI(
        base_url=OLLAMA_BASE_URL,
        api_key=OLLAMA_API_KEY,
        timeout=REQUEST_TIMEOUT,
        max_retries=0,
    )


# ---------------------------------------------------------
# LLM REQUEST
# ---------------------------------------------------------

def ask(
    client,
    model_key,
    prompt,
    logger,
    sample_number,
):
    model_config = MODELS[model_key]
    model_name = model_config["name"]

    started = time.time()

    record = {
        "model": model_key,
        "model_name": model_name,
        "sample_number": sample_number,
        "status": "failed",
        "raw_response": "",
        "code": None,
        "raw_response_length": 0,
        "response_length": 0,
        "think_length": 0,
        "extracted": False,
        "request_runtime_s": 0.0,
        "error": "",
    }

    try:
        response = client.chat.completions.create(
            model=model_name,
            messages=[
                {
                    "role": "user",
                    "content": prompt,
                }
            ],
            temperature=TEMPERATURE,
            max_tokens=model_config["max_tokens"],
        )

        raw_text = response.choices[0].message.content or ""

        extraction = extract(raw_text)

        record.update(extraction)

        record["raw_response"] = raw_text
        record["status"] = "success"

        logger.info(
            "%s request %s: response=%s characters, think=%s characters",
            model_key,
            sample_number,
            record["response_length"],
            record["think_length"],
        )

    except Exception as error:
        record["error"] = str(error)

        logger.warning(
            "%s request %s failed: %s",
            model_key,
            sample_number,
            error,
        )

    record["request_runtime_s"] = time.time() - started

    return record


# ---------------------------------------------------------
# LLM SYMBOLIC REGRESSION SEARCH
# ---------------------------------------------------------

def llmsr_search(
    model_key,
    X,
    y,
    symbols,
    iterations,
    seed,
    logger,
):
    rng = np.random.default_rng(seed)

    client = create_client()

    candidates = []
    sample_records = []

    equations_tried = 0
    successful_extractions = 0
    successful_executions = 0
    successful_fits = 0
    total_llm_calls = 0

    started = time.time()

    for iteration in range(iterations):

        logger.info(
            "Iteration %s/%s",
            iteration + 1,
            iterations,
        )

        previous_candidates = []

        ranked = sorted(
            candidates,
            key=lambda item: (
                item["mse"],
                item["complexity"],
            ),
        )

        for candidate in ranked[:EXAMPLES_PER_PROMPT]:
            if candidate.get("expr") is not None:
                previous_candidates.append(
                    str(candidate["expr"])
                )

        prompt = build_prompt(
            X,
            y,
            symbols,
            iteration + 1,
            previous_candidates,
        )

        # Generate multiple candidate responses.
        for sample_number in range(SAMPLES_PER_PROMPT):

            total_llm_calls += 1

            record = ask(
                client,
                model_key,
                prompt,
                logger,
                sample_number + 1,
            )

            record["iteration"] = iteration + 1
            record["seed"] = seed

            if record["status"] != "success":
                sample_records.append(record)
                continue

            if not record["extracted"]:
                sample_records.append(record)
                continue

            successful_extractions += 1
            equations_tried += 1

            try:
                function = compile_program(record["code"])

                successful_executions += 1

                fit = fit_params(
                    function,
                    X,
                    y,
                )

                if fit is None:
                    record["fit_status"] = "failed"
                    sample_records.append(record)
                    continue

                successful_fits += 1

                expression = to_sympy(
                    record["code"],
                    fit["params"],
                    symbols,
                )

                if expression is None:
                    record["symbolic_status"] = "failed"
                    sample_records.append(record)
                    continue

                complexity = int(
                    evaluate.node_count(expression)
                )

                candidate = {
                    "code": record["code"],
                    "function": function,
                    "params": fit["params"],
                    "expr": expression,
                    "mse": fit["mse"],
                    "complexity": complexity,
                    "baseline": False,
                }

                candidates.append(candidate)

                record["fit_status"] = "success"
                record["symbolic_status"] = "success"
                record["mse"] = fit["mse"]
                record["complexity"] = complexity
                record["params"] = str(fit["params"])
                record["expression"] = str(expression)

            except Exception as error:
                record["fit_status"] = "error"
                record["error"] = str(error)

                logger.warning(
                    "Candidate processing failed: %s",
                    error,
                )

            sample_records.append(record)

        logger.info(
            "Iteration %s completed. Valid candidates: %s",
            iteration + 1,
            len(candidates),
        )

    best = select_best(
        candidates,
        X,
        y,
    )

    runtime = time.time() - started

    statistics = {
        "equations_tried": equations_tried,
        "successful_extractions": successful_extractions,
        "successful_executions": successful_executions,
        "successful_fits": successful_fits,
        "total_llm_calls": total_llm_calls,
        "runtime_s": runtime,
    }

    return best, candidates, sample_records, statistics


# ---------------------------------------------------------
# CROSS-VALIDATION REFITTING
# ---------------------------------------------------------

def refit_fn(function):
    """
    Return a `fit(X_train, y_train)` callable that matches
    evaluate.cv_predictions' expected contract:

        fit(X[train], y[train])[1](X[test])

    i.e. returns (None, predictor_callable).
    """
    def refit(X_train, y_train):
        fit = fit_params(function, X_train, y_train)

        if fit is None:
            return None, (lambda X: np.full(len(X), np.nan))

        return None, predictor(function, fit["params"])

    return refit


# ---------------------------------------------------------
# CANDIDATE EVALUATION
# ---------------------------------------------------------

def evaluate_candidate(
    best,
    X,
    y,
    symbols,
    split,
    quick=False,
):
    if best is None:
        return {
            "recovered": False,
            "exponents_ok": False,
            "intercept_ok": False,
            "fitted_k1": np.nan,
            "fitted_k2": np.nan,
            "fitted_k3": np.nan,
            "fitted_b": np.nan,
            "G_estimated": np.nan,
            "G_relative_error_pct": np.nan,
            "nmse": np.nan,
            "r2": np.nan,
            "extrapolation_nmse": np.nan,
            "complexity": np.nan,
        }

    expr = best["expr"]

    if best["baseline"]:
        fitted_predict = lambda data: np.full(
            len(data),
            float(expr),
        )
    else:
        fitted_predict = predictor(
            best["function"],
            best["params"],
        )

    recovery = newton_recovery(
        expr,
        symbols,
    )

    coefficients = recovery["coefficients"] or {}

    fitted_b = coefficients.get("b", np.nan)

    if np.isfinite(fitted_b):
        G_estimated = 10 ** (fitted_b - 10)
        G_error = abs(G_estimated - G_REF) / G_REF * 100
    else:
        G_estimated = np.nan
        G_error = np.nan

    # ---- cross-validation predictions ----
    if quick:
        # Quick mode uses in-sample predictions. Not comparable to full CV.
        y_cv = fitted_predict(X)
    else:
        if best["baseline"]:
            y_cv = np.full(len(y), float(expr))
        else:
            y_cv = evaluate.cv_predictions(
                refit_fn(best["function"]),
                X,
                y,
                cfg["cv_folds"],
            )

    if not np.all(np.isfinite(y_cv)):
        nmse = np.nan
        r2 = np.nan
    else:
        variance = float(np.var(y))

        nmse = (
            float(np.mean((y_cv - y) ** 2) / variance)
            if variance > 0 else np.nan
        )

        ss_total = float(np.sum((y - np.mean(y)) ** 2))
        ss_residual = float(np.sum((y_cv - y) ** 2))

        r2 = (
            1.0 - ss_residual / ss_total
            if ss_total > 0 else np.nan
        )

    # ---- extrapolation on the held-out outer test set ----
    X_train_o, y_train_o, X_test, y_test = split

    test_predictions = fitted_predict(X_test)

    test_variance = float(np.var(y_test))

    extrapolation_nmse = (
        float(np.mean((test_predictions - y_test) ** 2) / test_variance)
        if test_variance > 0 else np.nan
    )

    return {
        "recovered": recovery["recovered"],
        "exponents_ok": recovery["exponents_ok"],
        "intercept_ok": recovery["intercept_ok"],
        "fitted_k1": coefficients.get("k1", np.nan),
        "fitted_k2": coefficients.get("k2", np.nan),
        "fitted_k3": coefficients.get("k3", np.nan),
        "fitted_b": fitted_b,
        "G_estimated": G_estimated,
        "G_relative_error_pct": G_error,
        "nmse": nmse,
        "r2": r2,
        "extrapolation_nmse": extrapolation_nmse,
        "complexity": best["complexity"],
    }


# ---------------------------------------------------------
# SINGLE MODEL / SINGLE SEED EXPERIMENT
# ---------------------------------------------------------

def run_experiment(
    model_key,
    seed,
    X,
    y,
    symbols,
    split,
    iterations,
    quick=False,
):
    logger = create_logger(model_key, seed)

    logger.info("Starting model: %s", model_key)
    logger.info("Seed: %s", seed)
    logger.info("Iterations: %s", iterations)

    started = time.time()

    np.random.seed(seed)

    X_train, y_train, X_test, y_test = split

    best, candidates, samples, statistics = llmsr_search(
        model_key=model_key,
        X=X_train,
        y=y_train,
        symbols=symbols,
        iterations=iterations,
        seed=seed,
        logger=logger,
    )

    if best is None:
        logger.error("No candidate was selected.")

        result = {
            "model": model_key,
            "seed": seed,
            "model_name": MODELS[model_key]["name"],
            "recovered": False,
            "exponents_ok": False,
            "intercept_ok": False,
            "runtime_s": time.time() - started,
            **statistics,
        }

    else:
        evaluation = evaluate_candidate(
            best=best,
            X=X,
            y=y,
            symbols=symbols,
            split=split,
            quick=quick,
        )

        result = {
            "model": model_key,
            "seed": seed,
            "model_name": MODELS[model_key]["name"],
            "runtime_s": time.time() - started,
            "equations_tried": statistics["equations_tried"],
            "successful_extractions": statistics["successful_extractions"],
            "successful_executions": statistics["successful_executions"],
            "successful_fits": statistics["successful_fits"],
            "total_llm_calls": statistics["total_llm_calls"],
            **evaluation,
        }

    # Response statistics.
    successful_samples = [
        item for item in samples
        if item["status"] == "success"
    ]

    result["mean_response_length"] = (
        float(np.mean([
            item["response_length"]
            for item in successful_samples
        ]))
        if successful_samples else np.nan
    )

    result["mean_think_length"] = (
        float(np.mean([
            item["think_length"]
            for item in successful_samples
        ]))
        if successful_samples else np.nan
    )

    result["best_expression"] = (
        str(best["expr"]) if best is not None else ""
    )

    result["quick_mode"] = quick

    result_path = RAW_DIR / f"{model_key}_seed{seed}.csv"

    pd.DataFrame([result]).to_csv(
        result_path,
        index=False,
    )

    samples_path = RAW_DIR / (
        f"{model_key}_samples_seed{seed}.csv"
    )

    pd.DataFrame(samples).to_csv(
        samples_path,
        index=False,
    )

    logger.info("Experiment completed.")
    logger.info("Results saved to %s", result_path)

    return result


# ---------------------------------------------------------
# RESUME SUPPORT
# ---------------------------------------------------------

REQUIRED_RESULT_COLUMNS = {
    "model",
    "seed",
    "recovered",
    "nmse",
    "r2",
    "extrapolation_nmse",
    "complexity",
    "runtime_s",
    "total_llm_calls",
}


def is_completed(model_key, seed):
    result_path = RAW_DIR / f"{model_key}_seed{seed}.csv"

    if not result_path.is_file():
        return False

    try:
        previous = pd.read_csv(result_path)

        if previous.empty:
            return False

        return REQUIRED_RESULT_COLUMNS.issubset(
            set(previous.columns)
        )

    except Exception:
        return False


def load_existing_result(model_key, seed):
    result_path = RAW_DIR / f"{model_key}_seed{seed}.csv"

    previous = pd.read_csv(result_path)

    return previous.iloc[0].to_dict()


# ---------------------------------------------------------
# MARKDOWN FALLBACK (avoids hard dependency on tabulate)
# ---------------------------------------------------------

def _to_md(df):
    try:
        return df.to_markdown(index=False)
    except Exception:
        return "```\n" + df.to_string(index=False) + "\n```"


# ---------------------------------------------------------
# MODEL SUMMARY
# ---------------------------------------------------------

def build_model_summary(results):
    if not results:
        return pd.DataFrame()

    df = pd.DataFrame(results)

    summary = []

    for model_key, group in df.groupby("model"):

        recovery_rate = float(
            group["recovered"].astype(bool).mean()
        )

        summary.append({
            "model": model_key,
            "n_seeds": len(group),
            "recovery_rate": recovery_rate,
            "mean_nmse": group["nmse"].mean(),
            "mean_extrapolation_nmse": (
                group["extrapolation_nmse"].mean()
            ),
            "mean_complexity": group["complexity"].mean(),
            "mean_runtime_s": group["runtime_s"].mean(),
            "mean_G_error_pct": (
                group["G_relative_error_pct"].mean()
            ),
            "mean_successful_extractions": (
                group["successful_extractions"].mean()
            ),
            "mean_response_length": (
                group["mean_response_length"].mean()
            ),
            "mean_think_length": (
                group["mean_think_length"].mean()
            ),
        })

    summary_df = pd.DataFrame(summary)

    if summary_df.empty:
        return summary_df

    median_recovery = summary_df["recovery_rate"].median()
    best_recovery = summary_df["recovery_rate"].max()

    summary_df["verdict"] = summary_df["recovery_rate"].apply(
        lambda rate: (
            "BEST" if rate == best_recovery
            else "POOR" if rate < median_recovery
            else "GOOD"
        )
    )

    if (summary_df["recovery_rate"] == 1.0).all():
        summary_df["verdict"] = "GOOD"

    return summary_df.sort_values(
        by=[
            "recovery_rate",
            "mean_nmse",
            "mean_runtime_s",
        ],
        ascending=[False, True, True],
    )


# ---------------------------------------------------------
# SAVE COMPARISON TABLES
# ---------------------------------------------------------

def save_comparison(results):
    if not results:
        print("No experiment results available.")
        return

    comparison = pd.DataFrame(results)

    comparison_path = SUMMARY_DIR / "comparison.csv"

    comparison.to_csv(
        comparison_path,
        index=False,
    )

    model_summary = build_model_summary(results)

    summary_path = SUMMARY_DIR / "model_summary.csv"

    model_summary.to_csv(
        summary_path,
        index=False,
    )

    print(f"\nComparison saved: {comparison_path}")
    print(f"Model summary saved: {summary_path}")

    print("\nModel summary:")
    print(model_summary.to_string(index=False))


# ---------------------------------------------------------
# MARKDOWN REPORT
# ---------------------------------------------------------

def generate_report(results, missing_models, seeds, iterations, quick):
    if not results:
        return

    comparison = pd.DataFrame(results)
    summary = build_model_summary(results)

    report = []

    report.append("# LLM Symbolic Regression Model Comparison\n")

    report.append("## 1. Experiment Configuration\n")

    report.append(f"- Date: {datetime.now().isoformat(timespec='seconds')}")
    report.append(f"- Dataset: Newton's Law")
    report.append(f"- Seeds: {seeds}")
    report.append(f"- Iterations per seed: {iterations}")
    report.append(f"- Samples per prompt: {SAMPLES_PER_PROMPT}")
    report.append(f"- Quick mode: {quick}")
    report.append(f"- Request timeout: {REQUEST_TIMEOUT} seconds")
    report.append(f"- Missing models: {', '.join(missing_models) if missing_models else 'None'}")

    report.append("\n## 2. Model Summary\n")

    report.append(_to_md(summary))

    report.append("\n## 3. Per-Seed Results\n")

    columns = [
        "model",
        "seed",
        "recovered",
        "nmse",
        "r2",
        "extrapolation_nmse",
        "complexity",
        "runtime_s",
        "G_relative_error_pct",
    ]

    available_columns = [
        column for column in columns
        if column in comparison.columns
    ]

    report.append(
        _to_md(comparison[available_columns])
    )

    report.append("\n## 4. Response Characteristics\n")

    response_columns = [
        "model",
        "mean_response_length",
        "mean_think_length",
        "successful_extractions",
        "total_llm_calls",
    ]

    available_response_columns = [
        column for column in response_columns
        if column in comparison.columns
    ]

    report.append(
        _to_md(comparison[available_response_columns])
    )

    report.append("\n## 5. Extraction Rates\n")

    extraction_table = comparison[
        ["model", "successful_extractions", "total_llm_calls"]
    ].groupby("model").sum()

    extraction_table["extraction_rate"] = (
        extraction_table["successful_extractions"]
        / extraction_table["total_llm_calls"].replace(0, np.nan)
    )

    report.append(
        _to_md(extraction_table.reset_index())
    )

    report.append("\n## 6. DeepSeek vs Qwen\n")

    deepseek = summary[summary["model"] == "deepseek"]
    qwen = summary[summary["model"] == "qwen"]

    if not deepseek.empty and not qwen.empty:
        d = deepseek.iloc[0]
        q = qwen.iloc[0]

        report.append(
            f"- DeepSeek mean NMSE: {d['mean_nmse']:.6g}"
        )

        report.append(
            f"- Qwen mean NMSE: {q['mean_nmse']:.6g}"
        )

        report.append(
            f"- DeepSeek mean response length: "
            f"{d['mean_response_length']:.2f}"
        )

        report.append(
            f"- Qwen mean response length: "
            f"{q['mean_response_length']:.2f}"
        )
    else:
        report.append(
            "Both DeepSeek and Qwen results are required "
            "for this comparison."
        )

    report.append("\n## 7. Interpretation and Verdict\n")

    if summary["recovery_rate"].nunique() == 1:
        report.append(
            "All evaluated models achieved the same recovery rate. "
            "Recovery rate therefore did not discriminate between "
            "models. Mean NMSE and runtime can be considered as "
            "secondary comparison metrics."
        )
    else:
        winner = summary.iloc[0]

        report.append(
            f"Based on recovery rate, NMSE and runtime, "
            f"{winner['model']} ranks first in this experiment. "
            "This result is limited to the tested dataset, "
            "model versions, seeds and experiment settings."
        )

    if quick:
        report.append(
            "\n**Warning:** Quick mode uses a reduced experiment. "
            "Its in-sample diagnostic NMSE must not be compared "
            "directly with full-mode cross-validation NMSE."
        )

    report_path = REPORT_DIR / "model_comparison.md"

    report_path.write_text(
        "\n".join(report),
        encoding="utf-8",
    )

    print(f"\nMarkdown report saved: {report_path}")


# ---------------------------------------------------------
# MAIN EXPERIMENT RUNNER
# ---------------------------------------------------------

def run_comparison(
    requested_models,
    seeds,
    iterations,
    quick=False,
    force=False,
):
    create_output_directories()

    dataset, X, y, symbols, split = load_newton_data()

    available, missing = validate_models(requested_models)

    if not available:
        raise RuntimeError(
            "None of the requested Ollama models are installed. "
            "Install the required models using ollama pull."
        )

    results = []

    for model_key in available:
        print(f"\n{'=' * 60}")
        print(f"MODEL: {model_key}")
        print(f"{'=' * 60}")

        for seed in range(seeds):

            if not force and is_completed(model_key, seed):
                print(
                    f"Skipping completed run: "
                    f"{model_key}, seed {seed}"
                )

                result = load_existing_result(
                    model_key,
                    seed,
                )

                results.append(result)
                continue

            try:
                result = run_experiment(
                    model_key=model_key,
                    seed=seed,
                    X=X,
                    y=y,
                    symbols=symbols,
                    split=split,
                    iterations=iterations,
                    quick=quick,
                )

                results.append(result)

            except Exception as error:
                print(
                    f"Experiment failed: {model_key}, "
                    f"seed {seed}: {error}"
                )

                logger = create_logger(model_key, seed)
                logger.exception("Experiment failed.")

            # Save after every seed, not just at the end.
            save_comparison(results)

            generate_report(
                results,
                missing,
                seeds,
                iterations,
                quick,
            )

    if not results:
        raise RuntimeError(
            "All requested model experiments failed."
        )

    save_comparison(results)

    generate_report(
        results,
        missing,
        seeds,
        iterations,
        quick,
    )

    return results


# ---------------------------------------------------------
# COMMAND LINE ARGUMENTS
# ---------------------------------------------------------

def parse_arguments():
    parser = argparse.ArgumentParser(
        description="Compare Ollama models for Newton's Law symbolic regression."
    )

    parser.add_argument(
        "--models",
        type=str,
        default="qwen,llama,deepseek",
        help="Comma-separated model keys.",
    )

    parser.add_argument(
        "--seeds",
        type=int,
        default=DEFAULT_SEEDS,
    )

    parser.add_argument(
        "--rounds",
        type=int,
        default=DEFAULT_ITERATIONS,
    )

    parser.add_argument(
        "--quick",
        action="store_true",
        help="Run one seed and ten iterations without CV.",
    )

    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate setup without making LLM requests.",
    )

    parser.add_argument(
        "--force",
        action="store_true",
        help="Rerun experiments even if results already exist.",
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=RESULTS_DIR,
    )

    args = parser.parse_args()

    requested_models = [
        item.strip().lower()
        for item in args.models.split(",")
        if item.strip()
    ]

    invalid = set(requested_models) - set(MODELS)

    if invalid:
        parser.error(
            f"Unknown models: {', '.join(sorted(invalid))}. "
            f"Available: {', '.join(MODELS)}"
        )

    if not requested_models:
        parser.error("At least one model must be selected.")

    if len(set(requested_models)) != len(requested_models):
        parser.error("Duplicate model names are not allowed.")

    if args.seeds < 1:
        parser.error("--seeds must be at least 1.")

    if args.rounds < 1:
        parser.error("--rounds must be at least 1.")

    if args.quick:
        args.seeds = 1
        args.rounds = 10

    return args, requested_models


# ---------------------------------------------------------
# DRY RUN
# ---------------------------------------------------------

def dry_run(requested_models):
    print("\nStarting dry-run validation...")

    print("\nChecking project configuration...")

    if not (ROOT / "config.toml").is_file():
        raise FileNotFoundError("config.toml is missing.")

    if not (ROOT / "src" / "equations.py").is_file():
        raise FileNotFoundError("src/equations.py is missing.")

    if not (ROOT / "src" / "evaluate.py").is_file():
        raise FileNotFoundError("src/evaluate.py is missing.")

    print("[OK] Project files found.")

    print("\nChecking Newton dataset...")

    dataset, X, y, symbols, split = load_newton_data()

    print("[OK] Dataset loaded.")
    print(f"[OK] Input symbols: {symbols}")
    print(f"[OK] Dataset samples: {len(y)}")

    print("\nChecking Ollama models...")

    available, missing = validate_models(requested_models)

    if missing:
        print(
            "\nMissing models: "
            + ", ".join(missing)
        )

    if not available:
        raise RuntimeError(
            "No requested models are installed."
        )

    print("\nDry-run validation completed.")
    print("No LLM requests were made.")


# ---------------------------------------------------------
# ENTRY POINT
# ---------------------------------------------------------

def main():
    args, requested_models = parse_arguments()

    global RAW_DIR
    global SUMMARY_DIR
    global REPORT_DIR
    global LOG_DIR
    global RESULTS_DIR

    RESULTS_DIR = args.output_dir

    RAW_DIR = RESULTS_DIR / "raw"
    SUMMARY_DIR = RESULTS_DIR / "summary"
    REPORT_DIR = RESULTS_DIR / "reports"
    LOG_DIR = RESULTS_DIR / "logs"

    if args.dry_run:
        dry_run(requested_models)
        return

    run_comparison(
        requested_models=requested_models,
        seeds=args.seeds,
        iterations=args.rounds,
        quick=args.quick,
        force=args.force,
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"\nERROR: {error}", file=sys.stderr)
        sys.exit(1)