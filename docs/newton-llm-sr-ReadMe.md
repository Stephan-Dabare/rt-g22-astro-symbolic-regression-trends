# LLM-Guided Symbolic Regression for Newton's Universal Law of Gravitation

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Methodology](#2-methodology)
3. [Model and Technology Stack](#3-model-and-technology-stack)
4. [Dataset Description](#4-dataset-description)
5. [TOML Configuration](#5-toml-configuration)
6. [Experiment Configuration and Hyperparameters](#6-experiment-configuration-and-hyperparameters)
7. [Experiment Switches](#7-experiment-switches)
8. [Prompt Description and Documentation Variables](#8-prompt-description-and-documentation-variables)
9. [Physical Reference Parameters](#9-physical-reference-parameters)
10. [LLM Provider Configuration](#10-llm-provider-configuration)
11. [Candidate Generation and Prompt Construction](#11-candidate-generation-and-prompt-construction)
12. [Generated Code Validation](#12-generated-code-validation)
13. [Numerical Parameter Optimization](#13-numerical-parameter-optimization)
14. [Candidate Selection](#14-candidate-selection)
15. [Iterative LLM-SR Search](#15-iterative-llm-sr-search)
16. [Newton-Specific Equation Recovery](#16-newton-specific-equation-recovery)
17. [Cross-Validation and Evaluation](#17-cross-validation-and-evaluation)
18. [Four Experimental Conditions](#18-four-experimental-conditions)
19. [Results and Output Files](#19-results-and-output-files)
20. [Reproducibility and Execution](#20-reproducibility-and-execution)
21. [Important Limitations](#21-important-limitations)
22. [Overall Objective](#22-overall-objective)
23. [Quick Reference](#23-quick-reference)

---

## 1. Project Overview

This project investigates whether a Large Language Model (LLM), combined with numerical optimization, can rediscover Newton's Universal Law of Gravitation from a dataset of 45 Solar System observations.

The experiment follows the LLM-guided Symbolic Regression (LLM-SR) methodology introduced by Shojaee et al. (ICLR 2025).

The target relationship is:

$$
F = \frac{Gm_1m_2}{r^2}
$$

Where:

- $F$ = gravitational force (N)
- $G$ = gravitational constant ($6.67430 \times 10^{-11}$ m³ kg⁻¹ s⁻²)
- $m_1$ = mass of the first body (kg)
- $m_2$ = mass of the second body (kg)
- $r$ = separation distance between the bodies (m)

Unlike conventional symbolic regression, where an algorithm searches through mathematical expressions, this approach uses an LLM to suggest the *structure* of an equation. Numerical optimization using BFGS then determines the *coefficients*.

### Main research question

Can an LLM independently propose a mathematical expression that reproduces Newton's gravitational relationship from observational data?

### Secondary research question

Does the recovered equation reflect **data-driven inference** or **memorisation of a well-known law**?

---

## 2. Methodology

The experiment follows four stages.

### Stage 1: Mathematical Structure Generation

The LLM receives a prompt containing:

- A description of the mathematical problem.
- The input and output variable descriptions.
- A sample of observations (when data preview is enabled).
- Previously generated candidate equations.

The LLM generates a Python function representing a candidate relationship.

### Stage 2: Numerical Parameter Optimization

The generated equation contains free numerical parameters (`params[0]`, `params[1]`, etc.).

The BFGS algorithm from SciPy adjusts these parameters to minimize Mean Squared Error (MSE) between predicted and actual values.

### Stage 3: Iterative Improvement

The best-performing equations are stored in an experience buffer.

During subsequent iterations:

1. Previously generated equations are ranked by MSE.
2. A selection of the best candidates is included in a new prompt.
3. The LLM proposes improved mathematical expressions.
4. New expressions are extracted using AST, checked using a safety filter, fitted using BFGS, and evaluated.
5. The best candidates are retained.

This process repeats for the configured number of iterations.

### Stage 4: Memorisation Diagnostics

The same pipeline is run under three modified conditions:

- **DataBlind** — no sample observations in the prompt.
- **Generic** — no physics vocabulary in the prompt.
- **Counterfactual** — target generated from a wrong-physics $r^3$ relationship.

Comparing recovery across these conditions helps investigate whether the model is using the data or relying on prior knowledge.

---

## 3. Model and Technology Stack

### 3.1 LLM Configuration

| Setting | Value |
|---|---|
| LLM provider | Ollama |
| Model | **Qwen2.5-Coder 7B** |
| Model size | Approximately 7 billion parameters |
| Execution | Locally hosted |
| API interface | OpenAI-compatible chat completions |
| Base URL | `http://localhost:11434/v1` |
| Model identifier | `qwen2.5-coder:7b` |
| Maximum response tokens | 4096 |
| Sampling temperature | 0.8 |

**Why Qwen2.5-Coder 7B was chosen**

A model-comparison experiment (Section 3.2) tested three Ollama models on the same Newton task. Qwen2.5-Coder was the only model that reliably produced extractable, valid Python code.

It is a code-specialised model trained on source code rather than general text, which makes it suitable for a pipeline that requires the LLM to generate Python functions.

**Note on parameter counts:** "7B" refers to the language model's parameter count, not to the discovered equation's parameters. The recovered Newton equation in log space has four numerical parameters: `b`, `k1`, `k2`, and `k3`.

**Role separation:**

- The LLM proposes the mathematical structure.
- BFGS fits the numerical coefficients.
- The evaluation pipeline measures the quality of the recovered equation.

Neither component alone performs the complete recovery process.

### 3.2 Model Comparison Results

A separate script, `scripts/compare_models_llmsr.py`, benchmarked three Ollama models on the same Newton task using quick settings:

- 1 seed
- 10 rounds
- 4 samples per prompt
- 40 LLM calls per model

| Model | Type | Recovery Rate | Successful Extractions | Mean G Error | Mean Complexity | Runtime |
|---|---|---:|---:|---:|---:|---:|
| **Qwen2.5-Coder 7B** | Code-specialised | **1.0** | **40/40 (100%)** | **0.107%** | 11 | **76 s** |
| DeepSeek-R1 8B | Reasoning | 1.0 | 3/40 (7.5%) | 0.679% | 7 | 1757 s (~29 min) |
| Llama 3.1 8B | General-purpose | 0.0 | 6/40 (15%) | 99.98% | 1 (baseline) | 167 s |

#### Interpretation

**Qwen2.5-Coder 7B**

Qwen achieved complete extraction and equation recovery in the reported quick comparison. Every reply was valid Python, and the recovered Newton structure matched the expected relationship.

**DeepSeek-R1 8B**

The three replies that completed produced a more concise equation (complexity 7 compared with Qwen's 11). However, 37 of 40 replies were empty.

The suspected root cause was the interaction between reasoning tokens and the `max_tokens=2048` response budget. The reasoning process consumed the available token budget, leaving insufficient room for the final answer.

This is a token-budget interaction and should not be interpreted as a general capability limitation.

**Llama 3.1 8B**

Most responses contained statements such as `import numpy as np`. The original AST safety filter rejected code containing imports, so 34 of 40 responses were discarded before BFGS fitting.

This indicates a potential output-format and safety-filter configuration issue rather than proving that the model cannot generate suitable equations.

#### Conclusion

For a pipeline whose LLM task is to generate a small Python function, the code-specialised model was the most reliable option in this comparison.

Reasoning did not provide an observable accuracy advantage on this relatively simple Newton problem and introduced a substantial runtime penalty.

#### Limitation of this comparison

The comparison was performed using quick settings (10 rounds). The quantitative comparison at full settings (40 rounds and 5 seeds) has not been produced.

### 3.3 Alternative Providers in the Notebook

The notebook also contains alternative provider configurations for cloud-based models. These are not used in the reported experiment.

| Provider | Model | Execution |
|---|---|---|
| Ollama (default) | `qwen2.5-coder:7b` | Local |
| NVIDIA NIM | `nvidia/nemotron-3-ultra-550b-a55b` | Hosted; requires `NVIDIA_API_KEY` |
| Groq | `openai/gpt-oss-20b` | Hosted; requires `GROQ_API_KEY` |

The active provider is selected through:

```python
LLM = PROVIDERS["ollama"]
```

### 3.4 Python Libraries

| Library | Purpose |
|---|---|
| NumPy | Numerical arrays and operations |
| Pandas | Loading and processing CSV datasets |
| SymPy | Symbolic mathematical expressions and simplification |
| SciPy | Numerical parameter optimization using BFGS |
| Matplotlib | Results visualization |
| OpenAI Python client | Communicating with the Ollama API |
| python-dotenv | Loading environment variables |
| AST | Parsing and inspecting LLM-generated Python code |
| pathlib | File and directory management |
| tomllib | Reading the TOML configuration file |

The notebook imports two shared modules:

- `src/equations.py` — dataset loading and splitting.
- `src/evaluate.py` — shared metric computation.

---

## 4. Dataset Description

The experiment uses a dataset of 45 Solar System observations.

**Raw dataset:** `data/newton/newton_solar_system.csv`

| Column | Description |
|---|---|
| `central_body` | Central astronomical body |
| `orbiting_body` | Orbiting astronomical body |
| `mass_1_kg` | Mass of the first body |
| `mass_2_kg` | Mass of the second body |
| `distance_m` | Separation distance |
| `orbital_period_s` | Orbital period (unused) |
| `gravitational_force_N` | Gravitational force |

Only the three mass/distance inputs and the gravitational force target are used. The body names and orbital period are identifiers, not model inputs.

### 4.1 Logarithmic Transformation

The physical variables span many orders of magnitude. The experiment uses base-10 logarithmic transformations:

$$
x_1 = \log_{10}\left(\frac{m_1}{10^{27}}\right)
$$

$$
x_2 = \log_{10}\left(\frac{m_2}{10^{23}}\right)
$$

$$
x_3 = \log_{10}\left(\frac{r}{10^9}\right)
$$

$$
y = \log_{10}\left(\frac{F}{10^{22}}\right)
$$

The logarithmic transformation makes the power-law relationship linear in the transformed variables:

$$
y = b + x_1 + x_2 - 2x_3
$$

Where:

$$
b = \log_{10}(G \cdot 10^{10})
$$

Using $G = 6.67430 \times 10^{-11}$:

$$
b \approx -0.17559
$$

Therefore, the expected relationship is:

$$
\boxed{y \approx -0.1756 + x_1 + x_2 - 2x_3}
$$

### 4.2 Prepared Dataset

The transformed dataset is:

`data/newton/newton_log.csv`

It retains the original columns and adds:

- `log_m1`
- `log_m2`
- `log_r`
- `log_force`

### 4.3 Data Quality

The reported data-quality analysis from the notebook and comparison workflow gives the following implied gravitational constant statistics:

| Statistic | Value |
|---|---:|
| Mean | $6.738 \times 10^{-11}$ |
| Median | $6.689 \times 10^{-11}$ |
| Standard deviation | $1.45 \times 10^{-12}$ |
| Maximum relative deviation from $G_\text{ref}$ | 9.11% |
| Rows with more than 1% deviation | 6 |

The distribution of `central_body` is:

| Central Body | Observations |
|---|---:|
| Saturn | 19 |
| Jupiter | 16 |
| Sun | 9 |
| Earth | 1 |

These deviations should be described as **input rounding**, because masses and distances are supplied to limited precision in the source CSV. They should not automatically be described as Gaussian noise.

---

## 5. TOML Configuration

The Newton equation is registered in `config.toml`.

```toml
[equations.newton]
file = "newton/newton_log.csv"
inputs = { x1 = "log_m1", x2 = "log_m2", x3 = "log_r" }
target = "log_force"
law = "x1 + x2 - 2*x3"
template = "b + k1*x1 + k2*x2 + k3*x3"
reference = { k1 = 1.0, k2 = 1.0, k3 = -2.0, b = -0.1757 }
```

| Field | Purpose |
|---|---|
| `file` | Prepared log-space dataset |
| `inputs` | CSV column-to-symbol mapping |
| `target` | Output column name |
| `law` | Expected relationship without the intercept |
| `template` | Structure for coefficient comparison |
| `reference` | Expected coefficient values |

The `template` allows the experiment to compare discovered coefficients against theoretical values.

---

## 6. Experiment Configuration and Hyperparameters

### 6.1 Experiment Settings

Recommended full-run configuration:

```python
RUN_EXPERIMENT = True

SEEDS = [0, 1, 2, 3, 4]
ITERATIONS = 40

SAMPLES_PER_PROMPT = 4
EXAMPLES_PER_PROMPT = 2

EXAMPLE_TEMPERATURE = 3.0
TEMPERATURE = 0.8

MAX_PARAMS = 4
```

Fast single-seed configuration for pipeline validation:

```python
SEEDS = [0]
ITERATIONS = 40
```

**Recommendation:** Five seeds provide a recovery rate in increments of 0.2:

$$
\text{recovery rate} \in \{0, 0.2, 0.4, 0.6, 0.8, 1.0\}
$$

This is more informative than a single seed, which only produces a binary result of 0.0 or 1.0.

The experiment uses 40 iterations because the Newton equation reportedly converges by round 3. Additional rounds provide more candidate exploration and help assess consistency.

| Parameter | Value | Purpose |
|---|---|---|
| `RUN_EXPERIMENT` | `True` | Enables the actual LLM experiment |
| `SEEDS` | `[0,1,2,3,4]` | Independent runs for variance estimation |
| `ITERATIONS` | `40` | Search rounds per seed |
| `SAMPLES_PER_PROMPT` | `4` | LLM responses requested per prompt |
| `EXAMPLES_PER_PROMPT` | `2` | Previous candidates shown in the next prompt |
| `EXAMPLE_TEMPERATURE` | `3.0` | Softmax temperature for example selection |
| `TEMPERATURE` | `0.8` | LLM sampling temperature |
| `MAX_PARAMS` | `4` | Maximum free parameters per candidate |

### 6.2 LLM Call Count

With the recommended settings:

- 40 rounds × 4 samples = 160 calls per seed.
- 160 calls × 5 seeds = 800 calls per condition.
- 800 calls × 4 conditions = 3,200 calls in total.

At approximately 2 seconds per Qwen call, the estimated runtime is:

- Approximately 110 minutes for all four conditions.
- Approximately 25–30 minutes per condition.

These are estimates, not guaranteed execution times.

### 6.3 Training Loss vs. Statistical Power

Symbolic regression does not have the same training-loss-versus-test-loss regime as neural network training.

There is no neural-network gradient-descent loop. Instead:

1. The LLM proposes equation structures.
2. BFGS fits the coefficients.
3. The recovered expression is evaluated using held-out cross-validation folds.

Reducing seeds or iterations primarily reduces the amount of exploration and statistical evidence.

- Fewer seeds produce less information about variation in `recovery_rate`.
- Fewer iterations reduce the number of explored candidates.
- Fewer samples per prompt reduce candidate diversity.

A smaller number of seeds does not automatically increase NMSE or cause overfitting. It reduces the number of independent estimates available for evaluating consistency.

---

## 7. Experiment Switches

The primary configuration uses:

```python
INITIAL_PROGRAM = "constant"
DESCRIPTION_MODE = "newton"
DATA_PREVIEW = True
COUNTERFACTUAL = False
```

### INITIAL_PROGRAM

| Option | Meaning |
|---|---|
| `constant` | `return params[0]` |
| `affine` | `params[0] + params[1]*x1 + params[2]*x2 + params[3]*x3` |

**Primary experiment uses `constant`.**

The `affine` initial program already contains the correct structure for Newton's law. Preloading it would make the experiment partially tautological.

Use `affine` only for debugging BFGS or symbolic translation.

### DESCRIPTION_MODE

| Option | Prompt description |
|---|---|
| `newton` | Gravitational force between two bodies, masses and distance, in log10 space |
| `generic` | Function skeleton for y given x1, x2 and x3 |

**Primary experiment uses `newton`.**

The `generic` condition is a diagnostic for investigating the effect of physics-related vocabulary.

### DATA_PREVIEW

| Value | Behaviour |
|---|---|
| `True` | Prompt includes five sample rows and variable ranges |
| `False` | Prompt excludes sample observations |

**Primary experiment uses `True`.**

`False` activates the DataBlind diagnostic. If recovery still succeeds without numerical observations in the prompt, prior knowledge may be contributing significantly.

### COUNTERFACTUAL

| Value | Target |
|---|---|
| `False` | Real Newton data: $F \propto r^{-2}$ |
| `True` | Synthetic wrong-physics data: $F \propto r^{-3}$ |

**Primary experiment uses `False`.**

`True` activates the Counterfactual diagnostic, which investigates whether the recovered distance exponent follows the altered data or the model's prior knowledge of Newton's law.

---

## 8. Prompt Description and Documentation Variables

### DESCRIPTIONS

Stores natural-language descriptions for the two prompt modes.

### DOCS

Stores descriptions used to construct the generated Python function's docstring.

### DESCRIPTION

```python
DESCRIPTION = DESCRIPTIONS[DESCRIPTION_MODE]
```

Selects the active description.

### NAMES

```python
NAMES = ["x1", "x2", "x3"]
```

Defines the symbolic input names used throughout prompt and equation construction.

---

## 9. Physical Reference Parameters

### Gravitational Constant

```python
G_REF = 6.67430e-11
```

The accepted reference value of the gravitational constant used in this experiment.

### B_NEWTON

```python
B_NEWTON = float(np.log10(G_REF * 1e10))
```

The expected intercept in log space, approximately −0.17559.

### EXP_NEWTON

```python
EXP_NEWTON = {
    "k1": 1.0,
    "k2": 1.0,
    "k3": -2.0,
    "b": B_NEWTON,
}
```

### EXP_CFACTUAL

```python
EXP_CFACTUAL = {
    "k1": 1.0,
    "k2": 1.0,
    "k3": -3.0,
    "b": float(np.log10(G_REF) + 1.0),
}
```

### TOL

```python
TOL = {
    "k1": 0.15,
    "k2": 0.15,
    "k3": 0.15,
    "b": 0.10,
}
```

These are absolute tolerances. They account for the limited precision of the source masses and distances.

### EXPECTED

```python
EXPECTED = EXP_CFACTUAL if COUNTERFACTUAL else EXP_NEWTON
```

The conditional reference automatically switches the expected recovery target when `COUNTERFACTUAL` changes.

---

## 10. LLM Provider Configuration

The Ollama configuration is:

```python
"ollama": dict(
    base_url="http://localhost:11434/v1",
    api_key="ollama",
    model="qwen2.5-coder:7b",
    extra_body={},
    requests_per_minute=6000,
    max_tokens=4096,
)
```

| Parameter | Purpose |
|---|---|
| `base_url` | Ollama local endpoint |
| `api_key` | Placeholder required by the OpenAI client |
| `model` | Model identifier |
| `extra_body` | Provider-specific options |
| `requests_per_minute` | Request-rate configuration |
| `max_tokens` | Maximum response token budget |

Client construction:

```python
client = OpenAI(
    base_url=LLM["base_url"],
    api_key=api_key,
    max_retries=5,
)
```

### Notes on DeepSeek-R1

The initial notebook used `deepseek-r1:8b`.

This is a reasoning model that produces internal `<think>` blocks before its final answer.

In the reported comparison, 37 of 40 DeepSeek replies were empty. The suspected cause was the `max_tokens=2048` budget being consumed by reasoning.

If DeepSeek is reinstated, a larger token budget, such as 8192 or more, should be tested to provide space for both reasoning and the final response.

---

## 11. Candidate Generation and Prompt Construction

### signature()

Defines the expected Python function argument signature:

```python
x1, x2, x3, params
```

### initial_program()

Creates the initial baseline program (`constant` or `affine`), as described in Section 7.

### full_docstring()

Generates the function docstring using the active `DOCS` entry.

### versioned()

Renames prior candidate functions into:

```text
equation_v0
equation_v1
equation_v2
...
```

This allows the model to propose an improved version without ambiguity.

### data_block()

Formats five sample rows and per-variable ranges when `DATA_PREVIEW=True`.

### build_prompt()

Combines:

- Instructions.
- Mathematical description.
- Parameter-count declaration.
- Optional data preview.
- Previously generated candidates.
- Instructions for generating the next equation version.

The prompt ends with:

```text
Complete equation_v{n}. Reply with one Python code block.
```

---

## 12. Generated Code Validation

### SAFE_BUILTINS

```python
SAFE_BUILTINS = {
    "abs",
    "min",
    "max",
    "len",
    "range",
    "float",
    "int",
    "sum",
    "pow",
    "enumerate",
    "zip",
}
```

### UNSAFE_NODES

The original validation filter rejects:

- `Import`
- `ImportFrom`
- `While`
- `Global`
- `Nonlocal`

### is_safe()

Checks generated code for prohibited AST nodes.

**Known limitation:** rejecting every import also rejects harmless statements such as:

```python
import numpy as np
```

This contributed to Llama 3.1's extraction failures in the reported comparison.

### Import Handling Fix

The comparison script's extraction process was modified to remove import statements before applying the safety check:

```python
# Strip import lines before the safety check.
block = "\n".join(
    line
    for line in block.splitlines()
    if not line.lstrip().startswith(("import ", "from "))
)
```

The notebook's `extract()` function also contains this handling.

### extract()

Extracts the requested `equation_v{n}` function from the response and falls back to the last function containing a `params` argument.

### compile_program()

Executes the extracted code with:

- `np` bound to NumPy.
- `__builtins__` restricted to the approved builtins.

**Security note:** This is a syntax filter, not a secure sandbox. Generated code executes in-process. Do not run untrusted generated code in an environment with sensitive files or credentials accessible unless its execution model has been reviewed.

---

## 13. Numerical Parameter Optimization

### fit_params()

Uses SciPy's BFGS algorithm to minimize MSE.

The procedure tests functions with parameter counts from `MAX_PARAMS` down to 1 and selects a suitable configuration.

Conceptually:

```python
n = next(
    n
    for n in range(MAX_PARAMS, 0, -1)
    if runs_with(f, X, n)
)

p = minimize(
    loss,
    np.ones(n),
    method="BFGS",
).x
```

Initial parameter values are all ones.

### runs_with()

Checks whether a candidate function accepts a given number of parameters without raising an exception.

### predictor()

Wraps a fitted function into a callable:

```python
(X) -> predictions
```

### SympyNumpy

Maps NumPy-style operations such as:

- `np.exp`
- `np.log`
- `np.sqrt`
- `np.sin`
- `np.cos`

to their SymPy equivalents.

This allows a candidate to be re-executed symbolically.

The implementation avoids using `inspect.getsource()` because dynamically generated functions created with `exec` may not have inspectable source code.

### to_sympy()

Re-executes the candidate using `SympyNumpy` as `np` and the fitted parameter values as SymPy floats.

It returns a SymPy expression for equation recovery and complexity measurement.

---

## 14. Candidate Selection

### select_best()

Builds a Pareto front of:

$$
(\text{complexity}, \text{MSE})
$$

The constant baseline is always included as a reference.

Among Pareto-optimal candidates within 1.5 times the minimum MSE, the notebook selects the candidate with the largest MSE-drop-per-node.

Therefore, the selected result is not necessarily the candidate with the absolute minimum MSE.

A simpler equation with marginally higher error can be preferred.

This follows the intended simplicity-versus-accuracy trade-off of symbolic regression model selection.

---

## 15. Iterative LLM-SR Search

### llmsr_search()

This is the main search loop.

For each seed:

1. Initialize the experience buffer and add the initial program.
2. For each iteration:
   - Rank buffer candidates by MSE.
   - Sample `EXAMPLES_PER_PROMPT` candidates using rank-weighted selection.
   - Build a prompt with selected examples and optional data preview.
   - Request `SAMPLES_PER_PROMPT` LLM responses.
   - Extract candidate code.
   - Fit numerical parameters using BFGS.
   - Add valid candidates to the experience buffer.
3. Return the selected candidate, lowest-MSE candidate, sample log and statistics.

The `samples_log` contains every LLM reply, including failed extractions and unsuccessful candidates.

It should be retained for post-hoc analysis, particularly when investigating memorisation.

---

## 16. Newton-Specific Equation Recovery

The shared `evaluate.score()` function uses a multiplicative law check:

$$
\frac{\text{expr}}{\text{law}} = \text{constant}
$$

This works for relationships such as:

- Hubble: $v \propto d$
- Kepler: $T^2 \propto a^3$

However, it does not work for Newton's additive log-space expression:

$$
\frac{b+x_1+x_2-2x_3}{x_1+x_2-2x_3}
\ne \text{constant}
$$

Therefore, the notebook defines a Newton-specific recovery check.

### linear_coeffs()

Uses `sp.Poly` to extract:

$$
(b,k_1,k_2,k_3)
$$

It returns `None` if the expression is not affine in the three input variables.

### Why sp.Poly?

`sp.Poly` normalizes algebraically equivalent expressions written in different syntactic forms.

For example:

```python
params[0] * (x1 + x2)
```

and:

```python
params[0] * x1 + params[1] * x2
```

can be converted into polynomial coefficient representations for comparison.

### newton_recovery()

Compares extracted coefficients against `EXPECTED` within `TOL`.

It returns:

- `recovered` — all four coefficients are within tolerance.
- `exponents_ok` — `k1`, `k2` and `k3` are within tolerance.
- `intercept_ok` — `b` is within tolerance.
- `fitted_k1` through `fitted_b` — extracted coefficient values.

### Recovery Tolerance

| Coefficient | Expected | Tolerance |
|---|---:|---:|
| `k1` | 1.0 | 0.15 |
| `k2` | 1.0 | 0.15 |
| `k3` | −2.0 | 0.15 |
| `b` | −0.1757 | 0.10 |

### Empirical Recovered Values

Reported Qwen results for seed 0:

| Coefficient | Recovered Value |
|---|---:|
| `k1` | 0.99862 |
| `k2` | 0.99911 |
| `k3` | −1.99495 |
| `b` | −0.17513 |

All values are within the specified tolerance.

The deviations are attributed to the limited precision of the source CSV inputs.

### Self-Test

The notebook's recovery self-test (cell `1be95eb3`) uses a deliberately constructed perfect expression.

Expected output:

```text
recovered: True
```

This validates the recovery logic. It does not independently demonstrate that the LLM discovered the law.

---

## 17. Cross-Validation and Evaluation

### refit_fn()

Adapts the candidate to the `evaluate.cv_predictions()` interface.

It refits only the numerical coefficients on each fold. It does not re-run the LLM structure search.

### Methodological Note

Methods such as gplearn and PySR can rerun their full search during each cross-validation fold.

The LLM-SR pipeline does not rerun the LLM search per fold because doing so would be computationally expensive.

This is an important methodological difference and should be documented when comparing the approaches.

### Evaluation Process

1. Select the candidate using `select_best()`.
2. Generate cross-validation predictions using `refit_fn()`.
3. Call `evaluate.score()`.
4. Override `recovered` with `newton_recovery()` because the generic multiplicative check is not appropriate for Newton's additive log-space form.
5. Calculate the estimated gravitational constant:

$$
G_{\text{estimated}} = 10^{b-10}
$$

6. Calculate the relative error:

$$
G_{\text{relative error}} =
\frac{|G_{\text{estimated}}-G_{\text{ref}}|}
{G_{\text{ref}}}
\times 100
$$

### Metrics Reported

| Metric | Meaning |
|---|---|
| `recovered` | Structural recovery: exponents and intercept within tolerance |
| `exponents_ok` | Exponent-only recovery flag |
| `intercept_ok` | Intercept-only recovery flag |
| `fitted_k1..k3` | Recovered exponents |
| `fitted_b` | Recovered intercept |
| `G_estimated` | Recovered gravitational constant |
| `G_relative_error_pct` | Relative error against `G_REF` |
| `nmse` | Normalized MSE across CV folds |
| `r2` | Coefficient of determination |
| `extrapolation_nmse` | NMSE on the held-out farthest third |
| `complexity` | SymPy node count of the selected expression |
| `runtime_s` | Wall-clock runtime per seed |
| `equations_tried` | Number of candidates entering the buffer |

---

## 18. Four Experimental Conditions

Each condition changes one switch.

Only the **Primary** condition feeds the main method-comparison table. The remaining three conditions contribute to the memorisation analysis.

### Condition 1: Primary

```python
DATA_PREVIEW = True
DESCRIPTION_MODE = "newton"
COUNTERFACTUAL = False
```

Output:

```text
results/llmsr/newton.csv
```

### Condition 2: DataBlind

```python
DATA_PREVIEW = False
DESCRIPTION_MODE = "newton"
COUNTERFACTUAL = False
```

Output:

```text
results/llmsr/newton_datablind.csv
```

### Condition 3: Generic

```python
DATA_PREVIEW = True
DESCRIPTION_MODE = "generic"
COUNTERFACTUAL = False
```

Output:

```text
results/llmsr/newton_generic.csv
```

### Condition 4: Counterfactual

```python
DATA_PREVIEW = True
DESCRIPTION_MODE = "newton"
COUNTERFACTUAL = True
```

Target generated from:

$$
F = \frac{Gm_1m_2}{r^3}
$$

Expected distance exponent:

$$
k_3 \approx -3
$$

Output:

```text
results/llmsr/newton_counterfactual.csv
```

### Running Order and Expected Interpretation

1. **Primary:** Full data, physics vocabulary and real target. Establishes the baseline.
2. **DataBlind:** Full vocabulary but no sample data. Continued recovery may indicate reliance on prior knowledge.
3. **Generic:** Full data but no physics vocabulary. A reduction in recovery may indicate that domain-specific vocabulary influenced the search.
4. **Counterfactual:** Full data with altered physics. Recovery of `k3 ≈ -3` would indicate that the model follows the altered relationship rather than simply reproducing the familiar Newton exponent.

The notebook's final cell reads all four CSV files and writes:

```text
results/llmsr/newton_memorisation_summary.csv
```

---

## 19. Results and Output Files

### 19.1 Main Experiment Result

File:

```text
results/llmsr/newton.csv
```

Contains per-seed results, including:

- Method.
- Discovered equation.
- Seed.
- Recovery flag.
- Fitted coefficients.
- Gravitational constant estimate.
- Gravitational constant error.
- Prediction metrics.
- Runtime.
- Number of equations tried.
- Selected program.
- Model identifier.
- Experimental condition.

### 19.2 Candidate Samples

File:

```text
results/llmsr/newton_samples.csv
```

Contains every LLM reply, including extraction status and candidate scores.

### 19.3 Summary

File:

```text
results/llmsr/newton_summary.csv
```

Contains aggregated metrics across seeds.

### 19.4 Memorisation Comparison

File:

```text
results/llmsr/newton_memorisation_summary.csv
```

Contains one row per condition, including:

- Recovery rate.
- Exponent recovery rate.
- Intercept recovery rate.
- Median gravitational constant error.
- Median NMSE.
- Median complexity.

### 19.5 Model Comparison

Directory:

```text
results/llmsr/model_comparison/
```

Expected files:

```text
results/llmsr/model_comparison/
├── raw/
│   ├── qwen_seed0.csv
│   ├── llama_seed0.csv
│   └── deepseek_seed0.csv
├── summary/
│   ├── comparison.csv
│   └── model_summary.csv
└── reports/
    └── model_comparison.md
```

Headline results from the reported quick comparison:

- Qwen: 100% extraction and recovery.
- DeepSeek: 7.5% extraction, with the token budget identified as a possible limitation.
- Llama: 15% extraction, with the import filter identified as a possible limitation.

### 19.6 Visualization

The visualization varies $x_1$ while holding $x_2$ and $x_3$ at their medians.

This represents a one-dimensional slice of the three-variable equation, not a full three-dimensional visualization.

This distinction should be stated explicitly in the figure captions.

---

## 20. Reproducibility and Execution

### Requirements

- Python 3.13.
- Dependencies listed in `pyproject.toml`.
- Ollama installed and running.
- Required Ollama models downloaded.

### Environment Setup

```powershell
uv sync
```

### Model Downloads

```powershell
ollama pull qwen2.5-coder:7b

# Optional models for comparison
ollama pull llama3.1:8b
ollama pull deepseek-r1:8b
```

### Verify Installation

```powershell
ollama list

Invoke-RestMethod http://localhost:11434/api/tags
```

### Run the Model Comparison

Validate the setup without making LLM requests:

```powershell
python scripts/compare_models_llmsr.py --dry-run
```

Run a quick single-model check:

```powershell
python scripts/compare_models_llmsr.py --models qwen --seeds 1 --rounds 5 --quick
```

Run the quick three-model comparison:

```powershell
python scripts/compare_models_llmsr.py --models qwen,llama,deepseek --seeds 1 --rounds 10 --quick
```

Alternatively, use `uv`:

```powershell
uv run python scripts/compare_models_llmsr.py --models qwen,llama,deepseek --seeds 1 --rounds 10 --quick
```

### Run the Primary Notebook Experiment

Open:

```text
src/methods/LLM-SR/llmsr_newton_law_ollama.ipynb
```

Then run the notebook cells in order:

1. Setup: imports and `cfg`.
2. `PROVIDERS` cell.
3. Configuration cell — verify that it prints `Model: qwen2.5-coder:7b`.
4. Data-loading cell.
5. Data-quality cell.
6. Recovery self-test cell — verify `recovered: True`.
7. Prompt-builder cell.
8. Extraction and compilation cells.
9. BFGS and SymPy cells.
10. Client cell.
11. Selection cell.
12. Search-loop cell.
13. Experiment execution cell.
14. Summary cell.

The reported seed-0 output is:

```text
seed=0 recovered=True G_err=0.11% ...
```

This is a reference to the reported result, not a guaranteed output for every new run.

### Run the Three Diagnostic Conditions

For each diagnostic condition:

1. Edit the configuration cell to change the relevant switch.
2. Re-run the configuration cell.
3. Verify that the model is still `qwen2.5-coder:7b`.
4. Re-run the experiment cell.
5. Confirm that the corresponding CSV file was generated in `results/`.

### Full Recommended Flow

**Step 1: Model comparison**

```powershell
python scripts/compare_models_llmsr.py --models qwen,llama,deepseek --seeds 1 --rounds 10 --quick
```

**Step 2: Primary experiment and three diagnostics**

Run each condition separately in the notebook.

Estimated time: approximately 25 minutes per condition.

**Step 3: Memorisation summary**

Run the final notebook cell after all four result CSV files have been generated.

### Common Failure Modes and Fixes

#### Failure: `best mse` stays at approximately `6.728`

**Possible cause:** The `PROVIDERS` cell was edited, but the configuration cell was not re-run. The kernel may still be using the previous model.

**Fix:**

1. Re-run the `PROVIDERS` cell.
2. Re-run the configuration cell.
3. Verify that it prints:

```text
Model: qwen2.5-coder:7b
```

#### Failure: `best mse` drops but remains above `0.1`

**Possible cause:** The model generates code, but the candidate equations are poor.

**Fix:** Inspect:

```text
results/llmsr/newton_samples.csv
```

Check the `code` column to see what the LLM proposed. Repeatedly generating `params[0]` may indicate that the model is not following the prompt effectively.

#### Failure: `recovery_rate = 1.0` but `G_error` is large

**Possible cause:** The exponents were recovered, but the fitted intercept may differ from the expected value.

**Fix:** Inspect:

- `fitted_k1`
- `fitted_k2`
- `fitted_k3`
- `fitted_b`

A correct exponent structure does not automatically guarantee an accurate gravitational constant.

#### Failure: `key 'newton' not found`

**Possible cause:** The `[equations.newton]` section is missing from `config.toml`.

**Fix:** Add the configuration block shown in Section 5.

#### Failure: `FileNotFoundError: data/newton/newton_log.csv`

**Possible cause:** The log-transformed dataset has not been generated.

**Fix:** Run the preprocessing step that creates `newton_log.csv` from the original dataset.

#### Failure: `uv not recognized` on Windows

**Possible fix:**

```powershell
& "$env:USERPROFILE\.local\bin\uv.exe" sync
```

Alternatively, use Python directly if the correct virtual environment is active.

---

## 21. Important Limitations

### Dataset Size

The dataset contains only 45 observations. Results should be interpreted within that limitation.

The extrapolation split is based on distance, with the farthest third held out. This does not represent a completely independent physical regime.

### Seeds

A single seed provides a binary recovery result of 1.0 or 0.0, without information about run-to-run variation.

For the research report, five seeds are recommended to provide a more informative recovery rate.

### Cross-Validation Limitation

Cross-validation refits the numerical coefficients for each fold but does not repeat the LLM structure search.

This differs from methods that perform a complete search within each fold and must be documented when comparing methodologies.

### Data Rounding, Not Noise

The deviations in the implied gravitational constant are attributed to limited precision in the masses and distances.

They should not automatically be described as Gaussian measurement noise.

### Reasoning-Model Limitation

DeepSeek-R1 returned 37 of 40 empty replies in the reported quick comparison.

The token budget of 2048 was identified as a possible cause because reasoning output consumed the available response budget.

Larger token budgets should be tested before drawing general conclusions about reasoning-model capabilities.

### Import-Filter Limitation

Llama 3.1 returned 34 of 40 replies containing `import numpy as np`.

The notebook's extraction function strips import lines before the safety check. The comparison script also includes this handling.

This demonstrates that output-format requirements and safety-filter configuration can strongly influence extraction success.

### AST Safety Is Not a Sandbox

Generated code executes in-process.

The restricted `SAFE_BUILTINS` namespace and AST checks are not equivalent to process isolation or a secure sandbox.

### API Caching Not Implemented

The notebook does not cache LLM responses.

Re-running the search makes new API calls. Adding response caching is a possible reproducibility improvement, but it is not currently implemented.

### Model-Specific Results

Results obtained using Qwen2.5-Coder 7B should not be generalized to larger hosted models or other model families.

The model comparison demonstrates that extraction and recovery can depend substantially on the selected model and its configuration.

### Four Conditions Must Be Run Separately

The final summary cell reads the four condition CSV files but does not execute the conditions automatically.

Each condition requires changing the relevant switch and re-running the experiment.

---

## 22. Overall Objective

The overall objective is to evaluate whether an LLM can discover meaningful mathematical structures from scientific data when combined with numerical optimization.

The experiment investigates:

1. Whether the LLM can recover Newton's gravitational relationship.
2. Whether numerical parameter fitting recovers the physical constant to useful precision.
3. Whether including sample observations (DataBlind) influences recovery.
4. Whether providing physical descriptions (Generic) influences recovery.
5. Whether the method can identify an altered mathematical relationship (Counterfactual).

The experiment combines language-model reasoning, symbolic mathematics, numerical optimization and scientific evaluation to study LLM-guided symbolic regression.

A central objective is to distinguish **data-driven inference** from **memorisation of well-known physical laws**.

---

## 23. Quick Reference

| Task | Command / Action |
|---|---|
| Install dependencies | `uv sync` |
| Download Qwen | `ollama pull qwen2.5-coder:7b` |
| Validate model comparison setup | `python scripts/compare_models_llmsr.py --dry-run` |
| Quick single-model check | `python scripts/compare_models_llmsr.py --models qwen --seeds 1 --rounds 5 --quick` |
| Full model comparison | `python scripts/compare_models_llmsr.py --models qwen,llama,deepseek --seeds 1 --rounds 10 --quick` |
| Run primary notebook | Open `src/methods/LLM-SR/llmsr_newton_law_ollama.ipynb` and execute cells in order |
| Verify notebook model | Configuration cell prints `Model: qwen2.5-coder:7b` |
| Run diagnostics | Change `DATA_PREVIEW`, `DESCRIPTION_MODE` or `COUNTERFACTUAL` individually |
| Build memorisation summary | Run the final notebook cell after all four CSV files exist |
| Inspect results | `Get-ChildItem results/llmsr/newton*.csv, results/llmsr/model_comparison/summary/*.csv` |

### Expected Primary Result (Qwen, 5 Seeds)

The following are expected reference values, not guaranteed outcomes for a new run:

| Metric | Expected Value |
|---|---:|
| Recovery rate | 5/5 (or 4/5 if one seed fails) |
| NMSE | Approximately 0.000007 |
| Gravitational constant relative error | Approximately 0.1% |
| Complexity | Approximately 11 nodes |

### Expected DataBlind Result

The expected DataBlind recovery rate is potentially close to 5/5 because Newton's law is well known and may already be represented in the model's prior knowledge.

If this occurs, it is an important finding for the memorisation investigation rather than necessarily an experimental failure.

### Expected Counterfactual Result

The Counterfactual condition investigates whether the model follows the altered data or retains the familiar Newton relationship.

| Recovered Exponent | Possible Interpretation |
|---|---|
| $k_3 \approx -3$ | The recovered structure follows the altered relationship |
| $k_3 \approx -2$ | The recovered structure follows the familiar Newton exponent |

Either result is reportable and interpretable in the context of the experiment's limitations.

---

**Project focus:** Evaluating whether LLM-guided symbolic regression can recover interpretable mathematical relationships from scientific observations while distinguishing genuine data-driven inference from prior knowledge.