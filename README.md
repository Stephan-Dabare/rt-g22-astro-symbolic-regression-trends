# Symbolic Regression for Astronomical Laws

Symbolic regression (SR) searches for the form of an equation, not just its parameters.
This project tests how well three SR approaches rediscover physical laws that are already known.
The aim is controlled equation recovery. It does not try to find new physics.

## What is compared

| Method | Family | Where |
| --- | --- | --- |
| gplearn | Classical genetic programming | `src/methods/gplearn/` |
| PySR | Modern evolutionary SR | `src/methods/PySR/`, `src/methods/pysr_gp.py` |
| LLM-SR | Language-model-guided SR | `src/methods/LLM-SR/` |

## Target laws

- **Kepler's Third Law.** Orbital period against semi-major axis for Solar System planets. Expected form `T ∝ a^(3/2)`.
- **Hubble's Law.** Recession velocity against distance. Uses a 1000-galaxy Cosmicflows-4 sample and Hubble's original 1929 data. Expected form `v = H0 · d`.
- **Newton's gravitation.** An extra LLM-SR experiment. It checks whether the model recalls the law from memory instead of learning it from data.

The laws, input columns and reference values are set in `config.toml`.

## How results are judged

Every method is scored with the same functions in `src/evaluate.py` and `src/metrics.py`:

- structure and parameter recovery
- prediction error (NMSE, R²), including extrapolation
- expression complexity
- robustness to noise and left-out points
- runtime cost

For LLM-SR, memorisation is tested directly. The prompts hide or change the physics, so a correct answer cannot come from recall alone.

## Layout

```
config.toml        experiment settings: seeds, splits, laws
data/              prepared datasets (kepler, hubble, newton) and raw sources
src/
  equations.py     loads each law and its dataset
  evaluate.py      shared scoring
  run.py           command-line runner for gplearn and PySR
  methods/         one folder of notebooks per method
scripts/           LLM-SR model comparison and memorisation runs
results/           outputs, one folder per method (gplearn, pysr, llmsr)
docs/              diagrams and method notes
```

## Running

Install dependencies with [uv](https://docs.astral.sh/uv/):

```bash
uv sync
```

PySR runs on Julia. The first `import pysr` downloads and sets up Julia, so it takes a few minutes.

Run one method on one law:

```bash
uv run python src/run.py gplearn kepler
uv run python src/run.py pysr hubble
```

LLM-SR runs from the notebooks in `src/methods/LLM-SR/`. It needs an API key or a local Ollama model, read from a `.env` file.

## Status

This is the code for a research project in progress. The accompanying literature review makes no experimental claims. Results in `results/` are working outputs, not final findings.
