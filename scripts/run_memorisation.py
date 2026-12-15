from __future__ import annotations
import threading
import time
import argparse
import hashlib
import json
import os
import shutil
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

import nbformat
from nbclient import NotebookClient


# ------------------------------------------------------------
# PROJECT PATHS
# ------------------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

NOTEBOOK = (
    ROOT / "src" / "methods" / "LLM-SR" / "Newton"
    / "llmsr_newton_law_ollama.ipynb"
)

RESULTS_DIR = ROOT / "results" / "llmsr" / "newton"
RUNS_DIR = RESULTS_DIR / "runs"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
RUNS_DIR.mkdir(parents=True, exist_ok=True)


# ------------------------------------------------------------
# FIXED MODEL
# ------------------------------------------------------------

MODEL_NAME = "qwen2.5-coder:7b"
PROVIDER = "ollama"


# ------------------------------------------------------------
# FOUR EXPERIMENTAL CONDITIONS
# ------------------------------------------------------------

CONDITIONS = {
    "primary": {
        "description_mode": "newton",
        "data_preview": True,
        "counterfactual": False,
        "result_file": "llmsr_newton.csv",
    },
    "datablind": {
        "description_mode": "newton",
        "data_preview": False,
        "counterfactual": False,
        "result_file": "llmsr_newton_datablind.csv",
    },
    "generic": {
        "description_mode": "generic",
        "data_preview": True,
        "counterfactual": False,
        "result_file": "llmsr_newton_generic.csv",
    },
    "counterfactual": {
        "description_mode": "newton",
        "data_preview": True,
        "counterfactual": True,
        "result_file": "llmsr_newton_counterfactual.csv",
    },
}


def make_run_id():
    return datetime.now(timezone.utc).strftime(
        "%Y%m%dT%H%M%S_%fZ"
    )

def format_duration(seconds):
    seconds = int(seconds)
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def show_progress(completed, total, elapsed):
    width = 30
    percent = completed / total
    filled = int(width * percent)

    bar = "#" * filled + "." * (width - filled)

    print(
        f"\rOverall: [{bar}] {percent * 100:5.1f}% "
        f"| Runs: {completed}/{total} "
        f"| Elapsed: {format_duration(elapsed)}",
        flush=True,
    )


def heartbeat(stop_event, condition, run_index, total_runs, start_time):
    while not stop_event.wait(30):
        elapsed = time.monotonic() - start_time

        print(
            f"\n[RUNNING] {condition.upper()} "
            f"| Run {run_index}/{total_runs} "
            f"| Elapsed: {format_duration(elapsed)} "
            f"| Notebook execution is still active.",
            flush=True,
        )


def notebook_kernel_name(notebook):
    return (
        notebook.metadata.get("kernelspec", {}).get("name")
        or "python3"
    )


def check_notebook_patches(notebook):
    source = "\n".join(
        cell.source
        for cell in notebook.cells
        if cell.cell_type == "code"
    )

    required = [
        "LLMSR_SEEDS",
        "LLMSR_ROUNDS",
        "LLMSR_DESCRIPTION_MODE",
        "LLMSR_DATA_PREVIEW",
        "LLMSR_COUNTERFACTUAL",
        "expected_coefficients",
        "run_id",
    ]

    missing = [item for item in required if item not in source]

    if missing:
        raise RuntimeError(
            "The notebook is missing some automation edits: "
            + ", ".join(missing)
            + ". Check Parts 1 and 2 before running."
        )


def make_environment(args, condition, run_id):
    env = {
        "LLMSR_RUN_ID": run_id,
        "LLMSR_SEEDS": ",".join(str(s) for s in args.seed_values),
        "LLMSR_ROUNDS": str(args.rounds),

        "LLMSR_DESCRIPTION_MODE": condition["description_mode"],
        "LLMSR_DATA_PREVIEW": str(condition["data_preview"]).lower(),
        "LLMSR_COUNTERFACTUAL": str(condition["counterfactual"]).lower(),

        "LLMSR_SAMPLES_PER_PROMPT": str(args.samples_per_prompt),
        "LLMSR_EXAMPLES_PER_PROMPT": str(args.examples_per_prompt),
        "LLMSR_EXAMPLE_TEMPERATURE": str(args.example_temperature),
        "LLMSR_TEMPERATURE": str(args.temperature),
        "LLMSR_MAX_PARAMS": str(args.max_params),
    }

    return env


def run_condition(name, args, run_id, archive_dir,
                  run_index, total_runs):
    condition = CONDITIONS[name]

    print("\n" + "=" * 72)
    print(f"RUNNING CONDITION: {name.upper()}")
    print("=" * 72)

    notebook = nbformat.read(NOTEBOOK, as_version=4)
    check_notebook_patches(notebook)

    kernel_name = notebook_kernel_name(notebook)

    env = make_environment(args, condition, run_id)

    mode_dir = archive_dir / name
    mode_dir.mkdir(parents=True, exist_ok=True)

    executed_notebook = mode_dir / f"{name}_executed.ipynb"

    print(f"Model:       {MODEL_NAME}")
    print(f"Seeds:       {args.seed_values}")
    print(f"Rounds:      {args.rounds}")
    print(f"Temperature: {args.temperature}")
    print(f"Kernel:      {kernel_name}")
    print(f"Notebook:    {NOTEBOOK}")

    # Each condition gets its own fresh Jupyter kernel.
    client = NotebookClient(
        notebook,
        timeout=None,
        kernel_name=kernel_name,
        resources={"metadata": {"path": str(ROOT)}},
        allow_errors=False,
    )
    stop_event = threading.Event()
    start_time = time.monotonic()

    monitor = threading.Thread(
        target=heartbeat,
        args=(
            stop_event,
            name,
            run_index,
            total_runs,
            start_time,
        ),
        daemon=True,
    )

    print(
        f"\nStarting run {run_index}/{total_runs}: "
        f"{name.upper()}",
        flush=True,
    )

    monitor.start()

    try:
        # The new kernel inherits these environment variables.
        with patch.dict(os.environ, env):
            client.execute(cwd=str(ROOT))

        elapsed = time.monotonic() - start_time

        print(
            f"\n[SUCCESS] {name.upper()} completed "
            f"in {format_duration(elapsed)}",
            flush=True,
        )

    except Exception:
        error_text = traceback.format_exc()

        (mode_dir / "execution_error.txt").write_text(
            error_text,
            encoding="utf-8",
        )

        # Preserve the notebook and its outputs, including the failing cell.
        nbformat.write(notebook, executed_notebook)

        print(f"\nERROR while running {name}:")
        print(error_text)

        raise

    finally:
        stop_event.set()
        monitor.join(timeout=2)

    # Save the fully executed notebook.
    nbformat.write(notebook, executed_notebook)

    # Archive the CSV files created by the notebook.
    result_file = condition["result_file"]
    result_path = RESULTS_DIR / result_file

    if not result_path.exists():
        raise FileNotFoundError(
            f"The notebook completed, but the expected result CSV "
            f"was not created: {result_path}"
        )

    files_to_copy = [
        result_file,
        result_file.replace(".csv", "_samples.csv"),
        result_file.replace(".csv", "_summary.csv"),
        result_file.replace(".csv", "_plot.png"),
    ]

    for filename in files_to_copy:
        source = RESULTS_DIR / filename

        if source.exists():
            shutil.copy2(source, mode_dir / filename)

    print(f"\nSaved condition results to: {mode_dir}")

    return result_path


def main():
    global NOTEBOOK
    parser = argparse.ArgumentParser(
        description="Run all four Newton LLM-SR conditions."
    )

    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--rounds", type=int, default=40)

    parser.add_argument(
        "--conditions",
        default="primary,datablind,generic,counterfactual",
        help="Comma-separated condition names.",
    )

    parser.add_argument("--samples-per-prompt", type=int, default=4)
    parser.add_argument("--examples-per-prompt", type=int, default=2)
    parser.add_argument("--example-temperature", type=float, default=3.0)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--max-params", type=int, default=4)

    parser.add_argument(
        "--notebook",
        default=str(NOTEBOOK),
        help="Optional path to the experiment notebook.",
    )

    args = parser.parse_args()

    NOTEBOOK = Path(args.notebook).resolve()

    if not NOTEBOOK.is_file():
        raise FileNotFoundError(
            f"Notebook not found: {NOTEBOOK}\n"
            "Check the notebook path or use --notebook."
        )

    if args.seeds < 1 or args.rounds < 1:
        parser.error("--seeds and --rounds must both be positive.")

    if args.samples_per_prompt < 1 or args.examples_per_prompt < 1:
        parser.error("Prompt sample/example counts must be positive.")

    if args.temperature < 0 or args.example_temperature <= 0:
        parser.error("Invalid temperature setting.")

    wanted = [
        name.strip()
        for name in args.conditions.split(",")
        if name.strip()
    ]

    unknown = [name for name in wanted if name not in CONDITIONS]

    if unknown:
        parser.error(f"Unknown conditions: {unknown}")

    if not wanted:
        parser.error("No conditions selected.")

    args.seed_values = list(range(args.seeds))

    run_id = make_run_id()
    archive_dir = RUNS_DIR / run_id
    archive_dir.mkdir(parents=True, exist_ok=True)

    # Read and preserve the complete TOML project configuration.
    import tomllib

    config_path = ROOT / "config.toml"

    with open(config_path, "rb") as f:
        project_config = tomllib.load(f)

    notebook_hash = hashlib.sha256(
        NOTEBOOK.read_bytes()
    ).hexdigest()

    run_config = {
        "run_id": run_id,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "provider": PROVIDER,
        "model": MODEL_NAME,
        "notebook": str(NOTEBOOK),
        "notebook_sha256": notebook_hash,
        "seeds": args.seed_values,
        "rounds": args.rounds,
        "samples_per_prompt": args.samples_per_prompt,
        "examples_per_prompt": args.examples_per_prompt,
        "example_temperature": args.example_temperature,
        "temperature": args.temperature,
        "max_params": args.max_params,
        "conditions": {
            name: CONDITIONS[name] for name in wanted
        },
        "project_config_toml": project_config,
    }

    # Save the complete run configuration before starting.
    config_file = archive_dir / "config.json"

    config_file.write_text(
        json.dumps(run_config, indent=4, default=str),
        encoding="utf-8",
    )

    print("\n" + "#" * 72)
    print("NEWTON LLM-SR AUTOMATED EXPERIMENT")
    print("#" * 72)
    print(f"Run ID:    {run_id}")
    print(f"Model:     {MODEL_NAME}")
    print(f"Seeds:     {args.seed_values}")
    print(f"Rounds:    {args.rounds}")
    print(f"Conditions: {wanted}")
    print(f"Archive:   {archive_dir}")

    successful = []
    failed = []

    total_runs = len(wanted)
    experiment_start = time.monotonic()

    for index, name in enumerate(wanted, start=1):

        show_progress(
            index - 1,
            total_runs,
            time.monotonic() - experiment_start,
        )

        try:
            run_condition(
                name,
                args,
                run_id,
                archive_dir,
                index,
                total_runs,
            )

            successful.append(name)

        except Exception:
            failed.append(name)
            print(
                f"\n[FAILED] {name.upper()}. "
                "Continuing to the next condition.",
                flush=True,
            )

        show_progress(
            index,
            total_runs,
            time.monotonic() - experiment_start,
        )

    print("\n")

    # Save a final run report.
    report = {
        "run_id": run_id,
        "successful_conditions": successful,
        "failed_conditions": failed,
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
    }

    (archive_dir / "run_report.json").write_text(
        json.dumps(report, indent=4),
        encoding="utf-8",
    )

    print("\n" + "=" * 72)
    print("EXPERIMENT RUN FINISHED")
    print("=" * 72)
    print("Successful:", successful)
    print("Failed:", failed)
    print("Archived results:", archive_dir)

    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()