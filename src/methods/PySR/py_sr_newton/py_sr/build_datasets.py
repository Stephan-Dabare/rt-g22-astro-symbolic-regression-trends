
import subprocess
import sys
from pathlib import Path

# ============================================================
# Configuration
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
SIMULATOR_DIR = BASE_DIR / "simulator"

INSTRUCTIONS_FILE = BASE_DIR / "instructions.md"

INITIAL_INSTRUCTIONS = """NOTE:
This implementation was developed based on the code available in the following repository:

https://github.com/Pablo-Lemos/orbits

Modifications were made to the original implementation to generate and process datasets suitable for symbolic regression experiments.

FURTHER INSTRUCTIONS:

1. Run build_datasets.py
2. Then run each .ipynb file
"""

SCRIPTS = [
    SIMULATOR_DIR / "get_data.py",
    SIMULATOR_DIR / "read_orbits.py",
    BASE_DIR / "generate_full_dataset.py",
    BASE_DIR / "downsample_dataset.py"
]

# ============================================================
# Prepare instructions file before execution
# ============================================================

if not INSTRUCTIONS_FILE.exists():
    INSTRUCTIONS_FILE.write_text(
        INITIAL_INSTRUCTIONS,
        encoding="utf-8"
    )

    print("Created instructions.md")

# ============================================================
# Execute scripts sequentially
# ============================================================

for script_path in SCRIPTS:

    if not script_path.exists():
        raise FileNotFoundError(
            f"Script not found: {script_path}"
        )

    print(f"\n{'=' * 60}")
    print(f"Running {script_path.name}")
    print(f"{'=' * 60}")

    subprocess.run(
        [sys.executable, str(script_path)],
        cwd=BASE_DIR,
        check=True
    )

    print(f"\nCompleted: {script_path.name}")

# ============================================================
# Completion message
# ============================================================

print('\n\033[92mOpen "instructions.md" to continue.\033[0m')

print("\nDataset generation pipeline completed successfully.")
