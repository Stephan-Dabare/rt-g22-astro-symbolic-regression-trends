import pandas as pd
import numpy as np
from pathlib import Path

# ============================================================
# Configuration
# ============================================================

RANDOM_SEED = 42

TRAIN_SAMPLES = 800
VALIDATION_SAMPLES = 200
TEST_SAMPLES = 200

TOTAL_SAMPLES = (
    TRAIN_SAMPLES +
    VALIDATION_SAMPLES +
    TEST_SAMPLES
)

# Resolve py_sr/data relative to this script (py_sr/downsample.py)
SCRIPT_DIR = Path(__file__).resolve().parent
DATA_DIR = SCRIPT_DIR / "data" if (SCRIPT_DIR / "data").exists() else Path("py_sr/data")

INPUT_FILE = DATA_DIR / "gravitational_dataset.csv"
OUTPUT_DIR = DATA_DIR / "strided_dataset"

# Bodies to exclude from sampling
EXCLUDED_BODIES = ["mercury"]

# Maximum allowed relative difference from Newtonian force
MAX_RELATIVE_ERROR = 0.10

# Physical constants
G = 6.67430e-11
AU_TO_METRES = 1.495978707e11

# ============================================================
# Load dataset
# ============================================================

if not INPUT_FILE.exists():
    raise FileNotFoundError(f"gravitational_dataset.csv not found at: {INPUT_FILE.resolve()}")

print("Loading dataset from:", INPUT_FILE.resolve())
df = pd.read_csv(INPUT_FILE)

keeping_obj1 = ["sun","jupiter", "saturn", "neptune"]

df = df[
    (df["obj1"].str.lower().isin(keeping_obj1)) &
    (~df["obj2"].str.lower().isin(EXCLUDED_BODIES))
].copy()

if df.empty:
    raise ValueError(f"No observations remain where obj1 is in {keeping_obj1}")

print("Object pairs:")
print(df[["obj1", "obj2"]].drop_duplicates().to_string(index=False))

# ============================================================
# Validate columns and clean invalid values
# ============================================================

required_columns = [
    "timestep", "obj1", "obj2",
    "m1_kg", "m2_kg", "r_AU", "F_radial_N"
]

missing = [
    column for column in required_columns
    if column not in df.columns
]

if missing:
    raise ValueError(f"Missing columns: {missing}")

df = df.replace([np.inf, -np.inf], np.nan)
df = df.dropna(subset=required_columns).copy()

original_count = len(df)

# ============================================================
# Calculate theoretical Newtonian force
# ============================================================

distance_m = df["r_AU"].to_numpy() * AU_TO_METRES

df["F_newton_N"] = (
    G
    * df["m1_kg"].to_numpy()
    * df["m2_kg"].to_numpy()
    / distance_m**2
)

# Compare simulated force against theoretical force.
# This assumes F_radial_N represents a positive force magnitude.

df["relative_error"] = (
    np.abs(
        df["F_radial_N"].to_numpy()
        - df["F_newton_N"].to_numpy()
    )
    / np.maximum(
        np.abs(df["F_newton_N"].to_numpy()),
        1e-12
    )
)

# ============================================================
# Filter observations
# ============================================================

filtered = df[
    df["relative_error"] <= MAX_RELATIVE_ERROR
].copy()

filtered_count = len(filtered)
removed_count = original_count - filtered_count

print("\nNewtonian force filtering")
print("==============================")

print("Original observations:", original_count)
print("Maximum relative error:", f"{MAX_RELATIVE_ERROR:.1%}")
print("Retained observations:", filtered_count)
print("Removed observations:", removed_count)

print(
    "Retention percentage:",
    f"{filtered_count / original_count * 100:.2f}%"
)

if filtered_count < TOTAL_SAMPLES:
    raise ValueError(
        f"Only {filtered_count} observations remain after filtering. "
        f"At least {TOTAL_SAMPLES} are required. "
        "Consider increasing MAX_RELATIVE_ERROR."
    )

# ============================================================
# Temporal stratified sampling across filtered observations
# ============================================================

rng = np.random.default_rng(RANDOM_SEED)

filtered = filtered.sort_values(
    ["timestep", "obj1", "obj2"]
).reset_index(drop=True)

n = len(filtered)

boundaries = np.linspace(
    0,
    n,
    TOTAL_SAMPLES + 1,
    dtype=int
)

selected_indices = []

for i in range(TOTAL_SAMPLES):

    start = boundaries[i]
    end = boundaries[i + 1]

    selected_index = rng.integers(start, end)

    selected_indices.append(selected_index)

sampled = filtered.iloc[selected_indices].copy()

# ============================================================
# Allocate training, validation and testing observations
# ============================================================

allocation = np.array(
    ["train"] * TRAIN_SAMPLES +
    ["validation"] * VALIDATION_SAMPLES +
    ["test"] * TEST_SAMPLES
)

rng.shuffle(allocation)

sampled["split"] = allocation

train_df = sampled[
    sampled["split"] == "train"
].copy()

validation_df = sampled[
    sampled["split"] == "validation"
].copy()

test_df = sampled[
    sampled["split"] == "test"
].copy()

# ============================================================
# Save datasets
# ============================================================

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

train_df.drop(columns=["split"]).to_csv(
    OUTPUT_DIR / "train_dataset.csv",
    index=False
)

validation_df.drop(columns=["split"]).to_csv(
    OUTPUT_DIR / "validation_dataset.csv",
    index=False
)

test_df.drop(columns=["split"]).to_csv(
    OUTPUT_DIR / "test_dataset.csv",
    index=False
)

sampled.drop(columns=["split"]).to_csv(
    OUTPUT_DIR / "sampled_dataset.csv",
    index=False
)

# ============================================================
# Results
# ============================================================

print("\nSampling completed")
print("==============================")

print("Original observations:", original_count)
print("After filtering:", filtered_count)

print("\nSampled observations:")
print("Training:", len(train_df))
print("Validation:", len(validation_df))
print("Testing:", len(test_df))
print("Total:", len(sampled))

print("\nRelative error statistics of selected observations:")
print(sampled["relative_error"].describe())

print("\nObject-pair distribution:")

for name, dataset in [
    ("Training", train_df),
    ("Validation", validation_df),
    ("Testing", test_df)
]:
    print(f"\n{name}:")
    print(
        dataset.groupby(["obj1", "obj2"]).size().to_string()
    )

print("\nSaved to:", OUTPUT_DIR.resolve())
