import os
import sys
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

# ============================================================
# Configuration
# ============================================================

# Resolves to D:\Yr4\Research Trends\Implementations\py_sr
BASE_DIR = Path(__file__).resolve().parent

if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

INPUT_FILE = BASE_DIR / "data" / "solar_system.pkl"
OUTPUT_FILE = BASE_DIR / "data" / "gravitational_dataset.csv"
OUTPUT_AVG_FILE = BASE_DIR / "data" / "gravitational_dataset_avg.csv"

DT_DAYS = 1.0 / 48.0  # 30-minute timestep in days

AU_METRES = 149597870700.0
DAY_SECONDS = 86400.0

# ============================================================
# Selected planet-moon relationships
# ============================================================

PLANETS = [
    "mercury",
    "venus",
    "earth",
    "mars",
    "jupiter",
    "saturn",
    "uranus",
    "neptune",
]

MOON_HOSTS = {
    "jupiter": [
        "io",
        "europa",
        "ganymede",
        "callisto",
    ],
    "saturn": [
        "enceladus",
        "tethys",
        "dione",
        "rhea",
        "titan",
        "hyperion",
        "iapetus",
        "phoebe",
    ],
    "neptune": [
        "triton",
        "nereid",
    ],
}

# ============================================================
# Load StarSystem
# ============================================================

with open(INPUT_FILE, "rb") as file:
    system = pickle.load(file)

names = [
    str(name).lower()
    for name in system.get_names()
]

masses = np.asarray(system.get_masses(), dtype=np.float64)
positions = np.asarray(system.get_positions(), dtype=np.float64)
velocities = np.asarray(system.get_velocities(), dtype=np.float64)

print("Loaded system from:", INPUT_FILE)
print("Bodies:", len(names))
print("Positions:", positions.shape)
print("Velocities:", velocities.shape)

if positions.shape != velocities.shape:
    raise ValueError("Position and velocity shapes do not match.")

if positions.shape[1] != len(names):
    raise ValueError("Body count does not match trajectory arrays.")

if len(masses) != len(names):
    raise ValueError("Mass count does not match body arrays.")

if not np.all(np.isfinite(positions)):
    raise ValueError("Positions contain invalid values.")

if not np.all(np.isfinite(velocities)):
    raise ValueError("Velocities contain invalid values.")

if DT_DAYS <= 0:
    raise ValueError("DT_DAYS must be positive.")

body_indices = {
    name: index
    for index, name in enumerate(names)
}

# ============================================================
# Construct selected two-body pairs
# ============================================================

pairs = []

if "sun" not in body_indices:
    raise ValueError("Sun is missing from the dataset.")

# Sun-planet pairs
for planet in PLANETS:
    if planet not in body_indices:
        raise ValueError(f"Missing planet: {planet}")

    pairs.append(("sun", planet))

# Planet-moon pairs
for host, moons in MOON_HOSTS.items():
    if host not in body_indices:
        raise ValueError(f"Missing moon host: {host}")

    for moon in moons:
        if moon not in body_indices:
            raise ValueError(f"Missing moon: {moon}")

        pairs.append((host, moon))

print("\nSelected pairs:", len(pairs))

# ============================================================
# Calculate acceleration using central differences
# ============================================================

accelerations = (
    velocities[2:] - velocities[:-2]
) / (2.0 * DT_DAYS)

positions = positions[1:-1]

accelerations_si = (
    accelerations * AU_METRES / (DAY_SECONDS ** 2)
)

# ============================================================
# Generate pairwise dataset (Vectorized)
# ============================================================

pair_dfs = []
avg_records = []
n_steps = len(positions)
timesteps = np.arange(1, n_steps + 1)

for obj1, obj2 in pairs:

    i = body_indices[obj1]
    j = body_indices[obj2]

    m1 = masses[i]
    m2 = masses[j]

    if m1 <= 0 or m2 <= 0:
        raise ValueError(f"Invalid mass for pair: {obj1}, {obj2}")

    relative_position = positions[:, j] - positions[:, i]

    relative_acceleration = (
        accelerations_si[:, j] - accelerations_si[:, i]
    )

    distance_au = np.linalg.norm(relative_position, axis=1)

    if np.any(distance_au == 0):
        raise ValueError(f"Zero separation for {obj1}, {obj2}")

    distance_m = distance_au * AU_METRES
    direction = relative_position / distance_au[:, None]

    reduced_mass = (m1 * m2) / (m1 + m2)

    radial_acceleration = np.sum(
        relative_acceleration * direction,
        axis=1
    )

    force_radial = -reduced_mass * radial_acceleration

    pair_dfs.append(pd.DataFrame({
        "timestep": timesteps,
        "obj1": obj1,
        "obj2": obj2,
        "m1_kg": m1,
        "m2_kg": m2,
        "dx_AU": relative_position[:, 0],
        "dy_AU": relative_position[:, 1],
        "dz_AU": relative_position[:, 2],
        "r_AU": distance_au,
        "r_m": distance_m,
        "a_rel_x_m_s2": relative_acceleration[:, 0],
        "a_rel_y_m_s2": relative_acceleration[:, 1],
        "a_rel_z_m_s2": relative_acceleration[:, 2],
        "a_radial_m_s2": radial_acceleration,
        "F_radial_N": force_radial,
    }))

    avg_records.append({
        "obj1": obj1,
        "obj2": obj2,
        "m1_kg": m1,
        "m2_kg": m2,
        "avg_r_AU": float(np.mean(distance_au)),
        "avg_r_m": float(np.mean(distance_m)),
        "avg_F_radial_N": float(np.mean(force_radial)),
    })

# ============================================================
# Save datasets
# ============================================================

df = pd.concat(pair_dfs, ignore_index=True)
df_avg = pd.DataFrame(avg_records)

OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

df.to_csv(OUTPUT_FILE, index=False)
df_avg.to_csv(OUTPUT_AVG_FILE, index=False)

print("\nFull dataset generated successfully")
print("Output:", OUTPUT_FILE)
print("Rows:", len(df))
print("Columns:", len(df.columns))
print("Unique pairs:", len(df_avg))

print("\nAveraged pair dataset saved to:", OUTPUT_AVG_FILE)
print(df_avg.to_string(index=False))
