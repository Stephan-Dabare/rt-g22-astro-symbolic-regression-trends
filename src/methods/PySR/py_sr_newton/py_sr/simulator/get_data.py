import os
import time
import requests

BODIES = {
    # Sun & Planets
    "sun": "10",
    "mercury": "199",
    "venus": "299",
    "earth": "399",
    "mars": "499",
    "jupiter": "599",
    "saturn": "699",
    "uranus": "799",
    "neptune": "899",
    # Jupiter's Moons
    "io": "501",
    "europa": "502",
    "ganymede": "503",
    "callisto": "504",
    # Saturn's Moons
    # "mimas": "601",
    "enceladus": "602",
    "tethys": "603",
    "dione": "604",
    "rhea": "605",
    "titan": "606",
    "hyperion": "607",
    "iapetus": "608",
    "phoebe": "609",
    # Neptune's Moons
    "triton": "801",
    "nereid": "802",
    # "proteus": "808",
}

API_URL = "https://ssd.jpl.nasa.gov/api/horizons.api"
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "data", "barycenter")


START_TIME = "2019-01-01"
STOP_TIME = "2021-01-01"
STEP_SIZE = "30 m"


def download_all_bodies():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    for name, command_id in BODIES.items():
        output_path = os.path.join(OUTPUT_DIR, f"{name}.txt")

        params = {
            "format": "text",
            "COMMAND": f"'{command_id}'",
            "OBJ_DATA": "NO",
            "MAKE_EPHEM": "YES",
            "EPHEM_TYPE": "VECTORS",
            "CENTER": "500@0",
            "REF_PLANE": "ECLIPTIC",
            "REF_SYSTEM": "ICRF",
            "START_TIME": START_TIME,
            "STOP_TIME": STOP_TIME,
            "STEP_SIZE": STEP_SIZE,
            "OUT_UNITS": "AU-D",
            "VEC_TABLE": "2",
            "VEC_CORR": "NONE",
            "VEC_LABELS": "NO",
            "CSV_FORMAT": "YES",
        }

        print(f"Downloading {name} (ID: {command_id})...", end=" ", flush=True)
        try:
            response = requests.get(API_URL, params=params, timeout=60)
            response.raise_for_status()

            if "$$SOE" not in response.text or "$$EOE" not in response.text:
                print(f"FAILED -> {response.text[:150].strip()}")
                continue

            ephem_data = response.text.split("$$SOE")[1].split("$$EOE")[0].strip()

            with open(output_path, "w", encoding="utf-8") as f:
                f.write(ephem_data + "\n")

            print(f"Saved -> {output_path}")

        except requests.RequestException as e:
            print(f"ERROR: {e}")

        time.sleep(0.5)


if __name__ == "__main__":
    download_all_bodies()
