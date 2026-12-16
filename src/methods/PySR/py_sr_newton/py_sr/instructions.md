# Dataset Generation and Symbolic Regression – Instructions

## 1. Project Background

This implementation is based on the following repository, with modifications for generating datasets suitable for symbolic regression experiments:

https://github.com/Pablo-Lemos/orbits

## 2. Environment Requirement

**IMPORTANT: Always activate and use the project's Python virtual environment (`pysr_env`) when running any `.py` or `.ipynb` files.**

For Jupyter notebooks, ensure that the selected kernel uses the same virtual environment.

## 3. Dataset Generation

Run `build_datasets.py` to execute the dataset-generation pipeline in the following order:

| Script | Description |
|---|---|
| `simulator/get_data.py` | Downloads Solar System ephemeris data from NASA JPL Horizons. |
| `simulator/read_orbits.py` | Reads the downloaded data and constructs the Solar System simulation object. |
| `generate_full_dataset.py` | Generates the full pairwise gravitational dataset from the orbital trajectories. |
| `downsample_dataset.py` | Filters and samples the gravitational dataset, producing training, validation, and testing datasets. |

The generated datasets are saved under `data/strided_dataset/`.

## 4. Working with the Generated Datasets

After successfully generating the datasets, use the following Jupyter notebooks in the specified order:

1. **`test_trajectory_data.ipynb`** – Examines the dataset summary and displays the derived orbital plots.

2. **`pySR_test.ipynb`** – Executes PySR symbolic regression on the derived gravitational dataset.

3. **`gp_learn_test.ipynb`** – Executes GP Learn symbolic regression on the derived gravitational dataset.

**Remember:** Run all notebooks using the `pysr_env` virtual environment kernel.

## 5. Further Instructions

Additional notes and implementation details will be added here when necessary.