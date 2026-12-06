# SI 608 Final Project · Bus Layers in a Subway City

This project studies weekday morning subway entries, access to jobs, and subway closure scenarios in Brooklyn.

## View the notebooks

- [Final project notebook](final_project_revised.ipynb) contains the saved M1, M2, and M3 results for 156 subway complexes, 20,000 sampled home–work pairs, and 29 closure scenarios. The sensitivity checks use 500 pairs and 3 closures.
- [Midpoint notebook](midpoint_project.ipynb) contains the preliminary analysis and study map.

Both notebooks include their saved tables and figures for preview. The PNG files in `figure/` are the project figures. The processed midpoint map tables and data source manifest are in `data/`.

## Python setup

The original analysis used **Python 3.12.10**. Create and activate a virtual environment with Python 3.12, then install the project dependencies.

```bash
python -m pip install -r requirements.txt
python -m pytest -q tests
```

For a local Jupyter kernel, install `ipykernel` in the same environment.

## Reproduce the analysis

This backup omits the run archives. To execute all cells from the repository root, restore the original `runs/full_20261130_140405/` for the final notebook or `runs/midpoint/` for the midpoint notebook. The final notebook reads the presentation images from `figure/`.

To rebuild the pipeline, obtain the original raw data snapshots and verify their checksums against `data/raw/SOURCES.json`. Run the command from the repository root.

```bash
python -m transit_project run --config config_full.yaml --through T40
```

The command creates a new timestamped run. `config_full.yaml` defines the full analysis. `config.yaml` is the CLI default and is also read by the graph snapshot step (T04G).
