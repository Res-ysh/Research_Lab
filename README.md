# Research Intelligence Lab

Research Intelligence Lab (RIL) is a local-first workspace for exploratory data analysis, literature discovery, and scalable clustering. It combines a Python/Streamlit application with a no-install HTML preview.

> **Try the HTML demo:** open [`trial.html`](./trial.html) in a browser. It includes a synthetic dataset and can profile a CSV locally in your browser. No account is needed, and this preview does not upload data. For the complete application, follow the setup below.

## What it does

- **Research workflow:** interactive guide through the research process.
- **Discovery Explorer:** profile UTF-8 CSVs up to 10 MiB, inspect distributions and IQR outliers, calculate pairwise Pearson correlations, run independent-group Welch t tests, perform Ward clustering, and download a Markdown report.
- **Research Gap Mapper:** search Crossref publication metadata, inspect title themes and citation links, explore an illustrative 3D literature web, and save or download a session collection. Internet access is required for Crossref searches.
- **Model Training:** train a streaming online k-means model from a local CSV in batches, using CPU or optional CUDA acceleration, then download the model as JSON.

RIL is an exploratory research aid. Its output does not establish causation, statistical significance across uncorrected multiple tests, or novelty of a research gap. Review the assumptions and limitations in [`docs/methodology.md`](docs/methodology.md).

## Run the full application

Python 3.11 or 3.12 is recommended. From the repository directory, run these commands in PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Streamlit prints a local URL to open in your browser. Upload `datasets/plant_growth_demo.csv` in Discovery Explorer to try the analysis tools; it is synthetic example data.

Run the test suite with:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

## Train a model from a local CSV

The Model Training page and CLI read local files in batches, so they are suitable for CSVs larger than the Explorer's upload limit. The trainer standardizes selected numeric features and skips rows with missing or non-finite feature values. It makes two passes over the CSV and produces an online k-means model; it does not train a general-purpose language model.

```powershell
.\.venv\Scripts\python.exe -m ril.training datasets/plant_growth_demo.csv --features water_ml height_cm --clusters 3 --device auto --output model.json
```

The output path must not already exist. `--device` accepts `auto`, `cpu`, or `cuda`. Auto may select CUDA for larger feature/cluster combinations when a working CUDA setup is detected; it is a heuristic, not a performance guarantee. CPU training works without GPU dependencies.

For an NVIDIA GPU with a compatible CUDA 12 driver, install the optional dependencies:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-gpu.txt
.\.venv\Scripts\python.exe -c "from ril.training import gpu_status; print(gpu_status())"
```

See the [CuPy installation guide](https://docs.cupy.dev/en/stable/install.html) for platform and CUDA compatibility details. GPU support requires compatible NVIDIA hardware and drivers and is not available on every computer.

## Repository layout

```text
app.py                  Streamlit interface
trial.html              Standalone, browser-only CSV demo
ril/                    Data, analysis, literature, reporting, and training modules
datasets/               Small example CSV datasets
tests/                  Automated tests
docs/                   Architecture, methodology, decisions, and project notes
handoff/                Project handoff notes
requirements.txt        Core Python dependencies
requirements-gpu.txt    Optional CUDA dependency
```

For implementation notes, see [`docs/architecture.md`](docs/architecture.md). The trial page is a static preview, not an authenticated or hosted RIL service; no user account or server-side trial is configured in this repository.
