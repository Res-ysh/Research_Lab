# Research Intelligence Lab

A local Streamlit platform for exploratory scientific analysis and literature discovery.

## Windows setup

Use Python 3.11 or 3.12 in PowerShell from the project folder.

    python -m venv .venv
    .\.venv\Scripts\python.exe -m pip install -r requirements.txt
    .\.venv\Scripts\python.exe -m streamlit run app.py

Upload datasets/plant_growth_demo.csv to try the explorer. It is synthetic data. Run tests with .\.venv\Scripts\python.exe -m pytest -q.

## Features

The explorer profiles UTF-8 CSV files up to 10 MiB, plots distributions, flags IQR outliers, calculates pairwise Pearson correlations, runs independent-group Welch t tests and performs standardized Ward clustering. Download the current analysis as Markdown.

The gap mapper queries Crossref, filters by publication type, groups titles by word overlap, displays deposited citation links within results, and keeps a downloadable collection during the session. Search requires internet access. Metadata and abstracts can be incomplete. Search results and title groups are starting points for a literature review.

See docs/methodology.md for assumptions, docs/architecture.md for structure and handoff/HANDOFF_PROMPT.md for continuation.

## Interactive workflow and literature web

Open Research Workflow to rotate and zoom the 3D stage diagram. Select a stage to navigate. In Research Gap Mapper, enter a topic and request up to 1,000 Crossref publications. Drag the 3D web to rotate it, hover over points and inspect a publication using the selector. Strings indicate shared title words or deposited citations. Positions are illustrative. Search requires internet access and may return fewer unique records.

## Model training on another PC

The Model Training page reads a local CSV in batches and trains online k-means. Auto prefers CPU for small feature/cluster combinations and uses CUDA for larger combinations when available. Select cuda to force GPU use. This heuristic does not guarantee the fastest device. Other PCs can use CPU without extra packages. For NVIDIA CUDA 12 compatible systems, install the optional GPU dependencies in the same environment:

    .\.venv\Scripts\python.exe -m pip install -r requirements-gpu.txt
    .\.venv\Scripts\python.exe -c "from ril.training import gpu_status; print(gpu_status())"

A compatible NVIDIA driver is required. GPU dependencies are large. Check the [CuPy installation guide](https://docs.cupy.dev/en/stable/install.html) for other CUDA versions and operating systems. CUDA is unavailable on many non-NVIDIA GPUs. Training uses two CSV passes, drops rows with missing or nonfinite selected features, standardizes features and trains in batches. Choose smaller batches if GPU memory is limited. This is a clustering model. It does not train a general-purpose language model.

CLI example

    .\.venv\Scripts\python.exe -m ril.training datasets/plant_growth_demo.csv --features water_ml height_cm --clusters 3 --device auto --output model.json

The output path must not already exist. Large files use the local path field or CLI. The explorer uploader retains its 10 MiB limit.

On the RTX 2050, a single measured run with 1,000,000 synthetic rows, two features and three clusters took 1.76 seconds on CPU and 16.12 seconds on CUDA. This includes CSV processing and GPU initialization. Results vary by machine and workload.
