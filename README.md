# Research Intelligence Lab

Research Intelligence Lab (RIL) is a local-first research workspace for exploring datasets, discovering related literature, and training clustering models. The full application is built with Python and Streamlit. A standalone HTML preview is included for a quick, browser-only CSV exploration.

## Try it

### Browser-only preview

Open [`trial.html`](trial.html) directly in a modern browser. It starts with sample rows from the synthetic plant-growth dataset. Choose a numeric feature to view its distribution, or select a UTF-8 CSV (up to 10 MiB) to see a table preview and basic profile.

The HTML preview runs entirely in your browser: it does not upload your CSV, require an account, or connect to a RIL service. It is a lightweight preview, not a substitute for the analysis tools in the full app.

### Full application

Use Python 3.11 or 3.12. From the repository directory, create an environment, install the core dependencies, and start Streamlit:

**Windows PowerShell**

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

**macOS / Linux**

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m streamlit run app.py
```

Open the local URL printed by Streamlit. In **Discovery Explorer**, upload [`datasets/plant_growth_demo.csv`](datasets/plant_growth_demo.csv) to try the analysis workflow. This dataset is synthetic.

## Workspaces

| Workspace | What it provides |
| --- | --- |
| **Research Workflow** | An interactive, rotatable guide to the research process, with navigation between stages. |
| **Discovery Explorer** | Dataset profiling, distributions, IQR outlier flags, Pearson correlations, Welch two-sample tests, Ward clustering, and Markdown report downloads. |
| **Research Gap Mapper** | Search Crossref for up to 1,000 publications, filter by publication type, inspect title themes, explore an illustrative 3D literature web, group topics, and download metadata or a saved session collection. |
| **Model Training** | Batch-based online k-means training from a local CSV, with CPU support and optional CUDA acceleration. Download trained model details as JSON. |

Crossref search needs an internet connection and may return fewer unique records than requested. Search results and the literature visualization are aids for discovery—not evidence that a research gap is novel.

## Data and methods

- The Discovery Explorer accepts nonempty UTF-8 CSV files up to **10 MiB** and shows row, column, duplicate, type, and missing-value summaries.
- Correlations use pairwise finite observations and require at least three nonconstant pairs. Correlation does not establish causation.
- Outlier flags use Tukey fences at 1.5 times the interquartile range. Review flagged observations against the source data; a flag is not a finding.
- Welch's two-sided t test compares independent groups without assuming equal variances. It requires at least two finite observations in each group. The app does not adjust for multiple comparisons.
- Ward clustering standardizes complete numeric rows, uses Euclidean distance, and is limited to 2,000 input rows in the Explorer.
- Crossref metadata, titles, abstracts, and deposited references may be incomplete. Topic groups use title-word overlap and are exploratory.
- The Model Training page and CLI make two passes over a local CSV, standardize selected numeric features, and skip rows with missing or non-finite selected values. The model is online k-means; it is not a general-purpose language model.

Review [`docs/methodology.md`](docs/methodology.md) for additional assumptions and limitations. Reports include a UTC timestamp and input hash but do not capture all environment and provenance information needed for exact reproduction.

## Train a model from the command line

The CLI can process a local CSV in batches, including files larger than the Explorer's upload limit:

```powershell
.\.venv\Scripts\python.exe -m ril.training datasets/plant_growth_demo.csv --features water_ml height_cm --clusters 3 --device auto --output model.json
```

On macOS or Linux, replace the Python executable with `.venv/bin/python`. The output path must not already exist. `--device` accepts `auto`, `cpu`, or `cuda`; CPU works without GPU dependencies. Auto may select CUDA for larger feature/cluster combinations when a compatible setup is available. This is a heuristic, not a guarantee of better performance.

### Optional NVIDIA CUDA support

For an NVIDIA GPU with a compatible CUDA 12 driver, install the optional dependencies into the same environment:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-gpu.txt
.\.venv\Scripts\python.exe -c "from ril.training import gpu_status; print(gpu_status())"
```

On macOS or Linux, use `.venv/bin/python` in place of the Windows executable. CUDA requires compatible NVIDIA hardware and drivers; CPU training remains available without it. Choose a smaller batch size if GPU memory is limited. See the [CuPy installation guide](https://docs.cupy.dev/en/stable/install.html) for platform and CUDA compatibility details.

In one benchmark on an RTX 2050, training on 1,000,000 synthetic rows with two features and three clusters took 1.76 seconds on CPU and 16.12 seconds on CUDA, including CSV processing and GPU initialization. This is a single hardware-specific run, not a performance guarantee; results vary by machine and workload.

## Tests

Run the test suite from the repository root:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

On macOS or Linux:

```bash
.venv/bin/python -m pytest -q
```

## Privacy and responsible use

RIL is designed to run locally. CSV analysis and model training use files provided on the machine running the app. The Research Gap Mapper sends literature queries to Crossref over the internet. The standalone HTML preview processes selected files in the browser and does not send them to a server.

Treat all statistical output as exploratory. Check study design, assumptions, data quality, and relevant literature before drawing conclusions. In particular, results do not prove causation or novelty.

## Contributing and security

Bug reports, feature requests, and pull requests are welcome. Read [`CONTRIBUTING.md`](CONTRIBUTING.md) for the development setup and contribution guidelines. For security concerns, follow [`SECURITY.md`](SECURITY.md); do not post vulnerability details in a public issue.

## Project structure

```text
app.py                  Streamlit application
trial.html              Browser-only CSV preview
ril/                    Data, analysis, literature, report, workflow, and training modules
datasets/               Example CSV files
tests/                  Automated tests
docs/                   Architecture, methodology, decisions, and project notes
handoff/                Project handoff notes
requirements.txt        Core Python dependencies
requirements-gpu.txt    Optional CUDA dependency
.github/                CI workflow and GitHub issue/PR templates
CONTRIBUTING.md         Contribution guide
SECURITY.md             Security reporting policy
LICENSE                 MIT License
```

For architecture and project notes, see [`docs/architecture.md`](docs/architecture.md), [`docs/decisions.md`](docs/decisions.md), and [`docs/roadmap.md`](docs/roadmap.md).

## License

This project is licensed under the [MIT License](LICENSE). Copyright (c) 2026 Res-ysh.
