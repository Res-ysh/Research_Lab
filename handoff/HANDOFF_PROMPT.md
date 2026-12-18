# Continuation prompt

Continue Research Intelligence Lab, a free local scientific research platform for a student. The vision is a scientific dataset explorer and sourced literature gap mapper, eventually connected as literature ? question ? hypothesis ? dataset ? analysis ? report. Work incrementally, test changes, explain limitations and keep all four handoff documents updated. Never fabricate scientific sources or claim novelty from search results.

Before editing, read handoff/CURRENT_STATE.md, NEXT_TASK.md and DECISION_LOG.md, inspect the repository and reconcile documentation with actual files. Preserve existing work.

The Streamlit app is app.py. Core modules in ril/ cover CSV loading and profiles, correlations, IQR flags, Welch tests, Ward clustering, Crossref retrieval, title grouping, citation links, 3D workflow and literature web, Markdown reporting and streaming online k-means. Tests are in tests/. The workflow diagram supports rotation and stage navigation. Literature search retrieves up to 1,000 Crossref records in pages, deduplicates and displays a rotatable 3D web. Strings indicate shared title words or deposited citations. Select a publication to inspect its source. Positions are illustrative. Collections are session-only.

Training reads local CSVs twice in chunks, standardizes complete finite rows and trains online k-means. CPU uses NumPy and CUDA uses optional CuPy. Auto prefers CPU for small workloads and tries GPU for larger cluster/feature combinations. It is not a language model. GPU works on the tested RTX 2050 4 GiB. Other PCs can use CPU, or compatible NVIDIA CUDA 12 systems can install requirements-gpu.txt. GPU packages are large and require a compatible driver.

Windows PowerShell setup from the project folder
    python -m venv .venv
    .\.venv\Scripts\python.exe -m pip install -r requirements.txt
    .\.venv\Scripts\python.exe -m pip install -r requirements-gpu.txt
    .\.venv\Scripts\python.exe -m streamlit run app.py
    .\.venv\Scripts\python.exe -m pytest -q

The GPU install is optional. CLI example
    .\.venv\Scripts\python.exe -m ril.training datasets/plant_growth_demo.csv --features water_ml height_cm --clusters 3 --device auto --output model.json

Latest verification: 18 tests passed including CUDA, pip check passed, AppTest initial/mapper/training pages had zero exceptions. Live Crossref search requested 1,000 and returned 961 unique records. A synthetic million-row, two-feature, three-cluster run took 1.76 seconds on CPU and 16.12 seconds on CUDA including initialization. Timings are one measurement. Browser interactions remain unverified.

Latest changes include ril/literature_web.py, requirements-gpu.txt, updates to ril/training.py, literature.py, app.py and README.md, plus tests/test_web_cuda.py. Earlier work added ril/workflow.py and training.py and tests/test_training_workflow.py. Do not rebuild these features unnecessarily.

Next add browser-level interaction tests for search, source inspection, downloads and training controls. Check network and CUDA error feedback. Acceptance requires verified interactions and actual test results. Update documentation and all four handoff files after each task and share the handoff link with the owner.

Latest launch check: Streamlit started on port 8502 and 18 tests passed. User reported the same error without details. Obtain the exact error if the correct launch command still fails.
