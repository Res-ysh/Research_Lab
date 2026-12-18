# Current state

RIL is a local scientific discovery explorer and literature mapper. It aims to link literature, questions, hypotheses, datasets, analyses and reports.

The app includes CSV profiling, correlations, IQR flags, Welch tests, Ward clustering, Markdown reports, Crossref search and collections. The workflow page provides a rotatable 3D diagram. The literature mapper retrieves up to 1,000 records and shows a rotatable 3D network with shared title terms and citation links. The training page and CLI run streaming online k-means on local CSVs using CPU or optional CUDA.

Architecture: app.py provides Streamlit controls. ril/data.py, analysis.py, literature.py, literature_web.py, workflow.py, training.py and report.py contain logic. requirements.txt is the base setup and requirements-gpu.txt adds CuPy CUDA 12 support.

Windows Python 3.11 verified. RTX 2050 4 GiB CUDA works via CuPy 14.3.0. Last pytest run 18 passed including CUDA. pip check passed. Streamlit AppTest initial, mapper and training pages had zero exceptions. Live plant growth search requested 1,000 and returned 961 unique records. Browser rendering and upload interactions remain unverified.

One synthetic million-row benchmark with two features and three clusters took 1.76 s CPU and 16.12 s CUDA including initialization. Auto prefers CPU for small k times feature count and tries CUDA for larger combinations. This heuristic is unbenchmarked across machines.

Run .\.venv\Scripts\python.exe -m streamlit run app.py. Test with .\.venv\Scripts\python.exe -m pytest -q. GPU setup and CLI examples are in README.md.

Launch check: Streamlit 1.68 started successfully on local port 8502. 18 tests passed. Temporary server stopped after check. User's reported error text remains unknown.
