# Decisions

- Keep scientific functions separate from Streamlit for direct testing.
- Use SciPy for Welch tests and Ward clustering, with complete-row standardization and a UI size limit.
- Use Crossref metadata with DOI links and retrieval timestamps. Topic grouping is based on title word overlap.
- Keep collections and selected results in session memory. Durable storage is deferred.

- Use a Plotly 3D workflow with a stage selector and navigation. Use two-pass streaming online k-means for large local CSVs. CUDA is optional through PyTorch; CPU uses NumPy. The GPU is 4 GiB, so batches limit GPU memory.

- Replace optional PyTorch backend with CuPy CUDA 12. CuPy follows NumPy operations and supports the trainer without a deep-learning framework.
- Auto uses CPU for small cluster/feature combinations because the measured million-row two-feature workload was faster on CPU. Explicit CUDA remains available.
- Retrieve Crossref records in pages of 100, deduplicate and cap at 1,000. The 3D web bounds displayed links to 4,000. Shared-word links are illustrative.
