# Contributing

Thanks for helping improve Research Intelligence Lab. Contributions should keep the app useful for exploratory research, preserve local-first data handling, and clearly describe analytical assumptions.

## Set up a development environment

Use Python 3.11 or 3.12. From the repository root:

**Windows PowerShell**

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest -q
```

**macOS / Linux**

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pytest -q
```

Run the app with `python -m streamlit run app.py` from the same environment. For GPU-specific work, see the optional CUDA instructions in the README.

## Make a change

1. Open or create an issue to describe substantial changes before starting implementation.
2. Keep pull requests focused and explain user-visible behavior and any methodology changes.
3. Add or update tests for changed behavior. Avoid tests that require network access or GPU hardware unless they skip cleanly when those resources are unavailable.
4. Update the README or documentation when setup, behavior, assumptions, or limitations change.
5. Run `python -m pytest -q` before submitting and include the result in the pull request.

Use the repository's existing patterns and keep changes small. Do not commit credentials, private datasets, local environment files, model output, or other generated artifacts.

## Research and data handling

Analysis output is exploratory and should not be presented as proof of causation, significance without design context, or literature novelty. Document assumptions and limitations when changing statistical methods. Do not add a network service or send uploaded research data externally without explicit documentation and review.
