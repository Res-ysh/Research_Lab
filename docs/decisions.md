# Decisions

Use local Streamlit and Pandas for an accessible interface. SciPy supplies statistical tests and hierarchical clustering. Standard-library HTTP avoids another direct dependency. Crossref is the initial source because its public metadata API supports queries without registration. Title similarity is a preliminary grouping heuristic. Limit clustering size because pairwise distances grow quadratically.
