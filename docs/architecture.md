# Architecture

app.py provides Streamlit controls and session state. ril/data.py handles CSV loading and profiles. ril/analysis.py contains statistical functions. ril/literature.py retrieves Crossref metadata and organizes titles and reference links. ril/report.py builds Markdown reports. Tests exercise the independent functions.
