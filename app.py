"""Local Streamlit entry point."""
import hashlib
import pandas as pd
import plotly.express as px
import streamlit as st

from ril.data import load_csv, profile
from ril.analysis import numeric_data, correlations, anomalies, welch_test, cluster
from ril.literature import search_many, themes, topic_clusters
from ril.literature_web import web_figure
from ril.report import report
from ril.workflow import STAGES, workflow_figure
from ril.training import gpu_status, train
import json
from pathlib import Path

st.set_page_config(page_title="Research Intelligence Lab", layout="wide")
st.title("Research Intelligence Lab")
pages = ["Research Workflow", "Discovery Explorer", "Research Gap Mapper", "Model Training"]
if "page" not in st.session_state:
    st.session_state.page = pages[0]
page = st.radio("Workspace", pages, horizontal=True, key="page")

if page == "Research Workflow":
    st.subheader("Interactive research workflow")
    st.caption("Drag to rotate, scroll to zoom and hover over each stage.")
    stage = st.selectbox("Explore a stage", range(len(STAGES)), format_func=lambda i: STAGES[i][0])
    st.plotly_chart(workflow_figure(stage), width="stretch")
    st.write(STAGES[stage][1])
    if st.button("Open " + STAGES[stage][3]):
        st.session_state.page = STAGES[stage][3]
        st.rerun()

if page == "Model Training":
    st.subheader("Large CSV model training")
    st.write("Train an online k-means clustering model in batches. The local file stays on this computer.")
    st.caption("Compute device: " + gpu_status())
    path = st.text_input("Local UTF-8 CSV path")
    features = st.text_input("Numeric feature names, comma separated")
    k = st.number_input("Clusters", 2, 100, 3)
    batch = st.select_slider("Batch size", options=[1024,2048,4096,8192,16384,32768], value=8192)
    device = st.selectbox("Device", ["auto","cuda","cpu"])
    if st.button("Train model", disabled=not path or not features):
        try:
            with st.spinner("Reading and training in batches"):
                model = train(Path(path), [v.strip() for v in features.split(",")], int(k), int(batch), device)
            st.session_state["trained_model"] = model
        except (ValueError, OSError, KeyError, RuntimeError) as exc:
            st.error(str(exc))
    if "trained_model" in st.session_state:
        model = st.session_state["trained_model"]
        st.success(f"Trained on {model['rows_available']:,} complete rows using {model['device']}.")
        st.download_button("Download model JSON", json.dumps(model, indent=2), "ril_model.json", "application/json")

if page == "Discovery Explorer":
    upload = st.file_uploader("Upload a UTF-8 CSV (up to 10 MiB)", type=["csv"])
    if upload is None:
        st.info("Upload a dataset to begin exploratory profiling.")
    else:
        try:
            raw = upload.getvalue()
            data = load_csv(raw)
        except ValueError as exc:
            st.error(str(exc))
            st.stop()
        st.subheader("Dataset overview")
        a, b, c = st.columns(3)
        a.metric("Rows", len(data))
        b.metric("Columns", len(data.columns))
        c.metric("Duplicate rows", int(data.duplicated().sum()))
        summary = profile(data)
        st.dataframe(summary)
        st.dataframe(data.head(100))
        digest = hashlib.sha256(raw).hexdigest()
        if st.session_state.get("dataset_hash") != digest:
            st.session_state["dataset_hash"] = digest
            st.session_state["saved_results"] = {}
        sections = [("Profile", summary)]
        nums = numeric_data(data).columns.tolist()
        if nums:
            st.subheader("Distribution and anomaly detection")
            col = st.selectbox("Numeric column", nums)
            st.plotly_chart(px.histogram(data, x=col))
            try:
                flagged, low, high = anomalies(data[col])
                st.write(f"Outlier fences: {low:.3g} to {high:.3g}. Flags: {len(flagged)}")
                st.dataframe(flagged.rename("value"))
                sections.append(("IQR flags for " + col, flagged.rename("value").to_frame().reset_index()))
            except ValueError as exc:
                st.info(str(exc))
        if len(nums) >= 2:
            st.subheader("Pearson correlations")
            corr = correlations(data)
            st.dataframe(corr)
            sections.append(("Correlations", corr))
            st.subheader("Clustering")
            chosen = st.multiselect("Numeric features", nums, default=nums[:2])
            k = st.number_input("Maximum clusters", min_value=2, max_value=10, value=2)
            if st.button("Run Ward clustering"):
                try:
                    if len(data) > 2000:
                        raise ValueError("Clustering is limited to 2,000 rows.")
                    labels = cluster(data, chosen, int(k))
                    st.dataframe(labels.to_frame())
                    st.session_state["saved_results"]["Cluster assignments"] = labels.reset_index()
                except ValueError as exc:
                    st.warning(str(exc))
        groups = [c for c in data.columns if 2 <= data[c].nunique() <= 30]
        if nums and groups:
            st.subheader("Two-group hypothesis test")
            value = st.selectbox("Outcome", nums)
            group = st.selectbox("Grouping column", groups)
            levels = data[group].dropna().unique().tolist()
            first = st.selectbox("First group", levels)
            second = st.selectbox("Second group", levels, index=1)
            if st.button("Run Welch t test"):
                try:
                    result = welch_test(data, value, group, first, second)
                    st.write(result)
                    st.session_state["saved_results"]["Welch test " + str((value, group, first, second))] = pd.DataFrame([result])
                except ValueError as exc:
                    st.warning(str(exc))
        for name, result_table in st.session_state.get("saved_results", {}).items():
            sections.append((name, result_table))
        if st.session_state.get("saved_results") and st.button("Clear saved test and cluster results"):
            st.session_state["saved_results"] = {}
            st.rerun()
        st.caption("Exploratory results require study-design review. Correlation does not establish causation. Outliers do not establish discoveries.")
        st.download_button("Download current analysis report",
            report(raw, f"Rows: {len(data)}; columns: {len(data.columns)}", sections),
            file_name="ril_report.md", mime="text/markdown")

if page == "Research Gap Mapper":
    st.subheader("Search Crossref")
    query = st.text_input("Research topic")
    limit = st.number_input("Results", min_value=1, max_value=1000, value=1000)
    if st.button("Search publications") and query.strip():
        try:
            with st.spinner("Retrieving metadata"):
                progress = st.progress(0.0)
                st.session_state["papers"] = search_many(query, int(limit), progress.progress)
                progress.empty()
                st.session_state["paper_query"] = query
        except (OSError, ValueError) as exc:
            st.error("Search failed. Check your connection and try again. " + str(exc))
    papers = st.session_state.get("papers", [])
    if papers:
        types = sorted({p["type"] for p in papers})
        selected_types = st.multiselect("Publication types", types, default=types)
        papers = [p for p in papers if p["type"] in selected_types]
        if not papers:
            st.info("Select at least one publication type to view results.")
            st.stop()
        st.caption("Crossref metadata may be incomplete. Titles and abstracts do not establish novelty.")
        st.write("Frequent title terms", themes(papers))
        st.caption("Search: " + st.session_state.get("paper_query", ""))
        st.metric("Retrieved publications", len(papers))
        st.subheader("Interactive 3D literature web")
        st.caption("Drag to rotate, scroll to zoom and hover over a point for its title. Lines include shared title words and deposited citations. Layout is illustrative.")
        links = st.checkbox("Show connecting strings", value=True)
        st.plotly_chart(web_figure(papers, links))
        selected = st.selectbox("Inspect a publication", range(len(papers)), format_func=lambda i: papers[i]["title"] or papers[i]["doi"] or str(i))
        paper = papers[selected]
        st.write(paper["title"], paper["authors"], paper["year"])
        if paper["url"]:
            st.link_button("Open publication source", paper["url"])
        if paper["abstract"]:
            st.text(paper["abstract"])
        if 2 <= len(papers) <= 100:
            k_topics = st.slider("Maximum topic groups", 1, min(8, len(papers)), min(3, len(papers)))
            labels = topic_clusters(papers, k_topics)
            st.dataframe(pd.DataFrame({"title": [p["title"] for p in papers], "topic_group": labels}))
        if st.button("Add results to collection"):
            collection = st.session_state.setdefault("collection", {})
            for paper in papers:
                collection[paper["doi"] or paper["title"]] = paper
        if st.session_state.get("collection"):
            st.write("Session collection", list(st.session_state["collection"].values()))
            st.download_button("Download collection", pd.DataFrame(st.session_state["collection"].values()).to_csv(index=False),
                               "collection.csv", "text/csv")
        st.dataframe(pd.DataFrame(papers))
        st.download_button("Download source metadata", pd.DataFrame(papers).to_csv(index=False),
                           "crossref_metadata.csv", "text/csv")
        for paper in papers:
            if paper["title"]:
                st.write(paper["title"], paper["url"])
        st.info(f"Hypothesis-generation prompt for {st.session_state.get('paper_query', 'this topic')}: How might findings differ across populations or experimental conditions? Check existing reviews before claiming a gap.")
