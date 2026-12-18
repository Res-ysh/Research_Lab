"""Interactive research workflow visualization."""
import plotly.graph_objects as go

STAGES = [
    ("Literature", "Find real publications in the Research Gap Mapper.", (0, 0, 0), "Research Gap Mapper"),
    ("Question", "Choose a provisional question and review the sources.", (1, 1, 1), "Research Gap Mapper"),
    ("Hypothesis", "Define an outcome and two independent groups to compare.", (2, 0, 2), "Discovery Explorer"),
    ("Dataset", "Upload a UTF-8 CSV to explore your observations.", (3, 1, 3), "Discovery Explorer"),
    ("Analysis", "Explore correlations, outliers, tests and clusters.", (4, 0, 4), "Discovery Explorer"),
    ("Report", "Download the current analysis as Markdown.", (5, 1, 5), "Discovery Explorer"),
    ("Training", "Train online k-means on a larger local CSV.", (4, 2, 2), "Model Training"),
]


def workflow_figure(selected):
    points = [s[2] for s in STAGES]
    x, y, z = [], [], []
    for a, b in [(0,1),(1,2),(2,3),(3,4),(4,5),(3,6),(6,5)]:
        for axis, out in enumerate((x,y,z)):
            out.extend([points[a][axis], points[b][axis], None])
    fig = go.Figure(go.Scatter3d(x=x, y=y, z=z, mode="lines",
                                line={"width": 5, "color": "#829ab1"}, hoverinfo="skip"))
    fig.add_trace(go.Scatter3d(x=[p[0] for p in points], y=[p[1] for p in points],
        z=[p[2] for p in points], mode="markers+text", text=[s[0] for s in STAGES],
        textposition="top center", hovertext=[s[1] for s in STAGES], hoverinfo="text",
        marker={"size": [16 if i == selected else 10 for i in range(len(STAGES))],
                "color": ["#ffb000" if i == selected else "#168aad" for i in range(len(STAGES))]}))
    fig.update_layout(height=540, showlegend=False, margin={"l":0,"r":0,"t":10,"b":0},
        scene={"xaxis":{"visible":False},"yaxis":{"visible":False},"zaxis":{"visible":False},
               "camera":{"eye":{"x":1.5,"y":1.7,"z":1.1}}}, uirevision="workflow")
    return fig
