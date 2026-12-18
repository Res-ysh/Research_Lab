"""Interactive 3D publication network."""
import re
import plotly.graph_objects as go
from ril.literature import web_positions, citation_edges


def web_figure(records, show_links=True):
    positions = web_positions(records)
    lookup = {r["doi"].lower(): i for i, r in enumerate(records) if r["doi"]}
    edges = {(lookup[a], lookup[b]) for a, b in citation_edges(records) if a in lookup and b in lookup}
    if show_links:
        previous = {}
        for i, record in enumerate(records):
            words = set(re.findall(r"[a-z]{5,}", record["title"].lower()))
            for word in sorted(words)[:6]:
                if word in previous:
                    edges.add((previous[word], i))
                previous[word] = i
    fig = go.Figure()
    if show_links:
        x, y, z = [], [], []
        for a, b in sorted(edges)[:4000]:
            for axis, out in enumerate((x,y,z)):
                out.extend([positions[a][axis], positions[b][axis], None])
        fig.add_trace(go.Scatter3d(x=x, y=y, z=z, mode="lines",
            line={"width": 2, "color": "rgba(110,150,180,0.3)"}, hoverinfo="skip"))
    if positions:
        fig.add_trace(go.Scatter3d(x=[p[0] for p in positions], y=[p[1] for p in positions],
            z=[p[2] for p in positions], mode="markers", text=[r["title"] for r in records],
            hoverinfo="text", marker={"size": 4, "color": [r["year"] or 0 for r in records],
                                     "colorscale": "Viridis", "showscale": True, "colorbar": {"title": "Year"}}))
    fig.update_layout(height=650, showlegend=False, margin={"l":0,"r":0,"t":10,"b":0},
        scene={"xaxis":{"visible":False},"yaxis":{"visible":False},"zaxis":{"visible":False}},
        uirevision="publication-web")
    return fig
