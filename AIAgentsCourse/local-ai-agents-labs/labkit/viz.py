"""Visual helpers shared by the notebooks."""
from __future__ import annotations

import html

import pandas as pd

PALETTE = ["#4C78A8", "#F58518", "#54A24B", "#E45756", "#72B7B2", "#EECA3B", "#B279A2", "#FF9DA6", "#9D755D", "#BAB0AC"]


def token_boxes(tokens: list[str], ids: list[int] | None = None, title: str = "") -> str:
    """HTML: each token as a coloured box (spaces shown as ·, newlines as ↵)."""
    parts = []
    for i, t in enumerate(tokens):
        shown = html.escape(t.replace(" ", "·").replace("\n", "↵").replace("Ġ", "·").replace("Ċ", "↵"))
        tip = f" title='id {ids[i]}'" if ids else ""
        parts.append(f"<span{tip} style='background:{PALETTE[i % len(PALETTE)]}33;border:1px solid {PALETTE[i % len(PALETTE)]};"
                     f"border-radius:3px;padding:1px 2px;margin:1px;display:inline-block;font-family:monospace;font-size:12px'>{shown}</span>")
    head = f"<div style='font-weight:600;margin:4px 0'>{html.escape(title)} — {len(tokens)} tokens</div>" if title else ""
    return head + "<div style='line-height:2'>" + "".join(parts) + "</div>"


def show_html(s: str):
    from IPython.display import HTML, display
    display(HTML(s))


def md(s: str):
    from IPython.display import Markdown, display
    display(Markdown(s))


def trace_gantt(trace, title="Agent trace"):
    """Timeline of LLM calls and tool calls from a labkit Trace (or a list of traces)."""
    import plotly.express as px
    df = trace.df() if hasattr(trace, "df") else pd.concat([t.df().assign(run=i) for i, t in enumerate(trace)])
    if df.empty:
        return None
    df = df.copy()
    df["label"] = df["kind"] + ": " + df["name"]
    base = pd.Timestamp("2026-01-01")
    df["Start"] = base + pd.to_timedelta(df["start"], unit="s")
    df["Finish"] = base + pd.to_timedelta(df["end"].clip(lower=df["start"] + 0.05), unit="s")
    fig = px.timeline(df, x_start="Start", x_end="Finish", y="label", color="kind", title=title,
                      hover_data=[c for c in ("args", "prompt_tokens", "completion_tokens") if c in df])
    fig.update_yaxes(autorange="reversed", title="")
    fig.update_xaxes(tickformat="%M:%S", title="elapsed (mm:ss)")
    fig.update_layout(height=max(250, 22 * len(df) + 120))
    return fig


def graph_figure(G, highlight: dict | None = None, title="", layout="spring", seed=7, node_size=14):
    """Plotly figure of a networkx graph. highlight: node -> colour."""
    import networkx as nx
    import plotly.graph_objects as go
    pos = (nx.spring_layout(G, seed=seed, k=0.6) if layout == "spring" else nx.kamada_kawai_layout(G))
    ex, ey = [], []
    for a, b in G.edges():
        ex += [pos[a][0], pos[b][0], None]
        ey += [pos[a][1], pos[b][1], None]
    highlight = highlight or {}
    nodes = list(G.nodes())
    fig = go.Figure([
        go.Scatter(x=ex, y=ey, mode="lines", line=dict(width=0.7, color="#bbb"), hoverinfo="none"),
        go.Scatter(x=[pos[n][0] for n in nodes], y=[pos[n][1] for n in nodes], mode="markers+text", text=nodes,
                   textposition="top center", textfont=dict(size=9),
                   marker=dict(size=node_size, color=[highlight.get(n, "#9ecae1") for n in nodes], line=dict(width=1, color="#333")),
                   hovertext=[f"{n}<br>{G.nodes[n].get('type', '')}" for n in nodes], hoverinfo="text")])
    fig.update_layout(title=title, showlegend=False, height=650, xaxis=dict(visible=False), yaxis=dict(visible=False), margin=dict(l=10, r=10, t=40, b=10))
    return fig


def scorecard_bars(df: pd.DataFrame, metrics: list[str], title="Scorecard comparison"):
    import plotly.express as px
    long = df.reset_index().melt(id_vars=df.index.name or "index", value_vars=metrics, var_name="metric", value_name="value")
    return px.bar(long, x="metric", y="value", color=df.index.name or "index", barmode="group", title=title, text_auto=".2f")


def confusion(df: pd.DataFrame, truth="truth", pred="pred", title="Confusion matrix"):
    import plotly.express as px
    ct = pd.crosstab(df[truth], df[pred])
    return px.imshow(ct, text_auto=True, color_continuous_scale="Blues", title=title, labels=dict(x="predicted", y="truth"))
