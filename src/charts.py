"""Plotly figures. The graph hybrid is always blue and the baselines gray, each named on the chart."""

import networkx as nx
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.recommend import METHODS, Model

INK, MUTED, GRID, GRAY, BLUE = "#191919", "#666666", "#e6e6e6", "#8b9099", "#257de0"
GROUP_COLORS = ["#257de0", "#f47230", "#00b894"]   # at most three hues stay distinct when any two can touch
OTHER = "#b4b8bf"
RAMP = ["#0e3d7e", "#1b64be", "#338ced", "#84b9f3", "#d3d6db"]


def color(method: str) -> str:
    return BLUE if method == "graph" else GRAY


def style(figure: go.Figure, height: int) -> go.Figure:
    figure.update_layout(
        height=height, margin=dict(l=10, r=10, t=36, b=10), plot_bgcolor="#ffffff", paper_bgcolor="#ffffff",
        font=dict(color=INK, size=13), hoverlabel=dict(bgcolor="#ffffff", font_color=INK), dragmode=False,
    )
    figure.update_xaxes(gridcolor=GRID, zeroline=False, tickfont_color=MUTED, title_font_color=MUTED)
    figure.update_yaxes(gridcolor=GRID, zeroline=False, tickfont_color=MUTED, title_font_color=MUTED)
    return figure


def intervals(methods: dict, metrics: dict[str, str]) -> go.Figure:
    """One panel per metric, each with its own axis from zero: a dot for the mean and a line for the 95% interval."""
    names = list(methods)[::-1]
    figure = make_subplots(1, len(metrics), shared_yaxes=True, subplot_titles=list(metrics.values()), horizontal_spacing=0.05)
    for column, metric in enumerate(metrics, start=1):
        for name in names:
            m = methods[name][metric]
            figure.add_trace(go.Scatter(
                x=[m["mean"]], y=[METHODS[name]], mode="markers", marker=dict(size=11, color=color(name)), showlegend=False, cliponaxis=False,
                error_x=dict(type="data", symmetric=False, array=[m["high"] - m["mean"]], arrayminus=[m["mean"] - m["low"]],
                             color=color(name), thickness=2, width=0),
                hovertemplate=f"{METHODS[name]}<br>{m['mean']:.3f} (95% interval {m['low']:.3f} to {m['high']:.3f})<extra></extra>",
            ), 1, column)
    figure.update_xaxes(rangemode="tozero", nticks=5)
    figure.update_yaxes(showgrid=False, tickfont=dict(color=INK, size=13))
    figure.update_annotations(font=dict(size=13, color=INK))
    return style(figure, 230)


def tradeoff(methods: dict) -> go.Figure:
    """Names sit past the ends of the interval lines, alternating above and below so neighbors don't collide."""
    figure = go.Figure()
    for place, (name, m) in enumerate(sorted(methods.items(), key=lambda pair: pair[1]["coverage"])):
        low, mean, high = (m["ndcg"][k] for k in ("low", "mean", "high"))
        figure.add_trace(go.Scatter(
            x=[m["coverage"]], y=[mean], mode="markers", marker=dict(size=13, color=color(name)), showlegend=False, cliponaxis=False,
            error_y=dict(type="data", symmetric=False, array=[high - mean], arrayminus=[mean - low],
                         color=color(name), thickness=1.5, width=0),
            hovertemplate=f"{METHODS[name]}<br>NDCG@10 {mean:.3f}<br>Coverage {m['coverage']:.1%}<extra></extra>",
        ))
        above = place % 2 == 0
        figure.add_annotation(x=m["coverage"], y=high if above else low, yshift=10 if above else -10, text=METHODS[name],
                              showarrow=False, font=dict(color=INK, size=13))
    widest = max(m["coverage"] for m in methods.values())
    figure.update_xaxes(title="Catalog coverage", tickformat=".1%", range=[0, widest * 1.2])
    figure.update_yaxes(title="NDCG@10", range=[0, max(m["ndcg"]["high"] for m in methods.values()) * 1.15])
    return style(figure, 360)


def exposure(methods: dict) -> go.Figure:
    names, figure = list(methods)[::-1], go.Figure()
    for shade, bucket in zip(RAMP, next(iter(methods.values()))["exposure"], strict=True):
        values = [methods[n]["exposure"][bucket] for n in names]
        figure.add_trace(go.Bar(
            y=[METHODS[n] for n in names], x=values, name=bucket, orientation="h", width=0.55,
            marker=dict(color=shade, line=dict(color="#ffffff", width=2)),
            text=[f"{v:.0%}" if v >= 0.07 else "" for v in values], textposition="inside", insidetextanchor="middle", textangle=0,
            textfont=dict(color="#ffffff" if shade in RAMP[:3] else INK),
            hovertemplate="%{y}<br>" + bucket + ": %{x:.1%}<extra></extra>",
        ))
    figure.update_layout(barmode="stack", legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0, traceorder="normal"))
    figure.update_xaxes(tickformat=".0%", range=[0, 1], title="Share of recommendations, by how liked the film is")
    figure.update_yaxes(showgrid=False, tickfont=dict(color=INK, size=13))
    return style(figure, 360).update_layout(margin_t=90)


def policy(summary: dict) -> go.Figure:
    """Relevance and tail share against the number of editorial slots. Two panels, never two axes on one."""
    counts = list(summary)
    figure = make_subplots(1, 2, subplot_titles=["Relevance (NDCG@10)", "Share of slots outside the most-liked 20%"],
                           horizontal_spacing=0.1)
    for column, metric in enumerate(("ndcg", "tail_share"), start=1):
        m = [summary[c][metric] for c in counts]
        figure.add_trace(go.Scatter(
            x=counts, y=[v["mean"] for v in m], mode="lines+markers", line=dict(color=BLUE, width=2), marker_size=9,
            error_y=dict(type="data", symmetric=False, array=[v["high"] - v["mean"] for v in m],
                         arrayminus=[v["mean"] - v["low"] for v in m], color=BLUE, thickness=1.5, width=0),
            showlegend=False, cliponaxis=False, hovertemplate="%{x} editorial slots<br>%{y:.3f}<extra></extra>"), 1, column)
    figure.update_xaxes(title="Editorial slots out of ten", type="category")
    figure.update_yaxes(rangemode="tozero")
    figure.update_yaxes(tickformat=".0%", col=2)
    figure.update_annotations(font=dict(size=13, color=INK))
    return style(figure, 300)


# The network view

def subgraph(model: Model, seeds: np.ndarray, recs: np.ndarray, rank: np.ndarray, size: int, links: int = 3) -> nx.Graph:
    """Seeds, recommendations, then the films PageRank visits most. Each film keeps its strongest few links."""
    core = list(dict.fromkeys([*seeds.tolist(), *recs.tolist()]))
    order = np.lexsort((model.ids, -rank))
    extra = [int(r) for r in order if r not in set(core) and rank[r] > 0][: max(0, size - len(core))]
    nodes = np.array(core + extra)
    inside = model.graph[nodes][:, nodes].toarray()
    special = set(core)
    network = nx.Graph()
    network.add_nodes_from(nodes.tolist())
    for i, weights in enumerate(inside):
        for j in np.lexsort((nodes, -weights))[:links]:
            if weights[j] > 0:
                network.add_edge(int(nodes[i]), int(nodes[j]), weight=float(weights[j]))
        for j in np.flatnonzero(weights):   # always show direct links between your films and the list
            if {int(nodes[i]), int(nodes[j])} <= special:
                network.add_edge(int(nodes[i]), int(nodes[j]), weight=float(weights[j]))
    return network


def network(model: Model, graph: nx.Graph, seeds: np.ndarray, recs: np.ndarray, seed: int) -> go.Figure:
    movies, community = model.features.movies, model.community
    spots = nx.spring_layout(graph, seed=seed, weight="weight", k=2.2 / np.sqrt(max(len(graph), 1)), iterations=200)
    figure = go.Figure()
    heavy = np.quantile([w for *_, w in graph.edges(data="weight")] or [0], [0.33, 0.67])
    for low, high, width in ((-1, heavy[0], 0.8), (heavy[0], heavy[1], 1.6), (heavy[1], 2, 2.8)):
        xs, ys = [], []
        for a, b, w in graph.edges(data="weight"):
            if low < w <= high:
                xs += [spots[a][0], spots[b][0], None]
                ys += [spots[a][1], spots[b][1], None]
        figure.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color="#cfd3d9", width=width), hoverinfo="skip", showlegend=False))

    present = np.bincount(community[list(graph)], minlength=len(model.community_names))
    leading = [int(g) for g in np.argsort(-present, kind="stable")[:3] if present[g]]
    buckets = [(model.community_names[g], GROUP_COLORS[i], [n for n in graph if community[n] == g]) for i, g in enumerate(leading)]
    buckets.append(("Other groups", OTHER, [n for n in graph if community[n] not in leading]))
    chosen, listed = set(seeds.tolist()), {int(r): i + 1 for i, r in enumerate(recs)}
    for name, shade, nodes in buckets:
        if not nodes:
            continue
        hover = []
        for n in nodes:
            film = movies.iloc[n]
            role = "You like this" if n in chosen else f"Recommendation {listed[n]}" if n in listed else "Nearby film"
            hover.append(f"<b>{film['title']}</b><br>{role}<br>{', '.join(film['genres']) or 'No genres listed'}"
                         f"<br>Group: {model.community_names[community[n]]}")
        figure.add_trace(go.Scatter(
            x=[spots[n][0] for n in nodes], y=[spots[n][1] for n in nodes], mode="markers", showlegend=False, customdata=[[int(n)] for n in nodes], hovertext=hover, hovertemplate="%{hovertext}<extra></extra>",
            marker=dict(color=shade, size=[24 if n in chosen else 18 if n in listed else 9 for n in nodes],
                        symbol=["diamond" if n in chosen else "circle" for n in nodes],
                        line=dict(color=[INK if n in chosen else "#ffffff" for n in nodes], width=2), opacity=1),
        ))
        figure.add_trace(go.Scatter(x=[None], y=[None], mode="markers", name=name, marker=dict(color=shade, size=11)))
    place_labels(figure, spots, {n: short(movies["title"].iloc[n]) for n in graph if n in chosen or n in listed})
    figure.update_layout(legend=dict(orientation="h", y=1.06, x=0, itemclick=False, itemdoubleclick=False, itemsizing="constant"),
                         clickmode="event+select")
    # Plotly ignores clicks when dragging is off, so dragging stays on and the axes are fixed instead.
    figure = style(figure, 620).update_layout(dragmode="pan")
    figure.update_xaxes(visible=False, fixedrange=True)
    figure.update_yaxes(visible=False, fixedrange=True)
    return figure


def place_labels(figure: go.Figure, spots: dict, names: dict[int, str], width: int = 600, height: int = 540) -> None:
    """Put each label beside its film, trying below, above, right and left until it covers nothing already placed."""
    points = np.array(list(spots.values()))
    low, span = points.min(axis=0), np.maximum(np.ptp(points, axis=0), 1e-9)
    pixel = {n: (np.asarray(p) - low) / span * [width, height] for n, p in spots.items()}
    taken = [(*(pixel[n] - 11), *(pixel[n] + 11)) for n in names]
    for n in sorted(names, key=lambda n: (-pixel[n][1], n)):
        half, options = len(names[n]) * 3.2, []
        for dx, dy in ((0, -21), (0, 21), (half + 15, 0), (-half - 15, 0), (0, -35), (0, 35)):
            x, y = pixel[n] + [dx, dy]
            box = (x - half, y - 8, x + half, y + 8)
            overlap = sum(max(0, min(box[2], t[2]) - max(box[0], t[0])) * max(0, min(box[3], t[3]) - max(box[1], t[1])) for t in taken)
            outside = max(0, -box[0]) + max(0, box[2] - width)
            options.append((overlap + 20 * outside, len(options), dx, dy, box))
        _, _, dx, dy, box = min(options)
        taken.append(box)
        figure.add_annotation(x=spots[n][0], y=spots[n][1], text=names[n], showarrow=False, xshift=dx, yshift=dy,
                              font=dict(size=11, color=INK), bgcolor="rgba(255,255,255,0.75)", borderpad=1)


def short(title: str, limit: int = 26) -> str:
    title = title.split(" (")[0]
    return title if len(title) <= limit else title[: limit - 1].rstrip() + "…"
