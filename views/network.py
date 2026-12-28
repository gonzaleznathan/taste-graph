import numpy as np
import streamlit as st

from src import charts, config, recommend, ui
from src import graph as gr
from src.recommend import METHODS

st.title("Taste network")
liked, disliked = ui.picks()
model, method, cfg = ui.model(), st.session_state["method"], config.load()
movies, names = model.features.movies, ui.titles()
seeds = model.features.rows(liked)
recs = ui.recommendations(method, liked, disliked).rows
st.markdown(f"Diamonds are films you like. Large circles are the ten **{METHODS[method]}** picks. Small circles are films in between. "
            "Lines join films with similar titles, genres and tags, not people.")

fewest = min(len(seeds) + len(recs), 60)
size = st.slider("Films shown", 20, 60, 40, step=5, help="Your films and the ten picks are always shown.")
rank = gr.pagerank(model.graph, recommend.seed_matrix([seeds], len(model.ids)), model.damping)[0]
network = charts.subgraph(model, seeds[:50], recs, rank, max(size, fewest))
picture, panel = st.columns([3, 1.25])
with picture:
    figure = charts.network(model, network, seeds, recs, cfg["seed"])
    event = st.plotly_chart(figure, on_select="rerun", selection_mode="points", key=f"network {method} {size}",
                            config={"displayModeBar": False})
    st.caption("Only the strongest few links per film are drawn. Color shows the three largest groups in view; hover for the rest.")

with panel:
    points = [p for p in event.selection.points if p.get("customdata")]
    order = [*recs.tolist(), *seeds.tolist(), *[n for n in network if n not in set(recs) | set(seeds)]]
    clicked = points[0]["customdata"][0] if points else order[0]
    row = st.selectbox("Film details", order, index=order.index(clicked) if clicked in order else 0,
                       format_func=lambda r: names[int(movies["movieId"].iloc[r])], help="Or click a film in the picture.",
                       key=f"details {clicked}")
    film = movies.iloc[row]
    st.markdown(f"**Genres:** {', '.join(film['genres']) or 'none listed'}")
    st.markdown(f"**Tags:** {', '.join(recommend.visible_tags(film['tags'])) or 'none'}")
    st.markdown(f"**Group:** {model.community_names[model.community[row]]}")
    st.markdown(f"**Liked by:** {film['likes']} people. Mean rating {film['mean_rating']:.1f} of 5.")
    if row not in set(seeds):
        st.caption(recommend.explain(model, "graph", int(row), seeds))
    start, end = model.graph.indptr[row], model.graph.indptr[row + 1]
    others, weights = model.graph.indices[start:end], model.graph.data[start:end]
    if len(others) == 0:
        st.info("This film has no links. No other description was similar enough, so the graph can't reach it.")
    else:
        best = np.lexsort((others, -weights))[:8]
        st.markdown(f"**Closest of {len(others)} linked films**")
        st.markdown("\n".join(f"- {names[int(model.ids[others[i]])]}: {weights[i]:.2f}" for i in best))
        st.caption("Similarity of descriptions, at most 1.")
