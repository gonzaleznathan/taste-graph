import streamlit as st

from src import recommend, ui
from src.recommend import METHODS

st.title("Find films from the ones you like")
liked, disliked = ui.picks()
model, method = ui.model(), st.session_state["method"]
result, movies = ui.recommendations(method, liked, disliked), model.features.movies

st.markdown(f"**{METHODS[method]}**, ten films from {len(model.ids):,}. Change the method in the sidebar to see the list change.")
if result.fallback:
    st.info(result.fallback)
for column, (name, value) in zip(st.columns(3), ui.list_stats(model, result.rows).items(), strict=True):
    column.metric(name, f"{value:.0%}" if "%" in name else f"{value:.2f}", help={
        "Novelty (bits)": "Higher means fewer people have liked these films.",
        "Diversity": "Average difference between descriptions in the list. 0 means identical.",
    }.get(name, "How much of this list comes from the best-known films."))

seeds = model.features.rows([m for m in liked if m not in disliked])
for place, (row, score) in enumerate(zip(result.rows, result.scores, strict=True), start=1):
    film = movies.iloc[row]
    with st.container(border=True):
        number, body, points = st.columns([0.6, 9.4, 2.2], vertical_alignment="center")
        number.markdown(f"**{place}**")
        body.markdown(f"**{ui.titles()[int(film['movieId'])]}**  \n{', '.join(film['genres']) or 'No genres listed'}")
        body.caption(recommend.explain(model, method, int(row), seeds))
        shown = f"{score:.4f}" if method == "graph" else f"{score:.3f}"
        points.markdown(f"Score **{shown}**", help=ui.SCORE_HELP[method])
st.caption("Reasons describe how the model ranked a film. They are not a claim about why you like something.")
