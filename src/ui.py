"""Pieces shared by the four views."""

import json

import numpy as np
import streamlit as st

from src import config, evaluate, recommend
from src.recommend import METHODS

EXAMPLES = {
    "Family animation": [1, 4886, 6377],          # Toy Story, Monsters, Inc., Finding Nemo
    "Mind-bending sci-fi": [2571, 79132, 541],    # The Matrix, Inception, Blade Runner
    "Classic noir": [1252, 913, 3435],            # Chinatown, The Maltese Falcon, Double Indemnity
}
SCORE_HELP = {
    "popularity": "Number of people who liked it. The decimals are its mean rating, used only to break ties.",
    "collaborative": "Average similarity to your films, from who liked what (0 to 1).",
    "semantic": "Similarity between its description and the average of your films (at most 1).",
    "graph": "Weighted percentile among all unseen films (at most 1).",
}


@st.cache_resource(show_spinner="Loading the film graph…")
def load_model(stamp: float):
    return recommend.restore(config.ARTIFACTS / "live")


def model():
    """The fitted model, or a clear stop when it has not been built."""
    saved = config.ARTIFACTS / "live" / "model.json"
    if not saved.exists():
        st.error("The film graph has not been built yet. Run these two commands, then reload this page.")
        st.code("python scripts/download_data.py\npython scripts/build_artifacts.py", language="bash")
        st.stop()
    return load_model(saved.stat().st_mtime)[0]


def notices() -> None:
    """Say so when the graph is out of date or uses the fallback. Called once per page."""
    fitted, meta = load_model((config.ARTIFACTS / "live" / "model.json").stat().st_mtime)
    now, then = config.load(), meta["config"]
    if any(now[k] != then[k] for k in ("collaborative", "graph", "hybrid")):
        st.warning("Settings have changed since the graph was built. Run `python scripts/build_artifacts.py` to update it.")
    if "TF-IDF" in fitted.features.embedder:
        st.info("Using TF-IDF descriptions, the offline fallback. Results differ from the MiniLM model in the benchmark.")


@st.cache_data
def load_results(stamp: float) -> dict:
    return json.loads((config.REPORTS / "metrics.json").read_text())


def results() -> dict | None:
    path = config.REPORTS / "metrics.json"
    return load_results(path.stat().st_mtime) if path.exists() else None


@st.cache_data
def film_labels(stamp: float) -> dict[int, str]:
    """movieId to 'Title (year)', most-liked first so that search shows familiar films on top."""
    films = load_model(stamp)[0].features.movies.sort_values(["likes", "movieId"], ascending=[False, True])
    years = films["year"].astype(object).where(films["year"].notna(), None)
    return {int(i): f"{t} ({y})" if y else t for i, t, y in zip(films["movieId"], films["title"], years, strict=True)}


def titles() -> dict[int, str]:
    return film_labels((config.ARTIFACTS / "live" / "model.json").stat().st_mtime)


def use_example(films: list[int]) -> None:
    st.session_state["liked"], st.session_state["disliked"] = list(films), []


def sidebar(picker: bool) -> None:
    """Film pickers. Research Lab hides them, so choices are copied to `kept` and written back when they return.

    Writing them back in the same run is what makes the browser show them again.
    """
    kept = st.session_state.setdefault("kept", {})
    keys = ("liked", "disliked", "method")
    with st.sidebar:
        st.markdown("### TasteGraph")
        if not picker:
            for key in keys:
                if key in st.session_state:
                    kept[key] = st.session_state.pop(key)
            st.caption("Results on this page come from a saved benchmark run, not from the films you picked.")
            return
        model()
        notices()
        for key in keys:
            if key not in st.session_state:
                st.session_state[key] = kept.get(key, "graph" if key == "method" else [])
        names = titles()
        st.multiselect("Films you like", list(names), format_func=names.get, key="liked",
                       placeholder="Search by title", help="Pick three or more.")
        st.multiselect("Films you dislike (optional)", list(names), format_func=names.get, key="disliked",
                       placeholder="Search by title",
                       help="Never recommended. Films with similar descriptions move down in the Semantic and Graph hybrid lists.")
        st.radio("Method", list(METHODS), format_func=METHODS.get, key="method")
        for key in keys:
            kept[key] = st.session_state[key]


def picks() -> tuple[list[int], list[int]]:
    """The visitor's films, or a prompt and a stop when there are too few."""
    need = config.load()["live"]["min_seeds"]
    disliked = st.session_state.get("disliked", [])
    liked = [m for m in st.session_state.get("liked", []) if m not in disliked]
    if len(liked) < need:
        left = need - len(liked)
        st.info(f"Pick {left} more film{'s' if left > 1 else ''} you like in the sidebar, or start from an example.")
        for column, (name, films) in zip(st.columns(len(EXAMPLES)), EXAMPLES.items(), strict=True):
            column.button(name, on_click=use_example, args=(films,), width="stretch", key=f"example {name}")
            column.caption(", ".join(titles()[f].rsplit(" (", 1)[0] for f in films))
        st.stop()
    return liked, disliked


def recommendations(method: str, liked: list[int], disliked: list[int], n: int = 10):
    return recommend.recommend(model(), method, liked, disliked, n=n, dislike_penalty=config.load()["live"]["dislike_penalty"])


def list_stats(fitted, rows: np.ndarray) -> dict[str, float]:
    novelty = evaluate.surprise(fitted.features.movies["likes"].to_numpy())
    place = evaluate.popularity_rank_share(fitted.features)
    return {
        "Novelty (bits)": float(novelty[rows].mean()),
        "Diversity": evaluate.diversity(rows, fitted.features.embeddings),
        "From the most-liked 5%": float((place[rows] < 0.05).mean()),
    }
