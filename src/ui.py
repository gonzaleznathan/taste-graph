"""Pieces shared by the four views."""

import json
from pathlib import Path

import numpy as np
import streamlit as st

from src import config, evaluate, recommend, small
from src.recommend import METHODS

EXAMPLES = {
    "Family animation": [1, 4886, 6377],          # Toy Story, Monsters, Inc., Finding Nemo
    "Mind-bending sci-fi": [2571, 79132, 541],    # The Matrix, Inception, Blade Runner
    "Classic noir": [1252, 913, 3435],            # Chinatown, The Maltese Falcon, Double Indemnity
}
SCORE_HELP = {
    "popularity": "Number of people who liked it. The decimals are its mean rating, used only to break ties.",
    "collaborative": "Average shared-fan similarity to your films.",
    "semantic": "Similarity between its description and the average of your films (at most 1).",
    "ease": "Average EASE weight from your films. Higher means a stronger link.",
    "graph": "Standard deviations above the average unseen film, blended across sources.",
    "calibrated": "The Graph hybrid score. The order also reflects how well each pick matches your genre mix.",
}


@st.cache_resource(show_spinner="Loading the film graph…")
def load_model(folder: str, stamp: float):
    return (small if Path(folder) == config.DEMO else recommend).restore(Path(folder))


def saved_model() -> tuple[str, float] | None:
    """The full model if it has been built here, otherwise the compact one."""
    for folder in (config.ARTIFACTS / "live", config.DEMO):
        if (folder / "model.json").exists():
            return str(folder), (folder / "model.json").stat().st_mtime
    return None


def model():
    """The fitted model, or a clear stop when it has not been built."""
    saved = saved_model()
    if not saved:
        st.error("The film graph has not been built yet. Run these two commands, then reload this page.")
        st.code("python scripts/download_data.py\npython scripts/build_artifacts.py", language="bash")
        st.stop()
    return load_model(*saved)[0]


def notices() -> None:
    """Say so when the graph is out of date or uses the fallback. Called once per page."""
    fitted, meta = load_model(*saved_model())
    now, then = config.load(), meta["config"]
    if any(now[k] != then[k] for k in ("collaborative", "ease", "graph", "hybrid", "calibration")):
        st.warning("Settings have changed since the graph was built. Run `python scripts/build_artifacts.py` to update it.")
    if "picks_in_common" in meta:
        st.caption(f"This version covers the {meta['films']:,} most-liked films. In a check, {meta['picks_in_common']['graph']:.0%} of its "
                   f"Graph hybrid picks matched the full model of {meta['films_full']:,}.")
    if "TF-IDF" in fitted.features.embedder:
        st.info("Using TF-IDF descriptions, the offline fallback. Results differ from the MiniLM model in the benchmark.")


@st.cache_data
def load_results(stamp: float) -> dict:
    return json.loads((config.REPORTS / "metrics.json").read_text())


def results() -> dict | None:
    path = config.REPORTS / "metrics.json"
    return load_results(path.stat().st_mtime) if path.exists() else None


@st.cache_data
def film_labels(folder: str, stamp: float) -> dict[int, str]:
    """movieId to 'Title (year)', most-liked first so that search shows familiar films on top."""
    films = load_model(folder, stamp)[0].features.movies.sort_values(["likes", "movieId"], ascending=[False, True])
    years = films["year"].astype(object).where(films["year"].notna(), None)
    return {int(i): f"{t} ({y})" if y else t for i, t, y in zip(films["movieId"], films["title"], years, strict=True)}


def titles() -> dict[int, str]:
    return film_labels(*saved_model())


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
                       help="Never recommended. Films with similar descriptions move down in the Semantic and both Graph hybrid lists.")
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


def neighbors(fitted, links, row: int, n: int = 5) -> list[tuple[int, float]]:
    """The strongest links of one film, as (movieId, weight)."""
    start, end = links.indptr[row], links.indptr[row + 1]
    others, weights = links.indices[start:end], links.data[start:end]
    return [(int(fitted.ids[others[i]]), float(weights[i])) for i in np.lexsort((others, -weights))[:n]]


def list_stats(fitted, rows: np.ndarray, seeds: np.ndarray) -> dict[str, float]:
    novelty = evaluate.surprise(fitted.features.movies["likes"].to_numpy())
    place, smoothing = evaluate.popularity_rank_share(fitted.features), fitted.cfg["calibration"]["smoothing"]
    mix = recommend.genre_mix(fitted, [seeds])[0]
    return {
        "Novelty (bits)": float(novelty[rows].mean()),
        "Diversity": float(evaluate.diversity(rows[None, :], fitted.features.embeddings)[0]),
        "Genre gap": float(recommend.genre_gap(mix, fitted.genres[rows].mean(axis=0), smoothing)),
        "From the most-liked 5%": float((place[rows] < 0.05).mean()),
    }


STAT_HELP = {
    "Novelty (bits)": "Higher means fewer people have liked these films.",
    "Diversity": "Average difference between descriptions in the list. 0 means identical.",
    "Genre gap": "Distance between the genre mix of your films and of this list. 0 is a perfect match.",
    "From the most-liked 5%": "How much of this list comes from the best-known films.",
}
