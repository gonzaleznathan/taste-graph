"""Four ways to rank the same unseen films from the same liked films."""

import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import scipy.sparse as sp

from src import features as feat
from src import graph as gr
from src.features import Features

METHODS = {
    "popularity": "Popularity",
    "collaborative": "Collaborative",
    "semantic": "Semantic",
    "graph": "Graph hybrid",
}
SOURCES = ("ppr", "collaborative", "semantic")


@dataclass
class Model:
    features: Features
    similarity: sp.csr_matrix   # collaborative film-to-film similarity
    graph: sp.csr_matrix
    community: np.ndarray
    community_names: list[str]
    damping: float
    weights: dict

    @property
    def ids(self) -> np.ndarray:
        return self.features.ids


@dataclass
class Ranking:
    method: str
    rows: np.ndarray            # catalog rows, best first
    scores: np.ndarray
    fallback: str | None = None # set when the method could not use its own signal


def collaborative_similarity(features: Features, shrinkage: float, min_support: int) -> sp.csr_matrix:
    """Cosine over who liked what, pulled toward zero when few people liked both."""
    together = features.colikes.tocoo()
    keep = together.data >= min_support
    a, b, n = together.row[keep], together.col[keep], together.data[keep].astype(np.float64)
    likes = features.movies["likes"].to_numpy(dtype=np.float64)
    value = n / np.sqrt(likes[a] * likes[b]) * n / (n + shrinkage)
    return sp.csr_matrix((value, (a, b)), shape=together.shape)


def fit(features: Features, cfg: dict) -> Model:
    g, c = cfg["graph"], cfg["collaborative"]
    index, weight = gr.nearest(features.embeddings, g["neighbors"])
    graph = gr.build(index, weight, g["neighbors"], g["min_similarity"])
    community = gr.communities(graph, g["louvain_resolution"], cfg["seed"])
    similarity = collaborative_similarity(features, c["shrinkage"], c["min_support"])
    names = gr.community_names(features.movies, community)
    return Model(features, similarity, graph, community, names, g["damping"], cfg["hybrid"]["weights"])


def seed_matrix(seeds: list[np.ndarray], n: int) -> np.ndarray:
    """One row per person, spread evenly over their liked films. No likes gives a row of zeros."""
    out = np.zeros((len(seeds), n))
    for i, rows in enumerate(seeds):
        if len(rows):
            out[i, rows] = 1 / len(rows)
    return out


def popularity(features: Features) -> np.ndarray:
    """Like counts, with mean rating as a fraction that can only break ties."""
    return np.round(features.movies["likes"].to_numpy() + features.movies["mean_rating"].fillna(0).to_numpy() / 10, 6)


def signals(model: Model, seeds: list[np.ndarray]) -> dict[str, np.ndarray]:
    """Raw scores, one row per person and one column per film. Rounded so that ties really are ties."""
    start = seed_matrix(seeds, len(model.ids))
    vectors = model.features.embeddings.astype(np.float64)
    taste = feat.unit(start @ vectors).astype(np.float64)
    return {
        "ppr": np.round(gr.pagerank(model.graph, start, model.damping), 12),
        "collaborative": np.round((model.similarity.T @ start.T).T, 8),
        "semantic": np.round(taste @ vectors.T, 6),
    }


def percentile(values: np.ndarray) -> np.ndarray:
    """Share of the other candidates scoring strictly lower. All-equal values give all zeros."""
    if len(values) < 2:
        return np.zeros(len(values))
    return np.searchsorted(np.sort(values), values, side="left") / (len(values) - 1)


def standardize(values: np.ndarray) -> np.ndarray | None:
    """Percentiles, or None when a source says nothing (every film scores the same)."""
    return percentile(values) if values.max(initial=0) > values.min(initial=0) else None


def combine(parts: dict[str, np.ndarray | None], weights: dict, size: int) -> tuple[np.ndarray, list[str]]:
    """Weighted mean of percentiles. A silent source is dropped and the rest are re-weighted."""
    used = [s for s in SOURCES if weights.get(s, 0) > 0 and parts[s] is not None]
    if not used:
        return np.zeros(size), []
    total = sum(weights[s] for s in used)
    return np.round(sum(weights[s] / total * parts[s] for s in used), 10), used


def blend(parts: dict[str, np.ndarray], weights: dict) -> tuple[np.ndarray, list[str]]:
    wanted = {s: standardize(parts[s]) if weights.get(s, 0) > 0 else None for s in SOURCES}
    return combine(wanted, weights, len(parts["semantic"]))


def top(ids: np.ndarray, scores: np.ndarray, n: int) -> np.ndarray:
    """Positions of the n best scores. Ties go to the lower movieId."""
    if len(scores) > n:
        cut = np.partition(scores, len(scores) - n)[len(scores) - n]
        near = np.flatnonzero(scores >= cut)
    else:
        near = np.arange(len(scores))
    return near[np.lexsort((ids[near], -scores[near]))][:n]


def rank(
    model: Model, method: str, seed_rows: np.ndarray, blocked_rows: np.ndarray, raw: dict[str, np.ndarray],
    n: int = 10, penalty: np.ndarray | None = None, weights: dict | None = None,
) -> Ranking:
    """Rank for one person. `raw` holds that person's row of every signal."""
    open_ = np.ones(len(model.ids), dtype=bool)
    open_[seed_rows] = open_[blocked_rows] = False
    rows = np.flatnonzero(open_)
    popular = popularity(model.features)[rows]
    fallback = None

    if len(seed_rows) == 0 and method != "popularity":
        fallback, scores = "No liked films yet, so this is the popularity list.", popular
    elif method == "popularity":
        scores = popular
    elif method == "collaborative":
        scores = raw["collaborative"][rows]
        if scores.max(initial=0) <= 0:
            fallback, scores = "Too few people liked these films, so this is the popularity list.", popular
        else:
            # Films with no shared fans follow the scored ones, most popular first.
            scores = np.where(scores > 0, scores, popular / (popular.max() + 1) - 1)
    else:
        parts = {s: raw[s][rows] for s in SOURCES}
        if penalty is not None:
            parts["semantic"] = parts["semantic"] - penalty[rows]
        if method == "semantic":
            scores = parts["semantic"]
        else:
            scores, used = blend(parts, weights or model.weights)
            if penalty is not None:
                scores = scores - penalty[rows]
            dropped = [s for s in SOURCES if (weights or model.weights).get(s, 0) > 0 and s not in used]
            if dropped:
                fallback = f"No {' or '.join(dropped)} signal for these films; the other sources were re-weighted."
    best = top(model.ids[rows], scores, n)
    return Ranking(method, rows[best], scores[best], fallback)


def recommend(
    model: Model, method: str, liked, disliked=(), seen=(), n: int = 10, dislike_penalty: float = 0.0
) -> Ranking:
    """Rank unseen films for one person, given movie IDs."""
    liked_rows, disliked_rows = model.features.rows(liked), model.features.rows(disliked)
    liked_rows = np.setdiff1d(liked_rows, disliked_rows)
    raw = {name: values[0] for name, values in signals(model, [liked_rows]).items()}
    penalty = None
    if len(disliked_rows) and dislike_penalty:
        vectors = model.features.embeddings
        penalty = dislike_penalty * np.clip((vectors @ vectors[disliked_rows].T).max(axis=1), 0, None).astype(np.float64)
        penalty = np.round(penalty, 6)
    blocked = np.union1d(model.features.rows(seen), disliked_rows).astype(np.int64)
    return rank(model, method, liked_rows, blocked, raw, n, penalty)


def sentence(text: str) -> str:
    """Add a full stop unless the text already ends with one, as in "Monsters, Inc."."""
    return text if text.endswith(".") else text + "."


def explain(model: Model, method: str, row: int, seed_rows: np.ndarray) -> str:
    """Why the model ranked this film, in terms of the model. It is not a claim about the person."""
    film = model.features.movies.iloc[row]
    if method == "popularity" or len(seed_rows) == 0:
        return f"Liked by {film['likes']} people in the ratings."
    if method == "collaborative":
        return shared_fans(model, row, seed_rows) or f"No shared fans with your films. Added by popularity ({film['likes']} likes)."
    if method == "semantic":
        return sentence(closest(model, row, seed_rows))
    # The hybrid leads with whichever source carries more weight.
    parts = [closest(model, row, seed_rows) + ". " + graph_path(model, row, seed_rows)]
    fans = shared_fans(model, row, seed_rows)
    if fans and model.weights["collaborative"] > 0:
        parts.insert(0 if model.weights["collaborative"] >= model.weights["ppr"] else 1, fans)
    return " ".join(sentence(p) for p in parts)


def shared_fans(model: Model, row: int, seed_rows: np.ndarray) -> str | None:
    strength = model.similarity[seed_rows][:, [row]].toarray().ravel()
    if strength.max() <= 0:
        return None
    seed = seed_rows[int(strength.argmax())]
    title = model.features.movies["title"].iloc[seed]
    return sentence(f"{int(model.features.colikes[seed, row])} people liked both this and {title}")


def visible_tags(tags: list[str]) -> list[str]:
    """Tags are typed by users. The models see all of them; the screen leaves out swearing."""
    return [t for t in tags if not re.search(r"fuck|shit|cunt|bitch", t)]


def closest(model: Model, row: int, seed_rows: np.ndarray) -> str:
    movies, vectors = model.features.movies, model.features.embeddings
    seed = seed_rows[int((vectors[seed_rows] @ vectors[row]).argmax())]
    film, seed_film = movies.iloc[row], movies.iloc[seed]
    tags = [t for t in visible_tags(film["tags"]) if t in seed_film["tags"]][:3]
    genres = [g for g in film["genres"] if g in seed_film["genres"]][:3]
    text = f"Description closest to {seed_film['title']}"
    if tags:
        return f"{text} (both tagged {', '.join(tags)})"
    return f"{text} (both {', '.join(genres)})" if genres else text


def graph_path(model: Model, row: int, seed_rows: np.ndarray) -> str:
    if model.graph[row].nnz == 0:
        return "It has no links in the graph"
    links = int((model.graph[row, seed_rows].toarray() > 0).sum())
    return f"Linked directly to {links} of your films" if links else "Linked to your films only through others"


def save(model: Model, folder: Path, meta: dict) -> None:
    feat.save(model.features, folder)
    sp.save_npz(folder / "similarity.npz", model.similarity)
    sp.save_npz(folder / "graph.npz", model.graph)
    np.save(folder / "community.npy", model.community)
    meta = meta | {"community_names": model.community_names, "damping": model.damping, "weights": model.weights}
    (folder / "model.json").write_text(json.dumps(meta, indent=2))


def restore(folder: Path) -> tuple[Model, dict]:
    meta = json.loads((folder / "model.json").read_text())
    model = Model(
        feat.restore(folder), sp.load_npz(folder / "similarity.npz").tocsr(), sp.load_npz(folder / "graph.npz").tocsr(),
        np.load(folder / "community.npy"), meta["community_names"], meta["damping"], meta["weights"],
    )
    return model, meta
