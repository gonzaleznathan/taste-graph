"""Six ways to rank the same unseen films from the same liked films."""

import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from scipy.linalg import lapack

from src import features as feat
from src import graph as gr
from src.features import Features

METHODS = {
    "popularity": "Popularity",
    "collaborative": "Collaborative",
    "semantic": "Semantic",
    "ease": "EASE",
    "graph": "Graph hybrid",
    "calibrated": "Graph hybrid, calibrated",
}
SOURCES = ("ppr", "ease", "semantic")
SOURCE_NAMES = {"ppr": "graph", "ease": "EASE", "semantic": "semantic"}


@dataclass
class Model:
    features: Features
    similarity: sp.csr_matrix    # shared-fan similarity, strongest neighbors of each film
    together: sp.csr_matrix      # people who liked both, for the same pairs
    ease: np.ndarray             # EASE weights, from a liked film (row) to a candidate (column)
    text_links: sp.csr_matrix
    like_links: sp.csr_matrix
    step: sp.csr_matrix          # chance of walking from one film to another
    overall: np.ndarray          # PageRank from everywhere: how central a film is for anyone
    community: np.ndarray
    community_names: list[str]
    genres: np.ndarray           # films by genres, each row summing to 1 (or 0 when none are listed)
    cfg: dict

    @property
    def ids(self) -> np.ndarray:
        return self.features.ids


@dataclass
class Ranking:
    method: str
    rows: np.ndarray             # catalog rows, best first
    scores: np.ndarray
    fallback: str | None = None  # set when the method could not use its own signal


# Fitting

def keep_strongest(work: np.ndarray, k: int) -> sp.csr_matrix:
    """The k largest absolute values in each row of a dense matrix."""
    n, k = work.shape[1], min(k, work.shape[1])
    rows, columns, values = [], [], []
    for i in range(len(work)):
        line = work[i]
        near = np.argpartition(-np.abs(line), k - 1)[:k] if k < n else np.arange(n)
        near = np.sort(near[line[near] != 0])
        rows.append(np.full(len(near), i, dtype=np.int32))
        columns.append(near.astype(np.int32))
        values.append(line[near])
    return sp.csr_matrix((np.concatenate(values), (np.concatenate(rows), np.concatenate(columns))), shape=work.shape)


def fan_similarity(shared: np.ndarray, shrinkage: float, neighbors: int) -> tuple[sp.csr_matrix, sp.csr_matrix]:
    """Cosine over who liked what, pulled toward zero when few people liked both. Also returns the counts."""
    likes = np.diag(shared).copy()
    scale = 1 / np.sqrt(np.maximum(likes, 1))
    value = shared * scale[:, None] * scale * (shared / (shared + max(shrinkage, 1e-9)))
    np.fill_diagonal(value, 0)
    best = keep_strongest(value, neighbors)
    where = best.tocoo()
    return best, sp.csr_matrix((shared[where.row, where.col], (where.row, where.col)), shape=best.shape)


def invert(gram: np.ndarray, block: int = 1000) -> np.ndarray:
    """Inverse of a positive-definite matrix, which is overwritten. Works in blocks to use every core."""
    lower, problem = lapack.dpotrf(gram, lower=1, clean=1, overwrite_a=1)
    if problem:
        raise np.linalg.LinAlgError("EASE needs more regularization for this data")
    out = np.zeros_like(lower)
    for start in range(0, len(lower), block):
        end = min(start + block, len(lower))
        corner = np.tril(lapack.dtrtri(lower[start:end, start:end], lower=1)[0])
        out[start:end, start:end] = corner
        if start:
            out[start:end, :start] = -corner @ (lower[start:end, :start] @ out[:start, :start])
    del lower
    return out.T @ out


def ease_weights(shared: np.ndarray, regularization: float) -> np.ndarray:
    """EASE (Steck, 2019): the best linear predictor of each film from all others, solved in one step."""
    gram = np.asfortranarray(shared, dtype=np.float64)
    gram[np.diag_indices_from(gram)] += regularization
    out = invert(gram)
    del gram
    out /= -np.diag(out).copy()   # column j is the model for film j
    np.fill_diagonal(out, 0)
    return out.astype(np.float32)


def genre_matrix(movies) -> np.ndarray:
    names = sorted({g for genres in movies["genres"] for g in genres})
    out = np.zeros((len(movies), max(len(names), 1)))
    for i, genres in enumerate(movies["genres"]):
        for g in genres:
            out[i, names.index(g)] = 1 / len(genres)
    return out


def like_graph(similarity: sp.csr_matrix, k: int) -> sp.csr_matrix:
    """Undirected shared-fan links: a pair is joined if either film has the other among its k nearest."""
    out = similarity.copy()
    for i in range(out.shape[0]):
        a, b = out.indptr[i], out.indptr[i + 1]
        if b - a > k:
            drop = np.argpartition(-out.data[a:b], k - 1)[k:]
            out.data[a + drop] = 0
    out.eliminate_zeros()
    return out.maximum(out.T).tocsr()


def link_up(features, text: sp.csr_matrix, likes: sp.csr_matrix, cfg: dict) -> dict:
    """The parts of a model that depend on graph settings."""
    g, n = cfg["graph"], len(features.ids)
    step = gr.walk(text, likes, g["like_share"])
    overall = gr.pagerank(step, np.full((1, n), 1 / n), g["damping"])[0]
    return {"text_links": text, "like_links": likes, "step": step, "overall": overall, "cfg": cfg}


def fit(features: Features, cfg: dict, shared: np.ndarray | None = None, ease: np.ndarray | None = None,
        groups: bool = True) -> Model:
    """Fit every method. `shared` and `ease` can be passed in when they are already computed.

    `groups=False` skips the film groups, which only the app's map uses and which are slow to find.
    """
    g, c, e = cfg["graph"], cfg["collaborative"], cfg["ease"]
    shared = feat.shared_likes(features.likes) if shared is None else shared
    similarity, together = fan_similarity(shared, c["shrinkage"], max(c["neighbors"], g["like_neighbors"]))
    if ease is None:
        ease = ease_weights(shared, e["regularization"])
    text = gr.build(*gr.nearest(features.embeddings, g["neighbors"]), g["neighbors"], g["min_similarity"])
    links = link_up(features, text, like_graph(similarity, g["like_neighbors"]), cfg)
    community, names = np.zeros(len(features.ids), dtype=int), ["All films"]
    if groups:
        both = (links["step"] + links["step"].T).tocsr()
        both.setdiag(0)
        both.eliminate_zeros()
        community = gr.communities(both, g["louvain_resolution"], cfg["seed"])
        names = gr.community_names(features.movies, community)
    return Model(features, similarity, together, ease, community=community, community_names=names,
                 genres=genre_matrix(features.movies), **links)


# Scoring. Everything works on a batch of people: one row per person, one column per film.

def seed_matrix(seeds: list[np.ndarray], n: int) -> sp.csr_matrix:
    """Each person's weight spread evenly over their liked films. No likes gives an empty row."""
    sizes = np.array([len(s) for s in seeds], dtype=np.int64)
    columns = np.concatenate([np.asarray(s, dtype=np.int64) for s in seeds]) if len(seeds) else np.array([], dtype=np.int64)
    values = np.repeat(1 / np.maximum(sizes, 1), sizes)
    return sp.csr_matrix((values, columns, np.concatenate([[0], np.cumsum(sizes)])), shape=(len(seeds), n))


def popularity(features: Features) -> np.ndarray:
    """Like counts, with mean rating as a fraction that can only break ties."""
    return np.round(features.movies["likes"].to_numpy() + features.movies["mean_rating"].fillna(0).to_numpy() / 10, 4)


def signals(model: Model, seeds: list[np.ndarray], wanted=("ppr", "ease", "semantic", "collaborative")) -> dict[str, np.ndarray]:
    start, out = seed_matrix(seeds, len(model.ids)), {}
    if "ppr" in wanted:
        g = model.cfg["graph"]
        reach = gr.pagerank(model.step, start.toarray(), g["damping"])
        out["ppr"] = reach / np.maximum(model.overall, 1e-12) ** g["popularity_penalty"]
    if "ease" in wanted:
        out["ease"] = np.asarray(start.astype(np.float32) @ model.ease)
    if "semantic" in wanted:
        taste = feat.unit(np.asarray(start @ model.features.embeddings))
        out["semantic"] = taste.astype(np.float32) @ model.features.embeddings.T
    if "collaborative" in wanted:
        out["collaborative"] = (start @ model.similarity).toarray()
    return out


def scale(values: np.ndarray, open_: np.ndarray, how: str) -> tuple[np.ndarray, np.ndarray]:
    """Put one source on a common scale among each person's candidates. Also says who the source has nothing for."""
    values = values.astype(np.float64)
    low, high = np.where(open_, values, np.inf).min(axis=1), np.where(open_, values, -np.inf).max(axis=1)
    silent = ~(high > low)
    if how == "percentile":
        out = np.empty_like(values)
        for i, line in enumerate(values):
            ranked = np.sort(line[open_[i]])
            out[i] = np.searchsorted(ranked, line, side="left") / max(len(ranked) - 1, 1)
    else:
        count = np.maximum(open_.sum(axis=1), 1)
        middle = np.where(open_, values, 0).sum(axis=1) / count
        spread = np.sqrt(np.where(open_, (values - middle[:, None]) ** 2, 0).sum(axis=1) / count)
        out = (values - middle[:, None]) / np.where(spread > 0, spread, 1)[:, None]
    out[silent] = 0
    return out, silent


def blend(parts: dict[str, tuple[np.ndarray, np.ndarray]], weights: dict) -> np.ndarray:
    """Weighted mean of scaled sources. For each person, a silent source is dropped and the rest re-weighted."""
    used = [s for s in SOURCES if weights.get(s, 0) > 0]
    share = np.stack([weights[s] * ~parts[s][1] for s in used])
    total = share.sum(axis=0)
    share = share / np.where(total > 0, total, 1)
    return sum(share[i][:, None] * parts[s][0] for i, s in enumerate(used))


def top(scores: np.ndarray, n: int) -> np.ndarray:
    """Columns of the n best scores in each row, best first. Ties go to the lower movieId (columns are in ID order)."""
    ordered = np.round(scores, 6) - np.arange(scores.shape[1]) * 5e-11
    n = min(n, scores.shape[1])
    best = np.argpartition(-ordered, n - 1, axis=1)[:, :n]
    return np.take_along_axis(best, np.argsort(-np.take_along_axis(ordered, best, axis=1), axis=1), axis=1)


def genre_gap(wanted: np.ndarray, shown: np.ndarray, smoothing: float) -> np.ndarray:
    """KL divergence from the genre mix of liked films to the mix of a list. 0 is a perfect match."""
    mixed = (1 - smoothing) * shown + smoothing * wanted
    ratio = np.divide(wanted, mixed, out=np.ones(np.broadcast_shapes(wanted.shape, mixed.shape)), where=wanted > 0)
    return (wanted * np.log(ratio)).sum(axis=-1)


def genre_mix(model: Model, seeds: list[np.ndarray]) -> np.ndarray:
    mix = np.asarray(seed_matrix(seeds, len(model.ids)) @ model.genres)
    total = mix.sum(axis=1, keepdims=True)
    return mix / np.where(total > 0, total, 1)


def calibrate(model: Model, seeds: list[np.ndarray], scores: np.ndarray, n: int, strength: float) -> np.ndarray:
    """Re-rank the best candidates, trading score for a genre mix closer to the person's likes (Steck, 2018).

    Greedy: each pick maximizes (1 - strength) x score - strength x genre gap of the list so far.
    """
    settings = model.cfg["calibration"]
    pool = top(scores, max(settings["candidates"], n))
    value = np.take_along_axis(scores, pool, axis=1)
    usable = np.isfinite(value)
    low, high = np.where(usable, value, np.inf).min(axis=1, keepdims=True), value[:, :1]
    value = np.where(usable, (value - low) / np.where(high > low, high - low, 1), -np.inf)
    wanted, genres = genre_mix(model, seeds)[:, None, :], model.genres[pool]
    total, people, picks = np.zeros((len(pool), 1, genres.shape[2])), np.arange(len(pool)), []
    for place in range(1, min(n, pool.shape[1]) + 1):
        gain = (1 - strength) * value - strength * genre_gap(wanted, (total + genres) / place, settings["smoothing"])
        pick = np.argmax(np.round(gain, 9), axis=1)
        picks.append(pick)
        total = total + genres[people, pick][:, None, :]
        value[people, pick] = -np.inf
    return np.take_along_axis(pool, np.stack(picks, axis=1), axis=1)


def score(model: Model, method: str, raw: dict[str, np.ndarray], open_: np.ndarray, penalty: np.ndarray | None = None,
          weights: dict | None = None) -> np.ndarray:
    """Final scores with unavailable films at minus infinity. `raw` comes from `signals`."""
    popular = popularity(model.features)
    if method == "popularity":
        out = np.broadcast_to(popular, open_.shape).astype(np.float64)
    elif method in ("collaborative", "ease"):
        out = raw[method].astype(np.float64)
        # Films with no link to the liked ones follow the rest, most popular first.
        floor = np.where(open_, out, np.inf).min(axis=1, keepdims=True)
        out = np.where(out != 0, out, np.minimum(floor, 0) - 1 + popular / (popular.max() + 1)) if method == "collaborative" else out
    elif method == "semantic":
        out = raw["semantic"].astype(np.float64)
    else:
        weights, how = weights or model.cfg["hybrid"]["weights"], model.cfg["hybrid"]["scaling"]
        out = blend({s: scale(raw[s], open_, how) for s in SOURCES if weights.get(s, 0) > 0}, weights)
    if penalty is not None and method in ("semantic", "graph", "calibrated"):
        spread = np.where(open_, out, 0).std(axis=1, keepdims=True) if method != "semantic" else 1
        out = out - penalty * spread * (1 if method == "semantic" else 4)
    return np.where(open_, out, -np.inf)


def rank(model: Model, method: str, seeds: list[np.ndarray], raw: dict, open_: np.ndarray, n: int = 10,
         weights: dict | None = None, strength: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Best rows and their scores for a batch of people."""
    scores = score(model, method, raw, open_, weights=weights)
    if method == "calibrated":
        strength = model.cfg["calibration"]["strength"] if strength is None else strength
        rows = calibrate(model, seeds, scores, n, strength)
    else:
        rows = top(scores, n)
    return rows, np.take_along_axis(scores, rows, axis=1)


def open_films(n: int, blocked: list[np.ndarray]) -> np.ndarray:
    out = np.ones((len(blocked), n), dtype=bool)
    for i, rows in enumerate(blocked):
        out[i, rows] = False
    return out


def recommend(
    model: Model, method: str, liked, disliked=(), seen=(), n: int = 10, dislike_penalty: float = 0.0
) -> Ranking:
    """Rank unseen films for one person, given movie IDs."""
    f = model.features
    disliked_rows = f.rows(disliked)
    liked_rows = np.setdiff1d(f.rows(liked), disliked_rows).astype(np.int64)
    blocked = np.concatenate([liked_rows, disliked_rows, f.rows(seen)]).astype(np.int64)
    open_ = open_films(len(model.ids), [blocked])
    n, fallback, used = min(n, int(open_.sum())), None, method
    raw = signals(model, [liked_rows]) if len(liked_rows) else {}
    if not len(liked_rows) and method != "popularity":
        fallback, used = "No usable liked films yet, so this is the popularity list.", "popularity"
    elif method in ("collaborative", "ease") and not raw[method].any():
        fallback, used = "Too few people liked these films, so this is the popularity list.", "popularity"
    elif method in ("graph", "calibrated"):
        silent = [SOURCE_NAMES[s] for s in SOURCES
                  if model.cfg["hybrid"]["weights"].get(s, 0) > 0 and np.ptp(raw[s][open_]) == 0]
        if silent:
            fallback = f"No {' or '.join(silent)} signal for these films; the other sources were re-weighted."
    penalty = None
    if len(disliked_rows) and dislike_penalty:
        penalty = dislike_penalty * np.clip((f.embeddings @ f.embeddings[disliked_rows].T).max(axis=1), 0, None)[None, :]
    scores = score(model, used, raw, open_, penalty)
    rows = calibrate(model, [liked_rows], scores, n, model.cfg["calibration"]["strength"]) if used == "calibrated" else top(scores, n)
    return Ranking(method, rows[0], scores[0, rows[0]], fallback)


# Reasons

def sentence(text: str) -> str:
    """Add a full stop unless the text already ends with one, as in "Monsters, Inc."."""
    return text if text.endswith(".") else text + "."


def explain(model: Model, method: str, row: int, seed_rows: np.ndarray) -> str:
    """Why the model ranked this film, in terms of the model. It is not a claim about the person."""
    film = model.features.movies.iloc[row]
    if method == "popularity" or len(seed_rows) == 0:
        return f"Liked by {film['likes']:,} people in the ratings."
    if method == "collaborative":
        return shared_fans(model, row, seed_rows) or f"Few shared fans with your films. Added by popularity ({film['likes']:,} likes)."
    if method == "semantic":
        return sentence(closest(model, row, seed_rows))
    if method == "ease":
        return pull(model, row, seed_rows)
    # The hybrid leads with whichever source carries more weight.
    weights = model.cfg["hybrid"]["weights"]
    parts = {"ppr": graph_path(model, row, seed_rows), "ease": pull(model, row, seed_rows),
             "semantic": sentence(closest(model, row, seed_rows))}
    order = sorted((s for s in SOURCES if weights.get(s, 0) > 0), key=lambda s: -weights[s])
    text = " ".join(parts[s] for s in order)
    if method == "calibrated":
        text += f" Genres: {', '.join(film['genres']) or 'none listed'}."
    return text


def shared_fans(model: Model, row: int, seed_rows: np.ndarray) -> str | None:
    strength = model.similarity[seed_rows][:, [row]].toarray().ravel()
    if strength.max() <= 0:
        return None
    seed = seed_rows[int(strength.argmax())]
    title = model.features.movies["title"].iloc[seed]
    return sentence(f"{int(model.together[seed, row]):,} people liked both this and {title}")


def pull(model: Model, row: int, seed_rows: np.ndarray) -> str:
    """The liked film that adds most to this film's EASE score."""
    weight = np.asarray(model.ease[seed_rows, row])
    if weight.max() <= 0:
        return "EASE finds no positive link from your films."
    return sentence(f"EASE's strongest link is from {model.features.movies['title'].iloc[seed_rows[int(weight.argmax())]]}")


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
    """How the graph reaches this film: through shared fans, similar descriptions, or films in between."""
    fans = model.like_links[row, seed_rows].toarray().ravel()
    text = model.text_links[row, seed_rows].toarray().ravel()
    if fans.max() > 0:
        seed = seed_rows[int(fans.argmax())]
        count = max(model.together[seed, row], model.together[row, seed])
        return sentence(f"Linked to {model.features.movies['title'].iloc[seed]} by {int(count):,} shared fans")
    if text.max() > 0:
        return sentence(f"Linked to {model.features.movies['title'].iloc[seed_rows[int(text.argmax())]]} by a similar description")
    return "Reached through films linked to yours."


# Storage

PARTS = ("similarity", "together", "text_links", "like_links", "step")


def save(model: Model, folder: Path, meta: dict) -> None:
    feat.save(model.features, folder)
    for name in PARTS:
        sp.save_npz(folder / f"{name}.npz", getattr(model, name).astype(np.float32), compressed=False)
    np.save(folder / "ease.npy", model.ease)
    np.savez(folder / "films.npz", overall=model.overall, community=model.community, genres=model.genres)
    meta = meta | {"community_names": model.community_names, "config": model.cfg}
    (folder / "model.json").write_text(json.dumps(meta, indent=2))


def restore(folder: Path) -> tuple[Model, dict]:
    meta = json.loads((folder / "model.json").read_text())
    with np.load(folder / "films.npz") as films:
        arrays = {k: films[k] for k in ("overall", "community", "genres")}
    parts = {name: sp.load_npz(folder / f"{name}.npz").tocsr() for name in PARTS}
    ease = np.load(folder / "ease.npy", mmap_mode="r")   # large, so only the rows in use are read from disk
    return Model(feat.restore(folder), ease=ease, **parts, **arrays, community_names=meta["community_names"], cfg=meta["config"]), meta
