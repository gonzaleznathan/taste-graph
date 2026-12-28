"""Everything learned from one training period: popularity, who liked what, tags and film embeddings."""

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

from src.data import Dataset


@dataclass
class Features:
    movies: pd.DataFrame       # the eligible catalog, ordered by movieId; adds likes, mean_rating, tags
    embeddings: np.ndarray     # one unit-length row per film
    embedder: str
    fitted: dict = field(default_factory=dict)
    likes: sp.csr_matrix | None = None   # people by films; needed to fit, not kept for the app

    @property
    def ids(self) -> np.ndarray:
        return self.movies["movieId"].to_numpy()

    def rows(self, movie_ids) -> np.ndarray:
        """Row numbers for movie IDs, silently dropping films outside the catalog."""
        wanted = np.unique(np.asarray(movie_ids, dtype=np.int64))
        if not len(wanted) or not len(self.ids):
            return np.array([], dtype=np.int64)
        spots = np.minimum(np.searchsorted(self.ids, wanted), len(self.ids) - 1)
        return spots[self.ids[spots] == wanted]


def aggregate_tags(tags: pd.DataFrame, limit: int) -> dict[int, list[str]]:
    """Lower-cased tags per film, most-used first, one vote per person."""
    if tags.empty:
        return {}
    clean = tags.assign(tag=tags["tag"].astype(str).str.lower().str.split().str.join(" "))
    clean = clean[clean["tag"] != ""].drop_duplicates(["userId", "movieId", "tag"])
    votes = clean.groupby(["movieId", "tag"]).size().reset_index(name="n")
    votes = votes.sort_values(["movieId", "n", "tag"], ascending=[True, False, True])
    return votes.groupby("movieId")["tag"].apply(lambda t: list(t[:limit])).to_dict()


def describe(row) -> str:
    text = row.title if pd.isna(row.year) else f"{row.title} ({row.year})"
    if row.genres:
        text += f". Genres: {', '.join(row.genres)}"
    if row.tags:
        text += f". Tags: {', '.join(row.tags)}"
    return text


def unit(matrix: np.ndarray) -> np.ndarray:
    length = np.linalg.norm(matrix, axis=1, keepdims=True)
    return (matrix / np.where(length == 0, 1, length)).astype(np.float32)


def embed(texts: list[str], settings: dict, seed: int, cache: Path | None = None) -> tuple[np.ndarray, str]:
    if settings["backend"] == "tfidf":
        return embed_tfidf(texts, settings["tfidf_dims"], seed), "TF-IDF with SVD (offline fallback)"
    return embed_minilm(texts, settings["model"], cache), settings["model"].split("/")[-1]


def embed_tfidf(texts: list[str], dims: int, seed: int) -> np.ndarray:
    from sklearn.decomposition import TruncatedSVD
    from sklearn.feature_extraction.text import TfidfVectorizer

    matrix = TfidfVectorizer(sublinear_tf=True, token_pattern=r"(?u)\b\w[\w-]+\b").fit_transform(texts)
    dims = min(dims, min(matrix.shape) - 1)
    return unit(TruncatedSVD(dims, random_state=seed).fit_transform(matrix) if dims >= 2 else matrix.toarray())


def embed_minilm(texts: list[str], model_name: str, cache: Path | None) -> np.ndarray:
    """Encode each distinct text once. Vectors are cached on disk by model and text."""
    keys = [hashlib.md5(f"{model_name}|{t}".encode()).hexdigest() for t in texts]
    known = {}
    if cache and cache.exists():
        with np.load(cache) as saved:
            known = dict(zip(saved["keys"].tolist(), saved["vectors"], strict=True))
    todo = {k: t for k, t in zip(keys, texts, strict=True) if k not in known}
    if todo:
        from sentence_transformers import SentenceTransformer

        encoder = SentenceTransformer(model_name, device="cpu")
        vectors = encoder.encode(list(todo.values()), batch_size=128, normalize_embeddings=True, show_progress_bar=False)
        known.update(zip(todo, vectors.astype(np.float32), strict=True))
        if cache:
            cache.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(cache, keys=np.array(list(known)), vectors=np.stack(list(known.values())))
    return unit(np.stack([known[k] for k in keys]))


def fit(dataset: Dataset, ratings: pd.DataFrame, tags: pd.DataFrame, cfg: dict, cache: Path | None = None) -> Features:
    """Learn from `ratings` and `tags` only. The caller passes one training period and nothing later."""
    top = int(dataset.movies["movieId"].max()) + 1
    film, liked = ratings["movieId"].to_numpy(), ratings["liked"].to_numpy()
    likes, seen = np.bincount(film[liked], minlength=top), np.bincount(film, minlength=top)
    total = np.bincount(film, weights=ratings["rating"].to_numpy(np.float64), minlength=top)

    ids = dataset.movies["movieId"].to_numpy()
    keep = (seen[ids] > 0) & (likes[ids] >= cfg["catalog"]["min_likes"])
    movies = dataset.movies[keep].reset_index(drop=True)
    ids = ids[keep]
    movies["likes"], movies["mean_rating"] = likes[ids], total[ids] / seen[ids]
    by_film = aggregate_tags(tags[tags["movieId"].isin(ids)], cfg["embedding"]["max_tags"])
    movies["tags"] = [by_film.get(m, []) for m in ids.tolist()]

    row = np.full(top, -1)
    row[ids] = np.arange(len(ids))
    use = liked & (row[film] >= 0)
    people, person = np.unique(ratings["userId"].to_numpy()[use], return_inverse=True)
    matrix = sp.csr_matrix((np.ones(use.sum(), dtype=np.float32), (person, row[film[use]])), shape=(len(people), len(ids)))

    embeddings, embedder = embed([describe(r) for r in movies.itertuples()], cfg["embedding"], cfg["seed"], cache)
    fitted = {
        "ratings": len(ratings),
        "likes": int(liked.sum()),
        "users": int(ratings["userId"].nunique()),
        "films_rated": int((seen > 0).sum()),
        "catalog": len(movies),
        "films_with_tags": int(movies["tags"].map(bool).sum()),
        "films_with_genres": int(movies["genres"].map(bool).sum()),
        "last_rating": int(ratings["timestamp"].max()),
        "embedder": embedder,
    }
    return Features(movies, embeddings, embedder, fitted, matrix)


def shared_likes(likes: sp.csr_matrix, block: int = 500, workers: int = 4) -> np.ndarray:
    """For every pair of films, how many people liked both. The diagonal is each film's own likes."""
    columns, n = likes.tocsc(), likes.shape[1]
    out = np.empty((n, n), dtype=np.float32)

    def fill(start: int) -> None:
        out[start : start + block] = (columns[:, start : start + block].T @ likes).toarray()

    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(fill, range(0, n, block)))
    return out


def save(features: Features, folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    features.movies.to_json(folder / "movies.json", orient="records")
    np.save(folder / "embeddings.npy", features.embeddings)
    (folder / "features.json").write_text(json.dumps(features.fitted, indent=2))


def restore(folder: Path) -> Features:
    movies = pd.read_json(folder / "movies.json", orient="records", dtype={"title": str}, convert_dates=False)
    movies["year"] = movies["year"].astype("Int64")
    fitted = json.loads((folder / "features.json").read_text())
    return Features(movies, np.load(folder / "embeddings.npy"), fitted["embedder"], fitted)
