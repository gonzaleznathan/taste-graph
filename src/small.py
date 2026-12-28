"""A compact copy of the fitted model for the online app: fewer films, and numbers stored in fewer bytes.

Nothing is refitted. Films outside the most-liked `films` are dropped along with their links.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

from src import recommend
from src.features import Features
from src.recommend import Model


def squeeze(weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """One byte per weight. Square roots keep small weights apart, which even steps would round to zero."""
    top = np.maximum(np.abs(weights).max(axis=0), 1e-12)
    return (np.rint(np.sqrt(np.abs(weights) / top) * 127) * np.sign(weights)).astype(np.int8), top.astype(np.float32)


def expand(codes: np.ndarray, top: np.ndarray) -> np.ndarray:
    share = codes.astype(np.float32) / 127
    return np.abs(share) * share * top


def cut(matrix: sp.csr_matrix, rows: np.ndarray) -> sp.csr_matrix:
    out = matrix[rows][:, rows].tocsr()
    out.sort_indices()
    return out


def save(model: Model, folder: Path, films: int, meta: dict) -> None:
    movies = model.features.movies
    if films > 65535:
        raise ValueError("Film numbers are stored in two bytes, so at most 65,535 films fit")
    rows = np.sort(np.lexsort((model.ids, -movies["likes"].to_numpy()))[:films])
    folder.mkdir(parents=True, exist_ok=True)
    codes, top = squeeze(np.asarray(model.ease)[np.ix_(rows, rows)])
    np.save(folder / "ease.npy", codes)
    parts = {"ease_top": top, "embeddings": model.features.embeddings[rows].astype(np.float16),
             "community": model.community[rows].astype(np.int16), "genres": model.genres[rows].astype(np.float32)}
    for name, kind in (("together", np.uint32), ("text_links", np.float16), ("like_links", np.float16)):
        links = cut(getattr(model, name), rows)
        parts |= {f"{name}_data": links.data.astype(kind), f"{name}_indices": links.indices.astype(np.uint16), f"{name}_indptr": links.indptr}
    np.savez_compressed(folder / "links.npz", **parts)
    movies.iloc[rows].to_json(folder / "movies.json.gz", orient="records")
    meta = meta | {"films": len(rows), "films_full": len(movies), "embedder": model.features.embedder,
                   "community_names": model.community_names, "config": model.cfg}
    (folder / "model.json").write_text(json.dumps(meta, indent=2))


def restore(folder: Path) -> tuple[Model, dict]:
    meta = json.loads((folder / "model.json").read_text())
    movies = pd.read_json(folder / "movies.json.gz", orient="records", dtype={"title": str}, convert_dates=False)
    movies["year"] = movies["year"].astype("Int64")
    n, cfg = len(movies), meta["config"]
    with np.load(folder / "links.npz") as saved:
        parts = {name: saved[name] for name in saved.files}
    links = {name: sp.csr_matrix((parts[f"{name}_data"].astype(np.float32), parts[f"{name}_indices"].astype(np.int32), parts[f"{name}_indptr"]),
                                 shape=(n, n)) for name in ("together", "text_links", "like_links")}
    features = Features(movies, parts["embeddings"].astype(np.float32), meta["embedder"], meta["fitted_on"])

    # Shared-fan similarity follows from the counts, so it is worked out here instead of stored.
    shared, likes = links["together"], movies["likes"].to_numpy(np.float32)
    row = np.repeat(np.arange(n), np.diff(shared.indptr))
    value = shared.data / np.sqrt(likes[row] * likes[shared.indices]) * shared.data / (shared.data + max(cfg["collaborative"]["shrinkage"], 1e-9))
    similarity = sp.csr_matrix((value.astype(np.float32), shared.indices, shared.indptr), shape=(n, n))

    graph = recommend.link_up(features, links["text_links"], links["like_links"], cfg)
    return Model(features, similarity, shared, expand(np.load(folder / "ease.npy"), parts["ease_top"]),
                 community=parts["community"].astype(int), community_names=meta["community_names"],
                 genres=parts["genres"].astype(float), **graph), meta
