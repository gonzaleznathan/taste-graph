"""A sparse graph of films joined by similar descriptions. It is a map of films, not of people."""

from collections import Counter

import networkx as nx
import numpy as np
import pandas as pd
import scipy.sparse as sp


def nearest(embeddings: np.ndarray, k: int, chunk: int = 1024) -> tuple[np.ndarray, np.ndarray]:
    """The k most similar other films for each film. Equal similarities go to the lower row (lower movieId)."""
    n = len(embeddings)
    k = min(k, n - 1)
    index, weight = np.empty((n, k), dtype=np.int64), np.empty((n, k), dtype=np.float64)
    for start in range(0, n, chunk):
        block = np.round((embeddings[start : start + chunk] @ embeddings.T).astype(np.float64), 6)
        block[np.arange(len(block)), np.arange(start, start + len(block))] = -np.inf
        cut = -np.partition(-block, k - 1, axis=1)[:, [k - 1]]
        for i, row in enumerate(block):
            near = np.flatnonzero(row >= cut[i])
            near = near[np.lexsort((near, -row[near]))][:k]
            index[start + i], weight[start + i] = near, row[near]
    return index, weight


def build(index: np.ndarray, weight: np.ndarray, k: int, min_similarity: float) -> sp.csr_matrix:
    """Undirected: an edge exists if either film lists the other, and keeps the larger weight."""
    n = len(index)
    index, weight = index[:, :k], weight[:, :k]
    rows = np.repeat(np.arange(n), index.shape[1])
    keep = (weight.ravel() >= min_similarity) & (weight.ravel() > 0)
    one_way = sp.csr_matrix((weight.ravel()[keep], (rows[keep], index.ravel()[keep])), shape=(n, n))
    graph = one_way.maximum(one_way.T).tocsr()
    graph.sort_indices()
    return graph


def communities(graph: sp.csr_matrix, resolution: float, seed: int) -> np.ndarray:
    """Weighted Louvain. Group 0 is the largest; equal sizes are ordered by their first film."""
    groups = nx.community.louvain_communities(
        nx.from_scipy_sparse_array(graph), weight="weight", resolution=resolution, seed=seed
    )
    label = np.empty(graph.shape[0], dtype=np.int64)
    for number, members in enumerate(sorted(groups, key=lambda g: (-len(g), min(g)))):
        label[list(members)] = number
    return label


def community_names(movies: pd.DataFrame, label: np.ndarray) -> list[str]:
    """Name each group by up to three genres that are both common in it and over-represented."""
    overall = Counter(g for genres in movies["genres"] for g in genres)
    names = []
    for number in range(label.max() + 1):
        members = movies[label == number]
        inside = Counter(g for genres in members["genres"] for g in genres)
        pull = {}
        for genre, count in inside.items():
            share, usual = count / len(members), overall[genre] / len(movies)
            if share >= 0.15 and share > usual:
                pull[genre] = share * np.log2(share / usual)
        names.append(", ".join(sorted(pull, key=lambda g: (-pull[g], g))[:3]) or "Mixed")
    return names


def pagerank(graph: sp.csr_matrix, restart: np.ndarray, damping: float, tol: float = 1e-10, limit: int = 300) -> np.ndarray:
    """Personalized PageRank for many people at once. `restart` has one row per person, each summing to 1.

    A walker on a film with no neighbors returns to that person's liked films.
    """
    degree = np.asarray(graph.sum(axis=1)).ravel()
    step = sp.diags(np.divide(1.0, degree, out=np.zeros_like(degree), where=degree > 0)) @ graph
    pull = step.T.tocsr()
    stuck = degree == 0
    rank = restart.copy()
    for _ in range(limit):
        after = damping * ((pull @ rank.T).T + rank[:, stuck].sum(axis=1, keepdims=True) * restart) + (1 - damping) * restart
        change = np.abs(after - rank).sum(axis=1).max(initial=0)
        rank = after
        if change < tol:
            break
    return rank
