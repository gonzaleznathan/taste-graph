"""Offline evaluation: metrics, tuning on validation, and paired uncertainty."""

from dataclasses import replace
from itertools import product

import numpy as np
import pandas as pd

from src import graph as gr
from src.data import Case
from src.features import Features
from src.recommend import METHODS, SOURCES, Model, collaborative_similarity, combine, rank, seed_matrix, signals, standardize, top

PER_USER = ("ndcg", "recall", "hit_rate", "diversity", "novelty", "tail_share")
BUCKETS = [("Top 1%", 0.01), ("1 to 5%", 0.05), ("5 to 20%", 0.20), ("20 to 50%", 0.50), ("Bottom 50%", 1.0)]


# Metrics for one ranked list. Films a person never rated are unknown, not disliked: they simply earn nothing.

def ndcg(ranked: np.ndarray, targets: np.ndarray, k: int) -> float:
    gains = np.isin(ranked[:k], targets) / np.log2(np.arange(2, len(ranked[:k]) + 2))
    ideal = (1 / np.log2(np.arange(2, min(k, len(targets)) + 2))).sum()
    return float(gains.sum() / ideal) if ideal else 0.0


def recall(ranked: np.ndarray, targets: np.ndarray, k: int) -> float:
    return float(np.isin(ranked[:k], targets).sum() / len(targets)) if len(targets) else 0.0


def diversity(rows: np.ndarray, embeddings: np.ndarray) -> float:
    """Mean of 1 - cosine similarity over every pair in the list."""
    if len(rows) < 2:
        return 0.0
    close = embeddings[rows] @ embeddings[rows].T
    return float(1 - close[np.triu_indices(len(rows), 1)].mean())


def surprise(likes: np.ndarray) -> np.ndarray:
    """Novelty in bits: -log2 of a film's share of all training likes, with one added to every film."""
    return -np.log2((likes + 1) / (likes.sum() + len(likes)))


def popularity_rank_share(features: Features) -> np.ndarray:
    """0 for the most-liked film, approaching 1 for the least-liked. Ties go to the lower movieId."""
    order = np.lexsort((features.ids, -features.movies["likes"].to_numpy()))
    place = np.empty(len(order))
    place[order] = np.arange(len(order)) / len(order)
    return place


def score_list(features: Features, rows: np.ndarray, target_rows: np.ndarray, k: int, head: float,
               novelty: np.ndarray, place: np.ndarray) -> dict:
    return {
        "ndcg": ndcg(rows, target_rows, k),
        "recall": recall(rows, target_rows, k),
        "hit_rate": float(np.isin(rows[:k], target_rows).any()),
        "diversity": diversity(rows, features.embeddings),
        "novelty": float(novelty[rows].mean()),
        "tail_share": float((place[rows] >= head).mean()),
    }


def run(model: Model, cases: list[Case], methods, k: int, head: float, weights: dict | None = None,
        change=None) -> pd.DataFrame:
    """One line per person and method. `change(rows, case)` may edit a list, for the policy simulation."""
    f = model.features
    seeds = [f.rows(c.seeds) for c in cases]
    raw = signals(model, seeds)
    novelty, place = surprise(f.movies["likes"].to_numpy()), popularity_rank_share(f)
    lines = []
    for i, case in enumerate(cases):
        mine = {name: values[i] for name, values in raw.items()}
        seen, targets = f.rows(case.seen), f.rows(case.targets)
        for method in methods:
            rows = rank(model, method, seeds[i], seen, mine, k, weights=weights).rows
            if change:
                rows = change(rows, case)
            lines.append({"user": case.user, "cohort": case.cohort, "method": method, "seeds": len(seeds[i]),
                          "targets": len(targets), "rows": rows.tolist(),
                          **score_list(f, rows, targets, k, head, novelty, place)})
    return pd.DataFrame(lines)


# Uncertainty

def resamples(n: int, times: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, n, size=(times, n))


def interval(values: np.ndarray, picks: np.ndarray) -> dict:
    """Mean and 95% percentile bootstrap interval, resampling people."""
    means = values[picks].mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return {"mean": float(values.mean()), "low": float(low), "high": float(high)}


def coverage(lists, catalog: int) -> float:
    return len({row for rows in lists for row in rows}) / catalog


def exposure(lists, place: np.ndarray) -> dict:
    spots = place[np.concatenate([np.asarray(r, dtype=int) for r in lists])]
    out, low = {}, 0.0
    for name, high in BUCKETS:
        out[name] = float(((spots >= low) & (spots < high)).mean())
        low = high
    return out


def summarize(per_user: pd.DataFrame, features: Features, times: int, seed: int) -> dict:
    """Metric means with intervals for each method, plus set-level coverage and exposure."""
    place, out = popularity_rank_share(features), {}
    for method, lines in per_user.groupby("method", sort=False):
        picks = resamples(len(lines), times, seed)
        out[method] = {m: interval(lines[m].to_numpy(dtype=float), picks) for m in PER_USER}
        out[method]["coverage"] = coverage(lines["rows"], len(features.ids))
        out[method]["exposure"] = exposure(lines["rows"], place)
    return out


def compare(per_user: pd.DataFrame, method: str, others, times: int, seed: int, margin: float) -> list[dict]:
    """Paired differences (method minus other) on the same people, with a relevance verdict for NDCG."""
    wide = {m: per_user[per_user["method"] == m].sort_values("user") for m in (method, *others)}
    picks = resamples(len(wide[method]), times, seed)
    out = []
    for other in others:
        for metric in PER_USER:
            gap = wide[method][metric].to_numpy(dtype=float) - wide[other][metric].to_numpy(dtype=float)
            line = {"method": method, "other": other, "metric": metric, **interval(gap, picks)}
            if metric == "ndcg":
                line["margin"] = margin * float(wide[other][metric].mean())
                line["verdict"] = verdict(line["low"], line["high"], line["margin"])
            out.append(line)
    return out


def verdict(low: float, high: float, margin: float) -> str:
    """Read an NDCG difference against the loss we said in advance would matter."""
    if low > 0:
        return "better"
    if high < 0:
        return "worse"
    return "maintained" if low > -margin else "inconclusive"


# Tuning. Validation cases only.

def mean_ndcg(ids, eligible, scores, targets, k) -> float:
    total = 0.0
    for rows, values, wanted in zip(eligible, scores, targets, strict=True):
        total += ndcg(rows[top(ids[rows], values, k)], wanted, k)
    return total / len(eligible)


def weight_grid(step: float, min_ppr: float) -> list[dict]:
    units = round(1 / step)
    grid = [(p, c, units - p - c) for p in range(units + 1) for c in range(units + 1 - p)]
    return [dict(zip(SOURCES, (x * step for x in g), strict=True)) for g in grid if g[0] * step >= min_ppr]


def tune(model: Model, cases: list[Case], cfg: dict) -> dict:
    """Pick the collaborative settings, then graph settings and weights. Ties keep the earlier option."""
    f, grid, k, ids = model.features, cfg["tuning"], cfg["evaluation"]["k"], model.ids
    seeds, seen = [f.rows(c.seeds) for c in cases], [f.rows(c.seen) for c in cases]
    targets = [f.rows(c.targets) for c in cases]
    log = {"collaborative": [], "graph": []}

    for shrinkage, support in product(grid["shrinkage"], grid["min_support"]):
        trial = replace(model, similarity=collaborative_similarity(f, shrinkage, support))
        value = run(trial, cases, ["collaborative"], k, cfg["evaluation"]["head_share"])["ndcg"].mean()
        log["collaborative"].append({"shrinkage": shrinkage, "min_support": support, "ndcg": float(value)})
    best_cf = max(log["collaborative"], key=lambda t: t["ndcg"])
    model = replace(model, similarity=collaborative_similarity(f, best_cf["shrinkage"], best_cf["min_support"]))

    everyone = np.arange(len(ids))
    eligible = [np.setdiff1d(everyone, np.union1d(a, b)) for a, b in zip(seeds, seen, strict=True)]
    index, weight = gr.nearest(f.embeddings, max(grid["neighbors"]))
    start = seed_matrix(seeds, len(ids))
    choices = weight_grid(grid["weight_step"], grid["min_ppr_weight"])

    def standard(values):
        return [standardize(values[i][rows]) for i, rows in enumerate(eligible)]

    raw = signals(model, seeds)
    base = {s: standard(raw[s]) for s in SOURCES}

    def trial(parts, weights):
        scores = [combine({s: parts[s][i] for s in SOURCES}, weights, len(rows))[0] for i, rows in enumerate(eligible)]
        return mean_ndcg(ids, eligible, scores, targets, k)

    for neighbors, floor in product(grid["neighbors"], grid["min_similarity"]):
        graph = gr.build(index, weight, neighbors, floor)
        for damping in grid["damping"]:
            ppr = standard(np.round(gr.pagerank(graph, start, damping), 12))
            for weights in choices:
                log["graph"].append({"neighbors": neighbors, "min_similarity": floor, "damping": damping,
                                     "weights": weights, "ndcg": trial(base | {"ppr": ppr}, weights)})
    best = max(log["graph"], key=lambda t: t["ndcg"])
    without = [{"weights": w, "ndcg": trial(base, w)} for w in weight_grid(grid["weight_step"], 0) if w["ppr"] == 0]
    log["without_graph"] = without
    return {
        "params": {
            "collaborative": {k_: best_cf[k_] for k_ in ("shrinkage", "min_support")},
            "graph": {k_: best[k_] for k_ in ("neighbors", "min_similarity", "damping")},
            "hybrid": {"weights": best["weights"]},
        },
        "without_graph": max(without, key=lambda t: t["ndcg"])["weights"],
        "log": log,
    }


def example_users(per_user: pd.DataFrame, method: str = "graph") -> list[int]:
    """The worst, middle and best person for one method, so examples are not hand-picked."""
    lines = per_user[per_user["method"] == method].sort_values(["ndcg", "user"])["user"].to_numpy()
    return [int(lines[0]), int(lines[len(lines) // 2]), int(lines[-1])]


__all__ = ["METHODS", "compare", "run", "summarize", "tune"]
