"""Offline evaluation: metrics, tuning on validation, and paired uncertainty."""

from concurrent.futures import ThreadPoolExecutor
from itertools import product

import numpy as np
import pandas as pd

from src import config, recommend
from src import graph as gr
from src.data import Case
from src.features import Features
from src.recommend import SOURCES, Model, blend, genre_gap, genre_mix, open_films, rank, scale, signals, top

PER_USER = ("ndcg", "recall", "hit_rate", "diversity", "novelty", "tail_share", "genre_gap")
BUCKETS = [("Top 1%", 0.01), ("1 to 5%", 0.05), ("5 to 20%", 0.20), ("20 to 50%", 0.50), ("Bottom 50%", 1.0)]
BATCH = 500
WORKERS = 5


# Metrics. Films a person never rated are unknown, not disliked: they simply earn nothing.

def ndcg(hits: np.ndarray, targets: np.ndarray, k: int) -> np.ndarray:
    """`hits` has one row per person and one column per place in the list. `targets` counts later likes."""
    worth = 1 / np.log2(np.arange(2, k + 2))
    ideal = np.concatenate([[0], np.cumsum(worth)])[np.minimum(targets, k)]
    return np.divide(hits[:, :k] @ worth[: hits.shape[1]], ideal, out=np.zeros(len(hits)), where=ideal > 0)


def recall(hits: np.ndarray, targets: np.ndarray) -> np.ndarray:
    return np.divide(hits.sum(axis=1), targets, out=np.zeros(len(hits)), where=targets > 0)


def diversity(rows: np.ndarray, embeddings: np.ndarray) -> np.ndarray:
    """Mean of 1 - cosine similarity over every pair in each list."""
    n = rows.shape[1]
    if n < 2:
        return np.zeros(len(rows))
    vectors = embeddings[rows]
    close = vectors @ vectors.transpose(0, 2, 1)
    a, b = np.triu_indices(n, 1)
    return 1 - close[:, a, b].mean(axis=1, dtype=np.float64)


def surprise(likes: np.ndarray) -> np.ndarray:
    """Novelty in bits: -log2 of a film's share of all training likes, with one added to every film."""
    return -np.log2((likes + 1) / (likes.sum() + len(likes)))


def popularity_rank_share(features: Features) -> np.ndarray:
    """0 for the most-liked film, approaching 1 for the least-liked. Ties go to the lower movieId."""
    order = np.lexsort((features.ids, -features.movies["likes"].to_numpy()))
    place = np.empty(len(order))
    place[order] = np.arange(len(order)) / len(order)
    return place


def marks(n: int, rows: list[np.ndarray]) -> np.ndarray:
    """True where a person's row list includes a film."""
    return ~open_films(n, rows)


def run(model: Model, cases: list[Case], methods, k: int, head: float, weights: dict | None = None, change=None) -> pd.DataFrame:
    """One line per person and method. `change(rows, seen, method)` may edit the lists, for the policy simulation."""
    f, n = model.features, len(model.ids)
    novelty, place = surprise(f.movies["likes"].to_numpy()), popularity_rank_share(f)
    wanted = {"graph": SOURCES, "calibrated": SOURCES}
    wanted = {s for m in methods for s in wanted.get(m, (m,))}
    tables = []
    for start in range(0, len(cases), BATCH):
        group = cases[start : start + BATCH]
        seeds, seen, targets = ([f.rows(getattr(c, part)) for c in group] for part in ("seeds", "seen", "targets"))
        blocked = [np.union1d(a, b).astype(np.int64) for a, b in zip(seeds, seen, strict=True)]
        open_, liked = open_films(n, blocked), marks(n, targets)
        raw, sizes, mix = signals(model, seeds, wanted), np.array([len(t) for t in targets]), genre_mix(model, seeds)
        for method in methods:
            rows, _ = rank(model, method, seeds, raw, open_, k, weights=weights)
            if change:
                rows = change(rows, blocked)
            hits = np.take_along_axis(liked, rows, axis=1).astype(float)
            tables.append(pd.DataFrame({
                "user": [c.user for c in group], "cohort": [c.cohort for c in group], "method": method,
                "seeds": [len(s) for s in seeds], "targets": sizes, "rows": list(rows),
                "ndcg": ndcg(hits, sizes, k), "recall": recall(hits, sizes), "hit_rate": hits.max(axis=1),
                "diversity": diversity(rows, f.embeddings), "novelty": novelty[rows].mean(axis=1),
                "tail_share": (place[rows] >= head).mean(axis=1),
                "genre_gap": genre_gap(mix, model.genres[rows].mean(axis=1), model.cfg["calibration"]["smoothing"]),
            }))
    return pd.concat(tables, ignore_index=True)


# Uncertainty

class Bootstrap:
    """Every method and metric resampled over the same people, so differences are paired."""

    def __init__(self, table: pd.DataFrame, times: int, seed: int):
        parts = {m: lines.sort_values("user")[list(PER_USER)].to_numpy(float) for m, lines in table.groupby("method", sort=False)}
        self.methods = list(parts)
        values = np.concatenate(list(parts.values()), axis=1)
        n, rng = len(values), np.random.default_rng(seed)
        self.mean = values.mean(axis=0)
        self.draws = np.stack([np.bincount(rng.integers(0, n, n), minlength=n) @ values / n for _ in range(times)])

    def column(self, method: str, metric: str) -> int:
        return self.methods.index(method) * len(PER_USER) + PER_USER.index(metric)

    def interval(self, metric: str, method: str, minus: str | None = None) -> dict:
        """Mean and 95% percentile interval of a method, or of its difference from another."""
        i = self.column(method, metric)
        mean, draws = self.mean[i], self.draws[:, i]
        if minus:
            j = self.column(minus, metric)
            mean, draws = mean - self.mean[j], draws - self.draws[:, j]
        low, high = np.percentile(draws, [2.5, 97.5])
        return {"mean": float(mean), "low": float(low), "high": float(high)}


def coverage(lists, catalog: int) -> float:
    return len(np.unique(np.concatenate([np.asarray(r) for r in lists]))) / catalog


def exposure(lists, place: np.ndarray) -> dict:
    spots = place[np.concatenate([np.asarray(r, dtype=int) for r in lists])]
    out, low = {}, 0.0
    for name, high in BUCKETS:
        out[name] = float(((spots >= low) & (spots < high)).mean())
        low = high
    return out


def summarize(table: pd.DataFrame, boot: Bootstrap, features: Features) -> dict:
    """Metric means with intervals for each method, plus set-level coverage and exposure."""
    place, out = popularity_rank_share(features), {}
    for method, lines in table.groupby("method", sort=False):
        out[method] = {metric: boot.interval(metric, method) for metric in PER_USER}
        out[method]["coverage"] = coverage(lines["rows"], len(features.ids))
        out[method]["exposure"] = exposure(lines["rows"], place)
    return out


def compare(boot: Bootstrap, method: str, others, margin: float) -> list[dict]:
    """Paired differences (method minus other), with a relevance verdict for NDCG."""
    out = []
    for other, metric in product(others, PER_USER):
        line = {"method": method, "other": other, "metric": metric, **boot.interval(metric, method, minus=other)}
        if metric == "ndcg":
            line["margin"] = margin * boot.interval(metric, other)["mean"]
            line["verdict"] = verdict(line["low"], line["high"], line["margin"])
        out.append(line)
    return out


def verdict(low: float, high: float, margin: float) -> str:
    """Read an NDCG difference against the loss we said in advance would matter."""
    if low > 0:
        return "better"
    if high < 0:
        return "worse, within margin" if low > -margin else "worse"
    return "maintained" if low > -margin else "inconclusive"


# Tuning. Validation cases only.

def weight_grid(step: float, min_ppr: float) -> list[dict]:
    units = round(1 / step)
    grid = [(p, e, units - p - e) for p in range(units + 1) for e in range(units + 1 - p)]
    return [dict(zip(SOURCES, (x * step for x in g), strict=True)) for g in grid if g[0] * step >= min_ppr]


class Bench:
    """Validation people prepared once, so that hundreds of settings can be scored quickly."""

    def __init__(self, features: Features, cases: list[Case], k: int):
        self.k, self.n = k, len(features.ids)
        self.seeds, seen, self.targets = ([features.rows(getattr(c, p)) for c in cases] for p in ("seeds", "seen", "targets"))
        self.blocked = [np.union1d(a, b).astype(np.int64) for a, b in zip(self.seeds, seen, strict=True)]
        self.open = open_films(self.n, self.blocked)
        self.liked = marks(self.n, self.targets)
        self.sizes = np.array([len(t) for t in self.targets])

    def scaled(self, values: np.ndarray, how: str) -> tuple[np.ndarray, np.ndarray]:
        def work(part):
            out, silent = scale(values[part], self.open[part], how)
            return out.astype(np.float32), silent

        parts = self.each(work)
        return np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])

    def each(self, work) -> list:
        """Run `work` on every batch of people, several at a time, keeping their order."""
        with ThreadPoolExecutor(WORKERS) as pool:
            return list(pool.map(work, [slice(i, i + BATCH) for i in range(0, len(self.seeds), BATCH)]))

    def ndcg(self, score_batch) -> float:
        """`score_batch(slice)` returns scores for those people."""
        def work(part):
            rows = top(np.where(self.open[part], score_batch(part), -np.inf), self.k)
            return ndcg(np.take_along_axis(self.liked[part], rows, axis=1).astype(float), self.sizes[part], self.k)

        return float(np.concatenate(self.each(work)).mean())

    def blend(self, parts: dict, weights: dict) -> float:
        return self.ndcg(lambda s: blend({k: (v[s], q[s]) for k, (v, q) in parts.items()}, weights))


def tune(features: Features, cases: list[Case], shared: np.ndarray, cfg: dict, say=print) -> dict:
    """Settings are picked one stage at a time: collaborative, EASE, graph structure, blend, calibration."""
    grid, bench, log = cfg["tuning"], Bench(features, cases, cfg["evaluation"]["k"]), {}
    start = recommend.seed_matrix(bench.seeds, bench.n)

    log["collaborative"] = []
    for shrinkage, neighbors in product(grid["shrinkage"], grid["like_neighbors_cf"]):
        similarity, _ = recommend.fan_similarity(shared, shrinkage, neighbors)
        value = bench.ndcg(lambda s, m=similarity: (start[s] @ m).toarray())
        log["collaborative"].append({"shrinkage": shrinkage, "neighbors": neighbors, "ndcg": value})
    best = max(log["collaborative"], key=lambda t: t["ndcg"])
    chosen = {"collaborative": {k: best[k] for k in ("shrinkage", "neighbors")}}
    say("collaborative", best)

    log["ease"], best = [], None
    for regularization in grid["regularization"]:
        weights = recommend.ease_weights(shared, regularization)
        line = {"regularization": regularization, "ndcg": bench.ndcg(lambda s, m=weights: start[s] @ m)}
        log["ease"].append(line)
        say("ease", line)
        if best is None or line["ndcg"] > best["ndcg"]:
            best, ease = line, weights
        del weights
    chosen["ease"] = {"regularization": best["regularization"]}
    cfg = config.merge(cfg, chosen)

    # Graph structure, judged inside the starting blend because that is how it will be used.
    model = recommend.fit(features, cfg, shared, ease, groups=False)
    raw = signals(model, bench.seeds, ("ease", "semantic"))
    parts, begin, log["graph"], best = {s: bench.scaled(raw[s], "zscore") for s in raw}, start.toarray().astype(np.float32), [], None
    for neighbors in grid["like_neighbors"]:
        links = recommend.like_graph(model.similarity, neighbors)
        for share, damping in product(grid["like_share"], grid["damping"]):
            if share == 0 and neighbors != grid["like_neighbors"][0]:
                continue   # shared-fan links are unused, so this repeats an earlier setting
            graph = {"like_neighbors": neighbors, "like_share": share, "damping": damping}
            trial = recommend.link_up(features, model.text_links, links, config.merge(cfg, {"graph": graph}))
            reach = gr.pagerank(trial["step"], begin, damping)
            for penalty in grid["popularity_penalty"]:
                ppr = bench.scaled(reach / np.maximum(trial["overall"], 1e-12) ** penalty, "zscore")
                line = graph | {"popularity_penalty": penalty, "ndcg": bench.blend(parts | {"ppr": ppr}, cfg["hybrid"]["weights"]),
                                "ndcg_alone": bench.ndcg(lambda s, p=ppr: p[0][s])}
                log["graph"].append(line)
                if best is None or line["ndcg"] > best["ndcg"]:
                    best, kept = line, reach / np.maximum(trial["overall"], 1e-12) ** penalty
        say("graph so far", best)
    chosen["graph"] = {k: best[k] for k in ("like_neighbors", "like_share", "damping", "popularity_penalty")}
    raw["ppr"] = kept

    log["blend"] = []
    for how in ("zscore", "percentile"):
        parts = {s: bench.scaled(raw[s], how) for s in SOURCES}
        for weights in weight_grid(grid["weight_step"], 0):
            log["blend"].append({"scaling": how, "weights": weights, "ndcg": bench.blend(parts, weights)})
    allowed = [t for t in log["blend"] if t["weights"]["ppr"] >= grid["min_ppr_weight"]]
    best = max(allowed, key=lambda t: t["ndcg"])
    chosen["hybrid"] = {k: best[k] for k in ("scaling", "weights")}
    say("blend", best)
    without = max((t for t in log["blend"] if t["weights"]["ppr"] == 0), key=lambda t: t["ndcg"])
    say("best blend without the graph", without)
    say("best blend with no floor", max(log["blend"], key=lambda t: t["ndcg"]))

    # Calibration: the strongest setting that stays inside the allowed loss.
    cfg = config.merge(cfg, chosen)
    model = recommend.fit(features, cfg, shared, ease, groups=False)
    log["calibration"] = calibration_curve(model, bench, raw, [0.0, *grid["calibration"]])
    floor = log["calibration"][0]["ndcg"] * (1 - grid["calibration_loss"])
    inside = [t["strength"] for t in log["calibration"] if t["ndcg"] >= floor]
    chosen["calibration"] = {"strength": max(inside)}
    say("calibration", log["calibration"])
    return {"params": chosen, "without_graph": {k: without[k] for k in ("scaling", "weights")}, "log": log}


def calibration_curve(model: Model, bench: Bench, raw: dict, strengths: list[float]) -> list[dict]:
    smoothing = model.cfg["calibration"]["smoothing"]

    def work(part):
        seeds, mix = bench.seeds[part], genre_mix(model, bench.seeds[part])
        scores, out = recommend.score(model, "graph", {k: v[part] for k, v in raw.items()}, bench.open[part]), []
        for strength in strengths:
            rows = recommend.calibrate(model, seeds, scores, bench.k, strength) if strength else top(scores, bench.k)
            hits = np.take_along_axis(bench.liked[part], rows, axis=1).astype(float)
            out.append([ndcg(hits, bench.sizes[part], bench.k), genre_gap(mix, model.genres[rows].mean(axis=1), smoothing)])
        return np.array(out)

    means = np.concatenate(bench.each(work), axis=2).mean(axis=2)
    return [{"strength": s, "ndcg": float(m[0]), "genre_gap": float(m[1])} for s, m in zip(strengths, means, strict=True)]


def example_users(table: pd.DataFrame, method: str = "graph") -> list[int]:
    """People one tenth, half and nine tenths of the way up one method's scores, so examples are not hand-picked."""
    lines = table[table["method"] == method].sort_values(["ndcg", "user"])["user"].to_numpy()
    return [int(lines[int(share * (len(lines) - 1))]) for share in (0.1, 0.5, 0.9)]
