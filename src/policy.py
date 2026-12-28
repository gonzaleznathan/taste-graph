"""What happens offline if some of the ten slots go to an editorial list instead? Not an A/B test."""

import numpy as np
import pandas as pd

from src import evaluate
from src.recommend import Model


def editorial_list(model: Model, settings: dict, head: float) -> np.ndarray:
    """A stand-in for a curator: well-rated films outside the head, best first. Training data only."""
    movies = model.features.movies
    place = evaluate.popularity_rank_share(model.features)
    fits = (place >= head) & (movies["likes"] >= settings["min_likes"]) & (movies["mean_rating"] >= settings["min_mean_rating"])
    rows = np.flatnonzero(fits)
    order = np.lexsort((model.ids[rows], -movies["likes"].to_numpy()[rows], -movies["mean_rating"].to_numpy()[rows]))
    return rows[order][: settings["list_size"]]


def insert(ranked: np.ndarray, picks: np.ndarray, slots: list[int], blocked: np.ndarray) -> np.ndarray:
    """Put the next unused pick into each slot (1 = first place). Length is kept and nothing repeats."""
    usable = [p for p in picks if p not in set(ranked.tolist()) and p not in set(blocked.tolist())]
    out = ranked.tolist()
    for slot, pick in zip(sorted(slots), usable, strict=False):
        out.insert(slot - 1, pick)
    return np.array(out[: len(ranked)], dtype=np.int64)


def simulate(model: Model, cases: list, base: pd.DataFrame, cfg: dict) -> dict:
    """Zero to three editorial slots in the graph hybrid list, compared with the unmodified list."""
    ev, settings = cfg["evaluation"], cfg["policy"]
    picks = editorial_list(model, settings, ev["head_share"])
    base = base[base["method"] == "graph"]
    runs, out = [base.assign(method="0")], {}
    for count in range(1, len(settings["slots"]) + 1):
        slots = settings["slots"][:count]

        def change(rows, case, slots=slots):
            return insert(rows, picks, slots, np.union1d(model.features.rows(case.seen), model.features.rows(case.seeds)))

        runs.append(evaluate.run(model, cases, ["graph"], ev["k"], ev["head_share"], change=change).assign(method=str(count)))
    table = pd.concat(runs, ignore_index=True)
    out["summary"] = evaluate.summarize(table, model.features, ev["bootstrap"], cfg["seed"])
    out["differences"] = [
        line for count in range(1, len(runs))
        for line in evaluate.compare(table, str(count), ["0"], ev["bootstrap"], cfg["seed"], ev["relevance_margin"])
    ]
    out["editorial"] = model.features.movies["title"].to_numpy()[picks].tolist()
    out["slots"] = settings["slots"]
    return out
