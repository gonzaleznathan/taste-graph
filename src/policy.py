"""What happens offline if some of the ten slots go to an editorial list instead? Not an A/B test."""

import numpy as np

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
    unusable = {*ranked.tolist(), *blocked.tolist()}
    usable = [p for p in picks.tolist() if p not in unusable]
    out = ranked.tolist()
    for slot, pick in zip(sorted(slots), usable, strict=False):
        out.insert(slot - 1, pick)
    return np.array(out[: len(ranked)], dtype=np.int64)


def simulate(model: Model, cases: list, cfg: dict) -> dict:
    """Zero to three editorial slots in the graph hybrid list, on the same people."""
    import pandas as pd

    ev, settings = cfg["evaluation"], cfg["policy"]
    picks = editorial_list(model, settings, ev["head_share"])
    runs = []
    for count in range(len(settings["slots"]) + 1):
        def change(rows, blocked, slots=settings["slots"][:count]):
            return np.stack([insert(line, picks, slots, b) for line, b in zip(rows, blocked, strict=True)])

        runs.append(evaluate.run(model, cases, ["graph"], ev["k"], ev["head_share"], change=change).assign(method=str(count)))
    table = pd.concat(runs, ignore_index=True)
    boot = evaluate.Bootstrap(table, ev["bootstrap"], cfg["seed"])
    return {
        "people": len(cases),
        "summary": evaluate.summarize(table, boot, model.features),
        "differences": [d for n in range(1, len(runs)) for d in evaluate.compare(boot, str(n), ["0"], ev["relevance_margin"])],
        "editorial": model.features.movies["title"].to_numpy()[picks].tolist(),
        "slots": settings["slots"],
    }
