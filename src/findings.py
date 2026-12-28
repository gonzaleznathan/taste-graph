"""Sentences and tables built from the saved benchmark, so the words always match the numbers."""

import pandas as pd

from src.recommend import METHODS

SAMPLE_NOTE = """
**Why two groups of people.** Most MovieLens users do all their rating in a short burst, so few appear on both sides of a date.
*Returning* people had likes before the period; their earlier likes are the input. *New* people first appear during it;
their first five likes are the input and only later likes are scored. No model sees anything from after the period begins,
apart from those inputs.
"""

DEFINITIONS = """
**Relevance**, higher is better, averaged over people

- **NDCG@10:** credit for each later-liked film in the ten, with more credit near the top. 1 is a perfect list.
- **Recall@10:** share of a person's later likes that appear in the ten. Many people have over ten, so 1 is often impossible.
- **Hit rate@10:** share of people with at least one later-liked film in the ten.

**Discovery and fit**

- **Coverage:** share of the catalog recommended to at least one person. It grows with the number of people, so compare methods only within a group.
- **Novelty:** −log₂ of a film's share of all likes, after adding one like to every film. One more bit means half as popular.
- **Diversity:** mean of 1 − cosine similarity between descriptions in a list. The semantic method selects for similar descriptions,
  so it scores low here by design.
- **Tail share:** share of recommendations outside the most-liked 20% of films.
- **Genre gap:** KL divergence from the genre mix of a person's liked films to the mix of their list. 0 is a perfect match, so lower is closer.

**Intervals** are 95% percentile bootstraps over people. They do not cover the choice of dataset, dates or settings.
"""

LIMITS = """
**Limits**

- Ratings are not viewing. There is no record of what was shown, played, finished or abandoned.
- MovieLens users chose to join a film-rating site. They are not a sample of streaming customers.
- People rate well-known films first, and MovieLens itself suggests what to rate. Both favor popularity and the methods that learn from likes.
- A film nobody rated is unknown, not disliked, so good suggestions of obscure films earn nothing.
- Only films with enough likes before the period can be recommended. New releases are out of reach.
- The language model was trained on text written after some of these dates, which could slightly help the semantic and graph methods.
- This is not an online test. It cannot show that any method would change what people watch.
"""


def gap(block: dict, other: str, metric: str, method: str = "graph") -> dict:
    return next(d for d in block["differences"] if d["method"] == method and d["other"] == other and d["metric"] == metric)


SAID = {
    "better": "higher, and the interval excludes zero",
    "worse": "lower, by an amount that could exceed the margin set in advance",
    "worse, within margin": "lower, but by less than the margin set in advance",
    "maintained": "close enough to call relevance maintained",
    "inconclusive": "too uncertain to call relevance maintained",
}


def headline(data: dict) -> list[str]:
    """Answer the research question from the test period, all people."""
    block = data["stages"]["test"]["cohorts"]["all"]
    m, graph = block["methods"], block["methods"]["graph"]
    d = gap(block, "ease", "ndcg")
    lines = [f"**Relevance against EASE, the main comparison:** NDCG@10 {graph['ndcg']['mean']:.3f} against {m['ease']['ndcg']['mean']:.3f}. "
             f"Difference {signed(d['mean'], 4)} ({signed(d['low'], 4)} to {signed(d['high'], 4)}): {SAID[d['verdict']]}."]
    parts = [(name, gap(data["stages"]["test"]["cohorts"][name], "ease", "ndcg")) for name in ("new", "returning")]
    lines.append("**By group, against EASE:** " + "; ".join(
        f"{signed(x['mean'], 4)} for {name} people ({signed(x['low'], 4)} to {signed(x['high'], 4)})" for name, x in parts) + ".")
    others = [(METHODS[o], gap(block, o, "ndcg")) for o in ("collaborative", "popularity", "semantic")]
    lines.append("**Relevance against the simpler methods:** " + "; ".join(
        f"{signed(x['mean'])} against {name} ({signed(x['low'])} to {signed(x['high'])})" for name, x in others) + ".")
    new = gap(block, "ease", "novelty")
    lines.append(f"**Discovery against EASE:** coverage {graph['coverage']:.1%} against {m['ease']['coverage']:.1%}, "
                 f"novelty {signed(new['mean'], 2)} bits ({signed(new['low'], 2)} to {signed(new['high'], 2)}). "
                 f"{known(graph):.0%} of the hybrid's picks are among the most-liked 5% of films, against {known(m['ease']):.0%} for EASE.")
    c, loss = m["calibrated"], gap(block, "graph", "ndcg", "calibrated")
    lines.append(f"**Calibration:** genre gap {c['genre_gap']['mean']:.3f} against {graph['genre_gap']['mean']:.3f} without it, "
                 f"for an NDCG@10 change of {signed(loss['mean'], 4)} ({signed(loss['low'], 4)} to {signed(loss['high'], 4)}).")
    return lines


def known(method: dict) -> float:
    return method["exposure"]["Top 1%"] + method["exposure"]["1 to 5%"]


def signed(value: float, places: int = 3) -> str:
    return f"{value:+.{places}f}".replace("-", "−")


LABELS = {"ndcg": "NDCG@10", "recall": "Recall@10", "hit_rate": "Hit rate@10", "diversity": "Diversity",
          "novelty": "Novelty (bits)", "tail_share": "Tail share", "genre_gap": "Genre gap"}


def differences(block: dict, method: str) -> pd.DataFrame:
    return pd.DataFrame([{
        "Against": METHODS[d["other"]], "Metric": LABELS[d["metric"]], "Difference": signed(d["mean"], 4),
        "95% interval": f"{signed(d['low'], 4)} to {signed(d['high'], 4)}", "Relevance": d.get("verdict", "").capitalize(),
    } for d in sorted(block["differences"], key=lambda d: d["other"] != "ease") if d["method"] == method])   # EASE first


VARIANTS = {"graph": "Graph hybrid", "text_graph": "Graph hybrid, description links only", "ppr_only": "PageRank alone",
            "no_graph": "Best blend without PageRank"}


def ablation(block: dict) -> pd.DataFrame:
    rows = []
    for name, m in block["methods"].items():
        d = None if name == "graph" else gap(block, name, "ndcg")
        rows.append({
            "Version": VARIANTS[name], "NDCG@10": f"{m['ndcg']['mean']:.3f}", "Coverage": f"{m['coverage']:.1%}",
            "Novelty (bits)": f"{m['novelty']['mean']:.2f}",
            "Hybrid minus this, NDCG@10": f"{signed(d['mean'], 4)} ({signed(d['low'], 4)} to {signed(d['high'], 4)})" if d else "",
        })
    return pd.DataFrame(rows)


def mix(weights: dict) -> str:
    return ", ".join(f"{name} {weights[k]:.1%}".replace(".0%", "%")
                     for k, name in (("ppr", "PageRank"), ("ease", "EASE"), ("semantic", "semantic")) if weights[k])


def ablation_note(data: dict) -> str:
    weights = data["settings"]["hybrid"]["weights"]
    text = f"Weights chosen on validation: {mix(weights)}. Without PageRank: {mix(data['without_graph']['weights'])}."
    if weights["ppr"] <= 0.25:
        text += " PageRank got the smallest weight the search allowed, so relevance alone gives little reason to include the graph."
    return text


def policy_table(policy: dict) -> pd.DataFrame:
    rows = []
    for count, m in policy["summary"].items():
        d = next((d for d in policy["differences"] if d["method"] == count and d["metric"] == "ndcg"), None)
        rows.append({
            "Editorial slots": int(count), "NDCG@10": f"{m['ndcg']['mean']:.3f}",
            "Change": f"{signed(d['mean'])} ({signed(d['low'])} to {signed(d['high'])})" if d else "",
            "Diversity": f"{m['diversity']['mean']:.3f}", "Tail share": f"{m['tail_share']['mean']:.0%}", "Coverage": f"{m['coverage']:.1%}",
        })
    return pd.DataFrame(rows)


def policy_note(policy: dict) -> str:
    base, one = policy["summary"]["0"], policy["summary"]["1"]
    loss = 1 - one["ndcg"]["mean"] / base["ndcg"]["mean"]
    text = (f"**Reading:** one slot costs about {loss:.0%} of offline relevance and moves tail share from "
            f"{base['tail_share']['mean']:.0%} to {one['tail_share']['mean']:.0%}. ")
    if one["coverage"] < base["coverage"]:
        text += "Coverage falls, because everyone gets the same few picks in place of varied ones. "
    return text + ("This is how the ranking responds to a rule, not a measured effect on viewers. Few people had the chance to rate these films, "
                   "so offline relevance probably overstates the cost. More data is needed before using fixed slots: "
                   "a small randomized test on one slot would be the next step.")
