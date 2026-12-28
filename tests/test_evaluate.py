import numpy as np
import pandas as pd
import pytest

from src import config, evaluate, features, policy, recommend
from src.recommend import METHODS


def one(ranked, targets, k=10):
    """NDCG for a single list, through the batch function."""
    hits = np.isin(np.asarray(ranked)[:k], targets)[None, :].astype(float)
    return evaluate.ndcg(hits, np.array([len(targets)]), k)[0]


def test_ndcg_by_hand():
    targets = np.array([1, 2, 3])
    gain, ideal = 1 / np.log2(3) + 1 / np.log2(5), 1 + 1 / np.log2(3) + 1 / np.log2(4)
    assert one([9, 1, 8, 2], targets) == pytest.approx(gain / ideal)
    assert one([1, 2, 3], targets) == pytest.approx(1)
    assert one([7, 8], targets) == 0
    assert one(np.arange(10), np.arange(50)) == pytest.approx(1)


def test_ndcg_matches_scikit_learn():
    from sklearn.metrics import ndcg_score

    rng = np.random.default_rng(1)
    for _ in range(20):
        scores, targets = rng.permutation(30).astype(float), rng.choice(30, 6, replace=False)
        truth = np.isin(np.arange(30), targets).astype(int)
        assert one(np.argsort(-scores), targets) == pytest.approx(ndcg_score([truth], [scores], k=10))


def test_recall_by_hand():
    hits = np.array([[1, 1, 0], [0, 0, 0]], dtype=float)
    assert evaluate.recall(hits, np.array([4, 2])).tolist() == [0.5, 0]


def test_diversity_by_hand():
    vectors = np.array([[1, 0], [1, 0], [0, 1]], dtype=np.float32)
    assert evaluate.diversity(np.array([[0, 1]]), vectors)[0] == 0
    assert evaluate.diversity(np.array([[0, 1, 2]]), vectors)[0] == pytest.approx(2 / 3)


def test_novelty_by_hand():
    assert np.allclose(evaluate.surprise(np.array([3, 0, 1])), [-np.log2(4 / 7), -np.log2(1 / 7), -np.log2(2 / 7)])


def test_coverage_and_exposure():
    assert evaluate.coverage([[0, 1], [1, 2]], 12) == 0.25
    shares = evaluate.exposure([[0, 50], [99, 98]], np.arange(100) / 100)
    assert shares["Top 1%"] == 0.25 and shares["Bottom 50%"] == 0.75 and sum(shares.values()) == pytest.approx(1)


def test_bootstrap_is_paired_repeatable_and_sensible():
    rng = np.random.default_rng(3)
    base = rng.normal(1, 1, 400)
    rows = [{"user": u, "method": m, **dict.fromkeys(evaluate.PER_USER, v)}
            for m, shift in (("a", 0.1), ("b", 0.0)) for u, v in enumerate(base + shift)]
    first, second = (evaluate.Bootstrap(pd.DataFrame(rows), 3000, 42) for _ in range(2))
    alone = first.interval("ndcg", "a")
    assert alone == second.interval("ndcg", "a")
    assert (alone["high"] - alone["low"]) / 2 == pytest.approx(1.96 * base.std() / 20, rel=0.08)
    gap = first.interval("ndcg", "a", minus="b")   # a constant shift has no sampling error when paired
    assert gap["mean"] == pytest.approx(0.1) and gap["high"] - gap["low"] < 1e-9


@pytest.mark.parametrize("low, high, expected", [
    (0.01, 0.05, "better"), (-0.05, -0.01, "worse"), (-0.015, -0.01, "worse, within margin"),
    (-0.01, 0.03, "maintained"), (-0.05, 0.03, "inconclusive"),
])
def test_verdict(low, high, expected):
    assert evaluate.verdict(low, high, margin=0.02) == expected


def test_weight_grid():
    grid = evaluate.weight_grid(0.25, 0.25)
    assert len(grid) == 10 and all(sum(w.values()) == 1 and w["ppr"] >= 0.25 for w in grid)


def test_full_run(model, cases):
    listed, _ = cases
    table = evaluate.run(model, listed, METHODS, 10, 0.2)
    assert len(table) == len(listed) * len(METHODS)
    by_user = {c.user: c for c in listed}
    for line in table.itertuples():
        case = by_user[line.user]
        shown = set(model.ids[line.rows].tolist())
        assert len(shown) == 10 and not shown & set(case.seen)
        found = len(shown & set(case.targets))
        assert line.hit_rate == (found > 0) and line.recall == pytest.approx(found / len(case.targets))
        assert line.ndcg == pytest.approx(one(model.ids[line.rows], case.targets))
        assert line.genre_gap >= -1e-9
    summary = evaluate.summarize(table, evaluate.Bootstrap(table, 200, 42), model.features)
    assert summary["graph"]["ndcg"]["low"] <= summary["graph"]["ndcg"]["mean"] <= summary["graph"]["ndcg"]["high"]


def test_batches_do_not_change_results(model, cases, monkeypatch):
    whole = evaluate.run(model, cases[0], METHODS, 10, 0.2).sort_values(["user", "method"])
    monkeypatch.setattr(evaluate, "BATCH", 2)
    split = evaluate.run(model, cases[0], METHODS, 10, 0.2).sort_values(["user", "method"])
    assert [r.tolist() for r in whole["rows"]] == [r.tolist() for r in split["rows"]]


def test_tuning_agrees_with_the_benchmark(fitted, cases, cfg):
    """The winning score found while tuning is the score the finished model gets."""
    shared = features.shared_likes(fitted.likes)
    result = evaluate.tune(fitted, cases[0], shared, cfg, say=lambda *_: None)
    params, log = result["params"], result["log"]
    assert params["hybrid"]["weights"]["ppr"] >= 0.25 and result["without_graph"]["weights"]["ppr"] == 0
    final = recommend.fit(fitted, config.merge(cfg, params), shared)
    table = evaluate.run(final, cases[0], ["collaborative", "ease", "graph", "calibrated"], 10, 0.2).groupby("method")["ndcg"].mean()
    allowed = [t["ndcg"] for t in log["blend"] if t["weights"]["ppr"] >= 0.25]
    assert table["graph"] == pytest.approx(max(allowed), abs=1e-6)
    assert table["ease"] == pytest.approx(max(t["ndcg"] for t in log["ease"]), abs=1e-6)
    assert table["collaborative"] == pytest.approx(max(t["ndcg"] for t in log["collaborative"]), abs=1e-6)
    curve = {t["strength"]: t["ndcg"] for t in log["calibration"]}
    assert table["calibrated"] == pytest.approx(curve[params["calibration"]["strength"]], abs=1e-6)


def test_editorial_slots():
    ranked = np.arange(10)
    out = policy.insert(ranked, np.array([3, 50, 51, 52]), [3, 6], np.array([51]))
    assert out.tolist() == [0, 1, 50, 2, 3, 52, 4, 5, 6, 7]
    assert policy.insert(ranked, np.array([3]), [3], np.array([])).tolist() == ranked.tolist()
