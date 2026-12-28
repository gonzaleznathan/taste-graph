import numpy as np
import pytest

from src import evaluate, policy
from src.recommend import METHODS


def test_ndcg_by_hand():
    ranked, targets = np.array([9, 1, 8, 2]), np.array([1, 2, 3])
    gain = 1 / np.log2(3) + 1 / np.log2(5)
    ideal = 1 + 1 / np.log2(3) + 1 / np.log2(4)
    assert evaluate.ndcg(ranked, targets, 10) == pytest.approx(gain / ideal)
    assert evaluate.ndcg(np.array([1, 2, 3]), targets, 10) == pytest.approx(1)
    assert evaluate.ndcg(np.array([7, 8]), targets, 10) == 0
    assert evaluate.ndcg(np.arange(10), np.arange(50), 10) == pytest.approx(1)


def test_ndcg_matches_scikit_learn():
    from sklearn.metrics import ndcg_score

    rng = np.random.default_rng(1)
    for _ in range(20):
        scores, targets = rng.permutation(30).astype(float), rng.choice(30, 6, replace=False)
        truth = np.isin(np.arange(30), targets).astype(int)
        assert evaluate.ndcg(np.argsort(-scores), targets, 10) == pytest.approx(ndcg_score([truth], [scores], k=10))


def test_recall_by_hand():
    assert evaluate.recall(np.array([1, 2, 9]), np.array([1, 2, 3, 4]), 10) == 0.5
    assert evaluate.recall(np.array([9, 1]), np.array([1]), 1) == 0


def test_diversity_by_hand():
    vectors = np.array([[1, 0], [1, 0], [0, 1]], dtype=np.float32)
    assert evaluate.diversity(np.array([0, 1]), vectors) == 0
    assert evaluate.diversity(np.array([0, 1, 2]), vectors) == pytest.approx(2 / 3)


def test_novelty_by_hand():
    assert np.allclose(evaluate.surprise(np.array([3, 0, 1])), [-np.log2(4 / 7), -np.log2(1 / 7), -np.log2(2 / 7)])


def test_coverage_and_exposure():
    assert evaluate.coverage([[0, 1], [1, 2]], 12) == 0.25
    shares = evaluate.exposure([[0, 50], [99, 98]], np.arange(100) / 100)
    assert shares["Top 1%"] == 0.25 and shares["Bottom 50%"] == 0.75 and sum(shares.values()) == pytest.approx(1)


def test_interval_is_repeatable_and_sensible():
    values = np.random.default_rng(3).normal(1, 1, 400)
    first, second = (evaluate.interval(values, evaluate.resamples(400, 4000, 42)) for _ in range(2))
    assert first == second
    assert (first["high"] - first["low"]) / 2 == pytest.approx(1.96 * values.std() / 20, rel=0.08)


@pytest.mark.parametrize("low, high, expected", [
    (0.01, 0.05, "better"), (-0.05, -0.01, "worse"), (-0.01, 0.03, "maintained"), (-0.05, 0.03, "inconclusive"),
])
def test_verdict(low, high, expected):
    assert evaluate.verdict(low, high, margin=0.02) == expected


def test_weight_grid():
    grid = evaluate.weight_grid(0.25, 0.25)
    assert len(grid) == 10 and all(sum(w.values()) == 1 and w["ppr"] >= 0.25 for w in grid)


def test_full_run(model, cases, cfg):
    listed, _ = cases
    table = evaluate.run(model, listed, METHODS, 10, 0.2)
    assert len(table) == len(listed) * len(METHODS)
    by_user = {c.user: c for c in listed}
    for line in table.itertuples():
        case = by_user[line.user]
        shown = set(model.ids[line.rows].tolist())
        assert len(shown) == 10 and not shown & set(case.seen)
        assert 0 <= line.ndcg <= 1 and line.hit_rate == (len(shown & set(case.targets)) > 0)
    assert evaluate.run(model, listed, METHODS, 10, 0.2).equals(table)
    summary = evaluate.summarize(table, model.features, 200, 42)
    assert summary["graph"]["ndcg"]["low"] <= summary["graph"]["ndcg"]["mean"] <= summary["graph"]["ndcg"]["high"]


def test_tuning_returns_its_best_option(model, cases, cfg):
    small = cfg | {"tuning": cfg["tuning"] | {"neighbors": [3, 5], "damping": [0.85], "shrinkage": [0, 10]}}
    result = evaluate.tune(model, cases[0], small)
    assert max(t["ndcg"] for t in result["log"]["graph"]) == max(
        t["ndcg"] for t in result["log"]["graph"] if t["weights"] == result["params"]["hybrid"]["weights"])
    assert result["without_graph"]["ppr"] == 0


def test_editorial_slots():
    ranked = np.arange(10)
    out = policy.insert(ranked, np.array([3, 50, 51, 52]), [3, 6], np.array([51]))
    assert out.tolist() == [0, 1, 50, 2, 3, 52, 4, 5, 6, 7]
    assert policy.insert(ranked, np.array([3]), [3], np.array([])).tolist() == ranked.tolist()
