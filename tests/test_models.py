import networkx as nx
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from src import charts, features, recommend, small
from src import graph as gr
from src.recommend import METHODS


@pytest.fixture(scope="module")
def shared(fitted):
    return features.shared_likes(fitted.likes)


# Features

def test_tags_are_cleaned_and_one_vote_each():
    tags = pd.DataFrame({"userId": [1, 1, 2, 3], "movieId": [5, 5, 5, 5], "tag": ["Dark  Comedy", "dark comedy", "noir", "NOIR"]})
    assert features.aggregate_tags(tags, 10) == {5: ["noir", "dark comedy"]}
    assert features.aggregate_tags(tags, 1) == {5: ["noir"]}
    assert features.aggregate_tags(tags.head(0), 10) == {}


def test_features_use_training_only(dataset, fitted, split):
    train = dataset.ratings[dataset.ratings["timestamp"] < split[0]]
    likes = train[train["liked"]].groupby("movieId").size()
    assert set(fitted.ids) == set(likes.index[likes >= 2])
    assert fitted.movies.set_index("movieId")["likes"].to_dict() == likes[likes >= 2].to_dict()
    means = train.groupby("movieId")["rating"].mean()
    assert np.allclose(fitted.movies["mean_rating"], means[fitted.ids])
    assert fitted.fitted["last_rating"] < split[0]


def test_shared_likes_match_a_direct_count(dataset, fitted, split, shared):
    train = dataset.ratings[(dataset.ratings["timestamp"] < split[0]) & dataset.ratings["liked"]]
    fans = train.groupby("movieId")["userId"].apply(set)
    for a, b in [(0, 3), (1, 4), (2, 10), (5, 5)]:
        assert shared[a, b] == len(fans[fitted.ids[a]] & fans[fitted.ids[b]])
    assert np.array_equal(features.shared_likes(fitted.likes, block=7), shared)


# Collaborative and EASE

def test_similarity_by_hand(shared):
    best, counts = recommend.fan_similarity(shared, 5, 1000)
    a, b = best.nonzero()[0][0], best.nonzero()[1][0]
    n = shared[a, b]
    assert best[a, b] == pytest.approx(n / np.sqrt(shared[a, a] * shared[b, b]) * n / (n + 5), rel=1e-5)
    assert counts[a, b] == n and best.diagonal().sum() == 0


def test_keep_strongest():
    matrix = np.array([[0, 5, -7], [1, 0, 2], [3, -4, 0]], dtype=float)
    assert recommend.keep_strongest(matrix, 1).toarray().tolist() == [[0, 0, -7], [0, 0, 2], [0, -4, 0]]
    assert np.array_equal(recommend.keep_strongest(matrix, 9).toarray(), matrix)


def test_ease_equals_ridge_regression_without_self(fitted, shared):
    """EASE column j is ridge regression of film j on all the other films."""
    x, strength = fitted.likes.toarray().astype(float), 5.0
    weights = recommend.ease_weights(shared, strength)
    assert np.all(np.diag(weights) == 0)
    for j in (0, 7, 20):
        others = np.delete(np.arange(x.shape[1]), j)
        a = x[:, others]
        ridge = np.linalg.solve(a.T @ a + strength * np.eye(len(others)), a.T @ x[:, j])
        assert np.allclose(weights[others, j], ridge, atol=1e-5)


def test_block_inverse():
    x = np.random.default_rng(0).random((80, 50))
    gram = np.asfortranarray(x.T @ x + np.eye(50))
    assert np.allclose(recommend.invert(gram.copy(order="F"), block=7) @ gram, np.eye(50), atol=1e-9)


# Graph

def test_text_graph_is_small_undirected_and_above_the_floor(fitted):
    graph = gr.build(*gr.nearest(fitted.embeddings, 5), 5, 0.4)
    assert (graph != graph.T).nnz == 0 and graph.diagonal().sum() == 0
    assert graph.data.min() >= 0.4 and graph.nnz <= 2 * 5 * len(fitted.ids)


def test_like_graph_is_undirected_and_keeps_the_nearest(shared):
    similarity, _ = recommend.fan_similarity(shared, 5, 20)
    graph = recommend.like_graph(similarity, 3)
    assert abs(graph - graph.T).max() < 1e-6 and graph.nnz <= 2 * 3 * graph.shape[0]
    line = similarity[4].toarray().ravel()
    assert set(np.argsort(-line)[:3]) <= set(graph[4].indices)


def test_nearest_matches_brute_force(fitted):
    index, _ = gr.nearest(fitted.embeddings, 4, chunk=7)
    close = np.round((fitted.embeddings @ fitted.embeddings.T).astype(float), 6)
    np.fill_diagonal(close, -9)
    for i, row in enumerate(close):
        assert index[i].tolist() == np.lexsort((np.arange(len(row)), -row))[:4].tolist()


def test_walk_mixes_the_two_kinds_of_link():
    text = sp.csr_matrix(np.array([[0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]], dtype=float))
    likes = sp.csr_matrix(np.array([[0, 0, 2, 0], [0, 0, 0, 0], [2, 0, 0, 0], [0, 0, 0, 0]], dtype=float))
    step = gr.walk(text, likes, 0.75).toarray()
    assert np.allclose(step, [[0, 0.25, 0.75, 0], [1, 0, 0, 0], [1, 0, 0, 0], [0, 0, 0, 1]])
    assert np.allclose(gr.walk(text, likes, 0.0).toarray(), [[0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
    assert np.allclose(gr.walk(text, likes, 1.0).toarray(), [[0, 0, 1, 0], [0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 0, 1]])


@pytest.mark.parametrize("damping", [0.3, 0.8])
def test_pagerank_matches_networkx(model, damping):
    assert np.allclose(np.asarray(model.step.sum(axis=1)).ravel(), 1)
    start = recommend.seed_matrix([np.array([0, 4]), np.array([7]), np.array([2])], len(model.ids)).toarray()
    ours = gr.pagerank(model.step, start, damping, tol=1e-9, workers=2)
    network = nx.from_scipy_sparse_array(model.step, create_using=nx.DiGraph)
    for row, restart in zip(ours, start, strict=True):
        theirs = nx.pagerank(network, alpha=damping, personalization=dict(enumerate(restart)), tol=1e-12, max_iter=500)
        assert np.allclose(row, [theirs[i] for i in range(len(row))], atol=1e-6)


def test_communities_repeat_and_are_ordered(model, fitted, cfg):
    assert np.array_equal(recommend.fit(fitted, cfg).community, model.community)
    sizes = np.bincount(model.community)
    assert (np.diff(sizes) <= 0).all() and len(model.community_names) == len(sizes)


# Ranking

@pytest.mark.parametrize("method", METHODS)
def test_lists_are_unique_unseen_and_repeatable(model, method):
    liked, disliked, seen = [1, 4, 7], [2], [10, 13]
    result = recommend.recommend(model, method, liked, disliked, seen, dislike_penalty=0.5)
    ids = model.ids[result.rows].tolist()
    assert len(ids) == len(set(ids)) == 10
    assert not set(ids) & {*liked, *disliked, *seen}
    if method != "calibrated":   # calibration orders by its own trade-off
        assert (np.diff(result.scores) <= 1e-6).all()
    again = recommend.recommend(model, method, liked[::-1], disliked, seen, dislike_penalty=0.5)
    assert again.rows.tolist() == result.rows.tolist()


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("liked", [[], [987654]])
def test_cold_start_is_the_popularity_list(model, method, liked):
    result = recommend.recommend(model, method, liked)
    assert result.rows.tolist() == recommend.recommend(model, "popularity", []).rows.tolist()
    assert (result.fallback is None) == (method == "popularity")


@pytest.mark.parametrize("method", METHODS)
def test_batch_and_single_agree(model, method):
    people = [np.array([0, 3, 6]), np.array([5, 8]), np.array([8, 9, 11])]
    raw = recommend.signals(model, people)
    rows, _ = recommend.rank(model, method, people, raw, recommend.open_films(len(model.ids), people))
    for i, seeds in enumerate(people):
        assert recommend.recommend(model, method, model.ids[seeds]).rows.tolist() == rows[i].tolist()


def test_ties_go_to_the_lower_id():
    assert recommend.top(np.array([[1.0, 2.0, 2.0, 1.0]]), 3).tolist() == [[1, 2, 0]]


def test_popularity_breaks_ties_by_mean_rating(model):
    table = model.features.movies.iloc[recommend.recommend(model, "popularity", []).rows]
    keys = list(zip(-table["likes"], -(table["mean_rating"] / 10).round(4), table["movieId"], strict=True))
    assert keys == sorted(keys)


def test_scaling():
    values, open_ = np.array([[1.0, 2.0, 3.0, 99.0], [5.0, 5.0, 5.0, 1.0]]), np.array([[1, 1, 1, 0]] * 2, dtype=bool)
    z, silent = recommend.scale(values, open_, "zscore")
    assert np.allclose(z[0, :3], [-1.2247449, 0, 1.2247449]) and silent.tolist() == [False, True] and not z[1].any()
    p, _ = recommend.scale(values, open_, "percentile")
    assert np.allclose(p[0, :3], [0, 0.5, 1])


def test_blend_reweights_when_a_source_is_silent():
    quiet, loud = np.array([True]), np.array([False])
    parts = {"ppr": (np.array([[0.0, 1.0]]), loud), "ease": (np.zeros((1, 2)), quiet), "semantic": (np.array([[1.0, 0.0]]), loud)}
    assert np.allclose(recommend.blend(parts, {"ppr": 0.5, "ease": 0.25, "semantic": 0.25}), [[1 / 3, 2 / 3]])


# Calibration

def test_genre_gap_by_hand():
    wanted, half = np.array([1.0, 0.0]), np.array([0.5, 0.5])
    assert recommend.genre_gap(wanted, wanted, 0.01) == pytest.approx(0)
    assert recommend.genre_gap(wanted, half, 0.01) == pytest.approx(-np.log(0.99 * 0.5 + 0.01))
    assert recommend.genre_gap(np.zeros(2), half, 0.01) == 0


def test_calibration_closes_the_gap_and_zero_changes_nothing(model):
    people = [np.array([0, 1, 2]), np.array([0, 3, 4, 7])]
    raw, open_ = recommend.signals(model, people), recommend.open_films(len(model.ids), people)
    plain, _ = recommend.rank(model, "graph", people, raw, open_)
    same, _ = recommend.rank(model, "calibrated", people, raw, open_, strength=0.0)
    strong, _ = recommend.rank(model, "calibrated", people, raw, open_, strength=0.95)
    assert np.array_equal(plain, same)
    mix = recommend.genre_mix(model, people)
    before, after = (recommend.genre_gap(mix, model.genres[r].mean(axis=1), 0.01) for r in (plain, strong))
    assert (after <= before + 1e-9).all() and after.sum() < before.sum()


def test_dislikes_push_similar_films_down(model):
    ids = model.ids.tolist()
    ghosts = {i for i in range(3, 46, 3) if i in ids}
    liked = [next(i for i in ids if i % 3 == 1), min(ghosts)]
    for method in ("semantic", "graph"):
        plain = recommend.recommend(model, method, liked, n=8)
        pushed = recommend.recommend(model, method, liked, [max(ghosts)], n=8, dislike_penalty=1.0)
        counts = [len(ghosts & set(model.ids[r.rows].tolist())) for r in (pushed, plain)]
        assert counts[0] < counts[1], method


def test_map_labels_add_the_year_only_to_repeated_titles():
    films = pd.DataFrame({"title": ["The Maltese Falcon", "Vertigo", "The Maltese Falcon"],
                          "year": pd.array([1931, 1958, None], dtype="Int64")})
    assert charts.labels(films, [0, 1, 2]) == {0: "The Maltese Falcon (1931)", 1: "Vertigo", 2: "The Maltese Falcon"}


# Reasons and storage

@pytest.mark.parametrize("method", METHODS)
def test_every_result_has_a_reason(model, method):
    seeds = model.features.rows([1, 4])
    for row in recommend.recommend(model, method, [1, 4]).rows:
        reason = recommend.explain(model, method, int(row), seeds)
        assert reason.endswith(".") and ".." not in reason and len(reason) > 15


def test_swearing_stays_off_the_screen():
    assert recommend.visible_tags(["mindfuck", "twist ending"]) == ["twist ending"]


def test_saved_model_gives_the_same_lists(model, tmp_path):
    recommend.save(model, tmp_path, {"data_checksum": "x"})
    loaded, meta = recommend.restore(tmp_path)
    assert meta["data_checksum"] == "x"
    assert loaded.features.movies["tags"].tolist() == model.features.movies["tags"].tolist()
    for method in METHODS:
        first, second = (recommend.recommend(m, method, [1, 4, 7]) for m in (model, loaded))
        assert first.rows.tolist() == second.rows.tolist()


def test_one_byte_weights_stay_close():
    weights = np.random.default_rng(0).normal(0, 0.01, (60, 60)) ** 3 * 1e4
    near = small.expand(*small.squeeze(weights))
    assert np.abs(near - weights).max() < 0.01 * np.abs(weights).max() and np.corrcoef(near.ravel(), weights.ravel())[0, 1] > 0.9999


def test_compact_model_with_every_film_agrees(model, tmp_path):
    small.save(model, tmp_path, len(model.ids), {"fitted_on": {}})
    loaded, meta = small.restore(tmp_path)
    assert meta["films"] == len(model.ids)
    assert abs(loaded.similarity - model.similarity).max() < 1e-5 and abs(loaded.step - model.step).max() < 1e-3
    for method in ("popularity", "collaborative"):
        first, second = (recommend.recommend(m, method, [1, 4, 7]) for m in (model, loaded))
        assert first.rows.tolist() == second.rows.tolist()


def test_compact_model_keeps_the_most_liked(model, tmp_path):
    small.save(model, tmp_path, 20, {"fitted_on": {}})
    loaded, _ = small.restore(tmp_path)
    likes = model.features.movies["likes"]
    assert len(loaded.ids) == 20 and loaded.features.movies["likes"].min() >= likes.nlargest(20).min()
