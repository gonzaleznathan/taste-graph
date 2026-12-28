import networkx as nx
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from src import features, recommend
from src import graph as gr
from src.recommend import METHODS


def test_tags_are_cleaned_and_one_vote_each():
    tags = pd.DataFrame({"userId": [1, 1, 2, 3], "movieId": [5, 5, 5, 5], "tag": ["Dark  Comedy", "dark comedy", "noir", "NOIR"]})
    assert features.aggregate_tags(tags, 10) == {5: ["noir", "dark comedy"]}
    assert features.aggregate_tags(tags, 1) == {5: ["noir"]}
    assert features.aggregate_tags(tags.head(0), 10) == {}


def test_features_use_training_only(dataset, fitted, split):
    train = dataset.ratings[dataset.ratings["timestamp"] < split[0]]
    assert fitted.movies["likes"].sum() == train["liked"].sum()
    assert set(fitted.ids) == set(train["movieId"])
    assert fitted.fitted["last_rating"] < split[0]


def test_colikes_match_a_direct_count(dataset, fitted, split):
    train = dataset.ratings[(dataset.ratings["timestamp"] < split[0]) & dataset.ratings["liked"]]
    fans = train.groupby("movieId")["userId"].apply(set)
    for a, b in [(0, 3), (1, 4), (2, 10)]:
        both = len(fans[fitted.ids[a]] & fans[fitted.ids[b]])
        assert fitted.colikes[a, b] == (both if both >= 2 else 0)
    assert fitted.colikes.diagonal().sum() == 0


def test_graph_is_small_undirected_and_above_the_floor(fitted):
    index, weight = gr.nearest(fitted.embeddings, 5)
    graph = gr.build(index, weight, 5, 0.4)
    assert (graph != graph.T).nnz == 0
    assert graph.diagonal().sum() == 0
    assert graph.data.min() >= 0.4
    assert graph.nnz <= 2 * 5 * len(fitted.ids)


def test_nearest_matches_brute_force(fitted):
    index, _ = gr.nearest(fitted.embeddings, 4, chunk=7)
    close = np.round((fitted.embeddings @ fitted.embeddings.T).astype(float), 6)
    np.fill_diagonal(close, -9)
    for i, row in enumerate(close):
        assert index[i].tolist() == np.lexsort((np.arange(len(row)), -row))[:4].tolist()


@pytest.mark.parametrize("damping", [0.5, 0.85])
def test_pagerank_matches_networkx(model, damping):
    start = recommend.seed_matrix([np.array([0, 4]), np.array([7])], len(model.ids))
    ours = gr.pagerank(model.graph, start, damping)
    network = nx.from_scipy_sparse_array(model.graph)
    for row, restart in zip(ours, start, strict=True):
        theirs = nx.pagerank(network, alpha=damping, personalization=dict(enumerate(restart)), tol=1e-12, max_iter=500)
        assert np.allclose(row, [theirs[i] for i in range(len(row))], atol=1e-8)


def test_pagerank_with_an_isolated_seed():
    graph = sp.csr_matrix(np.array([[0, 1, 0], [1, 0, 0], [0, 0, 0]], dtype=float))
    assert np.allclose(gr.pagerank(graph, np.array([[0.0, 0.0, 1.0]]), 0.85), [[0, 0, 1]])


def test_communities_repeat_and_are_ordered(model):
    again = gr.communities(model.graph, 1.0, 42)
    assert np.array_equal(again, model.community)
    sizes = np.bincount(model.community)
    assert (np.diff(sizes) <= 0).all() and len(model.community_names) == len(sizes)


@pytest.mark.parametrize("method", METHODS)
def test_lists_are_unique_unseen_and_repeatable(model, method):
    liked, disliked, seen = [1, 4, 7], [2], [10, 13]
    result = recommend.recommend(model, method, liked, disliked, seen, dislike_penalty=0.5)
    ids = model.ids[result.rows].tolist()
    assert len(ids) == len(set(ids)) == 10
    assert not set(ids) & {*liked, *disliked, *seen}
    assert (np.diff(result.scores) <= 0).all()
    again = recommend.recommend(model, method, liked[::-1], disliked, seen, dislike_penalty=0.5)
    assert again.rows.tolist() == result.rows.tolist()


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("liked", [[], [987654]])
def test_cold_start_is_the_popularity_list(model, method, liked):
    result = recommend.recommend(model, method, liked)
    assert result.rows.tolist() == recommend.recommend(model, "popularity", []).rows.tolist()
    assert (result.fallback is None) == (method == "popularity")


def test_batch_and_single_agree(model):
    people = [np.array([0, 3]), np.array([5]), np.array([8, 9, 11])]
    together = recommend.signals(model, people)
    for i, rows in enumerate(people):
        for name, values in recommend.signals(model, [rows]).items():
            assert np.allclose(values[0], together[name][i], atol=1e-6)


def test_ties_go_to_the_lower_id():
    assert recommend.top(np.array([10, 20, 30, 40]), np.array([1.0, 2.0, 2.0, 1.0]), 3).tolist() == [1, 2, 0]


def test_popularity_breaks_ties_by_mean_rating(model):
    order = recommend.recommend(model, "popularity", []).rows
    table = model.features.movies.iloc[order]
    keys = list(zip(-table["likes"], -table["mean_rating"].round(5), table["movieId"], strict=True))
    assert keys == sorted(keys)


def test_blend_reweights_when_a_source_is_silent():
    parts = {"ppr": np.array([0.1, 0.2, 0.3]), "collaborative": np.zeros(3), "semantic": np.array([3.0, 2.0, 1.0])}
    scores, used = recommend.blend(parts, {"ppr": 0.5, "collaborative": 0.25, "semantic": 0.25})
    assert used == ["ppr", "semantic"]
    assert np.allclose(scores, np.array([0, 0.5, 1]) * 2 / 3 + np.array([1, 0.5, 0]) / 3)


def test_shrinkage_and_support(fitted):
    loose, tight = (recommend.collaborative_similarity(fitted, s, 2) for s in (0, 50))
    assert loose.nnz == tight.nnz and tight.data.max() < loose.data.max() <= 1 + 1e-9
    assert recommend.collaborative_similarity(fitted, 0, 4).nnz < loose.nnz


def test_dislikes_push_similar_films_down(model):
    space = [i for i in range(1, 45, 3)]
    ghosts = {i for i in range(3, 45, 3)}
    plain = recommend.recommend(model, "semantic", [space[0], 3], n=20)
    pushed = recommend.recommend(model, "semantic", [space[0], 3], [6], n=20, dislike_penalty=1.0)
    count = lambda r: len(ghosts & set(model.ids[r.rows][:8].tolist()))  # noqa: E731
    assert count(pushed) < count(plain)


@pytest.mark.parametrize("method", METHODS)
def test_every_result_has_a_reason(model, method):
    seeds = model.features.rows([1, 4])
    for row in recommend.recommend(model, method, [1, 4]).rows:
        reason = recommend.explain(model, method, int(row), seeds)
        assert reason.endswith(".") and ".." not in reason and len(reason) > 15


def test_saved_model_gives_the_same_lists(model, tmp_path):
    recommend.save(model, tmp_path, {"data_checksum": "x"})
    loaded, meta = recommend.restore(tmp_path)
    assert meta["data_checksum"] == "x"
    assert loaded.features.movies["tags"].tolist() == model.features.movies["tags"].tolist()
    for method in METHODS:
        first, second = (recommend.recommend(m, method, [1, 4, 7]) for m in (model, loaded))
        assert first.rows.tolist() == second.rows.tolist()


def test_swearing_stays_off_the_screen():
    assert recommend.visible_tags(["mindfuck", "twist ending"]) == ["twist ending"]
