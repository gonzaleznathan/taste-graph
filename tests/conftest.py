"""A small made-up dataset, built the same way every time. No internet and no model download."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import config, data, features, recommend

THEMES = [("Space", "Sci-Fi|Action", "robots"), ("Love", "Romance|Comedy", "wedding"), ("Ghost", "Horror|Thriller", "haunted")]


def write_fixture(folder: Path) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(7)
    movies, tags, ratings = [], [], []
    for i in range(45):
        word, genres, tag = THEMES[i % 3]
        title = f"{word} Story {i}, The ({1980 + i % 30})"
        movies.append((i + 1, title, "(no genres listed)" if i == 44 else genres))
        if i % 2 == 0:
            tags.append((1, i + 1, f" {tag.upper()} ", 1_000_000 + i))
    # 40 people arrive one after another; each prefers one theme. The first ten return later:
    # five of them during validation and five during the test period.
    for user in range(1, 41):
        films = rng.choice(45, size=18, replace=False)
        for step, film in enumerate(films):
            back = (1_340_000 if user <= 5 else 1_500_000) + user * 1_000
            start = 1_000_000 + user * 10_000 if user > 10 or step < 9 else back
            fan = film % 3 == user % 3
            ratings.append((user, int(film) + 1, 4.5 if fan or rng.random() < 0.3 else 2.0, start + step))
    pd.DataFrame(movies, columns=["movieId", "title", "genres"]).to_csv(folder / "movies.csv", index=False)
    pd.DataFrame(ratings, columns=["userId", "movieId", "rating", "timestamp"]).to_csv(folder / "ratings.csv", index=False)
    pd.DataFrame(tags, columns=["userId", "movieId", "tag", "timestamp"]).to_csv(folder / "tags.csv", index=False)
    return folder


@pytest.fixture(scope="session")
def cfg():
    settings = config.load(tuned=False)
    settings["embedding"]["backend"] = "tfidf"
    settings["embedding"]["tfidf_dims"] = 16
    settings["catalog"]["min_likes"] = 2
    settings["collaborative"] = {"shrinkage": 5, "neighbors": 20}
    settings["ease"] = {"regularization": 5}
    settings["graph"] |= {"neighbors": 5, "like_neighbors": 5}
    settings["tuning"] |= {"shrinkage": [5], "like_neighbors_cf": [20], "regularization": [5, 20], "like_neighbors": [3, 5],
                           "like_share": [0.0, 0.5], "damping": [0.5], "weight_step": 0.25, "calibration": [0.2, 0.6]}
    settings["eligibility"] = {"min_history_likes": 2, "new_user_seeds": 3}
    settings["evaluation"]["bootstrap"] = 200
    return settings


@pytest.fixture(scope="session")
def folder(tmp_path_factory):
    return write_fixture(tmp_path_factory.mktemp("movielens"))


@pytest.fixture(scope="session")
def dataset(folder):
    return data.load(folder)


@pytest.fixture(scope="session")
def split(dataset, cfg):
    return data.cutoffs(dataset.ratings, **cfg["split"])


@pytest.fixture(scope="session")
def fitted(dataset, cfg, split):
    return features.fit(dataset, data.period(dataset.ratings, end=split[0]), data.period(dataset.tags, end=split[0]), cfg)


@pytest.fixture(scope="session")
def model(fitted, cfg):
    return recommend.fit(fitted, cfg)


@pytest.fixture(scope="session")
def cases(dataset, cfg, split, fitted):
    history, window = data.period(dataset.ratings, end=split[0]), data.period(dataset.ratings, *split)
    return data.build_cases(history, window, **cfg["eligibility"], catalog=fitted.ids)
