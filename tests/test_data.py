import numpy as np
import pandas as pd
import pytest

from src import data


@pytest.mark.parametrize("raw, expected", [
    ("Matrix, The (1999)", ("The Matrix", 1999)),
    ("Misérables, Les (1995)", ("Les Misérables", 1995)),
    ("Avventura, L' (1960)", ("L'Avventura", 1960)),
    ("City of Lost Children, The (Cité des enfants perdus, La) (1995)",
     ("The City of Lost Children (Cité des enfants perdus, La)", 1995)),
    ("Hello, Dolly! (1969)", ("Hello, Dolly!", 1969)),
    ("Babylon 5", ("Babylon 5", None)),
])
def test_titles(raw, expected):
    assert data.display_title(raw) == expected


def test_missing_files_say_what_to_run(tmp_path):
    with pytest.raises(data.DataError, match="download_data.py"):
        data.load(tmp_path)


@pytest.mark.parametrize("change, message", [
    (lambda m, r, t: (pd.concat([m, m.head(1)]), r, t), "repeated movie IDs"),
    (lambda m, r, t: (m, r.assign(movieId=999), t), "unknown movies"),
    (lambda m, r, t: (m, r.assign(rating=4.3), t), "outside 0.5 to 5.0"),
    (lambda m, r, t: (m, r.assign(timestamp=0), t), "invalid timestamps"),
])
def test_bad_data_stops_the_run(folder, change, message):
    frames = [pd.read_csv(folder / f"{n}.csv") for n in ("movies", "ratings", "tags")]
    data.validate(*frames)
    with pytest.raises(data.DataError, match=message):
        data.validate(*change(*frames))


def test_likes_are_four_and_up(dataset):
    assert (dataset.ratings["liked"] == (dataset.ratings["rating"] >= 4)).all()


def test_split_is_ordered_and_complete(dataset, split):
    first, second = split
    parts = [data.period(dataset.ratings, end=first), data.period(dataset.ratings, first, second), data.period(dataset.ratings, second)]
    assert sum(map(len, parts)) == len(dataset.ratings)
    assert parts[0]["timestamp"].max() < parts[1]["timestamp"].min()
    assert parts[1]["timestamp"].max() < parts[2]["timestamp"].min()


def test_equal_timestamps_stay_together():
    ratings = pd.DataFrame({"timestamp": [1, 2, 3, 3, 3, 3, 3, 8, 9, 10]})
    first, _ = data.cutoffs(ratings, 0.5, 0.3)
    assert first == 3
    assert data.period(ratings, end=first)["timestamp"].tolist() == [1, 2]


def test_cases_never_use_the_future(dataset, split, cases, fitted):
    listed, counts = cases
    when = dataset.ratings.set_index(["userId", "movieId"])["timestamp"]
    assert {c.cohort for c in listed} == {"returning", "new"}
    assert counts["eligible"] == len(listed) > 5
    for case in listed:
        times = {name: when.loc[[(case.user, m) for m in getattr(case, name)]] for name in ("seeds", "seen", "targets")}
        assert times["seeds"].max() < times["targets"].min()
        assert times["seen"].max() < times["targets"].min()
        assert times["targets"].min() >= split[0] and times["targets"].max() < split[1]
        assert set(case.seeds) <= set(case.seen)
        assert not set(case.targets) & set(case.seen)
        assert set(case.targets) <= set(fitted.ids)


def test_excluded_people_are_counted(cases):
    _, counts = cases
    left_out = counts["too_little_history"] + counts["too_few_likes"] + counts["no_later_likes"]
    assert counts["users_in_window"] == counts["eligible"] + left_out


def test_tied_first_likes_all_become_seeds():
    history = pd.DataFrame({"userId": 1, "movieId": range(1, 9), "rating": 5.0, "timestamp": 1, "liked": True})
    window = pd.DataFrame({"userId": 2, "movieId": range(1, 7), "rating": 5.0, "timestamp": [5, 6, 6, 6, 7, 8], "liked": True})
    [case], _ = data.build_cases(history, window, 1, 2)
    assert np.array_equal(case.seeds, [1, 2, 3, 4]) and np.array_equal(case.targets, [5, 6])


def test_packed_data_equals_the_csv(folder, tmp_path):
    import zipfile

    archive = tmp_path / "x.zip"
    with zipfile.ZipFile(archive, "w") as out:
        for name in ("movies.csv", "ratings.csv", "tags.csv"):
            out.write(folder / name, f"ml/{name}")
        out.writestr("ml/README.txt", "terms")
    packed = tmp_path / "packed"
    packed.mkdir()
    data.pack(archive, "ml", packed, "abc")
    first, second = data.load(folder), data.load(packed)
    assert second.checks["checksum"] == "abc"
    pd.testing.assert_frame_equal(first.ratings, second.ratings, check_dtype=False)
    assert first.movies["title"].tolist() == second.movies["title"].tolist()


def test_repeated_ratings_are_counted_and_the_latest_kept(folder, tmp_path):
    for name in ("movies", "tags"):
        (tmp_path / f"{name}.csv").write_bytes((folder / f"{name}.csv").read_bytes())
    ratings = pd.read_csv(folder / "ratings.csv")
    again = ratings.head(1).assign(rating=0.5, timestamp=ratings["timestamp"].max() + 1)
    pd.concat([again, ratings]).to_csv(tmp_path / "ratings.csv", index=False)
    loaded = data.load(tmp_path)
    assert loaded.checks["repeated_ratings"] == 1 and len(loaded.ratings) == len(ratings)
    row = loaded.ratings.merge(again[["userId", "movieId"]])
    assert row["rating"].tolist() == [0.5]


def test_sample_is_fixed_and_ordered(cases):
    listed = cases[0]
    picked = data.sample(listed, 4, 42)
    assert [c.user for c in picked] == [c.user for c in data.sample(listed, 4, 42)]
    assert [c.user for c in picked] == sorted(c.user for c in picked) and len(picked) == 4
    assert data.sample(listed, 10_000, 42) is listed
