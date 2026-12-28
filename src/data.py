"""Load and check MovieLens, split it by time, and build the evaluation cases."""

import hashlib
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

NO_GENRE = "(no genres listed)"
ARTICLES = r"(The|A|An|La|Le|Les|L'|Il|El|Los|Las|Das|Der|Die|Un|Une)"


class DataError(ValueError):
    """The dataset is missing or does not match what this project expects."""


@dataclass
class Dataset:
    movies: pd.DataFrame   # movieId, title (as displayed), year, genres (list)
    ratings: pd.DataFrame  # userId, movieId, rating, timestamp, liked
    tags: pd.DataFrame     # userId, movieId, tag, timestamp
    checks: dict


@dataclass
class Case:
    """One person to recommend for. Nothing in `targets` happened before anything in `seeds` or `seen`."""

    user: int
    cohort: str            # "returning" or "new"
    seeds: np.ndarray      # liked films the models may use
    seen: np.ndarray       # every film rated so far, never recommended
    targets: np.ndarray    # films liked later


def display_title(raw: str) -> tuple[str, int | None]:
    """'Matrix, The (1999)' -> ('The Matrix', 1999). A missing year is kept as None."""
    raw = raw.strip()
    found = re.search(r"\((\d{4})\)\s*$", raw)
    title = raw[: found.start()].strip() if found else raw
    moved = re.match(rf"^(.*?), {ARTICLES}(\s*\(.*\))?$", title)
    if moved:
        gap = "" if moved[2].endswith("'") else " "
        title = f"{moved[2]}{gap}{moved[1]}{moved[3] or ''}"
    return title, int(found[1]) if found else None


def checksum(folder: Path) -> str:
    """One MD5 over the three files used, so cached results can be tied to exact data."""
    digest = hashlib.md5()
    for name in ("movies.csv", "ratings.csv", "tags.csv"):
        digest.update((folder / name).read_bytes())
    return digest.hexdigest()


def pack(archive: Path, name: str, folder: Path, md5: str) -> None:
    """Turn the downloaded zip into compact files: ratings as typed arrays (0.5 GB, not a 0.9 GB CSV)."""
    import pyarrow as pa
    import pyarrow.csv as csv

    types = {"userId": pa.int32(), "movieId": pa.int32(), "rating": pa.float32(), "timestamp": pa.int32()}
    with zipfile.ZipFile(archive) as source:
        for small in ("movies.csv", "tags.csv", "README.txt"):
            (folder / small).write_bytes(source.read(f"{name}/{small}"))
        with source.open(f"{name}/ratings.csv") as file:
            table = csv.read_csv(file, convert_options=csv.ConvertOptions(column_types=types))
    np.savez(folder / "ratings.npz", **{c: table[c].to_numpy() for c in types})
    (folder / "source.md5").write_text(md5)


def load(folder: Path, positive_threshold: float = 4.0) -> Dataset:
    """Read a folder made by `pack`, or a plain folder of MovieLens CSV files."""
    folder = Path(folder)
    packed = (folder / "ratings.npz").exists()
    missing = [n for n in ("movies.csv", "tags.csv") if not (folder / n).exists()]
    if missing or not (packed or (folder / "ratings.csv").exists()):
        raise DataError(f"MovieLens files are missing from {folder}. Run: python scripts/download_data.py")
    movies = pd.read_csv(folder / "movies.csv")
    tags = pd.read_csv(folder / "tags.csv", keep_default_na=False)
    if packed:
        with np.load(folder / "ratings.npz") as arrays:
            ratings = pd.DataFrame({c: arrays[c] for c in ("userId", "movieId", "rating", "timestamp")}, copy=False)
    else:
        ratings = pd.read_csv(folder / "ratings.csv")
    checks = validate(movies, ratings, tags)
    checks["checksum"] = (folder / "source.md5").read_text() if packed else checksum(folder)

    parsed = [display_title(t) for t in movies["title"]]
    movies["title"] = [p[0] for p in parsed]
    movies["year"] = pd.array([p[1] for p in parsed], dtype="Int64")
    movies["genres"] = [[] if g == NO_GENRE else g.split("|") for g in movies["genres"]]
    movies = movies.sort_values("movieId", ignore_index=True)

    if checks["repeated_ratings"]:   # keep the latest
        ratings = ratings.sort_values("timestamp", kind="stable").drop_duplicates(["userId", "movieId"], keep="last")
    ratings["liked"] = ratings["rating"] >= positive_threshold
    return Dataset(movies, ratings.reset_index(drop=True), tags, checks)


def validate(movies: pd.DataFrame, ratings: pd.DataFrame, tags: pd.DataFrame) -> dict:
    """Stop on anything that would corrupt a result; count what is only untidy."""
    problems = []
    if movies["movieId"].duplicated().any():
        problems.append("repeated movie IDs")
    if movies[["movieId", "title", "genres"]].isna().any().any():
        problems.append("missing movie fields")
    if ratings.isna().any().any():
        problems.append("missing rating fields")
    known = movies["movieId"].to_numpy()
    for name, frame in (("ratings", ratings), ("tags", tags)):
        if not np.isin(frame["movieId"].unique(), known).all():
            problems.append(f"{name} for unknown movies")
        if len(frame) and not (pd.api.types.is_integer_dtype(frame["timestamp"]) and (frame["timestamp"] > 0).all()):
            problems.append(f"invalid timestamps in {name}")
    if not ratings["rating"].isin(np.arange(0.5, 5.5, 0.5)).all():
        problems.append("ratings outside 0.5 to 5.0 in half steps")
    if problems:
        raise DataError("Dataset check failed: " + "; ".join(problems))
    return {
        "movies": len(movies),
        "ratings": len(ratings),
        "users": int(ratings["userId"].nunique()),
        "tags": len(tags),
        "repeated_ratings": repeated(ratings),
        "repeated_titles": int(movies["title"].duplicated().sum()),
        "movies_without_year": int((~movies["title"].str.contains(r"\(\d{4}\)\s*$")).sum()),
        "movies_without_genre": int((movies["genres"] == NO_GENRE).sum()),
        "movies_without_tags": int((~movies["movieId"].isin(tags["movieId"])).sum()),
    }


def repeated(ratings: pd.DataFrame) -> int:
    """Ratings beyond the first for the same person and film."""
    pairs = ratings["userId"].to_numpy(np.int64) << 32 | ratings["movieId"].to_numpy(np.int64)
    pairs.sort()
    return int((pairs[1:] == pairs[:-1]).sum())


def cutoffs(ratings: pd.DataFrame, train: float, validation: float) -> tuple[int, int]:
    """Two timestamps. A period is everything strictly before its cutoff, so ties are never divided."""
    times = np.sort(ratings["timestamp"].to_numpy())
    first, second = int(train * len(times)), int((train + validation) * len(times))
    return int(times[first]), int(times[second])


def period(frame: pd.DataFrame, start: int | None = None, end: int | None = None) -> pd.DataFrame:
    keep = np.ones(len(frame), dtype=bool)
    if start is not None:
        keep &= (frame["timestamp"] >= start).to_numpy()
    if end is not None:
        keep &= (frame["timestamp"] < end).to_numpy()
    return frame[keep]


def by_user(frame: pd.DataFrame) -> dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Each person's films, like flags and times, in time order."""
    user, film, liked, time = (frame[c].to_numpy() for c in ("userId", "movieId", "liked", "timestamp"))
    order = np.lexsort((film, time, user))
    user, film, liked, time = user[order], film[order], liked[order], time[order]
    people, starts = np.unique(user, return_index=True)
    parts = zip(*(np.split(x, starts[1:]) for x in (film, liked, time)), strict=True) if len(people) else []
    return dict(zip(people.tolist(), parts, strict=True))


def build_cases(
    history: pd.DataFrame, window: pd.DataFrame, min_history_likes: int, new_user_seeds: int, catalog=None
) -> tuple[list[Case], dict]:
    """Turn a time window into cases, and count everyone left out and why.

    returning: rated films before the window. Seeds are their earlier likes; targets are likes in the window.
    new:       first seen in the window. Seeds are their first few likes; targets are likes at a later timestamp.
    """
    catalog = np.unique(history["movieId"] if catalog is None else catalog)
    before = by_user(history[history["userId"].isin(window["userId"].unique())])
    counts = {"users_in_window": 0, "too_little_history": 0, "too_few_likes": 0, "no_later_likes": 0}
    counts["window_likes"] = int(window["liked"].sum())
    counts["window_likes_outside_catalog"] = int((window["liked"] & ~window["movieId"].isin(catalog)).sum())
    cases = []
    for user, (film, liked, time) in by_user(window).items():
        counts["users_in_window"] += 1
        good = liked & np.isin(film, catalog)
        if user in before:
            cohort = "returning"
            seen, past_liked, _ = before[user]
            seeds, targets = seen[past_liked & np.isin(seen, catalog)], film[good]
            if len(seeds) < min_history_likes:
                counts["too_little_history"] += 1
                continue
        else:
            cohort = "new"
            if good.sum() < new_user_seeds:
                counts["too_few_likes"] += 1
                continue
            moment = time[good][new_user_seeds - 1]
            seeds, seen, targets = film[good & (time <= moment)], film[time <= moment], film[good & (time > moment)]
        if not len(targets):
            counts["no_later_likes"] += 1
            continue
        cases.append(Case(int(user), cohort, np.sort(seeds), np.sort(seen), np.sort(targets)))
    counts["eligible"] = len(cases)
    counts["targets"] = int(sum(len(c.targets) for c in cases))
    return cases, counts


def sample(cases: list[Case], size: int, seed: int) -> list[Case]:
    """A fixed random subset, in the original order."""
    if len(cases) <= size:
        return cases
    keep = np.sort(np.random.default_rng(seed).choice(len(cases), size, replace=False))
    return [cases[i] for i in keep]
