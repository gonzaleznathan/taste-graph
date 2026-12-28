"""Load and check MovieLens, split it by time, and build the evaluation cases."""

import hashlib
import re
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


def load(folder: Path, positive_threshold: float = 4.0) -> Dataset:
    folder = Path(folder)
    missing = [n for n in ("movies.csv", "ratings.csv", "tags.csv") if not (folder / n).exists()]
    if missing:
        raise DataError(f"Missing {', '.join(missing)} in {folder}. Run: python scripts/download_data.py")
    movies = pd.read_csv(folder / "movies.csv")
    ratings = pd.read_csv(folder / "ratings.csv")
    tags = pd.read_csv(folder / "tags.csv", keep_default_na=False)
    checks = validate(movies, ratings, tags)
    checks["checksum"] = checksum(folder)

    parsed = [display_title(t) for t in movies["title"]]
    movies["title"] = [p[0] for p in parsed]
    movies["year"] = pd.array([p[1] for p in parsed], dtype="Int64")
    movies["genres"] = [[] if g == NO_GENRE else g.split("|") for g in movies["genres"]]
    movies = movies.sort_values("movieId", ignore_index=True)

    # A repeated user-film pair keeps the latest rating. (latest-small has none.)
    ratings = ratings.sort_values(["timestamp", "userId", "movieId"], kind="stable")
    ratings = ratings.drop_duplicates(["userId", "movieId"], keep="last").reset_index(drop=True)
    ratings["liked"] = ratings["rating"] >= positive_threshold
    return Dataset(movies, ratings, tags, checks)


def validate(movies: pd.DataFrame, ratings: pd.DataFrame, tags: pd.DataFrame) -> dict:
    """Stop on anything that would corrupt a result; count what is only untidy."""
    problems = []
    if movies["movieId"].duplicated().any():
        problems.append("repeated movie IDs")
    if movies[["movieId", "title", "genres"]].isna().any().any():
        problems.append("missing movie fields")
    if ratings.isna().any().any():
        problems.append("missing rating fields")
    known = set(movies["movieId"])
    for name, frame in (("ratings", ratings), ("tags", tags)):
        if not set(frame["movieId"]) <= known:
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
        "repeated_ratings": int(ratings.duplicated(["userId", "movieId"]).sum()),
        "repeated_titles": int(movies["title"].duplicated().sum()),
        "movies_without_year": int((~movies["title"].str.contains(r"\(\d{4}\)\s*$")).sum()),
        "movies_without_genre": int((movies["genres"] == NO_GENRE).sum()),
        "movies_without_tags": int((~movies["movieId"].isin(tags["movieId"])).sum()),
    }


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


def build_cases(
    history: pd.DataFrame, window: pd.DataFrame, min_history_likes: int, new_user_seeds: int
) -> tuple[list[Case], dict]:
    """Turn a time window into cases, and count everyone left out and why.

    returning: rated films before the window. Seeds are their earlier likes; targets are likes in the window.
    new:       first seen in the window. Seeds are their first few likes; targets are likes at a later timestamp.
    """
    catalog = set(history["movieId"])
    before = {u: g for u, g in history.groupby("userId")}
    cases, counts = [], {"users_in_window": 0, "too_little_history": 0, "too_few_likes": 0, "no_later_likes": 0}
    counts["window_likes"] = int(window["liked"].sum())
    counts["window_likes_outside_catalog"] = int((window["liked"] & ~window["movieId"].isin(catalog)).sum())
    for user, rows in window.groupby("userId"):
        counts["users_in_window"] += 1
        likes = rows[rows["liked"] & rows["movieId"].isin(catalog)].sort_values(["timestamp", "movieId"])
        if user in before:
            cohort, past = "returning", before[user]
            seeds = past.loc[past["liked"], "movieId"]
            seen, targets = past["movieId"], likes["movieId"]
            if len(seeds) < min_history_likes:
                counts["too_little_history"] += 1
                continue
        else:
            cohort = "new"
            if len(likes) < new_user_seeds:
                counts["too_few_likes"] += 1
                continue
            moment = likes["timestamp"].iloc[new_user_seeds - 1]
            seeds = likes.loc[likes["timestamp"] <= moment, "movieId"]
            seen = rows.loc[rows["timestamp"] <= moment, "movieId"]
            targets = likes.loc[likes["timestamp"] > moment, "movieId"]
        if targets.empty:
            counts["no_later_likes"] += 1
            continue
        cases.append(Case(int(user), cohort, *(np.sort(x.to_numpy()) for x in (seeds, seen, targets))))
    counts["eligible"] = len(cases)
    counts["targets"] = int(sum(len(c.targets) for c in cases))
    return cases, counts
