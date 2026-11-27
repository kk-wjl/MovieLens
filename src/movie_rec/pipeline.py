"""Download MovieLens 1M and evaluate a time-safe popularity baseline."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable
from itertools import islice
from dataclasses import dataclass
import json
from pathlib import Path
import urllib.request
import zipfile


DATA_URL = "https://files.grouplens.org/datasets/movielens/ml-1m.zip"


@dataclass(frozen=True)
class Rating:
    user_id: int
    movie_id: int
    score: int
    timestamp: int


def download_movie_lens(data_dir: Path) -> Path:
    data_dir.mkdir(parents=True, exist_ok=True)
    ratings_path = data_dir / "ml-1m" / "ratings.dat"
    if ratings_path.exists():
        return ratings_path
    archive = data_dir / "ml-1m.zip"
    if not archive.exists():
        print(f"Downloading {DATA_URL} ...")
        urllib.request.urlretrieve(DATA_URL, archive)
    with zipfile.ZipFile(archive) as zf:
        members = ("ml-1m/ratings.dat", "ml-1m/movies.dat")
        for member in members:
            destination = data_dir / member
            destination.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(member) as source, destination.open("wb") as target:
                while chunk := source.read(1024 * 1024):
                    target.write(chunk)
    return ratings_path


def read_ratings(path: Path) -> list[Rating]:
    ratings: list[Rating] = []
    with path.open("r", encoding="latin-1") as source:
        for number, line in enumerate(source, 1):
            parts = line.strip().split("::")
            if len(parts) != 4:
                raise ValueError(f"Malformed rating at line {number}")
            rating = Rating(*(int(part) for part in parts))
            if not 1 <= rating.score <= 5 or rating.timestamp <= 0:
                raise ValueError(f"Invalid rating at line {number}")
            ratings.append(rating)
    if not ratings:
        raise ValueError("No ratings found")
    return ratings


def audit_ratings(ratings: list[Rating]) -> dict:
    user_movie_pairs = {(r.user_id, r.movie_id) for r in ratings}
    return {
        "users": len({r.user_id for r in ratings}),
        "movies": len({r.movie_id for r in ratings}),
        "duplicate_user_movie_rows": len(ratings) - len(user_movie_pairs),
        "score_counts": dict(sorted(Counter(r.score for r in ratings).items())),
        "earliest_timestamp": min(r.timestamp for r in ratings),
        "latest_timestamp": max(r.timestamp for r in ratings),
    }


def global_time_split(ratings: list[Rating], train_fraction: float = 0.8) -> tuple[list[Rating], list[Rating], int]:
    if not 0 < train_fraction < 1 or len(ratings) < 2:
        raise ValueError("Need at least two ratings and a train fraction between 0 and 1")
    timestamps = sorted(r.timestamp for r in ratings)
    cutoff = timestamps[int(len(timestamps) * train_fraction)]
    train = [r for r in ratings if r.timestamp < cutoff]
    test = [r for r in ratings if r.timestamp >= cutoff]
    if not train or not test:
        raise ValueError("A timestamp tie left one split empty")
    return train, test, cutoff


def popularity_ranking(train: list[Rating]) -> list[int]:
    counts = Counter(r.movie_id for r in train if r.score >= 4)
    return sorted(counts, key=lambda movie: (-counts[movie], movie))


def evaluate_ranker(
    train: list[Rating],
    test: list[Rating],
    catalog: list[int],
    rank: Callable[[set[int]], Iterable[int]],
    k: int = 10,
) -> tuple[dict, dict]:
    if k < 1:
        raise ValueError("k must be positive")
    catalog_set = set(catalog)
    seen: dict[int, set[int]] = defaultdict(set)
    likes: dict[int, set[int]] = defaultdict(set)
    for row in train:
        seen[row.user_id].add(row.movie_id)
        if row.score >= 4:
            likes[row.user_id].add(row.movie_id)
    positives: dict[int, set[int]] = defaultdict(set)
    for row in test:
        if row.score >= 4:
            positives[row.user_id].add(row.movie_id)

    recall_sum = 0.0
    hits = 0
    total_users = 0
    cold_users = 0
    unavailable_positives = 0
    recommended_items: set[int] = set()
    buckets = ("0", "1-5", "6-20", "21+")
    segments: dict[str, list[tuple[float, bool]]] = {bucket: [] for bucket in buckets}
    for user_id, targets in positives.items():
        if user_id not in seen:
            cold_users += 1
            continue
        available_targets = targets & catalog_set
        unavailable_positives += len(targets - available_targets)
        if not available_targets:
            continue
        user_likes = likes[user_id]
        unseen = (movie for movie in rank(user_likes) if movie not in seen[user_id])
        chosen = set(islice(unseen, k))
        recommended_items.update(chosen)
        matched = len(chosen & available_targets)
        recall = matched / len(available_targets)
        hit = matched > 0
        recall_sum += recall
        hits += hit
        total_users += 1
        count = len(user_likes)
        bucket = buckets[(count > 0) + (count > 5) + (count > 20)]
        segments[bucket].append((recall, hit))

    if total_users == 0:
        raise ValueError("No warm users with evaluable test positives")
    metrics = {
        "k": k,
        "evaluable_users": total_users,
        "cold_test_users_excluded": cold_users,
        "test_positives_unavailable_in_train_catalog": unavailable_positives,
        "train_catalog_size": len(catalog),
        "recall_at_k_macro": round(recall_sum / total_users, 6),
        "hit_rate_at_k": round(hits / total_users, 6),
        "catalog_coverage_at_k": round(len(recommended_items) / len(catalog), 6),
    }
    grouped = {
        bucket: {
            "users": len(rows),
            "recall_at_k_macro": round(sum(recall for recall, _ in rows) / len(rows), 6) if rows else None,
            "hit_rate_at_k": round(sum(hit for _, hit in rows) / len(rows), 6) if rows else None,
        }
        for bucket, rows in segments.items()
    }
    return metrics, grouped


def evaluate_popularity(train: list[Rating], test: list[Rating], k: int = 10) -> dict:
    catalog = popularity_ranking(train)
    metrics, _ = evaluate_ranker(train, test, catalog, lambda _: catalog, k)
    return metrics


def run_evaluation(data_dir: Path, output: Path, k: int) -> dict:
    ratings = read_ratings(data_dir / "ml-1m" / "ratings.dat")
    train, test, cutoff = global_time_split(ratings)
    report = {
        "dataset": "MovieLens 1M",
        "audit": audit_ratings(ratings),
        "split": "global timestamp, train < cutoff, test >= cutoff",
        "cutoff_unix_seconds": cutoff,
        "rating_rows": len(ratings),
        "train_rows": len(train),
        "test_rows": len(test),
        "positive_definition": "rating >= 4",
        "baseline": "train positive-rating popularity; exclude previously rated movies",
        "metrics": evaluate_popularity(train, test, k),
        "interpretation": "Offline proxy on historical ratings; not online engagement or causal lift.",
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("download", "evaluate", "compare", "cold-start"))
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, help="Report path (defaults to a command-specific file)")
    parser.add_argument("--model-output", type=Path, default=Path("artifacts/item_cosine.npz"))
    parser.add_argument("--k", type=int, default=10)
    args = parser.parse_args()
    if args.command == "download":
        print(download_movie_lens(args.data_dir))
    elif args.command == "compare":
        from .personalized import run_comparison

        output = args.output or Path("artifacts/model_comparison.json")
        report = run_comparison(args.data_dir, output, args.model_output, args.k)
        print(json.dumps(report, indent=2))
    elif args.command == "cold-start":
        from .cold_start import run_cold_start

        output = args.output or Path("artifacts/cold_start_report.json")
        print(json.dumps(run_cold_start(args.data_dir, output, args.k), indent=2))
    else:
        output = args.output or Path("artifacts/baseline_report.json")
        print(json.dumps(run_evaluation(args.data_dir, output, args.k), indent=2, ensure_ascii=False))
