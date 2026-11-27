"""Fit movie similarities from positive ratings and compare with popularity."""

from dataclasses import dataclass
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from .pipeline import Rating, evaluate_ranker, global_time_split, popularity_ranking, read_ratings


@dataclass
class ItemCosineModel:
    catalog: list[int]
    positions: dict[int, int]
    similarity: np.ndarray

    @classmethod
    def fit(cls, train: list[Rating], catalog: list[int]) -> "ItemCosineModel":
        positions = {movie: index for index, movie in enumerate(catalog)}
        users: dict[int, int] = {}
        positives = []
        for row in train:
            if row.score >= 4:
                user_index = users.setdefault(row.user_id, len(users))
                positives.append((user_index, positions[row.movie_id]))

        interactions = np.zeros((len(users), len(catalog)), dtype=np.float32)
        if positives:
            user_indices, movie_indices = zip(*positives)
            interactions[user_indices, movie_indices] = 1
        norms = np.sqrt(interactions.sum(axis=0))
        interactions /= norms
        similarity = interactions.T @ interactions
        np.fill_diagonal(similarity, 0)
        return cls(catalog, positions, similarity)

    def score_profile(self, liked_movies: set[int]) -> tuple[list[int], np.ndarray]:
        indices = sorted(self.positions[movie] for movie in liked_movies if movie in self.positions)
        if not indices:
            return indices, np.zeros(len(self.catalog), dtype=self.similarity.dtype)
        return indices, self.similarity[indices].mean(axis=0)

    def rank(self, liked_movies: set[int]) -> list[int]:
        _, scores = self.score_profile(liked_movies)
        order = np.argsort(-scores, kind="stable")
        return [self.catalog[index] for index in order]

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as output:
            np.savez_compressed(output, movie_ids=self.catalog, similarity=self.similarity)


def run_comparison(data_dir: Path, output: Path, model_output: Path, k: int) -> dict:
    if k < 1:
        raise ValueError("k must be positive")
    if output.resolve() == model_output.resolve():
        raise ValueError("Report and model must use separate paths")
    ratings = read_ratings(data_dir / "ml-1m" / "ratings.dat")
    train, test, cutoff = global_time_split(ratings)
    catalog = popularity_ranking(train)
    baseline, baseline_groups = evaluate_ranker(train, test, catalog, lambda _: catalog, k)
    start = perf_counter()
    model = ItemCosineModel.fit(train, catalog)
    fit_seconds = round(perf_counter() - start, 3)
    personalized, personalized_groups = evaluate_ranker(train, test, catalog, model.rank, k)
    model.save(model_output)

    report = {
        "dataset": "MovieLens 1M",
        "cutoff_unix_seconds": cutoff,
        "train_rows": len(train),
        "test_rows": len(test),
        "protocol": "Rating >= 4 is positive. Both models rank movies with a positive training rating and exclude movies already rated by the user before the cutoff.",
        "model": "Item-item cosine similarity over binary positive training interactions. Average similarity to the user's liked movies. Break ties and handle empty profiles using training popularity.",
        "fit_seconds": fit_seconds,
        "model_artifact": str(model_output),
        "popularity": baseline,
        "personalized": personalized,
        "by_positive_training_history": {
            bucket: {"popularity": baseline_groups[bucket], "personalized": personalized_groups[bucket]}
            for bucket in baseline_groups
        },
        "interpretation": "Historical ratings provide an offline proxy for ranking quality.",
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report
