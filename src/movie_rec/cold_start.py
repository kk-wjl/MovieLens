"""Replay onboarding with a small number of known likes per held-out user."""

from collections import defaultdict
import json
from pathlib import Path
from random import Random

import numpy as np

from .personalized import ItemCosineModel
from .pipeline import Rating, global_time_split, popularity_ranking, read_ratings


PROFILE_SIZES = (1, 3, 5)
WEIGHTS = (0.0, 0.25, 0.5, 0.75, 1.0)
REPEATS = 5
SEED = 2026
RANK_OFFSET = 60


def replay(
    history: list[Rating],
    future: list[Rating],
    evaluation_users: set[int],
    model: ItemCosineModel,
    k: int,
    weights: dict[int, tuple[float, ...]],
) -> tuple[dict, dict]:
    catalog = set(model.catalog)
    past_likes: dict[int, set[int]] = defaultdict(set)
    past_ratings: dict[int, set[int]] = defaultdict(set)
    for row in history:
        if row.user_id in evaluation_users and row.movie_id in catalog:
            past_ratings[row.user_id].add(row.movie_id)
            if row.score >= 4:
                past_likes[row.user_id].add(row.movie_id)

    future_likes: dict[int, set[int]] = defaultdict(set)
    for row in future:
        if row.user_id in evaluation_users and row.movie_id in catalog and row.score >= 4:
            future_likes[row.user_id].add(row.movie_id)

    user_ids = sorted(
        user for user, likes in future_likes.items()
        if len(past_likes[user]) >= max(PROFILE_SIZES) and likes - past_ratings[user]
    )
    if not user_ids:
        raise ValueError("No held-out users with five historical likes and a future positive")

    rank_scores = 1 / (RANK_OFFSET + np.arange(1, len(catalog) + 1))
    outcomes = {n: {w: {} for w in weights[n]} for n in PROFILE_SIZES}
    for user in user_ids:
        targets = future_likes[user] - past_ratings[user]
        likes = sorted(past_likes[user])
        rng = Random(SEED + user)
        user_metrics = {n: {w: [] for w in weights[n]} for n in PROFILE_SIZES}
        for _ in range(REPEATS):
            seed_order = rng.sample(likes, max(PROFILE_SIZES))
            for n in PROFILE_SIZES:
                known = set(seed_order[:n])
                personalized_order = model.rank(known)
                personalized_scores = np.empty(len(catalog))
                positions = [model.positions[movie] for movie in personalized_order]
                personalized_scores[positions] = rank_scores
                for weight in weights[n]:
                    scores = (1 - weight) * rank_scores + weight * personalized_scores
                    order = np.argsort(-scores, kind="stable")
                    ranked = [model.catalog[i] for i in order[:k + n] if model.catalog[i] not in known][:k]
                    hits = len(targets.intersection(ranked))
                    user_metrics[n][weight].append((hits / len(targets), hits > 0))

        for n in PROFILE_SIZES:
            for weight, measurements in user_metrics[n].items():
                outcomes[n][weight][user] = np.mean(measurements, axis=0)

    summary = {}
    for n in PROFILE_SIZES:
        summary[n] = {}
        for weight, measurements in outcomes[n].items():
            recall, hit_rate = np.mean(list(measurements.values()), axis=0)
            summary[n][weight] = {"recall_at_k": float(recall), "hit_rate_at_k": float(hit_rate)}
    return summary, outcomes


def fit_population(history: list[Rating], held_out: set[int]) -> ItemCosineModel:
    population = [row for row in history if row.user_id not in held_out]
    return ItemCosineModel.fit(population, popularity_ranking(population))


def paired_recall_interval(reference: dict, candidate: dict) -> list[float]:
    users = sorted(reference)
    differences = np.array([candidate[user][0] - reference[user][0] for user in users])
    rng = np.random.default_rng(SEED)
    samples = rng.choice(differences, (2000, len(differences)), replace=True).mean(axis=1)
    return np.quantile(samples, [0.025, 0.975]).tolist()


def run_cold_start(data_dir: Path, output: Path, k: int) -> dict:
    if k < 1:
        raise ValueError("k must be positive")
    rows = read_ratings(data_dir / "ml-1m" / "ratings.dat")
    test_history, test_future, test_cutoff = global_time_split(rows)
    val_history, val_future, val_cutoff = global_time_split(test_history, 0.8125)

    users = sorted({row.user_id for row in rows})
    Random(SEED).shuffle(users)
    holdout_size = int(0.15 * len(users))
    val_users = set(users[:holdout_size])
    test_users = set(users[holdout_size:2 * holdout_size])
    held_out = val_users | test_users

    validation, val_outcomes = replay(
        val_history, val_future, val_users, fit_population(val_history, held_out),
        k, {n: WEIGHTS for n in PROFILE_SIZES},
    )
    selected = {
        n: max(WEIGHTS[1:-1], key=lambda w: validation[n][w]["recall_at_k"])
        for n in PROFILE_SIZES
    }
    test, test_outcomes = replay(
        test_history, test_future, test_users, fit_population(test_history, held_out),
        k, {n: (0.0, selected[n], 1.0) for n in PROFILE_SIZES},
    )
    report = {
        "dataset": "MovieLens 1M",
        "k": k,
        "validation_cutoff_unix_seconds": val_cutoff,
        "test_cutoff_unix_seconds": test_cutoff,
        "validation_users": len(val_outcomes[1][0.0]),
        "test_users": len(test_outcomes[1][0.0]),
        "held_out_users_total": len(held_out),
        "profiles_per_user": REPEATS,
        "seed": SEED,
        "protocol": (
            "Validation and test use disjoint user groups excluded from both model fits. "
            "Profiles are nested random samples of 1, 3, or 5 pre-cutoff likes in the catalog. "
            "Only supplied likes are passed to the ranker and filtered from recommendations. "
            "Targets are future ratings >= 4 for previously unrated catalog movies. "
            "Users need at least five eligible historical likes and one target in their window."
        ),
        "hybrid": (
            "Weighted reciprocal-rank scores with offset 60. For each profile size, "
            "the best interior weight on validation Recall@K is fixed before test evaluation."
        ),
        "validation": validation,
        "test": {
            n: {
                "popularity": test[n][0.0],
                "personalized": test[n][1.0],
                "hybrid": {**test[n][selected[n]], "personalized_weight": selected[n]},
                "paired_recall_delta_95pct_ci_vs_popularity": {
                    name: paired_recall_interval(test_outcomes[n][0.0], test_outcomes[n][weight])
                    for name, weight in (("personalized", 1.0), ("hybrid", selected[n]))
                },
            }
            for n in PROFILE_SIZES
        },
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report
