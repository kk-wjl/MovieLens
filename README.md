# Movie Recommendation MLE Lab

An end-to-end learning project that starts with a reproducible MovieLens baseline, then adds a personalized model, an API, a small product demo, and monitoring. **Current status: Phase 1 baseline only.** No online impact or A/B-test claims.

## Product question

A person picks a few movies they liked. Can we recommend movies they might want to watch, measure the offline quality honestly, and keep the service working when the personalized model is unavailable?

## Run the first baseline

Python 3.11+; no third-party packages needed for Phase 1.

```bash
cd movie-rec-lab
PYTHONPATH=src python3 -m movie_rec download
PYTHONPATH=src python3 -m movie_rec evaluate
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

The evaluation writes `artifacts/baseline_report.json`. Raw data and generated artifacts are ignored by Git. The data source is [MovieLens 1M](https://grouplens.org/datasets/movielens/1m/), which contains about one million ratings and about 3,900 movies. Its [license](https://files.grouplens.org/datasets/movielens/ml-1m-README.txt) requires attribution and forbids redistributing the dataset without permission. Do not commit the ZIP or extracted files.

## Evaluation contract

- Global timestamp split: training ratings occur strictly before the cutoff; test ratings occur at or after it.
- A rating of at least 4 is a positive interaction. The baseline ranks movies by positive count in training only.
- Previously rated movies are excluded from each user's recommendations.
- Macro Recall@K and Hit Rate@K are measured for users with a training history and test positives for movies present in the training catalog. Exclusion counts are reported.
- Historical ratings are only an offline proxy. The dataset has no logged impressions, so these metrics cannot establish online engagement or causal product impact.

## Project management

See [PROJECT.md](PROJECT.md) for phases, evidence gates, and decisions. Work in small changes: each phase should produce runnable code, a measured result, and a short note explaining what failed or changed.
