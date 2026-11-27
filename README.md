# Movie Recommendation MLE Lab

An end-to-end learning project that starts with a reproducible MovieLens baseline, then adds a personalized model, an API, a small product demo, and monitoring. **Current status: offline comparison of popularity and item-based collaborative filtering.**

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

## Train and compare

```bash
python3 -m pip install -r requirements.txt
PYTHONPATH=src python3 -m movie_rec compare
```

The command fits item cosine similarity on the CPU. It uses training ratings of
4 or 5 as binary likes, then scores each candidate by its mean similarity to
the movies the user liked. Popularity breaks score ties and supplies rankings
for users without known likes. The command writes
`artifacts/model_comparison.json` and `artifacts/item_cosine.npz`.

| Model | Macro Recall@10 | Hit Rate@10 | Catalog Coverage@10 |
| --- | ---: | ---: | ---: |
| Popularity | 0.0544 | 65.30% | 3.72% |
| Item cosine | 0.0619 | 66.19% | 7.38% |

Both rows cover the same 1,121 users with training histories. The report also
breaks down quality by the number of positive ratings before the cutoff. For
the 52 users with 1–5 positive ratings, Recall@10 falls from 0.0596 to 0.0512.
The overall result mainly reflects users with more history.

## Evaluation contract

- Global timestamp split: training ratings occur strictly before the cutoff; test ratings occur at or after it.
- A rating of at least 4 is a positive interaction. The baseline ranks movies by positive count in training only.
- Previously rated movies are excluded from each user's recommendations.
- Macro Recall@K and Hit Rate@K are measured for users with a training history and test positives for movies present in the training catalog. Exclusion counts are reported.
- Historical ratings are only an offline proxy. The dataset has no logged impressions, so these metrics cannot establish online engagement or causal product impact.

## Project management

See [PROJECT.md](PROJECT.md) for phases, evidence gates, and decisions. Work in small changes: each phase should produce runnable code, a measured result, and a short note explaining what failed or changed.

## Replay cold start

```bash
PYTHONPATH=src python3 -m movie_rec cold-start
```

The replay uses the original test timestamp and separate validation and test
user groups. Both groups are excluded from similarity fitting and popularity
counts. The same 156 eligible test users provide nested profiles of 1, 3, and 5
pre-cutoff likes, sampled five times per user. Every strategy receives the same
profiles and excludes the supplied titles. The hybrid weight is selected on the
earlier validation window. The JSON report in `artifacts/cold_start_report.json`
includes bootstrap intervals from resampling users.

| Likes supplied | Popularity Recall@10 | Item cosine Recall@10 | Hybrid Recall@10 |
| --- | ---: | ---: | ---: |
| 1 | 2.75% | 1.72% | 2.77% |
| 3 | 2.79% | 2.20% | 2.74% |
| 5 | 2.82% | 2.53% | 2.84% |

The selected blend used 25% item cosine rank score for all three sizes.
All hybrid-versus-popularity intervals include zero. The users had at least
five known historical likes, which makes this a replay of sparse input from
existing users. Website visitors may choose different movies.

## Run the local website

Run these commands from the repository root. Download the data first if
`data/ml-1m/` is missing.

```bash
python3 -m pip install -r requirements.txt
PYTHONPATH=src python3 -m movie_rec.website
```

Open <http://127.0.0.1:8765>. Search by title and select films you like.
**Popular picks** is the default. Switch to **Personalized** to see picks
ranked by average item cosine similarity to your favorites. Each result
shows its average score alongside the movie's basic details.
Both modes skip selected movies and return up to ten results. The local
server fits item similarity at startup with the same training split used
for the original offline comparison.

Selections and feedback are stored in the current browser. Click an active
reaction again to undo it. Feedback is local to that browser.

## Deploy on Render

Use the Free plan and the repository's `render.yaml` as a Blueprint, or
create a Python Web Service from this public GitHub repository using:

- Build command: `sh scripts/render-build.sh`
- Start command: `PYTHONPATH=src python -m movie_rec.website --host 0.0.0.0`
- Health check: `/health`
- Environment: `PYTHON_VERSION=3.12.12`, `OPENBLAS_NUM_THREADS=1`

The build downloads MovieLens from GroupLens and copies the included plot preview cache. Render supplies the
`PORT` environment variable. The free service can take time to wake up
after inactivity. Visitor feedback is stored in the browser and survives
server restarts on the same site and browser.

### Add plot previews

The website shows title, year, genres, and a short plot excerpt when a
matching summary is available. Download the [CMU Movie Summary Corpus](https://www.cs.cmu.edu/~ark/personas/),
then run the command and restart the website.

```bash
PYTHONPATH=src python3 -m movie_rec.plots /path/to/MovieSummaries.tar.gz
```

Previews match normalized titles and release years. They are excerpts from
English Wikipedia via the CMU corpus, released under CC BY-SA. The generated
file stays in `data/`. The hosted demo uses the cache in
`assets/plot_previews.json` to avoid downloading the corpus during deployment.
The cache contains truncated Wikipedia excerpts from the CMU Movie Summary
Corpus under CC BY-SA. Each excerpt stores its Wikipedia page ID so the
website can link to the original article and its contribution history.
