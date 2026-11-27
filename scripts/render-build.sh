#!/bin/sh
set -eu

python -m pip install -r requirements.txt
export PYTHONPATH=src
python -m movie_rec download

plot_archive=$(mktemp)
trap 'rm -f "$plot_archive"' EXIT
curl -fLSs --retry 2 --max-time 120 \
  https://www.cs.cmu.edu/~ark/personas/data/MovieSummaries.tar.gz \
  -o "$plot_archive"
python -m movie_rec.plots "$plot_archive"
