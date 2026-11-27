#!/bin/sh
set -eu

python -m pip install -r requirements.txt
export PYTHONPATH=src
python -m movie_rec download

cp assets/plot_previews.json data/plot_previews.json
