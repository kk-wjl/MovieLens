"""Build local plot previews from the CMU Movie Summary Corpus archive."""

import argparse
from collections import defaultdict
import io
import json
from pathlib import Path
import re
import tarfile
import unicodedata


def read_movies(path: Path) -> dict[int, dict]:
    movies = {}
    for line in path.read_text(encoding="latin-1").splitlines():
        movie, title, genres = line.split("::")
        match = re.fullmatch(r"(.*) \((\d{4})\)", title)
        name, year = match.groups() if match else (title, None)
        name = re.sub(r"^(.*), (The|A|An)$", r"\2 \1", name)
        movies[int(movie)] = {
            "id": int(movie), "title": name, "year": year, "genres": genres.split("|"),
        }
    return movies


def title_key(title: str) -> str:
    text = "".join(c for c in unicodedata.normalize("NFKD", title.casefold()) if not unicodedata.combining(c))
    return " ".join(re.findall(r"[^\W_]+", text))


def plot_preview(plot: str, limit: int = 245) -> str:
    plot = " ".join(plot.split())
    first = re.split(r"(?<=[.!?])\s+(?=[A-Z])", plot, maxsplit=1)[0]
    if len(first) <= limit:
        return first
    return first[:limit].rsplit(" ", 1)[0].rstrip(",;:") + "…"


def build_previews(archive: Path, movies: dict[int, dict]) -> dict[int, dict]:
    with tarfile.open(archive, "r:gz") as corpus:
        with io.TextIOWrapper(corpus.extractfile("MovieSummaries/plot_summaries.txt"), encoding="utf-8") as source:
            summaries = dict(line.rstrip("\n").split("\t", 1) for line in source if "\t" in line)
        matches = defaultdict(set)
        with io.TextIOWrapper(corpus.extractfile("MovieSummaries/movie.metadata.tsv"), encoding="utf-8") as source:
            for line in source:
                page_id, _, title, release, *_ = line.rstrip("\n").split("\t")
                if page_id.isascii() and page_id.isdigit() and summaries.get(page_id, "").strip():
                    matches[title_key(title), release[:4]].add(page_id)

    previews = {}
    aliases = {
        ("raiders of the lost ark", "1981"): "indiana jones and the raiders of the lost ark",
    }
    for movie_id, movie in movies.items():
        title = title_key(movie["title"])
        year = movie["year"]
        if not year:
            continue
        ids = matches.get((aliases.get((title, year), title), year), ())
        if len(ids) == 1:
            page_id = next(iter(ids))
            previews[movie_id] = {"text": plot_preview(summaries[page_id]), "wikipedia_id": page_id}
    return previews


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    args = parser.parse_args()
    movies = read_movies(args.data_dir / "ml-1m" / "movies.dat")
    previews = build_previews(args.archive, movies)
    output = args.data_dir / "plot_previews.json"
    output.write_text(json.dumps(previews, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Matched {len(previews):,} of {len(movies):,} movies. Wrote {output}.")


if __name__ == "__main__":
    main()
