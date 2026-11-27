"""Run the local MovieLens demo with feedback stored in SQLite."""

import argparse
from contextlib import closing
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sqlite3

import numpy as np

from .personalized import ItemCosineModel
from .plots import read_movies
from .pipeline import Rating, global_time_split, popularity_ranking, read_ratings


WEB_ROOT = Path(__file__).with_name("web")
ASSETS = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
    "/style.css": ("style.css", "text/css; charset=utf-8"),
}
REACTIONS = ("want_to_watch", "not_interested")


def load_catalog(data_dir: Path) -> tuple[list[dict], list[Rating]]:
    directory = data_dir / "ml-1m"
    train, _, _ = global_time_split(read_ratings(directory / "ratings.dat"))
    metadata = read_movies(directory / "movies.dat")
    previews_file = data_dir / "plot_previews.json"
    if previews_file.exists():
        previews = json.loads(previews_file.read_text(encoding="utf-8"))
        for movie_id, movie in metadata.items():
            preview = previews.get(str(movie_id))
            if preview:
                movie["plot"] = preview
    return [metadata[movie] for movie in popularity_ranking(train) if movie in metadata], train


def personalized_picks(model: ItemCosineModel, selected: set[int], movie_ids: set[int]) -> list[dict]:
    indices, scores = model.score_profile(selected)
    if not indices:
        return []

    recommendations = []
    for candidate_index in np.argsort(-scores, kind="stable"):
        candidate = model.catalog[candidate_index]
        if candidate in selected or candidate not in movie_ids:
            continue
        similarities = model.similarity[indices, candidate_index]
        closest_index = indices[int(np.argmax(similarities))]
        recommendations.append({
            "movie_id": candidate,
            "score": float(scores[candidate_index]),
            "closest_movie_id": model.catalog[closest_index],
            "closest_score": float(model.similarity[closest_index, candidate_index]),
        })
        if len(recommendations) == 10:
            break
    return recommendations


def make_handler(catalog: list[dict], database: Path, model: ItemCosineModel) -> type[BaseHTTPRequestHandler]:
    movie_ids = {movie["id"] for movie in catalog}
    database.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(database)) as connection, connection:
        connection.execute(
            """CREATE TABLE IF NOT EXISTS feedback (
                movie_id INTEGER PRIMARY KEY,
                reaction TEXT NOT NULL CHECK (reaction IN ('want_to_watch', 'not_interested')),
                updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )"""
        )

    class Handler(BaseHTTPRequestHandler):
        def send_content(self, status: int, payload: bytes, content_type: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(payload)

        def send_json(self, status: int, value: object) -> None:
            self.send_content(status, json.dumps(value).encode(), "application/json")

        def do_GET(self) -> None:
            if self.path in ASSETS:
                filename, content_type = ASSETS[self.path]
                self.send_content(200, (WEB_ROOT / filename).read_bytes(), content_type)
            elif self.path == "/api/catalog":
                self.send_json(200, catalog)
            elif self.path == "/api/feedback":
                with closing(sqlite3.connect(database)) as connection:
                    reactions = dict(connection.execute("SELECT movie_id, reaction FROM feedback"))
                self.send_json(200, reactions)
            else:
                self.send_json(404, {"error": "Not found"})

        def do_POST(self) -> None:
            if self.path not in ("/api/feedback", "/api/personalized"):
                self.send_json(404, {"error": "Not found"})
                return
            if self.headers.get_content_type() != "application/json":
                self.send_json(415, {"error": "Expected JSON"})
                return
            try:
                size = int(self.headers.get("Content-Length", "0"))
                limit = 32768 if self.path == "/api/personalized" else 1024
                if not 0 < size <= limit:
                    raise ValueError
                body = json.loads(self.rfile.read(size))
                if not isinstance(body, dict):
                    raise ValueError
            except ValueError:
                self.send_json(400, {"error": "Invalid JSON body"})
                return

            if self.path == "/api/personalized":
                selected = body.get("selected_ids")
                if not isinstance(selected, list) or any(type(movie) is not int or movie not in movie_ids for movie in selected):
                    self.send_json(400, {"error": "Invalid selection"})
                    return
                self.send_json(200, personalized_picks(model, set(selected), movie_ids))
                return

            movie, reaction = body.get("movie_id"), body.get("reaction")
            if type(movie) is not int or movie not in movie_ids or reaction not in (*REACTIONS, None):
                self.send_json(400, {"error": "Invalid movie or reaction"})
                return

            with closing(sqlite3.connect(database)) as connection, connection:
                if reaction is None:
                    connection.execute("DELETE FROM feedback WHERE movie_id = ?", (movie,))
                else:
                    connection.execute(
                        """INSERT INTO feedback (movie_id, reaction) VALUES (?, ?)
                        ON CONFLICT(movie_id) DO UPDATE SET
                            reaction = excluded.reaction, updated_at = CURRENT_TIMESTAMP""",
                        (movie, reaction),
                    )
            self.send_json(200, {"movie_id": movie, "reaction": reaction})

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--feedback-db", type=Path, default=Path("artifacts/feedback.sqlite3"))
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    try:
        catalog, train = load_catalog(args.data_dir)
    except FileNotFoundError:
        parser.exit(1, "MovieLens data is missing. Run PYTHONPATH=src python3 -m movie_rec download first.\n")
    model = ItemCosineModel.fit(train, popularity_ranking(train))
    with ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(catalog, args.feedback_db, model)) as server:
        print(f"Local URL: http://127.0.0.1:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
