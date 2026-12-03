"""Query saved TaxaResp predictions by title and abstract."""

import argparse
import gzip
import json
import sqlite3
import unicodedata
from collections import defaultdict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

DEFAULT_DATA = Path(__file__).resolve().parents[2] / "outputs" / "TaxaResp_Cases.sqlite3"
MAX_BODY = 128 * 1024
FORM_PATH = Path(__file__).with_name("case_lookup.html")


def json_bytes(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def normalize(value):
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


def prediction_trace(trace):
    """Export the prediction and its computation, including from older archives."""
    trace.pop("evaluation", None)
    stages = trace.get("intermediate_outputs", {})
    matching = stages.get("region_matching", {})
    for rows in (matching.get("raw_assignments", []), matching.get("final_assignments", []),
                 stages.get("member_ranking", [])):
        for row in rows:
            row.pop("is_gold", None)
    return trace


class Catalog:
    def __init__(self, path):
        self.lookup = defaultdict(list)
        self.summaries = {}
        self.inputs = {}
        self.traces = {}
        self.uri = path.resolve().as_uri() + "?mode=ro"
        if path.suffix == ".json":
            for trace in json.loads(path.read_text(encoding="utf-8"))["cases"]:
                task = trace["input"]
                self.add(task["task_id"], task["dataset"], task["title"],
                         task["abstract"], task["year"], trace["output"]["team_size"])
                self.traces[task["task_id"]] = json_bytes(prediction_trace(trace))
        else:
            with sqlite3.connect(self.uri, uri=True) as db:
                for row in db.execute("SELECT id, dataset, title, abstract, year, size FROM cases ORDER BY rowid"):
                    self.add(*row)
        self.index = json_bytes({"count": len(self.summaries), "cases": list(self.summaries.values())})
        self.input_index = json_bytes(list(self.inputs.values()))

    def add(self, task_id, dataset, title, abstract, year, size):
        if task_id in self.summaries:
            raise ValueError(f"Duplicate case ID {task_id}")
        self.lookup[normalize(title), normalize(abstract)].append(task_id)
        self.inputs[task_id] = dict(title=title, abstract=abstract, dataset=dataset, task_id=task_id)
        self.summaries[task_id] = dict(task_id=task_id, dataset=dataset, title=title,
                                       year=year, team_size=size, href="/cases/" + task_id)

    def get(self, task_id):
        if task_id not in self.summaries:
            return None
        if self.traces:
            return self.traces[task_id]
        with sqlite3.connect(self.uri, uri=True) as db:
            row = db.execute("SELECT trace FROM cases WHERE id=?", (task_id,)).fetchone()
        return json_bytes(prediction_trace(json.loads(gzip.decompress(row[0]))))


class CaseHandler(BaseHTTPRequestHandler):
    def respond(self, status, body, content_type="application/json; charset=utf-8"):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def error(self, status, message):
        self.respond(status, json_bytes({"error": message}))

    def do_GET(self):
        path = urlsplit(self.path).path.rstrip("/")
        catalog = self.server.catalog
        if path == "":
            return self.respond(200, self.server.form, "text/html; charset=utf-8")
        if path == "/case-inputs":
            return self.respond(200, catalog.input_index)
        if path == "/cases":
            return self.respond(200, catalog.index)
        if path.startswith("/cases/"):
            trace = catalog.get(path[len("/cases/"):])
            if trace is not None:
                return self.respond(200, trace)
        self.error(404, "Case or route not found.")

    do_HEAD = do_GET

    def do_POST(self):
        if urlsplit(self.path).path.rstrip("/") != "/cases/lookup":
            return self.error(404, "Route not found.")
        if self.headers.get_content_type() != "application/json":
            return self.error(415, "Send application/json.")
        try:
            size = int(self.headers["Content-Length"])
        except (TypeError, ValueError):
            return self.error(411, "A valid Content-Length is required.")
        if size < 0 or size > MAX_BODY:
            return self.error(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, "Invalid request size.")
        try:
            data = json.loads(self.rfile.read(size).decode("utf-8"))
        except (ValueError, RecursionError):
            return self.error(400, "Invalid JSON.")
        if not isinstance(data, dict) or not all(isinstance(data.get(k), str) for k in ("title", "abstract")):
            return self.error(400, "Both title and abstract must be strings.")
        title, abstract = normalize(data["title"]), normalize(data["abstract"])
        if not title:
            return self.error(400, "Title must contain text.")
        catalog = self.server.catalog
        ids = catalog.lookup.get((title, abstract), [])
        if not ids:
            return self.error(404, "No saved prediction matches this title and abstract.")
        if len(ids) > 1:
            return self.respond(409, json_bytes({"error": "Multiple saved cases match.", "case_ids": ids}))
        self.respond(200, catalog.get(ids[0]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    args = parser.parse_args()
    catalog = Catalog(args.data)
    with ThreadingHTTPServer((args.host, args.port), CaseHandler) as server:
        server.catalog = catalog
        server.form = FORM_PATH.read_bytes()
        print(f"Open http://{args.host}:{server.server_port}/ to query {len(catalog.summaries)} saved cases.", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
