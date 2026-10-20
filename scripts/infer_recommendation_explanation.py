"""Run local Adapter 4 inference once or serve the optional local API sidecar."""

from __future__ import annotations

import argparse
import json
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from promoterx.adapters import Task, route_task  # noqa: E402
from promoterx.recommendation_explanation import (  # noqa: E402
    RecommendationDatasetError,
    read_jsonl,
    validate_match_evidence,
)
from promoterx.recommendation_explanation_model import (  # noqa: E402
    generate_explanation,
    load_model,
)

MODEL_DIR = ROOT / "models" / "qwen3-vl-2b-hf"
MAX_REQUEST_BYTES = 1024 * 1024
MAX_BATCH_SIZE = 10


def _send_json(handler: BaseHTTPRequestHandler, status: int, value: dict[str, Any]) -> None:
    body = json.dumps(value, ensure_ascii=False).encode("utf-8")
    handler.send_response(status)
    handler.send_header("Content-Type", "application/json; charset=utf-8")
    handler.send_header("Content-Length", str(len(body)))
    handler.send_header("Cache-Control", "no-store")
    handler.end_headers()
    handler.wfile.write(body)


def _handler_class(model: Any, tokenizer: Any) -> type[BaseHTTPRequestHandler]:
    class RecommendationExplanationHandler(BaseHTTPRequestHandler):
        server_version = "PromoterXRecommendationExplanation/1.0"

        def do_GET(self) -> None:
            if self.path != "/health":
                _send_json(self, 404, {"error": "Not found"})
                return
            _send_json(
                self,
                200,
                {
                    "status": "ok",
                    "task": "recommendation_explanation",
                    "model": "Qwen3-VL-2B-Instruct",
                },
            )

        def do_POST(self) -> None:
            if self.path != "/v1/recommendation-explanations":
                _send_json(self, 404, {"error": "Not found"})
                return
            raw_length = self.headers.get("Content-Length", "")
            if not raw_length.isdigit():
                _send_json(self, 411, {"error": "Content-Length is required"})
                return
            length = int(raw_length)
            if length < 1 or length > MAX_REQUEST_BYTES:
                _send_json(self, 413, {"error": "Request body size is not allowed"})
                return
            try:
                payload = json.loads(self.rfile.read(length))
            except (UnicodeDecodeError, json.JSONDecodeError):
                _send_json(self, 400, {"error": "Request body must be valid JSON"})
                return
            items = payload.get("recommendations") if isinstance(payload, dict) else None
            if not isinstance(items, list) or not 1 <= len(items) <= MAX_BATCH_SIZE:
                _send_json(
                    self,
                    400,
                    {"error": f"recommendations must contain 1–{MAX_BATCH_SIZE} items"},
                )
                return

            verified_items = []
            try:
                for item in items:
                    if not isinstance(item, dict):
                        raise RecommendationDatasetError(
                            "Each recommendation must be an object"
                        )
                    product = item.get("product")
                    matches = validate_match_evidence(product, item.get("matches"))
                    verified_items.append((product, matches))
            except RecommendationDatasetError as error:
                _send_json(self, 400, {"error": str(error)})
                return

            explanations = []
            try:
                for product, matches in verified_items:
                    explanations.append(
                        generate_explanation(model, tokenizer, product, matches)
                    )
            except (RecommendationDatasetError, RuntimeError, ValueError) as error:
                print(f"Adapter 4 inference failed: {error}", file=sys.stderr)
                _send_json(self, 503, {"error": "Recommendation explanation model failed"})
                return
            _send_json(self, 200, {"explanations": explanations})

        def log_message(self, format: str, *args: Any) -> None:
            print(f"Adapter 4 HTTP: {format % args}", file=sys.stderr)

    return RecommendationExplanationHandler


def _run_server(host: str, port: int, model: Any, tokenizer: Any) -> None:
    server = HTTPServer((host, port), _handler_class(model, tokenizer))
    print(f"Adapter 4 inference listening on http://{host}:{port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("Stopping Adapter 4 inference service")
    finally:
        server.server_close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", required=True, help="Adapter 4 checkpoint directory")
    parser.add_argument("--model-dir", default=str(MODEL_DIR))
    parser.add_argument("--input", help="JSON file containing product and verified matches")
    parser.add_argument(
        "--serve",
        action="store_true",
        help="Serve the local API sidecar; adapter must be marked ready in the registry",
    )
    parser.add_argument("--host", choices=["127.0.0.1", "localhost"], default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8090)
    args = parser.parse_args()

    if args.serve:
        if not 1 <= args.port <= 65535:
            parser.error("--port must be between 1 and 65535")
        adapter = route_task(Task.RECOMMENDATION_EXPLANATION)
        if adapter.weights_path is None or Path(args.adapter).resolve() != adapter.weights_path.resolve():
            parser.error(
                "The requested checkpoint does not match the ready Adapter 4 registry path"
            )
    elif not args.input:
        parser.error("--input is required unless --serve is used")

    model, tokenizer = load_model(args.model_dir, args.adapter)
    if args.serve:
        _run_server(args.host, args.port, model, tokenizer)
        return

    records = read_jsonl(args.input) if Path(args.input).suffix.lower() == ".jsonl" else [
        json.loads(Path(args.input).read_text(encoding="utf-8"))
    ]
    if len(records) != 1:
        parser.error("--input must contain exactly one JSON example")
    record = records[0]
    product = record["product"]
    matches = validate_match_evidence(product, record["matches"])
    print(generate_explanation(model, tokenizer, product, matches))


if __name__ == "__main__":
    main()
