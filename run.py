from __future__ import annotations

import argparse
import json
import mimetypes
import sys
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

from engine import ExerciseEngine, pretty_json, result_to_json


ROOT = Path(__file__).resolve().parent
WEB_ROOT = ROOT / "web"
ENGINE = ExerciseEngine(ROOT)


class LearningHandler(BaseHTTPRequestHandler):
    server_version = "CudaLearning/0.1"

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path

        if path == "/api/course":
            self.respond_json({"exercises": ENGINE.list_public_exercises()})
            return

        if path.startswith("/api/exercise/"):
            exercise_id = path.removeprefix("/api/exercise/")
            try:
                self.respond_json(ENGINE.get_public_exercise(exercise_id))
            except KeyError as error:
                self.respond_json({"error": str(error)}, status=HTTPStatus.NOT_FOUND)
            return

        if path.startswith("/api/solution/"):
            exercise_id = path.removeprefix("/api/solution/")
            try:
                self.respond_json(ENGINE.get_solution(exercise_id))
            except KeyError as error:
                self.respond_json({"error": str(error)}, status=HTTPStatus.NOT_FOUND)
            return

        if path == "/" or path == "/index.html":
            self.serve_static("index.html")
            return

        self.serve_static(path.lstrip("/"))

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path not in {"/api/save", "/api/reset", "/api/run"}:
            self.respond_json({"error": "Unknown endpoint"}, status=HTTPStatus.NOT_FOUND)
            return

        payload = self.read_json()
        exercise_id = payload.get("id", "")
        if not exercise_id:
            self.respond_json({"error": "Missing exercise id"}, status=HTTPStatus.BAD_REQUEST)
            return

        try:
            if parsed.path == "/api/save":
                code = payload.get("code", "")
                path = ENGINE.save_user_code(exercise_id, code)
                self.respond_json({"ok": True, "path": str(path)})
                return

            if parsed.path == "/api/reset":
                code = ENGINE.reset_user_code(exercise_id)
                self.respond_json({"ok": True, "code": code})
                return

            if parsed.path == "/api/run":
                code = payload.get("code", "")
                result = ENGINE.run_submission(exercise_id, code)
                self.respond_json(result_to_json(result))
                return
        except KeyError as error:
            self.respond_json({"error": str(error)}, status=HTTPStatus.NOT_FOUND)
        except Exception as error:  # pragma: no cover - defensive API boundary
            self.respond_json(
                {"error": f"{type(error).__name__}: {error}"},
                status=HTTPStatus.INTERNAL_SERVER_ERROR,
            )

    def log_message(self, fmt: str, *args) -> None:
        return

    def read_json(self) -> dict:
        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length).decode("utf-8") if length else "{}"
        return json.loads(body or "{}")

    def respond_json(self, data: dict, status: HTTPStatus = HTTPStatus.OK) -> None:
        payload = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def serve_static(self, relative_path: str) -> None:
        if not relative_path:
            relative_path = "index.html"

        candidate = (WEB_ROOT / relative_path).resolve()
        if WEB_ROOT not in candidate.parents and candidate != WEB_ROOT / "index.html":
            self.send_error(HTTPStatus.NOT_FOUND)
            return

        if not candidate.exists() or not candidate.is_file():
            self.send_error(HTTPStatus.NOT_FOUND)
            return

        content = candidate.read_bytes()
        mime_type, _ = mimetypes.guess_type(candidate.name)
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", f"{mime_type or 'application/octet-stream'}; charset=utf-8")
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)


def serve(host: str, port: int) -> None:
    server = ThreadingHTTPServer((host, port), LearningHandler)
    print(f"CUDA 学习器启动成功: http://{host}:{port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n已停止。")


def run_smoke_test() -> int:
    results = ENGINE.smoke_test()
    failed = False
    for exercise_id, result in results:
        marker = "PASS" if result.ok else "FAIL"
        print(f"[{marker}] {exercise_id}: {result.stage}")
        print(result.output)
        print()
        if not result.ok:
            failed = True
    return 1 if failed else 0


def print_course_json() -> int:
    print(pretty_json({"exercises": ENGINE.list_public_exercises()}))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="本地 CUDA 学习互动工具")
    subparsers = parser.add_subparsers(dest="command", required=True)

    serve_parser = subparsers.add_parser("serve", help="启动本地网页服务")
    serve_parser.add_argument("--host", default="127.0.0.1")
    serve_parser.add_argument("--port", type=int, default=8765)

    subparsers.add_parser("smoke-test", help="用标准答案跑一遍自测")
    subparsers.add_parser("dump-course", help="输出课程 JSON")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "serve":
        serve(args.host, args.port)
        return 0

    if args.command == "smoke-test":
        return run_smoke_test()

    if args.command == "dump-course":
        return print_course_json()

    parser.error("Unknown command")
    return 2


if __name__ == "__main__":
    sys.exit(main())
