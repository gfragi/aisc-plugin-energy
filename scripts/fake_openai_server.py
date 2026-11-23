"""A local OpenAI-compatible chat endpoint for tests, the contract snapshot and demos: no model, no network.

Each reply has a fixed number of output tokens (`completion_tokens`, default 20) and counts the prompt's
words as input tokens. `server.mode` switches the next replies to "ok", "no-usage", "error" (HTTP 500)
or "slow" (waits `server.delay_s` before answering). `server.received` records every request.

Usage:
    uv run python scripts/fake_openai_server.py --port 8099   # then use http://127.0.0.1:8099/v1
"""

import argparse
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Self


class FakeOpenAIServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, port: int = 0, completion_tokens: int = 20, model: str = "fake-llm-3b"):
        super().__init__(("127.0.0.1", port), _Handler)
        self.completion_tokens = completion_tokens
        self.model = model
        self.mode = "ok"
        self.delay_s = 1.0
        self.received: list[dict] = []
        self._thread: threading.Thread | None = None

    @property
    def url(self) -> str:
        """The base URL, as an AISC LLM component holds it."""
        return f"http://127.0.0.1:{self.server_port}/v1"

    def start(self) -> Self:
        self._thread = threading.Thread(target=self.serve_forever, daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self.shutdown()
        self.server_close()

    def __enter__(self) -> Self:
        return self.start()

    def __exit__(self, *exc) -> None:
        self.stop()


class _Handler(BaseHTTPRequestHandler):
    server: FakeOpenAIServer

    def do_GET(self):
        if self.path.rstrip("/").endswith("/models"):
            self._reply(200, {"object": "list", "data": [{"id": self.server.model, "object": "model"}]})
        else:
            self._reply(404, {"error": "not found"})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.received.append({"path": self.path, "headers": dict(self.headers), "body": body})
        mode = self.server.mode
        if mode == "error":
            self._reply(500, {"error": {"message": "internal error"}})
            return
        if mode == "slow":
            time.sleep(self.server.delay_s)
        prompt = " ".join(str(m.get("content", "")) for m in body.get("messages", []))
        reply = {
            "id": "chatcmpl-fake",
            "object": "chat.completion",
            "model": body.get("model") or self.server.model,
            "choices": [
                {"index": 0, "message": {"role": "assistant", "content": "ok " * 5}, "finish_reason": "length"}
            ],
        }
        if mode != "no-usage":
            tokens = min(self.server.completion_tokens, int(body.get("max_tokens") or 10**9))
            reply["usage"] = {
                "prompt_tokens": len(prompt.split()),
                "completion_tokens": tokens,
                "total_tokens": len(prompt.split()) + tokens,
            }
        self._reply(200, reply)

    def _reply(self, status: int, payload: dict) -> None:
        data = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", type=int, default=8099)
    parser.add_argument("--completion-tokens", type=int, default=20)
    args = parser.parse_args()
    server = FakeOpenAIServer(args.port, args.completion_tokens)
    print(f"Fake OpenAI-compatible endpoint at {server.url} (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.server_close()


if __name__ == "__main__":
    main()
