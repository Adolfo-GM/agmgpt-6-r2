"""The HTTP interface must stream actual model text and never execute it."""

import json
import threading
import unittest
from http.client import HTTPConnection
from pathlib import Path
from types import SimpleNamespace

from r2.launch import stop_server
from r2.server import ASSET_MAP, MODEL_NAME, App, request_options


class LocalOnly(unittest.TestCase):
    def setUp(self):
        self.app = App(0, checkpoint=Path(__file__), device="cpu")
        self.url = "127.0.0.1:" + str(self.app.server_port)
        self.requests = []

        def stream(**kwargs):
            self.requests.append(kwargs)
            yield {"type": "start", "device": "cpu", "history_used": len(kwargs["history"])}
            yield {"type": "token", "text": "Test 🐸"}
            yield {"type": "done", "text": "Test 🐸", "reason": "end"}

        self.app.bot = SimpleNamespace(stream=stream, device="cpu", info={"stage": "unit test"})
        self.app.stamp = Path(__file__).stat().st_mtime_ns
        self.worker = threading.Thread(
            target=lambda: self.app.serve_forever(poll_interval=0.03), daemon=True
        )
        self.worker.start()

    def tearDown(self):
        self.app.shutdown()
        self.worker.join(timeout=3)
        self.app.server_close()

    def call(self, method, path, obj=None, headers=None):
        conn = HTTPConnection(self.url, timeout=10)
        try:
            conn.request(
                method,
                path,
                json.dumps(obj) if obj is not None else None,
                headers={"Content-Type": "application/json", **(headers or {})},
            )
            response = conn.getresponse()
            return response.status, dict(response.getheaders()), response.read()
        finally:
            conn.close()

    def test_assets(self):
        for k in ASSET_MAP:
            status, headers, data = self.call("GET", k)
            self.assertEqual(status, 200)
            self.assertIn("default-src 'none'", headers["Content-Security-Policy"])
            self.assertEqual(headers["Cache-Control"], "no-store")
            self.assertGreater(len(data), 10)
        self.assertEqual(self.call("GET", "/unlisted")[0], 404)
        data = json.loads(self.call("GET", "/api/status")[2])
        self.assertTrue(data["preview"])
        self.assertEqual(data["model"], "AgmGPT-6-r2")

    def test_invalid(self):
        for obj in [
            None,
            "bad",
            {"message": " "},
            {"message": "x", "limit": -1},
            {"message": "x", "limit": True},
            {"message": "x", "history": [None]},
            {"message": "x", "history": [{"user": "u"}]},
            {"message": "x", "style": "unexpected"},
        ]:
            self.assertEqual(self.call("POST", "/api/chat", obj)[0], 400)
        self.assertEqual(self.requests, [])

    def test_origin(self):
        status, _, _ = self.call(
            "POST", "/api/chat", {"message": "Hello"}, {"Origin": "https://example.invalid"}
        )
        self.assertEqual(status, 403)
        self.assertEqual(self.requests, [])

    def test_stream(self):
        data = {"message": "Hi", "style": "focused", "history": [{"user": "a", "reply": "b"}]}
        status, headers, stream = self.call(
            "POST", "/api/chat", data, {"Origin": "http://" + self.url}
        )
        self.assertEqual(status, 200)
        self.assertIn("ndjson", headers["Content-Type"])
        events = [json.loads(line) for line in stream.splitlines()]
        self.assertEqual([e["type"] for e in events], ["start", "token", "done"])
        self.assertEqual(events[-1]["text"], "Test 🐸")
        self.assertEqual(self.requests[0]["history"], [("a", "b")])
        self.assertLess(
            self.requests[0]["temperature"], request_options({"message": "hello"})["temperature"]
        )

    def test_shutdown(self):
        self.assertEqual(self.call("POST", "/api/stop")[0], 403)
        h = {"X-AGM-Stop": MODEL_NAME}
        for request_header in [{"Origin": "http://" + self.url}, {"Sec-Fetch-Site": "same-origin"}]:
            self.assertEqual(
                self.call("POST", "/api/stop", headers={**h, **request_header})[0], 403
            )
        with self.app.lock:
            self.assertEqual(self.call("POST", "/api/stop", headers=h)[0], 409)
        self.assertTrue(self.worker.is_alive())
        stop_server(self.app.server_port)
        self.worker.join(timeout=3)
        self.assertFalse(self.worker.is_alive())


if __name__ == "__main__":
    unittest.main()
