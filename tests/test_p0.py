import os
import uuid
import unittest
from pathlib import Path
from contextlib import ExitStack

os.environ["PYTHON_DOTENV_DISABLED"] = "1"
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect
import main

ORIGIN = "http://testserver"
HEADERS = {"origin": ORIGIN}
FORM = dict(username="sample_a", password="test pass 123", name="<b>Mai</b>")


class Safety(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        path = Path("test-output") / (uuid.uuid4().hex + ".sqlite3")
        path.parent.mkdir(exist_ok=True)
        self.stack.callback(path.unlink, missing_ok=True)
        self.app = main.create_app(db_path=path, offline=True, origins=[ORIGIN])
        self.c = TestClient(self.app, headers=HEADERS)
        self.stack.enter_context(self.c)

    def auth(self, mode="register", **change):
        return self.c.post("/api/auth/" + mode, json={**FORM, **change})

    def test_wrong_password_never_replaces_user(self):
        self.assertEqual(self.auth().status_code, 200)
        self.c.post("/api/auth/logout")
        self.assertEqual(self.auth("login", password="wrong password").status_code, 401)
        self.assertEqual(self.auth("login", username="unregistered").status_code, 401)
        result = self.auth("login", remember=True)
        self.assertEqual(result.json()["user"]["name"], FORM["name"])
        self.assertNotIn("token", result.json())
        self.assertIn("HttpOnly", result.headers["set-cookie"])
        self.assertIn("Max-Age", result.headers["set-cookie"])
        self.assertEqual(self.c.get("/api/auth/me").status_code, 200)
        self.c.post("/api/auth/logout")
        self.assertEqual(self.c.get("/api/auth/me").status_code, 401)

    def test_no_false_health(self):
        self.assertEqual(self.c.get("/health").json(), {"status": "alive"})
        self.assertEqual(self.c.get("/ready").json()["stt"], "unavailable")

    def test_scoped_sessions(self):
        self.assertEqual(self.auth().status_code, 200)
        sid = self.c.post("/api/conversations").json()["session_id"]
        self.c.post("/api/auth/logout")
        self.assertEqual(self.auth(username="sample_b").status_code, 200)
        self.assertEqual(self.c.get("/api/conversations").json(), [])
        for method in (self.c.get, self.c.delete):
            self.assertEqual(method("/api/conversations/" + sid).status_code, 404)
        with self.c.websocket_connect("/ws/audio") as ws:
            session = ws.receive_json()
            self.assertNotEqual(session["session_id"], sid)
            ws.send_json(dict(type="set_session", session_id=sid))
            self.assertEqual(ws.receive_json()["code"], "session_denied")

    def test_origin_and_guest(self):
        with self.assertRaises(WebSocketDisconnect):
            with self.c.websocket_connect("/ws/audio"):
                self.fail("anonymous socket")
        self.assertEqual(self.c.post("/api/auth/demo").json()["user"]["role"], "guest")
        with self.assertRaises(WebSocketDisconnect):
            with self.c.websocket_connect("/ws/audio", headers={"origin": "https://bad.invalid"}):
                self.fail("cross-origin socket")
        self.assertEqual(
            self.c.post("/api/auth/demo", headers={"origin": "https://bad.invalid"}).status_code, 403
        )

    def test_invalid_settings_and_legacy(self):
        self.c.post("/api/auth/demo")
        with self.c.websocket_connect("/ws/audio") as ws:
            self.assertEqual(ws.receive_json()["type"], "session_init")
            ws.send_json({"type": "update_settings", "threshold": -1})
            self.assertEqual(ws.receive_json()["type"], "error")
            ws.send_json({"type": "ping"})
            self.assertEqual(ws.receive_json()["type"], "pong")
            ws.send_json({"type": "user_text", "text": "hi"})
            items = []
            while True:
                m = ws.receive_json()
                items.append(m["type"])
                if m["type"] == "error":
                    break
            self.assertIn("bot_thinking", items)
            self.assertNotIn("tts_stream_start", items)
