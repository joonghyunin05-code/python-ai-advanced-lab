"""Ollama 서버를 호출하지 않고 요청 형식, 응답 검증, 대체 요약을 점검한다."""

import http.client
import json
import unittest
from unittest.mock import patch

from local_brief import make_brief


class BriefTest(unittest.TestCase):
    def setUp(self):
        self.metrics = {"tp": 6, "fp": 3, "tn": 20, "fn": 1}
        self.model = "qwen3:8b"
        self.client = self.enterContext(patch("local_brief.http.client.HTTPConnection"))
        self.conn = self.client.return_value
        self.response = self.conn.getresponse.return_value
        self.response.status = 200

    def reply(self, content):
        packet = {"done": True, "message": {"content": content}}
        self.response.read.return_value = json.dumps(packet).encode()

    def assert_fallback(self):
        summary = make_brief(self.metrics, self.model)
        self.assertEqual(summary["mode"], "fallback")
        self.assertTrue(summary["error"])
        self.assertEqual(summary["text"], make_brief(self.metrics)["text"])
        self.assertEqual(summary["topic"], "fn")

    def test_offline(self):
        summary = make_brief(self.metrics)
        self.assertEqual(summary["mode"], "offline")
        self.assertIsNone(summary["error"])
        self.assertIn("평가 30건", summary["text"])
        self.assertEqual(summary["topic"], "fn")
        self.assertEqual(make_brief(dict(self.metrics, fn=0))["topic"], "fp")
        self.assertEqual(make_brief(dict(self.metrics, fn=0, fp=0))["topic"], "coverage")
        self.client.assert_not_called()

    def test_valid_choice_and_request(self):
        self.reply(json.dumps(dict(self.metrics, topic="fp")))
        summary = make_brief(self.metrics, self.model)
        self.assertEqual((summary["mode"], summary["topic"]), ("ollama", "fp"))
        self.assertIsNone(summary["error"])
        self.client.assert_called_once_with("127.0.0.1", 11434, timeout=120)
        method, endpoint, data, headers = self.conn.request.call_args.args
        self.assertEqual((method, endpoint), ("POST", "/api/chat"))
        self.assertEqual(headers["Content-Type"], "application/json")
        body = json.loads(data)
        self.assertEqual(body["model"], self.model)
        self.assertIs(body["stream"], False)
        self.assertIs(body["think"], False)
        self.assertEqual(body["format"]["properties"]["topic"]["enum"], ["fn", "fp"])
        self.assertIs(body["format"]["additionalProperties"], False)
        self.conn.close.assert_called_once()

    def test_invalid_input_is_never_sent(self):
        for bad in ({"tp": 1}, dict(self.metrics, log="secret"), dict(self.metrics, fp=-1),
                    dict(self.metrics, fn=True), dict(self.metrics, fp=3.0)):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                make_brief(bad, self.model)
        for model in ("qwen3:cloud", "https://invalid.example", ""):
            self.assertEqual(make_brief(self.metrics, model)["mode"], "fallback")
        self.client.assert_not_called()

    def test_invalid_content(self):
        valid = dict(self.metrics, topic="fn")
        for bad in (dict(valid, fn=True), dict(valid, tp=7), dict(valid, tp=6.0),
                    dict(valid, topic="coverage"), dict(valid, topic="unknown"),
                    dict(valid, extra="untrusted"), {}, []):
            with self.subTest(bad=bad):
                self.reply(json.dumps(bad))
                self.assert_fallback()
        self.reply('{"topic":"fp",' + json.dumps(valid)[1:])
        self.assert_fallback()

    def test_http_status(self):
        for status in (302, 404, 500):
            self.response.status = status
            self.assert_fallback()
        self.assertEqual(self.client.call_count, 3)

    def test_transport_failure(self):
        for exc in (TimeoutError(), EOFError(), ConnectionRefusedError(),
                    http.client.IncompleteRead(b"")):
            self.conn.getresponse.side_effect = exc
            self.assert_fallback()
        self.assertEqual(self.conn.close.call_count, 4)

    def test_bad_response(self):
        for body in (b"", b"{", b"null", b'{"done": false}', b" " * 65537):
            self.response.read.return_value = body
            self.assert_fallback()


if __name__ == "__main__":
    unittest.main()
