#!/usr/bin/env python3
"""Tests for router.py — no real keys, no network. Run:
    python3 -m unittest test_router -v
    or: python3 test_router.py
"""
import io
import json
import os
import sys
import tempfile
import unittest
import urllib.error
from contextlib import redirect_stderr, redirect_stdout
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import router  # noqa: E402


class FakeResponse:
    """Minimal urlopen response (context manager with .read() and .status)."""

    def __init__(self, payload, status=200):
        self._payload = json.dumps(payload).encode("utf-8")
        self.status = status

    def read(self):
        return self._payload

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


GEMINI_OK = {
    "candidates": [{"content": {"parts": [{"text": "hello from gemini"}]}}],
    "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 5},
}

OPENAI_OK = {
    "choices": [{"message": {"content": "hello from groq"}}],
    "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
}


def http_error(url, code, message):
    body = json.dumps({"error": {"message": message}}).encode("utf-8")
    return urllib.error.HTTPError(url, code, "error", {}, io.BytesIO(body))


class RouterTestCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.config = os.path.join(self.tmp.name, "config.json")
        self.state = os.path.join(self.tmp.name, "state.json")
        self.env = os.path.join(self.tmp.name, ".env")
        with open(self.config, "w", encoding="utf-8") as f:
            json.dump(router.DEFAULT_CONFIG, f)
        # Fake keys only used inside tests, never real.
        self.keys = {
            "GEMINI_API_KEY": "test-gemini-FAKEKEY-111",
            "GROQ_API_KEY": "test-groq-FAKEKEY-222",
            "OPENROUTER_API_KEY": "test-openrouter-FAKEKEY-333",
        }
        self.env_patch = mock.patch.dict(os.environ, self.keys, clear=False)
        self.env_patch.start()
        self.requests = []  # (url, body-dict, headers) of every call

    def tearDown(self):
        self.env_patch.stop()
        self.tmp.cleanup()

    # -- helpers ---------------------------------------------------------
    def run_main(self, argv):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = router.main(argv + [
                "--config", self.config, "--state", self.state,
                "--env", self.env])
        return code, out.getvalue(), err.getvalue()

    def fake_urlopen(self, behaviour):
        """behaviour: list of ('ok', payload) or ('error', code, msg)."""
        calls = {"n": 0}

        def _fake(req, timeout=None):
            body = json.loads(req.data.decode("utf-8")) if req.data else {}
            headers = dict(req.header_items())
            self.requests.append((req.full_url, body, headers))
            kind = behaviour[min(calls["n"], len(behaviour) - 1)]
            calls["n"] += 1
            if kind[0] == "ok":
                return FakeResponse(kind[1])
            raise http_error(req.full_url, kind[1], kind[2])

        return _fake

    def read_state(self):
        with open(self.state, "r", encoding="utf-8") as f:
            return json.load(f)

    # -- parsing ---------------------------------------------------------
    def test_gemini_success(self):
        with mock.patch("urllib.request.urlopen",
                        self.fake_urlopen([("ok", GEMINI_OK)])):
            code, out, err = self.run_main(["ask", "hi"])
        self.assertEqual(code, 0)
        self.assertIn("hello from gemini", out)
        self.assertIn("answered by gemini", err)
        state = self.read_state()
        self.assertEqual(state["providers"]["gemini"]["requests"], 1)
        self.assertEqual(state["providers"]["gemini"]["tokens"], 15)

    def test_openai_compatible_success(self):
        with mock.patch("urllib.request.urlopen",
                        self.fake_urlopen([("ok", OPENAI_OK)])):
            code, out, err = self.run_main(
                ["ask", "hi", "--provider", "groq"])
        self.assertEqual(code, 0)
        self.assertIn("hello from groq", out)
        self.assertIn("answered by groq", err)
        state = self.read_state()
        self.assertEqual(state["providers"]["groq"]["tokens"], 15)

    def test_fallback_on_429(self):
        behaviour = [
            ("error", 429, "quota exceeded"),
            ("ok", OPENAI_OK),
        ]
        with mock.patch("urllib.request.urlopen",
                        self.fake_urlopen(behaviour)):
            code, out, err = self.run_main(["ask", "hi"])
        self.assertEqual(code, 0)
        self.assertIn("hello from groq", out)
        self.assertIn("failed", err)
        state = self.read_state()
        self.assertEqual(state["providers"]["gemini"]["requests"], 1)
        self.assertEqual(state["providers"]["gemini"]["failures"], 1)
        self.assertEqual(state["providers"]["groq"]["requests"], 1)

    def test_fallback_on_auth_failure(self):
        behaviour = [
            ("error", 401, "bad api key"),
            ("ok", OPENAI_OK),
        ]
        with mock.patch("urllib.request.urlopen",
                        self.fake_urlopen(behaviour)):
            code, out, err = self.run_main(["ask", "hi"])
        self.assertEqual(code, 0)
        self.assertIn("hello from groq", out)
        self.assertIn("401", err)

    def test_all_providers_fail_returns_1(self):
        behaviour = [("error", 429, "quota exceeded")] * 3
        with mock.patch("urllib.request.urlopen",
                        self.fake_urlopen(behaviour)):
            code, out, err = self.run_main(["ask", "hi"])
        self.assertEqual(code, 1)
        self.assertIn("all providers failed", err)

    def test_missing_keys_returns_1_with_hint(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            code, out, err = self.run_main(["ask", "hi"])
        self.assertEqual(code, 1)
        self.assertIn("no API key", err)
        self.assertIn(".env", err)

    def test_daily_request_limit_skips_provider(self):
        state = router.empty_state()
        state["providers"]["gemini"] = {
            "requests": 20, "tokens": 0, "failures": 0}
        with open(self.state, "w", encoding="utf-8") as f:
            json.dump(state, f)
        with mock.patch("urllib.request.urlopen",
                        self.fake_urlopen([("ok", OPENAI_OK)])):
            code, out, err = self.run_main(["ask", "hi"])
        self.assertEqual(code, 0)
        self.assertIn("hello from groq", out)
        self.assertIn("daily request limit reached", err)
        self.assertEqual(len(self.requests), 1)
        self.assertIn("groq", self.requests[0][0])

    def test_daily_token_limit_skips_provider(self):
        state = router.empty_state()
        state["providers"]["gemini"] = {
            "requests": 20, "tokens": 0, "failures": 0}
        state["providers"]["groq"] = {
            "requests": 0, "tokens": 200000, "failures": 0}
        with open(self.state, "w", encoding="utf-8") as f:
            json.dump(state, f)
        # gemini is request-capped and groq is token-capped -> openrouter.
        with mock.patch("urllib.request.urlopen",
                        self.fake_urlopen([("ok", OPENAI_OK)])):
            code, out, err = self.run_main(["ask", "hi"])
        self.assertEqual(code, 0)
        self.assertIn("hello from groq", out)
        self.assertIn("daily request limit reached", err)
        self.assertIn("daily token limit reached", err)
        self.assertEqual(len(self.requests), 1)
        self.assertIn("openrouter", self.requests[0][0])

    def test_state_resets_at_midnight_utc(self):
        state = router.empty_state()
        state["date"] = "2000-01-01"
        state["providers"]["gemini"] = {
            "requests": 20, "tokens": 999, "failures": 3}
        with open(self.state, "w", encoding="utf-8") as f:
            json.dump(state, f)
        with mock.patch("urllib.request.urlopen",
                        self.fake_urlopen([("ok", GEMINI_OK)])):
            code, out, err = self.run_main(["ask", "hi"])
        self.assertEqual(code, 0)
        new_state = self.read_state()
        self.assertEqual(new_state["date"], router.today_utc())
        self.assertEqual(new_state["providers"]["gemini"]["requests"], 1)
        self.assertEqual(new_state["providers"]["gemini"]["failures"], 0)

    def test_status_output(self):
        with mock.patch("urllib.request.urlopen",
                        self.fake_urlopen([("ok", GEMINI_OK)])):
            self.run_main(["ask", "hi"])
        code, out, err = self.run_main(["status"])
        self.assertEqual(code, 0)
        self.assertIn("gemini", out)
        self.assertIn("groq", out)
        self.assertIn("openrouter", out)
        # gemini used 1 of 20 -> 19 left; groq untouched -> 1000 left.
        self.assertIn("19", out)
        self.assertIn("1000", out)

    def test_providers_command(self):
        code, out, err = self.run_main(["providers"])
        self.assertEqual(code, 0)
        self.assertIn("gemini", out)
        self.assertIn("groq", out)
        self.assertIn("openrouter", out)

    def test_model_override_is_sent(self):
        with mock.patch("urllib.request.urlopen",
                        self.fake_urlopen([("ok", OPENAI_OK)])):
            code, out, err = self.run_main(
                ["ask", "hi", "--provider", "groq",
                 "--model", "openai/gpt-oss-20b"])
        self.assertEqual(code, 0)
        self.assertEqual(self.requests[0][1]["model"], "openai/gpt-oss-20b")

    def test_prompt_from_file(self):
        prompt_file = os.path.join(self.tmp.name, "task.txt")
        with open(prompt_file, "w", encoding="utf-8") as f:
            f.write("file prompt here")
        with mock.patch("urllib.request.urlopen",
                        self.fake_urlopen([("ok", GEMINI_OK)])):
            code, out, err = self.run_main(["ask", "--file", prompt_file])
        self.assertEqual(code, 0)
        sent = self.requests[0][1]["contents"][0]["parts"][0]["text"]
        self.assertEqual(sent, "file prompt here")

    def test_prompt_from_stdin(self):
        with mock.patch("urllib.request.urlopen",
                        self.fake_urlopen([("ok", GEMINI_OK)])), \
                mock.patch.object(sys, "stdin", io.StringIO("stdin prompt")):
            code, out, err = self.run_main(["ask"])
        self.assertEqual(code, 0)
        sent = self.requests[0][1]["contents"][0]["parts"][0]["text"]
        self.assertEqual(sent, "stdin prompt")

    def test_empty_prompt_returns_2(self):
        code, out, err = self.run_main(["ask", "   "])
        self.assertEqual(code, 2)
        self.assertIn("empty prompt", err)

    # -- key safety ------------------------------------------------------
    def test_keys_never_appear_in_output(self):
        secret = "test-gemini-FAKEKEY-111"
        behaviour = [
            ("error", 401, "bad api key"),
            ("error", 429, "quota exceeded"),
            ("error", 500, "server error"),
        ]
        with mock.patch("urllib.request.urlopen",
                        self.fake_urlopen(behaviour)):
            code, out, err = self.run_main(["ask", "hi"])
        self.assertEqual(code, 1)
        combined = out + err
        self.assertNotIn(secret, combined)
        self.assertNotIn("FAKEKEY-222", combined)
        self.assertNotIn("FAKEKEY-333", combined)
        # No Authorization header content anywhere in output.
        self.assertNotIn("Bearer", combined)
        self.assertNotIn("x-goog-api-key", combined)

    def test_env_file_loading(self):
        with open(self.env, "w", encoding="utf-8") as f:
            f.write('# comment\nGEMINI_API_KEY="env-file-key-999"\n'
                    "GROQ_API_KEY='single-quoted-key'\n")
        with mock.patch.dict(os.environ, {}, clear=True):
            router.load_env_file(self.env)
            self.assertEqual(os.environ.get("GEMINI_API_KEY"),
                             "env-file-key-999")
            self.assertEqual(os.environ.get("GROQ_API_KEY"),
                             "single-quoted-key")

    def test_env_does_not_overwrite_real_env(self):
        with open(self.env, "w", encoding="utf-8") as f:
            f.write("GEMINI_API_KEY=from-file\n")
        with mock.patch.dict(os.environ, {"GEMINI_API_KEY": "from-env"}):
            router.load_env_file(self.env)
            self.assertEqual(os.environ["GEMINI_API_KEY"], "from-env")

    def test_token_estimate_when_api_reports_none(self):
        no_usage = {"choices": [{"message": {"content": "short"}}]}
        with mock.patch("urllib.request.urlopen",
                        self.fake_urlopen([("ok", no_usage)])):
            code, out, err = self.run_main(
                ["ask", "hi", "--provider", "groq"])
        self.assertEqual(code, 0)
        state = self.read_state()
        # prompt "hi" (1 token est) + "short" (1 token est) = 2
        self.assertEqual(state["providers"]["groq"]["tokens"], 2)

    def test_config_defaults_when_file_missing(self):
        os.remove(self.config)
        config = router.load_config(self.config)
        self.assertEqual(config["order"], ["gemini", "groq", "openrouter"])
        self.assertEqual(config["providers"]["groq"]["model"],
                         "openai/gpt-oss-120b")


if __name__ == "__main__":
    unittest.main(verbosity=2)
