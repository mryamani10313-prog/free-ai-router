#!/usr/bin/env python3
"""Free AI router — combine small free allowances from several AI providers.

One prompt goes in; the router tries providers in order (Gemini -> Groq ->
OpenRouter free by default) and automatically falls back to the next one
when a provider is out of quota (429), refuses auth, or fails. It reports
which provider answered and tracks daily usage in a local state file.

Stdlib only — runs on plain Python 3.8+ on Linux, macOS and Windows.
No key is ever printed or logged. Keys come only from environment
variables or a local .env file (which must never be committed).

Usage:
    python3 router.py status
    python3 router.py ask "write a Python function that ..."
    python3 router.py ask --file task.txt
    echo "hello" | python3 router.py ask
    python3 router.py ask "prompt" --provider groq
    python3 router.py providers
"""

import argparse
import json
import os
import sys
import urllib.error
import urllib.request
from datetime import datetime, timezone

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
VERSION = "1.0.0"

# ---------------------------------------------------------------------------
# Defaults. Model IDs change fast — check the vendor's model list and edit
# config.json. These defaults are from research done in Dec 2026:
#   Gemini free tier: best free model is Gemini 4 Hydrogen (~20 req/day).
#   The exact API model ID must be confirmed in AI Studio; the default
#   below is a known free Flash-Lite ID. Update config.json if AI Studio
#   shows a different ID for the free tier.
#   Groq free: openai/gpt-oss-120b (verified in Groq docs).
#   OpenRouter free: IDs churn; check https://openrouter.ai/models
#   and use a model ending in :free.
# ---------------------------------------------------------------------------
DEFAULT_CONFIG = {
    "_comment": (
        "Model IDs change often. Check the model list in AI Studio, "
        "OpenRouter, and the Groq console, then update the 'model' values "
        "below. 'daily_requests' / 'daily_tokens' are the free-tier caps "
        "from Dec 2026 research (null = no token cap tracked)."
    ),
    "order": ["gemini", "groq", "openrouter"],
    "timeout_seconds": 60,
    "providers": {
        "gemini": {
            "model": "gemini-4-hydrogen",
            "daily_requests": 20,
            "daily_tokens": None,
        },
        "groq": {
            "model": "openai/gpt-oss-120b",
            "daily_requests": 1000,
            "daily_tokens": 200000,
        },
        "openrouter": {
            "model": "google/gemma-3-27b-it:free",
            "daily_requests": 50,
            "daily_tokens": None,
        },
    },
}

# Provider endpoints. Kind "gemini" uses Google's generateContent API;
# kind "openai" uses the OpenAI-compatible chat/completions API.
PROVIDER_DEFS = {
    "gemini": {
        "env": "GEMINI_API_KEY",
        "kind": "gemini",
        "url": "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
    },
    "groq": {
        "env": "GROQ_API_KEY",
        "kind": "openai",
        "url": "https://api.groq.com/openai/v1/chat/completions",
    },
    "openrouter": {
        "env": "OPENROUTER_API_KEY",
        "kind": "openai",
        "url": "https://openrouter.ai/api/v1/chat/completions",
    },
}


class ProviderError(Exception):
    """A provider call failed. status is the HTTP code (0 = non-HTTP)."""

    def __init__(self, status, message):
        super().__init__(message)
        self.status = status
        self.message = message


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def today_utc():
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


def estimate_tokens(text):
    """Rough token estimate (~4 chars per token) when the API reports none."""
    return max(1, len(text) // 4)


def load_env_file(path):
    """Load KEY=VALUE lines from a .env file into os.environ (no overwrite).

    Never prints anything. Malformed lines are ignored.
    """
    if not path or not os.path.exists(path):
        return
    try:
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, _, value = line.partition("=")
                key = key.strip()
                value = value.strip().strip('"').strip("'")
                if key and key not in os.environ:
                    os.environ[key] = value
    except OSError:
        pass


def load_config(path):
    """Load config.json, merged over DEFAULT_CONFIG (missing file = defaults)."""
    config = json.loads(json.dumps(DEFAULT_CONFIG))  # deep copy
    if path and os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            user = json.load(f)
        for key in ("order", "timeout_seconds"):
            if key in user:
                config[key] = user[key]
        for name, values in (user.get("providers") or {}).items():
            if name in config["providers"]:
                config["providers"][name].update(values)
            else:
                config["providers"][name] = values
    return config


def empty_state():
    return {"date": today_utc(), "providers": {}}


def load_state(path):
    """Load usage state; resets counts when the stored date is not today (UTC)."""
    state = empty_state()
    if path and os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                stored = json.load(f)
            if isinstance(stored, dict) and stored.get("date") == today_utc():
                state = stored
        except (OSError, ValueError):
            state = empty_state()
    if state.get("date") != today_utc():
        state = empty_state()
    for name in PROVIDER_DEFS:
        state.setdefault("providers", {}).setdefault(
            name, {"requests": 0, "tokens": 0, "failures": 0}
        )
    return state


def save_state(path, state):
    """Atomic save (temp file + rename) so a crash cannot corrupt the file."""
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2)
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# HTTP layer (never logs headers, URLs with keys, or key values)
# ---------------------------------------------------------------------------
def _error_message(exc):
    try:
        raw = exc.read().decode("utf-8", "replace")
        data = json.loads(raw)
        err = data.get("error")
        if isinstance(err, dict):
            return str(err.get("message", ""))[:200] or "HTTP %s" % exc.code
        if isinstance(err, str):
            return err[:200]
    except Exception:
        pass
    return "HTTP %s" % exc.code


def post_json(url, headers, body, timeout):
    data = json.dumps(body).encode("utf-8")
    # Browser-like User-Agent: Groq's front door (Cloudflare) drops
    # requests carrying Python-urllib's default UA ("Remote end closed
    # connection") and sometimes answers them 403. Verified 2026-12-09:
    # default UA fails, browser UA returns 200 on the same request.
    req = urllib.request.Request(
        url,
        data=data,
        headers=dict(headers, **{
            "Content-Type": "application/json",
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/120.0 Safari/537.36"
            ),
        }),
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raise ProviderError(exc.code, _error_message(exc))
    except urllib.error.URLError as exc:
        raise ProviderError(0, "network error: %s" % exc.reason)
    except TimeoutError:
        raise ProviderError(0, "request timed out")
    except OSError as exc:
        raise ProviderError(0, "network error: %s" % exc)


def call_gemini(key, model, prompt, max_tokens, timeout):
    url = PROVIDER_DEFS["gemini"]["url"].format(model=model)
    body = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"maxOutputTokens": max_tokens},
    }
    _, data = post_json(url, {"x-goog-api-key": key}, body, timeout)
    candidates = data.get("candidates") or []
    if not candidates:
        reason = (data.get("promptFeedback") or {}).get("blockReason", "unknown")
        raise ProviderError(0, "Gemini blocked the request (%s)" % reason)
    parts = (candidates[0].get("content") or {}).get("parts") or []
    text = "".join(p.get("text", "") for p in parts)
    usage = data.get("usageMetadata") or {}
    tokens = None
    if usage:
        tokens = (usage.get("promptTokenCount") or 0) + (
            usage.get("candidatesTokenCount") or 0
        )
    return text, tokens


def call_openai_compatible(url, key, model, prompt, max_tokens, timeout,
                           extra_headers=None):
    headers = {"Authorization": "Bearer %s" % key}
    if extra_headers:
        headers.update(extra_headers)
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
    }
    _, data = post_json(url, headers, body, timeout)
    choices = data.get("choices") or []
    if not choices:
        raise ProviderError(0, "empty response (no choices)")
    text = (choices[0].get("message") or {}).get("content") or ""
    usage = data.get("usage") or {}
    tokens = usage.get("total_tokens")
    return text, tokens


def call_provider(name, key, model, prompt, max_tokens, timeout):
    """Dispatch one provider call. Returns (text, tokens_used_or_None)."""
    kind = PROVIDER_DEFS[name]["kind"]
    if kind == "gemini":
        return call_gemini(key, model, prompt, max_tokens, timeout)
    url = PROVIDER_DEFS[name]["url"]
    extra = None
    if name == "openrouter":
        extra = {
            "HTTP-Referer": "https://github.com/",
            "X-Title": "free-ai-router",
        }
    return call_openai_compatible(url, key, model, prompt, max_tokens,
                                  timeout, extra)


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------
def resolve_paths(args):
    config_path = args.config or os.path.join(SCRIPT_DIR, "config.json")
    state_path = args.state or os.path.join(SCRIPT_DIR, "state.json")
    env_path = args.env or os.path.join(SCRIPT_DIR, ".env")
    return config_path, state_path, env_path


def provider_status(config, state, name):
    """One row of status info for a provider (no key value anywhere)."""
    key_set = bool(os.environ.get(PROVIDER_DEFS[name]["env"]))
    usage = state["providers"].get(
        name, {"requests": 0, "tokens": 0, "failures": 0})
    cfg = config["providers"].get(name, {})
    req_limit = cfg.get("daily_requests")
    tok_limit = cfg.get("daily_tokens")
    req_left = "—" if req_limit is None else max(0, req_limit - usage["requests"])
    tok_left = "—" if tok_limit is None else max(0, tok_limit - usage["tokens"])
    return {
        "name": name,
        "model": cfg.get("model", "?"),
        "key": "yes" if key_set else "no",
        "requests": usage["requests"],
        "tokens": usage["tokens"],
        "failures": usage["failures"],
        "requests_left": req_left,
        "tokens_left": tok_left,
    }


def cmd_status(args):
    config_path, state_path, env_path = resolve_paths(args)
    load_env_file(env_path)
    config = load_config(config_path)
    state = load_state(state_path)
    print("Free AI router — status (%s UTC)" % today_utc())
    print("%-12s %-5s %-10s %-10s %-12s %-12s %-9s" % (
        "provider", "key", "requests", "tokens", "reqs left",
        "tokens left", "failures"))
    for name in config["order"]:
        if name not in PROVIDER_DEFS:
            continue
        row = provider_status(config, state, name)
        print("%-12s %-5s %-10s %-10s %-12s %-12s %-9s" % (
            row["name"], row["key"], row["requests"], row["tokens"],
            row["requests_left"], row["tokens_left"], row["failures"]))
    return 0


def cmd_providers(args):
    config_path, _, env_path = resolve_paths(args)
    load_env_file(env_path)
    config = load_config(config_path)
    print("Providers (tried in this order):")
    for name in config["order"]:
        if name not in PROVIDER_DEFS:
            print("  - %s: unknown provider, skipped" % name)
            continue
        cfg = config["providers"].get(name, {})
        key_set = bool(os.environ.get(PROVIDER_DEFS[name]["env"]))
        print("  - %s (model %s, key: %s, daily cap: %s requests%s)" % (
            name, cfg.get("model", "?"), "set" if key_set else "missing",
            cfg.get("daily_requests", "?"),
            (", %s tokens" % cfg["daily_tokens"])
            if cfg.get("daily_tokens") else ""))
    return 0


def cmd_ask(args):
    config_path, state_path, env_path = resolve_paths(args)
    load_env_file(env_path)
    config = load_config(config_path)
    state = load_state(state_path)

    if args.file:
        with open(args.file, "r", encoding="utf-8") as f:
            prompt = f.read()
    elif args.prompt:
        prompt = args.prompt
    else:
        prompt = sys.stdin.read()
    prompt = prompt.strip()
    if not prompt:
        print("error: empty prompt (pass text, --file, or stdin)", file=sys.stderr)
        return 2

    names = [args.provider] if args.provider else list(config["order"])
    timeout = config.get("timeout_seconds", 60)
    failures = []
    for name in names:
        if name not in PROVIDER_DEFS:
            print("[%s] unknown provider, skipped" % name, file=sys.stderr)
            continue
        key = os.environ.get(PROVIDER_DEFS[name]["env"])
        if not key:
            print("[%s] skipped: no API key configured" % name, file=sys.stderr)
            continue
        cfg = config["providers"].get(name, {})
        model = args.model or cfg.get("model")
        usage = state["providers"].setdefault(
            name, {"requests": 0, "tokens": 0, "failures": 0})
        req_limit = cfg.get("daily_requests")
        tok_limit = cfg.get("daily_tokens")
        if req_limit is not None and usage["requests"] >= req_limit:
            print("[%s] skipped: daily request limit reached (%d)"
                  % (name, req_limit), file=sys.stderr)
            continue
        if tok_limit is not None and usage["tokens"] >= tok_limit:
            print("[%s] skipped: daily token limit reached (%d)"
                  % (name, tok_limit), file=sys.stderr)
            continue
        usage["requests"] += 1
        try:
            text, used_tokens = call_provider(
                name, key, model, prompt, args.max_tokens, timeout)
        except ProviderError as exc:
            usage["failures"] += 1
            save_state(state_path, state)
            failures.append((name, exc))
            print("[%s] failed (%s): %s" % (name, exc.status or "error",
                                            exc.message), file=sys.stderr)
            continue
        if used_tokens is None:
            used_tokens = estimate_tokens(prompt) + estimate_tokens(text)
        usage["tokens"] += used_tokens
        save_state(state_path, state)
        print(text)
        print("[answered by %s, model %s]" % (name, model), file=sys.stderr)
        return 0

    print("error: all providers failed or were unavailable", file=sys.stderr)
    for name, exc in failures:
        print("  - %s: %s" % (name, exc.message), file=sys.stderr)
    if not failures:
        print("  hint: set API keys in .env (see .env.example) "
              "or check 'python3 router.py status'", file=sys.stderr)
    return 1


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def add_common(parser):
    parser.add_argument("--config", default=None,
                        help="path to config.json (default: next to router.py)")
    parser.add_argument("--state", default=None,
                        help="path to state.json (default: next to router.py)")
    parser.add_argument("--env", default=None,
                        help="path to .env file (default: next to router.py)")


def build_parser():
    parser = argparse.ArgumentParser(
        description="Free AI router v%s — combine free provider quotas "
                    "with automatic fallback." % VERSION)
    sub = parser.add_subparsers(dest="command", required=True)

    ask = sub.add_parser("ask", help="send one prompt, fall back on failure")
    add_common(ask)
    ask.add_argument("prompt", nargs="?", default=None,
                     help="prompt text (or omit to read stdin)")
    ask.add_argument("--file", default=None,
                     help="read the prompt from a file")
    ask.add_argument("--provider", default=None, choices=list(PROVIDER_DEFS),
                     help="force one provider instead of trying in order")
    ask.add_argument("--model", default=None,
                     help="override the model ID for this call")
    ask.add_argument("--max-tokens", type=int, default=2048,
                     help="max output tokens (default 2048)")
    ask.set_defaults(func=cmd_ask)

    status = sub.add_parser("status", help="show daily usage per provider")
    add_common(status)
    status.set_defaults(func=cmd_status)

    providers = sub.add_parser("providers", help="list configured providers")
    add_common(providers)
    providers.set_defaults(func=cmd_providers)
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
