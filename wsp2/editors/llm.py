"""Conversational editors.  Each takes the message history and returns (reply_text, usage).

openai_compat  any OpenAI-compatible /chat/completions endpoint (OpenAI, xAI, OpenRouter,
               DeepSeek, Google's OpenAI-compatible endpoint, a local vLLM, Nous, ...).
command        any CLI that reads a prompt on stdin and prints a reply (e.g. a wrapper around
               `codex exec`, `claude -p`, Hermes).  The full transcript is rendered as text.
relay          file hand-off for manual or out-of-band drivers: the harness writes
               outbox/<turn>.md and waits for inbox/<turn>.md.

Editors never get tools of their own: every action goes through the harness's blocks, so
tool access is identical across providers.  Turn off any built-in code execution or web
search on the provider side (the README lists the settings).
"""
from __future__ import annotations

import json
import os
import shlex
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

SYSTEM = ("You are a careful machine-learning engineer working inside a benchmark harness. "
          "Follow the harness rules exactly. Use only the action blocks it defines.")


class OpenAICompat:
    def __init__(self, model, base_url="https://api.openai.com/v1", api_key_env="OPENAI_API_KEY",
                 max_tokens=8000, temperature=None, reasoning_effort=None, extra=None,
                 timeout_s=900, retries=4, **_):
        self.model, self.base_url, self.key_env = model, base_url.rstrip("/"), api_key_env
        self.max_tokens, self.temperature, self.effort = max_tokens, temperature, reasoning_effort
        self.extra, self.timeout, self.retries = extra or {}, timeout_s, retries

    def respond(self, messages):
        body = {"model": self.model, "messages": [{"role": "system", "content": SYSTEM}] + messages,
                "max_completion_tokens": self.max_tokens, **self.extra}
        if self.temperature is not None:
            body["temperature"] = self.temperature
        if self.effort:
            body["reasoning_effort"] = self.effort
        key = os.environ.get(self.key_env, "")
        if not key:
            raise RuntimeError(f"environment variable {self.key_env} is not set")
        req = urllib.request.Request(self.base_url + "/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Authorization": f"Bearer {key}",
                                              "Content-Type": "application/json"})
        delay = 5
        for attempt in range(self.retries + 1):
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    d = json.loads(r.read())
                msg = d["choices"][0]["message"]
                return (msg.get("content") or ""), d.get("usage", {})
            except urllib.error.HTTPError as e:
                if e.code in (429, 500, 502, 503, 504) and attempt < self.retries:
                    time.sleep(delay); delay *= 2; continue
                raise RuntimeError(f"HTTP {e.code}: {e.read()[:500]!r}") from e
            except (urllib.error.URLError, TimeoutError):
                if attempt < self.retries:
                    time.sleep(delay); delay *= 2; continue
                raise


def render_transcript(messages):
    parts = [SYSTEM]
    for m in messages:
        parts.append(f"\n===== {m['role'].upper()} =====\n{m['content']}")
    parts.append("\n===== ASSISTANT =====\n")
    return "\n".join(parts)


class Command:
    def __init__(self, cmd, timeout_s=3600, **_):
        self.cmd, self.timeout = cmd, timeout_s

    def respond(self, messages):
        t0 = time.time()
        p = subprocess.run(self.cmd if os.name == "nt" else shlex.split(self.cmd),
                           input=render_transcript(messages), capture_output=True, text=True,
                           timeout=self.timeout, shell=(os.name == "nt"), encoding="utf-8")
        if p.returncode != 0:
            raise RuntimeError(f"editor command failed ({p.returncode}): {p.stderr[-1000:]}")
        return p.stdout, {"wall_s": round(time.time() - t0, 1)}


class Relay:
    def __init__(self, dir, poll_s=2.0, timeout_s=7200, **_):
        self.dir, self.poll, self.timeout = Path(dir), poll_s, timeout_s
        (self.dir / "outbox").mkdir(parents=True, exist_ok=True)
        (self.dir / "inbox").mkdir(parents=True, exist_ok=True)

    def respond(self, messages):
        turn = sum(m["role"] == "assistant" for m in messages) + 1
        (self.dir / "outbox" / f"{turn:03d}.md").write_text(render_transcript(messages), encoding="utf-8")
        target = self.dir / "inbox" / f"{turn:03d}.md"
        t0 = time.time()
        while not target.exists():
            if time.time() - t0 > self.timeout:
                raise TimeoutError(f"no reply at {target}")
            time.sleep(self.poll)
        usage_f = target.with_suffix(".usage.json")
        usage = json.loads(usage_f.read_text()) if usage_f.exists() else {}
        return target.read_text(encoding="utf-8"), usage


KINDS = {"openai_compat": OpenAICompat, "command": Command, "relay": Relay}


def make(cfg: dict):
    cfg = dict(cfg)
    return KINDS[cfg.pop("kind")](**cfg)
