"""Rewriter: one editing pass with Claude, guided by blader/humanizer's SKILL.md (MIT).

The rewriter never sees detector scores. Each text gets a single edit for the reader,
so the bench measures how detectors react to ordinary editing, not to text optimized
against them.
"""
from __future__ import annotations

from pathlib import Path

import anthropic
import requests

SKILL_URL = "https://raw.githubusercontent.com/blader/humanizer/main/SKILL.md"
CACHE = Path(__file__).resolve().parent.parent / ".cache" / "humanizer_SKILL.md"
MODEL = "claude-opus-5-5"


def load_skill() -> str:
    if not CACHE.exists():
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        resp = requests.get(SKILL_URL, timeout=30)
        resp.raise_for_status()
        CACHE.write_text(resp.text, encoding="utf-8")
    return CACHE.read_text(encoding="utf-8")


class ClaudeRewriter:
    def __init__(self, model: str = MODEL, effort: str = "medium"):
        self.client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY
        self.model = model
        self.effort = effort
        self.system = [{
            "type": "text",
            "text": load_skill() + "\n\nReturn only the edited text, with no preface or notes.",
            "cache_control": {"type": "ephemeral"},  # same prompt for every item
        }]

    def rewrite(self, text: str) -> dict:
        resp = self.client.beta.messages.create(
            model=self.model,
            max_tokens=16000,
            system=self.system,
            output_config={"effort": self.effort},
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
            messages=[{"role": "user", "content": f"Edit this draft:\n\n{text}"}],
        )
        if resp.stop_reason == "refusal":
            return {"text": None, "status": "refused", "model": resp.model}
        out = "".join(b.text for b in resp.content if b.type == "text").strip()
        status = "truncated" if resp.stop_reason == "max_tokens" else "ok"
        return {"text": out, "status": status, "model": resp.model}


class GeminiRewriter:
    """Same editing pass with a Google Gemini model. Reads GEMINI_API_KEY or GOOGLE_API_KEY.
    The free tier allows only a few requests per minute, so 429s are waited out and retried."""

    def __init__(self, model: str = "gemini-2.5-flash", max_attempts: int = 8):
        from google import genai
        from google.genai import types

        self.client = genai.Client()
        self.model = model
        self.max_attempts = max_attempts
        self.config = types.GenerateContentConfig(
            system_instruction=load_skill() + "\n\nReturn only the edited text, with no preface or notes.",
            max_output_tokens=16000,
        )

    def rewrite(self, text: str) -> dict:
        import time

        from google.genai import errors

        for attempt in range(self.max_attempts):
            try:
                resp = self.client.models.generate_content(
                    model=self.model, contents=f"Edit this draft:\n\n{text}", config=self.config)
                break
            except errors.APIError as e:
                if e.code in (429, 500, 503) and attempt < self.max_attempts - 1:
                    wait = min(60, 5 * 2 ** attempt)
                    print(f"  Gemini {e.code}, retrying in {wait}s")
                    time.sleep(wait)
                    continue
                raise
        out = (resp.text or "").strip()
        if not out:  # blocked by a safety filter or empty
            return {"text": None, "status": "blocked_or_empty", "model": self.model}
        finish = resp.candidates[0].finish_reason if resp.candidates else None
        status = "truncated" if str(finish).endswith("MAX_TOKENS") else "ok"
        return {"text": out, "status": status, "model": self.model}


def make_rewriter(backend: str, model: str | None):
    if backend == "claude":
        return ClaudeRewriter(model=model or MODEL)
    if backend == "gemini":
        return GeminiRewriter(model=model or "gemini-2.5-flash")
    raise ValueError(f"unknown rewriter backend: {backend}")
