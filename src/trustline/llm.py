"""Model construction and response handling, shared by all three agents."""
from __future__ import annotations

import json
import re
from typing import Any

from langchain_core.language_models import BaseChatModel

from .config import LLM_MODEL, has_api_key


def build_llm(model: str | None = None, **kwargs) -> BaseChatModel:
    """Construct the chat model.

    Note: Claude Opus 5 rejects sampling parameters (temperature/top_p/top_k),
    so none are passed here.
    """
    from langchain_anthropic import ChatAnthropic

    if not has_api_key():
        raise RuntimeError(
            "ANTHROPIC_API_KEY is not set. Copy .env.example to .env and add your key, "
            "or run TrustLine in rule-based mode."
        )
    kwargs.setdefault("max_tokens", 1024)
    return ChatAnthropic(model=model or LLM_MODEL, **kwargs)


def message_text(message: Any) -> str:
    """Flatten an AIMessage's content to plain text.

    Thinking-capable models return a list of content blocks rather than a
    string, so reading `.content` directly is not safe.
    """
    content = getattr(message, "content", message)
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                parts.append(block.get("text", ""))
        return "".join(parts).strip()
    return str(content).strip()


_JSON_RE = re.compile(r"\{.*\}", re.DOTALL)


def parse_json(text: str) -> dict | None:
    """Pull the first JSON object out of a model reply.

    Models occasionally wrap JSON in a fence or a sentence of preamble despite
    being told not to, so the raw string is tried first and a regex second.
    """
    text = (text or "").strip()
    if text.startswith("```"):
        text = text.strip("`")
        text = text.split("\n", 1)[-1] if "\n" in text else text
    match = _JSON_RE.search(text)
    for candidate in (text, match.group(0) if match else None):
        if not candidate:
            continue
        try:
            parsed = json.loads(candidate)
        except (json.JSONDecodeError, TypeError):
            continue
        if isinstance(parsed, dict):
            return parsed
    return None
