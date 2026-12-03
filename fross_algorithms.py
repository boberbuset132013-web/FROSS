"""Deterministic helper algorithms for FROSS generation and context assembly.

These helpers do not replace or modify model weights. They prepare useful context
and make sampling more stable around the existing FROSS Transformer.
"""
from __future__ import annotations

import re
import unicodedata
from typing import Any


_WORD_RE = re.compile(r"[0-9A-Za-zА-Яа-яЁё_]{2,}", re.UNICODE)


def normalize_user_text(value: Any, limit: int = 30000) -> str:
    """Normalize Unicode and whitespace without rewriting the user's wording."""
    text = unicodedata.normalize("NFC", str(value or "")).replace("\x00", " ")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()[: max(1, int(limit))]


def _terms(value: str) -> set[str]:
    return {word.casefold() for word in _WORD_RE.findall(value or "")}


def _memory_score(query_terms: set[str], item: dict[str, Any], position: int) -> float:
    title = str(item.get("title") or item.get("topic") or "")
    body = str(item.get("summary") or item.get("snippet") or "")
    raw_keywords = item.get("keywords", [])
    keywords = raw_keywords[:24] if isinstance(raw_keywords, list) else []
    terms = _terms(title + " " + body + " " + " ".join(map(str, keywords)))
    overlap = len(query_terms & terms)
    coverage = overlap / max(1, len(query_terms))
    importance = item.get("importance", item.get("score", 0.0))
    try:
        importance_score = max(0.0, min(1.0, float(importance)))
    except (TypeError, ValueError):
        importance_score = 0.0
    # Relevance dominates; importance breaks ties without overpowering the query.
    return coverage * 0.8 + importance_score * 0.15 + min(position, 20) / 20 * 0.05


def build_context_parts(
    query: str,
    history: list[dict[str, Any]] | None,
    knowledge: list[dict[str, Any]] | None,
    *,
    max_history: int = 8,
    max_knowledge: int = 6,
) -> list[str]:
    """Select recent dialogue and query-relevant memory under a small context budget."""
    parts: list[str] = []
    recent = [item for item in (history or [])[-max_history:] if isinstance(item, dict)]
    for item in recent:
        role = "FROSS" if item.get("role") == "assistant" else "Пользователь"
        content = " ".join(str(item.get("content", "")).split())[:320]
        if content:
            parts.append(f"{role}: {content}")

    query_terms = _terms(query)
    candidates = [
        (index, item) for index, item in enumerate(knowledge or [])
        if isinstance(item, dict)
    ]
    ranked = sorted(
        candidates,
        key=lambda pair: _memory_score(query_terms, pair[1], pair[0]),
        reverse=True,
    )
    for _, item in reversed(ranked[:max_knowledge]):
        title = str(item.get("title") or item.get("topic") or "").strip()[:120]
        summary = str(item.get("summary") or item.get("snippet") or "").strip()[:420]
        if title and summary:
            parts.append(f"Память: {title}. {summary}")
    return parts


def apply_repetition_penalty(logits: Any, generated_ids: list[int], penalty: float = 1.12, window: int = 96) -> Any:
    """Apply the standard sign-aware repetition penalty to recently generated token IDs."""
    penalty = max(1.0, min(float(penalty), 2.0))
    for token_id in set(generated_ids[-max(1, int(window)):]):
        if 4 <= int(token_id) < logits.numel():
            if logits[int(token_id)] > 0:
                logits[int(token_id)] /= penalty
            else:
                logits[int(token_id)] *= penalty
    return logits


def top_p_filter(logits: Any, top_p: float = 0.92) -> Any:
    """Nucleus sampling filter. Keeps the smallest high-probability token set."""
    top_p = max(0.05, min(float(top_p), 1.0))
    if top_p >= 1.0:
        return logits
    import torch

    sorted_logits, sorted_indices = torch.sort(logits, descending=True)
    cumulative = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1)
    remove = cumulative > top_p
    remove[1:] = remove[:-1].clone()
    remove[0] = False
    sorted_logits[remove] = float("-inf")
    filtered = torch.full_like(logits, float("-inf"))
    filtered.scatter_(0, sorted_indices, sorted_logits)
    return filtered


def clean_generated_answer(value: str, max_chars: int = 50000) -> str:
    """Remove malformed whitespace and obvious repeated full lines."""
    text = str(value or "").replace("\r\n", "\n").replace("\r", "\n")
    output: list[str] = []
    previous = None
    repeats = 0
    for raw_line in text.split("\n"):
        line = raw_line.strip()
        if line and line == previous:
            repeats += 1
            if repeats >= 2:
                continue
        else:
            repeats = 0
        output.append(raw_line.rstrip())
        if line:
            previous = line
    result = "\n".join(output).strip()
    while "\n\n\n" in result:
        result = result.replace("\n\n\n", "\n\n")
    return result[: max(1, int(max_chars))]


def classify_runtime_error(error: BaseException) -> str:
    """Return a safe diagnostic category without exposing prompts or secrets."""
    name = type(error).__name__.casefold()
    message = str(error).casefold()
    if "out of memory" in message or "cuda" in name:
        return "memory-or-device"
    if "shape" in message or "size mismatch" in message:
        return "checkpoint-or-shape"
    if isinstance(error, (TimeoutError,)):
        return "timeout"
    if isinstance(error, (ValueError, TypeError, KeyError)):
        return "invalid-input-or-config"
    return "generation-runtime"
