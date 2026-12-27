"""Conversation helpers for the OpenAI Paris travel-guide notebook."""

from __future__ import annotations

import os
from typing import Any, Iterable, Optional, Sequence

from .config import (
    DEFAULT_MODEL,
    DEFAULT_QUESTIONS,
    MAX_TOKENS,
    SYSTEM_PROMPT,
    TEMPERATURE,
)


def build_initial_conversation() -> list[dict[str, str]]:
    """Return the system message that starts the notebook conversation."""
    return [{"role": "system", "content": SYSTEM_PROMPT}]


def create_client():
    """Create an ``OpenAI`` client, raising a clear error when setup is missing.

    The ``openai`` package is imported lazily so ``--dry-run`` works without it.
    """
    try:
        from openai import OpenAI
    except ImportError as exc:  # pragma: no cover - depends on user environment
        raise RuntimeError(
            "The 'openai' package is required for live requests. "
            "Install it with: pip install openai"
        ) from exc

    if not os.environ.get("OPENAI_API_KEY"):
        raise RuntimeError(
            "OPENAI_API_KEY is not set. Export your API key or run with --dry-run."
        )
    return OpenAI()


def ask_question(
    client: Any,
    conversation: list[dict[str, str]],
    question: str,
    *,
    model: str = DEFAULT_MODEL,
    temperature: float = TEMPERATURE,
    max_tokens: int = MAX_TOKENS,
) -> str:
    """Append one user question, call the API, and append the assistant reply."""
    conversation.append({"role": "user", "content": question})
    response = client.chat.completions.create(
        model=model,
        messages=conversation,
        temperature=temperature,
        max_tokens=max_tokens,
    )
    assistant_message = response.choices[0].message.content
    if assistant_message is None:
        assistant_message = ""
    conversation.append({"role": "assistant", "content": assistant_message})
    return assistant_message


def run_conversation(
    questions: Optional[Iterable[str]] = None,
    *,
    model: str = DEFAULT_MODEL,
    temperature: float = TEMPERATURE,
    max_tokens: int = MAX_TOKENS,
    dry_run: bool = False,
) -> list[dict[str, str]]:
    """Run the notebook's multi-turn conversation and return all messages.

    In dry-run mode the questions are appended to the system prompt without
    making any API request.
    """
    question_list = list(DEFAULT_QUESTIONS if questions is None else questions)
    conversation = build_initial_conversation()

    if dry_run:
        for question in question_list:
            conversation.append({"role": "user", "content": question})
        return conversation

    client = create_client()
    for question in question_list:
        ask_question(
            client,
            conversation,
            question,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
        )
    return conversation


def format_conversation(conversation: Sequence[dict[str, str]]) -> str:
    """Format messages like the notebook's final ``print`` loop."""
    return "\n".join(
        f"{entry['role'].upper()}: {entry['content']}\n" for entry in conversation
    )
