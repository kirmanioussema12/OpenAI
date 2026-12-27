"""Configuration for the Paris travel-guide chat pipeline."""

from __future__ import annotations

DEFAULT_MODEL = "gpt-4o-mini"
TEMPERATURE = 0.0
MAX_TOKENS = 100
SYSTEM_PROMPT = (
    "You are a helpful and knowledgeable tour guide for visitors in Paris."
)
DEFAULT_QUESTIONS = (
    "How far away is the Louvre from the Eiffel Tower (in miles) if you are driving?",
    "Where is the Arc de Triomphe?",
    "What are the must-see artworks at the Louvre Museum?",
)
