"""Modular Python translation of ``workspace/workspace/notebook.ipynb``.

The notebook builds a short Paris travel-guide conversation with the OpenAI
Chat Completions API.  The package separates configuration, API interaction,
and the command-line runner while keeping the original conversation intact.
"""

__all__ = ["config", "chat", "pipeline"]
