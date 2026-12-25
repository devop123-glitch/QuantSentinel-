"""Versioned prompt templates.

Prompts live as Markdown files in ``agents/prompts/`` with a small front-matter header:

    ---
    name: formalize_hypothesis
    version: 1
    ---

The version is recorded with every LLM call (and is part of the response-cache key), so a
result can always be traced to the exact prompt wording that produced it.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

PROMPT_DIR = Path(__file__).parent / "prompts"


@dataclass(frozen=True)
class Prompt:
    name: str
    version: str
    template: str

    def render(self, **kwargs: str) -> str:
        # str.format would choke on the JSON braces inside prompts, so substitute by hand.
        out = self.template
        for key, value in kwargs.items():
            out = out.replace("{" + key + "}", value)
        return out

    @property
    def tag(self) -> str:
        return f"{self.name}.v{self.version}"


@lru_cache(maxsize=32)
def load_prompt(name: str) -> Prompt:
    text = (PROMPT_DIR / f"{name}.md").read_text(encoding="utf-8")
    if not text.startswith("---"):
        raise ValueError(f"prompt {name} has no front matter")
    _, header, body = text.split("---", 2)
    meta = dict(line.split(":", 1) for line in header.strip().splitlines() if ":" in line)
    return Prompt(meta["name"].strip(), meta["version"].strip(), body.strip())
