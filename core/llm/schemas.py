"""Validated structured output shared by every provider."""

from pydantic import BaseModel, Field, field_validator


class ActionItem(BaseModel):
    task: str = Field(min_length=1)
    owner: str = "Not specified"
    deadline: str = "Not specified"

    @field_validator("owner", "deadline", mode="before")
    @classmethod
    def _default_blank(cls, value):
        return value or "Not specified"


class Analysis(BaseModel):
    """Insights for a transcript, or for one portion of it."""

    overview: str
    key_points: list[str]
    action_items: list[ActionItem]
    key_decisions: list[str]
    open_questions: list[str]

    def summary_markdown(self) -> str:
        return f"## Overview\n{self.overview}\n\n## Key Points\n{_bullets(self.key_points, 'None.')}"

    def action_items_markdown(self) -> str:
        rows = [f"{a.task} (owner: {a.owner}; deadline: {a.deadline})" for a in self.action_items]
        return _numbered(rows, "No action items found.")

    def decisions_markdown(self) -> str:
        return _numbered(self.key_decisions, "No key decisions found.")

    def questions_markdown(self) -> str:
        return _numbered(self.open_questions, "No open questions found.")


def _bullets(items: list[str], empty: str) -> str:
    return "\n".join(f"- {item}" for item in items) or empty


def _numbered(items: list[str], empty: str) -> str:
    return "\n".join(f"{i}. {item}" for i, item in enumerate(items, 1)) or empty
