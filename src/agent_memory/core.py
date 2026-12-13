"""Checkpoint memory for long-running AI agents.

The problem this addresses: a long agent run fills its context window with
tool outputs, retries, and clarifications. The model then drops the original
goal, repeats finished steps, or changes the plan silently.

This module keeps a small, structured checkpoint outside the context window:
the goal, decisions made, steps already completed, steps still pending, and
open questions. After a context reset (or a crash), the agent reloads the
checkpoint and gets a short resume briefing instead of starting over.

Version 1 is deterministic and dependency-free. There is no LLM and no
embedding store. Token counts are a rough character-based estimate, labelled
as an estimate everywhere they are reported.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

CHECKPOINT_VERSION = 1
DEFAULT_TOOL_OUTPUT_CAP = 2000  # characters kept per tool output


class DuplicateStepError(ValueError):
    """Raised when a step that is already completed is completed again."""


def estimate_tokens(text: str) -> int:
    """Rough token estimate (about 4 characters per token).

    This is an estimate for budgeting, not a real tokenizer count.
    """
    return math.ceil(len(text) / 4)


def cap_tool_output(text: str, max_chars: int = DEFAULT_TOOL_OUTPUT_CAP) -> dict:
    """Cap a tool output so one huge result cannot flood the context.

    Returns the kept text plus metadata: whether it was truncated, the
    original length, and a SHA-256 of the full original so the capped copy
    can be matched back to the source later.
    """
    if max_chars < 50:
        raise ValueError("max_chars must be at least 50")
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    if len(text) <= max_chars:
        return {
            "text": text,
            "truncated": False,
            "original_chars": len(text),
            "sha256": digest,
        }
    marker = f"\n... [truncated: kept {max_chars} of {len(text)} chars, sha256={digest[:12]}]"
    kept = text[: max_chars - len(marker)] + marker
    return {
        "text": kept,
        "truncated": True,
        "original_chars": len(text),
        "sha256": digest,
    }


def _normalize(step: str) -> str:
    return " ".join(step.strip().lower().split())


@dataclass
class ToolNote:
    tool: str
    text: str
    truncated: bool
    original_chars: int
    sha256: str


@dataclass
class AgentMemory:
    """Structured working memory for one long-running agent task."""

    goal: str
    context_budget_tokens: int = 8000
    decisions: list[str] = field(default_factory=list)
    completed_steps: list[str] = field(default_factory=list)
    pending_steps: list[str] = field(default_factory=list)
    open_questions: list[str] = field(default_factory=list)
    tool_notes: list[ToolNote] = field(default_factory=list)
    checkpoint_count: int = 0
    created_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )

    # --- recording -------------------------------------------------------

    def record_decision(self, decision: str) -> None:
        if decision.strip() and decision not in self.decisions:
            self.decisions.append(decision.strip())

    def add_pending(self, step: str) -> None:
        if step.strip() and _normalize(step) not in {
            _normalize(s) for s in self.pending_steps
        }:
            self.pending_steps.append(step.strip())

    def complete_step(self, step: str) -> None:
        """Mark a step done. Repeating a finished step is an error, not a no-op."""
        normalized = _normalize(step)
        if normalized in {_normalize(s) for s in self.completed_steps}:
            raise DuplicateStepError(f"Step already completed: {step!r}")
        self.completed_steps.append(step.strip())
        self.pending_steps = [
            s for s in self.pending_steps if _normalize(s) != normalized
        ]

    def add_question(self, question: str) -> None:
        if question.strip() and question not in self.open_questions:
            self.open_questions.append(question.strip())

    def resolve_question(self, question: str) -> None:
        self.open_questions = [
            q for q in self.open_questions if _normalize(q) != _normalize(question)
        ]

    def record_tool_output(
        self, tool: str, output: str, max_chars: int = DEFAULT_TOOL_OUTPUT_CAP
    ) -> ToolNote:
        capped = cap_tool_output(output, max_chars=max_chars)
        note = ToolNote(tool=tool, **capped)
        self.tool_notes.append(note)
        return note

    # --- budgeting -------------------------------------------------------

    def context_usage_estimate(self) -> int:
        """Estimated tokens the checkpoint content would take in context."""
        parts = [self.goal, *self.decisions, *self.completed_steps,
                 *self.pending_steps, *self.open_questions]
        parts += [f"{n.tool}: {n.text}" for n in self.tool_notes]
        return estimate_tokens("\n".join(parts))

    def should_checkpoint(self, threshold: float = 0.8) -> bool:
        """True when estimated usage crosses `threshold` of the budget."""
        if not 0 < threshold <= 1:
            raise ValueError("threshold must be in (0, 1]")
        return self.context_usage_estimate() >= self.context_budget_tokens * threshold

    # --- guard -----------------------------------------------------------

    def guard_next_step(self, step: str) -> dict:
        """Decide whether the agent may proceed with `step`.

        Hard rule from the design: when unsure what was already done, stop
        and ask instead of guessing. A step that is already completed, or a
        step that is not in the pending plan while a plan exists, returns
        ``stop_and_ask``.
        """
        normalized = _normalize(step)
        if normalized in {_normalize(s) for s in self.completed_steps}:
            return {
                "action": "stop_and_ask",
                "reason": f"'{step}' is already in completed steps. Do not repeat it.",
            }
        if self.pending_steps and normalized not in {
            _normalize(s) for s in self.pending_steps
        }:
            return {
                "action": "stop_and_ask",
                "reason": (
                    f"'{step}' is not in the pending plan. The plan may have "
                    "changed silently. Confirm before proceeding."
                ),
            }
        if self.open_questions:
            return {
                "action": "stop_and_ask",
                "reason": (
                    "Open questions are unresolved: "
                    + "; ".join(self.open_questions)
                ),
            }
        return {"action": "proceed", "reason": "Step is in the plan and not done yet."}

    # --- checkpoint save / load ------------------------------------------

    def to_checkpoint(self) -> dict:
        """Serialize to a checkpoint dict with an integrity checksum."""
        self.checkpoint_count += 1
        data = asdict(self)
        data["version"] = CHECKPOINT_VERSION
        data["saved_at"] = datetime.now(timezone.utc).isoformat()
        canonical = json.dumps(data, sort_keys=True, ensure_ascii=False)
        data["checksum"] = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        return data

    def save(self, path: str | Path) -> dict:
        data = self.to_checkpoint()
        Path(path).write_text(
            json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        return data

    @classmethod
    def load(cls, path: str | Path) -> "AgentMemory":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        checksum = data.pop("checksum", None)
        if checksum is None:
            raise ValueError("Checkpoint has no checksum. Refusing to load.")
        canonical = json.dumps(data, sort_keys=True, ensure_ascii=False)
        expected = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        if checksum != expected:
            raise ValueError(
                "Checkpoint checksum mismatch. The file was changed or "
                "corrupted. Refusing to resume from it."
            )
        if data.get("version") != CHECKPOINT_VERSION:
            raise ValueError(f"Unsupported checkpoint version: {data.get('version')}")
        data.pop("version", None)
        data.pop("saved_at", None)
        data["tool_notes"] = [ToolNote(**n) for n in data.get("tool_notes", [])]
        return cls(**data)

    # --- resume ----------------------------------------------------------

    def resume_briefing(self) -> str:
        """Short briefing to inject after a context reset."""
        lines = [f"GOAL: {self.goal}", ""]
        lines.append("DECISIONS MADE:")
        lines += [f"- {d}" for d in self.decisions] or ["- (none yet)"]
        lines.append("")
        lines.append("ALREADY DONE (do not repeat):")
        lines += [f"- {s}" for s in self.completed_steps] or ["- (nothing yet)"]
        lines.append("")
        lines.append("NEXT STEPS:")
        lines += [f"- {s}" for s in self.pending_steps] or ["- (plan complete)"]
        lines.append("")
        lines.append("OPEN QUESTIONS (stop and ask, do not guess):")
        lines += [f"- {q}" for q in self.open_questions] or ["- (none)"]
        if self.tool_notes:
            capped = sum(1 for n in self.tool_notes if n.truncated)
            lines.append("")
            lines.append(
                f"TOOL NOTES: {len(self.tool_notes)} kept "
                f"({capped} capped to protect the context budget)."
            )
        return "\n".join(lines)
