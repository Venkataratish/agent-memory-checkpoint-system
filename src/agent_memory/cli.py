"""Demo CLI: a fictional long-running agent that checkpoints and resumes.

The scenario data is fictional and labelled as such. It shows the full loop:
record steps, cap a huge tool output, save a checkpoint, reload it as if the
context had been reset, print the resume briefing, and show the guard
refusing to repeat a finished step.
"""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

from .core import AgentMemory, DuplicateStepError

SAMPLE_PATH = Path(__file__).resolve().parents[2] / "data" / "sample_run.json"


def run_demo(checkpoint_path: str | None = None) -> dict:
    sample = json.loads(SAMPLE_PATH.read_text(encoding="utf-8"))
    memory = AgentMemory(goal=sample["goal"], context_budget_tokens=8000)
    for decision in sample["decisions"]:
        memory.record_decision(decision)
    for step in sample["pending_steps"]:
        memory.add_pending(step)
    for step in sample["completed_steps"]:
        memory.complete_step(step)

    # One tool returns a very large output. It gets capped before it can
    # flood the context window.
    huge_output = sample["tool_output_line"] * sample["tool_output_repeats"]
    note = memory.record_tool_output("search_logs", huge_output, max_chars=500)

    path = checkpoint_path or str(
        Path(tempfile.gettempdir()) / "agent-memory-checkpoint-demo.json"
    )
    saved = memory.save(path)

    # Simulate a context reset: a fresh process would only have the file.
    resumed = AgentMemory.load(path)

    duplicate_guard = resumed.guard_next_step(sample["completed_steps"][0])
    try:
        resumed.complete_step(sample["completed_steps"][0])
        duplicate_error = None
    except DuplicateStepError as exc:
        duplicate_error = str(exc)

    return {
        "note": "Fictional sample scenario. No real agent run or benchmark.",
        "goal": resumed.goal,
        "tool_output_original_chars": note.original_chars,
        "tool_output_kept_chars": len(note.text),
        "tool_output_truncated": note.truncated,
        "checkpoint_path": path,
        "checkpoint_number": saved["checkpoint_count"],
        "context_usage_estimate_tokens": resumed.context_usage_estimate(),
        "resume_briefing": resumed.resume_briefing(),
        "guard_for_repeated_step": duplicate_guard,
        "duplicate_step_error": duplicate_error,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        default=None,
        help="Where to write the demo checkpoint JSON (default: temp dir)",
    )
    args = parser.parse_args()
    print(json.dumps(run_demo(args.checkpoint), indent=2))


if __name__ == "__main__":
    main()
