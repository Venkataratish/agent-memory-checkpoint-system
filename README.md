# Agent Memory Checkpoint System

![Project card](card.png)

[![CI](https://github.com/Venkataratish/agent-memory-checkpoint-system/actions/workflows/tests.yml/badge.svg)](https://github.com/Venkataratish/agent-memory-checkpoint-system/actions/workflows/tests.yml) [![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE) ![Python](https://img.shields.io/badge/language-Python-blue.svg)

## Evaluation / Proof

| Item | Result |
| --- | --- |
| Tests | 14 passing |
| Live demo | https://venkataratish.github.io/projects/agent-memory-checkpoint/ |
| Status | Honest v1 — no LLM yet |

Long-running AI agents lose context mid-task. Tool outputs, retries, and
clarifications fill the context window. The model drops the original goal,
repeats finished steps, or changes the plan silently.

This project is a small checkpoint layer that sits outside the context
window. It keeps the goal, decisions, completed steps, pending steps, and
open questions in a structured file. After a context reset or a crash, the
agent reloads the checkpoint and gets a short resume briefing instead of
starting over.

I wrote about this problem on LinkedIn on Dec 8, 2026, then built this v1.

> **Current status:** Version 1 is deterministic Python with no third-party
> dependencies. There is no LLM and no embedding store. Token counts are a
> rough character-based estimate (about 4 characters per token), labelled
> as an estimate. The sample scenario in `data/` is fictional. No
> benchmarks are claimed.

## Live demo

Interactive demo in my portfolio:
https://venkataratish.github.io/projects/agent-memory-checkpoint/

## How it works

```text
Agent run
  -> record decisions and steps as they happen
  -> cap every tool output before it enters context
  -> checkpoint state to JSON (with a SHA-256 integrity checksum)
  -> context reset / crash
  -> load checkpoint, verify checksum, inject resume briefing
  -> guard refuses repeated or unplanned steps: stop and ask, do not guess
```

Key pieces:

- **Capped tool output:** one huge tool result cannot flood the context.
  The kept text carries a truncation marker, the original length, and a
  SHA-256 of the full output so it can be matched back to the source.
- **Duplicate-step guard:** completing an already-completed step raises an
  error. The guard returns `stop_and_ask` for repeated steps, unplanned
  steps, and unresolved open questions.
- **Checksum-verified checkpoints:** a checkpoint whose contents were
  changed after saving is refused on load. Fake progress does not resume.
- **Resume briefing:** goal, decisions, already-done steps marked
  "do not repeat", next steps, and open questions, in plain text ready to
  inject into a fresh context.
- **Budget check:** estimated context usage against a token budget, so the
  agent checkpoints before the window fills, not after.

## Run it

Python 3.11 or newer. No third-party dependencies.

```bash
PYTHONPATH=src python -m agent_memory
```

This runs the fictional sample scenario end to end: records steps, caps a
large tool output, saves a checkpoint, reloads it as if the context had
been reset, prints the resume briefing, and shows the guard refusing to
repeat a finished step.

## Run tests

```bash
python -m unittest discover -s tests -v
```

14 tests cover output capping, step tracking, the guard, checkpoint
save/load, tamper refusal, the briefing, and the full demo loop. CI runs
the same suite on every push.

## Project structure

```text
data/sample_run.json        Fictional sample scenario (labelled)
demo/index.html             Interactive browser demo (same logic in JS)
src/agent_memory/core.py    Checkpoint store, cap, guard, briefing
src/agent_memory/cli.py     End-to-end demo CLI
tests/test_core.py          Unit tests
```

## Limitations

- Token counts are a rough estimate, not a real tokenizer.
- Checkpoints are a single JSON file. No database, no multi-agent sharing,
  no conflict handling if two writers save at once.
- The guard matches steps by normalized text. It cannot tell that two
  differently worded steps mean the same thing.
- Summarization is structured recording, not LLM summarization. The agent
  (or its harness) must record decisions and steps as they happen.
- Capping keeps the head of a tool output. The most useful part is not
  always at the head.

## Roadmap

- [ ] LLM summarization of tool outputs instead of head truncation, with
      the raw output kept by hash.
- [ ] Semantic step matching with embeddings for the duplicate guard.
- [ ] SQLite or Postgres checkpoint store with per-task history.
- [ ] Framework adapters (LangGraph checkpointer interface first).
- [ ] Evaluation: resume accuracy after forced context resets on a set of
      scripted multi-step tasks.
