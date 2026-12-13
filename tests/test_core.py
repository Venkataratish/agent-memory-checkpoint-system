import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agent_memory import AgentMemory, DuplicateStepError, cap_tool_output, estimate_tokens
from agent_memory.cli import run_demo


def make_memory() -> AgentMemory:
    memory = AgentMemory(goal="Ship the report", context_budget_tokens=1000)
    memory.record_decision("Use CSV export")
    memory.add_pending("Collect data")
    memory.add_pending("Write report")
    return memory


class CapToolOutputTests(unittest.TestCase):
    def test_short_output_kept_whole(self):
        result = cap_tool_output("hello", max_chars=100)
        self.assertEqual(result["text"], "hello")
        self.assertFalse(result["truncated"])
        self.assertEqual(result["original_chars"], 5)

    def test_long_output_capped_with_marker_and_hash(self):
        result = cap_tool_output("x" * 5000, max_chars=500)
        self.assertTrue(result["truncated"])
        self.assertLessEqual(len(result["text"]), 500)
        self.assertIn("truncated", result["text"])
        self.assertEqual(result["original_chars"], 5000)
        self.assertEqual(len(result["sha256"]), 64)


class StepTrackingTests(unittest.TestCase):
    def test_complete_step_removes_from_pending(self):
        memory = make_memory()
        memory.complete_step("Collect data")
        self.assertEqual(memory.pending_steps, ["Write report"])
        self.assertEqual(memory.completed_steps, ["Collect data"])

    def test_repeating_completed_step_raises(self):
        memory = make_memory()
        memory.complete_step("Collect data")
        with self.assertRaises(DuplicateStepError):
            memory.complete_step("collect   data")  # same step, different spacing/case


class GuardTests(unittest.TestCase):
    def test_guard_stops_repeated_step(self):
        memory = make_memory()
        memory.complete_step("Collect data")
        result = memory.guard_next_step("Collect data")
        self.assertEqual(result["action"], "stop_and_ask")

    def test_guard_stops_unplanned_step(self):
        memory = make_memory()
        result = memory.guard_next_step("Delete production table")
        self.assertEqual(result["action"], "stop_and_ask")

    def test_guard_allows_planned_step(self):
        memory = make_memory()
        result = memory.guard_next_step("Collect data")
        self.assertEqual(result["action"], "proceed")

    def test_guard_stops_when_question_open(self):
        memory = make_memory()
        memory.add_question("Which region should the report cover?")
        result = memory.guard_next_step("Collect data")
        self.assertEqual(result["action"], "stop_and_ask")


class CheckpointTests(unittest.TestCase):
    def test_save_load_roundtrip(self):
        memory = make_memory()
        memory.complete_step("Collect data")
        memory.record_tool_output("search", "y" * 3000, max_chars=200)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "checkpoint.json"
            memory.save(path)
            loaded = AgentMemory.load(path)
        self.assertEqual(loaded.goal, "Ship the report")
        self.assertEqual(loaded.completed_steps, ["Collect data"])
        self.assertEqual(loaded.pending_steps, ["Write report"])
        self.assertTrue(loaded.tool_notes[0].truncated)

    def test_tampered_checkpoint_refused(self):
        memory = make_memory()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "checkpoint.json"
            memory.save(path)
            data = json.loads(path.read_text())
            data["completed_steps"] = ["Collect data", "Write report"]  # fake progress
            path.write_text(json.dumps(data))
            with self.assertRaises(ValueError):
                AgentMemory.load(path)


class BriefingAndBudgetTests(unittest.TestCase):
    def test_briefing_lists_done_and_next(self):
        memory = make_memory()
        memory.complete_step("Collect data")
        briefing = memory.resume_briefing()
        self.assertIn("GOAL: Ship the report", briefing)
        self.assertIn("ALREADY DONE (do not repeat)", briefing)
        self.assertIn("- Collect data", briefing)
        self.assertIn("- Write report", briefing)

    def test_should_checkpoint_at_threshold(self):
        memory = AgentMemory(goal="g", context_budget_tokens=10)
        memory.record_tool_output("logs", "z" * 400)  # ~100 estimated tokens
        self.assertTrue(memory.should_checkpoint(threshold=0.8))

    def test_estimate_tokens_is_rough_quarter(self):
        self.assertEqual(estimate_tokens("a" * 40), 10)


class DemoTests(unittest.TestCase):
    def test_demo_runs_full_loop(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = run_demo(str(Path(tmp) / "demo.json"))
        self.assertTrue(result["tool_output_truncated"])
        self.assertLess(result["tool_output_kept_chars"], result["tool_output_original_chars"])
        self.assertEqual(result["guard_for_repeated_step"]["action"], "stop_and_ask")
        self.assertIsNotNone(result["duplicate_step_error"])
        self.assertIn("do not repeat", result["resume_briefing"])


if __name__ == "__main__":
    unittest.main()
