"""Safety checks using actual fresh trainer processes, not mocks."""
from pathlib import Path
import json
import subprocess
import sys
import tempfile
import time
import unittest
from m1.backend import ProcessBackend
from m1.controller import Controller
from m1.proof import updates
from m1.protocol import initial
from m1.storage import Store
from m1.training import Config


class ProcessSafetyTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.store = Store(self.root)
        self.store.create(initial(Config(), pause_at=8, pause_seconds=0.05, deadline=time.time()+60))
        self.backend = ProcessBackend(self.root)
        self.addCleanup(self.backend.close)
        self.controller = Controller(self.store, self.backend)

    def advance_to(self, target):
        until = time.monotonic()+45
        while time.monotonic() < until:
            phase = self.controller.tick()
            if phase == target:
                return
            if phase in ("FAILED", "COMPLETED"):
                self.fail(f"unexpected {phase}: {self.store.read()}")
            time.sleep(0.03)
        self.fail(f"timeout awaiting {target}")

    def test_first_process_does_not_initialize_without_grant(self):
        # Starts the real entrypoint but deliberately never runs a controller.
        self.backend.run(self.store.read())
        until = time.monotonic()+15
        while time.monotonic()<until and not list(self.root.glob("worker-*.jsonl")):
            time.sleep(0.05)
        events = [json.loads(line) for path in self.root.glob("worker-*.jsonl") for line in path.read_text().splitlines()]
        self.assertTrue(events)
        time.sleep(0.2)
        events = [json.loads(line) for path in self.root.glob("worker-*.jsonl") for line in path.read_text().splitlines()]
        self.assertEqual([e["event"] for e in events], ["waiting_for_grant"])
        self.assertEqual(updates(self.root), [])

    def test_accepted_barrier_stops_progress_without_controller(self):
        self.advance_to("ACCEPTED")
        before = updates(self.root)
        self.assertEqual(len(before), 8)
        time.sleep(0.3)
        self.assertEqual(updates(self.root), before)
        # Reconstructs controller state; actual process-crash test is in kind CI.
        self.controller = Controller(Store(self.root), self.backend)
        self.advance_to("COMPLETED")
        self.assertEqual(len(updates(self.root)), 32)
        self.assertEqual(self.store.read()["pause_count"], 1)

    def test_corrupted_resume_payload_never_executes_next_update(self):
        self.advance_to("SUSPENDED")
        state = self.store.read()
        payload = self.root / "checkpoints" / state["checkpoint"]["name"] / "state.pt"
        payload.write_bytes(b"broken")
        self.advance_to("FAILED")
        self.assertEqual([u["step"] for u in updates(self.root)], list(range(1, 9)))
        errors = [json.loads(line) for path in self.root.glob("worker-*.jsonl") for line in path.read_text().splitlines()
                  if '"event":"error"' in line]
        self.assertTrue(any("payload length mismatch" in e["traceback"] for e in errors))
