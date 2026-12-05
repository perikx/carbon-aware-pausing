"""Independent regression tests for perikx/BA M1, head 84229b8.

Run from the repository root:
  PYTHONPATH=. python -m unittest discover -s /path/to/review-tests -v

These tests assert desired behavior; failures on the audited version are
intentional findings, not successful Kubernetes/GPU execution. Kubernetes
responses and elapsed controller time are simulated. The process timestamp
check uses an actual subprocess and real elapsed wall time.
"""
from contextlib import redirect_stdout
import io
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

from m1 import checkpoint
from m1 import controller as controller_module
from m1.backend import KubernetesBackend, Observation, ProcessBackend
from m1.protocol import initial
from m1.storage import Store
from m1.training import Config, Trainer


class StopAuditLoop(BaseException):
    """Test-only stop that cannot be mistaken for an application failure."""


class CompletedBackend:
    def __init__(self, at):
        self.at = at
    def observe(self, state):
        return Observation('job', [], False, True, self.at, False)
    def suspend(self, state):
        pass
    def run(self, state):
        raise AssertionError('a completed run must not start a new worker')


class AuditRegressionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.store = Store(self.root)
        self.config = Config(steps=1)
        self.state = initial(self.config, pause_at=None, pause_seconds=0,
                             deadline=time.time() + 60)
        self.state.update(phase='RUNNING', grant='pod', epoch=1, job_uid='job')
        self.store.create(self.state)
        self.backend = KubernetesBackend(namespace='audit', job_name='job', image='unused',
                                         claim='state', node='single', worker_root='/data/run')

    def run_cli_bounded(self, backend, *, now=None, iterations=4):
        argv = ['m1.controller', '--root', str(self.root), '--namespace', 'audit',
                '--job', 'job', '--image', 'unused', '--claim', 'state',
                '--node', 'single', '--worker-root', '/data/run']
        calls = 0
        def tick_sleep(_):
            nonlocal calls
            calls += 1
            if calls >= iterations:
                raise StopAuditLoop()
        output = io.StringIO()
        with patch.object(sys, 'argv', argv), \
             patch.object(controller_module, 'KubernetesBackend', return_value=backend), \
             patch.object(controller_module.time, 'sleep', side_effect=tick_sleep), \
             redirect_stdout(output):
            def execute():
                try:
                    controller_module.main()
                except (StopAuditLoop, SystemExit):
                    pass
            if now is None:
                execute()
            else:
                with patch.object(controller_module.time, 'time', return_value=now):
                    execute()
        return output.getvalue()

    def test_kubectl_timeout_is_retryable_not_an_unhandled_controller_crash(self):
        # Actual backend timeout path, no kubectl or cluster is invoked.
        with patch('m1.backend.subprocess.run', side_effect=subprocess.TimeoutExpired('kubectl', 20)):
            try:
                self.run_cli_bounded(self.backend, iterations=1)
            except subprocess.TimeoutExpired as exc:
                self.fail(f'TimeoutExpired escaped the controller retry handler: {exc}')
        self.assertIsNone(self.store.read()['failure'])

    def test_missing_final_payload_must_reach_failure_instead_of_retrying_forever(self):
        # Commit a real, checksummed checkpoint first, then simulate loss of its payload.
        trainer = Trainer(self.config)
        trainer.update()
        ref = checkpoint.save(self.root, 'final', self.state['run_id'], trainer.snapshot())
        self.store.change(lambda state: state.update(final=ref))
        (self.root / 'checkpoints' / 'final' / 'state.pt').unlink()
        output = self.run_cli_bounded(CompletedBackend(self.state['deadline'] - 1),
                                      now=self.state['deadline'] + 600)
        result = self.store.read()
        self.assertEqual(result['phase'], 'FAILED',
                         f'Permanent missing final evidence is still {result["phase"]}, '
                         f'failure={result["failure"]}, despite expired deadline. Output: {output}')

    def test_missing_owned_job_must_record_failure_intent_after_deadline(self):
        # A successful API read returns an empty response for --ignore-not-found.
        # This is confirmed absence, not an API outage.
        response = subprocess.CompletedProcess(['kubectl'], 0, stdout='', stderr='')
        with patch('m1.backend.subprocess.run', return_value=response):
            output = self.run_cli_bounded(self.backend, now=self.state['deadline'] + 600)
        result = self.store.read()
        self.assertIsNotNone(result['failure'],
                         f'Confirmed loss of owned Job remains {result["phase"]}, '
                         f'failure={result["failure"]}. Output: {output}')

    def test_process_completion_time_is_not_the_later_poll_time(self):
        backend = ProcessBackend(self.root)
        self.addCleanup(backend.close)
        process = subprocess.Popen([sys.executable, '-c', 'pass'],
                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        backend.processes['finished'] = process
        self.assertEqual(process.wait(timeout=5), 0)
        definitely_exited_by = time.time()
        time.sleep(0.08)  # controller has not observed the child yet
        observed = backend.observe({})
        self.assertTrue(observed.succeeded)
        if observed.completed_at is not None:
            self.assertLessEqual(observed.completed_at, definitely_exited_by,
                                 f'Process already known dead by {definitely_exited_by}, '
                                 f'but completion reported at later poll {observed.completed_at}')


if __name__ == '__main__':
    unittest.main(verbosity=2)
