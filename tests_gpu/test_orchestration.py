"""CPU orchestration mocks and real subprocess-exit checks. Never GPU evidence."""
from contextlib import ExitStack, redirect_stdout
from copy import deepcopy
from dataclasses import asdict
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch, Mock

from m1 import gpu_controller, worker
from m1.backend import CleanupObservation, Observation
from m1.controller import Controller
from m1.errors import PermanentBackendError, RetryableBackendError
from m1.gpu_kube import Kube, Registry, GPUBackend, LABEL
from m1.gpu_runtime import write_once, read_frozen
from m1.gpu_smoke import run_series, run_controller, verify_gpu_case, CASES, main
from m1.gpu_worker import attest
from m1.protocol import initial
from m1.storage import Store, atomic_json, lock
from m1.training import Config
from helpers import COMMIT, IMAGE_ID, profile, settings, observed, frozen


class OrchestrationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name); self.s = settings(self.root)

    def state(self, *, cuda=True, pause=None):
        return initial(Config(device='cuda' if cuda else 'cpu'), pause_at=pause,
                       pause_seconds=1, deadline=time.time()+60,
                       expected_environment=profile()['environment'] if cuda else None)

    def test_attestation_runs_under_grant_and_exclusive_trainer_lock(self):
        state = self.state(cuda=False)
        state.update(phase='STARTING', epoch=1, grant='pod-a')
        Store(self.root).create(state)
        def hook(current):
            self.assertEqual(current['grant'], 'pod-a')
            with self.assertRaises(BlockingIOError):
                with lock(self.root/'trainer.lock', blocking=False): pass
            raise ValueError('synthetic attestation failure')
        with patch.object(worker, 'Trainer') as trainer:
            with self.assertRaisesRegex(ValueError, 'attestation failure'):
                worker.work(self.root, 'pod-a', before_train=hook)
            trainer.assert_not_called()

    def test_revoked_grant_during_probe_prevents_trainer_initialization(self):
        state = self.state(cuda=False); state.update(phase='STARTING', epoch=1, grant='pod-a')
        store = Store(self.root); store.create(state)
        with patch.object(worker, 'Trainer') as trainer:
            with self.assertRaisesRegex(RuntimeError, 'during pre-training'):
                worker.work(self.root, 'pod-a', before_train=lambda _: store.change(lambda s: s.update(grant=None)))
            trainer.assert_not_called()

    def test_expired_grant_does_not_call_hook(self):
        state = self.state(cuda=False); state['deadline'] = time.time()-1
        Store(self.root).create(state); hook = Mock()
        with self.assertRaisesRegex(RuntimeError, 'deadline'):
            worker.work(self.root, 'pod-a', before_train=hook)
        hook.assert_not_called()

    def test_gpu_worker_rejects_cpu_run_before_probe(self):
        with patch('m1.gpu_worker.collect_profile') as collect:
            with self.assertRaisesRegex(ValueError, 'CPU contract'):
                attest(self.root, 'pod-a', self.state(cuda=False), 'd'*64)
            collect.assert_not_called()

    def test_gpu_worker_rejects_different_physical_gpu(self):
        contract = frozen(self.root, self.s)
        sha = write_once(self.root/'gpu-contract.json', contract)
        different = profile(); different['gpu']['uuid'] = 'GPU-11111111-1111-1111-1111-111111111111'
        with patch('m1.gpu_worker.collect_profile', return_value=different):
            with self.assertRaisesRegex(ValueError, 'UUID/driver'):
                attest(self.root, 'pod-a', self.state(), sha)
        self.assertFalse((self.root/'gpu-pod-a.json').exists())

    def test_gpu_worker_rejects_environment_changed_after_freeze(self):
        contract = frozen(self.root, self.s); sha = write_once(self.root/'gpu-contract.json', contract)
        state = self.state(); state['expected_contract']['environment']['cuda'] = '12.6'
        with patch('m1.gpu_worker.collect_profile') as collect:
            with self.assertRaisesRegex(ValueError, 'frozen M1'):
                attest(self.root, 'pod-a', state, sha)
            collect.assert_not_called()

    def test_attestation_records_actual_granted_uid_and_epoch(self):
        contract = frozen(self.root, self.s); sha = write_once(self.root/'gpu-contract.json', contract)
        state = self.state(); state.update(epoch=2)
        with patch('m1.gpu_worker.collect_profile', return_value=profile()):
            attest(self.root, 'new-pod', state, sha)
        attested = json.loads((self.root/'gpu-new-pod.json').read_text())
        self.assertEqual((attested['uid'], attested['epoch']), ('new-pod', 2))
        self.assertEqual(attested['contract_sha256'], sha)

    def test_real_gpu_controller_process_exits_75_after_mocked_accepted(self):
        case = self.root/'case'; case.mkdir()
        contract = frozen(case, self.s); contract['series_root'] = str(self.root)
        sha = write_once(case/'gpu-contract.json', contract)
        Store(case).create(self.state(pause=13))
        # Only the reconcile result is mocked. The real entrypoint runs in a
        # fresh interpreter and its os._exit bypasses Python finally blocks.
        code = '''import sys
from unittest.mock import patch
from m1.gpu_controller import main
sys.argv = ['gpu_controller', '--root', sys.argv[1], '--contract-sha256', sys.argv[2], '--crash-at', 'ACCEPTED']
with patch('m1.gpu_controller.Controller') as controller:
    controller.return_value.tick.return_value = 'ACCEPTED'
    main()
raise AssertionError('os._exit must not return')
'''
        result = subprocess.run([sys.executable, '-c', code, str(case), sha],
                                text=True, capture_output=True, timeout=20)
        self.assertEqual(result.returncode, 75, result.stderr)
        self.assertIn('ACCEPTED', result.stdout)

    def test_gpu_controller_held_writer_lock_is_durable_failure_not_lock_contention(self):
        # Force-deleted Pod, container still running: the API shows no attempt,
        # but the writer holds trainer.lock. The real reconciler must record this.
        class LiveWriterBackend:
            def observe(self, state):
                return Observation('job', [], suspended=True)
            def suspend(self, state):
                pass
            def cleanup(self, state):
                return CleanupObservation([])
        case = self.root/'case'; case.mkdir()
        contract = frozen(case, self.s); contract['series_root'] = str(self.root)
        sha = write_once(case/'gpu-contract.json', contract)
        state = self.state(pause=13); state.update(phase='SUSPENDING', grant='pod-a', epoch=1, job_uid='job')
        Store(case).create(state)
        argv = ['gpu_controller', '--root', str(case), '--contract-sha256', sha]
        with lock(case/'trainer.lock'), patch.object(sys, 'argv', argv), \
             patch('m1.gpu_controller.GPUBackend', return_value=LiveWriterBackend()), \
             patch('m1.gpu_controller.time.sleep'), redirect_stdout(io.StringIO()):
            with self.assertRaises(SystemExit) as caught:
                gpu_controller.main()
        self.assertEqual(caught.exception.code, 1)
        result = Store(case).read()
        self.assertEqual((result['phase'], result['failure_code']), ('FAILED', 'writer_still_active'))
        self.assertEqual(result['cleanup']['status'], 'unconfirmed')

    def test_unconfirmed_gpu_job_create_fails_at_once_instead_of_burning_retries(self):
        case = self.root/'case'; case.mkdir()
        kube = Kube(self.s, registry=Registry(self.root, 'synthetic-series'))
        backend = GPUBackend(kube, case, frozen(case, self.s), 'd'*64)
        state = self.state(); state['phase'] = 'STARTING'
        store = Store(case); store.create(state)
        with patch.object(backend, 'job', return_value=None), \
             patch.object(kube, 'call', side_effect=RetryableBackendError('lost acknowledgement')):
            self.assertEqual(Controller(store, backend).tick(), 'FAILING')
        current = store.read()
        self.assertEqual(current['failure_code'], 'backend_contract_broken')
        self.assertIn('no retry or adoption', current['failure']['reason'])
        self.assertEqual(current['retries'], {})

    def test_real_controller_subprocess_launcher_archives_exit(self):
        # A missing frozen contract makes the actual fresh controller fail;
        # the launcher must not convert that exit into successful GPU training.
        rc = run_controller(self.root, 'd'*64, self.s)
        self.assertNotEqual(rc, 0)
        # Exactly this failure, not any non-zero exit: an import error or a
        # broken controller also exits non-zero and must not pass this test.
        self.assertEqual(rc, 1)
        log = (self.root/'controller.log').read_text()
        self.assertIn('FileNotFoundError', log)
        self.assertIn('gpu-contract.json', log)
        record = json.loads((self.root/'controller-process.json').read_text())
        self.assertIsInstance(record['pid'], int)
        self.assertEqual(record['returncode'], rc)
        self.assertFalse(record['watchdog_timeout'])

    def test_controller_timeout_preserves_uncertain_outcome(self):
        proc = Mock(pid=12345, returncode=-15)
        proc.wait.side_effect = [subprocess.TimeoutExpired('controller', 1), None]
        proc.poll.return_value = None
        with patch('m1.gpu_smoke.subprocess.Popen', return_value=proc), patch('m1.gpu_smoke.os.killpg') as kill:
            with self.assertRaisesRegex(TimeoutError, 'watchdog'):
                run_controller(self.root, 'd'*64, self.s)
            kill.assert_called_once()
        self.assertTrue(json.loads((self.root/'controller-process.json').read_text())['watchdog_timeout'])

    def test_plain_job_complete_is_not_gpu_success(self):
        atomic_json(self.root/'control.json', {'phase': 'COMPLETED', 'config': {'device': 'cpu'}})
        with self.assertRaisesRegex(AssertionError, 'GPU completion'):
            verify_gpu_case(self.root, frozen(self.root, self.s), 'd'*64)

    def test_missing_attempt_gpu_evidence_is_not_gpu_success(self):
        state = self.state(); state.update(phase='COMPLETED', attempts=[{'uid': 'x', 'epoch': 1, 'start_step': 0}])
        atomic_json(self.root/'control.json', state)
        with self.assertRaises(FileNotFoundError):
            verify_gpu_case(self.root, frozen(self.root, self.s), 'd'*64)

    def test_read_only_cli_never_starts_series(self):
        config = self.root/'config.json'; atomic_json(config, asdict(self.s))
        with patch.object(sys, 'argv', ['gpu_smoke', 'run', '--config', str(config)]), patch('m1.gpu_smoke.inventory', return_value={}), patch('m1.gpu_smoke.run_series') as run, patch('builtins.print'):
            main(); run.assert_not_called()

    def test_execute_requires_explicit_dedicated_slot_confirmation(self):
        config = self.root/'config.json'; atomic_json(config, asdict(self.s))
        with patch.object(sys, 'argv', ['gpu_smoke', 'run', '--execute', '--config', str(config)]), patch('m1.gpu_smoke.run_series') as run, patch('builtins.print'):
            with self.assertRaises(SystemExit) as caught: main()
            self.assertEqual(caught.exception.code, 2); run.assert_not_called()

    def trial_mocks(self, *, probe_error=None, cleanup_status='confirmed'):
        stack = ExitStack(); self.addCleanup(stack.close)
        stack.enter_context(patch('m1.gpu_smoke.inventory', return_value=observed()))
        stack.enter_context(patch('m1.gpu_smoke.source_commit', return_value=COMMIT))
        stack.enter_context(patch('m1.gpu_smoke.Kube.create', return_value={'metadata': {'uid': 'mock'}}))
        stack.enter_context(patch('m1.gpu_smoke.Kube.get', return_value={'status': {'phase': 'Bound'}, 'spec': {'volumeName': self.s.pv}}))
        result = {'profile': profile(), 'image_id': IMAGE_ID, 'status': 'passed'}
        probe = stack.enter_context(patch('m1.gpu_smoke.run_probe', return_value=result, side_effect=probe_error))
        stack.enter_context(patch('m1.gpu_smoke.cleanup', return_value={'status': cleanup_status, 'possibly_active_pods': [] if cleanup_status == 'confirmed' else None}))
        return stack, probe

    def test_probe_failure_archived_and_no_training_started(self):
        stack, _ = self.trial_mocks(probe_error=RuntimeError('CUDA unavailable'))
        run = stack.enter_context(patch('m1.gpu_smoke.run_controller'))
        root, report = run_series(self.s)
        run.assert_not_called()
        self.assertEqual(report['status'], 'failed')
        self.assertFalse(report['gpu_training_tested'])
        self.assertTrue((root/'launcher-error.log').exists())
        self.assertTrue((root/'SHA256SUMS.json').exists())
        self.assertTrue(all(c['status'] == 'not_executed' for c in report['cases']))

    def test_probe_only_success_is_never_claimed_as_training_test(self):
        stack, _ = self.trial_mocks()
        run = stack.enter_context(patch('m1.gpu_smoke.run_controller'))
        _, report = run_series(self.s, only_probe=True)
        run.assert_not_called()
        self.assertEqual(report['status'], 'probe_passed')
        self.assertFalse(report['gpu_training_tested'])

    def test_unconfirmed_cleanup_cannot_be_passed(self):
        self.trial_mocks(cleanup_status='unconfirmed')
        _, report = run_series(self.s, only_probe=True)
        self.assertEqual(report['status'], 'cleanup_unconfirmed')

    def test_user_abort_archived_and_cleanup_attempted(self):
        self.trial_mocks(probe_error=KeyboardInterrupt('simulated user abort'))
        root, report = run_series(self.s)
        self.assertEqual(report['status'], 'interrupted')
        self.assertEqual(report['cleanup']['status'], 'confirmed')
        self.assertFalse(report['gpu_training_tested'])
        self.assertTrue((root/'report.json').exists())

    def test_full_mock_series_freezes_probe_contract_before_each_training(self):
        stack, _ = self.trial_mocks()
        calls = []
        def controller(case, sha, settings, *, crash=False):
            contract = read_frozen(case/'gpu-contract.json', sha)
            state = Store(case).read()
            self.assertEqual(state['expected_contract']['environment'], profile()['environment'])
            self.assertEqual(contract['profile'], profile())
            self.assertLess(time.time(), state['deadline'])
            self.assertIsNone(state['final'])
            calls.append((case.name, crash, state['deadline']))
            if crash:
                state['phase'] = 'ACCEPTED'; atomic_json(case/'control.json', state)
                return 75
            return 0
        stack.enter_context(patch('m1.gpu_smoke.run_controller', side_effect=controller))
        stack.enter_context(patch('m1.gpu_smoke.updates', return_value=list(range(13))))
        stack.enter_context(patch('m1.gpu_smoke.time.sleep'))
        stack.enter_context(patch('m1.gpu_smoke.verify_gpu_case', return_value={'fixture_only': True}))
        comparison = stack.enter_context(patch('m1.gpu_smoke.compare', return_value={'fixture_only': True}))
        root, report = run_series(self.s)
        self.assertEqual(report['status'], 'passed', report)
        self.assertEqual([c['case'] for c in report['cases']], [c[0] for c in CASES])
        self.assertEqual(len(calls), 8)
        self.assertEqual(calls[-2][0:2], ('controller-crash', True))
        self.assertEqual(calls[-1][0:2], ('controller-crash', False))
        self.assertEqual(calls[-1][2], calls[-2][2], 'crash restart must not reset deadline')
        # Every case except the baseline itself is compared with reference-a
        # (a self-comparison would be trivially exact). Was 7 calls before the fix.
        self.assertEqual(comparison.call_count, 6)
        self.assertTrue(all(c.args[0] == root/'reference-a' for c in comparison.call_args_list))
        self.assertEqual(len({Path(c.args[1]) for c in comparison.call_args_list}), 6)
        self.assertEqual({Path(c.args[1]) for c in comparison.call_args_list},
                         {root/name for name, _, _ in CASES if name != 'reference-a'})
        baseline = report['cases'][0]
        self.assertEqual((baseline['case'], baseline['comparison']['role']), ('reference-a', 'reference'))
        self.assertIsNone(baseline['comparison']['state_exact'])
        self.assertTrue(all(c['comparison'] == {'fixture_only': True} for c in report['cases'][1:]))

    def test_failed_comparison_is_never_hidden_by_successful_controller(self):
        stack, _ = self.trial_mocks()
        stack.enter_context(patch('m1.gpu_smoke.run_controller', return_value=0))
        stack.enter_context(patch('m1.gpu_smoke.verify_gpu_case', return_value={}))
        stack.enter_context(patch('m1.gpu_smoke.compare', side_effect=AssertionError('tensor differs: state/cuda_rng/0')))
        _, report = run_series(self.s)
        self.assertEqual(report['status'], 'failed')
        self.assertFalse(report['gpu_training_tested'])
        self.assertIn('cuda_rng', report['error']['message'])


class BackendObservationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name); self.s = settings(self.root)
        kube = Kube(self.s, registry=Registry(self.root, 'synthetic-series'))
        self.backend = GPUBackend(kube, self.root, frozen(self.root, self.s), 'd'*64)
        self.state = {'phase': 'STARTING', 'run_id': 'run'}
        self.pod = {'metadata': {'uid': 'pod-a', 'name': 'pod-a', 'labels': {'ba-run': 'run'}},
                    'spec': {'nodeName': self.s.node}, 'status': {'containerStatuses': [{'name': 'trainer', 'imageID': IMAGE_ID}]}}

    def test_image_id_drift_is_rejected_before_grant(self):
        self.pod['status']['containerStatuses'][0]['imageID'] = 'sha256:'+'f'*64
        self.backend.last_pods = [self.pod]
        with patch('m1.gpu_kube.KubernetesBackend.observe', return_value=Observation('job', ['pod-a'])):
            with self.assertRaisesRegex(PermanentBackendError, 'imageID'):
                self.backend.observe(self.state)

    def test_wrong_node_is_rejected(self):
        self.pod['spec']['nodeName'] = 'other-node'; self.backend.last_pods = [self.pod]
        with patch('m1.gpu_kube.KubernetesBackend.observe', return_value=Observation('job', ['pod-a'])):
            with self.assertRaisesRegex(PermanentBackendError, 'unexpected Node'):
                self.backend.observe(self.state)

    def test_pending_pod_without_image_id_receives_no_grant(self):
        self.pod['status'] = {}; self.backend.last_pods = [self.pod]
        with patch('m1.gpu_kube.KubernetesBackend.observe', return_value=Observation('job', ['pod-a'])):
            self.assertEqual(self.backend.observe(self.state).active, [])

    def test_two_pending_pods_are_not_hidden_from_core_safety_check(self):
        self.pod['status'] = {}; self.backend.last_pods = [self.pod]
        with patch('m1.gpu_kube.KubernetesBackend.observe', return_value=Observation('job', ['pod-a', 'pod-b'])):
            self.assertEqual(self.backend.observe(self.state).active, ['pod-a', 'pod-b'])

    def test_observation_log_preserves_old_pod_absence(self):
        self.backend.last_pods = []
        with patch('m1.gpu_kube.KubernetesBackend.observe', return_value=Observation('job', [], suspended=True)):
            self.backend.observe({**self.state, 'phase': 'SUSPENDING'})
        entry = json.loads((self.root/'observations.jsonl').read_text())
        self.assertEqual(entry['active'], []); self.assertEqual(entry['pod_uids'], [])
        self.assertTrue(entry['suspended'])
