"""Mocked Kubernetes API tests. No cluster or GPU is contacted."""
from copy import deepcopy
from dataclasses import asdict
import json
from pathlib import Path
import subprocess
import tempfile
import time
import unittest
from unittest.mock import patch

from m1.errors import ConflictError, PermanentBackendError, RetryableBackendError
from m1.gpu_kube import (Kube, Registry, GPUBackend, LABEL, Settings,
                         storage_resources, image_identity, pod_evidence)
from m1.gpu_smoke import probe_manifest, _namespace_empty, cleanup, cleanup_list_rights
from helpers import settings, frozen, observed, IMAGE_ID


class KubeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name); self.s = settings(self.root)
        self.registry = Registry(self.root, 'synthetic-series')
        self.kube = Kube(self.s, registry=self.registry)

    def test_every_request_has_explicit_context_and_finite_timeout(self):
        result = subprocess.CompletedProcess([], 0, '{}', '')
        with patch('m1.gpu_kube.subprocess.run', return_value=result) as run:
            self.kube.call('get', 'pods')
            self.kube.call('logs', 'my-pod', '-c', 'trainer')
            for call in run.call_args_list:
                self.assertEqual(call.args[0][:6], ['kubectl', '--context', self.s.context, '--request-timeout=10s', '--namespace', self.s.namespace])
                self.assertEqual(call.kwargs['timeout'], 20)
                self.assertFalse(call.kwargs.get('shell', False))

    def test_changed_global_default_cannot_change_request_context(self):
        with patch.dict('os.environ', {'KUBECONFIG': '/different/default-context'}), patch('m1.gpu_kube.subprocess.run', return_value=subprocess.CompletedProcess([], 0, '{}', '')) as run:
            self.kube.call('get', 'node', self.s.node)
            self.assertIn(self.s.context, run.call_args.args[0])

    def test_context_repointed_to_other_cluster_prevents_write(self):
        self.kube.cluster_uid = 'cluster-original'
        with patch.object(self.kube, '_request', return_value=json.dumps({'metadata': {'uid': 'other-cluster'}})) as request:
            with self.assertRaisesRegex(PermanentBackendError, 'different cluster'):
                self.kube.call('delete', 'job', 'x')
            self.assertEqual(request.call_count, 1)
            self.assertEqual(request.call_args.args[0], 'get')

    def test_node_replacement_prevents_write(self):
        self.kube.node_uid = 'original-node'
        with patch.object(self.kube, '_request', return_value=json.dumps({'metadata': {'uid': 'new-node'}})):
            with self.assertRaisesRegex(PermanentBackendError, 'Node has been replaced'):
                self.kube.call('create', '-f', '-', body={})

    def test_namespace_replacement_prevents_write(self):
        self.registry.record({'kind': 'Namespace', 'name': self.s.namespace, 'uid': 'ours'})
        with patch.object(self.kube, '_request', return_value=json.dumps({'metadata': {'uid': 'foreign'}})):
            with self.assertRaisesRegex(PermanentBackendError, 'namespace UID'):
                self.kube.call('patch', 'job', 'x')

    def test_timeout_is_explicit_and_no_credential_output_archived(self):
        with patch('m1.gpu_kube.subprocess.run', side_effect=subprocess.TimeoutExpired('kubectl', 20, output='TOKEN=secret')):
            with self.assertRaisesRegex(RetryableBackendError, 'timed out') as caught:
                self.kube.call('get', 'pods')
            self.assertNotIn('secret', str(caught.exception))

    def test_missing_kubectl_is_clear(self):
        with patch('m1.gpu_kube.subprocess.run', side_effect=FileNotFoundError()):
            with self.assertRaisesRegex(PermanentBackendError, 'kubectl is missing'):
                self.kube.call('get', 'pods')

    def test_forbidden_error_does_not_archive_auth_stdout(self):
        with patch('m1.gpu_kube.subprocess.run', return_value=subprocess.CompletedProcess([], 1, 'secret', 'Forbidden: token=secret')):
            with self.assertRaises(PermanentBackendError) as caught:
                self.kube.call('get', 'pods')
            self.assertNotIn('secret', str(caught.exception))

    def test_create_lost_ack_is_not_adopted_or_retried(self):
        manifest = storage_resources(self.s, self.registry.series, str(self.root), 'host')[0]
        with patch.object(self.kube, 'call', side_effect=RetryableBackendError('lost acknowledgement')):
            with self.assertRaises(RetryableBackendError): self.kube.create(manifest)
        entry = self.registry.read()[0]
        self.assertIsNone(entry['uid'])
        with patch.object(self.kube, 'call') as call:
            with self.assertRaisesRegex(PermanentBackendError, 'no adoption'): self.kube.create(manifest)
            result = self.kube.delete_owned(entry, time.monotonic()+1)
            self.assertEqual(result['cleanup'], 'unconfirmed'); call.assert_not_called()

    def test_create_is_create_not_apply_and_records_uid(self):
        manifest = storage_resources(self.s, self.registry.series, str(self.root), 'host')[0]
        response = deepcopy(manifest); response['metadata']['uid'] = 'created-uid'
        with patch.object(self.kube, 'call', return_value=json.dumps(response)) as call:
            self.kube.create(manifest)
            self.assertEqual(call.call_args.args[:3], ('create', '-f', '-'))
        self.assertEqual(self.registry.read()[0]['uid'], 'created-uid')

    def test_create_foreign_label_is_rejected(self):
        with self.assertRaisesRegex(PermanentBackendError, 'ownership label'):
            self.kube.create({'kind': 'Pod', 'metadata': {'name': 'foreign'}})
        self.assertEqual(self.registry.read(), [])

    def test_registry_cannot_change_confirmed_uid(self):
        self.registry.record({'kind': 'Pod', 'name': 'one', 'uid': 'original'})
        with self.assertRaisesRegex(PermanentBackendError, 'cannot change'):
            self.registry.record({'kind': 'Pod', 'name': 'one', 'uid': 'replacement'})

    def test_delete_uses_uid_and_resource_version_preconditions(self):
        entry = {'kind': 'Pod', 'name': 'owned', 'uid': 'ours'}
        obj = {'metadata': {'uid': 'ours', 'resourceVersion': '123', 'labels': {LABEL: self.registry.series}}}
        with patch.object(self.kube, 'get', side_effect=[obj, None]), patch.object(self.kube, 'call', return_value='{}') as call:
            self.assertEqual(self.kube.delete_owned(entry, time.monotonic()+2)['cleanup'], 'deleted')
            self.assertEqual(call.call_args.args[0:2], ('delete', '--raw'))
            self.assertEqual(call.call_args.kwargs['body']['preconditions'], {'uid': 'ours', 'resourceVersion': '123'})
            self.assertNotIn('--force', call.call_args.args)

    def test_conflict_is_distinct_but_still_permanent(self):
        conflict = subprocess.CompletedProcess([], 1, '', 'Error from server (Conflict): Precondition failed')
        with patch('m1.gpu_kube.subprocess.run', return_value=conflict):
            with self.assertRaises(ConflictError) as caught:
                self.kube.call('get', 'pods')
        self.assertIsInstance(caught.exception, PermanentBackendError)

    def test_delete_conflict_rereads_and_retries_with_uid_precondition(self):
        # A PV turns Released right after its PVC is deleted: the status update
        # changes resourceVersion between our read and our delete.
        entry = {'kind': 'PersistentVolume', 'name': 'owned', 'uid': 'ours'}
        bound = {'metadata': {'uid': 'ours', 'resourceVersion': '123', 'labels': {LABEL: self.registry.series}}}
        released = deepcopy(bound); released['metadata']['resourceVersion'] = '124'
        with patch.object(self.kube, 'get', side_effect=[bound, released, None]), \
             patch.object(self.kube, 'call', side_effect=[ConflictError('kubectl delete: Conflict'), '{}']) as call:
            self.assertEqual(self.kube.delete_owned(entry, time.monotonic()+2)['cleanup'], 'deleted')
        first, second = (c.kwargs['body']['preconditions'] for c in call.call_args_list)
        self.assertEqual(first, {'uid': 'ours', 'resourceVersion': '123'})
        self.assertEqual(second, {'uid': 'ours'})
        self.assertTrue(all(c.args[0:2] == ('delete', '--raw') and '--force' not in c.args
                            for c in call.call_args_list))

    def test_delete_conflict_never_retries_against_a_different_object(self):
        entry = {'kind': 'Pod', 'name': 'owned', 'uid': 'ours'}
        ours = {'metadata': {'uid': 'ours', 'resourceVersion': '123', 'labels': {LABEL: self.registry.series}}}
        relabelled = deepcopy(ours); relabelled['metadata']['labels'] = {}
        for reread, expected in (({'metadata': {'uid': 'foreign'}}, 'absent'), (relabelled, 'unconfirmed')):
            with self.subTest(expected=expected), patch.object(self.kube, 'get', side_effect=[ours, reread]), \
                 patch.object(self.kube, 'call', side_effect=ConflictError('kubectl delete: Conflict')) as call:
                self.assertEqual(self.kube.delete_owned(entry, time.monotonic()+2)['cleanup'], expected)
                self.assertEqual(call.call_count, 1)

    def test_delete_does_not_delete_name_reused_by_foreign_uid(self):
        with patch.object(self.kube, 'get', return_value={'metadata': {'uid': 'foreign'}}), patch.object(self.kube, 'call') as call:
            result = self.kube.delete_owned({'kind': 'Pod', 'name': 'reused', 'uid': 'ours'}, time.monotonic()+1)
            self.assertEqual(result['cleanup'], 'unconfirmed'); call.assert_not_called()

    def test_delete_timeout_not_reported_as_success(self):
        obj = {'metadata': {'uid': 'ours', 'resourceVersion': '123', 'labels': {LABEL: self.registry.series}}}
        with patch.object(self.kube, 'get', return_value=obj), patch.object(self.kube, 'call', return_value='{}'):
            result = self.kube.delete_owned({'kind': 'Pod', 'name': 'owned', 'uid': 'ours'}, time.monotonic()-1)
            self.assertEqual(result['cleanup'], 'unconfirmed')

    def test_probe_and_training_manifests_bind_same_node_gpu_runtime_storage(self):
        s = settings(self.root, runtime_class='nvidia')
        kube = Kube(s, registry=self.registry)
        backend = GPUBackend(kube, self.root/'case', frozen(self.root/'case', s), 'd'*64)
        job = backend.manifest({'run_id': 'run'})
        pod = probe_manifest(s, observed(), self.registry.series, 'nonce')
        for spec in [job['spec']['template']['spec'], pod['spec']]:
            container = spec['containers'][0]
            self.assertEqual(container['resources']['limits']['nvidia.com/gpu'], '1')
            self.assertEqual(container['resources']['requests']['nvidia.com/gpu'], '1')
            self.assertEqual(spec['runtimeClassName'], 'nvidia')
            self.assertEqual(spec['securityContext']['runAsUser'], 1000)
            self.assertTrue(spec['securityContext']['runAsNonRoot'])
            self.assertFalse(spec['automountServiceAccountToken'])
            self.assertEqual(spec['nodeSelector'], {'kubernetes.io/hostname': 'node-hostname'})
            self.assertIn('debian-node', json.dumps(spec['affinity']))
            self.assertEqual(container['volumeMounts'], [{'name': 'state', 'mountPath': '/data'}])
            self.assertIn('activeDeadlineSeconds', spec)
        self.assertIn('m1.gpu_worker', job['spec']['template']['spec']['containers'][0]['command'])
        self.assertIn('m1.gpu_probe', pod['spec']['containers'][0]['command'])

    def test_storage_is_local_retain_and_explicitly_prebound(self):
        ns, pv, pvc = storage_resources(self.s, self.registry.series, str(self.root), 'host')
        self.assertEqual(pv['spec']['local']['path'], str(self.root))
        self.assertEqual(pv['spec']['persistentVolumeReclaimPolicy'], 'Retain')
        self.assertEqual(pvc['spec']['volumeName'], pv['metadata']['name'])
        self.assertNotIn('nfs', pv['spec'])
        self.assertNotIn('hostPath', pv['spec'])

    def test_api_evidence_projection_excludes_secrets(self):
        pod = {'metadata': {'uid': 'u', 'name': 'n', 'annotations': {'token': 'secret'}},
               'spec': {'nodeName': self.s.node, 'containers': [{'env': [{'secret': 'secret'}]}]},
               'status': {'containerStatuses': [{'name': 'trainer', 'imageID': IMAGE_ID}]}}
        self.assertNotIn('secret', json.dumps(pod_evidence(pod)))
        self.assertEqual(image_identity(pod), IMAGE_ID)

    def test_foreign_namespace_resources_prevent_namespace_deletion(self):
        with patch.object(self.kube, 'call', return_value='pods\nwidgets.example\n'), patch.object(self.kube, 'get', side_effect=[{'items': []}, {'items': [{'metadata': {'name': 'foreign'}}]}]):
            empty, detail = _namespace_empty(self.kube, time.monotonic()+1)
            self.assertFalse(empty); self.assertIn('foreign', detail)

    def test_preflight_checks_every_list_right_cleanup_needs(self):
        def call(*args, **_):
            if args[0] == 'api-resources':
                return 'pods\nevents\nsecrets\nwidgets.example\npods\n'
            return 'no' if args[-1] == 'secrets' else 'yes'
        with patch.object(self.kube, 'call', side_effect=call) as mock:
            with self.assertRaisesRegex(PermissionError, 'list secrets'):
                cleanup_list_rights(self.kube)
            asked = [c.args[3] for c in mock.call_args_list if c.args[:2] == ('auth', 'can-i')]
            self.assertEqual(asked, ['pods', 'secrets'])
        with patch.object(self.kube, 'call', side_effect=lambda *a, **_: 'pods\nevents\n' if a[0] == 'api-resources' else 'yes'):
            self.assertEqual(cleanup_list_rights(self.kube), [{'verb': 'list', 'resource': 'pods', 'allowed': True}])

    def test_cleanup_without_confirmed_namespace_ownership_does_nothing(self):
        with patch.object(self.kube, 'get', return_value={'metadata': {'uid': 'foreign'}}), patch.object(self.kube, 'delete_owned') as delete:
            result = cleanup(self.kube, self.root)
            self.assertEqual(result['status'], 'unconfirmed'); delete.assert_not_called()
            self.assertTrue(list(self.root.glob('cleanup-*.json')))

    def test_backend_will_not_adopt_unjournalled_job_even_with_run_label(self):
        case = self.root/'case'; case.mkdir()
        backend = GPUBackend(self.kube, case, frozen(case, self.s), 'd'*64)
        state = {'run_id': 'run'}
        job = backend.manifest(state); job['metadata']['uid'] = 'some-uid'
        with patch.object(backend, 'kubectl', return_value=json.dumps(job)):
            with self.assertRaisesRegex(PermanentBackendError, 'confirmed creation UID'):
                backend.job(state)

    def test_unconfirmed_job_create_is_final_not_a_futile_retry(self):
        # A retry could neither recreate (already journalled) nor adopt (no UID).
        case = self.root/'case'; case.mkdir()
        backend = GPUBackend(self.kube, case, frozen(case, self.s), 'd'*64)
        state = {'run_id': 'run', 'phase': 'STARTING'}
        with patch.object(backend, 'job', return_value=None), \
             patch.object(self.kube, 'call', side_effect=RetryableBackendError('lost acknowledgement')):
            with self.assertRaisesRegex(PermanentBackendError, 'no retry or adoption') as caught:
                backend.run(state)
        self.assertNotIsInstance(caught.exception, RetryableBackendError)
        entry = self.registry.entry('Job', backend.job_name)
        self.assertEqual((entry['uid'], entry['status']), (None, 'create_intent'))


def invalid_setting(name, value):
    def test(self):
        with self.assertRaises(ValueError): settings(self.root, **{name: value})
    return test


for name, value in [('context', ''), ('image', 'ba:latest'), ('runtime_class', 4),
                     ('namespace', 'foreign/name'), ('uid', 0), ('case_seconds', 0),
                     ('controller_root', '/'), ('host_root', 'relative'),
                     ('expected_gpu_uuid', '0')]:
    setattr(KubeTests, 'test_reject_config_' + name, invalid_setting(name, value))
def test_auth_denial_is_clear_boolean_not_transport_retry(self):
    with patch('m1.gpu_kube.subprocess.run', return_value=subprocess.CompletedProcess([], 1, 'no\n', '')):
        self.assertEqual(self.kube.call('auth', 'can-i', 'create', 'pods'), 'no')
KubeTests.test_auth_denial_is_clear_boolean_not_transport_retry = test_auth_denial_is_clear_boolean_not_transport_retry


def test_cleanup_records_owned_orphan_uid_but_never_foreign_child(self):
    self.registry.record({'kind': 'Namespace', 'name': self.s.namespace, 'uid': 'ns-ours'})
    self.registry.record({'kind': 'Job', 'name': 'old-job', 'uid': 'job-ours'})
    pod = {'metadata': {'name': 'orphan', 'uid': 'pod-ours', 'labels': {LABEL: self.registry.series},
                       'ownerReferences': [{'kind': 'Job', 'uid': 'job-ours'}]},
           'spec': {'nodeName': self.s.node}, 'status': {'phase': 'Running'}}
    foreign = deepcopy(pod); foreign['metadata'].update(name='foreign', uid='foreign-pod', ownerReferences=[{'uid': 'foreign-job'}])
    def get(kind, name=None):
        if kind == 'namespace': return {'metadata': {'uid': 'ns-ours'}}
        if kind == 'pods': return {'items': [pod, foreign]}
        raise AssertionError((kind, name))
    with patch.object(self.kube, 'get', side_effect=get), patch('m1.gpu_smoke.capture_log'), \
         patch('m1.gpu_smoke._namespace_empty', return_value=(False, 'foreign remains')), \
         patch.object(self.kube, 'delete_owned', side_effect=lambda entry, until: {**entry, 'cleanup': 'deleted'}) as delete:
        result = cleanup(self.kube, self.root)
    self.assertEqual(self.registry.entry('Pod', 'orphan')['uid'], 'pod-ours')
    self.assertIsNone(self.registry.entry('Pod', 'foreign'))
    self.assertIn('pod-ours', [call.args[0]['uid'] for call in delete.call_args_list])
    self.assertNotIn('foreign-pod', [call.args[0]['uid'] for call in delete.call_args_list])
    self.assertEqual(result['status'], 'unconfirmed')
KubeTests.test_cleanup_records_owned_orphan_uid_but_never_foreign_child = test_cleanup_records_owned_orphan_uid_but_never_foreign_child
