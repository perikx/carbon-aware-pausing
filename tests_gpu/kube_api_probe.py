"""REAL Kubernetes API plumbing check in a disposable kind cluster; NO GPU training.

Creates only a suspended Job and local PV/PVC in a fresh owned namespace.
The GPU probe Pod is server-dry-run validated, never started here.
"""
from dataclasses import asdict
import argparse
import json
from pathlib import Path
import time
import uuid
from m1.errors import PermanentBackendError
from m1.gpu_kube import GPUBackend, Kube, Registry, Settings
from m1.gpu_smoke import cleanup, probe_manifest
from m1.gpu_kube import storage_resources
from m1.storage import atomic_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--context', required=True)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--execute-disposable-kind', action='store_true')
    args = parser.parse_args()
    if args.context != 'kind-ba-m1-gpu-api' or not args.execute_disposable_kind:
        parser.error('only explicit disposable kind-ba-m1-gpu-api is permitted')
    args.output.mkdir(parents=True, exist_ok=False)
    series = 'api-' + uuid.uuid4().hex[:12]
    # The real, verified Python base digest is sufficient for schema validation.
    # No Pod may start; this is NOT the worker-image GPU probe or a GPU success.
    image = 'python@sha256:4c2cf9917bd1cbacc5e9b07320025bdb7cdf2df7b0ceaccb55e9dd7e30987419'
    common = dict(context=args.context, node='ba-m1-gpu-api-control-plane',
        namespace=series, pv=series+'-pv', image=image, controller_root=str(args.output.resolve()),
        host_root='/unused-api-test-path', cleanup_seconds=180)
    s = Settings(**common); registry = Registry(args.output, series)
    kube = Kube(s, registry=registry, audit=args.output/'kubectl.jsonl')
    report = {'status': 'incomplete', 'real_kubernetes_api': True, 'gpu_training_tested': False,
              'pod_training_started': False, 'settings': asdict(s)}
    try:
        nodes = kube.get('nodes')['items']
        assert len(nodes) == 1 and nodes[0]['metadata']['name'] == s.node
        kube.cluster_uid = kube.get('namespace', 'kube-system')['metadata']['uid']
        kube.node_uid = nodes[0]['metadata']['uid']
        observed = {'hostname': nodes[0]['metadata']['labels']['kubernetes.io/hostname']}
        assert kube.get('namespace', s.namespace) is None and kube.get('pv', s.pv) is None
        for manifest in storage_resources(s, series, s.host_root, observed['hostname']):
            kube.create(manifest)
        probe = probe_manifest(s, observed, series, 'api-validation-only')
        returned = json.loads(kube.call('create', '--dry-run=server', '-f', '-', '-o', 'json', body=probe))
        assert returned['spec']['containers'][0]['resources']['limits']['nvidia.com/gpu'] == '1'
        frozen = {'job': 'gpu-api-job', 'hostname': observed['hostname'], 'image_id': 'unused-no-pod'}
        backend = GPUBackend(kube, args.output, frozen, '0'*64)
        state = {'run_id': series, 'phase': 'NEW'}
        manifest = backend.manifest(state); manifest['spec']['suspend'] = True
        job = kube.create(manifest)
        state['job_uid'] = job['metadata']['uid']
        assert backend.job(state)['metadata']['uid'] == state['job_uid']
        assert not kube.get('pods')['items'], 'the schema test must not start a GPU Pod'
        current = kube.get('job', frozen['job'])
        patch = [{'op': 'test', 'path': '/metadata/uid', 'value': current['metadata']['uid']},
                 {'op': 'test', 'path': '/metadata/resourceVersion', 'value': current['metadata']['resourceVersion']},
                 {'op': 'add', 'path': '/metadata/annotations', 'value': {'ba-api-check': 'passed'}}]
        kube.call('patch', 'job', frozen['job'], '--type=json', '-p', json.dumps(patch))
        options = {'apiVersion': 'v1', 'kind': 'DeleteOptions',
                   'preconditions': {'uid': '00000000-0000-0000-0000-000000000000'}}
        try:
            kube.call('delete', '--raw', f'/apis/batch/v1/namespaces/{s.namespace}/jobs/{frozen["job"]}', '-f', '-', body=options)
        except PermanentBackendError:
            pass
        else:
            raise AssertionError('wrong-UID deletion must fail')
        assert kube.get('job', frozen['job'])['metadata']['uid'] == state['job_uid']
        report.update(status='passed', checks=['server_probe_schema', 'real_suspended_job_roundtrip',
            'node_gpu_security_and_storage_fields', 'uid_resourceversion_patch',
            'wrong_uid_delete_rejected', 'no_pods_started'])
    except BaseException as exc:
        report.update(status='failed', error=repr(exc))
        raise
    finally:
        report['cleanup'] = cleanup(kube, args.output)
        if report['cleanup']['status'] != 'confirmed': report['status'] = 'cleanup_unconfirmed'
        atomic_json(args.output/'report.json', report)
    print(json.dumps(report, indent=2))
    if report['status'] != 'passed': raise SystemExit(1)


if __name__ == '__main__': main()
