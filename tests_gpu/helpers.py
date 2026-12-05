"""Synthetic fixtures for CPU tests. These are NOT GPU hardware evidence."""
from dataclasses import asdict
from pathlib import Path
from m1.gpu_kube import Settings
from m1.gpu_runtime import TORCH_BUILD, PYTHON_VERSION
from m1.training import Config, code_id, environment

COMMIT = 'a' * 40
UUID = 'GPU-01234567-89ab-cdef-0123-456789abcdef'
IMAGE = 'registry.example/ba-gpu@sha256:' + 'b' * 64
IMAGE_ID = 'containerd://sha256:' + 'c' * 64


def settings(root: Path, **changes):
    data = dict(context='explicit-context', node='debian-node', namespace='gpu-test',
                image=IMAGE, controller_root=str(root), host_root=str(root), pv='gpu-test-pv')
    data.update(changes)
    return Settings(**data)


def profile():
    env = environment(Config())
    env.update(torch=TORCH_BUILD, python=PYTHON_VERSION, device='cuda', cuda='12.8', cuda_rng_devices=1)
    return {'schema': 1, 'source_commit': COMMIT, 'code_sha256': code_id(), 'environment': env,
            'gpu': {'uuid': UUID, 'name': 'SYNTHETIC GPU', 'driver': '570.124.06',
                    'capability': [8, 6], 'total_memory': 123456},
            'cuda_operation': {'device': 'cuda:0', 'matmul_exact': True},
            'determinism': {'algorithms': True, 'threads': 1, 'cudnn_benchmark': False,
                            'matmul_tf32': False, 'cudnn_tf32': False,
                            'cublas_workspace_config': ':4096:8'}}


def observed():
    return {'cluster_uid': 'cluster-uid', 'node_uid': 'node-uid', 'hostname': 'node-hostname'}


def frozen(root, s, series='synthetic-series'):
    return {'schema': 1, 'series': series, 'series_root': str(root.parent),
            'settings': asdict(s), **observed(), 'job': 'gpu-case', 'image': IMAGE,
            'image_id': IMAGE_ID, 'profile': profile()}
