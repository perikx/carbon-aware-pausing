"""CPU-only contract/mocked-CUDA tests, not GPU training success."""
from contextlib import ExitStack
from copy import deepcopy
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from m1.gpu_runtime import collect_profile, validate_profile, write_once, read_frozen, local_filesystem
from m1.training import code_id
from helpers import COMMIT, profile


class RuntimeTests(unittest.TestCase):
    def test_valid_gpu_contract_never_touches_controller_cuda(self):
        with ExitStack() as stack:
            for method in ('is_available', 'device_count', 'get_rng_state_all', 'set_rng_state_all', 'init'):
                stack.enter_context(patch.object(torch.cuda, method, side_effect=AssertionError('controller touched CUDA')))
            self.assertEqual(validate_profile(profile(), expected_code=code_id(), source_commit=COMMIT)['device'], 'cuda')

    def test_no_cuda_is_failure_not_cpu_fallback(self):
        with patch('torch.cuda.is_available', return_value=False), patch('torch.ones') as op:
            with self.assertRaisesRegex(RuntimeError, 'CPU fallback prohibited'):
                collect_profile()
            op.assert_not_called()

    def test_multiple_visible_gpus_are_failure(self):
        with patch('torch.cuda.is_available', return_value=True), patch('torch.cuda.device_count', return_value=2):
            with self.assertRaisesRegex(RuntimeError, 'exactly one'):
                collect_profile()

    def test_missing_cublas_determinism_is_failure(self):
        with patch('torch.cuda.is_available', return_value=True), patch('torch.cuda.device_count', return_value=1), patch.dict('os.environ', {}, clear=True):
            with self.assertRaisesRegex(RuntimeError, 'CUBLAS'):
                collect_profile()

    def test_frozen_contract_is_create_only_and_content_addressed(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'contract.json'
            sha = write_once(path, profile())
            self.assertEqual(read_frozen(path, sha), profile())
            with self.assertRaises(FileExistsError):
                write_once(path, profile())
            path.write_text('{}')
            with self.assertRaisesRegex(ValueError, 'changed'):
                read_frozen(path, sha)

    def test_contract_symlink_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / 'real'
            sha = write_once(target, {})
            alias = Path(tmp) / 'alias'; alias.symlink_to(target)
            with self.assertRaises(ValueError):
                read_frozen(alias, sha)

    def test_runtime_source_commit_unknown_is_clear_failure(self):
        item = profile(); item['source_commit'] = None
        with self.assertRaisesRegex(ValueError, 'Git SHA'):
            validate_profile(item, expected_code=code_id(), source_commit=None)

    def test_local_filesystem_selects_longest_effective_mount(self):
        with tempfile.TemporaryDirectory() as tmp:
            mountinfo = f'1 0 0:1 / / rw - overlay overlay rw\n2 1 8:1 / {tmp} rw - ext4 /dev/mock rw\n'
            self.assertEqual(local_filesystem(Path(tmp), mountinfo=mountinfo)['filesystem'], 'ext4')

    def test_stacked_mounts_use_the_last_listed_effective_mount(self):
        # nfs4 mounted over xfs on the same mountpoint: the path is served by
        # nfs4. The old alphabetical tie-break reported xfs and accepted it.
        with tempfile.TemporaryDirectory() as tmp:
            root = '1 0 0:1 / / rw - overlay overlay rw\n'
            xfs, nfs = f'8:1 / {tmp} rw - xfs /dev/mock rw', f'0:52 / {tmp} rw - nfs4 server:/x rw'
            with self.assertRaisesRegex(ValueError, 'unsupported storage nfs4'):
                local_filesystem(Path(tmp), mountinfo=f'{root}2 1 {xfs}\n3 2 {nfs}\n')
            self.assertEqual(local_filesystem(Path(tmp), mountinfo=f'{root}2 1 {nfs}\n3 2 {xfs}\n')['filesystem'], 'xfs')

    def test_write_once_never_exposes_an_empty_or_partial_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'result.json'
            visible, real_fsync = [], os.fsync
            def fsync(fd):
                # While the bytes are made durable, the polled name must not exist yet.
                visible.append(path.exists())
                return real_fsync(fd)
            with patch('m1.gpu_runtime.os.fsync', side_effect=fsync):
                sha = write_once(path, profile())
            self.assertFalse(visible[0])
            self.assertEqual(read_frozen(path, sha), profile())
            self.assertEqual([p.name for p in Path(tmp).iterdir()], ['result.json'])

    def test_mount_escape_decoding(self):
        with tempfile.TemporaryDirectory(prefix='space here ') as tmp:
            encoded = tmp.replace(' ', r'\040')
            self.assertEqual(local_filesystem(Path(tmp), mountinfo=f'1 0 8:1 / {encoded} rw - xfs /dev/mock rw')['mountpoint'], tmp)


def bad_profile_test(path, value):
    def test(self):
        candidate = deepcopy(profile())
        cursor = candidate
        for key in path[:-1]: cursor = cursor[key]
        cursor[path[-1]] = value
        with self.assertRaises((ValueError, TypeError)):
            validate_profile(candidate, expected_code=code_id(), source_commit=COMMIT)
    return test


for name, path, value in [
    ('schema', ['schema'], 0), ('code_identity', ['code_sha256'], '0'*64),
    ('source_identity', ['source_commit'], 'b'*40), ('cpu_result', ['cuda_operation', 'device'], 'cpu'),
    ('failed_operation', ['cuda_operation', 'matmul_exact'], False),
    ('cpu_torch', ['environment', 'torch'], '2.10.0+cpu'),
    ('wrong_torch_release', ['environment', 'torch'], '2.9.1+cu128'),
    ('wrong_python_patch', ['environment', 'python'], '3.13.6'),
    ('wrong_cuda', ['environment', 'cuda'], '12.6'),
    ('cpu_environment', ['environment', 'device'], 'cpu'),
    ('two_rng_devices', ['environment', 'cuda_rng_devices'], 2),
    ('rng_bool', ['environment', 'cuda_rng_devices'], True),
    ('missing_gpu_uuid', ['gpu', 'uuid'], None), ('mig_uuid', ['gpu', 'uuid'], 'MIG-123'),
    ('unknown_model', ['gpu', 'name'], None), ('old_driver', ['gpu', 'driver'], '550.54.15'),
    ('unknown_driver', ['gpu', 'driver'], 'unknown'),
    ('nondeterminism', ['determinism', 'algorithms'], False),
    ('tf32', ['determinism', 'matmul_tf32'], True)]:
    setattr(RuntimeTests, 'test_reject_' + name, bad_profile_test(path, value))


def unsupported_fs_test(kind):
    def test(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, 'unsupported storage'):
                local_filesystem(Path(tmp), mountinfo=f'1 0 0:1 / / rw - {kind} mock rw')
    return test


for kind in ['nfs', 'nfs4', 'cifs', 'overlay', 'tmpfs', 'fuse.sshfs']:
    setattr(RuntimeTests, 'test_reject_storage_' + kind.replace('.', '_'), unsupported_fs_test(kind))
