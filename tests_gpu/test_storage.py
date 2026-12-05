"""Real OS flock subprocess checks. NOT a Pod-boundary or GPU hardware proof."""
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest

from m1.gpu_probe import probe_storage
from m1.gpu_runtime import wait_file, write_once
from m1.storage import lock


class StorageTests(unittest.TestCase):
    def test_real_process_lock_exclusion_in_both_directions(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); nonce = 'test-nonce'
            write_once(root/'challenge.json', {'nonce': nonce})
            process = None
            code = ('from pathlib import Path; import sys,time; from m1.gpu_probe import probe_storage; '
                    'probe_storage(Path(sys.argv[1]),sys.argv[2],time.monotonic()+15)')
            try:
                until = time.monotonic()+15
                with lock(root/'host.lock', blocking=False):
                    process = subprocess.Popen([sys.executable, '-c', code, str(root), nonce],
                                               stdout=subprocess.PIPE, stderr=subprocess.PIPE)
                    self.assertEqual(wait_file(root/'host-blocked.json', until), {'nonce': nonce})
                self.assertEqual(wait_file(root/'pod-held.json', until), {'nonce': nonce})
                with self.assertRaises(BlockingIOError):
                    with lock(root/'pod.lock', blocking=False): pass
                write_once(root/'host-ack.json', {'nonce': nonce})
                wait_file(root/'pod-released.json', until)
                with lock(root/'pod.lock', blocking=False): pass
                stdout, stderr = process.communicate(timeout=5)
                self.assertEqual(process.returncode, 0, stderr.decode())
            finally:
                if process is not None and process.poll() is None:
                    process.kill(); process.communicate(timeout=5)

    def test_file_visibility_without_lock_exclusion_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); write_once(root/'challenge.json', {'nonce': 'n'})
            with self.assertRaisesRegex(ValueError, 'host-held flock'):
                probe_storage(root, 'n', time.monotonic()+1)

    def test_wrong_storage_challenge_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); write_once(root/'challenge.json', {'nonce': 'other-mount'})
            with self.assertRaisesRegex(ValueError, 'same challenge'):
                probe_storage(root, 'n', time.monotonic()+1)

    def test_missing_peer_response_has_finite_timeout(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(TimeoutError):
                wait_file(Path(tmp)/'missing', time.monotonic()-1)
