"""Regression from first real kind run: numeric UID absent from /etc/passwd.

The subprocess case simulates a missing passwd record; real container execution
is independently checked by the kind workflow, not claimed by these unit tests.
"""
import os
from pathlib import Path
import shlex
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]


def image_environment():
    result = {}
    for line in (ROOT / "Dockerfile.m1").read_text().splitlines():
        if line.startswith("ENV "):
            for token in shlex.split(line[4:]):
                name, value = token.split("=", 1)
                result[name] = value
    return result


class ContainerRuntimeTests(unittest.TestCase):
    def test_image_declares_nonroot_username_and_writable_cache_location(self):
        env = image_environment()
        self.assertEqual(env.get("USER"), "ba-m1")
        self.assertEqual(env.get("LOGNAME"), "ba-m1")
        self.assertEqual(env.get("HOME"), "/tmp")
        self.assertEqual(env.get("TORCHINDUCTOR_CACHE_DIR"), "/tmp/ba-m1-inductor")
        self.assertIn("USER 1000:1000", (ROOT / "Dockerfile.m1").read_text())

    def test_fresh_unknown_uid_can_initialize_train_and_validate(self):
        env = os.environ.copy()
        for name in ("LOGNAME", "USER", "LNAME", "USERNAME", "HOME", "TORCHINDUCTOR_CACHE_DIR"):
            env.pop(name, None)
        env.update(image_environment())
        script = '''
from unittest.mock import patch
import getpass
with patch("pwd.getpwuid", side_effect=KeyError("numeric container UID has no passwd entry")):
    assert getpass.getuser() == "ba-m1"
    from m1.training import Config, Trainer
    trainer = Trainer(Config(steps=1))
    trainer.update()
    trainer.validate(trainer.snapshot(), require_final=True)
print("unknown-passwd-UID runtime initialization and one validated update passed")
'''
        result = subprocess.run([sys.executable, "-c", script], cwd=ROOT, env=env,
                                text=True, capture_output=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()
