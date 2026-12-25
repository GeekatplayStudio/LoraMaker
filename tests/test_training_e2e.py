"""Real gradient descent on the CPU, small enough for every test run.

``verify_training.py --tiny`` builds a miniature Stable Diffusion model locally (random weights, no
download), trains a LoRA on it with the real built-in trainer, and checks the file it wrote.
"""
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_the_builtin_trainer_really_learns():
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", PYTHONIOENCODING="utf-8")
    run = subprocess.run([sys.executable, str(ROOT / "verify_training.py"), "--tiny"], capture_output=True, text=True, encoding="utf-8", errors="replace",
                         env=env, cwd=str(ROOT), timeout=900)
    assert run.returncode == 0, run.stdout[-4000:] + run.stderr[-4000:]
    assert "PASS" in run.stdout
