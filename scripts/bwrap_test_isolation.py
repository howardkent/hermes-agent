#!/usr/bin/env python3
"""Run commands in a Bubblewrap sandbox with an isolated Hermes home."""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

repo = Path(__file__).resolve().parent.parent
python_root = Path("/home/howard/.hermes/tools/python-3.14.9+20261021-linux-x64")
venv = Path("/home/howard/.hermes/installs/a012aab808c550e6/environments/58c34b401d404c828219be77ab83b837/venv")
if not shutil.which("bwrap"):
    raise SystemExit("bwrap is required")
if not (repo / ".git").exists() or not (venv / "bin/python").exists():
    raise SystemExit("qualification repo or committed venv is unavailable")

argv = [
    shutil.which("bwrap"), "--unshare-all", "--die-with-parent", "--ro-bind", "/", "/",
    "--tmpfs", "/tmp", "--tmpfs", "/home/howard/.hermes",
    "--dir", "/home/howard/.hermes/tools",
    "--dir", "/home/howard/.hermes/installs",
    "--dir", "/home/howard/.hermes/installs/a012aab808c550e6",
    "--dir", "/home/howard/.hermes/installs/a012aab808c550e6/environments",
    "--dir", "/home/howard/.hermes/installs/a012aab808c550e6/environments/58c34b401d404c828219be77ab83b837",
    "--ro-bind", str(python_root), "/home/howard/.hermes/tools/python-3.14.9+20261021-linux-x64",
    "--ro-bind", str(venv), "/home/howard/.hermes/installs/a012aab808c550e6/environments/58c34b401d404c828219be77ab83b837/venv",
    "--proc", "/proc", "--dev", "/dev",
    "--dir", "/tmp/workspace", "--bind", str(repo), "/tmp/workspace",
    "--chdir", "/tmp/workspace", "--setenv", "HOME", "/tmp/home",
    "--setenv", "HERMES_HOME", "/tmp/hermes-home",
    "--setenv", "HERMES_TEST_BWRAP", "1",
    "--setenv", "HERMES_PYTHON", "/usr/bin/python3",
    "--setenv", "GITHUB_ACTIONS", "true",
    "--setenv", "PYTHONPATH", "/home/howard/.local/lib/python3.13/site-packages",
    "--setenv", "PYTEST_ADDOPTS", "-p no:cacheprovider",
    "--", *sys.argv[1:],
]
if len(sys.argv) == 1:
    argv[-1:] = ["/usr/bin/python3", "-c", "import os,pathlib; assert os.environ['HOME']=='/tmp/home'; assert not pathlib.Path('/home/howard/.hermes/profiles').exists(); print('isolated HOME and Hermes profiles')"]
raise SystemExit(subprocess.call(argv))
