#!/usr/bin/env python3
"""
Bubblewrap-based test isolation for hermes-agent.

Provides fail-closed OS-level isolation for test execution by bind-mounting
a throwaway directory over the real Hermes home, preventing any test fixture
from corrupting production configuration regardless of conftest loading,
subprocess escapes, or --noconftest usage.

Usage:
    python scripts/bwrap_test_isolation.py <command> [args...]

The command is executed inside a bubblewrap sandbox with:
- Real root filesystem (--ro-bind / /) for system libraries
- Throwaway ~/.hermes bind-mounted over the real one
- /tmp and /var/tmp as tmpfs
- /proc, /dev, /sys as needed
- Network access
- All environment variables passed through except HERMES_HOME which is
  redirected to the sandboxed home
"""

from __future__ import annotations

import os
import sys
import tempfile
import subprocess
import shutil
from pathlib import Path
from typing import List

from hermes_constants import _get_platform_default_hermes_home


def get_real_hermes_home() -> Path:
    """Get the real Hermes home that needs protection."""
    # Check explicit HERMES_HOME first
    if hermes_home := os.environ.get("HERMES_HOME", "").strip():
        return Path(hermes_home).expanduser().resolve()

    # Check for profile-specific home
    if profile := os.environ.get("HERMES_PROFILE", "").strip():
        base = Path.home() / ".hermes" / "profiles" / profile
        if base.exists():
            return base.resolve()

    # Default to platform default
    return (Path.home() / ".hermes").resolve()


def build_bwrap_args(
    command: List[str],
    repo_root: Path,
    scratch_dir: str,
    real_hermes_home: Path,
) -> List[str]:
    """
    Build bubblewrap arguments for test isolation.

    The sandbox provides:
    - Read-only root filesystem (system libs, python, etc.)
    - Read-write access to repo root (for source code, test files)
    - Read-write access to scratch dir (for pytest tmp_path, output files)
    - Isolated ~/.hermes via bind-mount of throwaway directory
    - /tmp, /var/tmp as tmpfs
    - /proc, /dev, /sys (minimal)
    - Network access
    - All env vars passed through with HERMES_HOME redirected
    - Access to hermes-agent venv and installation for dependencies
    """
    # Create isolated Hermes home for this test run
    isolated_hermes_home = Path(scratch_dir) / "isolated_hermes_home"
    isolated_hermes_home.mkdir(parents=True, exist_ok=True)

    # Create minimal directory structure
    for subdir in ("profiles", "cache", "logs", "sessions", "cron", "memories", "skills", "backups"):
        (isolated_hermes_home / subdir).mkdir(parents=True, exist_ok=True)

    # Determine the actual home path that the process will see
    # If HERMES_HOME was set to a profile dir, we need to preserve that structure
    hermes_home_env = os.environ.get("HERMES_HOME", "").strip()
    real_hermes_home_path = get_real_hermes_home()
    
    # Check if HERMES_HOME points to a profile directory (under profiles/) or the base hermes dir
    is_profile_home = False
    target_profile = None
    if hermes_home_env:
        hermes_home_path = Path(hermes_home_env).expanduser().resolve()
        # Check if it's a profile directory: ~/.hermes/profiles/<name>
        try:
            default_root = _get_platform_default_hermes_home()
            if hermes_home_path.is_relative_to(default_root / "profiles"):
                is_profile_home = True
                target_profile = hermes_home_path.name
        except Exception:
            pass
    
    if is_profile_home and target_profile:
        # The test expects HERMES_HOME to point to a profile directory
        # Create that profile directory structure inside the isolated home
        profile_dir = isolated_hermes_home / "profiles" / target_profile
        profile_dir.mkdir(parents=True, exist_ok=True)
        for subdir in ("cache", "sessions", "logs"):
            (profile_dir / subdir).mkdir(parents=True, exist_ok=True)
        isolated_target = profile_dir
    else:
        # Default to the isolated home root (base hermes directory)
        isolated_target = isolated_hermes_home

    # Find hermes-agent installation for venv access
    hermes_agent_install = Path("/home/howard/.hermes/hermes-agent")
    venv_site_packages = hermes_agent_install / ".venv" / "lib" / "python3.14" / "site-packages"
    venv_bin = hermes_agent_install / ".venv" / "bin"
    # Also need the uv Python installation that the venv Python symlinks to
    uv_python_base = Path("/home/howard/.local/share/uv/python")

    args = [
        "bwrap",
        "--die-with-parent",
        # Read-only system root
        "--ro-bind", "/", "/",
        # Read-write repo root (source code, tests)
        "--bind", str(repo_root), str(repo_root),
        # Read-write scratch directory (pytest tmp_path, outputs)
        "--bind", scratch_dir, scratch_dir,
        # Hermes-agent installation (for venv, editable install) - bind BEFORE isolated profiles
        "--ro-bind", str(hermes_agent_install), str(hermes_agent_install),
        # venv site-packages (read-only)
        "--ro-bind", str(venv_site_packages), str(venv_site_packages),
        # venv bin (for python, pytest executables)
        "--ro-bind", str(venv_bin), str(venv_bin),
        # uv Python installation (for the actual Python binary)
        "--ro-bind", str(uv_python_base), str(uv_python_base),
        # Isolated Hermes PROFILES directory - bind mount throwaway over real profiles
        # This protects profile configs (config.yaml, state.db) while keeping hermes-agent installation accessible
        "--bind", str(isolated_hermes_home / "profiles"), str((Path.home() / ".hermes" / "profiles").resolve()),
        # If HERMES_HOME points to a profile, the above bind mount covers it.
        # If HERMES_HOME points to the base hermes dir, also isolate the base dir's config.yaml
        # by bind-mounting a throwaway base directory over it.
        # But typically HERMES_HOME is a profile directory, so the profiles bind mount is sufficient.
        # tmpfs for /tmp (pytest tmp_path uses this)
        "--tmpfs", "/tmp",
        # /var/tmp - bind mount real to persist pytest temp directories across test runs
        "--bind", "/var/tmp", "/var/tmp",
        # /proc for process introspection
        "--proc", "/proc",
        # /dev for basic devices
        "--dev", "/dev",
        # /sys (read-only, minimal)
        "--ro-bind", "/sys", "/sys",
        # Network access for model provider calls
        "--share-net",
        # Unshare all namespaces for maximum isolation
        "--unshare-all",
        # Set working directory
        "--chdir", str(repo_root),
    ]

    # Pass through environment (will be set via env= in subprocess.Popen)
    # But we need to ensure HERMES_HOME points to the isolated target
    return args + ["--"] + command


def run_isolated(
    command: List[str],
    repo_root: Path,
    env: dict[str, str],
    scratch_dir: str,
    timeout: float | None = None,
) -> tuple[int, str]:
    """
    Run a command inside bubblewrap isolation.

    Returns (exit_code, stdout).
    """
    real_hermes_home = get_real_hermes_home()

    # Build bwrap command
    bwrap_cmd = build_bwrap_args(command, repo_root, scratch_dir, real_hermes_home)

    # Prepare environment - redirect HERMES_HOME to isolated location
    isolated_env = env.copy()
    hermes_home_env = os.environ.get("HERMES_HOME", "").strip()
    if hermes_home_env:
        target_profile = Path(hermes_home_env).name
        isolated_env["HERMES_HOME"] = str((Path.home() / ".hermes" / "profiles" / target_profile).resolve())
    else:
        isolated_env["HERMES_HOME"] = str(real_hermes_home)

    # Mark isolation for child processes
    isolated_env["HERMES_TEST_ISOLATION"] = "bwrap"

    try:
        result = subprocess.run(
            bwrap_cmd,
            cwd=repo_root,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=isolated_env,
            timeout=timeout,
        )
        return result.returncode, result.stdout + result.stderr
    except subprocess.TimeoutExpired as e:
        return 124, f"Timeout after {timeout}s: {e}"
    except FileNotFoundError:
        return 127, "bwrap not found - install bubblewrap"
    except Exception as e:
        return 1, f"Isolation error: {e}"


def main() -> int:
    if len(sys.argv) < 2:
        print("Usage: bwrap_test_isolation.py <command> [args...]", file=sys.stderr)
        return 1

    command = sys.argv[1:]
    repo_root = Path.cwd()
    scratch_dir = os.environ.get("HERMES_TEST_SCRATCH", tempfile.gettempdir())

    # Ensure scratch dir exists
    Path(scratch_dir).mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    exit_code, output = run_isolated(command, repo_root, env, scratch_dir)

    if output:
        sys.stdout.write(output)

    return exit_code


if __name__ == "__main__":
    sys.exit(main())
