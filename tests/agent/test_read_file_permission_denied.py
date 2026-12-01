"""``read_file``/``search_files`` on a path that exists but cannot be read (EACCES).

The probe used to be a three-way branch over ``[ -f ]`` -> ``wc -c <``, else
``not_regular``, else ``missing``. For a root-owned 0600 file read as uid 1000 ``[ -f ]``
is true (it only stats), the ``<`` redirection dies with EACCES, and the probe's
``2>/dev/null`` throws away the one sentence that names the cause: stdout comes back
empty, ``exit_code != 0`` reads as "the transport is gone", and the caller is told
"Terminal environment unavailable ... Retry shortly" with ``file_size: 0`` for a file
whose size was never measured.

These tests pin the fourth state -- a terminal, named permission error with an *unknown*
size (key omitted, never ``0``) -- plus the neighbours that must not move: a readable
file keeps its size, a missing path stays ``not_found``, a directory/FIFO stays
``not_regular``, and a genuine transport failure keeps asking for a retry.
"""
from __future__ import annotations

import os

import pytest

from terminal_backends.local import LocalEnvironment
from tools.file_operations import UNREADABLE_SENTINEL, ShellFileOperations
from tools.file_operations_common import ExecuteResult


def _shell_ops(tmp_path, monkeypatch) -> ShellFileOperations:
    """Local backend forced onto the shell probe.

    ``HERMES_NATIVE_FILE_READ=0`` because the defect is in the shell probe: on a local
    backend ``read_file`` normally answers through the native reader and never builds it.
    """
    monkeypatch.setenv("HERMES_NATIVE_FILE_READ", "0")
    return ShellFileOperations(LocalEnvironment(cwd=str(tmp_path)))


def _native_ops(tmp_path) -> ShellFileOperations:
    return ShellFileOperations(LocalEnvironment(cwd=str(tmp_path)))


class _UnreadableShell:
    """A fake ``_exec`` that models the shell for one unreadable path, verbatim.

    For a regular file this process may not read, ``[ -f ]`` succeeds and the ``<``
    redirection fails with EACCES; because the probe silences stderr, ``wc`` never runs
    and stdout is EMPTY with a non-zero status -- exactly the answer that used to mean
    "transport down". The readability arm (``-r``) is the only thing that makes the
    state arrive in-band instead.
    """

    def __init__(self, arg: str) -> None:
        self.arg = arg
        self.commands: list[str] = []

    def __call__(self, command: str) -> ExecuteResult:
        self.commands.append(command)
        if f"-r {self.arg} ]" in command:
            # The size probe and the compound read probe ask with the sentinel; the
            # search probe asks with plain "exists"/"not_found" words.
            return ExecuteResult(
                stdout=UNREADABLE_SENTINEL if UNREADABLE_SENTINEL in command else "unreadable")
        return ExecuteResult(stdout="", exit_code=1)


@pytest.mark.parametrize("method", ["read_file", "read_file_raw", "read_file_bytes"])
def test_read_of_an_unreadable_file_is_a_named_permission_error(tmp_path, monkeypatch, method):
    path = str(tmp_path / "root-token")
    ops = _shell_ops(tmp_path, monkeypatch)
    monkeypatch.setattr(ops, "_exec", _UnreadableShell(ops._escape_shell_arg(path)))

    result = getattr(ops, method)(path)
    payload = result.to_dict()

    assert result.error == f"Cannot read '{path}': permission denied."
    for transient in ("Terminal environment unavailable", "Retry shortly", "could not stat"):
        assert transient not in result.error
    # The path is there and the read failed: not a missing file, and not an unknown one.
    assert payload["not_found"] is False
    # The size was never measured. Unknown is omitted from the payload, never ``0``
    # (and never ``null`` either: ``to_dict`` drops ``None`` keys for every tool).
    assert "file_size" not in payload


def test_readability_arm_runs_before_the_redirect(tmp_path, monkeypatch):
    path = str(tmp_path / "root-token")
    ops = _shell_ops(tmp_path, monkeypatch)
    shell = _UnreadableShell(ops._escape_shell_arg(path))
    monkeypatch.setattr(ops, "_exec", shell)

    ops.read_file(path)

    # Without this arm the command has no branch for a regular file we may not open, so
    # EACCES falls into the empty-stdout slot. The fake above answers in-band only when
    # the arm is present, but assert on the emitted command too: a future probe that
    # kept the arm in the wrong place would still be a bug.
    assert any(f"-r {shell.arg} ]" in command for command in shell.commands)


def test_search_files_on_an_unreadable_root_names_the_permission(tmp_path, monkeypatch):
    path = str(tmp_path / "locked-dir")
    ops = _shell_ops(tmp_path, monkeypatch)
    monkeypatch.setattr(ops, "_exec", _UnreadableShell(ops._escape_shell_arg(path)))

    result = ops.search("token", path=path)

    assert result.error == f"Permission denied: {path}"
    assert "Terminal environment unavailable" not in result.error
    assert "Retry shortly" not in result.error


@pytest.mark.parametrize("native", ["1", "0"])
def test_readable_file_still_reports_its_real_size(tmp_path, monkeypatch, native):
    monkeypatch.setenv("HERMES_NATIVE_FILE_READ", native)
    target = tmp_path / "open-token"
    target.write_text("TOKEN-SENTINEL-9f3a\n")

    result = _native_ops(tmp_path).read_file(str(target))

    assert result.error is None
    assert result.file_size == target.stat().st_size
    assert "TOKEN-SENTINEL-9f3a" in result.content


@pytest.mark.parametrize("native", ["1", "0"])
def test_missing_path_is_still_not_found(tmp_path, monkeypatch, native):
    monkeypatch.setenv("HERMES_NATIVE_FILE_READ", native)

    result = _native_ops(tmp_path).read_file(str(tmp_path / "no-such-file"))

    assert result.not_found is True
    assert result.error.startswith("File not found:")
    assert "permission denied" not in result.error


@pytest.mark.parametrize("native", ["1", "0"])
def test_directory_is_still_not_regular(tmp_path, monkeypatch, native):
    monkeypatch.setenv("HERMES_NATIVE_FILE_READ", native)

    result = _native_ops(tmp_path).read_file(str(tmp_path))

    assert "not a regular file" in result.error
    assert result.not_found is False


@pytest.mark.parametrize("native", ["1", "0"])
def test_fifo_is_still_not_regular_and_is_never_opened(tmp_path, monkeypatch, native):
    if not hasattr(os, "mkfifo"):
        pytest.skip("mkfifo is POSIX-only")
    monkeypatch.setenv("HERMES_NATIVE_FILE_READ", native)
    fifo = tmp_path / "blocking-fifo"
    os.mkfifo(str(fifo))

    result = _native_ops(tmp_path).read_file(str(fifo))

    assert "not a regular file" in result.error


def test_genuine_transport_failure_keeps_its_retry_advice(tmp_path, monkeypatch):
    ops = _shell_ops(tmp_path, monkeypatch)
    monkeypatch.setattr(
        ops, "_exec", lambda command: ExecuteResult(stdout="", exit_code=1))

    result = ops.read_file(str(tmp_path / "any-file"))

    assert "Terminal environment unavailable" in result.error
    assert "Retry shortly" in result.error


@pytest.mark.skipif(os.geteuid() == 0,
                    reason="root bypasses permission bits, so chmod 000 still reads")
def test_chmod_000_file_on_disk(tmp_path):
    """The real thing, on a real inode. Skipped wherever the suite runs as root."""
    secret = tmp_path / "root-only"
    secret.write_text("ROOT-ONLY-SENTINEL-c41d\n")
    secret.chmod(0o000)

    for native in ("1", "0"):
        os.environ["HERMES_NATIVE_FILE_READ"] = native
        try:
            result = _native_ops(tmp_path).read_file(str(secret))
        finally:
            os.environ.pop("HERMES_NATIVE_FILE_READ", None)
        payload = result.to_dict()
        assert "permission denied" in result.error.lower(), (native, result.error)
        assert "Retry shortly" not in result.error
        assert payload["not_found"] is False
        assert "file_size" not in payload
