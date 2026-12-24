"""Subprocess bridge to the `colab` CLI (google-colab-cli)."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

from .config import CliConfig

JSON_BEGIN = "__DRAMA3_JSON_BEGIN__"
JSON_END = "__DRAMA3_JSON_END__"

_SESSION_LINE_RE = re.compile(
    r"^\[(?P<name>[^\]]+)\]\s+(?P<endpoint>\S+)\s+\|\s+Hardware:\s+(?P<hardware>[^|]+?)"
    r"(?:\s+\|\s+Shape:\s+(?P<shape>[^|]+?))?"
    r"\s+\|\s+Variant:\s+(?P<variant>[^|]+?)"
    r"(?:\s+\|\s+Status:\s+(?P<status>.+?))?\s*$"
)


class ColabError(RuntimeError):
    """Raised when a `colab` CLI command fails or returns malformed output."""

    def __init__(
        self,
        message: str,
        *,
        returncode: int = 1,
        stdout: str = "",
        stderr: str = "",
        hint: Optional[str] = None,
    ) -> None:
        super().__init__(message)
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr
        self.hint = hint


@dataclass
class SessionInfo:
    name: str
    endpoint: str
    hardware: str
    shape: str
    variant: str
    status: Optional[str] = None


@dataclass
class ExecResult:
    stdout: str
    stderr: str
    data: Optional[dict[str, Any]]


def extract_sentinel_json(text: str) -> Optional[dict[str, Any]]:
    """Extract the last JSON object wrapped in DRAMA3 sentinel markers."""
    start = text.rfind(JSON_BEGIN)
    if start == -1:
        return None
    payload_start = start + len(JSON_BEGIN)
    end = text.find(JSON_END, payload_start)
    if end == -1:
        return None
    raw = text[payload_start:end].strip()
    if not raw:
        return None
    return json.loads(raw)


def parse_sessions_output(output: str) -> list[SessionInfo]:
    """Parse lines printed by `colab sessions` or `colab status`."""
    sessions: list[SessionInfo] = []
    for raw_line in output.splitlines():
        line = raw_line.strip()
        match = _SESSION_LINE_RE.match(line)
        if not match:
            continue
        sessions.append(
            SessionInfo(
                name=match.group("name").strip(),
                endpoint=match.group("endpoint").strip(),
                hardware=match.group("hardware").strip(),
                shape=(match.group("shape") or "").strip(),
                variant=match.group("variant").strip(),
                status=match.group("status").strip() if match.group("status") else None,
            )
        )
    return sessions


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


class ColabBridge:
    """Typed wrapper around the local `colab` executable."""

    def __init__(self, config: CliConfig, executable: Optional[str] = None) -> None:
        self.config = config
        self.executable = executable or shutil.which("colab") or "colab"

    def is_installed(self) -> bool:
        return shutil.which(self.executable) is not None

    def base_cmd(self) -> list[str]:
        cmd = [self.executable]
        if self.config.colab_auth:
            cmd += ["--auth", self.config.colab_auth]
        if self.config.colab_config:
            cmd += ["--config", self.config.colab_config]
        if self.config.colab_public_api is True:
            cmd.append("--public-api")
        elif self.config.colab_public_api is False:
            cmd.append("--no-public-api")
        return cmd

    def _ensure_installed(self) -> None:
        if not self.is_installed():
            raise ColabError(
                "The `colab` CLI was not found on PATH.",
                hint="Install it with: uv tool install google-colab-cli (or pip install google-colab-cli)",
            )

    @staticmethod
    def _is_transient_network_error(output: str) -> bool:
        lower = output.lower()
        return any(
            marker in lower
            for marker in (
                "network is unreachable",
                "newconnectionerror",
                "connectionerror",
                "readtimeout",
                "read timed out",
                "remotedisconnected",
                "connectionreseterror",
                "temporary failure in name resolution",
            )
        )

    def _run(
        self,
        args: list[str],
        *,
        check: bool = True,
        stream: bool = False,
        on_line: Optional[Callable[[str], None]] = None,
        retries: int = 0,
    ) -> subprocess.CompletedProcess[str]:
        self._ensure_installed()
        cmd = self.base_cmd() + args
        attempt = 0
        while True:
            attempt += 1
            res = self._run_once(cmd, stream=stream, on_line=on_line)
            if res.returncode == 0:
                return res
            combined = f"{res.stderr}\n{res.stdout}"
            if attempt <= retries and self._is_transient_network_error(combined):
                if on_line is not None:
                    on_line(
                        f"[drama3] Transient network error contacting Colab (attempt {attempt}/{retries + 1}); retrying..."
                    )
                time.sleep(min(2.0 * attempt, 6.0))
                continue
            if check:
                raise self._make_error(cmd, res.returncode, res.stdout, res.stderr)
            return res

    def _run_once(
        self,
        cmd: list[str],
        *,
        stream: bool = False,
        on_line: Optional[Callable[[str], None]] = None,
    ) -> subprocess.CompletedProcess[str]:
        if not stream:
            return subprocess.run(cmd, capture_output=True, text=True)

        stdout_lines: list[str] = []
        stderr_lines: list[str] = []
        in_json = False

        proc_p = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        assert proc_p.stdout is not None
        assert proc_p.stderr is not None

        # Read stderr in a lightweight background thread so pipes never deadlock.
        import threading

        def _drain_stderr() -> None:
            for line in proc_p.stderr:
                stderr_lines.append(line)
                if on_line is not None:
                    stripped = line.rstrip("\n")
                    if stripped:
                        on_line(stripped)

        t = threading.Thread(target=_drain_stderr, daemon=True)
        t.start()

        for line in proc_p.stdout:
            stdout_lines.append(line)
            stripped = line.strip()
            if stripped == JSON_BEGIN:
                in_json = True
                continue
            if stripped == JSON_END:
                in_json = False
                continue
            if not in_json and on_line is not None and stripped:
                on_line(stripped)

        proc_p.wait()
        t.join(timeout=5)
        stdout_text = "".join(stdout_lines)
        stderr_text = "".join(stderr_lines)
        return subprocess.CompletedProcess(cmd, proc_p.returncode, stdout_text, stderr_text)

    def _make_error(
        self, cmd: list[str], returncode: int, stdout: str, stderr: str
    ) -> ColabError:
        combined = f"{stderr}\n{stdout}".strip()
        hint: Optional[str] = None
        lower = combined.lower()
        if self._is_transient_network_error(combined):
            hint = (
                "Transient network error reaching Google Colab (often an IPv6 route flap or timeout). "
                "Verify internet connectivity and retry the command."
            )
        elif "not found" in lower and "session" in lower:
            hint = f"Run `drama3 up` to provision a Google Colab {self.config.gpu} session first."
        elif "401" in lower or "403" in lower or "unauthorized" in lower:
            hint = (
                "Check Colab authentication with `colab sessions`. "
                "For ADC auth, configure `--auth adc` after running `gcloud auth application-default login` with Colab scopes."
            )
        elif "502" in lower or "503" in lower or "504" in lower or "capacity" in lower:
            hint = (
                f"Google Colab {self.config.gpu} capacity may be temporarily unavailable (HTTP 503). "
                "Wait a moment and retry `drama3 up`, or try another GPU with `--gpu A100` or `--gpu T4`."
            )
        elif "quota" in lower or "rejected accelerator" in lower or "400" in lower:
            hint = (
                "Your Colab account may not currently have quota for this GPU. "
                "Check `colab usage` or try another accelerator with `--gpu T4`."
            )
        return ColabError(
            f"Command `{' '.join(cmd[:4])} ...` failed (exit {returncode}): {combined[-600:] if combined else 'no output'}",
            returncode=returncode,
            stdout=stdout,
            stderr=stderr,
            hint=hint,
        )

    def list_sessions(self) -> list[SessionInfo]:
        res = self._run(["sessions"], retries=2)
        return parse_sessions_output(res.stdout)

    def find_session(self, session_name: str) -> Optional[SessionInfo]:
        for s in self.list_sessions():
            if s.name == session_name:
                return s
        return None

    def usage(self) -> str:
        res = self._run(["usage"], retries=2)
        return res.stdout.strip()

    def status_text(self, session_name: Optional[str] = None) -> str:
        args = ["status"]
        if session_name:
            args += ["-s", session_name]
        res = self._run(args, check=False, retries=1)
        return (res.stdout + "\n" + res.stderr).strip()

    def create_session(
        self,
        session_name: str,
        *,
        gpu: str = "L4",
        high_mem: bool = False,
        on_line: Optional[Callable[[str], None]] = None,
    ) -> None:
        args = ["new", "-s", session_name]
        if gpu and gpu.upper() != "CPU":
            args += ["--gpu", gpu.upper()]
        if high_mem:
            args.append("--high-mem")
        self._run(args, stream=on_line is not None, on_line=on_line)

    def stop_session(
        self,
        session_name: Optional[str] = None,
        *,
        stop_all: bool = False,
    ) -> str:
        if stop_all:
            res = self._run(["stop", "--all"], retries=1)
        else:
            if not session_name:
                raise ValueError("session_name is required when stop_all is False")
            res = self._run(["stop", "-s", session_name], retries=1)
        return (res.stdout or res.stderr).strip()

    def upload(self, session_name: str, local_path: Path, remote_path: str) -> None:
        self._run(["upload", "-s", session_name, str(local_path), remote_path], retries=2)

    def download(self, session_name: str, remote_path: str, local_path: Path) -> None:
        local_path.parent.mkdir(parents=True, exist_ok=True)
        self._run(["download", "-s", session_name, remote_path, str(local_path)], retries=2)

    def exec_python(
        self,
        session_name: str,
        code: str,
        *,
        env: Optional[dict[str, str]] = None,
        timeout: int = 180,
        stream: bool = True,
        on_line: Optional[Callable[[str], None]] = None,
        retries: int = 1,
    ) -> ExecResult:
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".py", prefix="drama3_remote_", encoding="utf-8", delete=False
        ) as tf:
            tf.write(code)
            script_path = Path(tf.name)
        try:
            args = ["exec", "-s", session_name, "--timeout", str(timeout)]
            for key, value in (env or {}).items():
                args += ["--env", f"{key}={value}"]
            args += ["-f", str(script_path)]
            res = self._run(args, stream=stream, on_line=on_line, retries=retries)
            data = extract_sentinel_json(res.stdout)
            return ExecResult(stdout=res.stdout, stderr=res.stderr, data=data)
        finally:
            script_path.unlink(missing_ok=True)

    def build_proxy_command(
        self, session_name: str, identity: Optional[str] = None
    ) -> str:
        argv = self.base_cmd() + ["ssh", "--proxy-mode", "-s", session_name]
        if identity:
            argv += ["--identity", identity]
        return shlex.join(argv)

    def open_ssh_tunnel(
        self,
        session_name: str,
        *,
        local_port: int,
        remote_port: int,
        identity: Optional[str] = None,
    ) -> int:
        self._ensure_installed()
        if shutil.which("ssh") is None:
            raise ColabError(
                "Local `ssh` binary was not found on PATH.",
                hint="Install OpenSSH client to use `drama3 proxy`.",
            )
        proxy_cmd = self.build_proxy_command(session_name, identity=identity)
        ssh_args = [
            "ssh",
            "-N",
            "-L",
            f"127.0.0.1:{local_port}:127.0.0.1:{remote_port}",
            "-o",
            f"ProxyCommand={proxy_cmd}",
            "-o",
            "StrictHostKeyChecking=no",
            "-o",
            f"UserKnownHostsFile={os.devnull}",
            "-o",
            "ServerAliveInterval=30",
            "-o",
            "ExitOnForwardFailure=yes",
            "-o",
            "LogLevel=ERROR",
        ]
        if identity:
            priv = os.path.expanduser(identity)
            if priv.endswith(".pub") and os.path.exists(priv[:-4]):
                priv = priv[:-4]
            ssh_args += ["-i", priv]
        ssh_args.append("root@colab-runtime")
        return subprocess.call(ssh_args)
