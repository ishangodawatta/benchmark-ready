"""Everything that touches the machine goes through `Host`, so tests can replace it.

`Host.run` executes a command; `Host.read` reads a file under `root` (so a test can point
`/proc` and `/sys` at a fake tree). Nothing here decides anything.
"""
from __future__ import annotations

import dataclasses
import glob
import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.request


@dataclasses.dataclass
class Result:
    rc: int
    out: str = ""
    err: str = ""

    @property
    def ok(self) -> bool:
        return self.rc == 0


def _group_alive(pgid: int) -> bool:
    """Whether any process of the group is still running (zombies waiting for their
    reaper do not count)."""
    for d in glob.glob("/proc/[0-9]*/stat"):
        try:
            with open(d, encoding="utf-8", errors="replace") as f:
                f_ = f.read().rsplit(")", 1)[1].split()
        except (OSError, IndexError):
            continue
        if len(f_) > 2 and f_[2] == str(pgid) and f_[0] != "Z":
            return True
    return False


class Host:
    """The real machine. `root` prefixes /proc and /sys reads (tests use a fake tree)."""

    def __init__(self, root: str = "/"):
        self.root = root
        self.env = dict(os.environ)
        self.env["LC_ALL"] = "C"
        self.env.setdefault("XDG_RUNTIME_DIR", f"/run/user/{os.getuid()}")

    # Commands -----------------------------------------------------------------------------
    def run(self, argv: list[str], timeout: float = 60, stdin: str | None = None,
            env: dict[str, str] | None = None) -> Result:
        """`env` adds to (or overrides) the tools' environment for this command only."""
        try:
            p = subprocess.run(argv, input=stdin, capture_output=True, text=True,
                               timeout=timeout, env={**self.env, **(env or {})})
        except FileNotFoundError:
            return Result(127, "", f"not found: {argv[0]}")
        except subprocess.TimeoutExpired:
            return Result(124, "", f"timed out after {timeout}s: {argv[0]}")
        return Result(p.returncode, p.stdout, p.stderr)

    def popen(self, argv: list[str]) -> subprocess.Popen:
        return subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                text=True, env=self.env, bufsize=1)

    def spawn(self, argv: list[str], env: dict[str, str], cwd: str | None,
              log_path: str) -> subprocess.Popen:
        """Start a long-running command (a lease's own command) with exactly `env`. Its
        output is appended to `log_path` and copied to stderr (the unit's journal)."""
        logf = open(log_path, "a", encoding="utf-8")
        p = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, env=env, cwd=cwd, text=True,
                             errors="replace", bufsize=1, start_new_session=True)

        def tee() -> None:
            with logf:
                for line in p.stdout:
                    logf.write(line)
                    logf.flush()
                    sys.stderr.write(line)
                    sys.stderr.flush()
        threading.Thread(target=tee, daemon=True).start()
        return p

    def stop_group(self, p: subprocess.Popen, timeout: float = 30) -> None:
        """Stop a command started by `spawn` and its whole process group: SIGTERM, up to
        `timeout` seconds for the group to go, then SIGKILL for what is left."""
        try:
            os.killpg(p.pid, signal.SIGTERM)
        except ProcessLookupError:
            return
        deadline = time.monotonic() + timeout
        try:
            p.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            pass
        while time.monotonic() < deadline:
            if not _group_alive(p.pid):
                return
            time.sleep(0.2)
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except ProcessLookupError:
            return
        try:
            p.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass

    def http_json(self, url: str, timeout: float = 5, body: dict | None = None):
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(url, data, {"content-type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.load(r)

    def port_in_use(self, port: int) -> bool:
        """True if something accepts connections on 127.0.0.1:port."""
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sk:
            sk.settimeout(1)
            return sk.connect_ex(("127.0.0.1", port)) == 0

    def evict(self, paths: list[str]) -> None:
        """Drop files from the page cache without root (POSIX_FADV_DONTNEED)."""
        for p in paths:
            fd = os.open(os.path.realpath(p), os.O_RDONLY)
            try:
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            finally:
                os.close(fd)

    # Files --------------------------------------------------------------------------------
    def path(self, p: str) -> str:
        if self.root == "/" or not p.startswith("/"):
            return p
        return os.path.join(self.root, p.lstrip("/"))

    def read(self, p: str) -> str | None:
        try:
            with open(self.path(p), encoding="utf-8", errors="replace") as f:
                return f.read()
        except OSError:
            return None

    def glob(self, pattern: str) -> list[str]:
        prefix = "" if self.root == "/" else self.root.rstrip("/")
        return sorted(g[len(prefix):] for g in glob.glob(self.path(pattern)))

    # Time and identity --------------------------------------------------------------------
    def now(self) -> float:
        return time.time()

    def monotonic(self) -> float:
        return time.monotonic()

    def sleep(self, s: float) -> None:
        if s > 0:
            time.sleep(s)

    def uid(self) -> int:
        return os.getuid()
