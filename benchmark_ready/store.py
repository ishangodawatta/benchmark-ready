"""Durable files: atomic JSON replace, append-only JSONL, exclusive directories.

Results are never deleted or overwritten: an iteration directory is created with
`exclusive_dir` and a rerun gets a new sequence number.
"""
from __future__ import annotations

import datetime
import json
import os


def utcnow() -> str:
    return datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds")


def ensure_private_dir(path: str) -> str:
    os.makedirs(path, mode=0o700, exist_ok=True)
    os.chmod(path, 0o700)
    return path


def _fsync_dir(path: str) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def write_json_atomic(path: str, data) -> None:
    tmp = f"{path}.tmp.{os.getpid()}"
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        json.dump(data, f, indent=1, sort_keys=True)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    _fsync_dir(os.path.dirname(os.path.abspath(path)))


def write_json_new(path: str, data) -> None:
    """Write a file that must not exist yet (results are never overwritten). Written to a
    temporary file first and linked into place, so the name never holds a torn file."""
    tmp = f"{path}.tmp.{os.getpid()}"
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(data, f, indent=1, sort_keys=True)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        os.link(tmp, path)  # fails if the name exists: exclusive like O_EXCL
    finally:
        os.unlink(tmp)
    _fsync_dir(os.path.dirname(os.path.abspath(path)))


def read_json(path: str, default=None):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return default


def append_jsonl(path: str, record: dict) -> None:
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    with os.fdopen(fd, "a") as f:
        f.write(json.dumps(record, sort_keys=True) + "\n")
        f.flush()
        os.fsync(f.fileno())


def read_jsonl(path: str) -> list[dict]:
    out = []
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    out.append(json.loads(line))
                except ValueError:
                    # A torn last line after a crash: ignore it, never rewrite the file.
                    continue
    except OSError:
        pass
    return out


def exclusive_dir(parent: str, prefix: str) -> str:
    """Create `<parent>/<prefix>-NNNN` with the next free number; never reuse one."""
    ensure_private_dir(parent)
    n = 1 + max([int(d.rsplit("-", 1)[1]) for d in os.listdir(parent)
                 if d.startswith(prefix + "-") and d.rsplit("-", 1)[1].isdigit()] or [0])
    while True:
        path = os.path.join(parent, f"{prefix}-{n:04d}")
        try:
            os.mkdir(path, 0o700)
            return path
        except FileExistsError:
            n += 1
