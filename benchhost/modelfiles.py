"""Identity of model and binary files: sha256 (from a Hugging Face cache link or by
hashing, cached per session), split-GGUF shards and page-cache residency."""
from __future__ import annotations

import hashlib
import os
import re

from .hostio import Host


def file_sha256(path: str, chunk: int = 1 << 20) -> str | None:
    """sha256 of a file, read in chunks (never whole into memory); None if unreadable."""
    h = hashlib.sha256()
    try:
        with open(path, "rb") as f:
            while True:
                b = f.read(chunk)
                if not b:
                    break
                h.update(b)
    except OSError:
        return None
    return h.hexdigest()


def cached_sha256(path: str, hashes: dict | None = None,
                  allow_hash: bool = True) -> tuple[str | None, str | None]:
    """(sha256, note) of a file through `hashes`, a record kept by the caller (a session
    persists it): resolved path -> size, mtime_ns, inode, ctime_ns and sha256. A file
    whose size, mtime, inode or ctime differs from its record is hashed again, or with
    `allow_hash` False (inside a measured slot) left unknown with a note saying why. The
    inode and ctime catch new bytes given the old mtime (`cp -p`, `rsync -a`,
    `touch -r`): a copy into place changes the inode, and setting the mtime changes the
    ctime (to the kernel's coarse clock, so a change within one tick of the hash, a few
    milliseconds, could still go unseen)."""
    real = os.path.realpath(path)
    try:
        st = os.stat(real)
    except OSError:
        return None, "unreadable"
    rec = (hashes or {}).get(real)
    key = {"size": st.st_size, "mtime_ns": st.st_mtime_ns, "ino": st.st_ino,
           "ctime_ns": st.st_ctime_ns}
    if rec and all(rec.get(k) == v for k, v in key.items()):
        return rec["sha256"], None
    if not allow_hash:
        return None, ("changed since it was hashed before the slots" if rec
                      else "not hashed before the slots")
    digest = file_sha256(real)
    if digest is None:
        return None, "unreadable"
    if hashes is not None:
        hashes[real] = {**key, "sha256": digest}
    return digest, None


def hf_identity(path: str, hashes: dict | None = None, allow_hash: bool = True) -> dict:
    """Identity of a model file. In a Hugging Face cache the snapshot directory is the repo
    commit and the snapshot entry links to `models--*/blobs/<sha256>`; that link is read
    one step only, because current caches make the blob itself a link into a shared store
    whose file name is not this file's hash. Anything else (not a link, a target outside
    the repo's blobs, a name that is not 64 hex digits) is hashed instead, through
    `hashes` (see cached_sha256; never inside a slot). `sha256_method` says which:
    "hf-cache-link", "hashed" or None (unknown, with a `note`)."""
    real = os.path.realpath(path)
    parts = path.split(os.sep)
    out = {"file": os.path.basename(path), "sha256": None, "sha256_method": None,
           "repo": None, "commit": None, "relative": None, "size": None}
    try:
        st = os.stat(real)
        out["size"] = st.st_size
    except OSError:
        return out
    repo_dir = None
    for i, p in enumerate(parts):
        if p.startswith("models--") and i + 2 < len(parts) and parts[i + 1] == "snapshots":
            out["repo"] = p[len("models--"):].replace("--", "/")
            out["commit"] = parts[i + 2]
            out["relative"] = "/".join(parts[i + 3:])
            repo_dir = os.sep.join(parts[:i + 1])
    if repo_dir is not None:
        try:
            target = os.path.normpath(os.path.join(os.path.dirname(path), os.readlink(path)))
        except OSError:
            target = None
        if target is not None and \
                os.path.dirname(target) == os.path.normpath(os.path.join(repo_dir, "blobs")) \
                and re.fullmatch(r"[0-9a-f]{64}", os.path.basename(target)):
            out["sha256"], out["sha256_method"] = os.path.basename(target), "hf-cache-link"
            return out
    digest, note = cached_sha256(path, hashes, allow_hash)
    if digest is None:
        out["note"] = note
        return out
    out["sha256"], out["sha256_method"] = digest, "hashed"
    return out


def model_shards(path: str) -> list[str]:
    """All shards of a split GGUF (name-00001-of-0000N.gguf), else the file itself."""
    m = re.match(r"(.*)-(\d{5})-of-(\d{5})\.gguf$", path)
    if not m:
        return [path]
    n = int(m.group(3))
    return [f"{m.group(1)}-{i:05d}-of-{m.group(3)}.gguf" for i in range(1, n + 1)]


def page_cache_residency(host: Host, paths: list[str]) -> float | None:
    """Fraction of the files' bytes resident in the page cache (fincore)."""
    total = res = 0
    for p in paths:
        r = host.run(["fincore", "--bytes", "--noheadings", "--output", "RES,SIZE",
                      os.path.realpath(p)], timeout=60)
        v = r.out.split() if r.ok else []
        if len(v) < 2:
            return None
        res += int(v[0])
        total += int(v[1])
    return res / total if total else None
