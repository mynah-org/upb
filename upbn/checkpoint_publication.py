"""Crash-safe publication of a checkpoint and its sidecar index.

The publisher deliberately knows nothing about torch.  The caller supplies a
writer that serialises a payload to the supplied binary stream; this keeps the
publication order and its fault-injection surface testable with plain bytes.

The durable order is:

    temporary checkpoint -> checkpoint fsync -> hash temporary checkpoint ->
    temporary index write + fsync -> publish checkpoint -> publish index ->
    directory fsync

The final hook is before the caller writes save telemetry, so an interruption
after publication but before telemetry is also injectable.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping


HOOK_EVENTS = (
    "before_checkpoint_write",
    "before_checkpoint_write_chunk",
    "during_checkpoint_write",
    "after_checkpoint_write_before_fsync",
    "after_checkpoint_fsync_before_hash",
    "during_checkpoint_hash",
    "after_checkpoint_hash_before_index_write",
    "before_index_write",
    "before_index_write_chunk",
    "during_index_write",
    "after_index_write_before_fsync",
    "after_index_fsync_before_checkpoint_publish",
    "after_checkpoint_publish_before_index_publish",
    "after_index_publish_before_directory_fsync",
    "after_directory_fsync_before_telemetry",
)


@dataclass(frozen=True)
class PublicationResult:
    checkpoint: Path
    index: Path
    sha256: str
    bytes_written: int
    timings: dict[str, float]


def _call_hook(hooks, event: str, **context) -> None:
    if hooks is None:
        return
    if callable(hooks):
        hooks(event, **context)
        return
    callback = hooks.get(event) if isinstance(hooks, Mapping) else None
    if callback is not None:
        callback(event, **context)


class _HookedBinaryWriter:
    """A file-like proxy that exposes interruptions during a write."""

    def __init__(self, raw, hooks, event_prefix: str, context: dict):
        self._raw = raw
        self._hooks = hooks
        self._before_chunk = f"before_{event_prefix}_write_chunk"
        self._during = f"during_{event_prefix}_write"
        self._context = context
        self._written = 0

    def write(self, data):
        view = memoryview(data)
        if not view.c_contiguous:
            view = memoryview(view.tobytes())
        else:
            view = view.cast("B")
        total = 0
        while total < len(view):
            _call_hook(self._hooks, self._before_chunk, **self._context,
                       bytes_before=self._written, chunk_bytes=len(view) - total)
            count = self._raw.write(view[total:])
            if count is None or int(count) <= 0:
                raise OSError("checkpoint publication writer made no progress")
            count = int(count)
            total += count
            self._written += count
            _call_hook(self._hooks, self._during, **self._context,
                       bytes_written=self._written, chunk_bytes=count)
        return total

    def __getattr__(self, name):
        return getattr(self._raw, name)


def _fsync_file(path: Path) -> None:
    with path.open("rb") as fh:
        os.fsync(fh.fileno())


def _fsync_directory(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _hash_file(path: Path, hooks, context: dict) -> str:
    digest = hashlib.sha256()
    total = 0
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
            total += len(chunk)
            _call_hook(hooks, "during_checkpoint_hash", **context,
                       bytes_hashed=total,
                       chunk_bytes=len(chunk))
    return digest.hexdigest()


def _write_bytes(stream, data: bytes, chunk_size: int | None = None) -> None:
    if chunk_size is None or chunk_size <= 0:
        stream.write(data)
        return
    for start in range(0, len(data), chunk_size):
        stream.write(data[start:start + chunk_size])


def _quarantine_stale_temporary(path: Path) -> None:
    if not (path.exists() or path.is_symlink()):
        return
    target = path.with_name(path.name + ".interrupted")
    serial = 1
    while target.exists() or target.is_symlink():
        target = path.with_name(path.name + f".interrupted.{serial}")
        serial += 1
    os.replace(path, target)
    _fsync_directory(path.parent)


def publish_checkpoint(
    checkpoint: str | os.PathLike,
    payload,
    index_record: Mapping,
    *,
    hooks=None,
    index_json_kwargs: dict | None = None,
    checkpoint_chunk_size: int | None = None,
    index_chunk_size: int | None = None,
) -> PublicationResult:
    """Publish one checkpoint using the section 9 order.

    ``payload`` is either bytes-like or a callable receiving a binary stream.
    A callable is used by the trainer for ``torch.save``; bytes are used by the
    pure-Python atomicity tests.  Hooks receive the event name first and the
    paths, step and byte counters as keyword context.  Raising from a hook
    simulates an interruption; raising ``OSError(errno.ENOSPC)`` simulates a
    disk-full failure.  A killed process leaves exactly the files reached by
    the interrupted order, while a normal exception leaves temporary files for
    the next attempt to quarantine or replace.
    """
    final = Path(checkpoint)
    index = final.with_suffix(".json")
    attempt = f"{os.getpid()}.{uuid.uuid4().hex}"
    checkpoint_tmp = final.with_name(final.name + f".tmp.{attempt}")
    index_tmp = index.with_name(index.name + f".tmp.{attempt}")
    context = {"checkpoint": final, "index": index, "checkpoint_tmp": checkpoint_tmp,
               "index_tmp": index_tmp, "step": index_record.get("step")}

    started = time.perf_counter()
    _call_hook(hooks, "before_checkpoint_write", **context)
    final.parent.mkdir(parents=True, exist_ok=True)

    t_write = time.perf_counter()
    with checkpoint_tmp.open("wb", buffering=0) as raw:
        stream = _HookedBinaryWriter(raw, hooks, "checkpoint", context)
        if callable(payload):
            payload(stream)
        else:
            _write_bytes(stream, bytes(payload), checkpoint_chunk_size)
        stream.flush()
    write_s = time.perf_counter() - t_write

    _call_hook(hooks, "after_checkpoint_write_before_fsync", **context)
    t_fsync = time.perf_counter()
    _fsync_file(checkpoint_tmp)
    checkpoint_fsync_s = time.perf_counter() - t_fsync

    _call_hook(hooks, "after_checkpoint_fsync_before_hash", **context)
    t_hash = time.perf_counter()
    digest = _hash_file(checkpoint_tmp, hooks, context)
    hash_s = time.perf_counter() - t_hash
    size = checkpoint_tmp.stat().st_size

    _call_hook(hooks, "after_checkpoint_hash_before_index_write", **context,
               sha256=digest, bytes_written=size)
    record = dict(index_record)
    record.update({"full_sha256": digest, "bytes": size})
    index_kwargs = {"ensure_ascii": False, "indent": 2}
    if index_json_kwargs:
        index_kwargs.update(index_json_kwargs)
    index_bytes = (json.dumps(record, **index_kwargs) + "\n").encode("utf-8")

    _call_hook(hooks, "before_index_write", **context, sha256=digest, bytes_written=size)
    t_index = time.perf_counter()
    with index_tmp.open("wb", buffering=0) as raw:
        stream = _HookedBinaryWriter(raw, hooks, "index", context)
        _write_bytes(stream, index_bytes, index_chunk_size)
        stream.flush()
    index_write_s = time.perf_counter() - t_index

    _call_hook(hooks, "after_index_write_before_fsync", **context,
               sha256=digest, bytes_written=size)
    t_index_fsync = time.perf_counter()
    _fsync_file(index_tmp)
    index_fsync_s = time.perf_counter() - t_index_fsync

    _call_hook(hooks, "after_index_fsync_before_checkpoint_publish", **context,
               sha256=digest, bytes_written=size)
    os.replace(checkpoint_tmp, final)

    _call_hook(hooks, "after_checkpoint_publish_before_index_publish", **context,
               sha256=digest, bytes_written=size)
    os.replace(index_tmp, index)

    _call_hook(hooks, "after_index_publish_before_directory_fsync", **context,
               sha256=digest, bytes_written=size)
    t_directory_fsync = time.perf_counter()
    _fsync_directory(final.parent)
    directory_fsync_s = time.perf_counter() - t_directory_fsync

    _call_hook(hooks, "after_directory_fsync_before_telemetry", **context,
               sha256=digest, bytes_written=size)
    return PublicationResult(
        checkpoint=final,
        index=index,
        sha256=digest,
        bytes_written=size,
        timings={"serialize_write_s": write_s, "fsync_s": checkpoint_fsync_s,
                  "hash_s": hash_s, "index_write_s": index_write_s,
                  "index_fsync_s": index_fsync_s, "directory_fsync_s": directory_fsync_s,
                  "elapsed_s": time.perf_counter() - started},
    )
