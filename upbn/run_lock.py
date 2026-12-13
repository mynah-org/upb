"""Exclusive, inspectable locks for trainer run directories."""
from __future__ import annotations

import errno
import fcntl
import json
import os
import stat
import time
from pathlib import Path


def _process_is_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError as exc:
        if exc.errno == errno.ESRCH:
            return False
        return True
    return True


def _read_owner(handle) -> dict:
    handle.seek(0)
    try:
        value = json.load(handle)
    except (OSError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


class RunDirectoryLock:
    """An advisory lock whose stale metadata is harmless and inspectable.

    The kernel lock is the authority. The JSON record makes a held lock
    diagnosable, while a record left by a dead process is automatically
    replaced when the kernel lock is available again.
    """

    def __init__(self, path: Path, handle):
        self.path = path
        self._handle = handle

    @classmethod
    def acquire(cls, directory: str | os.PathLike):
        directory = Path(directory)
        path = directory / ".acquire3.lock"
        flags = os.O_RDWR | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0)
        try:
            if path.is_symlink():
                raise RuntimeError(f"run directory lock path is a symlink: {path}")
            fd = os.open(path, flags, 0o644)
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                os.close(fd)
                raise RuntimeError(f"run directory lock path is not a regular file: {path}")
            handle = os.fdopen(fd, "r+")
        except OSError as exc:
            if exc.errno == errno.ELOOP:
                raise RuntimeError(f"run directory lock path is a symlink: {path}") from exc
            raise
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            owner = _read_owner(handle)
            pid = owner.get("pid")
            started = owner.get("start_time")
            alive = _process_is_alive(pid) if type(pid) is int and pid > 0 else None
            handle.close()
            status = "live" if alive else "stale" if alive is False else "unknown"
            raise RuntimeError(
                f"run directory lock busy ({status}; pid={pid!r}, start_time={started!r}): {path}"
            )
        except OSError as exc:
            if exc.errno not in (errno.EACCES, errno.EAGAIN):
                handle.close()
                raise
            owner = _read_owner(handle)
            pid = owner.get("pid")
            started = owner.get("start_time")
            alive = _process_is_alive(pid) if type(pid) is int and pid > 0 else None
            handle.close()
            status = "live" if alive else "stale" if alive is False else "unknown"
            raise RuntimeError(
                f"run directory lock busy ({status}; pid={pid!r}, start_time={started!r}): {path}"
            )

        owner = {"pid": os.getpid(), "start_time": time.time()}
        handle.seek(0)
        handle.truncate()
        json.dump(owner, handle, sort_keys=True)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
        return cls(path, handle)

    def release(self) -> None:
        if self._handle is not None:
            fcntl.flock(self._handle.fileno(), fcntl.LOCK_UN)
            self._handle.close()
            self._handle = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.release()
