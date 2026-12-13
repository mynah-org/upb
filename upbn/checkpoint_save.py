"""The trainer's torch-free checkpoint-save orchestration."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Callable, Mapping

from upbn import resume_checks as RC
from upbn.checkpoint_publication import PublicationResult, publish_checkpoint


def read_jsonl(path: Path) -> tuple[list[dict], list[str]]:
    """Read JSONL and return complete records plus a possibly torn last line."""
    lines = path.read_text().splitlines() if path.exists() else []
    records, torn = [], []
    for i, line in enumerate(lines):
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            if i != len(lines) - 1:
                raise SystemExit(f"{path}: line {i + 1} is not JSON and is not the last line")
            torn.append(line)
    return records, torn


def truncate_log(path: Path, step: int) -> int:
    """Keep JSONL records through ``step`` and preserve removed/torn lines."""
    if not path.exists():
        return 0
    records, torn = read_jsonl(path)
    text = path.read_text()
    lines = text.splitlines()[:len(records)]
    needs_newline = bool(lines) and not text.endswith("\n")
    keep = [line for line, record in zip(lines, records) if int(record.get("step", 0)) <= step]
    drop = [line for line, record in zip(lines, records) if int(record.get("step", 0)) > step] + torn
    if drop or needs_newline:
        if drop:
            with path.with_name(f"{path.name}.after_step_{step:06d}").open("a") as handle:
                handle.write("\n".join(drop) + "\n")
                handle.flush()
                os.fsync(handle.fileno())
        temporary = path.with_name(path.name + ".tmp")
        with temporary.open("w") as handle:
            handle.write("".join(line + "\n" for line in keep))
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    return len(drop)


def resume_directory_problem(out_dir: str | Path, resume_path: str | Path) -> str | None:
    """Reject a non-empty output directory unless the resume file is inside it.

    Resolve the directory containing the requested path, not the path's target;
    a checkpoint symlink may intentionally point into an archive.
    """
    out_dir, resume_path = Path(out_dir), Path(resume_path)
    if (out_dir.exists() and any(p.name != ".acquire3.lock" for p in out_dir.iterdir())
            and out_dir.resolve() != resume_path.parent.resolve()):
        return "--resume: a non-empty output directory must be the checkpoint's own run directory"
    return None


def output_directory_has_artifacts(out_dir: str | Path) -> bool:
    """Whether an output directory contains run data rather than only its lock metadata."""
    out_dir = Path(out_dir)
    return out_dir.exists() and any(p.name != ".acquire3.lock" for p in out_dir.iterdir())


def save_checkpoint(
    path: str | Path,
    step: int,
    payload,
    index_record: Mapping,
    *,
    serializer: Callable,
    validate: Callable[[], None] | None = None,
    hooks=None,
    after_publish: Callable[[PublicationResult], object] | None = None,
    checkpoint_chunk_size: int | None = None,
    index_chunk_size: int | None = None,
):
    """Run the trainer's save policy, with serialization supplied by the caller.

    ``serializer`` receives ``(payload, stream)``. The real trainer supplies
    ``torch.save`` through this seam; tests can supply a bytes writer without
    importing torch. A complete existing pair is refused, while only
    incomplete artifacts are quarantined before publication.
    """
    path = Path(path)
    RC.quarantine_incomplete_checkpoint_artifacts(path)
    problem = RC.existing_checkpoint_problem(path, step)
    if problem:
        raise RuntimeError(problem)
    if validate is not None:
        validate()
    publication = publish_checkpoint(
        path,
        lambda stream: serializer(payload, stream),
        index_record,
        hooks=hooks,
        checkpoint_chunk_size=checkpoint_chunk_size,
        index_chunk_size=index_chunk_size,
    )
    callback_result = after_publish(publication) if after_publish is not None else None
    return publication, callback_result
