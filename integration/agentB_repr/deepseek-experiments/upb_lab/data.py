"""Manifest handling, prompt selection, latent caching.

Non-negotiables, each enforced here rather than documented:

* a row longer than ``max_seconds`` is **rejected**, never cropped (a cropped
  row trains "stop before the text is finished");
* the voice prompt comes from a *different utterance* of the *same speaker*;
  when no such utterance exists the row is dropped, not silently given another
  speaker's voice (a cross-speaker prompt is a confound an adapter can absorb);
* prompts are also rejected when their transcript equals the target's, which
  catches corpora whose "speaker" field is really a sentence id (the FLEURS
  column the earlier campaign trusted);
* every rejection is counted and reported by reason.
"""
from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass, field
from pathlib import Path

import torch


REQUIRED_FIELDS = ("audio", "ipa", "language", "speaker")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_manifest(path: str | Path, *, limit: int | None = None) -> list[dict]:
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    if limit:
        rows = rows[:limit]
    for row in rows:
        missing = [key for key in REQUIRED_FIELDS if not row.get(key)]
        if missing:
            raise ValueError(f"{path}: row {row.get('audio', row)} lacks {missing}")
    return rows


def remap_paths(rows: list[dict], mapping: dict[str, str]) -> int:
    """Rewrite audio paths by explicit prefix mapping (``--path-map OLD=NEW``)."""
    changed = 0
    for row in rows:
        audio = row["audio"]
        for old, new in mapping.items():
            if audio.startswith(old):
                row["audio"] = new + audio[len(old):]
                changed += 1
                break
    return changed


def content_fingerprint(rows: list[dict]) -> str:
    payload = json.dumps([[r["audio"], r["ipa"], r["speaker"], r["language"]] for r in rows],
                         sort_keys=True, ensure_ascii=False).encode()
    return hashlib.sha256(payload).hexdigest()


# --------------------------------------------------------------------------- prompt selection


@dataclass
class PromptChoice:
    row: dict
    reason: str  # same_speaker | dropped
    same_speaker: bool


def choose_prompt(row: dict, pool: list[dict], rng: random.Random,
                  *, prompt_seconds: float = 5.0) -> dict | None:
    """A prompt row for ``row``: different utterance, same speaker, different text."""
    same = [c for c in pool
            if c["speaker"] == row["speaker"] and c["audio"] != row["audio"]]
    same_different_text = [c for c in same if row.get("transcript") and c.get("transcript")
                           and c["transcript"] != row["transcript"]]
    candidates = same_different_text or same
    if not candidates:
        return None
    return rng.choice(candidates)


def prompt_audit(rows: list[dict], pool: list[dict], rng: random.Random) -> dict:
    """How many rows could get a legitimate same-speaker prompt (no audio cost)."""
    ok = missing = leaked = 0
    for row in rows:
        choice = choose_prompt(row, pool, rng)
        if choice is None:
            missing += 1
            continue
        if row.get("transcript") and choice.get("transcript") == row.get("transcript"):
            leaked += 1
        ok += 1
    return {"rows": len(rows), "with_same_speaker_prompt": ok, "without": missing,
            "identical_transcript": leaked}


# --------------------------------------------------------------------------- audio + latents


def load_audio(path: str | Path, sample_rate: int, max_seconds: float, *,
               reject_long: bool = True, convert_audio=None) -> torch.Tensor:
    """Mono float32 [1, samples] at ``sample_rate``; raises on over-long input."""
    import soundfile as sf

    info = sf.info(str(path))
    if reject_long and info.duration > max_seconds + 1e-6:
        raise ValueError(f"{path}: {info.duration:.2f}s exceeds max_seconds={max_seconds}")
    wav, rate = sf.read(str(path), dtype="float32", always_2d=True)
    wav = torch.from_numpy(wav.mean(axis=1))[None]
    if convert_audio is None:
        from pocket_tts.data.audio_utils import convert_audio as _convert
        convert_audio = _convert
    out = convert_audio(wav, rate, sample_rate, 1).clamp(-1.0, 1.0)
    return out[:, : int(round(max_seconds * sample_rate))]


@dataclass
class CacheStats:
    rows: int = 0
    cached: int = 0
    encoded: int = 0
    dropped: dict[str, int] = field(default_factory=dict)

    def drop(self, reason: str) -> None:
        self.dropped[reason] = self.dropped.get(reason, 0) + 1

    def report(self) -> dict:
        return {"rows": self.rows, "cached": self.cached, "encoded": self.encoded,
                "dropped": dict(sorted(self.dropped.items())),
                "dropped_total": sum(self.dropped.values())}


def _cache_key(path: str, mtime_ns: int, size: int, max_seconds: float, prompt: bool) -> str:
    payload = f"{path}|{mtime_ns}|{size}|{max_seconds}|{prompt}".encode()
    return hashlib.sha256(payload).hexdigest()


def cache_latents(rows: list[dict], pool: list[dict], mimi, *, sample_rate: int = 24000,
                  max_seconds: float = 30.0, prompt_seconds: float = 5.0,
                  seed: int = 0, cache_dir: str | Path | None = None,
                  device: str | torch.device = "cpu", stats: CacheStats | None = None) -> list[dict]:
    """Encode every usable row (target + prompt) once.

    Returns rows with ``latents``, ``voice``, ``prompt_key`` and provenance; rows
    that cannot satisfy the contract are dropped and counted.
    """
    stats = stats or CacheStats()
    cache_dir = Path(cache_dir) if cache_dir else None
    if cache_dir:
        cache_dir.mkdir(parents=True, exist_ok=True)
    by_path = {row["audio"]: row for row in rows}
    out: list[dict] = []
    for index, row in enumerate(rows):
        stats.rows += 1
        target_path = Path(row["audio"])
        if not target_path.exists():
            stats.drop("missing_audio")
            continue
        stat = target_path.stat()
        info_duration = None
        try:
            import soundfile as sf
            info_duration = sf.info(str(target_path)).duration
        except Exception:
            stats.drop("unreadable_audio")
            continue
        if info_duration > max_seconds + 1e-6:
            stats.drop("longer_than_max_seconds")
            continue
        rng = random.Random(seed * 1_000_003 + index)
        prompt_row = choose_prompt(row, pool, rng)
        if prompt_row is None:
            stats.drop("no_same_speaker_prompt")
            continue
        if row.get("transcript") and prompt_row.get("transcript") == row["transcript"]:
            stats.drop("prompt_transcript_equals_target")
            continue
        key_t = _cache_key(str(target_path), stat.st_mtime_ns, stat.st_size, max_seconds, False)
        prompt_path = Path(prompt_row["audio"])
        pstat = prompt_path.stat()
        key_p = _cache_key(str(prompt_path), pstat.st_mtime_ns, pstat.st_size, prompt_seconds, True)
        entry = {"row": row, "cache_key": key_t, "prompt_cache_key": key_p,
                 "prompt_audio": str(prompt_path), "same_speaker": True}
        file_t = cache_dir / f"{key_t}.pt" if cache_dir else None
        file_p = cache_dir / f"{key_p}.pt" if cache_dir else None
        try:
            if file_t is not None and file_t.exists() and file_p is not None and file_p.exists():
                entry["latents"] = torch.load(file_t, map_location="cpu", weights_only=True)
                entry["voice"] = torch.load(file_p, map_location="cpu", weights_only=True)
                stats.cached += 1
            else:
                target = load_audio(target_path, sample_rate, max_seconds)
                prompt = load_audio(prompt_path, sample_rate, prompt_seconds, reject_long=False)
                with torch.no_grad():
                    latents = mimi.encode_to_latent(target[None].to(device)).float().cpu()[0]
                    voice = mimi.encode_to_latent(prompt[None].to(device)).float().cpu()[0]
                entry["latents"], entry["voice"] = latents, voice
                if file_t is not None:
                    torch.save(latents, file_t)
                    torch.save(voice, file_p)
                stats.encoded += 1
        except Exception as exc:  # noqa: BLE001 -- recorded by reason, never silently skipped
            stats.drop(type(exc).__name__)
            continue
        if entry["latents"].shape[0] < 2 or entry["voice"].shape[0] < 2:
            stats.drop("degenerate_latents")
            continue
        out.append(entry)
    return out
