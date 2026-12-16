#!/usr/bin/env python3
"""Speaker-leakage check for voice-invariance panels (SUPERVISED_TRACK section 27.1 F6).

F6 requires, before any voice-invariance claim, a speaker-leakage check:
``sim(gen, prompt)`` versus ``sim(gen, donor voices)``, per prompt condition
(seen-donor-speaker ``donor``, unseen-donor-speaker ``unseen_speaker``,
unseen-parent-speaker cross-language ``parent``). A phonetic prompt-gap test
alone cannot be quoted: a model that ignores the prompt and snaps back to a
donor voice during target-language phones passes the PER prompt gap while
covertly switching voice (Neon F6, ``reviews/20261216_measurers/``).

Direction of the test (read this before quoting any verdict): the intended
voice is the PROMPT speaker's voice. Leakage means the generation is closer
to a donor-voice reference (the target row's original speaker pool) than to
its prompt speaker. Per generated item, with speaker centroids over unit
embeddings (references exclude the prompt speaker identity):

    gap = sim(gen, prompt_wav) - max_speaker sim(gen, donor_speaker_centroid)

    gap < -margin  -> LEAKAGE_SUSPECTED   (donor voice beats the prompt)
    gap > +margin  -> PROMPT_FAITHFUL     (prompt beats every donor voice)
    otherwise      -> AMBIGUOUS

A condition verdict aggregates the items (median gap and leakage fraction;
see ``condition_verdict``). ``NO_LEAKAGE_DETECTED`` is the only clean
condition verdict. Conditions are INCONCLUSIVE (fail closed) when no item is
decidable, when a supplied calibration cell fails, or when no
same-speaker-other-utterance prompt control exists at all.

Embedder-agnostic by design. This tool never loads audio or a speaker model
in its core path: it consumes one embedding vector per wav from a manifest
(JSONL / JSON / NPZ, schema below) or computes them through a pluggable
embedder callable. The documented default embedder is the STIT research
runner's RawNet3 path (``stit-direct:speaker`` in mynah-stit
``examples/runners/direct_runner.py``: ESPnet
``espnet/voxcelebs12_rawnet3@153240190990fb4120e0aceafaa3ef57773f830d`` loaded
via VERSA ``speaker_model_setup``, audio resampled to 16 kHz, embedding =
model output squeezed). ``--embedder builtin:rawnet3`` is a lazy adapter for
exactly that recipe (linear-interpolation resampling instead of
direct_runner's ``resample_poly`` -- a stated deviation); it is EXPERIMENTAL
and unverified in any environment without VERSA/espnet installed. Any other
embedder (ECAPA, WavLM-SV, a future STIT packaged evaluator) plugs in as
``--embedder module:function`` where ``function(path)`` returns a 1-D vector,
or ``module:Class`` for a no-arg class instance with ``embed(path)``. Cosine
scales differ per embedder: embeddings from more than one embedder identity
in one manifest are refused, and a margin measured under one embedder must
not be quoted under another.

Input schema (precomputed mode, ``--embeddings FILE``)
-------------------------------------------------------
JSONL: one row per wav. JSON: a list of rows, or an object
``{"embedder": "...", "calibration": {...}, "rows": [...]}``. NPZ: arrays
``embeddings`` (n, d) float and ``keys`` (n,) str required; optional string
arrays ``speakers, roles, conditions, prompt_keys, prompt_speakers,
target_speakers, items, paths, pools`` (same length; empty string = absent)
and scalar ``embedder``. Row / array fields:

* ``key`` (required, unique): wav filename or id of this recording.
* ``embedding`` (required here): 1-D finite non-zero vector; one dimension
  for the whole manifest.
* ``speaker`` (required for prompt/reference rows): speaker id. On generated
  rows it is ignored -- the prompt speaker is authoritative (below).
* ``role``: ``generated`` | ``prompt`` | ``reference`` (aliases ``gen``,
  ``ref`` accepted). Generated rows are the wavs being judged; prompt and
  reference rows are real recordings. A ``prompt_key`` may point at any
  non-generated row.
* ``condition`` (generated rows, required): ``donor`` |
  ``unseen_speaker`` | ``parent``. Aliases ``seen_donor``/``donor_speaker``
  -> donor; ``unseen``/``unseen_donor_speaker`` -> unseen_speaker;
  ``parent_cross_language``/``unseen_parent_speaker`` -> parent.
* ``prompt_key`` (generated rows, required): ``key`` of the prompt wav that
  conditioned this generation.
* ``prompt_speaker`` (generated, optional): must equal the prompt row's
  ``speaker`` when both are present, else the run fails closed; derived
  from the prompt row when absent.
* ``target_speaker`` (generated, optional): original speaker of the target
  text row -- the specific donor voice that could leak. Its centroid sim is
  reported beside the max-over-donor-speakers sim.
* ``pool`` (reference rows): ``donor`` (default when untagged) | ``parent``
  | ``other``. Donor competitors are reference speakers tagged donor or
  untagged, EXCLUDING the prompt speaker identity (so a donor-condition
  prompt from the donor pool never competes against itself). Tag parent-pool
  references ``parent`` to keep them out of the competitor set.
* ``item`` (generated, optional): id grouping the same target across
  conditions (paired descriptive means over common items are reported).
* ``embedder`` (optional, all rows or none): single identity for the whole
  manifest; mixed identities fail closed.
* ``path``/``audio`` (embedder mode, required): wav path handed to the
  embedder; carried through validation, never emitted in the report.

Embedder mode (``--manifest ROWS.jsonl --embedder SPEC``): rows carry the
same fields except ``embedding``; each row's ``path`` (or ``audio``/``file``,
else ``key``) is passed to the embedder callable once.

Calibration (optional, ``--calibration FILE.json`` or top-level ``calibration``
in a JSON embeddings object): a STIT ``pair_cell`` output
(``stit.calibration.pair_cell``: same/different-speaker real-speech pairs ->
AUC + equal-error threshold) or a flat
``{"auc": ..., "same_pairs": n, "different_pairs": n, "eer_threshold": ...}``.
A supplied cell with AUC < ``--calibration-min-auc`` (default 0.90, the
pair_cell default) or fewer than 30 pairs of either kind makes every
condition INCONCLUSIVE. No calibration supplied -> verdicts are still
computed but labelled ``DESCRIPTIVE_UNCALIBRATED``: the ``--margin`` default
(0.05 cosine points) is a stated placeholder to pre-register, not a
calibrated constant, and RawNet3-class embedders are trained mostly on
English celebrity speech (VoxCeleb), so per-language cells (fr, it here) are
required before quoting cross-language conditions.

Output schema ``upb-speaker-leakage/1`` (JSON, sorted keys, no timestamps,
no filesystem paths): ``embedder{identity,source,dimension}``, ``margin``,
``max_leakage_fraction``, ``calibration``, ``calibration_status``, ``counts``,
``conditions{<condition>:{n, decided_n, counts, fractions, sim_prompt,
sim_donor_best, gap, prompt_other_control_coverage,
prompt_self_sim_other, common_item_gap_mean, verdict, reasons,
evidence_level}}``, per-item records under ``items`` (omit with
``--no-items``): ``key, item, condition, prompt_speaker, target_speaker,
prompt_key, sim_prompt_wav, sim_prompt_centroid, sim_prompt_other,
prompt_self_sim_other, sim_donor_best_centroid, donor_best_speaker,
sim_donor_utterance_max, sim_target_centroid, gap, gap_target, verdict``.
``sim_prompt_other`` is sim(gen, other utterances of the prompt speaker) --
the same-speaker control ceiling for that item; ``prompt_self_sim_other``
is sim(prompt wav, those utterances), an embedder sanity measure that does
not involve the generation at all.

CLI:
  ``speaker_leakage.py --embeddings EMB.jsonl|EMB.json|EMB.npz
  [--calibration CAL.json] [--margin 0.05]
  [--max-leakage-fraction 0.25] [--calibration-min-auc 0.90]
  [--out REPORT.json] [--no-items]``
  ``speaker_leakage.py --manifest ROWS.jsonl --embedder module:fn
  [--rawnet3-cache-dir DIR] [...]``

Exit codes: 0 = every condition present is NO_LEAKAGE_DETECTED;
1 = at least one condition LEAKAGE_SUSPECTED or MIXED_OR_AMBIGUOUS;
4 = at least one condition INCONCLUSIVE (1 takes precedence over 4);
2 = validation/usage error (nothing written); 6 = ``--out`` already exists
(refused, never overwritten).

Limits: (a) this measures embedding geometry only -- an uncalibrated or
language-biased embedder, or a generated-vs-real domain gap (generated wavs
are codec output; references are real), can manufacture or hide a gap;
(b) centroids average away within-speaker variation, so the per-utterance
max is reported beside them; (c) same-speaker-other-utterance controls are
required for a quotable verdict but do not calibrate the margin;
(d) condition verdicts here are one pre-registered rule over descriptive
per-item gaps -- they do not replace the PER prompt gap, they gate whether
it may be quoted as voice invariance at all.
"""
from __future__ import annotations

import argparse
import importlib
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Any, Callable, Mapping, Protocol, Sequence

import numpy as np

SCHEMA = "upb-speaker-leakage/1"
CONDITIONS = ("donor", "unseen_speaker", "parent")
CONDITION_ALIASES = {
    "donor": "donor", "seen_donor": "donor", "seen_donor_speaker": "donor",
    "donor_speaker": "donor", "seen-donor-speaker": "donor",
    "unseen_speaker": "unseen_speaker", "unseen": "unseen_speaker",
    "unseen_donor_speaker": "unseen_speaker", "unseen-donor-speaker": "unseen_speaker",
    "parent": "parent", "parent_cross_language": "parent",
    "cross_language_parent": "parent", "unseen_parent_speaker": "parent",
    "unseen-parent-speaker": "parent",
}
ROLE_ALIASES = {
    "generated": "generated", "gen": "generated", "output": "generated",
    "prompt": "prompt", "reference": "reference", "ref": "reference",
    "real": "reference",
}
POOL_ALIASES = {
    "donor": "donor", "donor_voice": "donor", "donor_speaker": "donor",
    "parent": "parent", "parent_voice": "parent",
    "other": "other", "unknown": "other",
}
VERDICT_FAITHFUL = "PROMPT_FAITHFUL"
VERDICT_LEAKAGE = "LEAKAGE_SUSPECTED"
VERDICT_AMBIGUOUS = "AMBIGUOUS"
VERDICT_INCONCLUSIVE = "INCONCLUSIVE"
COND_CLEAN = "NO_LEAKAGE_DETECTED"
COND_LEAKAGE = "LEAKAGE_SUSPECTED"
COND_MIXED = "MIXED_OR_AMBIGUOUS"
COND_INCONCLUSIVE = "INCONCLUSIVE"
DEFAULT_MARGIN = 0.05
DEFAULT_MAX_LEAKAGE_FRACTION = 0.25
DEFAULT_CALIBRATION_MIN_AUC = 0.90
DEFAULT_CALIBRATION_MIN_PAIRS = 30


class SpeakerLeakageError(ValueError):
    """Fail-closed validation error: malformed manifest, mixed embedders, ..."""


class SpeakerEmbedder(Protocol):
    """Pluggable embedder interface: ``embed(path) -> 1-D embedding``."""

    embedder_id: str

    def embed(self, path: str) -> Sequence[float]:  # pragma: no cover - protocol
        ...


def normalize_condition(raw: Any) -> str:
    if not isinstance(raw, str) or not raw.strip():
        raise SpeakerLeakageError(f"generated row has no condition: {raw!r}")
    key = raw.strip().lower()
    if key not in CONDITION_ALIASES:
        raise SpeakerLeakageError(
            f"unknown condition {raw!r}; expected one of {sorted(CONDITION_ALIASES)}")
    return CONDITION_ALIASES[key]


def _normalize_role(raw: Any, key: str) -> str:
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        raise SpeakerLeakageError(f"row {key!r} has no role (generated|prompt|reference)")
    r = str(raw).strip().lower()
    if r not in ROLE_ALIASES:
        raise SpeakerLeakageError(f"row {key!r}: unknown role {raw!r}")
    return ROLE_ALIASES[r]


def _normalize_pool(raw: Any, key: str) -> str:
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return "donor"  # untagged references are donor competitors (documented)
    p = str(raw).strip().lower()
    if p not in POOL_ALIASES:
        raise SpeakerLeakageError(f"row {key!r}: unknown pool {raw!r}")
    return POOL_ALIASES[p]


def unit(vec: Sequence[float], what: str = "embedding") -> np.ndarray:
    """Unit-normalize a 1-D finite non-zero vector (fail closed otherwise)."""
    arr = np.asarray(vec, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0:
        raise SpeakerLeakageError(f"{what}: expected a non-empty 1-D vector, got shape {arr.shape}")
    if not np.isfinite(arr).all():
        raise SpeakerLeakageError(f"{what}: non-finite values")
    norm = float(np.linalg.norm(arr))
    if norm == 0.0:
        raise SpeakerLeakageError(f"{what}: zero vector has no direction")
    return arr / norm


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    return float(np.dot(unit(a, "a"), unit(b, "b")))


def centroid(vecs: Sequence[Sequence[float]]) -> np.ndarray:
    """Unit vector in the direction of the mean of unit embeddings."""
    units = np.stack([unit(v) for v in vecs])
    mean = units.mean(axis=0)
    norm = float(np.linalg.norm(mean))
    if norm == 0.0:
        raise SpeakerLeakageError("centroid of cancelling embeddings is undefined")
    return mean / norm


def _round(x: float | None) -> float | None:
    return None if x is None else round(float(x), 6)


def _stats(values: Sequence[float]) -> dict:
    vals = [float(v) for v in values]
    if not vals:
        return {"n": 0, "mean": None, "median": None}
    return {"n": len(vals), "mean": _round(statistics.fmean(vals)),
            "median": _round(statistics.median(vals))}


def _clean_str(v: Any) -> str | None:
    if v is None:
        return None
    s = str(v).strip()
    return s if s else None


def validate_rows(raw_rows: Sequence[Mapping[str, Any]],
                  embedder_identity: str | None = None) -> list[dict]:
    """Validate manifest rows and normalize into internal records (fail closed).

    Every row must carry a valid embedding by the time this runs (embedder
    mode inserts them first). Returns records with unit embeddings attached
    under ``unit`` plus the raw ``embedding`` for provenance-free reuse.
    """
    rows: list[dict] = []
    seen_keys: set[str] = set()
    embedder_ids: set = set()
    dimension: int | None = None
    for idx, raw in enumerate(raw_rows):
        if not isinstance(raw, Mapping):
            raise SpeakerLeakageError(f"row {idx}: not an object")
        key = _clean_str(raw.get("key"))
        if key is None:
            raise SpeakerLeakageError(f"row {idx}: missing key")
        if key in seen_keys:
            raise SpeakerLeakageError(f"duplicate key {key!r}")
        seen_keys.add(key)
        role = _normalize_role(raw.get("role"), key)
        emb_id = _clean_str(raw.get("embedder")) or embedder_identity
        embedder_ids.add(emb_id)
        if "embedding" not in raw:
            raise SpeakerLeakageError(f"row {key!r}: missing embedding")
        u = unit(raw["embedding"], f"row {key!r} embedding")
        if dimension is None:
            dimension = int(u.shape[0])
        elif int(u.shape[0]) != dimension:
            raise SpeakerLeakageError(
                f"row {key!r}: embedding dimension {u.shape[0]} != manifest dimension {dimension}")
        rec: dict[str, Any] = {
            "key": key, "role": role, "unit": u,
            "speaker": _clean_str(raw.get("speaker")),
            "pool": _normalize_pool(raw.get("pool") or raw.get("voice_pool"), key),
            "embedder": emb_id,
            "path": _clean_str(raw.get("path") or raw.get("audio") or raw.get("file")),
            "item": _clean_str(raw.get("item")) or key,
            "condition": None, "prompt_key": None,
            "prompt_speaker": _clean_str(raw.get("prompt_speaker")),
            "target_speaker": _clean_str(raw.get("target_speaker")),
        }
        if role == "generated":
            rec["condition"] = normalize_condition(raw.get("condition"))
            rec["prompt_key"] = _clean_str(raw.get("prompt_key"))
            if rec["prompt_key"] is None:
                raise SpeakerLeakageError(f"generated row {key!r}: missing prompt_key")
        else:
            if rec["speaker"] is None:
                raise SpeakerLeakageError(f"{role} row {key!r}: missing speaker")
            if raw.get("condition") not in (None, ""):
                # A condition on a real recording is a labelling error worth surfacing.
                raise SpeakerLeakageError(f"{role} row {key!r}: condition only belongs on generated rows")
        rows.append(rec)
    if len(embedder_ids) > 1:
        raise SpeakerLeakageError(
            f"mixed embedder identities {sorted(str(e) for e in embedder_ids)}: "
            "cosines across embedders are incomparable")
    by_key = {r["key"]: r for r in rows}
    for rec in rows:
        if rec["role"] != "generated":
            continue
        prompt = by_key.get(rec["prompt_key"])
        if prompt is None:
            raise SpeakerLeakageError(
                f"generated row {rec['key']!r}: prompt_key {rec['prompt_key']!r} not in manifest")
        if prompt["role"] == "generated":
            raise SpeakerLeakageError(
                f"generated row {rec['key']!r}: prompt_key {rec['prompt_key']!r} is itself generated")
        if rec["prompt_speaker"] is None:
            rec["prompt_speaker"] = prompt["speaker"]
        elif rec["prompt_speaker"] != prompt["speaker"]:
            raise SpeakerLeakageError(
                f"generated row {rec['key']!r}: prompt_speaker {rec['prompt_speaker']!r} "
                f"!= prompt row speaker {prompt['speaker']!r}")
    if not any(r["role"] == "generated" for r in rows):
        raise SpeakerLeakageError("manifest has no generated rows: nothing to judge")
    return rows


def _rows_from_json_text(text: str) -> tuple[list[dict], dict]:
    data = json.loads(text)
    meta: dict[str, Any] = {}
    if isinstance(data, dict):
        meta["embedder"] = _clean_str(data.get("embedder"))
        if isinstance(data.get("calibration"), Mapping):
            meta["calibration"] = dict(data["calibration"])
        rows = data.get("rows")
        if not isinstance(rows, list):
            raise SpeakerLeakageError("JSON embeddings object must carry a rows list")
        return rows, meta
    if isinstance(data, list):
        return data, meta
    raise SpeakerLeakageError("JSON embeddings must be a list of rows or an object with rows")


def _decode_str_array(arr: Any, name: str, n: int) -> list[str | None]:
    vals = np.asarray(arr).reshape(-1)
    if vals.shape[0] != n:
        raise SpeakerLeakageError(f"NPZ array {name!r}: length {vals.shape[0]} != {n}")
    out: list[str | None] = []
    for v in vals:
        if isinstance(v, bytes):
            v = v.decode("utf-8")
        out.append(_clean_str(v))
    return out


def load_embeddings(path: str | Path) -> tuple[list[dict], dict]:
    """Load precomputed embeddings from .jsonl / .json / .npz (schema in module docstring)."""
    p = Path(path)
    suffix = p.suffix.lower()
    if suffix == ".jsonl":
        rows = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
        return rows, {}
    if suffix == ".json":
        return _rows_from_json_text(p.read_text(encoding="utf-8"))
    if suffix == ".npz":
        with np.load(p, allow_pickle=False) as z:
            names = set(z.files)
            for required in ("embeddings", "keys"):
                if required not in names:
                    raise SpeakerLeakageError(f"NPZ {p.name}: missing required array {required!r}")
            emb = np.asarray(z["embeddings"], dtype=np.float64)
            if emb.ndim != 2:
                raise SpeakerLeakageError(f"NPZ {p.name}: embeddings must be 2-D, got shape {emb.shape}")
            keys = _decode_str_array(z["keys"], "keys", emb.shape[0])
            cols: dict[str, list[str | None]] = {}
            for name in ("speakers", "roles", "conditions", "prompt_keys", "prompt_speakers",
                         "target_speakers", "items", "paths", "pools"):
                if name in names:
                    cols[name] = _decode_str_array(z[name], name, emb.shape[0])
            meta: dict[str, Any] = {}
            if "embedder" in names:
                raw_id = np.asarray(z["embedder"]).reshape(-1)
                if raw_id.size:
                    v = raw_id[0]
                    meta["embedder"] = _clean_str(v.decode("utf-8") if isinstance(v, bytes) else v)
        rows = []
        for i, key in enumerate(keys):
            if key is None:
                raise SpeakerLeakageError(f"NPZ {p.name}: empty key at index {i}")
            row: dict[str, Any] = {"key": key, "embedding": [float(x) for x in emb[i]]}
            field_map = {"speakers": "speaker", "roles": "role", "conditions": "condition",
                         "prompt_keys": "prompt_key", "prompt_speakers": "prompt_speaker",
                         "target_speakers": "target_speaker", "items": "item",
                         "paths": "path", "pools": "pool"}
            for col, field in field_map.items():
                if col in cols and cols[col][i] is not None:
                    row[field] = cols[col][i]
            if "roles" not in cols:
                row["role"] = "generated" if row.get("condition") else "reference"
            rows.append(row)
        return rows, meta
    raise SpeakerLeakageError(f"unsupported embeddings suffix {suffix!r} for {p.name} (.jsonl/.json/.npz)")


def load_manifest(path: str | Path) -> list[dict]:
    """Load embedder-mode rows (.jsonl or .json list/object with rows)."""
    p = Path(path)
    if p.suffix.lower() == ".jsonl":
        return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
    if p.suffix.lower() == ".json":
        rows, _meta = _rows_from_json_text(p.read_text(encoding="utf-8"))
        return rows
    raise SpeakerLeakageError(f"unsupported manifest suffix {p.suffix.lower()!r} for {p.name} (.jsonl/.json)")


# --- calibration -----------------------------------------------------------

def parse_calibration(cal: Mapping[str, Any] | None,
                      min_auc: float = DEFAULT_CALIBRATION_MIN_AUC,
                      min_pairs: int = DEFAULT_CALIBRATION_MIN_PAIRS) -> tuple[str, dict | None]:
    """Classify a supplied STIT pair-cell calibration.

    Returns (status, summary): ``none_supplied`` | ``supplied_pass`` |
    ``supplied_fail``. Accepts a flat ``{auc, same_pairs, different_pairs}``
    or a ``stit.calibration.pair_cell`` cell (AUC under
    ``tests.real_speech``). Unparseable supplied calibration fails closed.
    """
    if cal is None:
        return "none_supplied", None
    auc = cal.get("auc")
    same = cal.get("same_pairs")
    diff = cal.get("different_pairs")
    eer = cal.get("eer_threshold", cal.get("threshold"))
    tests = cal.get("tests")
    if auc is None and isinstance(tests, Mapping):
        real = tests.get("real_speech")
        if isinstance(real, Mapping):
            auc = real.get("auc")
            same = real.get("same_pairs", same)
            diff = real.get("different_pairs", diff)
            eer = real.get("eer", eer)
    summary = {"auc": _round(auc) if isinstance(auc, (int, float)) else None,
               "same_pairs": same if isinstance(same, int) else None,
               "different_pairs": diff if isinstance(diff, int) else None,
               "eer_threshold": _round(eer) if isinstance(eer, (int, float)) else None,
               "lang": _clean_str(cal.get("lang")), "scope": _clean_str(cal.get("scope"))}
    if not isinstance(auc, (int, float)) or not math.isfinite(float(auc)):
        return "supplied_fail", summary
    if (isinstance(same, int) and same < min_pairs) or (isinstance(diff, int) and diff < min_pairs):
        return "supplied_fail", summary
    if float(auc) < min_auc:
        return "supplied_fail", summary
    return "supplied_pass", summary


# --- core analysis (pure) ---------------------------------------------------

def _speaker_groups(records: Sequence[dict]) -> dict[str, list[dict]]:
    groups: dict[str, list[dict]] = {}
    for r in records:
        if r["speaker"] is not None:
            groups.setdefault(r["speaker"], []).append(r)
    return groups


def analyze(records: Sequence[dict], margin: float = DEFAULT_MARGIN,
            max_leakage_fraction: float = DEFAULT_MAX_LEAKAGE_FRACTION,
            calibration: Mapping[str, Any] | None = None,
            calibration_status: str | None = None,
            calibration_summary: dict | None = None,
            embedder_identity: str | None = None,
            embedder_source: str = "precomputed",
            include_items: bool = True) -> dict:
    """Pure leakage analysis over validated records (see module docstring).

    ``records`` must come from ``validate_rows``. No I/O, no audio, no models:
    synthetic unit vectors with known geometry drive the tests.
    """
    if not (math.isfinite(margin) and margin >= 0):
        raise SpeakerLeakageError("margin must be a finite number >= 0")
    if not (math.isfinite(max_leakage_fraction) and 0.0 <= max_leakage_fraction <= 1.0):
        raise SpeakerLeakageError("max-leakage-fraction must lie in [0, 1]")
    if calibration_status is None:
        calibration_status, calibration_summary = parse_calibration(calibration)
    by_key = {r["key"]: r for r in records}
    real = [r for r in records if r["role"] != "generated"]
    groups = _speaker_groups(real)
    centroids = {spk: centroid([r["unit"] for r in rs]) for spk, rs in groups.items()}

    items: list[dict] = []
    for rec in records:
        if rec["role"] != "generated":
            continue
        g = rec["unit"]
        prompt = by_key[rec["prompt_key"]]
        prompt_spk = rec["prompt_speaker"]
        sim_prompt_wav = float(np.dot(g, prompt["unit"]))
        sim_prompt_centroid = float(np.dot(g, centroids[prompt_spk])) if prompt_spk in centroids else None

        others = [r for r in groups.get(prompt_spk, []) if r["key"] != prompt["key"]]
        if others:
            other_sims = [float(np.dot(g, r["unit"])) for r in others]
            self_sims = [float(np.dot(prompt["unit"], r["unit"])) for r in others]
            prompt_other = {"n": len(others), "mean": _round(statistics.fmean(other_sims)),
                            "max": _round(max(other_sims))}
            prompt_self_other = {"n": len(self_sims), "mean": _round(statistics.fmean(self_sims)),
                                 "max": _round(max(self_sims))}
        else:
            prompt_other = None
            prompt_self_other = None

        donor_speakers = sorted(
            spk for spk, rs in groups.items()
            if spk != prompt_spk and any(r["pool"] == "donor" for r in rs))
        donor_best, donor_best_spk, donor_utt_max = None, None, None
        for spk in donor_speakers:
            c = float(np.dot(g, centroids[spk]))
            if donor_best is None or c > donor_best:
                donor_best, donor_best_spk = c, spk
            utt_max = max(float(np.dot(g, r["unit"])) for r in groups[spk] if r["pool"] == "donor")
            donor_utt_max = utt_max if donor_utt_max is None else max(donor_utt_max, utt_max)

        target_spk = rec["target_speaker"]
        sim_target = None
        if target_spk is not None and target_spk != prompt_spk and target_spk in centroids:
            sim_target = float(np.dot(g, centroids[target_spk]))

        if donor_best is None:
            gap = None
            verdict, reason = VERDICT_INCONCLUSIVE, "no_donor_reference_speakers"
        else:
            gap = sim_prompt_wav - donor_best
            if gap < -margin:
                verdict, reason = VERDICT_LEAKAGE, "donor_voice_closer_than_prompt_by_more_than_margin"
            elif gap > margin:
                verdict, reason = VERDICT_FAITHFUL, "prompt_closer_than_donor_voices_by_more_than_margin"
            else:
                verdict, reason = VERDICT_AMBIGUOUS, "gap_within_margin"
        items.append({
            "key": rec["key"], "item": rec["item"], "condition": rec["condition"],
            "prompt_speaker": prompt_spk, "target_speaker": target_spk,
            "prompt_key": rec["prompt_key"],
            "sim_prompt_wav": _round(sim_prompt_wav),
            "sim_prompt_centroid": _round(sim_prompt_centroid),
            "sim_prompt_other": prompt_other,
            "prompt_self_sim_other": prompt_self_other,
            "sim_donor_best_centroid": _round(donor_best),
            "donor_best_speaker": donor_best_spk,
            "sim_donor_utterance_max": _round(donor_utt_max),
            "sim_target_centroid": _round(sim_target),
            "gap": _round(gap),
            "gap_target": _round(sim_prompt_wav - sim_target) if sim_target is not None else None,
            "has_prompt_other_control": prompt_other is not None,
            "verdict": verdict, "verdict_reason": reason,
        })

    present_conditions = [c for c in CONDITIONS if any(i["condition"] == c for i in items)]
    common_items = _common_items(items, present_conditions)
    conditions: dict[str, Any] = {}
    for cond in present_conditions:
        citems = [i for i in items if i["condition"] == cond]
        decided = [i for i in citems if i["verdict"] != VERDICT_INCONCLUSIVE]
        counts = {v: sum(1 for i in citems if i["verdict"] == v)
                  for v in (VERDICT_FAITHFUL, VERDICT_LEAKAGE, VERDICT_AMBIGUOUS, VERDICT_INCONCLUSIVE)}
        gaps = [i["gap"] for i in decided if i["gap"] is not None]
        median_gap = statistics.median(gaps) if gaps else None
        leakage_frac = (counts[VERDICT_LEAKAGE] / len(decided)) if decided else None
        control_cov = (sum(1 for i in citems if i["has_prompt_other_control"]) / len(citems)) if citems else 0.0
        self_sims = [i["prompt_self_sim_other"]["mean"] for i in citems
                     if i["prompt_self_sim_other"] is not None]
        verdict, reasons = condition_verdict(
            decided_n=len(decided), median_gap=median_gap, margin=margin,
            leakage_fraction=leakage_frac, max_leakage_fraction=max_leakage_fraction,
            calibration_status=calibration_status, control_coverage=control_cov)
        common = [i for i in citems if i["item"] in common_items and i["gap"] is not None]
        conditions[cond] = {
            "n": len(citems), "decided_n": len(decided), "counts": counts,
            "leakage_fraction_decided": _round(leakage_frac),
            "sim_prompt_wav": _stats([i["sim_prompt_wav"] for i in citems]),
            "sim_donor_best_centroid": _stats(
                [i["sim_donor_best_centroid"] for i in citems if i["sim_donor_best_centroid"] is not None]),
            "gap": _stats(gaps),
            "gap_median": _round(median_gap),
            "prompt_other_control_coverage": _round(control_cov),
            "prompt_self_sim_other_mean": _stats(self_sims),
            "common_items_n": len(common_items),
            "common_item_gap_mean": _round(
                statistics.fmean([i["gap"] for i in common])) if common else None,
            "verdict": verdict, "reasons": reasons,
            "evidence_level": ("CALIBRATED_PAIR_CELL" if calibration_status == "supplied_pass"
                                else "DESCRIPTIVE_UNCALIBRATED"),
        }

    dimension = int(records[0]["unit"].shape[0]) if records else None
    identities = {r["embedder"] for r in records}
    identity = embedder_identity or (next(iter(identities)) if len(identities) == 1 else None)
    report: dict[str, Any] = {
        "schema": SCHEMA,
        "embedder": {"identity": identity, "source": embedder_source, "dimension": dimension},
        "margin": margin, "max_leakage_fraction": max_leakage_fraction,
        "calibration": calibration_summary, "calibration_status": calibration_status,
        "counts": {"rows": len(records),
                   "generated": sum(1 for r in records if r["role"] == "generated"),
                   "prompt_rows": sum(1 for r in records if r["role"] == "prompt"),
                   "reference_rows": sum(1 for r in records if r["role"] == "reference"),
                   "speakers": len(groups)},
        "conditions": conditions,
    }
    if include_items:
        report["items"] = items
    return report


def _common_items(items: Sequence[dict], present_conditions: Sequence[str]) -> set[str]:
    if len(present_conditions) < 2:
        return set()
    common: set[str] | None = None
    for cond in present_conditions:
        ids = {i["item"] for i in items if i["condition"] == cond}
        common = ids if common is None else (common & ids)
    return common or set()


def condition_verdict(decided_n: int, median_gap: float | None, margin: float,
                      leakage_fraction: float | None, max_leakage_fraction: float,
                      calibration_status: str, control_coverage: float) -> tuple[str, list[str]]:
    """Fail-closed per-condition rule (stated, not calibrated; see module docstring)."""
    reasons: list[str] = []
    if calibration_status == "supplied_fail":
        reasons.append("calibration_cell_failed_or_unparseable")
    if decided_n == 0:
        reasons.append("no_decidable_items")
    if control_coverage == 0.0:
        reasons.append("no_same_speaker_other_utterance_prompt_control")
    if reasons:
        return COND_INCONCLUSIVE, reasons
    if median_gap is None:
        return COND_INCONCLUSIVE, ["no_decidable_items"]
    if median_gap < -margin:
        return COND_LEAKAGE, ["median_gap_below_minus_margin"]
    if median_gap <= margin:
        return COND_MIXED, ["median_gap_within_margin"]
    if leakage_fraction is not None and leakage_fraction > max_leakage_fraction:
        return COND_MIXED, ["leakage_fraction_above_max_despite_positive_median_gap"]
    return COND_CLEAN, ["median_gap_above_margin_and_leakage_fraction_within_max"]


# --- embedder plumbing (lazy; core path never imports audio/model stacks) ---

RAWNET3_MODEL_TAG = "espnet/voxcelebs12_rawnet3@153240190990fb4120e0aceafaa3ef57773f830d"


def make_rawnet3_embedder(cache_dir: str | None = None,
                          model_tag: str = RAWNET3_MODEL_TAG) -> Callable[[str], np.ndarray]:
    """Documented default embedder: STIT direct_runner RawNet3 recipe (lazy imports).

    Loads mono audio with soundfile, resamples to 16 kHz by linear
    interpolation (deviation from direct_runner's scipy ``resample_poly``),
    and returns the VERSA RawNet3 embedding. Requires the VERSA/espnet
    environment of mynah-stit ``examples/runners/direct_runner.py``; on a
    machine without it this raises ImportError when called, never at import
    of this module. EXPERIMENTAL: not exercised without that environment.
    """
    import soundfile as sf  # lazy: optional stack
    from versa.utterance_metrics.speaker import speaker_model_setup  # lazy: optional stack

    model = speaker_model_setup(model_tag=model_tag, cache_dir=cache_dir, use_gpu=False)

    def _to_numpy(out: Any) -> np.ndarray:
        if hasattr(out, "detach") and hasattr(out, "cpu"):
            out = out.detach().cpu().numpy()
        return np.asarray(out, dtype=np.float64).reshape(-1)

    def embed(path: str) -> np.ndarray:
        x, sr = sf.read(str(path), dtype="float32", always_2d=True)
        mono = np.asarray(x, dtype=np.float64).mean(axis=1)
        if int(sr) != 16000:
            n_out = max(1, int(round(len(mono) * 16000 / float(sr))))
            mono = np.interp(np.linspace(0, len(mono) - 1, n_out), np.arange(len(mono)), mono)
        return _to_numpy(model(mono))

    embed.embedder_id = f"rawnet3:{model_tag}"  # type: ignore[attr-defined]
    embed.__name__ = "rawnet3_embed"
    return embed


def resolve_embedder(spec: str, rawnet3_cache_dir: str | None = None
                     ) -> tuple[Callable[[str], Any], str]:
    """Resolve ``builtin:rawnet3`` or ``module:function`` / ``module:Class`` specs."""
    if spec == "builtin:rawnet3":
        fn = make_rawnet3_embedder(cache_dir=rawnet3_cache_dir)
        return fn, getattr(fn, "embedder_id", spec)
    module_name, sep, attr = spec.partition(":")
    if not sep or not module_name or not attr:
        raise SpeakerLeakageError(
            f"embedder spec {spec!r}: expected 'builtin:rawnet3' or 'module:function'")
    module = importlib.import_module(module_name)
    obj = getattr(module, attr, None)
    if obj is None:
        raise SpeakerLeakageError(f"embedder spec {spec!r}: {module_name} has no attribute {attr!r}")
    if isinstance(obj, type):
        instance = obj()
        fn = getattr(instance, "embed", None)
        if not callable(fn):
            raise SpeakerLeakageError(f"embedder spec {spec!r}: class has no callable embed(path)")
        return fn, getattr(instance, "embedder_id", spec)
    if callable(getattr(obj, "embed", None)):
        return obj.embed, getattr(obj, "embedder_id", spec)
    if callable(obj):
        return obj, getattr(obj, "embedder_id", spec)
    raise SpeakerLeakageError(f"embedder spec {spec!r}: attribute is neither callable nor an embedder object")


def embed_manifest_rows(raw_rows: Sequence[Mapping[str, Any]],
                        embed_fn: Callable[[str], Any],
                        embedder_identity: str) -> list[dict]:
    """Fill ``embedding`` (and ``embedder``) per row via the embedder callable."""
    out: list[dict] = []
    dimension: int | None = None
    for idx, raw in enumerate(raw_rows):
        row = dict(raw)
        key = _clean_str(row.get("key")) or f"row{idx}"
        path = (_clean_str(row.get("path")) or _clean_str(row.get("audio"))
                or _clean_str(row.get("file")) or key)
        try:
            vec = embed_fn(path)
        except SpeakerLeakageError:
            raise
        except Exception as exc:  # embedder failure must name the row, never silently skip
            raise SpeakerLeakageError(f"embedder failed on row {key!r} path {path!r}: "
                                      f"{type(exc).__name__}: {exc}") from exc
        u = unit(vec, f"row {key!r} embedder output")  # validates; stored raw below
        if dimension is None:
            dimension = int(u.shape[0])
        elif int(u.shape[0]) != dimension:
            raise SpeakerLeakageError(
                f"embedder returned dimension {u.shape[0]} for row {key!r}, expected {dimension}")
        row["key"] = key
        row["embedding"] = [float(x) for x in np.asarray(vec, dtype=np.float64).reshape(-1)]
        row["embedder"] = embedder_identity
        out.append(row)
    return out


def overall_exit_code(report: Mapping[str, Any]) -> int:
    verdicts = [c.get("verdict") for c in report.get("conditions", {}).values()]
    if any(v in (COND_LEAKAGE, COND_MIXED) for v in verdicts):
        return 1
    if any(v == COND_INCONCLUSIVE for v in verdicts) or not verdicts:
        return 4
    return 0


def build_report(embeddings_path: str | None = None, manifest_path: str | None = None,
                 embedder_spec: str | None = None, rawnet3_cache_dir: str | None = None,
                 calibration_path: str | None = None, margin: float = DEFAULT_MARGIN,
                 max_leakage_fraction: float = DEFAULT_MAX_LEAKAGE_FRACTION,
                 calibration_min_auc: float = DEFAULT_CALIBRATION_MIN_AUC,
                 include_items: bool = True) -> dict:
    """End-to-end pure-ish builder shared by the CLI and the tests."""
    calibration: dict | None = None
    embedder_identity: str | None = None
    source = "precomputed"
    if embeddings_path and manifest_path:
        raise SpeakerLeakageError("give either --embeddings or --manifest, not both")
    if embeddings_path:
        raw_rows, meta = load_embeddings(embeddings_path)
        embedder_identity = _clean_str(meta.get("embedder"))
        calibration = meta.get("calibration")
    elif manifest_path:
        if not embedder_spec:
            raise SpeakerLeakageError("--manifest requires --embedder module:function|builtin:rawnet3")
        raw_rows = load_manifest(manifest_path)
        embed_fn, embedder_identity = resolve_embedder(embedder_spec, rawnet3_cache_dir)
        raw_rows = embed_manifest_rows(raw_rows, embed_fn, embedder_identity)
        source = f"embedder:{embedder_spec}"
    else:
        raise SpeakerLeakageError("give --embeddings FILE or --manifest FILE --embedder SPEC")
    if calibration_path:
        loaded = json.loads(Path(calibration_path).read_text(encoding="utf-8"))
        if not isinstance(loaded, Mapping):
            raise SpeakerLeakageError("calibration file must be a JSON object")
        calibration = dict(loaded)
    records = validate_rows(raw_rows, embedder_identity=embedder_identity)
    status, summary = parse_calibration(calibration, min_auc=calibration_min_auc)
    return analyze(records, margin=margin, max_leakage_fraction=max_leakage_fraction,
                   calibration_status=status, calibration_summary=summary,
                   embedder_identity=embedder_identity, embedder_source=source,
                   include_items=include_items)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Speaker-leakage check (F6): sim(gen,prompt) vs sim(gen,donor voices) per prompt condition.",
        epilog=("Exit codes: 0 all conditions NO_LEAKAGE_DETECTED; 1 LEAKAGE_SUSPECTED/MIXED; "
                "4 INCONCLUSIVE present; 2 validation error; 6 --out exists. "
                "See the module docstring for the input/output schemas."))
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--embeddings", type=Path, default=None,
                      help="precomputed embeddings .jsonl/.json/.npz (recommended, pure)")
    mode.add_argument("--manifest", type=Path, default=None,
                      help="embedder-mode rows .jsonl/.json with path/audio per row (needs --embedder)")
    ap.add_argument("--embedder", default=None,
                    help="module:function, module:Class, or builtin:rawnet3 (STIT direct_runner recipe)")
    ap.add_argument("--rawnet3-cache-dir", default=None,
                    help="espnet model-zoo cache dir for builtin:rawnet3")
    ap.add_argument("--calibration", type=Path, default=None,
                    help="STIT pair_cell JSON ({auc,same_pairs,different_pairs,...}); absent = DESCRIPTIVE_UNCALIBRATED")
    ap.add_argument("--calibration-min-auc", type=float, default=DEFAULT_CALIBRATION_MIN_AUC,
                    help="minimum pair-cell AUC for a supplied calibration to pass (default 0.90)")
    ap.add_argument("--margin", type=float, default=DEFAULT_MARGIN,
                    help="cosine margin on the prompt-vs-donor gap (default 0.05, uncalibrated placeholder)")
    ap.add_argument("--max-leakage-fraction", type=float, default=DEFAULT_MAX_LEAKAGE_FRACTION,
                    help="max leakage-suspected fraction of decided items for a clean condition (default 0.25)")
    ap.add_argument("--out", type=Path, default=None, help="report JSON path (refuses overwrite; default stdout)")
    ap.add_argument("--no-items", action="store_true", help="omit per-item records from the report")
    args = ap.parse_args(argv)
    if args.out is not None and args.out.exists():
        print(f"error: output already exists, refusing to overwrite: {args.out}", file=sys.stderr)
        return 6
    try:
        report = build_report(
            embeddings_path=str(args.embeddings) if args.embeddings else None,
            manifest_path=str(args.manifest) if args.manifest else None,
            embedder_spec=args.embedder, rawnet3_cache_dir=args.rawnet3_cache_dir,
            calibration_path=str(args.calibration) if args.calibration else None,
            margin=args.margin, max_leakage_fraction=args.max_leakage_fraction,
            calibration_min_auc=args.calibration_min_auc, include_items=not args.no_items)
    except (SpeakerLeakageError, OSError, ValueError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    text = json.dumps(report, sort_keys=True, indent=2, ensure_ascii=False) + "\n"
    if args.out is not None:
        tmp = args.out.with_suffix(args.out.suffix + ".tmp")
        tmp.write_text(text, encoding="utf-8")
        tmp.replace(args.out)
    else:
        sys.stdout.write(text)
    return overall_exit_code(report)


if __name__ == "__main__":
    raise SystemExit(main())
