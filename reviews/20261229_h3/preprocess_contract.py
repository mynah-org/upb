"""EOS-aware preprocessing contract validator (pure stdlib, fail-closed).

Permanent per-row contract for every future UPB acquisition pool build.
Background and rationale: reviews/20261229_h3/EOS_PREPROCESS_CONTRACT.md.

Core semantics (matching the shipped D1-clean C2 pool builder,
reviews/20261229_night/stage0/build_c2_pool.py):

- ``speech_end_s`` is an acoustic-evidence time (VAD / forced alignment /
  STIT speech_bounds), never an RMS-only estimate. A low-energy tail is not
  silence: quiet final phones are protected by checking the end against the
  forced-alignment final-phone end when alignment evidence exists.
- Terminal silence of the encoded target (``duration_s - speech_end_s``) is
  bounded by ``MAX_TERMINAL_SILENCE_S`` (0.25 s: the D1-clean invariant —
  rows were retrimmed iff trail > 0.25 s, to ``speech_end + 0.1 s``; see
  C2POOL_RECEIPT.md). Trimming, when applied, targets a recorded margin
  (recommended 0.2 s, the upstream target-end margin adopted in
  reviews/20261229_c3/LAN_PLAN.md step 5; legacy 0.1 s D1-clean cuts remain
  admissible under the 0.25 s bound).
- Nothing inside the speech span is ever trimmed: internal pauses are
  preserved verbatim and are reported, never capped by a pause budget.
- Frame rounding at 12.5 fps is explicit: ``end_frame = ceil(speech_end_s *
  12.5 - 1e-9)`` is the first latent frame lying entirely after the acoustic
  end (frame-start semantics, as in ``build_c2_pool.py`` ``acoustic_done``
  and ``upbn/progress_labels.py``). An end exactly on a frame boundary maps
  to that boundary index (no off-by-one). The terminal EOS slot of the
  trainer layout is index ``n_frames`` (one past the last encoded frame);
  ``end_frame <= n_frames`` is required so that slot exists after the end.
- Unaligned rows are kept with ``progress_mask=False``, never dropped and
  never silently defaulted (mask-not-drop, HELIUM_RECONCILIATION.md s5).
- Missing end evidence quarantines the row with a reason code; nothing is
  defaulted silently.
- Naming (Helium review 2026-12-29): the row field
  ``post_speech_start_frame`` carries the first post-acoustic-end frame
  (``eos_frame`` accepted as a deprecated alias on input); the trainer's
  terminal EOS *slot* is index ``n_frames`` and is never conflated with it.
- STIT ``speech_bounds`` is an energy *estimate* (its own docstring:
  "energy ESTIMATES, not voice activity detection"), so as sole end
  evidence it requires corroboration: an aligned final-phone end within
  tolerance, or an explicit ``quiet_final_verified=True``. Unaligned
  (masked) rows without alignment evidence must likewise carry
  ``quiet_final_verified=True`` or they quarantine as unverified ends —
  the most fragile rows get the strictest end rule, not the loosest.

The validator collects violations (or raises on request). A row is accepted
iff it has zero violations. Duration distribution guardrails are *reported*
in the pool receipt, never enforced as fixed durations: there is no
utterance-length prior in this contract.
"""
import math
import statistics
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Optional, Union

FPS = 12.5
FRAME_S = 1.0 / FPS  # 0.08 s
EPS = 1e-9

MAX_TERMINAL_SILENCE_S = 0.25
RECOMMENDED_TRIM_MARGIN_S = 0.2
ALIGN_END_TOLERANCE_S = 0.04  # half a latent frame
N_FRAMES_TOLERANCE = 1  # builder/collate +-1 frame tolerance (train.py)

ALLOWED_END_EVIDENCE = frozenset(
    {"vad", "forced_alignment", "vad+alignment", "stit_speech_bounds"}
)
FORBIDDEN_END_EVIDENCE = frozenset({"rms", "rms_only", "energy", "energy_only"})

ALIGNMENT_ALIGNED = "aligned"
ALIGNMENT_ABSENT_STATES = frozenset({"unaligned", "unmapped", "infeasible", "missing"})

RECEIPT_SCHEMA = "upb-eos-preprocess-receipt/1"


def end_frame_for(speech_end_s: float, fps: float = FPS) -> int:
    """First latent frame entirely after the acoustic end.

    ``ceil(speech_end_s * fps - 1e-9)``: an end exactly on a frame boundary
    (e.g. 2.0 s -> 25.0) maps to that boundary index, i.e. frame 25 covers
    [2.0, 2.08) and is the first purely post-speech frame.
    """
    return int(math.ceil(float(speech_end_s) * float(fps) - EPS))


def expected_n_frames(duration_s: float, fps: float = FPS) -> int:
    return int(math.ceil(float(duration_s) * float(fps) - EPS))


@dataclass(frozen=True)
class Violation:
    code: str
    row_id: str
    field: str
    detail: str

    def to_dict(self) -> dict:
        return {
            "code": self.code,
            "row_id": self.row_id,
            "field": self.field,
            "detail": self.detail,
        }


class PreprocessContractError(ValueError):
    """Raised by RowValidator.validate_or_raise; carries all violations."""

    def __init__(self, violations: list[Violation]):
        self.violations = list(violations)
        codes = ", ".join(sorted({v.code for v in self.violations}))
        super().__init__(
            f"EOS preprocessing contract violated ({codes}); "
            f"{len(self.violations)} violation(s)"
        )


@dataclass
class PreprocessRow:
    """Per-row schema mirroring pool fields plus contract provenance.

    Extra pool fields (audio, ipa, progress_remaining, ...) are ignored by
    the validator and preserved by callers. ``from_dict`` tolerates the
    aliases shipped pool builders already emit.
    """

    row_id: str = ""
    language: str = ""
    duration_s: Optional[float] = None
    original_duration_s: Optional[float] = None
    speech_start_s: Optional[float] = None
    speech_end_s: Optional[float] = None
    end_detector_id: Optional[str] = None
    end_detector_version: Optional[str] = None
    end_evidence: Optional[str] = None
    frontend_id: Optional[str] = None
    frontend_hash: Optional[str] = None
    trim_applied: Optional[bool] = None  # None = missing (fail closed)
    trim_margin_s: Optional[float] = None
    cut_s: Optional[float] = None
    internal_pauses_s: tuple = ()
    n_frames: Optional[int] = None
    end_frame: Optional[int] = None
    post_speech_start_frame: Optional[int] = None  # legacy alias: eos_frame
    progress_mask: Optional[bool] = None
    alignment_status: Optional[str] = None
    alignment_final_end_s: Optional[float] = None
    quiet_final_verified: Optional[bool] = None
    trim_start_sample: Optional[int] = None
    trim_end_sample: Optional[int] = None
    dropped_long_rescued: Optional[bool] = None
    tail_rms_dbfs: Optional[float] = None
    rms_end_s: Optional[float] = None

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "PreprocessRow":
        def pick(*names, default=None):
            for n in names:
                if n in d and d[n] is not None:
                    return d[n]
            return default

        def pick_present(*names, default=None):
            # First *present* key wins, even when its value is None: an
            # explicit speech_end_s=null must not fall back to a stale
            # speech_end_s_est alias (Neon review 2026-12-29).
            for n in names:
                if n in d:
                    return d[n]
            return default

        pauses_raw = d.get("internal_pauses_s")
        if pauses_raw is None:
            pauses = ()
        elif isinstance(pauses_raw, (list, tuple)):
            pauses = tuple(pauses_raw)  # raw values; validator checks finiteness
        else:
            pauses = (pauses_raw,)
        return cls(
            row_id=str(pick("row_id", "filename", "id", default="") or ""),
            language=str(pick("language", "lang", default="") or ""),
            duration_s=pick("duration_s", "duration"),
            original_duration_s=d.get("original_duration_s"),
            speech_start_s=d.get("speech_start_s"),
            speech_end_s=pick_present("speech_end_s", "speech_end_s_est", "speech_end"),
            end_detector_id=d.get("end_detector_id"),
            end_detector_version=d.get("end_detector_version"),
            end_evidence=d.get("end_evidence"),
            frontend_id=pick("frontend_id", "ipa_frontend_id"),
            frontend_hash=pick("frontend_hash", "frontend_sha256", "ipa_frontend_hash"),
            trim_applied=d.get("trim_applied"),  # raw; validator enforces exact bool
            trim_margin_s=d.get("trim_margin_s"),
            cut_s=d.get("cut_s"),
            internal_pauses_s=pauses,
            n_frames=d.get("n_frames"),
            end_frame=d.get("end_frame"),
            post_speech_start_frame=pick_present("post_speech_start_frame", "eos_frame"),
            progress_mask=d.get("progress_mask"),
            alignment_status=d.get("alignment_status"),
            alignment_final_end_s=d.get("alignment_final_end_s"),
            quiet_final_verified=d.get("quiet_final_verified"),
            trim_start_sample=d.get("trim_start_sample"),
            trim_end_sample=d.get("trim_end_sample"),
            dropped_long_rescued=d.get("dropped_long_rescued"),
            tail_rms_dbfs=d.get("tail_rms_dbfs"),
            rms_end_s=d.get("rms_end_s"),
        )

    @property
    def terminal_silence_s(self) -> Optional[float]:
        if self.duration_s is None or self.speech_end_s is None:
            return None
        return float(self.duration_s) - float(self.speech_end_s)


RowLike = Union[PreprocessRow, Mapping[str, Any]]


def _coerce(row: RowLike) -> PreprocessRow:
    if isinstance(row, PreprocessRow):
        return row
    if isinstance(row, Mapping):
        return PreprocessRow.from_dict(row)
    raise TypeError(f"row must be PreprocessRow or mapping, got {type(row).__name__}")


def _finite(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x))


def _nonempty_str(x: Any) -> bool:
    return isinstance(x, str) and bool(x.strip())


def _int_like(x: Any) -> Optional[int]:
    """Exact int value or None: rejects bools, non-integral floats, NaN,
    strings (no silent truncation/coercion — Neon review 2026-12-29)."""
    if isinstance(x, bool):
        return None
    if isinstance(x, int):
        return x
    if isinstance(x, float) and math.isfinite(x) and float(x).is_integer():
        return int(x)
    return None


def _norm_status(x: Any) -> str:
    return x.strip().lower() if isinstance(x, str) else ""


@dataclass(frozen=True)
class RowValidator:
    """Fail-closed per-row validator. Constants are injectable for tests,
    but the shipped defaults are the permanent contract values."""

    fps: float = FPS
    max_terminal_silence_s: float = MAX_TERMINAL_SILENCE_S
    align_end_tolerance_s: float = ALIGN_END_TOLERANCE_S
    n_frames_tolerance: int = N_FRAMES_TOLERANCE

    # -- public API -----------------------------------------------------
    def validate_row(self, row: RowLike) -> list[Violation]:
        r = _coerce(row)
        out: list[Violation] = []

        def add(code, fld, detail):
            out.append(Violation(code, r.row_id, fld, detail))

        self._check_provenance(r, add)
        end_ok = self._check_end_evidence(r, add)
        self._check_durations(r, add, end_ok)
        self._check_frames(r, add, end_ok)
        self._check_quiet_final(r, add, end_ok)
        self._check_internal_pauses(r, add, end_ok)
        self._check_mask(r, add)
        return out

    def validate_or_raise(self, row: RowLike) -> PreprocessRow:
        violations = self.validate_row(row)
        if violations:
            raise PreprocessContractError(violations)
        return _coerce(row)

    def is_accepted(self, row: RowLike) -> bool:
        return not self.validate_row(row)

    # -- provenance (fail closed, never defaulted) ----------------------
    def _check_provenance(self, r: PreprocessRow, add) -> None:
        if not _nonempty_str(r.row_id):
            add("MISSING_ROW_ID", "row_id", "row_id is required (never anonymous)")
        if not _nonempty_str(r.language):
            add("MISSING_LANGUAGE", "language", "language is required per row")
        if not _nonempty_str(r.frontend_id):
            add("MISSING_FRONTEND_ID", "frontend_id", "IPA frontend id is required per row")
        if not _nonempty_str(r.frontend_hash):
            add("MISSING_FRONTEND_HASH", "frontend_hash", "IPA frontend hash is required per row")
        if not _nonempty_str(r.end_detector_id):
            add("MISSING_DETECTOR_ID", "end_detector_id", "end detector id is required per row")
        if not _nonempty_str(r.end_detector_version):
            add(
                "MISSING_DETECTOR_VERSION",
                "end_detector_version",
                "end detector version is required per row",
            )
        # Trim state must be an explicit exact bool (no coercion of "false").
        if r.trim_applied is None:
            add("MISSING_TRIM_APPLIED", "trim_applied", "trim_applied must be explicit per row")
        elif not isinstance(r.trim_applied, bool):
            add(
                "INVALID_TRIM_APPLIED",
                "trim_applied",
                f"trim_applied must be a bool, got {r.trim_applied!r}",
            )
        # Trim margin validity is unconditional (not gated on durations):
        # present-but-invalid (NaN/inf/str/bool) quarantines the row.
        m = r.trim_margin_s
        if m is None:
            add(
                "MISSING_TRIM_MARGIN",
                "trim_margin_s",
                "trim margin must be explicit per row (0.0 = no trim applied)",
            )
        elif not _finite(m):
            add(
                "INVALID_TRIM_MARGIN",
                "trim_margin_s",
                f"trim margin must be a finite number, got {m!r}",
            )
        elif r.trim_applied is True and not (0.0 < float(m) <= self.max_terminal_silence_s + EPS):
            add(
                "TRIM_MARGIN_MISMATCH",
                "trim_margin_s",
                f"trim margin {float(m)}s must lie in (0, {self.max_terminal_silence_s}] when trimmed",
            )
        elif r.trim_applied is False and float(m) != 0.0:
            add(
                "TRIM_MARGIN_MISMATCH",
                "trim_margin_s",
                "trim_margin_s must be exactly 0.0 when trim_applied is False",
            )
        # A trim must record where it cut.
        if r.trim_applied is True and r.cut_s is None:
            add("MISSING_CUT_S", "cut_s", "trimmed rows must record cut_s")
        elif r.trim_applied is True and not _finite(r.cut_s):
            add(
                "CUT_S_OUT_OF_RANGE",
                "cut_s",
                f"cut_s must be a finite number, got {r.cut_s!r}",
            )
        elif r.trim_applied is False and r.cut_s is not None:
            add(
                "TRIM_MARGIN_MISMATCH",
                "cut_s",
                "cut_s recorded but trim_applied is False",
            )
        # Original duration, when recorded, must be sane and dominate.
        if r.original_duration_s is not None:
            if not _finite(r.original_duration_s) or float(r.original_duration_s) <= 0:
                add(
                    "INVALID_ORIGINAL_DURATION",
                    "original_duration_s",
                    f"original_duration_s must be positive finite, got {r.original_duration_s!r}",
                )
            elif _finite(r.duration_s) and float(r.original_duration_s) < float(r.duration_s) - EPS:
                add(
                    "INVALID_ORIGINAL_DURATION",
                    "original_duration_s",
                    "original_duration_s predates the encoded duration (trim cannot lengthen audio)",
                )
        if r.quiet_final_verified is not None and not isinstance(r.quiet_final_verified, bool):
            add(
                "INVALID_QUIET_FINAL_VERIFIED",
                "quiet_final_verified",
                f"quiet_final_verified must be a bool, got {r.quiet_final_verified!r}",
            )
        if r.dropped_long_rescued is not None and not isinstance(r.dropped_long_rescued, bool):
            add(
                "INVALID_DROPPED_LONG_RESCUED",
                "dropped_long_rescued",
                f"dropped_long_rescued must be a bool, got {r.dropped_long_rescued!r}",
            )
        # Sample-level trim provenance (lossless slicing instead of wav
        # rewrites): validated when present; required by LAN pool builds.
        ts, te = _int_like(r.trim_start_sample), _int_like(r.trim_end_sample)
        if (r.trim_start_sample is not None and ts is None) or (r.trim_end_sample is not None and te is None):
            add(
                "INVALID_TRIM_SAMPLES",
                "trim_start_sample",
                "trim sample offsets must be exact integers when present",
            )
        elif ts is not None and te is not None and (ts < 0 or te < ts):
            add(
                "INVALID_TRIM_SAMPLES",
                "trim_end_sample",
                f"trim samples must satisfy 0 <= start <= end, got {ts}..{te}",
            )

    def _check_end_evidence(self, r: PreprocessRow, add) -> bool:
        """Returns True when speech_end_s is usable for dependent checks.
        Evidence-kind codes are emitted even when the end value itself is
        missing, so counts_by_code never silently under-reports a row."""
        end_ok = r.speech_end_s is not None and _finite(r.speech_end_s)
        if not end_ok:
            add(
                "MISSING_SPEECH_END",
                "speech_end_s",
                "no acoustic end evidence; row quarantined, never defaulted",
            )
        ev_raw = r.end_evidence
        if ev_raw is None or (isinstance(ev_raw, str) and not ev_raw.strip()):
            add("MISSING_END_EVIDENCE", "end_evidence", "end evidence kind is required")
        elif not isinstance(ev_raw, str):
            add(
                "UNKNOWN_END_EVIDENCE",
                "end_evidence",
                f"end evidence must be a string, got {ev_raw!r}",
            )
        else:
            ev = ev_raw.strip().lower()
            if ev in FORBIDDEN_END_EVIDENCE:
                add(
                    "RMS_ONLY_DETECTOR",
                    "end_evidence",
                    f"end evidence {ev!r} is RMS/energy-only; VAD or alignment "
                    "evidence is required (low-energy tail is not silence)",
                )
            elif ev not in ALLOWED_END_EVIDENCE:
                add(
                    "UNKNOWN_END_EVIDENCE",
                    "end_evidence",
                    f"end evidence {ev!r} not in allowed set {sorted(ALLOWED_END_EVIDENCE)}",
                )
            elif ev in ("forced_alignment", "vad+alignment") and _norm_status(r.alignment_status) != ALIGNMENT_ALIGNED:
                add(
                    "EVIDENCE_ALIGNMENT_CONTRADICTION",
                    "end_evidence",
                    f"end evidence {ev!r} claims alignment but alignment_status="
                    f"{r.alignment_status!r}; unaligned rows must cite vad/stit_speech_bounds",
                )
            elif ev == "stit_speech_bounds":
                # speech_bounds is an energy estimate (stit.speech_bounds/0
                # docstring), not VAD: as sole evidence it needs alignment
                # corroboration or an explicit quiet-final verification.
                corroborated = (
                    _norm_status(r.alignment_status) == ALIGNMENT_ALIGNED
                    and _finite(r.alignment_final_end_s)
                ) or r.quiet_final_verified is True
                if not corroborated:
                    add(
                        "STIT_ONLY_UNCORROBORATED",
                        "end_evidence",
                        "stit_speech_bounds is an energy estimate, not VAD; "
                        "require aligned final-phone corroboration or "
                        "quiet_final_verified=True",
                    )
        return end_ok

    def _check_durations(self, r: PreprocessRow, add, end_ok: bool) -> None:
        if r.duration_s is None or not _finite(r.duration_s) or float(r.duration_s) <= 0:
            add("INVALID_DURATION", "duration_s", "encoded duration must be a positive finite number")
            return
        dur = float(r.duration_s)
        if r.speech_start_s is not None and not _finite(r.speech_start_s):
            add(
                "INVALID_SPEECH_START",
                "speech_start_s",
                f"speech_start_s must be finite when present, got {r.speech_start_s!r}",
            )
        start = float(r.speech_start_s) if _finite(r.speech_start_s) else 0.0
        if start < 0:
            add("SPEECH_END_OUT_OF_RANGE", "speech_start_s", "speech_start_s must be >= 0")
            start = 0.0
        if not end_ok:
            return
        end = float(r.speech_end_s)  # type: ignore[arg-type]
        # Cut placement is judged independently of the end-range verdict
        # (a cut inside speech must not be masked by end > duration).
        if r.cut_s is not None and _finite(r.cut_s):
            if float(r.cut_s) < end - EPS:
                add(
                    "TRIM_INSIDE_SPEECH",
                    "cut_s",
                    f"trim cut {r.cut_s} lies inside the speech span ending at {end}",
                )
            elif float(r.cut_s) > dur + EPS:
                add(
                    "CUT_S_OUT_OF_RANGE",
                    "cut_s",
                    f"trim cut {r.cut_s}s lies after the encoded duration {dur}s",
                )
        if end <= start or end > dur + EPS:
            add(
                "SPEECH_END_OUT_OF_RANGE",
                "speech_end_s",
                f"speech_end_s={end} must satisfy start < end <= duration_s={dur}",
            )
            return
        terminal = dur - end
        if terminal > self.max_terminal_silence_s + EPS:
            add(
                "TERMINAL_SILENCE_OVER_BOUND",
                "duration_s",
                f"terminal silence {terminal:.4f}s exceeds bound "
                f"{self.max_terminal_silence_s}s (D1-clean invariant)",
            )
        if r.trim_applied is True:
            m = r.trim_margin_s
            if m is not None and _finite(m):
                mf = float(m)
                frame_s = 1.0 / self.fps
                if abs(terminal - mf) > frame_s + EPS:
                    add(
                        "TRIM_MARGIN_MISMATCH",
                        "trim_margin_s",
                        f"terminal silence {terminal:.4f}s differs from recorded "
                        f"margin {mf}s by more than one frame ({frame_s}s)",
                    )

    def _check_frames(self, r: PreprocessRow, add, end_ok: bool) -> None:
        dur_ok = _finite(r.duration_s) and float(r.duration_s) > 0  # type: ignore[arg-type]
        nf = _int_like(r.n_frames) if r.n_frames is not None else None
        if r.n_frames is not None and nf is None:
            add(
                "INVALID_N_FRAMES",
                "n_frames",
                f"n_frames must be an exact integer, got {r.n_frames!r}",
            )
        elif nf is not None and nf < 1:
            add("INVALID_N_FRAMES", "n_frames", f"n_frames must be >= 1, got {nf}")
            nf = None
        if dur_ok and end_ok:
            want = expected_n_frames(float(r.duration_s), self.fps)  # type: ignore[arg-type]
            if r.n_frames is None:
                add("MISSING_N_FRAMES", "n_frames", "encoded rows must record n_frames")
            elif nf is not None and abs(nf - want) > self.n_frames_tolerance:
                add(
                    "N_FRAMES_MISMATCH",
                    "n_frames",
                    f"n_frames={nf} vs expected {want} "
                    f"(ceil(duration*fps), tolerance +-{self.n_frames_tolerance})",
                )
        if not end_ok:
            return
        want_end = end_frame_for(float(r.speech_end_s), self.fps)  # type: ignore[arg-type]
        for fld, val in (("end_frame", r.end_frame), ("post_speech_start_frame", r.post_speech_start_frame)):
            if val is None:
                continue
            iv = _int_like(val)
            if iv is None:
                add(
                    "INVALID_FRAME_INDEX",
                    fld,
                    f"{fld} must be an exact integer, got {val!r}",
                )
            elif iv != want_end:
                add(
                    "END_FRAME_MISMATCH",
                    fld,
                    f"{fld}={iv} vs expected first post-speech frame {want_end} "
                    f"= ceil(speech_end_s*fps - 1e-9) at {self.fps} fps",
                )
        if nf is not None and want_end > nf:
            add(
                "END_FRAME_MISMATCH",
                "end_frame",
                f"end_frame {want_end} lies after n_frames={nf}; "
                "the terminal EOS slot (index n_frames) must follow the acoustic end",
            )

    def _check_quiet_final(self, r: PreprocessRow, add, end_ok: bool) -> None:
        # Low-energy tail is not silence: when forced-alignment evidence
        # places the final phone after the (possibly energy/VAD) end, the
        # end is at risk of clipping a quiet final phone. RMS diagnostics
        # in the row never override alignment evidence. An aligned row
        # MUST carry its alignment final-phone end (fail closed, never a
        # silent bypass of R4).
        if not end_ok:
            return
        af = r.alignment_final_end_s
        if af is None:
            status = _norm_status(r.alignment_status)
            if status == ALIGNMENT_ALIGNED:
                add(
                    "MISSING_ALIGNMENT_END",
                    "alignment_final_end_s",
                    "aligned rows must record the final-phone end",
                )
            elif status in ALIGNMENT_ABSENT_STATES and r.quiet_final_verified is not True:
                # Masked rows are exactly the fragile ones (unmapped
                # emphatics/clicks/nasals): without alignment evidence the
                # quiet-final safety must be attested explicitly.
                add(
                    "QUIET_FINAL_UNVERIFIED",
                    "quiet_final_verified",
                    "unaligned rows must carry quiet_final_verified=True "
                    "(no alignment evidence bounds the final phone)",
                )
            return
        if not _finite(af):
            add(
                "INVALID_ALIGNMENT_END",
                "alignment_final_end_s",
                f"alignment_final_end_s must be finite when present, got {af!r}",
            )
            return
        end = float(r.speech_end_s)  # type: ignore[arg-type]
        align_end = float(af)
        if align_end > end + self.align_end_tolerance_s:
            add(
                "QUIET_FINAL_AT_RISK",
                "speech_end_s",
                f"alignment final-phone end {align_end}s lies "
                f"{align_end - end:.4f}s after speech_end_s={end}s "
                f"(tolerance {self.align_end_tolerance_s}s); the detector "
                "end may clip a low-energy final phone",
            )

    def _check_internal_pauses(self, r: PreprocessRow, add, end_ok: bool) -> None:
        # Internal pauses are preserved and reported, never capped: only
        # structural validity is checked (positive durations within span).
        pauses = list(r.internal_pauses_s or ())
        if any(not _finite(p) or float(p) <= 0 for p in pauses):
            add(
                "INTERNAL_PAUSE_INVALID",
                "internal_pauses_s",
                "internal pause durations must be positive finite numbers",
            )
            return
        if not end_ok or not pauses:
            return
        start = float(r.speech_start_s) if _finite(r.speech_start_s) else 0.0
        span = float(r.speech_end_s) - start  # type: ignore[arg-type]
        if sum(float(p) for p in pauses) > span + EPS:
            add(
                "INTERNAL_PAUSE_INVALID",
                "internal_pauses_s",
                f"internal pauses total {sum(float(p) for p in pauses):.4f}s "
                f"exceeds speech span {span:.4f}s",
            )

    def _check_mask(self, r: PreprocessRow, add) -> None:
        # Mask-not-drop: unaligned rows stay in the pool with mask False.
        # Both fields must be explicit and well-typed (fail closed): a
        # missing/unknown alignment status never silently accepts a mask.
        pm = r.progress_mask
        if pm is None:
            add(
                "MISSING_PROGRESS_MASK",
                "progress_mask",
                "progress_mask must be explicit (True=aligned, False=masked-not-dropped)",
            )
        elif not isinstance(pm, bool):
            add(
                "INVALID_PROGRESS_MASK",
                "progress_mask",
                f"progress_mask must be a bool, got {pm!r}",
            )
        st_raw = r.alignment_status
        if st_raw is None or (isinstance(st_raw, str) and not st_raw.strip()):
            add(
                "MISSING_ALIGNMENT_STATUS",
                "alignment_status",
                "alignment_status must be explicit per row",
            )
            return
        if not isinstance(st_raw, str):
            add(
                "INVALID_ALIGNMENT_STATUS",
                "alignment_status",
                f"alignment_status must be a string, got {st_raw!r}",
            )
            return
        status = _norm_status(st_raw)
        if status != ALIGNMENT_ALIGNED and status not in ALIGNMENT_ABSENT_STATES:
            add(
                "MASK_INCONSISTENT",
                "alignment_status",
                f"unknown alignment_status {status!r}",
            )
            return
        if isinstance(pm, bool):
            if status == ALIGNMENT_ALIGNED and pm is not True:
                add(
                    "MASK_INCONSISTENT",
                    "progress_mask",
                    "aligned row must carry progress_mask=True",
                )
            elif status in ALIGNMENT_ABSENT_STATES and pm is not False:
                add(
                    "MASK_INCONSISTENT",
                    "progress_mask",
                    f"alignment_status={status!r} row must be masked "
                    "(progress_mask=False), not dropped and not supervised",
                )


DEFAULT_VALIDATOR = RowValidator()


def validate_row(row: RowLike, validator: Optional[RowValidator] = None) -> list[Violation]:
    return (validator or DEFAULT_VALIDATOR).validate_row(row)


def _percentile(values: list[float], q: float) -> Optional[float]:
    if not values:
        return None
    s = sorted(values)
    if len(s) == 1:
        return s[0]
    pos = q * (len(s) - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(s) - 1)
    frac = pos - lo
    return s[lo] * (1.0 - frac) + s[hi] * frac


def _guardrails(rows: list[PreprocessRow]) -> dict:
    """Duration distribution guardrails: REPORTED, never enforced.

    No utterance-length prior is imposed here; extreme durations or long
    internal pauses are visible in the receipt and are not violations.
    """
    durs = [float(r.duration_s) for r in rows if _finite(r.duration_s)]
    terms = [
        float(r.duration_s) - float(r.speech_end_s)
        for r in rows
        if _finite(r.duration_s) and _finite(r.speech_end_s)
    ]
    pauses = [float(p) for r in rows for p in (r.internal_pauses_s or ()) if _finite(p)]

    def block(vals: list[float]) -> dict:
        return {
            "n": len(vals),
            "min_s": min(vals) if vals else None,
            "median_s": statistics.median(vals) if vals else None,
            "p90_s": _percentile(vals, 0.9),
            "max_s": max(vals) if vals else None,
        }

    return {
        "duration_s": block(durs),
        "terminal_silence_s": block(terms),
        "internal_pause_s": block(pauses),
    }


def validate_pool(
    rows: Iterable[RowLike], validator: Optional[RowValidator] = None
) -> dict:
    """Validate a pool; return the receipt dict for the pool build record.

    Quarantined rows are listed with their violation codes. Masked rows
    (``progress_mask=False``) with no violations are accepted and counted
    separately — masked, not dropped. ``n_progress_masked`` counts accepted
    rows only (top-level and per-language use the same population), and
    duration guardrails are computed over accepted rows only, so a
    quarantined row can never pollute the admitted pool's distribution.
    """
    v = validator or DEFAULT_VALIDATOR
    coerced = [_coerce(r) for r in rows]
    per_row: list[list[Violation]] = [v.validate_row(r) for r in coerced]

    counts: Counter = Counter()
    per_lang_counts: dict[str, Counter] = defaultdict(Counter)
    per_lang_n: Counter = Counter()
    per_lang_accepted: Counter = Counter()
    quarantined: list[dict] = []

    for r, violations in zip(coerced, per_row):
        lang = r.language or "<missing>"
        per_lang_n[lang] += 1
        codes = sorted({x.code for x in violations})
        for c in codes:
            counts[c] += 1
            per_lang_counts[lang][c] += 1
        if violations:
            quarantined.append(
                {
                    "row_id": r.row_id,
                    "language": lang,
                    "codes": codes,
                    "violations": [x.to_dict() for x in violations],
                }
            )
        else:
            per_lang_accepted[lang] += 1

    accepted_rows = [r for r, vs in zip(coerced, per_row) if not vs]
    accepted_by_lang: dict[str, list[PreprocessRow]] = defaultdict(list)
    for r in accepted_rows:
        accepted_by_lang[r.language or "<missing>"].append(r)
    per_language = {}
    for lang in sorted(per_lang_n):
        lang_accepted = accepted_by_lang.get(lang, [])
        per_language[lang] = {
            "n_rows": per_lang_n[lang],
            "n_accepted": per_lang_accepted[lang],
            "n_quarantined": per_lang_n[lang] - per_lang_accepted[lang],
            "n_progress_masked": sum(1 for r in lang_accepted if r.progress_mask is False),
            "counts_by_code": dict(sorted(per_lang_counts[lang].items())),
            "duration_guardrails": _guardrails(lang_accepted),
        }

    return {
        "schema": RECEIPT_SCHEMA,
        "constants": {
            "fps": v.fps,
            "frame_s": 1.0 / v.fps,
            "max_terminal_silence_s": v.max_terminal_silence_s,
            "recommended_trim_margin_s": RECOMMENDED_TRIM_MARGIN_S,
            "align_end_tolerance_s": v.align_end_tolerance_s,
            "n_frames_tolerance": v.n_frames_tolerance,
            "encode_rounding_policy": "ceil",
            "end_frame_rule": "ceil(speech_end_s * fps - 1e-9); terminal EOS slot index = n_frames",
            "allowed_end_evidence": sorted(ALLOWED_END_EVIDENCE),
        },
        "n_rows": len(coerced),
        "n_accepted": len(accepted_rows),
        "n_quarantined": len(quarantined),
        "n_progress_masked": sum(1 for r in accepted_rows if r.progress_mask is False),
        "n_dropped_long_rescued": sum(1 for r in accepted_rows if r.dropped_long_rescued is True),
        "counts_by_code": dict(sorted(counts.items())),
        "per_language": per_language,
        "duration_guardrails": _guardrails(accepted_rows),
        "quarantined_rows": quarantined,
    }
