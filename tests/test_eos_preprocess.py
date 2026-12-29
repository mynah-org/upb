"""Pure tests for the EOS-aware preprocessing contract validator.

Module under test: reviews/20261229_h3/preprocess_contract.py (stdlib only).

NEGATIVE CONTROL / MUTANT (deliberate): ``_NoEvidenceGateValidator`` below
is a true mutation of the shipped validator — a subclass with the
evidence gate deleted (the RMS-only pipeline fault). It ACCEPTS an
rms_only-evidence row that the real contract quarantines with
RMS_ONLY_DETECTOR, so ``test_negative_control_rms_only_mutant`` FAILS if
the evidence gate is removed from RowValidator and passes against the
intact contract. Do not "fix" these tests by weakening the contract;
fix the mutant.
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "reviews" / "20261229_h3"))

import preprocess_contract as pc  # noqa: E402


def base_row(**over):
    """A valid D1-clean-shaped row: terminal silence == recorded margin."""
    row = dict(
        row_id="ok1.wav",
        language="it",
        duration_s=3.2,
        speech_start_s=0.1,
        speech_end_s=3.0,
        end_detector_id="stit_speech_bounds",
        end_detector_version="afe2ca24",
        end_evidence="vad+alignment",
        frontend_id="mit-ipa-frontend-v1",
        frontend_hash="deadbeefcafe",
        trim_applied=True,
        trim_margin_s=0.2,
        internal_pauses_s=[0.6],
        n_frames=40,  # ceil(3.2 * 12.5)
        end_frame=38,  # ceil(3.0 * 12.5 - eps)
        post_speech_start_frame=38,
        progress_mask=True,
        alignment_status="aligned",
        alignment_final_end_s=3.0,
    )
    row.update(over)
    if row.get("trim_applied") is True and "cut_s" not in over:
        row["cut_s"] = row["duration_s"]  # retained file ends at the cut
    return row


def codes(row):
    return {v.code for v in pc.validate_row(row)}


def test_valid_row_passes():
    assert pc.validate_row(base_row()) == []
    assert pc.DEFAULT_VALIDATOR.is_accepted(base_row())


def test_trailing_silence_over_bound_caught():
    # 1.0 s of terminal silence: violates the 0.25 s D1-clean bound.
    row = base_row(
        duration_s=4.0,
        n_frames=50,
        trim_applied=False,
        trim_margin_s=0.0,
    )
    assert "TERMINAL_SILENCE_OVER_BOUND" in codes(row)


def test_internal_pause_preserved_not_flagged():
    # A 1.5 s internal pause inside the speech span is content, not a tail:
    # preserved verbatim, never capped by a pause budget or duration prior.
    row = base_row(
        duration_s=6.2,
        speech_end_s=6.0,
        internal_pauses_s=[1.5, 0.8],
        n_frames=78,  # ceil(6.2 * 12.5) = ceil(77.5)
        end_frame=75,  # ceil(6.0 * 12.5) = 75 exactly
        post_speech_start_frame=75,
        alignment_final_end_s=6.0,
    )
    assert pc.validate_row(row) == []
    receipt = pc.validate_pool([row])
    guard = receipt["duration_guardrails"]["internal_pause_s"]
    assert guard["max_s"] == 1.5  # reported, not enforced


def test_quiet_final_low_energy_tail_with_alignment_evidence_passes():
    # RMS says the tail is quiet (energy end 2.55 s, tail -58 dBFS), but the
    # forced alignment places the final phone at 3.0 s. The end follows the
    # alignment evidence, so the quiet final phone is protected: passes.
    row = base_row(
        tail_rms_dbfs=-58.0,
        rms_end_s=2.55,
        alignment_final_end_s=3.0,
    )
    assert pc.validate_row(row) == []


def test_missing_end_evidence_quarantined():
    row = base_row(speech_end_s=None, end_evidence=None, alignment_final_end_s=None)
    got = codes(row)
    assert "MISSING_SPEECH_END" in got
    with pytest.raises(pc.PreprocessContractError):
        pc.DEFAULT_VALIDATOR.validate_or_raise(row)
    receipt = pc.validate_pool([row])
    assert receipt["n_accepted"] == 0
    assert receipt["n_quarantined"] == 1
    assert receipt["quarantined_rows"][0]["row_id"] == "ok1.wav"


def test_rounding_end_exactly_on_frame_boundary():
    # 2.0 s at 12.5 fps = frame 25.0 exactly: end_frame must be 25 (ceil),
    # not 26 (floor+1). Frame 25 covers [2.0, 2.08): first post-speech frame.
    assert pc.end_frame_for(2.0) == 25
    assert pc.end_frame_for(2.08) == 26
    assert pc.end_frame_for(0.08) == 1
    # Just either side of the boundary rounds to different frames.
    assert pc.end_frame_for(1.999) == 25
    assert pc.end_frame_for(2.001) == 26

    common = dict(
        duration_s=2.2,
        speech_start_s=0.0,
        speech_end_s=2.0,
        trim_margin_s=0.2,
        n_frames=28,  # ceil(2.2 * 12.5) = ceil(27.5)
        internal_pauses_s=[],
        alignment_final_end_s=2.0,
    )
    assert pc.validate_row(base_row(end_frame=25, post_speech_start_frame=25, **common)) == []
    bad = codes(base_row(end_frame=26, post_speech_start_frame=26, **common))
    assert "END_FRAME_MISMATCH" in bad


def test_masked_not_dropped_row_accepted_with_mask_false():
    # Unaligned row: kept in the pool, progress supervision masked off.
    # End evidence (VAD) is independent of the missing alignment.
    row = base_row(
        row_id="ar_unaligned.wav",
        language="ar",
        alignment_status="unaligned",
        progress_mask=False,
        alignment_final_end_s=None,
        quiet_final_verified=True,
        end_evidence="vad",
    )
    assert pc.validate_row(row) == []
    receipt = pc.validate_pool([row])
    assert receipt["n_accepted"] == 1
    assert receipt["n_progress_masked"] == 1
    # But claiming supervision without alignment is inconsistent.
    assert "MASK_INCONSISTENT" in codes({**row, "progress_mask": True})
    # And the mask must be explicit, never defaulted.
    assert "MISSING_PROGRESS_MASK" in codes({**row, "progress_mask": None})


def test_missing_provenance_caught():
    row = base_row(frontend_hash=None, end_detector_version="", frontend_id=None)
    got = codes(row)
    assert "MISSING_FRONTEND_HASH" in got
    assert "MISSING_DETECTOR_VERSION" in got
    assert "MISSING_FRONTEND_ID" in got
    # Margin must be explicit per row (0.0 encodes "no trim").
    assert "MISSING_TRIM_MARGIN" in codes(base_row(trim_margin_s=None))


def test_trim_inside_speech_caught():
    row = base_row(cut_s=2.5)  # cut before the 3.0 s acoustic end
    assert "TRIM_INSIDE_SPEECH" in codes(row)
    # Trimmed rows must actually land on their recorded margin (+- 1 frame).
    row = base_row(duration_s=3.9, n_frames=49)  # terminal 0.9 vs margin 0.2
    got = codes(row)
    assert "TERMINAL_SILENCE_OVER_BOUND" in got
    assert "TRIM_MARGIN_MISMATCH" in got


def test_long_duration_reported_not_enforced():
    # No utterance-length prior: a 40 s row with a clean end passes; the
    # receipt reports the distribution instead of rejecting the row.
    row = base_row(
        duration_s=40.2,
        speech_end_s=40.0,
        internal_pauses_s=[3.0],
        n_frames=503,  # ceil(40.2 * 12.5) = ceil(502.5)
        end_frame=500,
        post_speech_start_frame=500,
        alignment_final_end_s=40.0,
    )
    assert pc.validate_row(row) == []
    receipt = pc.validate_pool([row])
    assert receipt["duration_guardrails"]["duration_s"]["max_s"] == 40.2


def test_pool_receipt_counts_and_per_language():
    rows = [
        base_row(),
        base_row(row_id="ar1.wav", language="ar", alignment_status="unmapped",
                 progress_mask=False, alignment_final_end_s=None,
                 quiet_final_verified=True, end_evidence="stit_speech_bounds"),
        base_row(row_id="bad.wav", duration_s=4.5, n_frames=57,
                 trim_applied=False, trim_margin_s=0.0),
    ]
    receipt = pc.validate_pool(rows)
    assert receipt["schema"] == pc.RECEIPT_SCHEMA
    assert receipt["n_rows"] == 3
    assert receipt["n_accepted"] == 2
    assert receipt["n_quarantined"] == 1
    assert receipt["counts_by_code"] == {"TERMINAL_SILENCE_OVER_BOUND": 1}
    assert receipt["per_language"]["it"]["n_rows"] == 2
    assert receipt["per_language"]["it"]["counts_by_code"] == {
        "TERMINAL_SILENCE_OVER_BOUND": 1
    }
    assert receipt["per_language"]["ar"]["n_progress_masked"] == 1
    assert receipt["constants"]["max_terminal_silence_s"] == 0.25


class _NoEvidenceGateValidator(pc.RowValidator):
    """DELIBERATELY BROKEN MUTANT — negative control only, never ship.

    Deletes the end-evidence gate (the RMS-only pipeline fault): any
    finite speech_end_s is usable regardless of evidence kind.
    """

    def _check_end_evidence(self, r, add):
        import math as _math
        return r.speech_end_s is not None and isinstance(
            r.speech_end_s, (int, float)) and _math.isfinite(float(r.speech_end_s))


def test_negative_control_rms_only_mutant():
    # Quiet final phone: alignment end 3.0 s, energy (RMS) end 2.55 s.
    # The mutant row follows the RMS end and trims to rms_end + 0.2 s.
    mutant_row = base_row(
        duration_s=2.75,
        speech_end_s=2.55,
        end_evidence="rms_only",
        trim_margin_s=0.2,
        n_frames=35,  # ceil(2.75 * 12.5) = ceil(34.375)
        end_frame=32,  # ceil(2.55 * 12.5 - eps) = ceil(31.875)
        post_speech_start_frame=32,
        alignment_final_end_s=3.0,
        rms_end_s=2.55,
        tail_rms_dbfs=-58.0,
    )
    # The real contract rejects it on two independent grounds ...
    got = codes(mutant_row)
    assert "RMS_ONLY_DETECTOR" in got
    assert "QUIET_FINAL_AT_RISK" in got
    # ... and deleting the evidence gate (the mutant) is exactly what
    # would let an RMS-evidence row through on that ground: with the
    # gate gone, only the alignment cross-check remains to catch it.
    mutant = _NoEvidenceGateValidator()
    rms_only_unaligned = base_row(
        alignment_status="unaligned", progress_mask=False,
        alignment_final_end_s=None, quiet_final_verified=True,
        end_evidence="rms_only",
    )
    assert mutant.is_accepted(rms_only_unaligned)
    assert not pc.DEFAULT_VALIDATOR.is_accepted(rms_only_unaligned)
    # The same audio with alignment-derived end passes (protected tail):
    fixed = {**mutant_row, "speech_end_s": 3.0, "end_evidence": "vad+alignment",
             "duration_s": 3.2, "cut_s": 3.2, "n_frames": 40, "end_frame": 38, "post_speech_start_frame": 38}
    assert pc.validate_row(fixed) == []


# --- Neon review gap tests (2026-12-29): fail-open bypasses must stay closed ---

def test_mask_requires_explicit_status_and_bool():
    assert "MISSING_ALIGNMENT_STATUS" in codes(base_row(alignment_status=None))
    assert "MISSING_ALIGNMENT_STATUS" in codes(base_row(alignment_status=""))
    assert "INVALID_ALIGNMENT_STATUS" in codes(base_row(alignment_status=123))
    assert "INVALID_PROGRESS_MASK" in codes(base_row(progress_mask="yes"))
    assert "INVALID_PROGRESS_MASK" in codes(base_row(progress_mask=1))
    # aligned but masked off is inconsistent
    assert "MASK_INCONSISTENT" in codes(base_row(progress_mask=False))
    assert "MASK_INCONSISTENT" in codes(base_row(alignment_status="bogus"))


def test_trim_state_strict_bool_and_margin():
    assert "INVALID_TRIM_APPLIED" in codes(base_row(trim_applied="false"))
    assert "MISSING_TRIM_APPLIED" in codes(base_row(trim_applied=None))
    assert "INVALID_TRIM_MARGIN" in codes(base_row(trim_margin_s=float("nan")))
    assert "INVALID_TRIM_MARGIN" in codes(base_row(trim_margin_s="0.2"))
    assert "TRIM_MARGIN_MISMATCH" in codes(base_row(trim_margin_s=0.3))   # over bound
    assert "TRIM_MARGIN_MISMATCH" in codes(base_row(trim_margin_s=0.0))   # trimmed needs >0
    assert "TRIM_MARGIN_MISMATCH" in codes(base_row(trim_applied=False, trim_margin_s=0.2, cut_s=None))
    assert "MISSING_CUT_S" in codes(base_row(cut_s=None))
    assert "CUT_S_OUT_OF_RANGE" in codes(base_row(cut_s=99.0))


def test_trim_inside_speech_not_masked_by_end_range():
    # cut inside speech with end beyond duration: both codes must surface
    row = base_row(duration_s=2.5, speech_end_s=3.0, cut_s=2.5,
                   n_frames=32, end_frame=38, post_speech_start_frame=38)
    got = codes(row)
    assert "TRIM_INSIDE_SPEECH" in got
    assert "SPEECH_END_OUT_OF_RANGE" in got


def test_evidence_alignment_contradiction_and_missing_alignment_end():
    row = base_row(alignment_status="unmapped", progress_mask=False,
                   alignment_final_end_s=None)  # inherits vad+alignment evidence
    assert "EVIDENCE_ALIGNMENT_CONTRADICTION" in codes(row)
    assert "MISSING_ALIGNMENT_END" in codes(base_row(alignment_final_end_s=None))
    assert "INVALID_ALIGNMENT_END" in codes(base_row(alignment_final_end_s=float("nan")))
    assert "UNKNOWN_END_EVIDENCE" in codes(base_row(end_evidence="oracle"))
    assert "MISSING_END_EVIDENCE" in codes(base_row(end_evidence=None))


def test_frames_strict_and_required():
    assert "MISSING_N_FRAMES" in codes(base_row(n_frames=None))
    assert "INVALID_N_FRAMES" in codes(base_row(n_frames=40.9))
    assert "INVALID_N_FRAMES" in codes(base_row(n_frames=float("nan")))
    assert "INVALID_N_FRAMES" in codes(base_row(n_frames=True))
    assert "INVALID_FRAME_INDEX" in codes(base_row(end_frame=38.7))
    # tolerance boundary: want 40; 41 passes (+-1), 42 fails
    assert "N_FRAMES_MISMATCH" not in codes(base_row(n_frames=41))
    assert "N_FRAMES_MISMATCH" in codes(base_row(n_frames=42))
    # terminal EOS slot invariant: end_frame must not lie after n_frames
    row = base_row(duration_s=3.2, speech_end_s=3.2, trim_applied=False,
                   trim_margin_s=0.0, cut_s=None, n_frames=39,
                   end_frame=40, post_speech_start_frame=40, alignment_final_end_s=3.2)
    assert "END_FRAME_MISMATCH" in codes(row)


def test_provenance_whitespace_and_invalid_numerics():
    assert "MISSING_FRONTEND_ID" in codes(base_row(frontend_id="   "))
    assert "MISSING_DETECTOR_ID" in codes(base_row(end_detector_id="\t"))
    assert "INVALID_SPEECH_START" in codes(base_row(speech_start_s=float("nan")))
    assert "INTERNAL_PAUSE_INVALID" in codes(base_row(internal_pauses_s=["bad"]))
    assert "INTERNAL_PAUSE_INVALID" in codes(base_row(internal_pauses_s=[True]))
    assert "INTERNAL_PAUSE_INVALID" in codes(base_row(internal_pauses_s=[-0.5]))
    assert "INTERNAL_PAUSE_INVALID" in codes(base_row(internal_pauses_s=[99.0]))


def test_duration_and_range_variants():
    for bad in (None, 0.0, -1.0, float("nan"), float("inf")):
        assert "INVALID_DURATION" in codes(base_row(duration_s=bad))
    assert "SPEECH_END_OUT_OF_RANGE" in codes(base_row(speech_start_s=-0.1))
    assert "SPEECH_END_OUT_OF_RANGE" in codes(base_row(speech_end_s=0.05))  # end <= start


def test_terminal_bound_boundary_and_quiet_final_boundary():
    # terminal exactly 0.25 s passes; 0.2501 fails (untrimmed rows)
    ok = base_row(duration_s=3.25, trim_applied=False, trim_margin_s=0.0,
                  cut_s=None, n_frames=41)
    assert "TERMINAL_SILENCE_OVER_BOUND" not in codes(ok)
    bad = base_row(duration_s=3.2501, trim_applied=False, trim_margin_s=0.0,
                   cut_s=None, n_frames=41)
    assert "TERMINAL_SILENCE_OVER_BOUND" in codes(bad)
    # legacy D1 margin 0.1 s remains admissible
    legacy = base_row(trim_margin_s=0.1, duration_s=3.1, n_frames=39)
    assert pc.validate_row(legacy) == []
    # quiet-final tolerance: +0.039 s passes, +0.041 s flags (vad evidence)
    near = base_row(end_evidence="vad", alignment_final_end_s=3.039)
    assert "QUIET_FINAL_AT_RISK" not in codes(near)
    over = base_row(end_evidence="vad", alignment_final_end_s=3.041)
    assert "QUIET_FINAL_AT_RISK" in codes(over)


def test_from_dict_aliases_and_empty_pool():
    d = base_row()
    d.pop("speech_end_s")
    d["speech_end_s_est"] = 3.0
    assert pc.validate_row(d) == []
    # explicit null speech_end_s must NOT fall back to the stale alias
    d2 = {**d, "speech_end_s": None}
    assert "MISSING_SPEECH_END" in codes(d2)
    receipt = pc.validate_pool([])
    assert receipt["n_rows"] == 0 and receipt["n_accepted"] == 0


def test_stit_only_requires_corroboration_and_masked_rows_verified():
    # STIT speech_bounds alone (energy estimate) on an unaligned row, no
    # verification attestation: quarantined on both grounds.
    row = base_row(alignment_status="unmapped", progress_mask=False,
                   alignment_final_end_s=None, end_evidence="stit_speech_bounds")
    got = codes(row)
    assert "STIT_ONLY_UNCORROBORATED" in got
    assert "QUIET_FINAL_UNVERIFIED" in got
    # With explicit verification the same row is admissible (masked).
    ok = {**row, "quiet_final_verified": True}
    assert pc.validate_row(ok) == []
    # Aligned rows corroborate via the final-phone end itself.
    aligned_stit = base_row(end_evidence="stit_speech_bounds")
    assert "STIT_ONLY_UNCORROBORATED" not in codes(aligned_stit)


def test_legacy_eos_frame_alias_accepted():
    d = base_row()
    d["eos_frame"] = d.pop("post_speech_start_frame")
    assert pc.validate_row(d) == []


def test_receipt_accounting_consistent_populations():
    # A quarantined masked row must not inflate masked counts or guardrails.
    rows = [
        base_row(),
        base_row(row_id="ar_ok.wav", language="ar", alignment_status="unmapped",
                 progress_mask=False, alignment_final_end_s=None,
                 quiet_final_verified=True, end_evidence="stit_speech_bounds"),
        base_row(row_id="ar_bad.wav", language="ar", alignment_status="unmapped",
                 progress_mask=False, alignment_final_end_s=None,
                 end_evidence="stit_speech_bounds", quiet_final_verified=True,
                 duration_s=9.9, n_frames=124),
    ]
    receipt = pc.validate_pool(rows)
    assert receipt["n_accepted"] == 2 and receipt["n_quarantined"] == 1
    assert receipt["n_progress_masked"] == 1
    assert receipt["per_language"]["ar"]["n_progress_masked"] == 1
    total_masked = sum(v["n_progress_masked"] for v in receipt["per_language"].values())
    assert total_masked == receipt["n_progress_masked"]
    # guardrails over accepted rows only: 9.9 s quarantined duration excluded
    assert receipt["duration_guardrails"]["duration_s"]["max_s"] == 3.2
