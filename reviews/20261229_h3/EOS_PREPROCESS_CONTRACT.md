# EOS-aware preprocessing contract for UPB acquisitions (provisional v0.1)

Date: 2026-12-29, amended same day after Helium XHigh challenge.
Status: **provisional v0.1 — pending H3 attribution and per-language
detector calibration** (`reviews/20261229_h3/preprocess_contract.py`,
`tests/test_eos_preprocess.py`, 24 passed incl. Neon fail-open fixes).
Detector calibration on real worker audio is LAN-pending (see
"Enforced now vs LAN-pending" below); until then, pool receipts produced
under this contract are valid *contract* receipts, not
calibrated-detector receipts. The word "permanent" is withdrawn until
H3 (the `A0 − L2` trimming contrast) and the STIT pin check land.

This contract governs how the acoustic end of every training row is
derived, trimmed, framed and recorded in every future UPB acquisition
pool build (Track S donor/replay pools and any Track C pools that train
EOS/progress behaviour). It exists because the C2 shootout showed an
unexplained control-arm gain (C0→A0 p90 trail 6.26 s → 3.10 s) whose
candidate causes include the D1-clean target-end construction itself
(`reviews/20261229_c3/helium/HELIUM_RECONCILIATION.md` §1, §4). The H3
matched control (LAN_PLAN step 5) will attribute the gain; this contract
makes the construction explicit, versioned and machine-checkable in the
meantime, whichever way H3 falls out.

## Rules

### R1 — `speech_end_s` comes from acoustic evidence, never from RMS alone

The end detector must be VAD, forced alignment, VAD+alignment, or —
corroborated only — STIT `speech_bounds` (allowed set in the validator).
`speech_bounds` is an energy *estimate*, not VAD: its own module docstring
(`stit/speech_bounds.py`, `stit.speech_bounds/0`) states "They are energy
ESTIMATES, not voice activity detection" (20 ms frame RMS against
relative percentiles). As sole end evidence it therefore requires
corroboration — an aligned final-phone end within R4 tolerance, or an
explicit `quiet_final_verified=True` attestation — else
`STIT_ONLY_UNCORROBORATED`. (Coordinator-verified against the local
mynah-stit source 2026-12-29; the pinned UPB revision `8b9631f3…` must be
re-checked at LAN deployment.) RMS/energy-only ends are rejected
(`RMS_ONLY_DETECTOR`): a low-energy tail is not silence. Energy
diagnostics (`rms_end_s`, `tail_rms_dbfs`) may be recorded per row but
never override VAD/alignment evidence. Rationale: quiet final phones
(fricative codas, devoiced vowels, low-level language tails) sit below
energy thresholds; an energy end trims them and teaches premature EOS —
the exact failure already suspected in replay trimming history
(`FILE 5` energy-guard precedent; `C2_FORENSIC.md` Q3 "quiet finals: not
measured").

### R2 — Terminal silence is bounded: ≤ 0.25 s in the encoded target

`duration_s − speech_end_s ≤ 0.25 s` (`TERMINAL_SILENCE_OVER_BOUND`).
Rationale: 0.25 s is the shipped D1-clean invariant — the C2 pool builder
retrimmed iff trail > 0.25 s, to `speech_end + 0.1 s`
(`build_c2_pool.py:82-87`; `C2POOL_RECEIPT.md:14-16`), so every encoded
C2 row satisfied it. 0.25 s ≈ 3 latent frames: enough post-speech frames
for the terminal EOS slot to be learnable, not enough to teach long
silent tails. When trimming is applied it targets a recorded margin
(recommended **0.2 s**, the upstream target-end margin adopted in
`LAN_PLAN.md` step 5; legacy D1-clean 0.1 s cuts remain admissible under
the bound). Frame accounting at the worst phase is exact, not a
guarantee: at `speech_end = 2.001 s` (end_frame 26), a 0.1 s margin yields
**1** purely post-speech frame under UPB's ceil policy (0 under a floor
policy) and 0.2 s yields **2** (1 under floor); the ±1 `n_frames`
tolerance voids any stronger claim, so the rounding policy is declared in
every receipt (`encode_rounding_policy`) and the tolerance is restricted
to labelled legacy rebuilds. Bound and margin values are provisional
pending H3. The margin actually applied
must be recorded (`trim_margin_s`, `trim_applied`) and the realised
terminal silence must match it within one frame
(`TRIM_MARGIN_MISMATCH`).

### R3 — Nothing inside the speech span is trimmed; internal pauses are preserved

No cut may land before `speech_end_s` (`TRIM_INSIDE_SPEECH` via `cut_s`).
Internal pauses inside `[speech_start_s, speech_end_s]` are preserved
verbatim and listed in `internal_pauses_s`: there is **no pause budget
and no duration cap** — a 3 s breath pause is content structure the
backbone must learn to hold through (progress labels already hold
remaining constant over blanks, `upbn/progress_labels.py`). The validator
checks only structural validity of the pause list
(`INTERNAL_PAUSE_INVALID`: positive durations totalling ≤ the span).

### R4 — Quiet final phones are protected by alignment evidence

When forced-alignment evidence exists, the aligned final-phone end
(`alignment_final_end_s`) must not lie more than half a latent frame
(0.04 s) after `speech_end_s` (`QUIET_FINAL_AT_RISK`). A detector end
that precedes the aligned final phone is presumed to have clipped a
low-energy tail; the row is quarantined for end re-derivation, not
silently trimmed. This is the machine-checkable form of R1. Masked
(R6) rows have no alignment to check — which makes them the *most*
exposed to quiet-final clipping (unmapped emphatics/clicks/nasals), so
they must carry an explicit `quiet_final_verified=True` attestation
(human/VAD-verified end) or quarantine as `QUIET_FINAL_UNVERIFIED`.
No energy trim may touch a masked row without that corroboration.

### R5 — Frame rounding at 12.5 fps is explicit

Latent frame period is 0.08 s. The first frame lying entirely after the
acoustic end ("end frame", frame-start semantics identical to
`build_c2_pool.py:112-113` `acoustic_done` and `progress_labels.py`) is

```
end_frame = ceil(speech_end_s * 12.5 − 1e-9)
```

An end exactly on a boundary maps to that boundary index: end 2.0 s →
frame 25, which covers [2.0, 2.08) and is the first purely post-speech
frame (not 26). Just above the boundary (2.001 s) the straddling frame
25 still contains speech, so end_frame = 26. Declared `end_frame` /
`post_speech_start_frame` (legacy input alias `eos_frame`) must equal
this value (`END_FRAME_MISMATCH`). `post_speech_start_frame` is that
same first post-acoustic-end frame index; `eos_slot` is reserved
strictly for the terminal slot index `n_frames`.
The trainer's terminal EOS slot is index `n_frames` (one past the last
encoded frame); the contract requires `end_frame ≤ n_frames` so the
terminal slot always follows the acoustic end. `n_frames` itself is
checked against `ceil(duration_s * 12.5 − 1e-9)` with the documented
±1 builder/collate tolerance (`N_FRAMES_MISMATCH`).

### R6 — Unaligned rows are masked, never dropped

Rows whose phones cannot be aligned (unmapped/infeasible, e.g. xh clicks,
pt nasals, ar emphatics — `C2_FORENSIC.md` Q7/Q8) stay in the pool with
`progress_mask=False` (`alignment_status` records why). Hard-dropping
them biased the C2 donor pool to 2541/4000 phonetically skewed rows
(`C2POOL_RECEIPT.md:19-21`; `HELIUM_RECONCILIATION.md` §5 adopts
mask-not-drop before any new pool build). The trainer collate already
supports all-False masked rows (`upbn/train.py:199-213`), so no trainer
change is needed. Mask/status inconsistency is a violation
(`MASK_INCONSISTENT`), and the mask must be explicit per row
(`MISSING_PROGRESS_MASK`) — never inferred by absence of labels.

### R7 — Provenance is per-row and complete

Every row records: IPA frontend id + hash (`frontend_id`,
`frontend_hash`), end detector id + version (`end_detector_id`,
`end_detector_version`), evidence kind (`end_evidence`), trim applied
(`trim_applied`), margin (`trim_margin_s`; 0.0 = no trim, must be
explicit), the cut point when trimmed (`cut_s`), sample-level trim
offsets (`trim_start_sample`/`trim_end_sample` — trims are lossless
slices of the original file at the loader, never destructive wav
rewrites), `quiet_final_verified`, and `dropped_long_rescued` when a
duration-filtered row is rescued. Any missing field is a violation
(`MISSING_FRONTEND_ID/HASH`, `MISSING_DETECTOR_ID/VERSION`,
`MISSING_TRIM_MARGIN`, `MISSING_CUT_S`) — in line with the binding
IPA-frontend provenance rule in `AGENTS.md`: an unrecorded route is not
a silent fallback, it is a quarantine. Pool-build counters are recorded
*after* all filters (trimmed-and-kept, per-language and per-reason
reject splits — never the pre-reject totals that made
`C2POOL_RECEIPT` ambiguous). LAN pool builds additionally record:
`convert_audio` implementation hash, `replay_trim_lineage` (a pre-trimmed
manifest must never masquerade as raw), prompt-prep fields
(`prompt_lead_silence_s`, `prompt_mid_word_cut`, `prompt_sha256`), and
training-side companions (`ema_mode`, effective EMA window at eval,
length bucketing, `eos_weight`).

### R8 — Duration guardrails are reported, never enforced

The pool receipt reports per-language and overall duration / terminal
silence / internal-pause distributions (n, min, median, p90, max). There
is no utterance-length prior, no maximum duration and no pause cap in
this contract: long rows pass validation and are visible in the receipt
for acquisition planning. A distribution shift is a finding to explain
(as the C0→A0 jump is), not a row-level rejection.

### R9 — Fail closed: missing end evidence quarantines the row

If `speech_end_s` or its evidence kind is missing/invalid, the row is
quarantined with a reason code (`MISSING_SPEECH_END`,
`MISSING_END_EVIDENCE`, `UNKNOWN_END_EVIDENCE`) and counted in the
receipt. Nothing is defaulted: no fallback to duration, RMS end or a
pool median is permitted inside a pool build. Quarantined rows are
excluded from training until their end is derived; they are listed in
the receipt with codes, never silently dropped from the record.

## Violation codes

| Code | Rule | Meaning |
|---|---|---|
| `MISSING_SPEECH_END` | R1/R9 | no acoustic end evidence |
| `MISSING_END_EVIDENCE` / `UNKNOWN_END_EVIDENCE` | R1 | evidence kind absent / not allowed |
| `RMS_ONLY_DETECTOR` | R1 | energy-only end detector |
| `QUIET_FINAL_AT_RISK` | R4 | end precedes aligned final-phone end |
| `TERMINAL_SILENCE_OVER_BOUND` | R2 | terminal silence > 0.25 s |
| `TRIM_MARGIN_MISMATCH` | R2 | recorded margin ≠ realised terminal (±1 frame) |
| `TRIM_INSIDE_SPEECH` | R3 | cut inside the speech span |
| `INTERNAL_PAUSE_INVALID` | R3 | pause list structurally invalid |
| `SPEECH_END_OUT_OF_RANGE` / `INVALID_DURATION` | R2 | end/duration inconsistent or non-positive |
| `END_FRAME_MISMATCH` / `N_FRAMES_MISMATCH` | R5 | declared frame ≠ ceil rule (±1 for n_frames) |
| `MASK_INCONSISTENT` / `MISSING_PROGRESS_MASK` | R6 | mask/status contradiction or absent |
| `MISSING_FRONTEND_ID/HASH`, `MISSING_DETECTOR_ID/VERSION`, `MISSING_TRIM_MARGIN` | R7 | provenance absent |

## Enforced now vs LAN-pending

**Enforced now (Mac-verified, pure stdlib):** every rule above as a
per-row machine check; pool receipts with counts by code and
per-language breakdown; masked-not-dropped acceptance; the
RMS-only-mutant negative control (`tests/test_eos_preprocess.py`,
`test_negative_control_rms_only_mutant` — it fails against an RMS-only
mutant validator by construction).

**LAN-pending (worker audio, not done here — do not claim):**

- Detector calibration: agreement rates between STIT `speech_bounds`,
  VAD and forced-alignment ends per language on real pool audio,
  including the half-frame (0.04 s) tolerance in R4 and per-language
  `QUIET_FINAL_AT_RISK` rates. Thresholds are therefore **provisional**
  until measured on worker audio via `$STAGE/cpu.sh`.
- Margin choice: 0.2 s recommended vs legacy 0.1 s cut is exactly the
  H3 matched-control question (`LAN_PLAN.md` step 5); the contract
  records whichever margin a build applies and bounds both by 0.25 s,
  but does not prejudge H3's attribution.
- Symmetric deployment: the validator must be deployed to both workers
  with SHA-256 + environment fingerprint recorded (AGENTS.md rule 11)
  before any pool build consumes it authoritatively; results remain
  PROVISIONAL until independent review + worker deployment
  (`docs/REVIEW_POLICY.md`).
- Historical pools (C2 labelled pools included) predate this contract
  and are **not** retroactively validated by it; they keep their
  existing receipts and provenance labels.

## How acquisitions consume it

Pool builders (worker-side, via `cpu.sh`) attach the contract fields to
every row at build time — end derivation and trimming happen in the
builder, exactly as `build_c2_pool.py` already derives `speech_end_s_est`
and trims — then run `validate_pool` and embed its output in the pool
receipt under an `eos_preprocess` key:

```python
import sys
sys.path.insert(0, "<upb>/reviews/20261229_h3")
from preprocess_contract import validate_pool

receipt["eos_preprocess"] = validate_pool(rows)  # dicts or PreprocessRow
```

Receipt fields: `schema` (`upb-eos-preprocess-receipt/1`), `constants`
(fps, bound, margins, end-frame rule), `n_rows / n_accepted /
n_quarantined / n_progress_masked`, `counts_by_code`, `per_language`
(same breakdown per language, including masked counts),
`duration_guardrails` (overall + per language, reported only per R8),
and `quarantined_rows` (row id, language, codes, violation details).
A build with any quarantined row is not silently "clean": the receipt
carries the codes, and the acquisition decision (fix ends and rebuild,
or proceed with the quarantined set excluded) is recorded by the
coordinator, following the fail-closed counting precedent of
`C2POOL_RECEIPT.md`.

Row-level API for builders that prefer raising:
`RowValidator().validate_or_raise(row)` raises
`PreprocessContractError` carrying all violations for the row.

## NOT verified

- End-detector thresholds and the 0.04 s alignment tolerance are
  uncalibrated on real audio (LAN step above).
- No worker deployment, no pool rebuilt under this contract yet.
- No claim that D1-clean trimming caused the C0→A0 gain — that is H3's
  matched-control question, unchanged by this contract.
