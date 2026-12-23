# D0 receipt — deployed identity + seam audit (2026-12-23 night, dgx1)

Budget re-read at D0: **207.654/380 GPU-h used, 172.346 remaining**
(guard COMPLETE, matches STATE). dgx1 queue: 1425 entries, 0 PENDING /
0 RUNNING at audit time. Disk: 485G free. dgx2: UPB queue idle
(861 PASS, 1 HELD historical), no UPB processes; staged only (below).

## Deployed identity (before tonight's sync)

| Component | dgx1 before | dgx2 before | After tonight |
|---|---|---|---|
| STIT canonical (`~/upb-runtime/stit/current`) | `8b9631f` (pin) | `8b9631f` (pin) | unchanged (pin bump NOT taken; see below) |
| STIT historical (`~/stit-integration/src`, probe scorer path) | plain tree (not a git repo), `ctc_tail` returns label positions | same class | unchanged |
| `experiments/nc1/paired_recognition.py` | `d34bebee…` **pre-F-4-fix** (global UNCALIBRATED leak present) | `d34bebee…` (same defect) | `c471bbe1…` fixed on both (dgx2 staged, no worker started) |
| `experiments/r9/next/tf_eos.py` | `f817653e…` (matches local + §71b deploy) | older (known asymmetry, not in tonight's deploy set) | dgx1 unchanged; dgx2 pending next safe window |
| §69 consumer scripts | absent from worker checkout (ran as staged copies) | absent | deployed to `~/upb/reviews/20261223_a2acoustic/` on both, hashes = DGX_READINESS table |
| `timing_rejoin.py` + tests | absent | absent | deployed both; worker pure smoke: 19 passed, 1 skipped |

Worker checkout `~/upb` is a dirty tree at an old commit by design
(deployed revisions live as working-tree modifications); tonight's sync
overwrote only the listed files and touched nothing else.

## Seam audit (worker-only code, read on dgx1)

- `runtime/probe/kab_probe.py` (`c9eca6c9…`) and `kab_probe_score.py`
  (`e121f233…`): span extraction is `frames.setdefault(owner[s], …)` over
  `viterbi_states` label positions — **phone-index convention correct**,
  no 2j+1 misuse. Both import STIT from `~/stit-integration/src`.
- `tools/eos/eos_head_refit.py` (`454547ed…`): no viterbi/span logic
  (EOS-head refit on stored features); nothing to fix.
- `integration/agentA_neon_fable/fable_p3/bin/score_recognition.py`:
  referenced only by historical campaign recovery text; not on the live
  standalone path (`standalone/run_score.sh` uses the probe scorer above).

## Synthetic oracle (behavioural, on worker via cpu.sh)

Sustained-posterior probe (planted segments 5–15/15–25/25–35) through the
deployed seam loop against BOTH STIT trees:

- historical tree: spans `{0:(5,15), 1:(15,25), 2:(25,35)}` — PASS
- pin current `8b9631f`: identical spans — PASS

So the live seam was never contaminated by S69-04; the bug was in the
§69-family consumer copies (now fixed and deployed). The two trees are
span-equivalent on this oracle; no pin bump is needed for correctness.

## lv60 vocabulary (snapshot `ae45363b…`, the complete one)

- vocab size 392; `<pad>` = 0 (blank default correct), `<unk>` = 3.
- **Exactly one NFC collision**: `ũ` — token `ũ` (u + combining tilde,
  id 191) and precomposed `ũ` (id 374) collide under NFC (F-13).
  All other PT nasals exist only in decomposed token form.
- Consequence for D1: pin-lineage `map_phones` does not refuse this
  collision (the fail-closed refusal exists only on STIT main candidate).
  If `segment()` yields the precomposed form for ũ while emissions peak
  at id 191, the ũ pair will show collapsed spans for a mapping reason,
  not a representation reason. D1 must report the ũ pair separately;
  the §69c per-pair gate already prevents a silent overall lock.

## Open dispositions (honest pendings, not blockers for D1)

- **F-2 split count**: no ITEMS.jsonl from the §69 runs exists on dgx1
  runtime or in the Mac review copies (probe outputs record
  `unmapped_or_dropped: 7` abstentions only). The split count is
  therefore NOT measurable retrospectively; D1's fresh run records
  mapping-rule counts directly.
- **F-4 rescore**: §66 Q2 paired readouts ran on the worker with the
  leaking `paired_recognition` (above). Whether any recorded
  ALL_CALIBRATED denominator was poisoned depends on call order inside
  `q2_readout.py` (per-panel subprocesses were used on the Mac recovery,
  which would make each panel's first pair clean). Rescore from the
  stored TF item files under `~/upb-runtime/exp/nc1/TFEOS-S64/` with the
  fixed code before citing Q2 denominators again; scheduled with D2.
- **Pin bump**: NOT taken tonight. The candidate fail-closed helpers are
  not needed by the deployed fixed consumers (direct phone-index logic),
  the ũ collision above is the one place a bump would change behaviour
  (silent wrong-id -> explicit abstention), and that change deserves its
  own fixture-replay receipt + owner GO rather than a night-time drive-by.

## F-4 blast radius (scoped 2026-12-23 night)

`paired_recognition.py` is imported by path in
`experiments/prosody/eos_temporal_stress.py` (items_of/pair) and mentioned
by acquisition_cost/retention_curves/artifact_index tooling. The §66 Q2
readout (`q2_readout.py`) computes its own denominators from TF traces and
does not use it; the §68 A2 readout (`A2_READOUT.json`) contains no
ALL_CALIBRATED fields. So no locked verdict from §66–§71b is known to
depend on the leaking global. Potentially affected: multi-pair
`paired_recognition.main()` invocations and prosody stress comparisons
run in a single process where an earlier readout declared uncalibrated
languages. Rescore procedure (0 GPU-h): rerun those comparisons from the
stored recognition JSONs on the worker with the fixed code and diff the
ALL_CALIBRATED denominators; scheduled with D2 bookkeeping. The TF-logit
EOS readouts (the §66–§71b evidence chain) are unaffected.

## Verdict

D0 complete: the bytes that ran §69 are identified (buggy consumer
copies), the live seam is clean, fixed consumers are deployed and
hash-verified on both workers, STIT pin and trees are span-equivalent
on the oracle. Proceed to D1 (§69c fix-only sweep + enriched split).

## F-4 rescoring (executed 2026-12-23 night)

Stored `paired_recognition.main()` outputs on dgx1
(`exp/nc1/tables/{ema,n2,f2}_paired_pv_20261213T*.json`, 19 pairs total,
each file a multi-pair invocation of the pre-fix code) were recomputed
from their own per-language entries: stored ALL_CALIBRATED items_paired
vs the sum over that pair's languages with recogniser_calibrated=True.
**19/19 match exactly (120 = 5 languages x 24).** The leak did not
manifest: every readout in these invocations shares the identical
uncalibrated set {hi, rw, yo}, so the accumulated global union equals
each pair's own set. No stored denominator requires correction.
Residual exposure: prosody diagnostic comparisons (eos_temporal_stress)
ran pre-fix code paths without locked verdicts citing them; any future
multi-pair invocation with differing calibration sets must use the
fixed per-readout semantics (now deployed on both workers).
