# D2 design note — Part A completeness-calibration battery (2026-12-23)

Script: `reviews/20261223_night/d2_calib_battery.py` (worker CPU via
`cpu.sh`, run on dgx1 tonight). It calibrates the lv60 completeness
measurer on REAL pool speech **before** any EOSDUMP-S71 row is judged.
The threshold is selected on battery classes only; EOSDUMP rows never
enter selection (the script does not read dump dirs at all).

## Measurer (unchanged from STIT, posterior not Viterbi)

Score = `p_complete` from `stit.ctc_tail.verify(logp, ids, blank)`,
i.e. `end_posterior(prefix_forward(logp, targets))[L]` under a uniform
prior over end position k. Bare Viterbi end-state reachability is not
used (Neon #4 / ledger S69-04: unsatisfiable under the phone-index
path convention). Margins (`margin_raw`, `margin_per_phone`), `fit`,
`fit_full`, `expected_missing`, `k_hat` are stored per row as audit
evidence; the lock uses `p_complete` only. STIT defaults apply
(`min_missing=2`, `p_flag=0.5`; verdict ignored, threshold ours).
References with unmapped/dropped/collapsed phones abstain as a whole
item (same rule as fixed `freerun_decomp71b.py:69`).

## Battery (per selected pool row, deterministic)

| label | audio | reference | role |
|---|---|---|---|
| COMPLETE_REAL | full | full IPA | positive |
| TRUNC_ONLY_30 | cut at 0.70 × speech_end (`speech_bounds.measure`) | full IPA | defect |
| WRONG_FINAL | full | final phone → first sorted vocab token ≠ original (≠`<pad>`/`<unk>`) | defect |
| LAST1 | full | IPA − last phone | control |
| LAST2 | full | IPA − last 2 phones | control |

Full-audio classes share one lv60 forward; TRUNC adds a second.
LASTk drops tokens by phone owner (`map_phones` owner map), so split
phones lose all tokens together. Selection: pool rows sorted by
`sha256(filename)` (trainer order_key), optional `--languages` filter
and `--max-items` cap. No RNG anywhere.

**Controls vs defects (decision for coordinator/Neon to confirm):**
LAST1/LAST2 shorten the *reference*; verify's space is k ≤ L, so a
shortened reference is complete-for-that-reference by construction —
pooling them as defects would make any lock unsatisfiable. They are
reported as controls (a low complete-rate flags fit/abstention
problems). `--last-as-defect` pools them into the defect set; the
output always reports `false_complete_incl_controls_at_tau` either way.

## Lock rule

Predict complete iff `p_complete ≥ tau` (abstain = not complete, so
abstentions hurt recall but never count as false-complete; abstain
rates are reported per class). `tau` ∈ observed scores maximises
Youden J = recall − false_complete subject to recall ≥ 0.90
(COMPLETE_REAL attempted) and false-complete ≤ 0.10 (pooled defects
attempted); tie-break closest to 0.5, then smallest. Minimum 20
attempted positives and 20 pooled defects. Output: per-class summary
(at locked tau, or descriptive best-Youden tau when unlocked) +
`lock.status ∈ {LOCKED, LOCK_FAILED}` with reason
(`insufficient_n` / `no_feasible_tau` / `failed_precondition`).

## Worker inputs read (exact paths)

- Pool manifest (arg): the PT-inclusive union whose receipt is
  `reviews/20261219_step4prep/replay_pvdeespt_trim.receipt.json`
  (3021 rows, sha256 `1b421863…b1f1254b247fa`; built from
  `/home/gabriele/upb-runtime/staging-trim3/replay_dees_trim.jsonl` +
  `/home/gabriele/upb-runtime/staging-trim4/pt_dose/R1.jsonl`). The
  union file's worker path is **not** in the receipt fields read —
  coordinator supplies it; `--expect-pool-sha256 1b421863…` enforces
  identity. Rows used: `filename`, `audio`, `ipa`, `language`.
- Model (arg): lv60 snapshot `ae45363b…` dir (needs `vocab.json` +
  HF weights; blank = `<pad>`).
- STIT (arg): `~/upb-runtime/stit/8b9631f/src` (worker pin).
- NOT read: `~/upb-runtime/exp/nc1/EOSDUMP-S71-D3A3000/{pv11,pt11}`
  and `TFEOS-S66/items_gt_{pv,pt}.jsonl` (paths per
  `reviews/20261223_a2acoustic/READOUT_RUNBOOK_71.md`) — those are the
  downstream Part A consumer's inputs once a threshold is locked.

Suggested tonight command (PT first):
`cpu.sh d2_calib_battery.py <pool> <lv60_ae45363b> ~/upb-runtime/stit/8b9631f/src /tmp/d2_calib.json --languages pt --threads 3`

## Failure branches (all counted, none silent)

Missing pool/model/vocab/STIT or pool-sha mismatch →
`FAILED_PRECONDITION` JSON + exit 2 before any scoring. Per item:
`missing_audio`, `audio_read_error:*`, `no_speech`, `abstain_mapping`
confounding all 5 classes; per class: `short_ref` (LASTk on ≤k-phone
refs), `no_substitute_phone`, `abstain_mapping_wrong`,
`bad_trunc_point`, `verify_abstain:*`, `verify_error:*`. Reasons are
keyed `<label>:<reason>` in the output `reasons` counter.

## Estimated CPU cost (unmeasured on worker)

2 lv60 CPU forwards + 5 posterior verifications per item ≈ 1–3 s/item
at `--threads 3`. PT-only (196 rows) ≈ 4–10 min; 150-item smoke
≈ 3–8 min; full pool (3021) ≈ 1–2.5 h. Run PT first.

## NOT verified

- No lv60 model forward run (local Mac, no weights): logp path,
  `speech_bounds.measure` on real pool audio, and timings unverified.
- Worker STIT pin `8b9631f` API assumed from the local mynah-stit
  checkout (`verify`/`verify_ipa`/`end_posterior`, `MEASURED` status);
  the pin tree itself was not imported — one import smoke on dgx1
  before the battery run is required.
- Pool `audio` path form on the worker (absolute assumed; relative
  falls back to pool-dir join) untested against the real manifest.
- WRONG_FINAL substitute (first sorted vocab token) difficulty varies
  by item; recorded per row (`substitute`, `orig_final`) for audit.
- LAST1/LAST2-as-control reading is a design decision (flag provided);
  needs coordinator/Neon confirmation before the lock is authoritative.
- Verified locally only: `py_compile`, torch-free import, 20/20 pure
  helper checks (threshold/lock/no-feasible/abstain semantics, pool
  dedup+selection, phone dropping incl. splits), STIT posterior
  semantics on synthetic logp (full ≫ truncated), fail-closed
  preflight exit 2. Smoke file: `$TMPDIR/d2_smoke.py` (not committed).
