Adversarial audit re-check — recomputing every claim from JSON against specs and code, most severe first.

Specs loaded — now extracting every evidence entry and cross-checking ids, checkpoints and timing against them.

Counts match the audit table so far; E1 specs are absent by design (not queued). Now checking the runner's reuse path and queue dependencies.

Timing windows are sequential with ~1s gaps, no overlaps in completed entries. Checking for hidden mismatches inside the VERIFIED fields.

Pending-output counts reconcile (33+36), but the tool excludes the running entry. Checking cleanup/sweep arms and the fetch path.

# Independent re-audit — 13 Dec GPU executions (08:19/08:22 evidence)

## 1. Recomputation from JSON vs specifications

**NOTE — counts/totals reconcile, with two textual contradictions.**
- Entries: W1 59 = 20 VERIFIED (1 smoke + 19 gen) + 39 INCOMPLETE; W2 65 = 23 VERIFIED (1 smoke + 22 gen) + 42 INCOMPLETE. Total 124 = ema 47 + n2 24 + trackc 48 + mix 3 + smokes 2. No FAILED/REUSED/UNVERIFIED. One RUNNING per worker (W1 `K0-RAW-QX` gen, W2 `K0X-TRAIN`), rest PENDING.
- Spec entries absent from evidence: E1, 21 entries (W1 `spec_w1_e1` 14, W2 `spec_w2_e1` 7). **NOTE:** explained — E1 README: “NOT queued until reviewed.” Audit never reconciles this; a reader cannot tell absent-by-design from missing.
- Evidence ids with no spec in the three spec dirs: `SA-dep13-SMOKE` ×2. No dep13 spec in pack.
- For all 41 completed generations, stored fields match spec: arm, step, checkpoint path, revision (`16ceef2` G1 / `c89b99e` others), weights (5 raw G1-RAW, 36 EMA), panel name, estimate=`gpu_h`, depends=null. Panel **hashes** by name are identical across workers (zx `af8bad…`, sx `ef825d…`, hx `a96ed7…`, qx `3434da…`, pv `c1d64f…`). **GAP:** evidence does not store the panel *path string*, extra args, timeout, or dispatch-time command — spec-vs-queue can only be checked on stored fields. Queue file is mutable (07:30 in-place `read→gen` edit); dispatch provenance in `run_dir/provenance.json` and runner `results.json:args` exist but audit discards them (`audit_entries.py:268-270` keeps only commit/rc).
- **EVIDENCE CONTRADICTS AUDIT:** §1 “ten distinct checkpoints hashed.” JSON has **8** distinct `checkpoint_sha256_recorded` (W1: G1, K0Lb, K0; W2: K0L, K0b, AB6n, K0s, B6d), all with `_now == _recorded`, `checkpoint_recorded == checkpoint_given`.
- Windows: no overlaps on either worker; gaps ≈1.0–1.1 s throughout (worker sleep); every completed `results_written_utc` inside its window (gen/preserve 2–5 s before finish; reads earlier, scoring after). No result outside window.
- Durations/record (`evaluator_elapsed_s/records`): 0.69–1.09 s (gen/read), 1.05–1.38 s (preserve). No implausibly fast/outlier entry; variation tracks EMA-vs-raw cap rates. **NOTE:** audit tool itself never checks this ratio.

## 2. What `audit_entries.py` cannot see — VERIFIED is narrower than §1 states

**GAP / CONFIRMED DEFECT OF AUDIT (claim vs code), though this dataset mostly satisfies the stronger conditions:**

- Missing panel records are **not a problem**: `exp-got` only sets `note_missing` (ll.149–150). Duplicates collapse in sets (ll.143–144); no `len(records)==len(exp)` assertion. Dataset: missing=0, foreign=0, counts exact — passes stronger check, tool does not guarantee it.
- `preserve`/`gen-lang` records are **not checked against the panel at all** (ll.154–157: count, language set, seed set only). §1 “records are exactly the panel’s sentences (…188 for parent-language)” is unsupported for the 7 completed preserves. No per-language count (12×8), no IPA, no duplicate/missing-combo check.
- `read` scoring: `scored_inside_the_entry_window` is recorded (ll.171–173) but **never asserted**; probe content never read. Dataset: all 4 reads `true`.
- Panel missing at audit time → both panel-hash (ll.129–134) and records-vs-panel (l.140) checks skipped, still VERIFIED-able. Provenance present but panel line absent → problem only via `None != now`. Bundle revision skipped if `rev` falsy (l.125). Launcher checkpoint-hash check skipped if `ph.get(ck)` missing (l.135).
- `evaluator_sha256` extracted, never compared to pinned `e1108354…`; encoder hashes truncated, never compared to expected bundle. `checkpoint_step` recorded, never asserted vs spec filename/step; checkpoint-internal arm never checked. `set_aside_attempts` listed, never asserted empty.
- Contract: only `status==COMPLETE` and present checks `==PASS` (l.99) — evaluator self-report, not independent recomputation (parent/backbone/parity/prompt identities trusted).
- Hash-now: proves file at path *now* equals hash recorded *at load*. A checkpoint swapped in before generation records its own hash and passes; only path+unchallenged step would catch it. Cached hash keyed `(path,size,mtime_ns)` (ll.38–47) can return stale hash if file replaced during the audit pass with same size/mtime.
- mtime freshness: anything writing/copying `results.json` inside the window passes — fetch/collect copy-in (tar/cp refreshes mtime), manual touch, rewritten copy. Same-host clock makes skew unlikely; 2 s tolerance is immaterial vs copy-in. Generation itself is inferred, not proven (journal/`eval_manifest`/wav hashes unchecked).
- Exceptions → UNVERIFIED with `checks={}` (ll.278–279), including artefacts that should be FAILED (e.g. missing telemetry: l.214 reloads unconditionally after tolerating absence at ll.204–213; missing checkpoint index: l.224 `None` tolerated, mtime recorded not asserted). Smoke dir = lexicographically last `_smoke/<arm>.*` (l.185); gate file = lexicographically last `gate_*` (ll.233–236) — wrong-file picks possible. Training parent/seed/exclusions/gate-ledger details recorded, never asserted vs spec.

**Audit pairs (`audit_pairs.py`) — GAP:**
- `raw_is_fetched_copy` recorded (l.35) but **not used in classification**; checks only raw side, only manifest-name patterns. Tar fetch preserves mtimes, so `raw_written` 12 Dec does not prove local generation.
- Panel comparison is set-of-hash-values ignoring path (l.30): correct cross-worker, but both-missing (`{}=={}`) passes; wrong-but-common panel on both sides passes. Encoder comparison by basename (l.32): both-missing passes; no-provenance pair can be VERIFIED.
- `None==None` passes checkpoint-hash (l.25) and config (l.27) comparisons when fields absent. No contract-status, audio, completeness-vs-panel, or expected-pair enumeration (missing EMA side = invisible). Record sets collapse duplicates; both sides missing same rows passes.

## 3. Reuse defect in `run.sh:53-56`

**CONFIRMED DEFECT OF AUDIT (inference); NOTE conclusion happens to hold for queued specs.**
- §2 infers “reuse branch cannot be taken by what is queued” from a snapshot existence check. That proves only: at check time, no handled pending output *directory* existed (33+36 recomputes from 08:19 entries: pending minus 5 cleanups/worker). It excludes RUNNING entries (incl. `K0-RAW-QX`), `cleanup`/`modscale`-completion artefacts are checked as paths but completion audit is UNVERIFIED-class, and no preserved pending-tool output exists in pack (08:24 count unverifiable; timing tension with W1 queue advancing).
- Snapshot does **not** exclude: (a) earlier queued entry creating output for a later duplicate — audit presents no duplicate search; (b) retry after failure; (c) manual/fetch creation between check and start.
- My spec search: **no duplicate (arm,panel) target per worker** across ema/n2/trackc/mix/e1. `K0-RAW-QX` → `K0/gen_qx` is unique (arm pre-exists, subdir new; pairs 08:22: NO RAW PARTNER). Sweep arms `PXZS*-M{000,050,075,125,150}` each have one derive→gen(s)→cleanup chain, no duplicates.
- Retry hole remains live: `read` writes results, then scoring fails → entry FAILED with results present; retry skips generation, `recorded()` checks **weights only**. If checkpoint file changed between attempts, retry PASSes on old-checkpoint results, and queue dependents admit on PASS (`artifact_state` stays UNVERIFIED, no `expect`) before any later audit flags REUSED. `.failed_*` move (l.54) triggers only when `results.json` missing/empty — not for wrong-checkpoint complete dirs.
- `preserve`/`gen-lang`: no skip path; `run_generate.sh:11` refuses existing results → retry fails visibly/stuck, not silent reuse. Partial-dir retry also fails (evaluator journal refusal) — visible, not wrong.
- Sweep/cleanup: `cleanup.py` deletes `*.pt` under M-arm incl. `chimera.pt`. A later audit of the completed sweep gen will find checkpoint missing → UNVERIFIED by tool design. `modscale` completion itself is UNVERIFIED-class in `audit_entries` (no artefact check).

## 4. Timing, budget, dependencies

**NOTE totals correct; EVIDENCE CONTRADICTS the aggregated “about three times.”**
- Totals recompute exactly: W1 wall 4857.9 s=1.35 h, eval+trainer 0.87 h, estimates 3.18 h; W2 wall 3866.0 s=1.07 h, eval+trainer 0.99 h, estimates 3.65 h.
- Per kind (estimate/wall): gen ≈3.9×, preserve ≈2.3×, `read` ≈1.05× (QX read wall 1256 s **exceeds** 900 s estimate), smoke wall ≈3.6× / trainer ≈6.9×. Estimate/evaluator ≈4.2× gen, 2.5× preserve, 3.4× read. “~3×” mixes denominators (wall vs evaluator) and kinds.
- Budget guard (`budget.py` + `budget_guard.py:113`): reserves **used wall so far + next stage estimate only**, not queued totals. §4’s summed estimates are not a simultaneous reservation. Over-reservation per decision is only current-stage excess (~0.09–0.16 h/gen); near ceiling it can refuse a fitting stage by that margin. Guard also counts CPU scoring wall of `read` as GPU time (1542 s on W1) and peer margin/staleness not in §4 table.
- Dependencies: serial worker + `depends→PASS` prevents starting before predecessor *entry* ends, but PASS ≠ artefact READY (no expect). Mix gens have **no depends** on hand-derived `chimera.pt` — stale/incomplete input would be used silently (hash recorded, never compared to a derive record). Modscale→gen likewise depends only on derive PASS.
- Forecast “queues empty ~11:00”: plausible by rough per-kind sum (~10:30–11:15) but **UNVERIFIED as derived** — audit applies generation ratios to trainings; no training had completed (running K0X ~½ done at ~21 min suggests trainings ≈ estimate, not 3× faster). FR gen-lang record counts and novel-arm cap rates are unknown from pack.

## 5. Feature-vector equality (rev7)

**GAP — VERIFIED wider than described evidence.**
- No rev7 script/output/review artefact in pack (`reviews/20261213_rev7/` absent); numbers (0/9,793 ×4 exclusions; 67/158/56 segments; 217,806/707,650/83,279 tokens) are assertions only.
- Collision evidence as described is over **distinct segment inventories**, but claim extends to tokens (“no token unreadable”, “nothing silently merged”). Context-dependent phenomena the audit itself cites next (double length marks, tied geminate modifier) are token-context effects segment-in-isolation checks cannot exclude. “Differ by more than length” carve-out contradicts unqualified “nothing merged” (length-only segment mergers are excluded by design, unstated).
- Holdout equality is donor-rows only (9,793 Kabyle); replay/French inventories do not support that bullet. “Four exclusions unnamed” in audit. Final sentence (today’s runs use rev6, audited for C1) — C1 trainings were still pending; not audited in evidence.

## 6. Missing concrete checks

**GAP:** dispatch-provenance command vs spec (immutable `provenance.json` + runner `args`); `contract.rows.manifest_sha256` vs panel-now; wav hash vs journal `wav_sha256` + wav duration vs `duration_s`/`frames>0`; per-record `condition==upb_true_cfg2`, language/prompt-policy vs panel; duplicate-record count assertion; foundation model/tokenizer hash recomputation; bundle file re-hash vs `SHA256SUMS` + assert `e1108354…`; checkpoint step/arm vs spec; training parent/donor/replay hashes, gate ledger sha/age/revision, config-vs-spec args; cross-worker checkpoint-copy identity; budget-record files; probe/scoring content for reads.

## Downgrade list

| Audit VERIFIED statement | Downgrade to |
|---|---|
| §1: 41 generations VERIFIED (all checks) | **34 gen/read: VERIFIED (artefact-vs-queue consistency, dataset values pass stronger checks)** — wording “proof of generation in window” → UNVERIFIED. **7 preserve: UNVERIFIED** (records-vs-panel unchecked) |
| §1: 2 smokes VERIFIED | **UNVERIFIED vs spec** (no spec in pack; steps defaulted, parent/seed unasserted, 4.7 GiB not in JSON) |
| §1: “ten distinct checkpoints” | **Correct to 8** (EVIDENCE CONTRADICTS) |
| §2: completed no-reuse VERIFIED | **VERIFIED for input identity** (checkpoint/panel/rev/config equal); **UNVERIFIED for occurrence** (identical-input reuse / copy-in-window indistinguishable) |
| §2: pending reuse branch cannot be taken, VERIFIED | **UNVERIFIED** (snapshot existence only; retry/manual/duplicate-future not covered by tool) |
| §3: 32 pairs VERIFIED | **VERIFIED for recorded equality** (checkpoint hash named, weights, config, record sets, provenance hashes); **UNVERIFIED** for current bundle bytes, audio, panel completeness, raw-side independent provenance |
| §3: 3 pairs “VERIFIED for bytes evaluator loads” | **UNVERIFIED** (pinned transitive imports not in pack; HEAD evaluator also loads neon/hybrid modules not hashed in provenance; only upbn trio shown identical) |
| §3/RECONCILIATION revision count | **Correct:** 7 distinct raw revisions (6 identical), 8 union incl. EMA `c89b99e`; `9a2c9a4` is not an “eighth raw” revision |
| §4: “about three times”; queues empty ~11:00 | **Replace with per-kind ratios above; forecast UNVERIFIED** (plausible range only) |
| §5: holdout + collisions VERIFIED | **UNVERIFIED from pack**; at most ASSERTED for distinct-segment inventories as described |
| §1 promise: trainings audited by same tool when they end | **GAP** — tool records but does not assert parent/seed/config/gate-ledger/checkpoint-window/index-presence |
