# Kabyle h -> ħ twin confusion: diagnosis and matched fix (worker B, 2026-12-04 night)

Unattended agent session on worker B (`ssh dgx2`), host time 04:10 -> see §6. Evidence = phone-recogniser-aligned
hidden-state probes only; **no listening anywhere**. Paths are under `~/fable-upb-staging/` on worker B unless a full path
is given. New files only: `regression/kab_twin/`, `run/kab1c/`; nothing existing was edited, nothing deleted, nothing
pushed or published. Findings (a)-(c) were written to `regression/kab_twin/FINDINGS_before_fix.txt` before the fix was
queued.

## 1. Diagnosis (CPU, existing files only)

Tools (new): `regression/kab_twin/exposure.py` (token counts per role / language, `exposure_kab1b.json`),
`regression/kab_twin/h_tokens.py` (per-token dump of the SAME ħ|h probe, same layer-12 label-independent timing, same
scorer logic as `kab_probe_score.py`, extended to every language; `tok_eval1.jsonl` = K1-kab1b-eval-1 real references +
base + lora1500 + lora4000, `tok_eval2.jsonl` = K1-kab1b-eval-2 lora4000 + replay4000), `regression/kab_twin/analyse.py`
(`analysis.json`).

**(a) Is the h cell credible?** Yes, but it is small. The cell is not an evaluator artefact.
- Size: "44 items" = 22 sentences x 2 seeds, 24 h tokens, 21 speakers, 22 word types (only *ahat* and *yelhan* occur
  twice). It is not dominated by a few words or speakers. Leaving out each word in turn, the rise base -> lora4000 stays
  between +.16 and +.28 (all-word value +.23). Paired per token from base to lora4000: 15 tokens go not-ħ -> ħ and
  4 go ħ -> not-ħ (14 / 15 unchanged).
- Labels: on the REAL recordings of the same sentences, h is judged ħ for 2 of 24 tokens (.083, median probe score
  -10.4; real ħ +12.7). Both exceptions sit in an emphatic context (*ṛehneɣ* rˤəhnəʁ, *tlehhuḍ* θləhːuðˤ), which fits
  coarticulation. One clear G2P label error: the name *chafaa* -> ʃhafaː (French "ch" read as ʃ + h). So the rule-derived
  h is genuinely [h] in 22-23 of 24 tokens. The calibration-set rate (~.08-.10) is reproduced on these exact items.
- Base rate .40: Mixed23 makes **no h/ħ distinction** in Kabyle (h .396, ħ .366; mean scores -2.8 / -1.7). It produces
  one fricative that the probe places near its boundary. The .40 therefore does not show that the base knew ħ and
  confused h with it. It is the reference state, and real h (-9.5) is far below it.
- Adapter: lora4000 ħ .977 (mean +11.1, close to real speech), h .625 (mean +1.5; lora1500 .562 / +0.5). The adapter
  moves plain h TOWARD ħ instead of away from the undifferentiated base. The replay-only control (same 4000 steps, no
  Kabyle rows) leaves h at .40 (= base), so the drift comes from the Kabyle target training. eval-1 and eval-2 lora4000
  give the same rate (.625; mean +1.55 / +1.62).
- Conclusion: the twin cell's labels and base rate do not make it unreliable. The FAIL is a credible probe finding
  (power is limited: 22 sentences). **No evaluator repair and no new rule version was made.** The frozen rule (sha
  dd3d752c) and tonight's FAIL stand unchanged. A possible later improvement, not done: score all 60 h-bearing eval rows
  (ITEMS=120 reaches only 22 of them) and drop the *chafaa* label error. That would be a new rule or evaluation version
  decided before any K2 readout, so it is NOT applied to K2.

**(b) Exposure (`regression/kab_twin/exposure_kab1b.json`).**
- Fed Kabyle rows (train_target + train_twin, 6,194 rows): h 476 tokens (450 rows, 111 + 195 word types) vs ħ 1,707
  (1 : 3.6).
- Kabyle rows never fed: 3,599 training rows not in the plan (2,657 without ð/ðˤ + 942 dropped for a reserved novel word),
  plus 448 eval-manifest rows not in eval roles. Together they hold only 255 h vs 1,312 ħ (1 : 5): **feeding them
  unweighted would not balance h**. Only 148 of them are eligible: no reserved novel word, not an eval row, not an eval
  speaker.
- Replay rows (1,407, 23 languages) hold ~860 h tokens (ko 244, hi 157, nl 83, de 78, et 57, ha 56, am 45, en 29 ...).
  With the 50/50 batch split, the model already sees ~2.4 replay h per step vs ~0.3 Kabyle h and ~1.1 ħ. Kabyle h
  drifts all the same, so the confusion is specific to the Kabyle context, and **more replay h is not the justified
  lever**.

**(c) Leak into the replay languages' h (EXPLORATORY: the ħ|h probe is validated on Kabyle speech only, and it does not
transfer cleanly. On real speech it calls de h ħ .71, nl .50, hi .00, so per-language rates are not meaningful).** It is
paired on the same 120 replay items (12 languages with scorable h, 144 tokens, 74 items; real speech .222):
base .326 [.22, .43] -> lora1500 .340 -> lora4000 .347 [.25, .44] (eval-2 identical). Mean score goes -2.21 -> -2.55,
i.e. slightly AWAY from ħ. replay4000 gives .248. **No leak of the new category into the old languages' h is visible**
with this (unvalidated) instrument. Per language the token counts are 2-46, so no per-language claim is made.

## 2. Fix chosen and why

One arm, **K2 = K1 with h-balanced Kabyle exposure** (`run/kab1c`, built by `regression/kab_twin/mk_kab1c.py`).
Rationale: the drift is Kabyle-specific and grows with steps while h is under-drawn relative to ħ in the target pool.
The direct counter-signal is more correctly labelled Kabyle h in the same voices and contexts.
- The only change: every h-bearing Kabyle row has weight K = 3 in the target pool. The 450 fed h rows get 2 extra
  entries each. The 148 eligible never-fed h rows (86 speakers) get 3 entries each. In total, 1,344 entries are
  appended to `train_twin`; the trainer samples train_target + train_twin uniformly and reads only
  filename / language / speaker / text. Duplicate entries follow the `mk_cum.py` "joint" precedent. Their origin is
  listed in `run/kab1c/selection.json`. K is the smallest value giving h >= 0.8 x ħ, capped at 4 to limit memorisation
  of single rows.
- Effect on draw-weighted pool tokens: h 476 -> 1,896, ħ 1,707 -> 2,107 (h:ħ 0.28 -> 0.90). Pool 6,194 -> 7,538
  entries. ðˤ share per draw .322 -> .309 and q .313 -> .317: other targets are almost undiluted.
- Matched to K1: train_target, train_replay (corrected), every eval role, spec, seed 20261201, 4000 steps, lora arm,
  `jobs/r1_nl_train.sh` with `UPB_TRIM_SILENCE=0.10,0.15`. `train.jsonl` / `eval.jsonl` are byte copies of kab1b's.
  The evaluation uses the identical items and seeds (ITEMS=120).
- Checks done: contract checks in mk_kab1c.py (no eval filename or speaker in training, no reserved novel word, every
  role row in its manifest, no Kabyle row in replay) -> plan status PASS. STIT preflight `run/kab1c`: rc 0, WARNING (5 eval
  rows share a transcript with a training row; inherited from kab1b's manifests). CPU dry runs (`train_r1.py --dry-run
  --device cpu`, 24 + 24 rows) on the real plan and on a dry-run-only copy that puts the extra entries first
  (`regression/kab_twin/dryrun_plan_extras_first.json`, so the cache really loads them): both DRY_RUN_OK, step-0 parity
  0.0, restoration PASS. Frozen sha256 of plan / manifests: `regression/kab_twin/kab1c_FROZEN_sha256.txt`
  (plan b023c655…). The wrapper's failure path was tested by hand (bad sha -> PREFLIGHT_FAILED).
- Not chosen: more replay h (see b), feeding never-fed rows unweighted (does not balance), and a second arm. The
  existing K1 lora1500 (h +.17, INCONCLUSIVE) is a cheaper fallback already on disk. Only one arm fits the 2 GPU-h cap
  with a full readout.

## 3. Queue (worker B `persistent_dgx2.json`, appended with `/tmp/qadd.py`, entries `regression/kab_twin/entries_k2.json`)

Appended after the existing chain. The queue prefix was unchanged at append time (copy in
`regression/kab_twin/queue_before_append.json`).

| id | depends (allow) | what | pass / fail statuses | est. GPU |
|---|---|---|---|---|
| K2-kab1c-lora | AGK2 (any terminal) | `regression/kab_twin/k2_train.sh`: CPU preflights (plan sha, plan PASS, STIT preflight) -> unchanged `jobs/r1_nl_train.sh` (GPU dry-run preflight, lora 4000) | COMPLETE / PREFLIGHT_FAILED | ~36 min (K1: 2,018 s wall; +~1 min caching the extra entries) |
| K2-kab1c-eval | K2-kab1c-lora (PASS) | `jobs/ta2_eval.sh` NL=run/kab1c ITEMS=120, base + c4000 + c1500 (1-item preflight in job) | PARTIAL, COMPLETE, PASS / PREFLIGHT_FAILED | ~37 min (K1-eval-1 with 4 models 2,881 s) |
| GK3-kab1c-gate | K2-kab1c-eval (PASS, INCONCLUSIVE) | `jobs/preserve_gate.sh … kab c4000 c1500` + detached Kabyle probe scoring | PASS / FAIL | CPU |
| AGK3-kab1c-c4000-fullgate | GK3 (any terminal) | `WAIT_S=9000 jobs/adapt_gate.sh … K2-kab1c-eval kab c4000 c1500`, frozen rule | PASS / FAIL | CPU |
| K2-kab1c-costs | AGK3 (any terminal) | `regression/kab_twin/k2_costs.py`: actual GPU seconds (train loop, job walls, generation s) + h / ħ cells next to K1 -> `regression/kab_twin/k2_costs.{json,txt}` | COMPLETE | CPU |

Estimated GPU ≈ 1.2 h (≤ 2 h cap). The actual seconds are written by K2-kab1c-costs (NOT yet measured). Expected
timeline (worker picks the first runnable entry in order): AG11 running since 03:28 UTC (it may wait up to 2.5 h for the
Tamil probe file), then AGTA-select, AGK2, then K2 train. K2 should start around 04:30 UTC at the earliest and AGK3
should finish around 06:30-07:00 UTC; the probe scoring is the long CPU step. Decision power: with 22 h sentences, a
PASS on 5a needs the c4000 h rate to fall to about .30 or less (base .40, real .08). A partial fix will most likely read
INCONCLUSIVE, not PASS.

## 4. Rebinding the cumulative chain (owner decision, NOT done)

A dependency edit alone is NOT enough. The cumulative chain is bound to K1 in three places:
1. Queue entry `CUM-prep`, `"depends"` -> `["AGTA-select-fullgate", "AGK3-kab1c-c4000-fullgate"]` (**the one-line
   queue change**, effective only together with 2 and 3).
2. `regression/cumulative/cum_jobs.sh` line 16: `AK=$(latest AGK2-kab1b-lora4000-fullgate)` -> `AK=$(latest AGK3-kab1c-c4000-fullgate)`.
   Otherwise prep reads AGK2's FAIL and writes PREFLIGHT_FAILED.
3. The CUM-* Kabyle stages are built from `run/kab1b` (`mk_cum.py` line 27 `KB = S / "run/kab1b"`) and use K1 lora4000
   as `kab_orig`. If K2 is what passes, the arms must be rebuilt from `run/kab1c` into a NEW directory (e.g.
   `run/cum_tk2`, not over `run/cum_tk`), or the cumulative runs reintroduce the h drift.
Recommended: approve 1 + 2 only together with a rebuilt cum_tk2. None of this was done.

## 5. NOT VERIFIED / limitations

- No listening. Every statement is a probe / recogniser readout. The h cell has 22 sentences, and its interval is
  wide.
- (c) uses a probe calibrated on Kabyle speech only, which does not transfer to other languages (real de h judged ħ
  .71). The replay leak readout is EXPLORATORY: "no leak visible" is not evidence of absence.
- One h label error (*chafaa*) and two emphatic-context h tokens remain in the frozen cell. Kept as is.
- K2's effect on h, on the acquired contrasts (ħ, ðˤ, q, zˤ, sˤ) and on content preservation is NOT VERIFIED (nothing
  has run on GPU yet).
- Row-weighting with duplicates may overfit the 598 h rows. The c1500 checkpoint is read too, to see the trajectory.
- Whether the K2 chain starts on time depends on AG11 / AGTA-select / AGK2 ahead of it. Queue placement was verified;
  the start is NOT VERIFIED.
- Kabyle G2P primary sources are still unread (inherited caveat); the h mapping is one letter -> one phone.

## 6. State at the end of the session

Host time 03:34 UTC. Queue on worker B: B11-ta3-eval done, G11 PASS, AG11 RUNNING (03:28 UTC), then AGTA-select ->
AGK2 (expected FAIL, as previewed) -> CUM-* stay PENDING -> **K2-kab1c-lora -> K2-kab1c-eval -> GK3 -> AGK3 ->
K2-kab1c-costs** PENDING in order. No CPU processes of this session are left running. No waiter remains.
Files (all new): `regression/kab_twin/` (exposure.py, h_tokens.py, analyse.py, mk_kab1c.py, k2_train.sh, k2_costs.py,
mk_entries.py, entries_k2.json, FINDINGS_before_fix.txt, tok_eval1/2.jsonl, analysis.json, exposure_kab1b.json,
stit_preflight_kab1c/, dry_real/, dry_extras/, test_pf/, kab1c_FROZEN_sha256.txt, queue_before_append.json),
`run/kab1c/` (plan.json, selection.json, manifest copies).
