# Real allocator audit — worker execution plan (Mac prep, 2026-12-26)

Status: PREPARED ON MAC, NOT YET RUN. Zero SSH/network/GPU used to prepare
this plan. The coordinator executes every command below on a worker.
Nothing here queues training: per `REPLAY_DESIGN.md` §7 (Neon HOLD) the
Stage-0 ka panel enlargement precedes any B-arm training, and per
`CURRICULUM_DESIGN.md` §7.9 allocator feasibility is necessary, not
sufficient (EOS/duration constraints are not enforced by the allocator).

Deliverables produced on Mac:

- `reviews/20261226_night/allocator_audit_prep/VULNERABILITY_TABLE.json`
  — allocator `--vulnerability` input (pure allocator schema
  `{capability: {vuln, min_draws, min_hits, source}}`, 31 entries).
- `reviews/20261226_night/allocator_audit_prep/CONSTRAINTS.json`
  — allocator `--constraints` input (below).

## 1. What the table is (derivation summary)

Capability keys are encoder segment keys (`exposure_audit2.keys()` over
`upbn/phonetics_v2.py`), the only names the allocator can match. Every key
below was validated locally: `keys(k) == [k]`. `keys()` strips `ː`, so
long/geminate variants collapse into their singleton key (noted per entry).
`min_hits` is `null` everywhere: hit-rate floors need holder hit counts
from the worker census (§3, step 2), not invented here.

| tier | rule | entries | m / v |
|---|---|---|---|
| E1 AR measured | `ar_confusion_v2.json` collapsed-ref excess (parent → KAEJ1-D1000 at zero AR replay draws), inclusion excess ≥10 and parent err ≥20. `m = round(639·excess/306)`, `v = 3·excess/127`. Marked-leg floor `m ≥ 60` for {q, ʕ, ħ, ʔ} | a, ʔ, ʕ, ħ, q, u, i, w (8) | a 265, ʔ 125, ʕ/ħ/q 60 (raw 44/33/27, floored), u/w 36, i 23; v 3.0/1.42/0.50/0.38/0.31/0.40/0.26/0.40 |
| C consolidated | measured retained (excess 0, or retention-clean): maintenance floor | ç, χ, ʁ, dˤ (4) | m=15, v=0.3 |
| D conservative default | no paired retention measurement exists locally: `m=60` = 1% of D=6000, 4× consolidated floor, ~1/10 of the measured AR protective budget 639; `v=1.0`. Explicitly a hypothesis (`REPLAY_DESIGN.md` §3.3), labelled in every source string | ɐ̃, ũ, ɾ, ʈ, ɖ, ɳ, ʂ, ǀ, ǃ, ǁ, tʰ, kʰ, tˤ, sˤ, ðˤ, ð, θ, á, à (19) | m=60, v=1.0 |

Anchors: 639 = expected AR draws in the protective KAEJ2AR2 pool
(`6000×360/3381`, `REPLAY_DESIGN.md` §2.2); 306 = D1000 excess errors
(`retention_ar_doses_v1.json`: median dPER +0.0617, FS0 median 0.0000 —
FS0-intact, so the damage is donor interference, not drift). AR dose
response: D250 +88 err / median +.0223, D500 +247 / +.0416, D1000 +306 /
+.0617. With ~639 draws: +0.0000 median, −21 err (`retention_ar_armit_v1.json`).
Per-segment excess (collapsed): a +127, ʔ +60, ʕ +21, ħ +16, w +17, u +17,
q +13, i +11; vowel-dominant overall (VOWEL class +155 of +306).

Σm_c = 1865 ≤ D = 6000 (31%). Σm ≤ D is a warning in the allocator, not a
refusal (capabilities co-occur on rows); refusal follows the greedy result.

Deliberately excluded (worker census candidates, do not add silently):

- `ː` long/geminate keys: inexpressible (`keys("aː")==["a"]`); covered
  collapsed under `a`/`i`/`u`.
- EOS/duration/prosody-tail: no segment key exists; the allocator reports
  them as not enforced (CURRICULUM §7.9). Handled outside the allocator
  by the duration check in step 6. Tone vowels `á`/`à` are the only
  prosody proxies expressible as keys, included at Tier D (measurer
  UNTESTED, floor only).
- Stop ejectives `kʼ pʼ tʼ`: valid keys but zero hull tokens
  (`ATLAS.md` §5; affricates only) — replay cannot protect what it does
  not contain. `zˤ`: carrier (Kabyle) is not in this pool.
- Shared core segments (plain stops/fricatives/nasals, ŋ, ɲ…): ubiquitous,
  minima would saturate trivially; these are the simulator's CORE class.

Pool-language note: the brief's "pv" is the filename prefix
`replay_pvdeespt_trim`, not a language. Recorded replay languages
(`reviews/20261226_armitigation/ka_armit_entries.json`):
en, it, hi, xh, yo, sw, cs, de, es, pt + ar = 11 languages, 3381 rows.

## 2. Constraints (`CONSTRAINTS.json`) and justification

```json
{"speaker_min_per_language": 4, "context_classes_min": 2, "max_pool_rows": null}
```

- `speaker_min_per_language = 4`: allocator/`REPLAY_DESIGN.md` §5 default
  (speakers ≥4). A pool segment carried by one voice confounds host with
  capability (repo rule 3); the AR subsample itself has 62 speakers/360
  rows, so 4 is a weak, cheap floor. It binds only languages *represented*
  in the selected pool — omitted languages are caught by the audit
  comparison (§4), not by this constraint.
- `context_classes_min = 2`: `REPLAY_DESIGN.md` §3.3 subject-to ("each
  critical segment in ≥2 context classes"). Implemented as the declared
  word-position proxy (sole/word_initial/word_medial/word_final; explicit
  `context` field wins) because manifests carry no context annotation.
- `max_pool_rows = null`: no cap from this file; the effective cap is
  `min(constraints, config.max_replay_rows)` = 4000 from the KAEJ config.

Source hashes to verify on the worker before running (repo rule 10;
Mac-side sha256 at prep time — a mismatch means stop and redeploy):

```
2c37a667939aa67b8f6463a55a655a35af6828a7a448e322fcdcf63094461fd9  experiments/prosody/replay_allocator.py
a2146d8d598e26d896acf2be9c4906c4588ecc5293ef8699e4f39eac80491dc9  experiments/prosody/exposure_replay.py
7696d2f82820b374bfeab2d2d82ea7895473632bd6f1ed3940eda60ef2a50fbf  experiments/r9/next/exposure_audit2.py
de73c8d735cd0e071d5bbae8a4172901b9bfd846ad5e29844db3b3f8ba0acb9f  upbn/phonetics_v2.py
```

## 3. Worker commands (exact; run in this order)

All Python goes through `$UPB_STAGE/cpu.sh SCRIPT ARGS`
(`docs/dgx.md`; `UPB_STAGE=$HOME/fable-upb-staging`, `config/standalone.env.example`).
Deploy the two Mac input files identically on both workers first
(symmetric deployment, repo rule 11; `$WORKER` = `dgx` or `dgx2`):

```
scp reviews/20261226_night/allocator_audit_prep/VULNERABILITY_TABLE.json \
    reviews/20261226_night/allocator_audit_prep/CONSTRAINTS.json \
    $WORKER:~/upb-runtime/staging-ka1/allocator_audit_inputs/
```

Step 0 — pin environment, files, config (stop on any mismatch):

```
export UPB_STAGE=${UPB_STAGE:-$HOME/fable-upb-staging}
test -x "$UPB_STAGE/cpu.sh" || { echo "STOP: $UPB_STAGE/cpu.sh missing"; exit 1; }
cd ~/upb && git status --short
sha256sum experiments/prosody/replay_allocator.py experiments/prosody/exposure_replay.py \
          experiments/r9/next/exposure_audit2.py upbn/phonetics_v2.py
CAND=$HOME/upb-runtime/staging-ka1/replay_plusar.jsonl
wc -l "$CAND"    # expect 3381 (3021 anchor + 360 AR)
CFG=$(find $HOME/upb-runtime/exp/nc1/KAEJ2AR2-S23 -name config.json | head -1)
echo "CFG=$CFG"  # expect .../KAEJ2AR2-S23/train/config.json (steps=1000)
OUT=$HOME/upb-runtime/staging-ka1/allocator_audit_20261226; mkdir -p "$OUT"
cp ~/upb-runtime/staging-ka1/allocator_audit_inputs/{VULNERABILITY_TABLE.json,CONSTRAINTS.json} "$OUT/"
sha256sum "$CAND" "$CFG" "$OUT/VULNERABILITY_TABLE.json" "$OUT/CONSTRAINTS.json" | tee "$OUT/input_sha256.txt"
```

Step 1 — config/D assertion (writes `$OUT/config_check.json`; expect
steps=1000, batch=8, donor_share=0.25, max_replay_rows=4000, D=6000,
replay_languages = the 11 recorded languages; STOP if D≠6000 — every
minimum in the table is denominated in draws at D=6000):

```
$UPB_STAGE/cpu.sh ~/upb/reviews/20261226_night/allocator_audit_prep/config_check.py "$CFG" "$OUT/config_check.json"
```

(`config_check.py` ships with this prep in `allocator_audit_prep/`; Mac-tested
on a synthetic config: exit 0, D=6000.)

Step 2 — holder census (writes `$OUT/census.json`: holders/hits per
capability, per-language holder languages, sole-carrier map, rows per
language, `duration` field presence). Decision: any capability with
0 holders in the full candidate manifest is an UNKNOWN-CAPABILITY defect
(spelling variant? absent carrier?). Record it in the audit addendum;
the allocator run in step 3 then uses a table copy **without** that entry
(`VULNERABILITY_TABLE_AUDITED.json`, diff recorded) — never silently
relaxed, and the 0-holder finding is reported as a result, not hidden.

```
$UPB_STAGE/cpu.sh ~/upb/reviews/20261226_night/allocator_audit_prep/census.py \
  "$CAND" "$OUT/VULNERABILITY_TABLE.json" "$OUT/census.json"
```

Step 3 — allocator (exit 0 = feasible, pool written; 1 = infeasible,
report with deficits, no pool; 2 = usage error, nothing written):

```
$UPB_STAGE/cpu.sh ~/upb/experiments/prosody/replay_allocator.py \
  --candidates "$CAND" --config "$CFG" \
  --vulnerability "$OUT/VULNERABILITY_TABLE.json" \
  --constraints "$OUT/CONSTRAINTS.json" \
  --out-pool "$OUT/pool_allocator.jsonl" \
  --out-report "$OUT/report_allocator.json"; echo "allocator exit=$?"
```

Step 4 — proportional baseline (= the S72-10/KAEJ2AR2 pool itself: the
full 3381-row candidate file) and allocator-pool cross-check, both via
`exposure_replay.py` EXPECTED at the same config (matched D by construction):

```
$UPB_STAGE/cpu.sh ~/upb/experiments/prosody/exposure_replay.py \
  --config "$CFG" --replay plusar="$CAND" \
  --out "$OUT/exposure_proportional.json" --md "$OUT/exposure_proportional.md"
$UPB_STAGE/cpu.sh ~/upb/experiments/prosody/exposure_replay.py \
  --config "$CFG" --replay allocator="$OUT/pool_allocator.jsonl" \
  --out "$OUT/exposure_allocatorpool.json"
```

§5(d) acceptance: exposure_replay EXPECTED numbers on the allocator pool
must reproduce the allocator report's `expected_draws`/`expected_hits`
exactly. Any mismatch → audit verdict PROVISIONAL/invalid, stop.

Step 5 — uniform baseline (equal rows per language, smallest k that
satisfies all minima + speaker/context constraints under the same table;
k swept 1..⌊4000/11⌋; within-language order = speaker round-robin, then
filename — deterministic, stated here so the pool is reproducible):

```
$UPB_STAGE/cpu.sh ~/upb/reviews/20261226_night/allocator_audit_prep/uniform_pool.py \
  "$CAND" "$CFG" "$OUT/VULNERABILITY_TABLE.json" "$OUT/CONSTRAINTS.json" \
  "$OUT/pool_uniform.jsonl" "$OUT/report_uniform.json"
$UPB_STAGE/cpu.sh ~/upb/experiments/prosody/exposure_replay.py \
  --config "$CFG" --replay uniform="$OUT/pool_uniform.jsonl" \
  --out "$OUT/exposure_uniform.json"
```

Step 6 — frame-share divergence + repetition + duration quantiles
(needs the manifest `duration` field — census step 2 verifies presence;
`REPLAY_DESIGN.md` §5 records `replay_plusar.jsonl` rows carry `duration`.
If the field is absent, this step reports `duration_field_missing` and
the audit proceeds on row shares only, recorded as a limitation, never
imputed). Pools: proportional (candidates), allocator, uniform:

```
$UPB_STAGE/cpu.sh ~/upb/reviews/20261226_night/allocator_audit_prep/frame_check.py \
  "$CFG" "$OUT/VULNERABILITY_TABLE.json" "$OUT/frame_check.json" \
  "$CAND" "$OUT/pool_allocator.jsonl" "$OUT/pool_uniform.jsonl"
```

For each pool it reports, per capability and per language:
`row_share = holders/|P|`, `frame_share = Σduration(holders)/Σduration(P)`,
`divergence = frame_share − row_share`; duration quantiles p10/p50/p90;
and repetition factor = expected passes per row = `D/|P|` (S72-10 pool:
6000/3381 = 1.77; the B1 180-row AR confound was ~3.0 epochs).

Step 7 — comparison table (coordinator builds from the four reports +
frame_check.json): one row per capability × {min_draws, allocator E[draws],
proportional E[draws], uniform E[draws], ratios to minimum}; per-language
rows/draws for the three pools; languages omitted by each non-proportional
pool; epochs/row; max |frame divergence| per pool. Before any training
use, the allocator pool must additionally pass `exposure_contract.py`
pre-train (run its `--help` first; validity gate, separate from minima).

## 4. Decision rules — what counts as an informative training config

The audit compares three pools at matched D=6000 (same config): allocator,
proportional (= S72-10 pool, 3381 rows), uniform. **Informative** means the
comparison can change a training decision; the allocator pool qualifies as
a *training-pool candidate* only if ALL of (a)–(f) hold. Any failure is
recorded verbatim; the pool may still be diagnostic-only.

- (a) Allocator `feasible: true` (exit 0) **and** step-4 cross-check exact
  (§5d). Infeasible with named binding deficits is itself an informative
  result (which constraint binds: cap 4000, holders, speakers, contexts).
- (b) No omitted language that is sole carrier (census) of any Tier-E1/D
  capability with holders > 0. (Omission zeroes that capability's draws —
  the exact S72-07 zero-AR failure.) Omission of a language carrying only
  Tier-C caps requires explicit coordinator acceptance, recorded.
- (c) AR expected draws (per-language, allocator report) ≥ 575
  (= 0.9 × the measured-protective 639 at this D; tolerance pre-registered
  here, not fitted after seeing the result).
- (d) Frame divergence: max |frame_share − row_share| over Tier-E1
  capabilities ≤ 0.05 share points, and (if computed) allocator-pool
  duration p50 ≥ 0.8 × proportional-pool p50. (EOS-proxy guard, §3.3:
  vulnerability-weighted selection must not silently narrow the duration
  distribution; downstream EOS cap gate ≤0.02 unchanged.)
- (e) Repetition factor D/|P| ≤ 3.0 expected passes/row (S72-10: 1.77;
  B1's 180-row AR subset ~3.0 was already flagged as a confound,
  `REPLAY_DESIGN.md` §7.4). Above 3.0 the pool is a repetition experiment,
  not a replay pool — separate preregistration required.
- (f) Pool passes `exposure_contract.py` pre-train (validity + cap
  simulation), separate from minima.

Reading against S72-10 (the proportional pool is the incumbent):

- Allocator feasible + proportional fails ≥1 Tier-E1/D minimum →
  minima discriminate; allocator pool is the informative alternative
  (subject to (a)–(f)).
- Both feasible → floors non-binding at D=6000 (recorded; options are a
  tighter Tier-D floor in a *new* table revision or accepting S72-10 —
  never a silent mid-audit relaxation).
- Allocator infeasible, proportional feasible → table/candidate mismatch
  (check census holders_needed column first); the audit's product is the
  deficit list, which reprices `m_c` for the frontier preregistration.
- Uniform feasible at small k with repetition ≤3 → cheapest protective
  pool; still bound by (b)–(f).

No outcome here is a training GO: Stage-0 panel enlargement
(`REPLAY_DESIGN.md` §7.1) and a preregistration with Neon review still
gate any GPU use, and G-replay treats feasibility as necessary only.

## 5. NOT verified

1. Worker-side facts (zero SSH in this prep): `replay_plusar.jsonl`
   presence/row count/`duration` field, KAEJ2AR2 `config.json` exact path
   and fields, `$UPB_STAGE/cpu.sh` presence, deployed script hashes,
   holder counts per capability (incl. `dˤ` spelling risk, clicks/
   retroflex holder sufficiency at m=60). Census step 2 exists precisely
   to measure these before the allocator run.
2. Whether the S72-10 pool itself satisfies this table (calibration) —
   unknown until step 4 executes; minima for Tier D are hypotheses.
3. Snippet correctness beyond Mac synthetic tests: `config_check.py`,
   `census.py`, `uniform_pool.py`, `frame_check.py` were executed locally
   on a 14-row synthetic manifest + fake config (config_check exit 0;
   census found 23 zero-holder caps by construction; uniform exit 1 and
   allocator exit 1 fail-closed with no pool written, as designed;
   frame_check computed divergence/epochs). Not run on real manifests.
4. Frame-vs-row protection locus (draws/frames/epochs threshold),
   EOS/duration pool effects, and stratification — open per
   `REPLAY_DESIGN.md` §6; this audit measures divergence, it does not
   settle the locus.
5. Atlas grades quoted (`ATLAS.md` §§1–5) are Mac-local records; per its
   own register, worker-side re-checks (TODO-COORDINATOR items) remain
   open and are not upgraded here.

