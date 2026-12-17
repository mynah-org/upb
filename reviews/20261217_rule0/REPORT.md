# Rule-0 in-pool DE diagnostic — entry draft + preflight (2026-12-17)

**Status: DRAFT ONLY. Nothing queued, no GPU used, no queue file touched.**
Per `docs/SUPERVISED_TRACK.md` §46 the diagnostic fires only if SEQDISTNULL
and SEQZ1 both stall; that condition was not evaluated here. CPU-only
preparation on dgx (`spark-950f`, 2026-12-17 21:36–21:42 UTC): inspection and
sample build via `$UPB_STAGE/cpu.sh`, writes only to
`~/upb-runtime/staging-rule0/` on dgx and to this directory locally.

## Load-bearing finding (read before queueing anything)

**The DE slice of `seqrep_replay/replay_mixed.jsonl` was never trained on by
SEQDIST-S11 (nor SEQREP/SEQANCH/SEQDISTNULL).** MEASURED, three independent
sides agree:

- `upbn/acquire3.py:89` default `--replay-languages "en,it,hi,xh,yo,sw,cs"`
  (no `de`); `:512-513` filters the replay manifest to that set
  (`replay_raw = T.filtered(read_manifest(...), replay_langs)`). The SEQDIST
  entry command passes no `--replay-languages`.
- SEQDIST-S11 `train/config.json`: `replay_rows: 2099`,
  `replay_rows_by_language` = cs 340 / en 327 / hi 284 / it 373 / sw 360 /
  xh 70 / yo 345 — **no `de` key**; `manifests_sha256` for
  `replay_mixed.jsonl` = `ebbbd45f…` (the current file, sha verified here).
  File counts: 2824 lines = 2100 non-DE + 724 DE; 2824 − 724 = 2100, config
  2099 (one `it` row additionally excluded by trainer admission).
- Identical config values (`replay_rows: 2099`, same by-language table) in
  SEQREP-S11, SEQANCH-S11, SEQDISTNULL-S11 train configs on dgx.

Consequences the coordinator must weigh (interpretation: INCONCLUSIVE until
re-decided; the counts themselves are MEASURED):

1. §37's design ("30% DE capability pool" in replay) did not take effect in
   the arms as trained: DE replay share was 0%, as in the §34 SEQ control.
   The velocity/EOS/`z` anchors were applied on drawn replay rows only —
   the seven parent languages, never DE rows. Statements in prior reports
   to the effect "replay includes DE capability rows" (e.g. SEQDIST report
   arm table) are inaccurate for the trained arms; the measured eval-panel
   DE deltas themselves are unaffected. Causal re-attribution of the
   SEQDIST-vs-control gain is **not** done here.
2. §46's Rule-0 wording presupposes "the in-pool DE rows the anchor actually
   trains on". No DE row was anchor-trained in the SEQ step, so the §46
   decision mapping (in-pool Δ <+0.005 ⇒ broadened DE replay; ≥+0.010 ⇒
   per-language anchor screen) does not apply to this sample as written.
   The draft below is built exactly as tasked (DE slice of the replay
   manifest); whether to queue it as-is, re-stratify it, or first fix
   `--replay-languages` in a new screen is a coordinator/Neon decision.
   This report does not silently redesign the sample.

## 1. Replay DE slice inspection (MEASURED, `inspect_rule0.py` → `inspect.json`)

Source `~/upb-runtime/exp/s1/seqrep_replay/replay_mixed.jsonl`,
sha256 `ebbbd45fe51f4aa0fb6d9ff3eb8ed34fb395dc18f90994be495beeef5a787f6f`,
2824 rows: cs 340, **de 724**, en 327, hi 284, it 374, sw 360, xh 70, yo 345.

DE rows (724 lines):

| property | measured value |
|---|---|
| fields present on all rows | filename, audio, ipa, language, duration, speaker, split (`"train"`) |
| `prompt_audio` | **absent on 724/724** |
| `self_prompt` | absent on 724/724 |
| filenames | 484 unique, **240 duplicate lines** (builder check: all 240 duplicates byte-identical rows to their first occurrence) |
| audio files exist | 724/724 |
| duration | min 10.01 s, max 20.0 s, mean 14.513 s, median 14.315 s; 0 rows >30 s |
| speakers | 48 (`de-<reader>`), 9–24 rows each (counting duplicate lines) |
| rows with `ç` in IPA | 656/724 |
| rows with ≥1 same-speaker mate (diff audio, diff IPA) in the DE slice | 724/724 |

Overlap of the DE slice with `de_dose` pools (filename = audio = IPA overlap
in every case below):

| pool | rows | filename overlap | speaker overlap |
|---|---|---|---|
| R1 (DEACQ donor) | 240 | **240/240** | 24 |
| R2 | 484 | **484/484** (the slice's 484 unique filenames) | 48 |
| P1 | 243 | 44 | 24 |
| P2 | 475 | 80 | 48 |
| dev | 21 | 0 | 0 |
| eval / eval_manifest (DE500 panel) | 100 | **0** | **0** |

So the DE slice, deduplicated, is exactly the R2 pool (484 rows), with the
240 R1 rows present a second time as duplicate lines. Provenance reading
(INFERRED, not verified — no builder script for `seqrep_replay` was found in
this repo; §37 describes the intended construction): slice ≈ R2 ∪ R1×2.
DEACQ-S11's donor manifest was `de_dose/R1.jsonl` (240 rows; train config
`donor_manifest`, `donor_rows: 240`), so the parent trained on the R1 subset
only; R2∖R1 rows are DE-slice rows the parent did not train on as donor.

## 2. Generation feasibility from these rows

Harness path (DE500 precedent, e.g. `SEQDISTZ_R1_ENTRIES_20261217.json`):
`run.sh gen` → `standalone/run_generate.sh` → pinned evaluator `0e369e6`
(sha `e1108354…`, verified on dgx in
`~/upb-runtime/pinned/eval_0e369e6…/eval_upb_native.py`) with upbn rev
`e58f996`, cfg=2, seed 11; `UPB_GENERATE_LANGUAGES=de`.

Evaluator row contract (pinned file, lines 91–155 checked on dgx):
`choose_rows` keeps `language=de`, `duration ∈ [0,30]` (run_generate passes
`--min-seconds 0 --max-seconds 30`), orders by `sha256(filename)`;
`assign_prompts` uses the row's `prompt_audio` if admissible, else — only
for `no_prompt_audio` — assigns a same-speaker mate **from the manifest
passed in** (pool = the sample file itself), skipping rows with no mate.
Scoring (`prepare_recognition_input.py`, sha `96287c1b…` on dgx) joins
generation records back to the generation's `eval_manifest.jsonl` by
filename and takes reference `audio`/`ipa`/`language` from there.

Verdict: **generation from verbatim DE-slice rows is possible but not
100-row-safe** — with `prompt_audio` absent everywhere, prompts would be
mates drawn from the 100-row sample pool alone, and any sampled speaker
with a single row in the sample would be skipped (records < 100). The
sample builder therefore resolves each prompt deterministically from the
full DE slice (next section), mirroring how `de_dose/eval_manifest.jsonl`
was built for DE500 (explicit independent prompt from another utterance of
the same reader) and replicating the evaluator's mate rule exactly
(mates sorted by filename; index `int(sha256(filename),16) % len(mates)`).

## 3. Deterministic sample (MEASURED output, `build_rule0_sample.py`)

Rule (no RNG): eligible DE rows = language `de`; filename/audio/ipa/speaker
present; duration present ∈ [0,30]; audio exists; first occurrence of each
filename in file order; ≥1 same-speaker mate in the full DE slice with
existing audio, different audio (realpath) and different IPA. Sort eligible
rows by `sha256(filename)` hex ascending (tie-break filename — the same key
the trainer's `order_key` and the evaluator's `choose_rows` use), take
first 100. Exclusion order in code: missing field → duplicate filename →
duration → audio missing → no mate.

Result on dgx (`~/upb-runtime/staging-rule0/rule0_de100.jsonl`, copy in this
directory):

- sha256 `8218105f8e45290b4b845fd8e2711e35f9dae2d6510b6f9f8300a6edbc61442f`,
  100 rows, 100 unique filenames, 43 speakers.
- Eligible pool 484 (= unique DE filenames); excluded: 240 duplicate lines,
  nothing else (all durations/audio/mates pass — consistent with §1).
- First by hash `de__4542_2098_000031`, last `de__3244_1614_000091`.
- Durations: 10.06–19.99 s, mean 14.318 s, total 1431.8 s (DE500 panel:
  1171.7 s, 10.0–13.99 s — same harness duration class).
- Parent-trained stratum: **50 sample rows in R1** (parent donor pool),
  50 not in R1. 91/100 rows contain `ç` in IPA.
- Each row = replay row verbatim + one added field `prompt_audio`
  (deterministic mate from the 724-row slice). Independent verifier
  (`verify_rule0_sample.py` → `verify.json`, rc 0): filename set equals
  first-100-unique-by-sha256 recomputed from the source; all audio/prompt
  files exist; prompt ≠ target; prompt speaker = row speaker; prompt IPA
  ≠ target IPA; all `de`, durations ∈ [0,30]; zero overlap with
  `eval_manifest` by construction of the pools (§1).

Local copy sha256 matches the dgx original (`8218105f…`, checked both sides).

## 4. Queue entry draft (`RULE0_ENTRIES_20261217.json`, 4 entries, NOT queued)

Arms follow `run.sh` EMA convention (`UPB_GEN_WEIGHTS=ema` ⇔ arm ends
`-EMA`); panel name `rule0de100` ⇒ generation dir `gen_rule0de100`
(`run.sh:53` `D="$X/$ARM/gen_$PN"`) — this is the rule the old
`gen_fr500e` expect bug violated. Every `expect` path in the draft uses
`gen_rule0de100` (grep: 8 occurrences, 0× `gen_fr500e`); SCORE paths equal
the GEN output dirs; SCORE `depends` point at their GEN ids.

| id | arm → ckpt (EMA) | expect highlights |
|---|---|---|
| `SA-E1-DGX-RULE0-DEACQ-GEN` | `RULE0DEACQ-EMA` → `DEACQ-S11/train/checkpoint_000500.pt` sha `540bfcdb…` | gen_rule0de100 results COMPLETE records 100; provenance; 100 wavs |
| `SA-E1-DGX-RULE0-DEACQ-SCORE` | preserve_score on above | depends DEACQ-GEN; `RULE0DEACQ-EMA_preserve/` 4 scored files |
| `SA-E1-DGX-RULE0-SEQDIST-GEN` | `RULE0SEQDIST-EMA` → `SEQDIST-S11/train/checkpoint_000500.pt` sha `58af13ac…` | same shape, SEQDIST arm dir |
| `SA-E1-DGX-RULE0-SEQDIST-SCORE` | preserve_score on above | depends SEQDIST-GEN |

Command/env mirror the corrected DE500 pattern (`SEQDISTZ_R1`):
`UPB_STAGE_ESTIMATE_H=0.3 UPB_EVAL_UPBN_REV=e58f996
UPB_GENERATE_LANGUAGES=de UPB_GEN_WEIGHTS=ema`, rev arg `e58f996`,
manifest `/home/gabriele/upb-runtime/staging-rule0/rule0_de100.jsonl`;
GEN timeout 7200 s / `gpu_h` 0.3 each, SCORE 3600 s / 0.0 (declared total
0.6 GPU-h; §46's "~0.3 GPU-h" appears to be the per-arm DE500-style figure —
coordinator sets the number at queue time). Both checkpoint files verified
present on dgx with the shas above; neither RULE0 arm directory exists yet
(rerun-safety: `run.sh gen` would reuse a completed dir — irrelevant now,
relevant if the coordinator re-queues after a partial attempt). Deployed
worker script hashes equal local HEAD (`d49502a3…`): run.sh `6b1915d1…`,
preserve_score.sh `d23ad76b…`, entry_preflight.py `4b131e1b…`,
paired_recognition.py `d34bebee…`.

**Manifest durability warning:** the draft references the manifest under
`~/upb-runtime/staging-rule0/` (per tasking: not `exp/s1`). Before any
queueing, re-verify sha `8218105f…` there (a later `run_generate` provenance
file also records the panel sha), or copy it to a durable path and update
the entry commands + re-preflight.

### Preflight (MEASURED)

Fresh queue snapshot: `cp` of dgx `queues/standalone.json` at 21:38:26 UTC
→ staging `queue_snapshot.json`, sha `7a0d8af2…` (identical to live file at
copy instant), 806 entries (512 PASS / 4 PENDING / 1 RUNNING / …), zero
`RULE0` ids, zero `gen_rule0de100`/`rule0_de100` references
(`queue_snapshot_info.py` → `queue_info.json`).

- **On dgx** (authoritative; manifest resolvable there):
  `$UPB_STAGE/cpu.sh ~/upb/experiments/nc1/entry_preflight.py
  RULE0_ENTRIES_20261217.json --queue queue_snapshot.json --home /home/gabriele`
  → `{"ok": true, "errors": [], "warnings": [], "checked": 4}`, rc 0
  (`preflight.json`). No warnings ⇒ cardinality 100×1 seed verified against
  the staged manifest, GEN↔SCORE correspondence and cfg2 condition pass.
- **Local cross-check** (dev machine, pure stdlib, no queue): ok, with the
  two expected `cardinality unverified` warnings (manifest exists only on
  dgx) — rc 0.
- **Mutation checks** (local, on copies): (a) SCORE path mutated to
  `gen_fr500e` → preflight rc 1, `gen_score_correspondence` error — caught.
  (b) GEN *expect* results path mutated to `gen_fr500e` → preflight rc 0 —
  **not caught**: entry_preflight does not validate expect-stage paths
  against the command-derived output dir. The draft's expect paths are
  therefore verified by construction (PN rule) + grep (§4), not by
  preflight. Stated as a tool limit, MEASURED.

`add_entries` was **not** run; the live queue is untouched.

## 5. Readout plan (when/if queued and scored)

Primary tool: `experiments/nc1/paired_recognition.py` (STIT paired core,
percentile bootstrap over sentence units, boot=10000), candidate =
SEQDIST, baseline = parent, language `de`, condition `upb_true_cfg2`:

```
cd ~/upb && . standalone/env.sh
PYTHONPATH=~/upb-runtime/stit/current/src $UPB_STAGE/cpu.sh \
  ~/upb/experiments/nc1/paired_recognition.py /tmp/rule0_paired.json \
  rule0de_seqdist_vs_parent=$HOME/upb-runtime/exp/nc1/RULE0SEQDIST-EMA/RULE0SEQDIST-EMA_preserve/recognition.json:$HOME/upb-runtime/exp/nc1/RULE0DEACQ-EMA/RULE0DEACQ-EMA_preserve/recognition.json
```

(STIT pin at preparation time: `8b9631f…` per `docs/PINS.md`; verify
`rev-parse` at readout. Output file must not pre-exist — tool exits 6.)

Report, per §46/Neon #9 (`reviews/20261217_neon9/RECONCILIATION.md`):

- **Primary:** paired mean ΔPER (SEQDIST − parent) on `de`, point + 95% CI,
  items/units paired, only-candidate/only-baseline counts (missing-sample
  bounds), caps both sides (tool's `at_cap`), and the recognition floor /
  `valid_languages[de]` flag from the scored readout.
- **Decision thresholds as written in §46:** Δ < +0.005 ⇒ broadened general-DE
  replay manifest screen next (zero code); Δ ≥ +0.010 ⇒ per-language
  reweighted anchor screen (variant b, trainer revision + review) or
  PhaseA2 audit first. **+0.005…+0.010 is a grey zone §46 does not assign**
  — report undecided-by-preregistration, do not pick a branch silently.
  Power note (Neon Q5.2): n=100 CI half-width ≈ ±0.009, so both thresholds
  sit inside one CI half-width of a +0.014-class point — the point decision
  and the interval must be reported together.
- **Validity caveat (predeclared):** if `de` is recogniser-invalid on this
  panel (floor > 0.40 gate in preserve_score), Δ is descriptive only.
- **Secondary stratum (predeclared here, not in §46):** split the 100 items
  by R1 membership (50 parent-trained / 50 not; membership list reproducible
  from §3 builder + `de_dose/R1.jsonl` filenames) and report paired Δ per
  stratum with its CI. Given the load-bearing finding, this stratum — not
  the pooled Δ — is the part that can distinguish "parent-trained rows
  retained" from "unseen DE rows"; coordinator may promote it to primary
  when re-deciding §46.
- No ç|x cell is planned by §46 for this sample; if wanted, it needs the
  panel-join/probe chain on the new generations (91/100 rows carry `ç`).

## 6. NOT verified

- No generation or scoring was run (CPU-only tasking): evaluator
  admissibility of the sample is established by pinned-code reading +
  property verification, **not** by executing the evaluator. First queue
  entry must still be read for `rows.admissible = 100`, `prompt_policies`
  (expect `explicit_independent` ×100), and records = 100 before the SCORE
  numbers are used.
- Checkpoint EMA tensors were not loaded or compared (sha256 + train-config
  reading only); encoder-rev coherence rests on the recorded `e58f996`
  provenance of the DE500 generations from both checkpoints.
- The §46 firing condition (NULL and Z both stall) and the decision
  thresholds' applicability after the replay-filter finding: not evaluated
  here, explicitly left to coordinator/Neon.
- `seqrep_replay` builder provenance: not found in repo; DE-slice
  construction (R2 + duplicated R1) is INFERRED from measured overlaps.
- Retrospective impact of the filter on prior arms' attribution beyond the
  config counts: stated, not re-analysed (would need the SEQREP/SEQDIST
  readouts re-read against `replay_languages`).
- Queue snapshot is a 21:38 UTC snapshot; live queue may have moved since.
  Re-snapshot + re-preflight before any `add_entries`.
- Listening, speaker similarity, ç|x probe: not done, not planned in §46.

## Files in this directory

`REPORT.md` (this file) · `RULE0_ENTRIES_20261217.json` (draft, sha
`6436bbb1…`) · `rule0_de100.jsonl` (sample copy, sha `8218105f…`) +
`rule0_de100.jsonl.receipt.json` · `inspect_rule0.py`/`inspect.json` ·
`build_rule0_sample.py` · `verify_rule0_sample.py`/`verify.json` ·
`queue_snapshot_info.py`/`queue_info.json` · `preflight.json` (dgx run).
dgx staging mirror: `~/upb-runtime/staging-rule0/` (same scripts, sample,
receipt, inspect/verify/queue_info/preflight JSONs, `queue_snapshot.json`).

## Appendix — commands executed (dgx, all Python via `$UPB_STAGE/cpu.sh`)

```
ssh dgx: sha256sum/wc/grep inspections of replay_mixed.jsonl (ebbbd45f...),
  de_dose pools, DEACQ/SEQDIST checkpoints (540bfcdb.../58af13ac...),
  train configs (replay_rows_by_language, manifests_sha256), pinned
  evaluator text, prepare_recognition_input.py (full read), provenance files
$UPB_STAGE/cpu.sh inspect_rule0.py        -> inspect.json (rc 0)
$UPB_STAGE/cpu.sh build_rule0_sample.py ~/upb-runtime/staging-rule0/rule0_de100.jsonl  (rc 0)
$UPB_STAGE/cpu.sh verify_rule0_sample.py  -> verify.json (rc 0, problems [])
cp queues/standalone.json staging-rule0/queue_snapshot.json (21:38:26 UTC)
$UPB_STAGE/cpu.sh queue_snapshot_info.py queue_snapshot.json -> queue_info.json
$UPB_STAGE/cpu.sh ~/upb/experiments/nc1/entry_preflight.py RULE0_ENTRIES_20261217.json \
  --queue queue_snapshot.json --home /home/gabriele -> preflight.json (ok, rc 0)
local (pure): entry_preflight.py on draft (ok + 2 expected warnings);
  two mutations (score-path rc 1 caught; expect-path rc 0 not caught)
```
