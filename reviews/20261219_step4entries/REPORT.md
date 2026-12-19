# Step-4 AR500 eval panel + diagnostic entry drafts (CPU prep, 0 GPU-h, NOT queued) — 2026-12-19

**Status: DRAFT / PROVISIONAL. `add_entries` was NOT run; no GPU job was run or
queued; nothing committed.** Context read first: `reviews/20261219_arprep/REPORT.md`
(P1–P4, licence §1.4, zero-shot readiness §5), `reviews/20261219_step4prep/REPORT.md`
(BUILD A replay union + BUILD B trimmed ar donor, both BUILT on dgx, two-build
verified), Neon #12 Q1/Q3/Q4 (`reviews/20261219_neon12/NEON_RAW12_20261219.txt`:
diagnostic step-4 from `TRIM25P-S23` only after CPU/provenance preconditions;
dual-bulk + Q3-loop + joint 3-seed PV caps; paired ES retention replacing the
absolute step-2 gate), `docs/SUPERVISED_TRACK.md` §53–55.

**Method / evidence classes.** MEASURED = computed/read this session on dgx2
(`edgexpert-944a`, 2026-12-19 ~04:57–05:05 UTC) read-only except writes to
`~/upb-runtime/staging-step4/` (+ `/tmp` scratch, removed); every worker Python
job ran through `~/fable-upb-staging/cpu.sh`. The dgx→dgx2 sync of
`staging-step4` completed under this session (audio 50 → 9,110 files observed;
final hashes below match dgx). One slip, recorded honestly: a single tiny
queue-count `python3 -c` was run directly over ssh early in the session
instead of via `cpu.sh`; all substantive Python used `cpu.sh`. DOCUMENTED =
cited record. SIMULATED/DESCRIPTIVE/HYPOTHESIS labelled where used.
NOT VERIFIED = §6.

## Verdict (read this first)

> **AR500 panel BUILT on dgx2** (`staging-step4/ar500_eval_manifest.jsonl`,
> 60 rows, sha256 `aa618dc7…`) — exactly the arflr primary-written subset
> (set- and order-identical, MEASURED), speaker-disjoint from the R1 donor
> and from both train speaker sets, all audio/prompt files present.
> **13 entry drafts written** (`SEQSTEP4AR_ENTRIES_DRAFT_20261219.json`,
> sha256 `ad177a06…`): ARFS0 zero-shot GEN/SCORE (direct `run_generate.sh`,
> `--unknown-language null` explicit), STEP4 TRAIN, and DE/ES/PT/AR/PV500
> GEN/SCORE with `depends` wired. **Preflight PASS (plain and
> exposure-wired, pinned `run_train.sh` sha taken from the worker);
> negative control FAILs as required. BUT two hard gates stand between this
> draft and any run:** (1) the donor guard **refuses** the TRAIN entry today
> — `licence_status (VERIFIED or RECORDED)` (measured, `donor_guard_check.txt`;
> CV17-ar CC0 text capture is still the owner's, arprep §1.4) — and Neon #12
> Q1 holds *all* step-4 GPU until that precondition clears; (2) the
> coordinator §56 preregistration (Q3/Q4 gate forms) is not yet written, and
> two Q3 elements are **not** covered by this tasked clone (§4.2). This draft
> is therefore **not queue-ready**; it is ready for independent review.

---

## 1. AR500 panel (MEASURED on dgx2)

Builder `build_ar500_panel.py` (stdlib only, sha256 `0316819e…`, copy in this
dir and in dgx2 `staging-step4/`), run twice via `cpu.sh`; the two panel
outputs are `cmp`-identical (`PANEL_CMP_OK`). Selection semantics are
`reviews/20261218_arflr/select_subset.py` exactly: primary tier =
`vowels=="written"` ∧ `n_vowel_guess==0` ∧ no `vowel_guess`/`mater_guess`
flag; hard filters `split==eval`, `language==ar`, duration ∈ [1.5, 14] s,
audio exists, speaker disjoint from `ar_train_full`/`ar_train_k1match`;
manifest order. The builder additionally **fails closed** (exit 2, no output
written — demonstrated live before the sync finished, and on a synthetic
local fixture: disjoint PASS rc 0, speaker-overlap mutation rc 2 with no
output file) unless all of: tier definitions match the manifest fields on
every ar_eval row; the primary tier is exactly 60 rows; no primary row is
dropped by a hard filter; panel speakers are disjoint from the **donor
train written subset** (`ar_donor/R1.jsonl` speakers), from `ar_train_full`
and from `ar_train_k1match`; the R1 speaker set equals the written-primary
speaker set recomputed from `ar_train_full` v2 and every R1 row is itself
written-primary; every selected row has an existing `prompt_audio` that is
a different recording (and different prompt filename/text where present,
same prompt speaker); filenames unique; output keys exactly the de_dose
first-row keys.

| quantity | value (receipt `ar500_eval_manifest.receipt.json`, sha `b9b6a3e9…`) |
|---|---|
| panel rows / speakers | **60 / 30** (durations 2.628–10.440 s, median 5.472, sum 347.952 s) |
| panel sha256 | `aa618dc7a98600dbd65aff59dde4790cda0e6e36ad9c028a820811da87c6fac7` |
| sources | ar_eval v2 `c3d61a50…` (1,227 rows); ar_train_full v2 `8cabebb0…` (45,693); ar_k1match v2 `2d999312…` (8,421); donor R1 `f06103f3…` (10,074) |
| tiers in ar_eval v2 | primary **60**, strict 51, expanded 62 (context only) |
| definition mismatches | 0 / 0; hard-filter drops `{}` |
| speaker overlap panel ∩ {R1 donor, train_full, k1match, train_full-written} | **0 / 0 / 0 / 0** (panel 30 spk; R1 159; train_full 657; written 159; k1 657) |
| audio exists / prompt exists+checks | 60/60, 60/60 (`explicit_independent`) |

**Same rows as the floor primary subset — MEASURED, not asserted.** The
panel filename list was compared locally against
`reviews/20261218_arflr/selected_union.csv` (tiers `strict` +
`primary_article_guess` = the 60 primary rows): set-equal **and**
order-equal. The floor measured on these rows (arflr/arflr2: pooled 0.265,
mean-utt 0.272, cluster CI-upper ≤0.295) therefore belongs to this panel and
to no wider Arabic population (4.89 % of eval rows, 30/200 speakers,
voweled-text register bias — arflr §1 caveat carried verbatim).

**Schema.** Exactly the de_dose `eval_manifest.jsonl` keys, in de_dose order
(schema reference sha `6b670a80…`, 100 rows, 1 distinct key order):
`filename, audio, ipa, language, duration, speaker, split, prompt_audio,
prompt_policy`. All fields are verbatim from the ar_eval row except
`prompt_policy`, set to `explicit_independent` — the pinned evaluator's
`select_prompt` verdict for a row whose own `prompt_audio` is a different
recording (bundle `eval_upb_native.py:91–108`, read on dgx2). The evaluator
recomputes this policy itself in `assign_prompts`; the panel value mirrors
de_dose so the file is byte-shaped like the panels the scorer already eats.

Audio paths are the original CV17 wavs under
`~/disk/ft-audio/ar_donor_20261204/wav/cv17/` (absolute, resolve on dgx2 —
existence verified for all 60 audio + 60 prompt files by the builder).

## 2. ARFS0 route decision (MEASURED from pinned code on dgx2)

Pinned bundle for rev `e58f996`:
`~/upb-runtime/pinned/eval_0e369e685f9c7307e12294c1d6da089375565402_upbn_e58f996…/eval_upb_native.py`,
sha256 `e11083547820…ed52f` (the `0e369e6` evaluator). Flag spelling,
read today: L73 `--unknown-language {error,null}`, **default `error`**;
L449 fails CONTRACT_VIOLATION before generation when a panel language is
outside the checkpoint mapping and the policy is `error`; with `null`, rows
generate under the null language and are counted
(`true_mode_null_fallback_rows`, L444–450/L521–537 region read today).
The parent's language list is MEASURED from its training record
`SEQSTEP3TRIM25P-S23/train/config.json`: `[cs en hi it sw xh yo de es pt]` —
`ar` is absent (the checkpoint tensors themselves were not loaded).

Route: `experiments/nc1/run.sh gen` has **no slot** for an explicit
evaluator flag (its args are fixed: ARM CKPT PANELNAME PANEL REV; it calls
`standalone/run_generate.sh`, which hardcodes `--lang-mode true
--unknown-language null` in its base args at L121 and appends entry args
afterwards). The ARFS0 GEN therefore uses the **direct
`standalone/run_generate.sh` route (multiseed precedent,
`reviews/20261218_multiseed/`)** with `--unknown-language null` explicit in
the entry command (argparse store, last occurrence wins — same value `null`
as the launcher base, so the explicit token is documenting, not changing,
the value), plus `--weights ema --languages ar --per-language 100000
--min-seconds 0 --max-seconds 30`, wrapped in the multiseed result-writer
form. ARFS0 is a declared **null-language zero-shot control**, never an
"ar mode" generation; the readout must report
`true_mode_null_fallback_rows` (expect 60) beside `requested_lang=null`
records. The post-train AR500 GEN instead uses the standard cloned
`run.sh gen` form (as DE/ES/PT): after donor training `ar` should be in the
checkpoint mapping — NOT VERIFIED here (no step-4 checkpoint exists yet);
either way the launcher's base `--unknown-language null` covers both cases
and the contract records which happened.

## 3. Entry draft (13 entries, MEASURED preflight §4)

Generator `make_entries.py` (this dir); draft sha256 `ad177a06…`;
all `status: PENDING`; IDs `SA-E1-DGX2-SEQSTEP4AR-23-*`. Clone source:
`reviews/20261215_research/SEQSTEP3TRIM25PS23_ENTRIES_20261218.json`
(step-3 TRIM25P-S23). Two deliberate deviations from the clone, both flagged:
(a) post-train GENs carry `depends=[TRAIN]` (the clone relied on queue order
because its checkpoint pre-existed; the step-4 checkpoint is produced by
its own TRAIN entry — tasking: "depends wired"); (b) ARFS0 uses the direct
route (§2). SCORE entries are clone-shaped (preserve_score + writer,
`depends=[GEN]`, `allow_dependency_status=["PASS"]`), with the score path in
the literal `$HOME/…` form the preflight derives for `run.sh gen/preserve`
entries (absolute only for the direct ARFS0 pair — getting this wrong is a
preflight `gen_score_correspondence` error; caught locally before queueing
the draft to the worker).

| entry | arm → output | depends | gpu_h |
|---|---|---|---:|
| `…-ARFS0-GEN` | `SEQSTEP3TRIM25PS23-ARFS0-EMA/gen_ar500` (60 wav) | — | 0.3 |
| `…-ARFS0-SCORE` | `…-ARFS0-EMA_preserve/` | ARFS0-GEN | 0.0 |
| `…-TRAIN` | `SEQSTEP4AR-S23/train/checkpoint_000500.pt` (×1) | — | 0.6 |
| `…-DE500-GEN/SCORE` | `SEQSTEP4AR-S23DE-EMA/gen_de500` (100 wav) | TRAIN / GEN | 0.3/0 |
| `…-ES500-GEN/SCORE` | `SEQSTEP4AR-S23ES-EMA/gen_es500` (100 wav) | TRAIN / GEN | 0.3/0 |
| `…-PT500-GEN/SCORE` | `SEQSTEP4AR-S23PT-EMA/gen_pt500` (100 wav) | TRAIN / GEN | 0.3/0 |
| `…-AR500-GEN/SCORE` | `SEQSTEP4AR-S23AR-EMA/gen_ar500` (60 wav) | TRAIN / GEN | 0.3/0 |
| `…-PV500-GEN/SCORE` | `SEQSTEP4AR-S23PV500-EMA/gen_pv` (preserve) | TRAIN / GEN | 0.15/0 |

Total draft charge (sum of `gpu_h` fields, clone precedent): **2.25 GPU-h**
(guard stage-estimates sum to 2.95 incl. TRAIN's cloned 1.3 estimate vs its
0.6 charge — inherited discrepancy, coordinator declares at queue time).

**TRAIN substitutions vs the step-3 clone** (everything else byte-cloned:
`--scope joint --max-donor-rows 100000 --flow-batch-multiplier 4
--twin-weight 0 --parent-weights ema --steps 500 --save-every 500
--no-initial-save --anchor-vel-null-prob 0.0 --anchor-z-weight 0`,
`UPB_GATE_STAGE=VELDIST8`, rev `e58f996`):

- parent `SEQSTEP3TRIM25P-S23/train/checkpoint_000500.pt`
  (sha `e22565b7…`, MEASURED on dgx2; sidecar `full_sha256` agrees);
- donor: `UPB_DONOR_MANIFEST=staging-step4/ar_donor/R1.jsonl` (10,074 rows,
  159 spk) + `UPB_DONOR_DEV_MANIFEST=…/ar_donor/dev.jsonl` (193) +
  `UPB_DONOR_RECEIPT=…/ar_donor/R1.receipt.json` + `UPB_DONOR_LANGUAGE=ar`;
- replay: `UPB_REPLAY_MANIFEST=staging-step4/replay_pvdeespt_trim.jsonl`
  (3,021 rows), `--replay-languages en,it,hi,xh,yo,sw,cs,de,es,pt`
  (**`pt` added** — without it all 196 PT rows are filtered out, step4prep §1.2),
  `--max-replay-rows 4000` (full pool; the step-3 cap 3000 would truncate
  21 rows — Neon #12 Q2 full-pool decision as tasked);
- `--donor-share 0.25` (PTACQ precedent, kept as tasked; implication
  documented: the donor pool is 10,074 rows vs PT's 196, so at share 0.25
  over 500 steps the donor draws touch only a small fraction of the pool —
  effective donor rows after any mate admission were **not** simulated here;
  step4prep's DESCRIPTIVE singleton count implies ≈10,023 *iff* donor
  admission mirrors the replay mate rule, HYPOTHESIS there and here);
- `--anchor-vel-weight 1.0` (λ_vel = 1.0), `--anchor-eos-weight 0.01`,
  `--seed 23`.

Expects mirror the clone: producer `results.json` COMPLETE + provenance +
exact wav-glob counts (100/100/100/60; PV500 producer+provenance only, as
cloned; no `records` key — cardinality is pinned by the globs and derived
by preflight from the panels, multiseed precedent). All 13 commands pass
`bash -n` (checked locally).

## 4. Preflight, exposure, negative control (verbatim files in this dir)

Runner `run_preflights.sh` (adapted from `reviews/20261218_trim25prep/`),
executed on dgx2 via `cpu.sh`; the pinned run-train sha is **derived from
the worker file at run time**: `run_train_sha256_from_worker_sha256sum=
84dcd9bf841ba23797406e0086bbbc7be0627101a4ef4793b5d3b1146abab5b6`
(MEASURED identical to the repo file).

- **Queue snapshot** (`queue_check.txt`): fresh copy of dgx2
  `~/upb-runtime/queues/standalone.json` at 2026-12-19T05:04:47Z,
  sha `e78b18d7…`, 1,004 entries (PASS 722 / BLOCKED 135 / FAILED 102 /
  INCONCLUSIVE 42 / SKIPPED 2 / HELD 1; **0 PENDING/RUNNING**);
  **0 id collisions** with the draft. Snapshot is stale the moment the
  queue moves — re-snapshot at queue time (coordinator).
- **Plain preflight** (`preflight_plain.txt`): `ok:true`, 13 checked,
  EXIT=0; sole warning is the expected "exposure contract not run" on TRAIN.
- **Exposure-wired preflight** (`preflight_exposure.txt`): `ok:true`,
  **no errors, no warnings**, EXIT=0.
- **Exposure CLI** (`exposure_cli.txt`, pre-train mode): overall
  **PASS** — TRAIN entry PASS (all 9 checks PASS: replay manifest honoured
  via env, 3,021 covered rows, resolved languages cover the manifest,
  cap 4000 preserves coverage, donor 10,074 rows all `ar`, launcher sha
  matches the pin); the 12 non-train entries SKIP by design. Note the
  exposure contract counts *covered pool rows* (3,021); the trainer-effective
  count after prompt assignment was simulated in step4prep (validated
  against STEP3TRIM2) as **3018 effective / 3 dropped** uncapped — SIMULATED
  there, not re-simulated here.
- **Negative control** (`preflight_negctrl.txt`): replay path replaced by
  `nope_missing.jsonl` → `ok:false`, EXIT=1, FAIL on
  `replay_manifest_exists` (+ 3 UNKNOWN knock-ons), exactly as required.
- **Donor guard** (`donor_guard_check.txt`, `/tmp` scratch, removed):
  `upb_guard_donor` on the exact TRAIN donor inputs →
  `donor receipt refused: ['licence_status (VERIFIED or RECORDED)']`, exit 4.
  Exposure PASS ≠ runnable: the licence leg is the binding blocker.

Worker script hashes (MEASURED `input_verification.txt`): entry_preflight
`c69486cf…`, run.sh `6b1915d1…`, preserve_score `d23ad76b…`,
run_generate `b3ecc703…`, run_train `84dcd9bf…`, acquire3 `9dc709db…`,
exposure_contract `a30a5962…` — all byte-identical to this checkout's
working-tree files. All 7 output arm dirs verified ABSENT on dgx2.

### 4.1 Gate forms the draft enables (Neon #12 — prereg §56 must lock these)

Entries produce measurements; gates live in the prereg/readout, not in
queue expects. Per Q1/Q3/Q4: ARFS0 first (`--unknown-language null`, report
`true_mode_null_fallback_rows`); acquisition leg = AR500 PER ≤ floor + 0.05
on this locked panel/estimator **and** paired improvement vs ARFS0 **and**
STIT-revalidated contrast probes; retention legs = dual-bulk (pooled **and**
robust utterance Δ; point ≤ +0.015, CI-up ≤ +0.020) vs **both** immediate
parent and frozen anchors (DE/PV: `DEACQ-S23`; ES: `SEQTRIM-S23`; PT:
`TRIM25P-S23`) + Q3 loop companion (0 PASS / 1 PROVISIONAL / ≥2 FAIL) +
ES absolute demoted to a ≤0.105 sanity guardrail with paired-vs-`SEQTRIM`
as the retention leg (Q4, non-retroactive).

### 4.2 Gaps in this tasked clone vs Q3 (explicit, coordinator decision)

1. **PV 3-seed caps gate not covered.** Q3's joint gate
   (`pooled ≤5/180 AND each-seed ≤3/60` over seeds {11,29,47}) needs a
   seed-47 PV generation; the cloned PV500 preserve entry yields seeds
   {11,29} only (120 valid items). §56 must either add a multiseed-style
   PV47 GEN/SCORE pair or explicitly gate this diagnostic on the {11,29}
   historical form. This draft follows the tasked clone and does **not**
   claim Q3 caps compliance.
2. **Contrast probes absent.** `preserve_score.sh` scores PER only; the
   PER recogniser collapses ˤ-marking (arflr §2), so emphatic/pharyngeal
   identity claims cannot be made from these entries (INCONCLUSIVE until
   the STIT/Kabyle-probe re-validation in arprep §4 lands — outside this
   draft).

## 5. Evidence classification

- **MEASURED:** panel construction + counts/overlaps/existence + two-build
  `cmp`; panel ≡ arflr primary filenames (set+order); parent checkpoint
  sha/sidecar/languages; staging assets sha/rows/audio counts on dgx2
  (replay `1b421863…`/3021, R1 `f06103f3…`/10074 + 9110 FLACs, dev
  `ecbbe119…`/193 + 177 FLACs); DE/ES/PT panel shas (100 rows each);
  pinned-evaluator flag/contract lines and launcher base flag (read on
  dgx2); preflight plain/exposure PASS + negative-control FAIL + exposure
  CLI PASS (verbatim files); donor-guard refusal (verbatim); queue
  snapshot stats; output dirs absent; worker script shas.
- **SIMULATED (validated precedent, not re-run):** trainer-effective replay
  3018/3 at cap 4000 (step4prep, validated fail-closed vs STEP3TRIM2).
- **HYPOTHESIS:** donor-effective ≈10,023 rows (mate-rule mirror, step4prep);
  post-train checkpoint will list `ar` in its mapping.
- **PROVISIONAL:** `build_ar500_panel.py`, `make_entries.py` and this draft
  pending independent review (AGENTS.md rule 7) before any queueing.

## 6. NOT verified (explicit)

- **No generation or training was run.** ARFS0 fallback count (expect 60),
  AR500/PV wav counts, prompt admissibility at evaluator runtime
  (`select_prompt` execution), and every PER/caps number are future
  measurements. The 60-row panel's evaluator window/prompts were verified
  at manifest level only.
- **Licence:** CV17-ar CC0 text still uncaptured (arprep §1.4); R1 receipt
  says `CLAIMED_TEXT_OPEN` and the donor guard refuses — TRAIN cannot run
  until the owner capture upgrades the receipt. ARFS0 generation is
  guard-free mechanically but Neon #12 Q1 holds all step-4 GPU until the
  provenance preconditions clear; nothing in this draft authorises running it.
- **§56 preregistration unwritten** (coordinator): Q3/Q4 gate forms, the
  PV-seed-47 gap (§4.2.1), contrast-probe leg (§4.2.2), charge declaration
  (gpu_h vs stage-estimate discrepancy), and one-entry-first release order.
- **Queue/budget at queue time:** snapshot `e78b18d7…` (05:04:47Z) will be
  stale; budget guard state was not re-read this session (no queueing).
- **Panel builder independence:** new code by this subagent; the synthetic
  mutation test + live fail-closed run + arflr cross-check are evidence,
  not a substitute for the owed second-model review.
- dgx-side staging was read-only (hashes compared); the dgx→dgx2 sync
  itself was performed outside this session (observed in progress,
  completed 06:04 CET / 05:04 UTC with matching shas).

## Appendix — files + commands

This dir: `REPORT.md` · `build_ar500_panel.py` · `ar500_eval_manifest.receipt.json`
· `ar500_build1_stdout.txt` · `make_entries.py` ·
`SEQSTEP4AR_ENTRIES_DRAFT_20261219.json` (sha `ad177a06…`) ·
`run_preflights.sh` · `queue_snapshot_stats.py` · `queue_check.txt` ·
`preflight_plain.txt` · `preflight_exposure.txt` · `exposure_cli.txt` ·
`preflight_negctrl.txt` · `donor_guard_check.txt` · `input_verification.txt`.

Worker-only (dgx2 `~/upb-runtime/staging-step4/`, not copied here): the
60-row panel manifest (sha `aa618dc7…`), `build2_ar500/` second build,
queue snapshot, negative-control entries copy, build/preflight outputs
(mirrored above). Staging total 873 MB after sync; dgx2 disk free 708 GB.

```
# panel (dgx2, via cpu.sh, run twice -> cmp identical)
build_ar500_panel.py --ar-eval ~/disk/ft-audio/ar_donor_20261204/manifests_g2p_v2/ar_eval.jsonl \
  --ar-train-full …/ar_train_full.jsonl --ar-k1match …/ar_k1match.jsonl \
  --donor-manifest ~/upb-runtime/staging-step4/ar_donor/R1.jsonl \
  --schema-reference ~/upb-runtime/exp/s1/de_dose/eval_manifest.jsonl \
  --out ~/upb-runtime/staging-step4/ar500_eval_manifest.jsonl \
  --receipt ~/upb-runtime/staging-step4/ar500_eval_manifest.receipt.json
# entries: python3 make_entries.py  (local) -> scp draft+scripts to dgx2 staging
# preflight (dgx2): bash staging-step4/run_preflights.sh  (plain / exposure / CLI / negctrl)
# donor guard probe: upb_guard_donor on the TRAIN inputs (/tmp scratch, removed)
```

Release path for the coordinator: independent review of builder+draft →
owner licence capture (receipt → RECORDED/VERIFIED) → §56 preregistration
locking Q3/Q4 forms incl. the §4.2 decisions → fresh queue snapshot +
preflight → queue **ARFS0 pair first**, read its artifacts (fallback count,
60 wav, contract weights EMA), then TRAIN, then the GEN/SCORE pairs.
