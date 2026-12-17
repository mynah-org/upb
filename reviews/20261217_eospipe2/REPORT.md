# EOS repair CPU pipeline on SEQDIST-S11 EMA dumps (dgx2, 2026-12-17) — eospipe2

CPU-only subagent run of the official `experiments/prosody/eos_repair.py` tool
(#6c, `1671dd29…`) on SEQDIST-S11 checkpoint dumps, following
`reviews/20261217_eospipe/REPORT.md` §8. No GPU work queued by this subagent.
All worker outputs are under the new staging dir `dgx2:~/upb-runtime/staging-eospipe/`;
deployed worker trees were not edited. Copies of the receipts are in this
directory (`diagnose.json`, `validate.json`, `fit_receipt.json`,
`pipeline_receipt.json`, `items.jsonl`, `label.log`, `pipeline.log`,
`pytest_dgx2.log`).

## Verdict in one paragraph

**Diagnose: `EOS_PATHOLOGY` / PROCEED-TO-REPAIR** (all three regimes caps-pathological
on offline silenced replay: never_rate 4.5–10% vs the 1% gate, late_rate 40–73%,
premature 0; head PROVEN ≤2.7e-06 in every regime). **Fit: COMPLETE** (multi-regime
pv11+pv29+de11, presented-proof 2.3e-06, `--neg-rejected`). **Validate: FAIL** —
the refit head eliminates never/late almost entirely on the replay split
(Δgood +0.52 pv11, +0.77 pv29, +0.21 de11) but introduces **proven premature harm**:
4 net-new premature clusters in pv11 and 4 in de11 (Clopper–Pearson lower bounds
0.062 / 0.049 > the 0.02 gate), with de11 also failing the caps-pathological gain
significance clause (McNemar p=0.073). pv29 alone is coverage-INCONCLUSIVE
(26 < 30 unique judged; all hard checks pass). Coverage floors are missed in every
regime (23/26/29 < 30; pooled 26 < 60), but the FAIL stands on the hard reasons
alone. **The pipeline stopped before export (rc=4); no derived checkpoint exists.**
Per §8 and the task instructions, work stops here: any export would need an
explicit coordinator diagnostic-override or a refit change (both coordinator
decisions, not taken here). Source checkpoint sha256 re-verified unchanged
after the run (`58af13ac…`).

## Subject and deployed-tool verification (dgx2, verified before running)

- Checkpoint: `~/upb-runtime/exp/nc1/SEQDIST-S11/train/checkpoint_000500.pt`,
  sha256 `58af13ac77c85a1aeaaa79e99cb7876b938fafe83d0d5ecffa9be468f48f9846`
  (verified on dgx2 before the pipeline and again after; unchanged).
- Deployed tool on dgx2 `~/upb/experiments/prosody/eos_repair.py`:
  `1671dd295080a509933c2e6eb2d4a0f241cb67fcbc87b9e808427823774d8c9a` — the #6c
  copy, identical to the local repo. The stale `1705b82a…` copies reported in
  eospipe1 are **gone** on dgx2: the #6c tool is now deployed in `~/upb`
  (coordinator deployment recorded in `STATE.md` NIGHT-6). The pipeline
  therefore ran the deployed `~/upb` copy, with the explicit
  `--fit-tool/--label-script/--eos-next-dir` flags from eospipe1 §8 retained
  (redundant in repo layout, harmless — §8 says so itself).
- Other deployed hashes on dgx2 (all match the local repo):
  `eos_dump.py 0505272c…`, `eos_replay.py 09db6837…`,
  `derive_eos_ckpt.py e1c16616…`, `eos_label_dump.py d103c671…`,
  `eos_fit_adapter.py 54b8775a…` (repo adapter, not a staging-night3 variant),
  `tools/eos/eos_head_refit.py 454547ed…`. The receipts record the same hashes
  under `next_sources`/`fit_tool`.
- Environment (dgx2 `cpu.sh` mynah venv): Python 3.12.3, numpy 2.5.4,
  torch 2.10.0+cu130 (CUDA hidden, `cuda.is_available() == False`), pytest 9.2.0.
- Free disk dgx2 at start: 402 GB.

## Dump history (why R2, and R2 results)

Two failed attempts preceded the dumps used here:

1. `SA-E1-DGX-EOSDUMP-SEQDIST-{pv11,pv29,de11}` (dgx2 queue, 20:49:57 UTC,
   started before the checkpoint copy arrived on dgx2): FAILED rc=1 in ~4 s
   each. Evaluator `FileNotFoundError` on `checkpoint_000500.pt`
   (`…/runs/SA-E1-DGX-EOSDUMP-SEQDIST-pv11-20261217T214957Z/gen.log`),
   `eos_dump.json` status FAILED, 0 trajectories. Left marker/FAILED files +
   empty `wav/` in each output dir.
2. `SA-E1-DGX2-EOSDUMP-SEQDIST-R1-{pv11,pv29,de11}` (20:59:55 UTC, after the
   checkpoint copy): FAILED rc=6 in ~4 s each — `eos_dump` refused the
   pre-existing output dirs (`gen.log`: `…/EOSDUMP-SEQDIST/pv11 exists`).
   R1 generated nothing.
3. Coordinator moved the stale stubs to
   `~/upb-runtime/exp/nc1/EOSDUMP-SEQDIST.failed-20261217T2149Z/` (verified:
   only the 6 marker/FAILED jsons remain there) and requeued dumps as
   `SA-E1-DGX2-EOSDUMP-SEQDIST-R2-{pv11,pv29,de11}`.

R2 results (dgx2 standalone queue, all PASS rc=0, EMA, cfg 2.0, threshold 1e9,
countdown 1, head-silenced):

| entry | started (UTC) | finished (UTC) | trajectories | dump dir |
|---|---|---|---|---|
| R2-pv11 | 21:08:04 | 21:19:17 | 202 | 370 MB, 202 npz |
| R2-pv29 | 21:19:18 | 21:30:23 | 202 | 370 MB, 202 npz |
| R2-de11 | 21:30:24 | 21:36:10 | 100 | 183 MB, 100 npz |

Each `eos_dump.json`: status COMPLETE, `checkpoint.sha256 = 58af13ac…`
(SEQDIST-S11 itself, not the parent DEACQ `540bfcdb…`), `weights = ema`,
cfg [2.0].

## Test suite on dgx2 (77 tests)

`~/upb/tests/test_eos_repair.py` does not exist on dgx2 (deployed test tree
predates the test file), so — following the eospipe1 dgx trap note (copies,
never symlinks, or `_REPO_ROOT` relocates and default paths miss) — a
repo-shaped layout was built under `staging-eospipe/testlayout/` from
**copies** of the deployed dgx2 files plus the local test file, every copy
hash-verified against its source:

| file in testlayout | source | sha256 |
|---|---|---|
| `experiments/prosody/eos_repair.py` | dgx2 `~/upb` deployed | `1671dd29…` ✓ |
| `tools/eos/eos_head_refit.py` | dgx2 `~/upb` deployed | `454547ed…` ✓ |
| `experiments/r9/next/eos_replay.py` | dgx2 `~/upb` deployed | `09db6837…` ✓ |
| `experiments/r9/next/eos_fit_adapter.py` | dgx2 `~/upb` deployed | `54b8775a…` ✓ |
| `experiments/r9/next/derive_eos_ckpt.py` | dgx2 `~/upb` deployed | `e1c16616…` ✓ |
| `experiments/r9/next/eos_label_dump.py` | dgx2 `~/upb` deployed | `d103c671…` ✓ |
| `experiments/r9/next/eos_dump.py` | dgx2 `~/upb` deployed | `0505272c…` ✓ |
| `tests/test_eos_repair.py` | local repo | `46eb1eee…` ✓ |

Command (cwd = testlayout, so `python -m` puts the layout root on sys.path and
`_REPO_ROOT` resolves inside the layout):

```
cd ~/upb && . standalone/env.sh
cd ~/upb-runtime/staging-eospipe/testlayout
$UPB_STAGE/cpu.sh -m pytest -q tests/test_eos_repair.py
```

Result: **77 passed in 25.33s** (dgx2, 21:08 UTC; log `pytest_dgx2.log` in
this directory and in staging). This closes eospipe1's "test suite on dgx2
NOT verified" item — with the deployed-copy layout, on dgx2.

## Commands run (exact)

Label (504 trajectories; recogniser CPU-bound; 21:43:52 → 22:14:10 UTC):

```bash
cd ~/upb && . standalone/env.sh
export UPB_EOS_NEXT_DIR=$HOME/upb/experiments/r9/next
TOOL=$HOME/upb/experiments/prosody/eos_repair.py
DUMP=$HOME/upb-runtime/exp/nc1/EOSDUMP-SEQDIST
CK=$HOME/upb-runtime/exp/nc1/SEQDIST-S11/train/checkpoint_000500.pt
S=$HOME/upb-runtime/staging-eospipe
$UPB_STAGE/cpu.sh $TOOL label \
  --dump $DUMP/pv11 --dump $DUMP/pv29 --dump $DUMP/de11 \
  --out $S/items.jsonl \
  --script $HOME/upb/experiments/r9/next/eos_label_dump.py
# rc=0; {"items": 504, "labelled": 228, "rejected": {"text_never_complete": 228, "unmapped_phone": 48}, "audio_missing": 0}
```

Gated pipeline (diagnose → fit → validate → export-if-PASS; 12.5 s total):

```bash
$UPB_STAGE/cpu.sh $TOOL pipeline \
  --dump $DUMP/pv11 --dump $DUMP/pv29 --dump $DUMP/de11 \
  --items $S/items.jsonl \
  --checkpoint $CK --weights ema --head-set ema \
  --fit-tool $HOME/upb/tools/eos/eos_head_refit.py \
  --label-script $HOME/upb/experiments/r9/next/eos_label_dump.py \
  --eos-next-dir $HOME/upb/experiments/r9/next \
  --threshold -1.0 --countdown 1 \
  --out-dir $S/pipeline
# rc=4; stages: label SKIPPED_ITEMS_GIVEN, head COMPLETE, diagnose EOS_PATHOLOGY,
# fit COMPLETE, validate FAIL -> pipeline FAILED before export.
```

Deviations from eospipe1 §8, both imposed by the task constraints (§8's own
flags otherwise followed exactly): (1) `items.jsonl` written to the staging
dir instead of `$DUMP/items.jsonl`; (2) pipeline `--out-dir` is
`staging-eospipe/pipeline` instead of `exp/nc1/EOSPIPE-SEQDIST-S11`. Tool is
the deployed `~/upb` copy (now the symmetric `1671dd29…`), not the dgx
staging copy §8 referenced.

## Label results

504 items joined (202 pv11 + 202 pv29 + 100 de11 trajectories); **228 labelled
(45.2%)**, 276 rejected: `text_never_complete` 228, `unmapped_phone` 48,
`audio_missing` 0. Split of labelled: fit 83, replay 80, confirm 65.
The tool's crossing-text filter then dropped 8 rows (2 texts × en/yo × seeds
11/29; `items_filter.n_before=504 → n_after=496`) before diagnose/fit/validate.

Labelled share by language (all splits, kept rows): cs 28/46 (0.61),
de 81/100 (0.81), en 28/56 (0.50), **hi 2/60 (0.033), xh 2/60 (0.033)**,
it 47/56 (0.84), rw 8/20 (0.40), sw 19/42 (0.45), yo 9/56 (0.16).
In the fit+replay splits that diagnose/validate read, hi and xh have **zero**
labelled items (their 2 each sit in confirm, which offline stages never read);
yo has 2 judged per PV regime. Validate therefore says nothing about hi/xh.

## Diagnose (verbatim gates, per regime; fit+replay splits, original head)

Gate definitions from the receipt: `never_rate > 0.01` = caps pathology;
premature = early+empty, gate 0.02; labelled-share floor 0.35; min judged 20.
Head proof per regime: pv11 max|Δ| 2.47e-06 PROVEN, pv29 2.25e-06 PROVEN,
de11 2.63e-06 PROVEN (tolerance 2e-3). Original EMA head: bias −0.29419,
dim 1024, file sha `453c1e28…`.

| regime | judged | never | late | good | premature | caps-equiv (never+late) | labelled share | reasons |
|---|---|---|---|---|---|---|---|---|
| pv11 | 44 | 0.0455 (2) | 0.7273 (32) | 0.2273 (10) | 0 | 0.7727 | 0.3438 | `labelled_share 0.3438 < floor 0.35`, `never_rate 0.0455 > 0.01` |
| pv29 | 57 | 0.0526 (3) | 0.7018 (40) | 0.2456 (14) | 0 | 0.7544 | 0.4453 | `never_rate 0.0526 > 0.01` |
| de11 | 60 | 0.1000 (6) | 0.4000 (24) | 0.5000 (30) | 0 | 0.5000 | 0.8219 | `never_rate 0.1 > 0.01` |

Pooled unique-by-filename: judged 104, never 0.0769 (8), late 0.5385 (56),
good 0.3846 (40), premature 0. Verdict `EOS_PATHOLOGY`, kind `caps`,
recommendation `PROCEED-TO-REPAIR` (diagnose exit 3).

Caps characterisation notes (offline silenced replay only — not free-running):
the dominant offline failure is **late** (fires after the labelled end window),
not never; PV late_rate 0.70–0.73 vs de 0.40. Per language (pv11): late_rate
cs 0.889, en 0.889, sw 0.833, rw 0.667, it 0.533, yo never 1/2 on 2 judged;
hi/xh 0 judged. (pv29: sw late 10/10, cs 0.917, en 0.923, it good 0.647,
yo never 2/2.) Served free-running caps on the unrepaired checkpoint were
PV 15/188 (8.0%, yo-heavy) and DE 8/100 (8.0%) — the offline never-rates
(4.5–10%) are the same order, but the offline **late** mass has no free-running
equivalent read here; do not equate the two (eospipe1 caveat stands).

## Fit (multi-regime pv11+pv29+de11, as §8 specifies)

Status COMPLETE, fit-tool rc 0. Receipt highlights (verbatim values):
dumped-proof max|Δ| 2.63e-06; **presented-proof max|Δ| 2.25e-06, zero
presentation failures** (real 1024-dim states, serving cfg 2.0 presented at
fit cfg 1.0); `--neg-rejected` recorded (`neg_rejected: true`); 171 presented
fit items (83 labelled fit-split + rejected-as-negatives), 19,392 frames,
12,975 positive. Refit head: bias **+7.7519** (original −0.2942), cosine to
original 0.8652, file sha `22d0795f…` (`pipeline/fit/head_refit.pt` on dgx2 —
a head file only, **not** an exported checkpoint). Fit-screen bias selection:
`chosen: null` (screen grid recorded; no shift chosen on the fit screen).

## Validate (verbatim gates; replay split, paired common judged clusters)

Top-level: `verdict: FAIL`, `pass: false`, `prove_status: PROVEN` (original
head), precedence `FAIL > INCONCLUSIVE > USE_BIAS_ONLY > PASS`.
Bias-only path: `NOT_APPLICABLE_NO_QUALIFYING_POOLED_SHIFT`
(`verdict_use_bias_only: false`).

Per regime:

- **pv11 — FAIL.** unique judged 23 (< 30, coverage). Δgood +0.5217
  (served good 0.3043 → refit 0.8261; gain clusters 13, loss 1, McNemar
  gain p=0.000916 ✓); never_rate refit 0.0 ✓. Hard fail reasons (verbatim):
  `premature CP lower 0.061676 > 0.02 (k=4, n=23)`;
  `paired premature non-regression failed (net new 4 > limit 1 or McNemar p=0.0625 <= 0.05)`;
  `premature CP lower 0.061676 > 0.02 (proven harm, k=4, n=23)`.
  Refit premature 4/23 (0.1739) vs served 0/23.
- **pv29 — INCONCLUSIVE (coverage only).** unique judged 26 (< 30).
  Δgood +0.7692 (0.1923 → 0.9615; gain 21, loss 1, McNemar p=5e-06 ✓);
  premature 1/26 (point 0.0385 ≤ 0.05 ✓, CP lower 0.001971 ≤ 0.02 ✓,
  paired non-regression ✓ net new 1 ≤ limit 1). `hard_fail_reasons: []`.
- **de11 — FAIL.** unique judged 29 (< 30, coverage). Δgood +0.2069
  (0.6552 → 0.8621; gain 9, loss 3, McNemar gain p=0.073 ✗ fails p<0.05);
  never 0 ✓. Hard fail reasons (verbatim):
  `premature CP lower 0.04852 > 0.02 (k=4, n=29)`;
  `paired premature non-regression failed (net new 4 > limit 1 or McNemar p=0.0625 <= 0.05)`;
  `caps-pathological Δgood 0.2069 / McNemar gain p=0.073 fails (+0.1, p<0.05)`;
  `premature CP lower 0.04852 > 0.02 (proven harm, k=4, n=29)`.
  Refit premature 4/29 (0.1379) vs served 0/29.

Pooled (verbatim): `n_unique_judged: 26` (< 60), premature point 0.0385,
CP upper 0.169831 > ceiling 0.08 — all recorded as
`inconclusive_reasons` (underpowered), `hard_fail_reasons: []`,
`held_out_guardrail_failures: []`, plus `no pathological regime with
significant paired gain`. Pooled denominators are the receipt's own
("paired common judged clusters by (language, filename)"); the pooled n=26
is far below the sum of the per-regime n — recorded as-is, not re-derived here.

Coverage detail: judged replay unique by language — cs 7, de 29, en 6,
hi 0, it 9, rw 2, sw 3, xh 0, yo 2. Duration buckets (replay judged unique):
long >8 s: 30 unique, premature 7 (0.2333); medium 3–8 s: 17, premature 0;
short <3 s: 11, premature 1 (0.0909). Fit duration range [1.772, 10.866] s.
`held_out_guardrail: EVALUATED`.

Reading (facts, no decision): the refit converts late/never into good at
scale on held-out replay items in all three regimes, but at the cost of
new early/empty firings on previously-good clusters in pv11 and de11 —
exactly the proven-harm pattern the gates exist to catch (and the pattern
eospipe1/night-4 recorded for an unconditional refit harming healthy DE;
here DE11 is itself caps-pathological offline yet still harmed on the
premature axis). Whether a different fit (e.g. bias-shift only, different
regime mix, PV-only fit with DE as pure hard-negative) passes is a
coordinator/science decision — not run here.

## Export

**None.** Validate FAIL → pipeline stopped before export (rc=4,
`pipeline_receipt.json` stages show no export stage). There is no
`export/` directory under `staging-eospipe/pipeline/`, no derived checkpoint,
and therefore no exported-checkpoint sha256 or head-only-diff equality proof
to record. The only refit artefact is the head file
`pipeline/fit/head_refit.pt` (sha `22d0795f…`) in staging. Source checkpoint
sha256 re-verified after the pipeline: still `58af13ac…` (pipeline is
read-only on the source; `valid_for.never_a_training_parent: true`).

## Post-repair entry drafts

`EOSPIPE_SEQDIST_POSTREPAIR_ENTRIES_20261217.json` is copied verbatim into
this directory (4 entries, NOT queued). **It does not point at any exported
checkpoint:** its commands reference
`~/upb-runtime/exp/nc1/EOSPIPE-SEQDIST-S11/export/checkpoint_000500.pt`,
which does not exist (no export happened — see above), and its entry ids
carry the `DGX` prefix while the dumps/checkpoint copy now live on the dgx2
queue. Both are coordinator fixes to make only if/when an export path is
chosen; no paths were "fixed" here because there is no exported path to fix
to. Nothing was queued.

## NOT verified

- Export stage on a real checkpoint with the #6c tool (not reached: validate
  FAIL stopped the pipeline; the synthetic-test coverage from the 77-test
  suite is the only export evidence, unchanged from eospipe1).
- Free-running behaviour of the refit head (caps/PER/premature on PV/DE
  panels): no export exists and no GPU entries were run or queued.
- Whether any refit variant (bias-only — recorded
  `NOT_APPLICABLE_NO_QUALIFYING_POOLED_SHIFT` here — PV-only with DE as
  hard-negative, different L2/regime mix) would validate PASS or survive
  free-running confirmation. Coordinator decision.
- hi/xh behaviour under repair: zero judged fit/replay items (labelled
  share 0.033, both labelled items in confirm). The served PV caps included
  hi 1/24 and xh 1/24; nothing here measures them offline.
- ES regime: not dumped (SEQDIST also carries ES; §8 drafted regimes are
  pv11/pv29/de11 only). ES caps under repair unmeasured.
- Relationship between offline silenced-replay late/never rates and served
  free-running caps (different protocols; offline late mass 0.40–0.73 has no
  free-running read here).
- Long-form / other-cfg regimes: refit validity is one checkpoint sha + EMA
  + cfg 2.0 + threshold −1.0 + countdown 1 only (`valid_for`).
- Pooled-gate denominator semantics beyond the receipt's own fields
  (pooled n_unique_judged=26 recorded verbatim; not re-derived).
- dgx (worker 1) side of this pipeline: not run (checkpoint copy and dumps
  are on dgx2 only; dgx tool hash not re-verified in this session).

## Evidence

Local (this directory): `diagnose.json`, `validate.json`, `fit_receipt.json`,
`pipeline_receipt.json` (verbatim copies from dgx2 staging), `items.jsonl`
(504 labelled items), `label.log`, `pipeline.log`, `pytest_dgx2.log`,
`EOSPIPE_SEQDIST_POSTREPAIR_ENTRIES_20261217.json` (verbatim copy, not queued).

Worker side (dgx2 only, new dir, deployed trees untouched):
`~/upb-runtime/staging-eospipe/` — `testlayout/`, `items.jsonl`, `label.log`,
`pipeline/` (`diagnose.json`, `head_orig.pt`, `fit/` incl. `head_refit.pt`
and `fit_receipt.json`, `validate.json`, `pipeline_receipt.json`).
Failed-attempt stubs: `~/upb-runtime/exp/nc1/EOSDUMP-SEQDIST.failed-20261217T2149Z/`
(coordinator move). Nothing enqueued by this subagent; no commits made.
