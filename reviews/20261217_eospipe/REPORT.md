# EOS repair tool — CPU-stage validation on fresh SEQDIST-S11 (2026-12-17)

CPU-only subagent validation of `experiments/prosody/eos_repair.py` (Neon #6c, commit
`4a64d647`, still Experimental) on a checkpoint never previously repaired. No GPU work was
run and nothing was queued. Worker receipts generated here live on dgx under
`~/upb-runtime/staging-eospipe-seqdist/`; copies of the four control/probe receipts are in
this directory. Deployed worker trees were not edited (one new staging directory only).

## Verdict in one paragraph

The #6c tool (`1671dd29…`) runs correctly on dgx CPU through `$UPB_STAGE/cpu.sh`:
extract-head, diagnose, fit (with presentation proof on real 1024-dim dumped states) and
validate all executed on a correct-checkpoint control (B3DONOR25-11 dumps), and the suite
passes 77/77 both locally and on dgx. Two deployment facts block an authoritative SEQDIST
run as-is: (1) the #6c copy exists **only** on dgx in staging — both workers' `~/upb`
checkouts carry the older `1705b82a…` tool, and dgx2 has no staging copy at all;
(2) diagnose/fit cannot run on checkpoint+panel metadata alone — they need this
checkpoint's own head-silenced dumps + labels, which do not exist yet for SEQDIST.
Existing dumps cannot be reused (proved fail-closed below). Draft queue entries for the
GPU stages are prepared and preflight-clean; nothing is queued.

## Subject checkpoint

- Path (dgx): `~/upb-runtime/exp/nc1/SEQDIST-S11/train/checkpoint_000500.pt`
- sha256 verified on dgx 2026-12-17: `58af13ac77c85a1aeaaa79e99cb7876b938fafe83d0d5ecffa9be468f48f9846`
  (matches its generation provenance; parent DEACQ-S11 `540bfcdb…`, parent weights EMA).
- Evaluated weight set is **EMA** everywhere: PV/DE generations ran `UPB_GEN_WEIGHTS=ema`
  at cfg 2.0, countdown 1, threshold −1.0 (PV seeds 11+29, DE seed 11), evaluator pin
  `e58f996` (provenance in `SEQDIST-S11PV500-EMA/gen_pv/standalone_provenance.txt`).
- Arm name caveat: directory is `SEQDIST-S11` (training arm), generations are
  `SEQDIST-S11PV500-EMA` / `SEQDIST-S11DE-EMA`.

Served free-running caps on the unrepaired checkpoint (from the generation
`results.json` / `recognition_input.json` records, `hit_max_frames` — **not** a tool
diagnose, which needs dumps):

| panel | caps | by language |
|---|---|---|
| PV500 (panel_test8) | 15/188 (8.0%) | yo 10/24, en 2/24, hi 1/24, it 1/24, xh 1/24, cs/rw/sw 0 |
| DE500 | 8/100 (8.0%) | de 8/100 |

Both are far above the diagnose never-rate gate (1%) **if** offline replay never-rate
mirrors served caps. That equivalence is expected, not measured: the tool verdict for
SEQDIST is unknown until its own dumps exist. Yo-heavy PV caps suggest a language-heavy
regime mix; diagnose reports per-language rows but gates per regime.

## Deployed vs repo hashes (sha256, 2026-12-17 ~20:20 UTC)

Local repo HEAD is now `3bbe3dd8…`; the tool file is unchanged since `4a64d647`
(empty diff, last tool commit is the #6c one).

| file | local repo | dgx `~/upb` (HEAD `3068d540…`) | dgx staging | dgx2 `~/upb` (HEAD `ef1cb714…`) | dgx2 staging |
|---|---|---|---|---|---|
| `experiments/prosody/eos_repair.py` | `1671dd29…` | `1705b82a…` **stale** | `staging-eosrepair/`: `1671dd29…` ✓ | `1705b82a…` **stale** | absent |
| `experiments/r9/next/eos_dump.py` | `0505272c…` | `0505272c…` ✓ | `staging-night3/eos/`: `0505272c…` ✓ | `0505272c…` ✓ | `0505272c…` ✓ |
| `experiments/r9/next/eos_replay.py` | `09db6837…` | `09db6837…` ✓ | `09db6837…` ✓ | `09db6837…` ✓ | — |
| `experiments/r9/next/derive_eos_ckpt.py` | `e1c16616…` | `e1c16616…` ✓ | `e1c16616…` ✓ | `e1c16616…` ✓ | — |
| `experiments/r9/next/eos_label_dump.py` | `d103c671…` | `d103c671…` ✓ | `d103c671…` ✓ | `d103c671…` ✓ | — |
| `experiments/r9/next/eos_fit_adapter.py` | `54b8775a…` | `54b8775a…` ✓ | `staging-night3/eos/`: `9ce9589f…` differs | `54b8775a…` ✓ | `staging-night3/eos/`: `bae83350…` differs |
| `tools/eos/eos_head_refit.py` | `454547ed…` | `454547ed…` ✓ | — | `454547ed…` ✓ | (in `~/upb`) ✓ |
| `tests/test_eos_repair.py` | `46eb1eee…` (77 tests) | **absent** (older HEAD) | — | **absent** | — |

Full hashes: adapter repo `54b8775af1a9f25d8a414107e225f23f8385cf26929e5514c87751419b26bc4f`;
dgx staging adapter `9ce9589f15034eebb32b495939a9d14838359b0039c730c70e090a3325fae12f`;
dgx2 staging adapter `bae83350f6e34089bdbd0b7597a447f378cae0f2d63d1b0dcb5e5ffd541ca8a2`;
stale tool `1705b82a3f56898c68020b4de1b09d9430d2ef2d15c4e1349923c84677060d13`;
current tool `1671dd295080a509933c2e6eb2d4a0f241cb67fcbc87b9e808427823774d8c9a`.

**Symmetry verdict (AGENTS.md rule 11): FAIL for the tool.** The two `~/upb` copies are
symmetric with each other but stale; the authoritative #6c copy (`1671dd29…`) exists only
as dgx `~/upb-runtime/staging-eosrepair/eos_repair.py`. SEQDIST lives on dgx, so this run
can proceed from the dgx staging copy, but the coordinator should deploy `1671dd29…`
symmetrically (both workers, hash-verified, no process running from the tree) before
treating any pipeline receipt as authoritative, and record the choice in `STATE.md`.
All other pipeline inputs (next modules, fit tool, pinned evaluator) are already
hash-identical on both workers.

**Staging adapter patches — verified unnecessary for the official tool.** Diff shows
three adapter variants: repo (saves only `zc`, no `--neg-rejected`); dgx staging-night3
(adds `zu=_z, cfg=2.0` **and** `--neg-rejected`); dgx2 staging-night3 (adds `zu/cfg`
only, no `--neg-rejected`). The official tool does presentation itself
(`presented_arrays`: `zc` and `zu` and `cfg`, `zu = zc = z`, cfg = the dump's serving
cfg — 2.0 here) and passes `--neg-rejected` to the fit tool itself
(`build_fit_command`); the adapter is used only for split/join/label/valid_for, whose
code is identical across variants (diff is confined to the presentation/fit lines).
Empirically: my control fit with the **repo** adapter completed with presented-proof
2.6e-06, matching the earlier `pipeline_smoke3` run that used the dgx staging adapter.
Recommendation: run the pipeline with `UPB_EOS_NEXT_DIR=$HOME/upb/experiments/r9/next`
(repo hashes), not a staging-night3 directory.

Environment fingerprint (dgx, both `cpu.sh` mynah venv and `$UPB_PY`): Python 3.12.3,
numpy 2.5.4, torch 2.10.0+cu130; CUDA hidden under `cpu.sh` as designed. Worker snapshot
at validation time: dgx no PENDING/RUNNING standalone entries, budget 155.169/380 GPU-h
used (224.831 remaining), 398 GB free; dgx2 one old HELD entry, 414 GB free.

## CPU stages actually run on dgx (via `$UPB_STAGE/cpu.sh`, CUDA hidden)

All commands used the dgx staging tool copy (`1671dd29…`) with
`UPB_EOS_NEXT_DIR=$HOME/upb/experiments/r9/next` unless noted. Receipts in this directory
(`diag_*`, `fit_b3500_control_receipt.json`, `validate_b3500_control.json`) are verbatim
copies from `~/upb-runtime/staging-eospipe-seqdist/`.

1. **extract-head (EMA + RAW)** on SEQDIST: PASS (rc 0). EMA head bias −0.29419,
   weight[0] 0.065445; RAW differs (max |Δw| 5.8e-05) — weight-set selection is real.
   The stale `1705b82a…` copy extracts a **bit-identical EMA tensor** (file sha differs
   only by torch serialization metadata) — extraction is unchanged between versions.
2. **diagnose without dumps/items** (the "checkpoint + panel metadata only" probe):
   refused by argparse, exit 2 (`--items` required). **Blocker is exact: diagnose needs
   `--dump` (head-silenced eos_dump dirs) and `--items` (eos_label_dump output); a
   checkpoint alone is insufficient by design.**
3. **Wrong-checkpoint reuse probe**: SEQDIST EMA head on parent DEACQ dumps
   (pv11+de11, DEACQ items) → `INTEGRITY_FAILED`, exit 4, head-proof failures
   (max diff 0.0029–0.0043 > 2e-3 tolerance), `valid_for.checkpoint_sha256 = 540bfcdb…`
   (DEACQ, not SEQDIST `58af13ac…`). The tool fails closed on another checkpoint's dumps
   even when the parent is one training stage away. (Single-regime reuse also refuses:
   DE items not in the PV dump → join refusal, exit 4.)
4. **Correct-checkpoint control diagnose** (B3DONOR25-11 s11r+s29r+fr11 dumps, its own
   head): `EOS_PATHOLOGY` / PROCEED-TO-REPAIR, exit 3, head PROVEN (max diff ≤2.7e-06)
   under the #6c premature+never gates.
5. **Control fit** on the same real dumps (explicit `--fit-tool`, repo adapter):
   COMPLETE, rc 0. Dumped-proof 2.7e-06, **presented-proof 2.6e-06, zero presentation
   failures** on real 1024-dim states (`zu=zc`, serving cfg 2.0, fit cfg 1,
   `--neg-rejected` recorded) — the internal workaround for the staging adapter patch
   works end-to-end.
6. **Control validate**: INCONCLUSIVE, exit 4, **coverage floors only** (per-regime
   unique judged 26–29 < 30; pooled unique 58 < 60), head PROVEN, no hard-fail reasons.
   Reproduces `pipeline_smoke3`'s outcome with the repo adapter instead of the staging
   one (adapter-version independence). Consequence: the pipeline stops before export on
   INCONCLUSIVE (see sequence §8).
7. **dump/label command builders** (`--dry-run`): PASS. Dump builder (incl. required
   `--cpe-root $HOME/upb/runtime/cpe`, threshold 1000000000, single cfg/seed/lang-mode)
   token-matches the draft queue entries below (modulo the `HF_HOME=` prefix and flag
   order). Label builder: note the `label` subcommand has **no** `--python` flag
   (it runs under the invoking interpreter — under `cpu.sh` that is the mynah venv).
8. **Test suite**: local Mac `python3 -m pytest -q tests/test_eos_repair.py` → **77 passed**.
   On dgx against the deployed staging copy → **77 passed**, but only after copying
   (not symlinking) the tool into a repo-shaped layout in my staging dir: with a symlink,
   `Path(__file__).resolve()` relocates `_REPO_ROOT` to the home dir, the default
   fit-tool path misses, and 3 fit/pipeline tests fail rc 2 (`can't open file
   '/home/gabriele/tools/eos/eos_head_refit.py'`). This is a real staging-copy trap,
   not a tool defect (repo layout passes): **always pass `--fit-tool`, `--label-script`
   and `--eos-next-dir` explicitly when running the staging copy** (the earlier
   fit/pipeline smokes did exactly this).

## Dump-reuse verdict

**No existing dump can be reused for SEQDIST.** Dumps contain the generating model's
backbone states; the tool binds fit/validate/export to one checkpoint sha256 + weight
set + cfg (`valid_for`) and proves the supplied head reproduces dumped logits within
2e-3. Inventory on dgx (`~/upb-runtime/exp/nc1/`): `EOSDUMP-B3500` (B3DONOR25-11,
`3e6a7ff9…`), `EOSDUMP-DEACQ` (SEQDIST's parent, `540bfcdb…`), `EOSDUMP-T3C2`
(`e7c78104…`); on dgx2: `EOSDUMP-PTACQ` (PTACQ-S11, `0ac1dfbc…`). None is SEQDIST
(`58af13ac…`), and probe (3) above shows the parent's dumps already fail the proof.
Fresh GPU dump generation on SEQDIST is mandatory.

## Entry drafts prepared (NOT queued)

Files in this directory, both `entry_preflight.py`-clean (`ok: true`, no warnings),
all output paths verified absent on dgx:

- `EOSPIPE_SEQDIST_DUMP_ENTRIES_20261217.json` — 3 entries, 0.6 GPU-h total:
  `SA-E1-DGX-EOSDUMP-SEQDIST-pv11`, `-pv29` (panel_test8 manifest, seeds 11/29 — two PV
  seeds mirror B3500 and maximise replay clusters), `-de11` (DE eval manifest, the
  acquired-language guardrail regime; DE was the healthy control harmed by an
  unconditional refit in the D1 screens, so DE must be a fit/validate regime, not an
  afterthought). Pattern follows `EOSDUMPDE_ENTRIES_20261217.json` (incl. `--cpe-root`),
  with precedent copy-paste bugs fixed: that file's `mkdir` creates `EOSDUMP-B3500`
  (wrong dir) and its hypothesis text is about French nasalisation codec tiers
  (unrelated) — both corrected here.
- `EOSPIPE_SEQDIST_POSTREPAIR_ENTRIES_20261217.json` — 4 entries, 0.45 GPU-h total:
  PV preserve GEN+SCORE and DE gen+SCORE on the future repaired checkpoint
  `~/upb-runtime/exp/nc1/EOSPIPE-SEQDIST-S11/export/checkpoint_000500.pt`, following
  the SEQDIST/EOSXTOOL patterns via `run.sh` + `preserve_score.sh`. One precedent bug
  deliberately **not** copied: the SEQDIST DE/ES entries expect `gen_fr500e/…` while
  `run.sh gen … de500` writes `gen_de500/` (expect stage would fail); these drafts use
  `gen_de500` consistently. GEN entries carry no `depends` (as in EOSXTOOL): the
  coordinator queues them only after the export exists — a queue dependency cannot
  express the manual CPU pipeline between dump and generation.

**Coverage warning for the coordinator:** validate needs per-regime unique judged ≥ 30
and pooled ≥ 60 on the replay split. The B3500 control — three regimes, two PV seeds —
landed at pooled unique 58 and validated INCONCLUSIVE on floors alone. SEQDIST
(pv11+pv29+de11, PV panel 94 unique filenames, DE 100 items) may similarly miss a floor.
INCONCLUSIVE-but-proven-and-hard-fail-free is exportable only via the manual
`export --allow-inconclusive-candidate` path (the pipeline itself stops); a FAIL is not.

## Pipeline command sequence for the coordinator (dgx, after dump entries complete)

Prerequisites: deploy or explicitly accept the dgx staging tool copy (see symmetry
verdict); confirm deployed hashes again at queue time (rule 10); `EOSPIPE-SEQDIST-S11`
and `EOSDUMP-SEQDIST` outputs must not pre-exist.

```bash
cd ~/upb && . standalone/env.sh
export UPB_EOS_NEXT_DIR=$HOME/upb/experiments/r9/next
TOOL=$HOME/upb-runtime/staging-eosrepair/eos_repair.py   # 1671dd29...; see symmetry verdict
DUMP=$HOME/upb-runtime/exp/nc1/EOSDUMP-SEQDIST
CK=$HOME/upb-runtime/exp/nc1/SEQDIST-S11/train/checkpoint_000500.pt

# 1) label the dumps (CPU; recogniser load) — inspect labelled share per language after
$UPB_STAGE/cpu.sh $TOOL label \
  --dump $DUMP/pv11 --dump $DUMP/pv29 --dump $DUMP/de11 \
  --out $DUMP/items.jsonl \
  --script $HOME/upb/experiments/r9/next/eos_label_dump.py

# 2) gated pipeline: diagnose (fail-closed) -> fit -> validate -> export (CPU)
$UPB_STAGE/cpu.sh $TOOL pipeline \
  --dump $DUMP/pv11 --dump $DUMP/pv29 --dump $DUMP/de11 \
  --items $DUMP/items.jsonl \
  --checkpoint $CK --weights ema --head-set ema \
  --fit-tool $HOME/upb/tools/eos/eos_head_refit.py \
  --label-script $HOME/upb/experiments/r9/next/eos_label_dump.py \
  --eos-next-dir $HOME/upb/experiments/r9/next \
  --threshold -1.0 --countdown 1 \
  --out-dir $HOME/upb-runtime/exp/nc1/EOSPIPE-SEQDIST-S11
# Healthy      -> exit 0, SKIP-REPAIR, no export. Stop; SEQDIST served caps then need
#                 a different explanation (diagnose reads silenced-dump replay only).
# Pathology    -> fit/validate run. Export lands in EOSPIPE-SEQDIST-S11/export/.
# INCONCLUSIVE -> pipeline FAILED exit 4 before export. If proven + hard-fail-free and
#                 the coordinator accepts candidate status, export manually:
#   $TOOL export --checkpoint $CK --weights ema \
#     --out-dir $HOME/upb-runtime/exp/nc1/EOSPIPE-SEQDIST-S11/export \
#     --head-refit .../EOSPIPE-SEQDIST-S11/fit/head_refit.pt \
#     --fit-receipt .../fit/fit_receipt.json \
#     --validate-receipt .../validate.json --diagnose-receipt .../diagnose.json \
#     --allow-inconclusive-candidate --eos-next-dir $HOME/upb/experiments/r9/next
# FAIL         -> stop. No export without an explicit diagnostic-override decision.

# 3) verify: derivation receipt bit-exact proof; source sha256 still 58af13ac...;
#    exported head sha matches fit+validate receipts. Then queue the post-repair
#    GEN+SCORE drafts and read caps/PER against PV 15/188, DE 8/100 baselines.
```

If the tool is deployed into `~/upb` on both workers first, the explicit
`--fit-tool/--label-script/--eos-next-dir` flags become redundant but harmless
(defaults then resolve inside the checkout).

## NOT verified

- SEQDIST diagnose/fit/validate/export **outcomes** (no dumps exist; GPU generation not run).
- `eos_dump.py` GPU path on SEQDIST (drafts only; dry-run builder verified, generator not executed).
- Labelling of SEQDIST dumps (labelled share per language, split sizes, crossing-text drops unknown).
- Whether validate reaches PASS or only INCONCLUSIVE on SEQDIST coverage floors (B3500 precedent: INCONCLUSIVE).
- Export stage on a real checkpoint with the #6c tool (historical `export_smoke2` used an older
  revision; #6c export is covered only by synthetic tests, 77/77, and never reached in
  `pipeline_smoke3`). First real export must be read via its derivation receipt.
- Free-running post-repair caps/PER/premature behaviour (the actual repair claim) — needs the GPU entries.
- Test suite on dgx2 (no #6c copy there; not run) and symmetric deployment of `1671dd29…`.
- Any second-seed DE dump or ES regime: SEQDIST also carries ES (donor); ES caps were not
  characterised here and ES is not in the drafted regimes — coordinator decision.
- Long-form / other-cfg regimes: refit validity is one checkpoint sha + EMA + cfg 2.0 only.

Evidence in this directory: `diag_b3500_control_1671.json`, `diag_seqdisthead_on_deacq.json`,
`fit_b3500_control_receipt.json`, `validate_b3500_control.json`,
`EOSPIPE_SEQDIST_DUMP_ENTRIES_20261217.json`, `EOSPIPE_SEQDIST_POSTREPAIR_ENTRIES_20261217.json`.
Worker-side staging (my own new dir, deployed trees untouched):
`dgx:~/upb-runtime/staging-eospipe-seqdist/` (heads, receipts, `fit_b3500_control/`,
`testlayout/`). Nothing was enqueued; no commits made.
