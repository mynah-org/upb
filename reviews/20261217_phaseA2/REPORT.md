# Phase A2 — drift-bug diagnosis, branch-point fork audit, subgroup upgrade

Date: 2026-12-17. Scope executed: `experiments/prosody/grad_audit.py` and
`tests/test_grad_audit.py` edited; this report new. No queue entries created.
One tiny GPU smoke run on dgx1 after verifying both dgx1 queues had no
RUNNING/PENDING entry and GPU at 0% (re-checked 0% after).

Tool sha256 after fixes: `3dc795c9…` (`experiments/prosody/grad_audit.py`).
Tests: `python3 -m pytest -q tests/test_grad_audit.py` → **56 passed**
(35 pre-existing + 21 new).

## 1. Drift bug: root cause (measured, from the artifact itself)

The capture code was **not** buggy. The Phase A queue entry passed the same
checkpoint twice. Evidence in `grad_audit_phaseA.json`
(dgx `~/upb-runtime/exp/nc1/GRADAUDIT-PHC/grad_audit_phaseA.json`, sha256
`77b4bafb…`, byte-identical to the coordinator-tmp copy this report parsed):

- `checkpoint.path` = `…/SEQDEESR-S11/train/checkpoint_000500.pt` (step 500, ema)
- `activation_drift.other_checkpoint` = **the same path**; every layer
  `rel = 0.0`, `cos = 1.0`, 25/25 layers.
- `script_sha256` = `20821c73…` = the then-current repo file: the deployed
  code was identical to the reviewed code, and `_capture_means`/`_load_pair`
  behaved correctly (SEQ-vs-SEQ correctly yields zero drift).

Consequences, stated plainly:

1. **The drift section is INVALID (vacuous)** — it compares SEQ to itself.
2. **The gradients were measured at SEQDEESR (post-ES-training), not at the
   DEACQ branch point** Neon #5 Q4 specified (`θ_DE@500`, pre-fork). The
   Phase A branch-point question is therefore **unanswered**;
   `REQUIRES RE-EVALUATION` at the fork (command in §6a). The SEQ-point
   gradients remain a valid measurement *at SEQ* (64 rows/batch) and are
   subgroup-analysed in §4, but they do not decide Neon Q4 outcomes 1–2: at
   SEQ the ES FiLM row and encoder are already ES-trained, so e.g. the
   encoder cosine −0.167 is a post-training-point quantity, not fork
   dynamics.
3. The intended entry (`reviews/20261217_gradaudit/REPORT.md`: primary
   DEACQ-S11, drift SEQDEESR-S11) was not what ran. Nothing in the tool
   could catch that: it happily recorded identical paths.

## 2. Fix: drift identity guards (fail closed, three lines of defence)

- **Path (pre-load):** `--drift-checkpoint` resolving to `--checkpoint`
  fails before any model load (pure `drift_identity_violation`), unless
  `--allow-identical-drift` marks a deliberate zero control.
- **SHA (post-load):** identical checkpoint sha256 across the two files
  fails closed the same way (catches copies/symlink games the path check
  misses).
- **Weights (runtime backstop):** `_instances_weights_equal` compares both
  loaded instances tensor-by-tensor; tensor-identical weights under
  different files also fail closed. The drift JSON now records both shas,
  `weights_tensor_identical`, `repacked_under_other_encoder`, and
  `allow_identical_drift`.
- **Cross-vocabulary drift:** instead of the old fail-closed on
  language/vocab mismatch, drift items are re-featurized under CKPT2's
  encoder (`_repack_items`); a drift row whose language CKPT2 lacks fails
  closed with context. (For DEACQ↔SEQ this is not triggered: both vocabs
  are 229 — see §3.)

Regression coverage: pure tests for path/sha/allow logic, a synthetic
two-capture drift test (different captures → rel > 0; identical captures →
exact zero control), CLI refusal test (identical path → nonzero exit, no
output, before loading), and a **worker-verified refusal** (§5).

## 3. Branch-point fork mode (`--extend-language`)

Trainer rule being replicated (`upbn/acquire3.py` donor admission,
~lines 514–521): `profile = v3.profile_from_rows(lang, donor IPAs)` on the
prompt-assigned donor pool, then
`enc.add_language(lang, init_from=init or None, profile=profile)`. In
`upbn/encoder.py:257-284` the new `lang_film.w` row is **zero** (identical
to the null row) with no init list, else the **mean of the init languages'
rows**; old rows untouched; `cfg.languages`/`cfg.profiles` appended.

New pure mirror in `grad_audit.py`: `parse_extend_language` (`LANG` or
`LANG:init1,init2`), `validate_extend_against_languages`,
`extended_languages`, `new_language_row`, `extend_film_rows`. The runner
(`_fork_profile` + `_apply_fork_extension`) computes the profile from the
first batch whose manifest carries the language (prompt-assigned with the
audit seed, mirroring the trainer; trainer exclude/max-row filters have no
audit analogue — documented in LIMITS), calls the trainer's own
`enc.add_language`, then asserts: language list grew by exactly the new
language, FiLM matrix matches the pure mirror (tol 1e-6), and **every other
encoder tensor is bitwise unchanged**. The audit dict is recorded in the
JSON (`fork_extension`).

**SEQ's actual fork parameters** (read from both checkpoints' stored
`config.options`/`cpe_config` on dgx1 via mmap `cpu.sh` probe): SEQ run =
donor `es`, `init_language_from=""` → **zero row**, parent DEACQ-S11 ema,
seed 11; languages `…de, es` (append order as the fork produces);
`n_atomic` 229 in both DEACQ and SEQ (no segments added at the SEQ fork);
stored SEQ profile for es = `{stress: known, tone: inapplicable,
quantity: known}`. Hence the exact replica is `--extend-language es`
(no init list) with `--seed 11`.

**Fork replication test:** `test_fork_extension_replicates_encoder_add_language`
builds a tiny `UPBEncoder` and compares `enc.add_language` (the exact
function acquire3 calls) against the pure mirror for mean-init and
zero-init — passes on this machine (torch 2.7.1 CPU, `importorskip`-guarded).

Worker smoke validation (§5): profile recomputed on dgx1 from
`es_dose/R1.jsonl` = `{known, inapplicable, known}` — **exactly SEQ's
stored fork profile**; `mirror_max_abs_diff = 0.0`, `new_row_norm = 0.0`,
`other_tensors_unchanged = true`, donor pool 241 prompted rows.

## 4. Subgroup / norm analysis of the existing Phase A artifact (at SEQ)

Recomputed from `grad_audit_phaseA.json` (sha-verified above). This is the
SEQ-point measurement (64 rows, micro 8, ema, seed 11) — valid at SEQ,
**not** the branch point. Raw DE_all-vs-ES_all group cosines are ≈0 across
the backbone; the only strongly negative group is the encoder.

| group | cos DE–ES | proj. cos | ‖g_DE‖ | ‖g_ES‖ | ‖g_DEcx‖ | ‖g_PV‖ |
|---|---|---|---|---|---|---|
| bb_L00 | +0.037 | +0.036 | 0.0426 | 0.0188 | 0.1138 | 0.0326 |
| bb_L01 | −0.034 | −0.035 | 0.0297 | 0.0128 | 0.0785 | 0.0209 |
| bb_L02 | −0.009 | −0.009 | 0.0232 | 0.0116 | 0.0646 | 0.0185 |
| bb_L03 | −0.026 | −0.026 | 0.0252 | 0.0118 | 0.0655 | 0.0196 |
| bb_L04 | −0.010 | −0.010 | 0.0240 | 0.0120 | 0.0668 | 0.0192 |
| bb_L05 | −0.001 | −0.001 | 0.0246 | 0.0117 | 0.0632 | 0.0190 |
| bb_L06 | +0.001 | +0.001 | 0.0284 | 0.0129 | 0.0682 | 0.0198 |
| bb_L07 | −0.020 | −0.020 | 0.0311 | 0.0127 | 0.0661 | 0.0194 |
| bb_L08 | +0.001 | +0.001 | 0.0370 | 0.0138 | 0.0689 | 0.0211 |
| bb_L09 | +0.000 | +0.000 | 0.0392 | 0.0130 | 0.0648 | 0.0201 |
| bb_L10 | −0.008 | −0.008 | 0.0388 | 0.0120 | 0.0615 | 0.0186 |
| bb_L11 | −0.019 | −0.019 | 0.0463 | 0.0131 | 0.0679 | 0.0198 |
| bb_L12 | −0.011 | −0.011 | 0.0423 | 0.0132 | 0.0692 | 0.0204 |
| bb_L13 | +0.005 | +0.006 | 0.0294 | 0.0156 | 0.0790 | 0.0246 |
| bb_L14 | +0.028 | +0.028 | 0.0270 | 0.0135 | 0.0686 | 0.0213 |
| bb_L15 | +0.014 | +0.014 | 0.0217 | 0.0141 | 0.0706 | 0.0220 |
| bb_L16 | +0.003 | +0.003 | 0.0217 | 0.0142 | 0.0709 | 0.0228 |
| bb_L17 | +0.006 | +0.006 | 0.0215 | 0.0154 | 0.0763 | 0.0259 |
| bb_L18 | −0.003 | −0.003 | 0.0228 | 0.0168 | 0.0791 | 0.0263 |
| bb_L19 | −0.007 | −0.007 | 0.0208 | 0.0160 | 0.0751 | 0.0256 |
| bb_L20 | −0.007 | −0.008 | 0.0207 | 0.0167 | 0.0751 | 0.0268 |
| bb_L21 | −0.005 | −0.007 | 0.0208 | 0.0166 | 0.0742 | 0.0267 |
| bb_L22 | +0.001 | +0.000 | 0.0166 | 0.0160 | 0.0746 | 0.0258 |
| bb_L23 | +0.026 | +0.023 | 0.0199 | 0.0180 | 0.0877 | 0.0276 |
| **encoder_cpe** | **−0.167** | **−0.169** | 0.00902 | 0.00222 | 0.0196 | 0.00319 |
| flow_net | +0.122 | +0.119 | 0.177 | 0.148 | 0.726 | 0.237 |
| input_linear | −0.027 | −0.028 | 0.0772 | 0.0474 | 0.244 | 0.0848 |
| other_backbone | +0.202 | +0.176 | 0.0178 | 0.0102 | 0.0434 | 0.0155 |
| out_eos | +0.538 | +0.515 | 0.000244 | 0.000291 | 4.7e-05 | 0.00110 |
| out_norm | −0.025 | −0.023 | 0.00498 | 0.00428 | 0.0220 | 0.00748 |
| speaker_proj | −0.012 | −0.013 | 0.0262 | 0.0125 | 0.0554 | 0.0219 |

Bands DE_all–ES_all: L0_5 +0.001, L6_11 −0.008, L12_17 +0.006, L18_23
+0.001 (projected ≈ raw everywhere — PV common-mode removal changes
nothing material at SEQ). DE_cx–ES_all bands: L0_5 −0.044, others ≈0;
encoder −0.179.

Worst backbone **subgroups** (attn/mlp split), DE_all–ES_all: encoder_cpe
−0.167 (norms DE 0.0090 / ES 0.0022 / DE_cx 0.0196 — DE_cx is the largest
encoder gradient), then bb_L01_attn −0.060 (0.0167/0.0074), bb_L11_attn
−0.037, input_linear −0.027, bb_L05_attn −0.027, bb_L03_other −0.026,
bb_L12_attn −0.026. No backbone subgroup reaches −0.10 at SEQ. Norm
pattern: DE gradients ≈2–3× ES norms per backbone block (e.g. L11
0.046/0.013), DE_cx norms ≈2.7× DE_all despite 359 vs 11 539 selected
frames (per-frame-normalised masked loss) — relevant to any
preconditioning/PCGrad scaling: at SEQ the encoder is the only locus where
cosine and norm both say "conflict", and it is also where DE_cx pressure is
largest. Worst DE_cx–ES_all subgroups: out_eos −0.342 but with negligible
norms (4.7e-05 vs 2.9e-04 — norm-weighted irrelevant), other_backbone
−0.280, speaker_proj −0.194, encoder_cpe −0.179, bb_L02_attn −0.071.

**Micro-batch distributions are not in the artifact** (accumulated
gradients only; micro-batch size was 8 → 8 micro-batches). The new
`--microbatch-cosines` pass (§5 smoke: consistency vs pass 1 ≤3e-9) will
produce the 16-micro-batch distributions at the branch point in run (a)
with `--micro-batch-size 4`. The smoke's 2-value distributions are plumbing
evidence only.

### Neon Q4 outcomes — implication map (branch point pending)

1. **PCGrad trigger** (`cos < −0.10` / DE_cx `< −0.15` in ≥4 blocks of
   L0–17, or ≥30% micro-batches `< −0.10`): at SEQ, **not** triggered in
   any backbone block/subgroup (worst −0.060); encoder −0.167 is outside
   the L0–17 block criterion and measured at the wrong point. Verdict:
   unanswered until (a); current evidence leans against, cannot close.
2. **Close PCGrad permanently** (cos in −0.05..+0.20 raw+projected, ρ_act
   >0.70, drift peaks in L0–17): SEQ cosines sit in this band and
   projection changes ≈nothing, but ρ_act (subspace overlap) is **not
   computed** (v1 mean-only drift) and drift was vacuous. Run (a) supplies
   the cosines at the fork + real drift; ρ_act remains a separate
   measurement if coordinator wants outcome-2 closure.
3. **Localisation to a sub-band:** fixed drift in the 4-row smoke is
   nonzero from bb_L01 upward (rel: L00 0.024, L01 0.241, L02 0.421, L05
   0.363, L11 0.244, L23 0.138; encoder_output 0.189) — broad early/mid
   elevation rather than a single band, but n=4 rows: plumbing only. Run
   (a) at 64 rows decides where distillation/preconditioning would focus.
4. **FR nasal vs PV (out_eos/L0–11 spike):** not measured — Phase A ran no
   FR batches, and neither DEACQ-fork nor SEQ encoders contain `fr`
   (languages verified above), so an FR audit at this branch point
   fail-closes by design. Outcome 4 needs an FR-bearing checkpoint audit;
   flagging for coordinator planning, out of this task's scope.

## 5. Worker validation (dgx1, queues verified idle first)

Staging (fresh dir, deployed trees untouched):
`~/fable-upb-staging/grad_audit_phaseA2_20261217/` with
`experiments/prosody/grad_audit.py` (sha256 `3dc795c9…` = local) + `upbn/`
copy + `probe_ckpts.py` + smoke outputs. Symmetric deployment to dgx2 is
owed by the coordinator before any dgx2 run (§6).

1. **Refusal smoke (identical drift):** `--checkpoint DEACQ…pt
   --drift-checkpoint <same>` → exit 1,
   `--drift-checkpoint resolves to the primary --checkpoint (…);
   drift would compare a checkpoint to itself`, no output file.
2. **Branch-point smoke (rows 4, micro 2):** DEACQ + `--extend-language es`
   + DE_all/ES_all + `--microbatch-cosines` + drift vs SEQDEESR on DE_all →
   completed. Fork: profile exact-match with SEQ's stored profile,
   mirror diff 0.0, other tensors unchanged, `new_row_norm=0.0`. Drift:
   `weights_tensor_identical=false`, `repacked=false`, 25 layers, nonzero
   early-layer rel (table in §4.3). Micro-batch pass: 9 subgroups selected
   (encoder + 8 worst), 2 matched, weighted-sum consistency ≤3e-9.
   Smoke gradient cosines (4 rows) are plumbing values only — no scientific
   reading. Output: `smoke_branchpoint.json` in the staging dir.

## 6. Coordinator commands (queue these; not queued by this subagent)

Deploy symmetrically first (both workers, fresh staging; verify the
grad_audit sha256 on each worker equals local `3dc795c9…` at deploy time —
recompute if the file changed):

```bash
rsync -a experiments/prosody/grad_audit.py <W>:~/fable-upb-staging/grad_audit_phaseA2_20261217/experiments/prosody/
rsync -a upbn/ <W>:~/fable-upb-staging/grad_audit_phaseA2_20261217/upbn/
ssh <W> 'sha256sum ~/fable-upb-staging/grad_audit_phaseA2_20261217/experiments/prosody/grad_audit.py'
```

### (a) Branch-point audit — primary on dgx1 (DEACQ verified present there)

Note: **DEACQ-S11 is not on dgx2** (verified `ls` 2026-12-17: no
`DEACQ-S11` dir on dgx2). For a dgx2 run, first copy + hash-verify:
`rsync dgx:…/DEACQ-S11/train/checkpoint_000500.pt` (and SEQDEESR for the
drift side — also absent on dgx2) to the same paths on dgx2, then
`sha256sum` both sides must match (SEQ sha `91c0a8f1…` per artifacts;
verify full hashes at copy time, do not trust prefixes).

```bash
cd ~/fable-upb-staging/grad_audit_phaseA2_20261217
UPB_CPE_ROOT=/home/gabriele/upb/runtime/cpe \
/home/gabriele/upb-env/bin/python experiments/prosody/grad_audit.py \
  --checkpoint ~/upb-runtime/exp/nc1/DEACQ-S11/train/checkpoint_000500.pt \
  --extend-language es \
  --batch DE_all=$HOME/upb-runtime/exp/s1/de_dose/R1.jsonl \
  --batch DE_cx=$HOME/upb-runtime/exp/s1/de_dose/R1.jsonl:mask=ç,x \
  --batch ES_all=$HOME/upb-runtime/exp/s1/es_dose/R1.jsonl \
  --batch ES_r=$HOME/upb-runtime/exp/s1/es_dose/R1.jsonl:mask=r,ɾ \
  --batch PV_replay=/home/gabriele/fable-upb-staging/data/r9pool7s/train.jsonl \
  --model-dir ~/upb-runtime/foundation/english24l \
  --pocket-root /home/gabriele/upb-remote-evacuation-20261129/upb-pocket-tts \
  --weights ema --rows 64 --micro-batch-size 4 --seed 11 --device cuda \
  --microbatch-cosines --microbatch-pair DE_all,ES_all --microbatch-topk 8 \
  --drift-checkpoint ~/upb-runtime/exp/nc1/SEQDEESR-S11/train/checkpoint_000500.pt \
  --drift-batch DE_all \
  --out ~/upb-runtime/exp/nc1/GRADAUDIT-PHA2/grad_audit_branchpoint.json
```

(dgx2 python: `/home/gabriele/mynah-s2s/.venv-v2/bin/python` per the
Phase A smoke precedent; CPE root/model/pocket paths as above — verify
existence on dgx2 at deploy, the r9pool7s path is staging-relative.)
`--micro-batch-size 4` × 64 rows = 16 micro-batches for Neon Q4's
distribution protocol. Expected drift direction = Neon metric
(`‖h_DE(θ_SEQ) − h_DE(θ_DE-fork)‖ / ‖h_DE(θ_DE-fork)‖`).

### (b) Corrected SEQ-point re-run (only for SEQ-point micro-batch distributions)

The SEQ-point accumulated gradients from Phase A remain valid; (b) is
needed only if coordinator wants 16-micro-batch distributions **at SEQ**
and the reverse-reference drift (rel vs SEQ norms). Drift itself is
covered by (a) in Neon's direction.

```bash
cd ~/fable-upb-staging/grad_audit_phaseA2_20261217
UPB_CPE_ROOT=/home/gabriele/upb/runtime/cpe \
/home/gabriele/upb-env/bin/python experiments/prosody/grad_audit.py \
  --checkpoint ~/upb-runtime/exp/nc1/SEQDEESR-S11/train/checkpoint_000500.pt \
  --batch DE_all=$HOME/upb-runtime/exp/s1/de_dose/R1.jsonl \
  --batch DE_cx=$HOME/upb-runtime/exp/s1/de_dose/R1.jsonl:mask=ç,x \
  --batch ES_all=$HOME/upb-runtime/exp/s1/es_dose/R1.jsonl \
  --batch ES_r=$HOME/upb-runtime/exp/s1/es_dose/R1.jsonl:mask=r,ɾ \
  --batch PV_replay=/home/gabriele/fable-upb-staging/data/r9pool7s/train.jsonl \
  --model-dir ~/upb-runtime/foundation/english24l \
  --pocket-root /home/gabriele/upb-remote-evacuation-20261129/upb-pocket-tts \
  --weights ema --rows 64 --micro-batch-size 4 --seed 11 --device cuda \
  --microbatch-cosines --microbatch-pair DE_all,ES_all --microbatch-topk 8 \
  --drift-checkpoint ~/upb-runtime/exp/nc1/DEACQ-S11/train/checkpoint_000500.pt \
  --drift-batch DE_all \
  --out ~/upb-runtime/exp/nc1/GRADAUDIT-PHA2/grad_audit_seqpoint.json
```

## 7. NOT verified / owed

- **Full 64-row branch-point numbers** — pending coordinator run (a);
  smoke was 4 rows (plumbing only, no scientific reading taken).
- **ρ_act subspace overlap** (Neon outcome 2) — not implemented (v1
  mean-drift only, unchanged); outcome-2 closure still needs it or a
  coordinator decision to proceed on cosines+drift alone.
- **Outcome 4 (FR nasal)** — not runnable at DEACQ/SEQ (no `fr` in either
  encoder; tool fail-closes by design). Needs an FR-bearing checkpoint.
- **Drift repack path** (`_repack_items`) — implemented and fail-closed,
  but not worker-exercised (DEACQ/SEQ vocabs are identical, 229=229, so
  runs (a)/(b) take the shared-pack path).
- **Masked-batch noise matching** (pre-existing v1 behaviour, unchanged):
  masked loss draws flow noise from the global RNG seeded per
  (batch, micro-batch), so masked matched-position draws are not
  cross-batch matched the way the flow-snapshot path is. The micro-batch
  second pass reproduces pass 1 exactly (consistency-checked), but
  DE_cx/ES_r micro-batch noise is a documented limitation for coordinator
  interpretation. (Pair default DE_all/ES_all is unmasked and matched.)
- **`docs/RESEARCH_TOOLS.md`** update for the new flags — outside this
  task's ownership; owed by coordinator in the landing commit.
- **Symmetric deployment to dgx2** + checkpoint copies for a dgx2 run —
  coordinator (commands in §6).
- Ledger/FINDINGS/STATE updates — coordinator's.
- Independent review of the changed tool (binding policy) — coordinator
  to commission; this subagent is the author.
