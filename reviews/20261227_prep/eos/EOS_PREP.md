# EOS prep — E1/E2 execution-ready plan (Mac-only, 2026-12-27)

Scope: executable preparation only, from
`reviews/20261227_evening/EOS_DOMAINSHIFT_NOTES.md` E1/E2 as amended by
Neon Q4 (sign-corrected E1(b) rule, `dur_prior` required, GENmimi lag
Stage-0 before any E2 space claim, matched native vs re-encoded paths,
wrong-plan control for FlowLM taps). No new EOS theory, no new
thresholds: every gate below is quoted from the notes or from
`experiments/r9/next/residual_head_screen.py` constants. Teacher-forced
(TF) results are mechanistic diagnostics only (screen G2b), never
deployment evidence.

Deliverables in this prep: `standalone/genmimi_lag_sweep.py` (+
`tests/test_genmimi_lag_sweep.py`), `manifest_template.json` (this
directory). Nothing else was modified.

## 0. Proven on this Mac (quoted output)

Lag tool self-test (`python3 standalone/genmimi_lag_sweep.py --selftest`):

```
"planted": {"best_lag": 2, "best_auc_macro": 0.9999, "auc_by_lag": {"0": 0.9227, "1": 0.9610, "2": 0.9999, "3": 0.9653, ...}}
"null_shuffled_labels": {"best_lag": 4, "best_auc_macro": 0.5712, "mean_auc_macro": 0.5547}
SELFTEST PASS: planted lag +2 recovered; null at chance
```

Test suite (`python3 -m pytest -q tests/test_genmimi_lag_sweep.py`):
`16 passed in 1.28s` — planted +2/-3/+5 recovery, shuffled null,
lag-boundary edge dropping, speaker-disjoint recording, bootstrap CI,
spans conversion/refusal, degenerate-input refusal, CLI end-to-end.

Manifest template vs `experiments/r9/next/panel_validate.py` (row fields
substituted with two existing local files, in a `$TMPDIR` smoke dir):

```
OK: 1 row(s) admissible in .../PANEL.jsonl            (exit 0)
VIOLATION: row 1 (...): prompt_is_target_recording: realpath(prompt_audio) == realpath(audio) (...)
FAIL: 1 violation(s), 0 warning(s), 1 row(s) in .../BAD.jsonl   (exit 2)
```

## 1. Exact worker inputs (per `reviews/20261226_night/domshift_v1.json` `inputs`)

| Key | Worker path |
|---|---|
| `rt_dir` | `/home/gabriele/upb-runtime/exp/nc1/TFPROBE-M1/FREECAP/real_rt_pt196` |
| `rt_traces` | `.../TFPROBE-M1/FREECAP/pt196_traces.jsonl` |
| `rt_manifest` | `.../TFPROBE-M1/FREECAP/pt196_manifest.jsonl` |
| `rt_label_sidecar` | `.../TFPROBE-M1/FREECAP/m3_phone_v1_labels.npz` (keys `X,y,spk,item_meta`; recorded `sidecar_X_shape` [35611, 96] — recheck at census) |
| `gen_flow_dir` | `.../TFPROBE-M1/FREECAP/pt/tf/probe` |
| `gen_traces` | `.../TFPROBE-M1/FREECAP/pt/ev/eos_traces.jsonl` |
| `gen_manifest` | `.../TFPROBE-M1/FREECAP/pt/ev/eval_manifest.jsonl` |
| `gen_oracle` | `.../TFPROBE-M1/EOSORACLE/oracle_v1.json` |
| `gen_mimi_dir` | `.../TFPROBE-M1/FREECAP/pt_gen_mimi_rt` (GENmimi cell, 100 items) |

Screen layout expected by `residual_head_screen.py:load_panel`:
`<freecap>/tf/probe/item_*.npz` + `<freecap>/ev/eval_manifest.jsonl` +
`<freecap>/ev/eos_traces.jsonl` + oracle rows keyed by `filename` with
`nat_align.end_frame_by_phone`. The FREECAP/pt cell above matches that
shape on paper (`gen_flow_dir`/`gen_traces`/`gen_manifest`); the RT and
GENmimi layouts are NOT proven — census (§2) decides, fail-closed.

## 2. Census commands (run FIRST on the worker, via `$STAGE/cpu.sh`)

```bash
RES=experiments/r9/next/residual_head_screen.py
FREECAP_PT=/home/gabriele/upb-runtime/exp/nc1/TFPROBE-M1/FREECAP/pt
ORACLE=/home/gabriele/upb-runtime/exp/nc1/TFPROBE-M1/EOSORACLE/oracle_v1.json

# E1 free-run panel taps census (primary panel)
$STAGE/cpu.sh python3 $RES --freecap $FREECAP_PT --out census_pt.json --taps-census-only

# RT panel candidate (fails closed if layout differs -- that is the answer)
$STAGE/cpu.sh python3 $RES --freecap /home/gabriele/upb-runtime/exp/nc1/TFPROBE-M1/FREECAP/real_rt_pt196 --out census_rt.json --taps-census-only

# GENmimi sidecar key/shape census for the lag export (one npz at a time)
$STAGE/cpu.sh python3 -c "
import numpy as np, glob
for d in ['/home/gabriele/upb-runtime/exp/nc1/TFPROBE-M1/FREECAP/pt_gen_mimi_rt']:
    fs = sorted(glob.glob(d + '/**/*.npz', recursive=True))
    print(d, 'n_npz=', len(fs))
    for p in fs[:2]:
        z = np.load(p, allow_pickle=False); print(p, {k: z[k].shape for k in z.files}); z.close()
z = np.load('/home/gabriele/upb-runtime/exp/nc1/TFPROBE-M1/FREECAP/m3_phone_v1_labels.npz', allow_pickle=False)
print('rt_sidecar', {k: z[k].shape for k in z.files})"
```

Read-out: `has_Z/has_L12/has_L20/has_z_pre_eos` must hold on every npz
for the matching screen arm to be testable. Also resolve at census:
(a) the TF capture dir for E1 arm (b) — the dir (with matching oracle)
whose `tf/probe/item_*.npz` produced the original TF screen receipt
`staging-step4/residual_pt_v1.json`; not named in `domshift_v1.json`,
do not guess it; (b) whether FREECAP rows carry working oracle labels
for E1's exact cell schema (notes NOT-verified item).

## 3. E2 Stage-0 — GENmimi lag sweep (runs before any space claim)

Lag convention (tool docstring, binding): lag L pairs `X[t+L]` with
`y[t]` in-sequence; peak at L>0 = features delayed by L frames.

Export step (worker, after §2 census): produce ONE npz matching the
tool schema — `X [frames,d]`, `y` frame broad-class labels (or
`spans` [start,end,class]), `spk [frames]`, `seq [frames]` (derive
from the sidecar `item_meta` filename slices; without `seq` the tool
treats the file as one sequence and lag would cross item boundaries —
acceptable only for the pipeline smoke, not for the audit run).
Pipeline smoke on the existing RT sidecar (schema already
`X,y,spk,item_meta`; expected: runs, lag 0 strong — pipeline check
only, NOT GENmimi evidence):

```bash
$STAGE/cpu.sh python3 standalone/genmimi_lag_sweep.py \
  /home/gabriele/upb-runtime/exp/nc1/TFPROBE-M1/FREECAP/m3_phone_v1_labels.npz \
  --out rt_sidecar_lag_smoke.json --max-lag 5 --seed 20261226
```

Audit run (GENmimi cell, seed/bootstrap mirror `domshift_v1.json`
`seed=20261226, bootstrap_b=500`):

```bash
$STAGE/cpu.sh python3 standalone/genmimi_lag_sweep.py GENMIMI_EXPORT.npz \
  --out genmimi_lag_sweep.json --max-lag 5 --seed 20261226 \
  --bootstrap 500 --null-shuffle
```

Expected output fields: `lags[]` per-lag `auc_macro`/`auc_per_class`/
`excluded_classes`/`ci95`/`lo95`, `best_lag`, `split` (speaker lists),
`null_shuffle` arm. Phone-span pooling (notes Stage-0 second check) is
NOT in this tool: if the lag sweep is flat, pooling is a separate
upstream step (average `X` within phone spans, then the same
speaker-disjoint probe form) — record it as not-yet-done, not as done.

## 4. E1 — free-run residual head vs TF-carried (screen, existing code)

Run form (arm (a) = primary free-run panel, speaker-disjoint by
construction in the screen; arm (b) = `--freecap-tf` G2b block,
TF-trained heads evaluated on the SAME primary free-run test items,
`transfer_gate` diagnostic):

```bash
$STAGE/cpu.sh python3 $RES --freecap $FREECAP_PT --oracle $ORACLE \
  --freecap-tf TF_DIR --oracle-tf TF_ORACLE \
  --out e1_residual_screen.json --seed 20261226 --n-bootstrap 1000
```

(`TF_DIR`/`TF_ORACLE` from §2 census resolution; `--n-bootstrap 1000`
per notes E1, screen default is 200 — do not accept the default run
as E1.)

Gates (screen constants, unchanged): G1 best plan tap
(`L12/L20/L12+L20/EOS`) elapsed-matched AUC ≥ 0.80, bootstrap
lo95 ≥ 0.75, margin ≥ 0.15 over best baseline, PLUS the
active-contrast (1–2-left vs ≥6-left) co-gate at the same floor +
margin. Carried TF arm: G2 form ≥ 0.75 on the free-run test,
DIAGNOSTIC ONLY.

**BLOCKED — `dur_prior`:** the amended E1 gate includes a `dur_prior`
baseline (elapsed frames vs text-length-expected remaining; notes
E1, Neon Q4). Verified absent from `residual_head_screen.py` code
(present only in notes/review docs). Nearest existing arms are
`clock_t_lsym` / `clock_t_lsym|mlp` (ridge/MLP on `[t, Lsym, t/Lsym]`)
— related, NOT `dur_prior`; never relabel them. Until the coordinator
adds a `dur_prior` arm (out of this prep's ownership), any E1 run is
PROVISIONAL "G1-form without dur_prior" and its margin is computed
vs the existing best baseline only. The screen output JSON strips
scores (`strip_block`), so `dur_prior` cannot be reconstructed
post-hoc from the receipt alone.

Sign-corrected decision rule (notes E1, Neon Q4 — compare arm (b)
G2b carried AUC vs arm (a) on the same free-run test):

| Observed | Reading |
|---|---|
| (a) passes G1-form | Plan readout exists in deployment domain; residual head viable as serving-side monitor (FSM governance still separate) |
| (b) ≪ (a) | TF-specific leakage inflated the original TF screen (AUC 1.000 TF artefact) |
| (b) ≈ (a) ≥ 0.75 | TF readout transfers to free-run; leakage reading not supported |
| (a) fails, Z ≈ plan | Remaining content is acoustics-bound; serving verification should be acoustic-verifier style (SSL frontend, Tamil pattern), not a plan head |
| plan ≈ clock/dur_prior | Position/duration tracking, not remaining content — H_readout dead for tested taps |

## 5. E2 main — three spaces, matched paths (after Stage-0)

PT phone-span broad-class probes, TFPROBE-M1 labels,
speaker-disjoint, frozen thresholds (notes E2). Space and path are
never pooled; each row below is its own cell:

| Space | Native path | Waveform-re-encoded path |
|---|---|---|
| (i) Mimi codec latents | RT sidecar / GENflow latents | GENmimi cell (`gen_mimi_dir`), lag-corrected per §3 |
| (ii) wav2vec2-xlsr SSL h8/h12 | RT wavs (`rt_dir` items) | GEN wavs (`gen_manifest`/`gen_flow_dir` items); Tamil frontend identity: `ta_probe_extract.py` wav2vec2-xlsr-53 SSL h8 (corrected identity, notes §3) |
| (iii) Pocket FlowLM L12 taps | native FREECAP L12 taps (`gen_flow_dir` `tf/probe/item_*.npz`) | L12 extracted from re-encoded wavs — extraction reuse/census is a worker step, not proven here |

Wrong-plan control (iii only): variant-(a) wrong-plan generations.
L12 AUC surviving a wrong plan reads acoustics; collapsing reads the
plan echo. Historical falsifier stands: deranged cells ≈ 0.50 are
expected (faithful to the wrong plan), not a specificity failure.
Decision (notes E2): SSL-space transfer with latent collapse after
lag correction ⇒ acoustic verifiers live in SSL space; FlowLM-tap
transfer counts only with the wrong-plan control passed; all-spaces
collapse ⇒ GEN-domain training required everywhere. Probe code for
(ii)/(iii) is existing worker-side tooling (domshift/Tamil lineage) —
this prep does not rewrite it; §3's tool covers the Stage-0 Mimi cell.

## 6. Failure interpretation (both experiments)

| Observed | Reading | Next action |
|---|---|---|
| Lag peak at L≠0, GENmimi AUC ≫ 0.527 there | Capture-alignment defect; domshift H1 reading revised, E2 re-scoped | Re-extract/relabel GENmimi at corrected lag; rerun (i) |
| Lag 0 peak, ≈0.527 reproduced, null ≈ chance | Alignment defect not supported; H1 conditional stands for tested contrasts | Proceed to §5 as designed |
| Flat ≈ chance all lags (and pooling, when run, ≈ chance) | Phonetic erasure in Mimi space for tested contrasts | §5 (ii)/(iii) decide deployment space |
| Inverted AUCs (CI < 0.5) at best lag | Systematic geometry/sign misalignment, not a pure lag | Do not flip signs post-hoc; record as measured |
| Split/support refusal, missing taps/labels | INCONCLUSIVE (unmeasured cell), never negative | Census gap → fix inputs, rerun stage |
| E1: coverage <0.999 dominates test items | Primary contrast undefined on truncated items (screen excludes them) | Report counts; do not quote truncated-silence AUCs |

## 7. Negative-controls checklist (mapped to existing outputs)

| Control | Where it already exists | Expected behaviour |
|---|---|---|
| Shuffled labels | Screen arm `shuffled|<tap>|ridge` (primary panel) + lag tool `null_shuffle` arm / `--selftest` null | ≈ 0.50 matched/macro; above-chance ⇒ leakage in split or labels |
| Clock-only | Screen arms `clock_t_raw`, `clock_t_lsym`, `clock_t_lsym\|mlp` | ≈ 0.50 elapsed-matched by construction; global AUC is sensitivity only |
| VAD / acoustic ceiling | Screen arms `vad_energy_clock`, `vad_energy_clock\|mlp`; `Z\|*`/`Zw\|*` heads (classified baseline) | Plan must lift ≥0.15 over best of these (G1) |
| Raw EOS logit | Screen arm `eos_logit_raw` (skipped with reason if traces short) | Baseline in the same margin |
| `dur_prior` | **ABSENT from screen code** (§4 BLOCKED) | Required in amended E1 margin before authoritative E1 |
| Wrong-plan | E2 (iii) variant-(a) generations — not in `residual_head_screen.py` | Deranged ≈ 0.50 expected; L12 transfer claims void without it |
| Coverage sensitivity | Screen `coverage_sensitivity` block (≥0.999 items only) | Primary reading must survive it |

## 8. Manifest template

`manifest_template.json` (this directory): cell schema (`panel`, mode,
`labels_source`, `taps` in screen canonical names) + one
`panel_row_example` reusing `panel_validate.py` field names exactly
(`filename, audio, ipa, language, prompt_audio, prompt_ipa,
prompt_source_filename, self_prompt, split{prompt_s,
target_start_s}`). Prompt≠target rule encoded in the template and
enforced by the validator (§0 smoke). Placeholder paths fail the
validator by design until worker paths are substituted.

## 9. READY vs BLOCKED per step

| Step | Status |
|---|---|
| Lag tool + tests + selftest | READY (Mac-proven §0); worker deploy + SHA-256 recording is a coordinator step |
| Manifest template form | READY (Mac-proven §0/§8); worker PANEL rows BLOCKED on real paths |
| Census commands (§2) | READY to run; results BLOCKED until LAN window |
| E2 Stage-0 export (`seq` from `item_meta`) | BLOCKED on GENmimi layout census |
| E2 Stage-0 audit run (§3) | BLOCKED on export |
| Span-pooling companion check | BLOCKED (separate step, not built here) |
| E1 arm (a) authoritative | BLOCKED on census + missing `dur_prior` arm (provisional form runnable) |
| E1 arm (b) TF-carried | BLOCKED on TF panel path resolution (§2) |
| E2 three-space probes + wrong-plan | BLOCKED on Stage-0 outcome + extraction-reuse census |

## NOT verified on this Mac

- Any worker path, capture layout, oracle-label coverage, or GENmimi
  npz key set (all census §2 items).
- The TF capture dir/oracle for E1 arm (b); variant-(a) wrong-plan
  capture locations for E2 (iii).
- `rt_label_sidecar` exact `X` width/layout beyond the recorded
  integrity block; whether its frames admit a `seq` derivation
  without touching worker files.
- Span-pooling behaviour (not implemented here), SSL/L12 extraction
  reuse on the GEN wavs, and every E1/E2 number — no GPU, SSH, or
  download was used; TF numbers, when produced, stay diagnostic.


## Coordinator amendment 2026-12-27 (Neon Q3 adopted; governs §3-§7 interpretation)

1. **Stage-0a label-free paired diagnostic BEFORE the lag sweep:**
   per-utterance GENflow[i] vs GENmimi[i] frame-count delta, per-channel
   mean/std, and per-utterance cross-correlation lag. PRECONDITION
   (coordinator-verified): GENflow npz carries no filenames and GENmimi
   derives from FREECAP/pt/ev while GENflow is FREECAP/pt/tf — utterance
   identity between cells is NOT established (Neon's same-100 premise
   unconfirmed). LAN must first establish identity (paired re-capture
   from the same wavs or filename-carrying capture); if identity cannot
   be established, fall back to per-cell frame-count/channel statistics
   and say so. Constant lag vs per-item drift vs emb_mean/std mismatch
   vs codec SNR are separable only with this pairing.
2. **Span pooling added to E2:** phone-span-pooled and span-interior
   (>=3-frame spans) probing alongside frame-level, to separate 80 ms
   quantization/alignment jitter from phonetic erasure. A flat global
   lag sweep alone never licenses "erasure".
3. **E1 baselines corrected:** matching is joint (t, Lsym_bin) strata —
   clock_t_lsym is NOT 0.50 by construction (within-bin Lsym variation
   remains; RESIDUAL_HEAD_NOTES §3). Required joint baseline:
   (Z/VAD + phoneme-weighted dur_prior + clock) additive — dur_prior
   from phone identities/boundaries, not symbol count alone. Wrong-plan
   counterfactual enters E1 (not only E2). Interpretation of
   (b) << (a) splits into TF-leakage vs TF->free-run domain shift,
   discriminated by the reverse direction (free-run-trained tested on
   TF) + wrong-plan cells. Coverage<0.999 exclusions must be reported
   as a separate stratum (the head's serving targets are exactly the
   truncated/runaway cases).
4. **Lag-tool null caveat:** synthetic shuffled null macro-AUC 0.5547
   (best-of-lags 0.5712) is above chance — small-fold/multi-class bias
   must be calibrated per real-data fold sizes before null_shuffle is
   used as a gate; report null distribution, not a point.
