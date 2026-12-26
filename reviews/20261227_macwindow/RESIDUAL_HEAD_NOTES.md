# Residual-content head screen — implementation notes (2026-12-27, Mac-only)

Status: **LAN-ready script + synthetic verification only.** No real
capture was read, no worker was contacted, no result on real data
exists. Binding design: `reviews/20261226_macwindow/EOS_TAXONOMY.md`
§4.1 + the §4.3 coordinator amendment (Neon). Gates are the ‡ proposed
thresholds there; they need their own pre-registration / owner GO
before binding use (nothing here ratifies them).

Deliverables:

- `experiments/r9/next/residual_head_screen.py` — the screen (numpy only)
- `reviews/20261227_macwindow/test_residual_head_synthetic.py` — synthetic tests

## 1. What the script does

Per-frame targets from the oracle alignment (`end_frame_by_phone`,
recognizer frames → codec frames by `//4`, the `m3_complete_head.py`
tiling): `remaining` (#phones with end ≥ t), `remaining_frac`
(remaining/Lsym, Lsym = item phone count), `complete` (remaining==0).
Heads are trained on the primary contrast **0-left vs ≥2-left**
(remaining==1 frames excluded) and evaluated:

- **elapsed-matched on (t, Lsym_bin) strata** (primary; pair-weighted
  within-stratum AUC, so a pure clock scores 0.50 by construction),
  plus t-only matched and global AUCs as sensitivities;
- the **active-speech contrast 1–2-left vs ≥6-left** (both classes
  pre-content-end, so post-speech silence is excluded by construction).

Arms: ridge + small numpy MLP (fixed seed, fixed recipe, no tuning on
test speakers) on taps **Z, L12, L20, L12+L20, EOS** (`z_pre_eos`, the
exact EOS-head input). Baselines on every table: clock `f(t)`;
`f(t,Lsym)` ridge on `[t, Lsym, t/Lsym]`; VAD-energy proxy
`f(||Z_t||, t, Lsym)` (skipped with a recorded reason if Z absent);
raw EOS logit; **Z-only ridge/MLP as the acoustic-ceiling baseline
(not confirmation)**; a shuffled-target ridge negative. A
remaining-fraction ridge regression block and an
alignment-coverage sensitivity (coverage==1.0 test subset) are also
reported. CIs are utterance-level (item-cluster) bootstrap.

Gates (§4.1 as amended §4.3): **G1** best plan head (L12/L20/L12+L20/
EOS) matched AUC ≥ 0.80, lo95 ≥ 0.75, and ≥ best baseline + 0.15 —
best baseline includes the Z ceiling, so a pass is a *plan lift over
acoustics + clock*, per §4.3.2. **G2a** PT-fit → AR free-run (carried
arm = PT-best plan arm, refit on all PT items), threshold 0.75.
**G2b** TF-fit → free-run, same threshold, labelled DIAGNOSTIC ONLY.
Absent panels/taps yield `NOT_TESTED` with reasons, never a pass.

Split: union-find components over **every** identity field present in
the manifest (`speaker`, `prompt_speaker`, `voice`, `prompt_voice`)
plus normalized text when verifiable; components go whole to one
side; disjointness on each field is re-verified after construction
and recorded (`split` block: `split_mode`, per-field train/test
values, `text_disjoint`, overlap counts). This fixes
`m3_complete_head.py:207`, which keyed on `speaker or voice` only and
logged no `split_mode`. Fail-closed (clear `SystemExit`, no output)
on: missing manifest/traces/oracle, npz↔trace count mismatch, mixed
step-tagged/untagged taps in one item, no universal plan tap, Z not
universal (unless `--allow-no-z`), no identity fields (unless
`--allow-weak-split`), degenerate split, single-class training target.

Loading mirrors `m3_complete_head.py` / `freecap_eval.load_free`:
npz files zipped positionally with `eos_traces.jsonl` rows, step tags
intersected across taps, conditional CFG row 0 taken.

## 2. Synthetic verification (this Mac, CPU, observed output)

```
PASS test_split_prompt_speaker_crossing_and_missing_fields
PLANTED G1=PASS best_plan=L12|ridge auc=1.000 lo95=1.000 best_base=vad_energy_clock=0.531 margin=0.469
PASS test_planted_l12_recovers_and_g1_passes
NULL G1=FAIL best_plan=EOS|ridge auc=0.577 best_base=Z|ridge=1.0 margin=-0.423
NULL Z-ceiling matched AUC=1.000
PASS test_null_z_only_does_not_pass_g1
G2a=PASS carried=L12|ridge auc=1.0 | G2b=PASS auc=1.0
PASS test_g2_transfer_paths_synthetic
ALL SYNTHETIC TESTS PASS
```

Planted case: signal `2.5 − 0.35·min(remaining,10)` in L12 dim 0 only
— recovered, G1 passes. Null case: same signal in Z only — the Z
ceiling reaches matched AUC 1.000 but G1 correctly FAILS (best plan
arm is noise, margin −0.42): the amendment's "lift over Z" rule is
what prevents an acoustic-only signal from masquerading as plan
readout. Fail-closed probes (paired-flag mismatch, npz/trace count
mismatch, Z stripped from every npz, census on an empty dir) all exit
nonzero with the recorded message. One real bug was found and fixed
by these probes: canonical tap keys conflated npz key `z_pre_eos`
with item key `EOS`, silently disabling the EOS arm; the test now
asserts `EOS|ridge`/`EOS|mlp` exist.

Run it: `python3 reviews/20261227_macwindow/test_residual_head_synthetic.py`

## 3. Target-representation risks (read before trusting any LAN result)

- **Clock/Lsym leakage is only partly removed by (t, Lsym_bin)
  matching.** Bins are coarse (exact Lsym if ≤5 distinct values, else
  quintiles), and Lsym here is the *alignment-filtered* phone count
  from the oracle, not raw prompt symbols — a duration proxy, so
  `t/Lsym` is a static expected-progress baseline, not knowledge of
  speaking rate. Within-bin rate variation is exactly what matched
  pairs exploit, so a head that encodes *speed* (fast vs slow item)
  rather than remaining content could still lift. The active
  1–2 vs ≥6 contrast and the global-vs-matched gap are the checks;
  report them, do not pool them away.
- **Plan vs acoustics (`z_pre_eos`/L12/L20 vs Z).** L-taps are
  upstream of the acoustic latent, but in free-running generation
  they are also functions of the generated history — a "plan" head
  can read back acoustics the backbone just generated. The Z ceiling
  bounds the purely acoustic read; a lift over it is necessary, not
  sufficient, evidence for plan readout (cf. variant-(a): wrong-plan
  generations are faithful to the wrong plan, so deranged-plan cells
  are expected ≈0.50 and are not a specificity failure).
- **0-left includes the post-speech silence tail.** Primary-contrast
  performance can be earned on silence-vs-speech (VAD sliver). That
  is why §4.3.3 requires the active contrast and the VAD separation
  on 0-vs-≥2 beside it; G1's margin over the VAD/Z baselines is the
  gate-level guard.
- **Labels are recognizer alignments of generated audio.**
  `remaining` counts only phones present in `end_frame_by_phone`
  (unreached phones are not counted); coverage<1 items shrink the
  count. The coverage sensitivity block recomputes the two gate arms
  on coverage==1.0 items only — a G1 pass that vanishes there is a
  label artefact until shown otherwise. A 1-frame spurious phone
  visit also flatters completion (EOS_TAXONOMY §1.9 audit still owed).
- **Elapsed t is the ordinal capture position**, not the step tag;
  gaps in step tags would compress time. EOS-logit alignment is
  positional-prefix and its length mismatch count is recorded per
  panel (`eos_len_mismatch_items`) — check it before trusting the
  EOS-logit baseline's exact value.
- **Best-arm selection is over the pre-registered tap set on the test
  speakers** (the §4.1 gate form); hyperparameters are fixed, but the
  max over 8 plan arms inflates the point estimate slightly. The
  carried-arm rule for G2a/G2b limits transfer claims to that one arm.

## 4. What the LAN smoke must still verify (in order)

1. **Capture format on the real panels** (census command below):
   every PT npz carries `Z`, `L12`, `L20`, `z_pre_eos` + matching
   `*_steps`, shapes `[steps, 2, d]` / `[steps, d]`; npz count ==
   trace count. Record `eos_len_mismatch_items` from the first full
   run — a systematic off-by-one vs the capture steps must be
   understood before the EOS-logit baseline is quoted.
2. **AR H-tap presence** — the §5 prerequisite still owed: run the
   census on the AR capture dir. If L12/L20 are absent there, G2a is
   `NOT_TESTED` by construction and the ≤0.6 GPU-h AR capture block
   (§4.1) is the decision, not a silent skip.
3. **Manifest identity fields**: `prompt_speaker` present (or not) on
   PT and AR manifests; the split block must show both fields
   disjoint. If AR manifest text field is absent, text-disjointness
   reads `null` (unverifiable) — say so in the readout.
4. **TF panel for G2b**: TF captures store no generated Z
   (`tf_probe.py` payload), and labels need a GT-side oracle in the
   same `end_frame_by_phone` schema; without both, leave G2b
   `NOT_TESTED`. Do not feed free-run oracle spans as TF labels.
5. **Runtime/memory on real dims**: L12+L20 ridge is a ~2048-dim
   standardization+solve per fit (plus transfer refits); MLPs are
   30 epochs × minibatch Adam. Watch wall time on the worker CPU and
   lower `--mlp-epochs`/`--n-bootstrap` only by recording it in the
   receipt (a reduced bootstrap widens lo95 honestly, it does not
   rescue a gate).
6. **Independent review** of this script before any LAN result is
   authoritative (REVIEW_POLICY): the reviewer must read the loader,
   split, matched-AUC and gate code, not just this note.

## 5. Exact LAN commands

Set the paths to the deployed capture dirs on the worker first
(coordinator fills these from the stage tree; the screen reads them,
writes only its JSON receipt):

```sh
cd <UPB_STAGE_CHECKOUT>   # deployed tree with experiments/r9/next/
mkdir -p reviews/20261227_macwindow/lan
export FREECAP_PT=<worker path to FREECAP/pt cell dir>
export ORACLE_PT=<worker path to oracle_v1.json for that panel>
export FREECAP_AR=<worker path to FREECAP/ar cell dir>       # G2a, if captured
export ORACLE_AR=<worker path to oracle_ar_v1.json>          # G2a
export FREECAP_TF=<worker path to TF capture cell dir>       # G2b, optional
export ORACLE_TF=<worker path to TF oracle json>             # G2b

# 1) tap census (AR H-tap presence check) — cheap, no labels needed
python3 experiments/r9/next/residual_head_screen.py \
  --freecap "$FREECAP_PT" --freecap-ar "$FREECAP_AR" \
  --out reviews/20261227_macwindow/lan/taps_census.json --taps-census-only

# 2) primary screen (G1) on PT free-run captures
python3 experiments/r9/next/residual_head_screen.py \
  --freecap "$FREECAP_PT" --oracle "$ORACLE_PT" \
  --out reviews/20261227_macwindow/lan/residual_head_pt.json \
  --seed 0 --n-bootstrap 200

# 3) with transfers (G2a PT->AR, G2b TF->free diagnostic) when panels exist
python3 experiments/r9/next/residual_head_screen.py \
  --freecap "$FREECAP_PT" --oracle "$ORACLE_PT" \
  --freecap-ar "$FREECAP_AR" --oracle-ar "$ORACLE_AR" \
  --freecap-tf "$FREECAP_TF" --oracle-tf "$ORACLE_TF" \
  --out reviews/20261227_macwindow/lan/residual_head_pt_ar.json \
  --seed 0 --n-bootstrap 200
```

Read `gates.G1/G2a/G2b`, `split`, `panels.*.tap_census`,
`panels.*.eos_len_mismatch_items`, and `coverage_sensitivity` in the
receipt — in that order — before quoting any AUC.

## 6. NOT verified

- No result on real FREECAP/AR/TF captures (Mac-only synthetic only).
- Real npz step-tag/EOS-logit alignment, AR H-tap presence, and
  manifest `prompt_speaker` presence on the workers (§4 above).
- GPU/CPU runtime and memory at real tap dimensions (1024-d taps).
- Whether the ‡ gate thresholds themselves are ratified (owner GO +
  review still owed); this implementation encodes them, it does not
  approve them.

## Addendum 2026-12-27 (Neon review fixes)

Neon found blocking defects; fixed and retested synthetically (5/5 PASS):
G2b/G2a train–test leakage (identity exclusion), coverage<1 truncation
mislabel (primary restricted to coverage-complete), Zw causal windowed-Z
ceiling tap, MLP clock/VAD baselines, active-contrast G1 co-gate, G2a
lift-over-panel-baseline, MLP b2 init, t=common-steps alignment. Accepted
limitations (LAN preconditions before authoritative G1): dur_prior +
prompt-rate baseline not implemented; winner's-curse nested selection not
implemented; truncation-silence counterfactual not implemented;
bootstrap over utterances (use ≥1000 reps). Full classification:
`NEON_RECONCILIATION.md` §Q3.
