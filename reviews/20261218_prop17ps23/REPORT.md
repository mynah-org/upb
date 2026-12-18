# SEQPROP17P-S23 — paired readout, seed-23 replication of the 440-row pool (dgx, CPU only, 2026-12-18)

Paired readout of SEQPROP17P-S23 (dgx; prompt-aware 17% pool, train seed 23,
parent DEACQ-S23), mirroring §B (SEQPROP17P-S11, effective 440) of
`reviews/20261218_trim2s23prop17/REPORT.md`, with parent baselines from
`reviews/20261218_trim23l0/REPORT.md` and the §53 endpoint form
(`docs/SUPERVISED_TRACK.md` §53: DE Δ CI-upper ≤ +0.020, ES ≤ 0.095, PV macro
CI-upper ≤ +0.020, caps valid-only ≤3 form, ç recall context). No GPU job
queued; no queue entry created or modified; no manual scoring (every
recognition file was produced by a PASS queue entry and read here — §0). All
analysis Python ran on dgx via `~/fable-upb-staging/cpu.sh` after
`cd ~/upb && . standalone/env.sh`; worker writes were scratch only
(`/tmp/prop17ps23_20261218/` on dgx, left in place). Deliverables in this dir:
this report; scripts `analyze_trim2s23prop17.py`, `caps_typea.py`,
`make_panels.py`, `contrast_export.py`, `calib_de_cx.json`,
`calib_codec_de_cx.json`, `exposure_accounting.py` (all verbatim copies from
`reviews/20261218_trim2s23prop17/`), `exposure_accounting_s23.py` (adapted
copy, §5), `spec_dgx.json`, `spec_caps_dgx.json`; outputs `summary_dgx.json`,
`unpaired.csv`, `paired_de.csv`, `paired_es.csv`, `paired_pv.csv`,
`paired_stit.json`, `telemetry_rows.csv`, `caps_dgx_full.csv`,
`exposure_accounting.csv`, `exposure_by_language.csv`, `exposure.json`,
`apply_de500_prop17ps23_{real,codec}.json`,
`gen_de500_prop17ps23.summary.json`.

**Status: PROVISIONAL** (single s23 chain; s11 values from the trim2s23prop17
readout, re-measured here on hash-verified copies where paired).

**Headline answer: yes — the effective-440 pool passes every leg on seed 23
too, as written.** DE vs parent +0.0005, CI-upper **+0.0082** (≤ +0.020);
ES both forms ≤ 0.095 (pooled 0.0865 / mean-utt 0.0908); PV macro CI-upper
**+0.0088** vs parent (≤ +0.020) and PV caps valid-only **3** (≤3 form, at
the bound exactly; s11 was 2); ç recall 225/226 under both rules. The DE and
PV-macro margins are *wider* at s23 than at s11 (+0.0133 / +0.0175 CI-uppers);
the one leg with zero margin at s23 is the caps count (§6).

## 0. Scoring state, wait-check, cross-copy hashes

Label-only queue reads from dgx `~/upb-runtime/queues/standalone.json`:

- **Initial read (22:45Z, 2026-12-18):** `SA-E1-DGX-SEQPROP17P-23-{TRAIN PASS
  22:31:54Z, DE500-GEN PASS 22:35:07Z, DE500-SCORE PASS 22:37:49Z, E500-GEN
  PASS 22:40:50Z, E500-SCORE PASS 22:43:23Z, PV500-GEN RUNNING, PV500-SCORE
  PENDING}`. (The tasking estimate "PV SCORE done ~23:05Z" was conservative;
  the actual finish was earlier — next bullet.)
- **One adaptive wait + single re-check (22:50:24Z):** PV500-GEN PASS
  22:47:21Z, **PV500-SCORE PASS 22:49:46Z** — **all 7 entries PASS.** No
  manual scoring, no generation repeated, no further queue polling.

Recognition SHA-256 (native dgx, `recognition.complete` marker present for
every file read): candidate DE `36113751…`, ES `1b764795…`, PV `8a7c26be…`;
parent DEACQ-S23 DE `676f0a0d…` (bit-identical to the file used in
trim23l0/cleanarms), PV `1bdb701d…`. Cross-worker copies dgx2→local→dgx
(SEQPROP17P-S11 DE `736cb354…`, ES `de723dff…`, PV `a9c85a1c…`, train config
`d34e0456…`, telemetry) were hash-verified identical at source, locally, and
at destination; the mirror root `/tmp/prop17ps23_20261218/nc1mirror/` holds
symlinks to the deployed tree for native dgx arms and the verified copies
above, so cross-seed numbers are bit-identical to running them on dgx2.
Manifests hashed **in place** on dgx: PROP17P pool
`staging-prop17p/replay_prop17p.jsonl` `fa8731f4…` (461 lines; identical hash
on dgx2) and ES donor `exp/s1/es_dose/R1.jsonl` `849d1c47…` — each identical
to the arm config's `manifests_sha256` (§1). Deployed
`identity_calib.py` `4a9628a7…` and `paired_recognition.py` `d34bebee…` on dgx
match the copies recorded in prior readouts.

## 1. Config verify (from `SEQPROP17P-S23/train/config.json`, this run)

| field | PROP17P-S23 actual | expected (tasking / s11 arm) |
|---|---|---|
| parent | DEACQ-S23@500 EMA, sha **`657efc17…`** (config-read) | DEACQ-S23 ✓ (s11 arm: DEACQ-S11 `540bfcdb…`) |
| `replay_rows` (trainer-effective) | **440** | **440 ✓ exact** |
| `replay_rows_by_language` | cs58, **de82**, en56, hi48, it64, sw61, xh12, yo59 | **de 82 ✓**; identical row-for-row to s11 arm ✓ |
| `dropped_prompt` | [0, 0, **21**, 0] | **21 ✓ exact** (identical vector to s11) |
| pool file | `staging-prop17p/replay_prop17p.jsonl` sha **`fa8731f4…`** (hashed in place, 461 lines) | identical file/hash on both workers ✓ |
| λ_vel / eos / z / null / share / seed / steps | 1.0 / 0.01 / 0.0 / 0.0 / 0.25 / **23** / 500 | ✓ (only seed + parent differ from s11) |
| donor | es R1, 241 rows, 3520.771 s, sha `849d1c47…` | identical to s11 ✓ |

The s23-vs-s11 cross-seed paired contrasts below therefore compare two
checkpoints trained on the *identical* pool file, donor, recipe and steps,
differing only in train seed (23 vs 11) and parent checkpoint
(`657efc17…` vs `540bfcdb…`); they are descriptive seed differences, not
gates. Telemetry (context, MEASURED): late (step ≥50) median
`anchor_vel_weighted_ratio` 0.0135 (S23) vs 0.0133 (S11 arm, copied file) —
same aggregate anchor dose class.

## 2. DE retention vs parent (primary) and vs SEQPROP17P-S11 (seed replication)

| contrast | S23 pooled (mean-utt) | baseline pooled (mean-utt) | paired Δ 95% CI (own, 20000) | STIT CI | caps S23/base |
|---|---|---|---|---|---|
| vs parent DEACQ-S23 | 0.0824 (0.0871) | 0.0822 (0.0866) | **+0.0005 [−0.0071, +0.0082]** | +0.0005 [−0.0070, +0.0082], sign p = 0.826 | 4 / 3 |
| vs PROP17P-S11 (cross-seed, descriptive) | 0.0824 (0.0871) | 0.0852 (0.0887) | **−0.0016 [−0.0108, +0.0072]** | −0.0016 [−0.0110, +0.0072], sign p = 0.824 | 4 / 6 |

Units 100, coverage 1.000 throughout; W/T/B vs parent 43/17/40
(better/tied/worse), vs S11 39/19/42. Reading (MEASURED):

- **Primary endpoint PASSES with a wider margin than s11:** point +0.0005
  ≤ +0.015; **CI-upper +0.0082 ≤ +0.020 (margin 0.0118; s11: +0.0133, margin
  0.0067)**; both bootstraps agree to 0.0001; CI straddles 0 (retention
  within bounds, not equivalence). DE caps 4 vs parent 3 — item-count level,
  all v2 Type-A HIGH (§4).
- **Cross-seed:** S23−S11 = −0.0016 ∋ 0 on both bootstraps — no measurable
  seed difference on DE at this pool (bounded ≤ +0.0072 on the worsening
  side; not an equivalence claim).

## 3. ES and PV

**ES.** S23 ES pooled **0.0865** / mean-utt 0.0908, caps 0 — **both forms
≤ 0.095 PASS** (margins 0.0085 pooled-form / 0.0042 mean-utt; wider than s11's
0.0892 / 0.0919). The tasking's "paired vs parent" ES contrast does not exist
as a computation: the DEACQ-S23 parent recognition is a DE-only panel (100 de
items, COMPLETE, read here — the same reason the s11 readout paired ES
against PROP25R/PROP10P, not the parent); there is no parent ES recognition
file to pair against. The replication paired contrast is vs the s11 arm:
S23−S11 = **−0.0011 [−0.0114, +0.0118]** (own; STIT [−0.0113, +0.0119], sign
p = 0.053 — interval just touches 0; no superiority claim either form),
53/13/34 better/tied/worse, caps 0 vs 0. The §53 ES leg is the absolute form
in any case, and it passes on both metrics at s23.

**PV vs parent DEACQ-S23:** macro Δ **−0.0067**, own stratified CI
[−0.0237, **+0.0088**] — **CI-upper +0.0088 ≤ +0.020 PASS (margin 0.0112;
s11 arm vs its parent: +0.0175, margin 0.0025)**; STIT pooled-valid −0.0067
[−0.0242, +0.0085] agrees (sign p = 0.583). Per-language valid Δ vs parent
(12 units each, all intervals straddle 0): cs +0.0055, en −0.0062, it −0.0018,
sw −0.0065, xh −0.0243. Caps valid-only **3** (en 1, sw 1, xh 1) vs parent 0 —
**passes the ≤3 form at the bound exactly (zero margin; s11 arm: 2)**;
all-lang caps 15 (yo 11, hi 1 invalid) vs parent 12. STIT sentence-wise on
valid caps: 3 worse / 0 better, p = 0.25 — item-count level.

**PV vs PROP17P-S11 (cross-seed, descriptive):** macro **+0.0015**,
own stratified CI [−0.0098, +0.0130] ∋ 0 (STIT pooled-valid +0.0015
[−0.0098, +0.0135], sign p = 0.504); caps valid-only 3 vs 2, all-lang 15 vs
12. Per-language valid Δ vs S11: cs +0.0052, en −0.0044, it −0.0069, sw
+0.0037, xh +0.0100. No measurable seed difference on PV PER; the +1 valid
cap is the whole cross-seed caps delta (§4/§6).

## 4. ç recall on DE500 wavs + Type-A caps

Same chain as prior readouts (`make_panels.py gen` join 100/100 →
`contrast_export.py --pairs "ç:x"` (coverage 296/296: 226 ç + 70 x read) →
`identity_calib.py apply --one-vs-rest`, both calibrations). Recall only is
gated at n=226 ç (x FA at n=70 reported as counts, no verdict, per cxreview):

| arm (DE500 gens) | rule | ç judged / read | recall | x judged (counts only) |
|---|---|---|---|---|
| **PROP17P-S23** | real −3.8497 | **225/226** | **0.9956 PASS** | 3/70 |
| **PROP17P-S23** | codec −3.7168 | **225/226** | **0.9956 PASS** | 2/70 |
| PROP17P-S11 (reference) | real / codec | 226/226, 226/226 | 1.0000 | 4/70, 2/70 |

**ç recall PASS (≥0.95) under both rules** at s23 (one token under the full
denominator; s11 was at the full denominator — no claim at n=226).

Type-A (`caps_dgx_full.csv`, v2 rule): S23 DE caps **4/4 valid Type A HIGH**
(`A_silent`, trails 5.8–10.3 s, PERs 0.067–0.082); ES 0 caps; PV valid caps
**3/3 v2 Type A** — en HIGH (`A_silent`, trail 13.4 s, PER 0.326), sw and xh
MEDIUM-quality (`A_silent`, trails 16.6 / 15.6 s, PERs 0.407 / 0.425; counted
in the ≤3 form total, not in HIGH evidence — contrast s11's two valid caps,
both HIGH). Invalid-language PV caps 12 (yo 11, hi 1) LOW INCONCLUSIVE.
Parent references re-classified here: DEACQ-S23 DE 3/3 v2 Type-A HIGH; PV
valid 0, invalid 12 LOW. S11 arm reference (B caps, trim2s23prop17): DE 6/6
Type-A HIGH, PV valid 2/2 Type-A HIGH. Cap *type* is unchanged in both seeds —
silent-after-completion EOS-margin failures; the frontier movement is in
count and macro PER, not failure mode.

## 5. Exposure accounting (s23 row)

`exposure_accounting_s23.py` (method verbatim from
`reviews/20261218_trim2s23prop17/exposure_accounting.py`: dedup by filename,
validated prompt-assignment simulation — simulated effective counts match
the trainer config **exactly**; draws = steps × replay_rows_per_step from
the arm config). Full tables: `exposure_accounting.csv`,
`exposure_by_language.csv`, `exposure.json`.

| pool | pool rows (raw → deduped) | effective rows | dropped_prompt | effective seconds (unique) | mean row dur. | draws | mean reps/row | expected presented s |
|---|---|---|---|---|---|---|---|---|
| **PROP17P-S23** | **461 → 461** | **440** | **21** | **3652.9** | **8.30 s** | 3000 | **6.82×** | **24906** |
| PROP17P-S11 (reference) | 461 → 461 | 440 | 21 | 3652.9 | 8.30 s | 3000 | 6.82× | 24906 |

The s23 row is arithmetically identical to s11's because the pool file is
byte-identical on both workers (`fa8731f4…`) and steps/per-step match
(500 × 6 = 3000) — verified by running the method on the s23 config here
(simulated 440 / 21 drops match `config.json` exactly; sixth validation of
the simulation). Per-language (s23): de 82 rows, 1169.3 unique s, 30
speakers, 13 simulated drops; it 64 rows, 627.7 s, 8 drops; xh 12 rows,
76.5 s (`exposure_by_language.csv`). Presented exposure is again flat at
~24.9k s — the pool trades unique seconds for repetitions/row (6.82× here
vs 4.77× at PROP25R / 11.63× at PROP10P, prior readouts). Actual per-row draw
counts were not exported by the trainer (NOT-verified, §7) — 3000/440 is the
expectation under uniform sampling.

## 6. Seed-replication verdict — does the 440-row pool pass all legs on s23?

| leg (bound) | PROP17P-S23 (this readout) | PROP17P-S11 (trim2s23prop17 §B) | verdict s23 |
|---|---|---|---|
| DE Δ vs parent, point ≤ +0.015 / CI-up ≤ +0.020 | +0.0005 / **+0.0082** (margin 0.0118) | +0.0052 / +0.0133 (margin 0.0067) | **PASS** |
| ES ≤ 0.095 (pooled form; mean-utt form in parens) | 0.0865 (0.0908) | 0.0892 (0.0919) | **PASS both forms** |
| PV macro CI-up vs parent ≤ +0.020 | **+0.0088** (margin 0.0112) | +0.0175 (margin 0.0025) | **PASS** |
| PV caps valid-only ≤ 3 | **3** (parent 0) | 2 (parent 1) | **PASS at the bound** |
| ç recall ≥ 0.95 (context) | 225/226 both rules | 226/226 both rules | **PASS** |
| exposure | 440 eff., 3652.9 s, 6.82× | identical | identical |

**Answer: yes.** Every leg that passed at s11 passes at s23 on its
preregistered form, and the two PER legs pass with *wider* margins at s23
(DE CI-up 0.0082 vs 0.0133; PV macro CI-up 0.0088 vs 0.0175 — both bootstrap
methods agree within 0.0003 at s23, so the wider margins are not a method
artifact). The cross-seed paired contrasts are all ∋ 0 (DE −0.0016, ES
−0.0011, PV macro +0.0015), i.e. no measurable seed effect on PER at this
pool; parity statements are within-bounds retention, equivalence established
nowhere.

The one qualification that matters: **the PV caps leg sits exactly on its
bound at s23 (3 valid caps)**, where s11 sat one item under (2). The two-seed
observed set {2, 3} is entirely ≤ 3, so the as-written form verdict passes in
both seeds; but the bound equals the observed maximum, and two of the three
s23 valid caps are MEDIUM-quality items (sw PER 0.407, xh PER 0.425) whereas
both s11 valid caps were HIGH. A seed-general claim "this recipe's PV valid
caps ≤ 3" is therefore **INCONCLUSIVE at ±1 item resolution** (n=2 seeds,
counts 2 and 3) even though the per-seed form verdicts are PASS/PASS.
Evidence class: MEASURED paired contrasts (own bootstrap 20,000 reps, seed
20261217 sequential as in this family; STIT cross-check 10,000 reps default).

Frontier consequence: the PV minimum-replay bracket **(258, 440]** effective
rows from trim2s23prop17 §B5 is now a two-seed result at its upper end — 440
passes all legs at s11 and at s23. That strengthens (does not change) the
§B5 recommendation to stop the downward search: 258 fails PV on both legs at
s11, and 440 now passes twice. If pool size is not binding, PROP25R (629 eff.)
remains the widest-caps-margin proven point (0 valid caps, single s11 seed);
choosing between pools is a coordinator decision — this readout queues
nothing.

## 7. NOT verified / limits

- **No listening anywhere**; all quantities are recogniser-mediated
  (PER/caps) or window-posterior constructs (ç|x). Generated-vs-codec
  domain gap for the codec rule remains unmeasured (cxreview F5).
- **ES paired-vs-parent does not exist** (§3): DEACQ-S23's recognition is
  DE-only (100 de items verified here); ES is read on its absolute §53 form
  (pass, both metrics) and paired cross-seed vs the s11 arm. Any ES
  *retention-vs-parent* statement would be unsupported.
- **Queue/provenance:** initial label read + one adaptive re-check (§0);
  `recognition.complete` markers verified present this pass for every native
  file and the sources of the copied s11 baselines. DEACQ-S23's DE file is
  bit-identical to trim23l0/cleanarms (`676f0a0d…`); its E500 queue-label
  anomaly recorded in trim23l0 §0 was not re-read here — scoring provenance
  beyond hash + marker is NOT verified. Checkpoint hashes beyond config
  parentage not re-verified (parent shas config-read: S23 `657efc17…`, S11
  `540bfcdb…`).
- **Two seeds, one chain each.** Every parity statement is retention within
  the §53 bounds; CIs straddle 0 wherever parity is claimed and equivalence
  is established nowhere. Cross-seed paired contrasts are descriptive
  differences of two checkpoints (same pool file/donor/recipe; only seed +
  parent differ, §1), not gates.
- **Caps leg thinness (§6):** valid caps 3 = bound at s23 (2 at s11); the
  seed-general caps claim is INCONCLUSIVE at ±1 item. Two of the three s23
  valid caps are MEDIUM-quality (PER ≥ 0.40) — counted in the form total,
  not HIGH evidence. Invalid-language caps (yo 11, hi 1) are LOW quality /
  INCONCLUSIVE everywhere. Type-A legs reuse triage v2 thresholds verbatim;
  per-item continuous metrics are in `caps_dgx_full.csv`.
- **ç legs:** eval100 recall only (296 tokens: 226 ç + 70 x read); x FA
  counts at n=70 carry no verdict by design (cxreview). EXP-scale FA cells
  were not run on these generations.
- **Pool prompt-drops / draws:** per-row drop lists are not exported by the
  trainer; the simulation reproduces the s23 config's effective counts (440,
  de 82, 21 drops) exactly from the pool file alone. Actual per-row draw
  counts are NOT-verified — repetitions/row are expectations under uniform
  sampling.
- **Bootstraps:** family analyzer own-boot 20,000 reps, seed 20261217
  (sequential over pairs, as in every prior readout of this family); STIT
  cross-check 10,000 reps (paired_recognition default). Gated-form CIs agree
  between the two bootstraps to ≤0.0003 on every contrast here.
- Worker scratch `/tmp/prop17ps23_20261218/` on dgx (scripts, mirror copies,
  token extracts `gen_*.jsonl` / `genpanel_*.jsonl`) left in place for
  reproducibility (dgx2 was read-only: hashes + file copies out). Nothing
  outside scratch + this dir was written. No commits were made by this
  readout. No GPU queueing.

## Appendix — commands executed (dgx via `~/fable-upb-staging/cpu.sh` after
## `cd ~/upb && . standalone/env.sh`; STIT pin `~/upb-runtime/stit/8b9631f/src`)

Scratch: dgx `/tmp/prop17ps23_20261218/` (scripts + cx copies from this repo,
SHA-256 verified identical to local: `analyze_trim2s23prop17.py 8d3da8d1…`
(verbatim trim2s23prop17 copy), `caps_typea.py 63ccd0a7…`,
`make_panels.py d34fd0b2…`, `contrast_export.py 8c029a0b…`,
`calib_codec_de_cx.json ee3ab2b5…`, `calib_de_cx.json 4c1b232e…`,
`exposure_accounting_s23.py 7d7bd541…` (adapted copy; verbatim original kept
as `exposure_accounting.py c101600e…`), `spec_dgx.json 714c3d81…`,
`spec_caps_dgx.json 9acbe468…`; deployed `identity_calib.py 4a9628a7…` and
`paired_recognition.py d34bebee…` on dgx, verified this pass). Cross-worker
copies (§0) hash-verified at all three points (source dgx2 / local staging /
destination dgx). Manifests hashed in place: PROP17P pool `fa8731f4…` + ES
donor `849d1c47…` (dgx). One adaptive wait (sleep 150 s after the ç chain,
PV-SCORE then PASS at 22:49:46Z, §0); no manual scoring.

```
# dgx: paired readout + exposure + STIT cross-check + caps Type-A + ç DE500
~/fable-upb-staging/cpu.sh analyze_trim2s23prop17.py spec_dgx.json nc1mirror out
~/fable-upb-staging/cpu.sh exposure_accounting_s23.py exposure_out nc1mirror
PYTHONPATH=~/upb-runtime/stit/8b9631f/src ~/fable-upb-staging/cpu.sh \
  ~/upb/experiments/nc1/paired_recognition.py out/paired_stit.json \
  s23DE_vs_parent23=... s23DE_vs_s11=... s23ES_vs_s11=... \
  s23PV_vs_parent23=... s23PV_vs_s11=...
PYTHONPATH=... ~/fable-upb-staging/cpu.sh \
  caps_typea.py --worker dgx --spec spec_caps_dgx.json --nc1 nc1mirror --out caps_dgx_full.csv
~/fable-upb-staging/cpu.sh make_panels.py gen ~/upb-runtime/exp/s1/de_dose/eval_manifest.jsonl \
  ~/upb-runtime/exp/nc1/SEQPROP17P-S23DE-EMA/gen_de500/wav genpanel_de500_prop17ps23.jsonl
~/fable-upb-staging/cpu.sh contrast_export.py genpanel_de500_prop17ps23.jsonl gen_de500_prop17ps23.jsonl \
  --pairs "ç:x" --condition generated --role generated --model-name de_gen_prop17ps23_s23 \
  --stit-src ~/upb-runtime/stit/8b9631f/src --summary-out out/gen_de500_prop17ps23.summary.json
~/fable-upb-staging/cpu.sh ~/upb/experiments/r9/next/identity_calib.py apply \
  out/apply_de500_prop17ps23_{real,codec}.json calib_{,codec_}de_cx.json "ç,x" \
  prop17ps23_s23=/tmp/prop17ps23_20261218/gen_de500_prop17ps23.jsonl --one-vs-rest
```

Token-level extracts (`gen_*.jsonl`, `genpanel_*.jsonl`) remained in worker
scratch; reproducible from the commands above.
