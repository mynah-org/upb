# Independent review request — UPB LAN night 2026-12-28/29 (Neon XHigh)

Read-only review: do not edit, execute, launch, access credentials, or
grant GO. Confirm the END OF INPUT marker and file count in line 1.
You are asked to attack assumptions, not approve conclusions.

Tonight so far (coordinator-verified facts; challenge them):
- Worker dgx1 redeployed to HEAD 499618b4 (hash-verified), budget guard
  COMPLETE 230.859/380 GPU-h, STIT 8b9631f3, disk 341G free, queue drained.
- Stage -1 CPU: Amharic census executed two-build identical (16,866 rows /
  493 speakers exact; CH 3,187 tokens o1+o6 passes its gate; QW = 1 token;
  Q value UNFROZEN A1). KA-VEL2 census: staged FLEURS donor pool exhausted
  (461 rows; all 219 k' rows already used by KAVEL v1+v2; supply primary
  tokens = 0; counter validated against prep2 anchor 99/177/30/18).
  FLEURS ka_ge not in worker cache; CV ka absent.
- Arabic sec.d: pinned serving bundle consumes prompt_ipa only as a
  skip-guard (never acoustically); ar train pool 10,074 rows contain zero
  stress marks (Arm C dropped per round-3 gate); 2/10 diag ids sit in the
  staged heldout file, 4 in neither train nor heldout.
- R1(ii) strict-coverage recomputation over oracle spans: control gates
  pass (PT 0.9125, AR 0.9571 strict-complete at k=2); premature-band
  incomplete frac PT 4/18 (Wilson95 upper 0.452), AR 1/30 (upper 0.167);
  zero-premature premise holds at preregistered k=2, flips for PT at k=4.
- GPU Stage 0 queued/piped serially on dgx1: EOS battery preserve-panel
  baselines (D3A3000 raw running, D3b@3000-R1 EMA, D3A3000 EMA) plus S0
  parity pair (free-run capture without/with --attn cloned from a proven
  FREECAP-PT entry; planned identity comparison of wav hashes + EOS
  traces). Battery entries passed clone_guard with bundle rev e58f996.

Questions:
Q1 (upstream divergences): Attack the ranking D1 (target-end trimming) >
   D3 (CFG-guided EOS never trained) > D5 (end_on_pause). Is any rejected
   mechanism (min-frames, recurrent/FSM, threshold) actually still live?
   Is the SEQTRIM prevention evidence being over-read vs the inconclusive
   cure? What single experiment most discriminates D1 vs D3 vs on-manifold
   feedback (M0/M1) per GPU-hour?
Q2 (historical negatives + R1): Attack the three replication warrants
   R1/R2/R3 and any VALID NEGATIVE closures you judge premature (spot-check
   NEG-15/17/25/31 reasoning from the excerpts). Is k=2 the defensible
   primary for strict coverage given the PT k=4 flip, or is the premise
   actually reopened?
Q3 (Stage-0 execution): Attack the battery/S0 design as queued: raw+EMA
   baselines for D3A3000 (extra spend justified?), S0 parity via
   freecap+attn cloning (what identity metric exactly, what if armed
   capture perturbs silently?), Arabic arm-C drop and arm-B pool-IPA plan.
Q4 (next spend): Given budget 149.1 GPU-h remaining and §13.43 envelope,
   rank next GPU spends: M0/M1 on-manifold (torch port owed), trimmed-target
   continuation dose-form test (D1), guided-EOS anchor (D3), E-B end_on_pause
   serving A/B (D5), Arabic powered A/B, fixed-Tv. One schema only if you
   would kill an item outright.

Tag material claims [MEASURED FACT]/[HYPOTHESIS]/[UNVERIFIED]. End with a
verdict per question plus the single highest-value next experiment.


===== FILE 1: upstream D1/D3/D5 + bottom line =====
### D1 — Target-end truth (terminal silence inside training targets)
- **Sources.** Upstream `training/dataloader/loader.py:109` (`TRAIL_SEC =
  0.2`), `:130-143` (`_last_word_end`, post-#394/#397), `:190-198` (audio
  path) and `:239-246` (latent path): target ends at last spoken word
  + 0.2 s; unaligned-last-spoken-word ⇒ keep file end. UPB-native default:
  whole recording (`train_cpe_distill.py:170,175`); `UPB_TRIM_SILENCE`
  energy trim exists (`:141-159`) but `upbn/train.py:344-346` refuses it
  for the receipt-backed recipe.
- **Intentional?** UPB-native by design (no word alignments; independent-mate
  prompt contract replaces upstream self-split), so the *absence* of
  alignment-based ends is intentional; carrying whole-file trails is an
  inherited unchecked consequence (`HYPOTHESIS` on intent, `MEASURED` code).
- **Consequence.** The frame before the EOS positive is trailing silence of
  pool-dependent length; the head learns "silence of unknown duration, then
  stop". At 12.5 fps the measured tails are not subtle: replay pool trail
  median 0.18 s but p90 1.03 s, 24.7% >0.5 s, 10.0% >1 s (n=299, STIT
  `speech_bounds`, `reviews/20261222_neon_h1/H1_PREP.md:45-48` — `MEASURED`);
  donor AR median 0.13 s / p90 0.19 s (pool built trimmed at
  speech-end+0.15 s). Median sits at upstream's 0.2 s allowance; the p90 tail
  (5× allowance) is the exposure.
- **UPB evidence.** Prevention form **SUPPORTED**: SEQTRIM (energy-end
  +0.15 s pools, `experiments/r9/build_trim_manifests.py` rule:
  trim iff trail−pad > 0.10 s) PV caps 0 vs 5 untrimmed, replicated seeds
  11/23/47, DE intact (`SUPERVISED_TRACK.md:2329-2336,2361-2364`; triage:
  caps Type-A silent-tail 53/53, manifest trails >0.25 s in 69–97% rows).
  Cure form **INCONCLUSIVE**: §67 sb-trimmed replay (donor verbatim,
  pad 0.24 s) vs D3a@1000 — PV-late Δ 0.000 CI includes 0, PT-premature
  adverse point (`EOS_EVIDENCE_MAP.md` row 11). Step-3 cure halves but does
  not hold when PT donor untrimmed (caps 6 vs 12). Nov experiment-X negative
  bounds light-touch doses.
- **Smallest causal test.** Already the cleanest available: matched
  continuation, identical parent/seed/panel, pools differing **only** in
  target ends (energy-end+0.15 vs verbatim, prompt_audio untouched), read
  caps + wasted-trail + PER (SEQTRIM design). Remaining discriminator:
  upstream-strength rule (every row cut, incl. ≤0.25 s trails) vs precedent
  threshold rule — separates "tail mass" from "any trail at all".
- **Plausibility.** **HIGH for excess silence; MEDIUM-HIGH for caps8 tail;
  nil for premature** (removing it cannot create headroom). This is the
  only divergence with a measured UPB prevention effect.

### D2 — Stop threshold and tail frames (−1.0/exclude vs −4.0/keep 1–3)
- **Sources.** Public: `default_parameters.py` `DEFAULT_EOS_THRESHOLD =
  -4.0` (fetched at `9c26eb0` ‡), `text_chunking.py` guess 3 frames ≤4 words
  else 1 (+2 in `tts_model.py:801`), kept frames `_autoregressive_generation`
  (`tts_model.py:998-1010`: frames appended until `eos_step +
  frames_after_eos`). Trainer/UPB: `model.py:294-310`; eval `:377-384`;
  `upb_tts.py:171-178`.
- **Intentional?** UPB inherited trainer-eval constants deliberately
  (evaluator pinned; bridge docstring claims parity with the Mixed serving
  loop). Accidental only in that product-serving semantics were never
  re-decided after adopting trainer constants (`HYPOTHESIS`).
- **Consequence.** UPB stops ~1–3 frames earlier in the tail and needs a
  logit 3 units higher to fire at all. Both effects *reduce* silence —
  so residual 19.8% silence occurs **despite** the stricter rule.
- **UPB evidence.** Global bias shifts Δb∈[−4,+4] falsified as cure
  (§60/61: no shift cures PV-late; item-persistent). Upstream #347:
  threshold −10 still repeats 4/30 and cuts 32/180 healthy. Convergent.
- **Causal test.** None needed for direction (already falsified); a
  frames-after-EOS A/B would only quantify tail-frame accounting.
- **Plausibility.** **LOW (ruled out as cause; ruled in as non-fix).**

### D3 — CFG-guided EOS logit (trained nowhere, served everywhere)
- **Sources.** Serving: eval `:372` `z = z_null + cfg·(z_cond − z_null)`,
  EOS on guided z `:375`; same `upb_tts.py:166-171`, bridge `:124-129`.
  Training: UPB dropout passes supervise cond and null separately
  (`train.py:238-240`); §28 anchor matches EOS on conditioned pass only —
  stated limit in code (`objective3.py:128-130`, `acquire3.py:704-706`);
  r8 vel-null anchors uncond *velocity*, not EOS. Upstream public path has
  no CFG at all; upstream distillation *does* supervise guided z
  (`model.py:111-122,172-175`, `distill_cfg_coef`) with EOS head frozen —
  i.e. upstream trains the backbone so the **guided** state is in-distribution
  for frozen heads. UPB trains no guided pass in any objective.
- **Intentional?** Accidental gap, now documented in-code as a limitation
  (anchor section) but not closed. Evidence: limitation text added with
  §28 (2026-12-15 era), vel-null added later for velocity only.
- **Consequence.** `out_eos` is affine (`flow_lm.py:127` on main): guided
  logit = null_logit + cfg·(cond−null)_projected — an extrapolation whose
  crossing time need not match either trained pass. Free-run states drift
  further (TF→free transfer AUC 1.000→0.639, S74-08 `MEASURED`), compounding.
- **UPB evidence.** cfg=1: PER 0.168 but 54/100 caps; cfg=2: PER 0.104,
  1 cap; guided crosses (+0.91) where cond-only caps at −6.14 (`STATE.md`
  2026-12-15; `CFG1_VS_CFG2_DECOMP` cited there). §60/61 bias-at-cfg1 ≈ −2.8
  coincidentally equals D1's refit bias — noted in STATE, not causal proof.
- **Smallest causal test.** Per-frame decomposition on existing captures:
  cond / null / guided crossing times on capped vs completed items (CPU,
  traces already recorded). Training discriminator: guided-EOS anchor or
  guided-pass EOS loss at small weight vs matched control (the §64d owed
  form; factorised P1 in `reviews/20261228_eos2/` is the current design).
- **Plausibility.** **MEDIUM-HIGH for caps8; MEDIUM for excess silence**
  (guided firing late = silence accumulates while cond state already
  "done" but below −1). Cannot explain premature (none exists).

### D4 — Minimum-frames guard absence
- **Sources.** #319 (§2). UPB loops check EOS from step 0
  (eval `:361-377` trace starts frame 0; `upb_tts.py:155-172`).
- **Intentional?** Absence inherited with trainer semantics; never preregistered
  as a UPB serving decision (`HYPOTHESIS`).
- **Consequence / evidence.** Guard only suppresses frames 0–5 firings.
  UPB premature population ≈ 0 by oracle (row 16 above); Tamil-LoRA
  1–3-frame empties are a different (adapter-spike) regime
  (`EOS_PLAYBOOK.md` §7). EOF-traces replay (prior E-C) can count
  <6-frame crossings at zero GPU cost — still the right closure check.
- **Plausibility.** **~NIL for 19.8%/2.26%; slightly negative if adopted**
  (delays every stop by up to 5 frames on short items). **Do not adopt as
  a caps/silence remedy.**

### D5 — Voice-prompt ending (`end_on_pause` absent; fixed 5 s cut)
- **Sources.** Upstream serving `tts_model.py:1151` + `audio_utils.py`
  `end_on_pause` (‡ at `9c26eb0`: pause 0.08 s default in fetched file).
  UPB training prompt = first 5.0 s samples exactly
  (`train_cpe_distill.py:173`); serving `upb_tts.py:85` same cut, raw Mimi
  encode `:93`. Grep this pass: no `end_on_pause` anywhere in
  `upbn/ inference/ scripts/eval_upb_native.py runtime/cpe/neon_cpe/`
  (`MEASURED`).
- **Intentional?** Train/serve matching within UPB-native is deliberate
  (5 s both sides); divergence is against the **foundation's** pretraining
  distribution (pause-ended prompts, word-boundary cuts + #311 trim
  augmentation). Accidental inheritance, not a stated UPB design claim.
- **Consequence.** Prompts ending mid-speech/mid-word are OOD for the
  foundation backbone UPB fine-tunes; upstream measures bursts/wrong-first-
  word from exactly this. UPB-native training re-teaches the regime
  (every UPB prompt ends at 5.0 s arbitrary point), partially closing it
  for full-UPB checkpoints but not for foundation-adjacent behaviour
  (short continuations, 100–500 steps).
- **UPB evidence.** NEXT_LOG `xpath.py`: upstream pause-ending applied to
  Mixed23 fixed the failing-prompt echo 4→0/10 at cfg2 — but same-code
  control showed echo is a weights property, not serving omission
  (mitigation, not cause). No UPB-native E-B A/B run yet.
- **Smallest causal test.** Prior E-B unchanged: one checkpoint, matched
  seeds/panel, raw vs pause-ended prompts; read caps/empty/burst/first-word.
  Upstream predicts burst/first-word move, caps unchanged — any caps move
  puts prompt-start state in the causal path.
- **Plausibility.** **MEDIUM for onset/burst defects; LOW-MEDIUM for
  caps8/silence** (`HYPOTHESIS` until E-B).

### D6 — Prompt-length regime (5 s vs full-length)
- Upstream #344: 6-layer students trained on 5 s prompts "end early on long
  prompts" (>12 s prompt WER 21–31% → 2–10% full-prefix; upstream-reported,
  prior audit §2). UPB trains **and** serves at 5.0 s, so the regime never
## 7. Bottom line for UPB (ranked, evidence-tagged)

1. **Keep target-end trimming at pool build; do not expect continuation
   training alone to cure established caps.** Prevention SUPPORTED
   (MEASURED, 3 seeds); cure INCONCLUSIVE on locked rule. Next
   discriminator is dose-form (full upstream-strength cut vs threshold
   rule), not another trim-vs-not repeat.
2. **Close the guided-EOS gap or bound it.** CPU decomposition first
   (existing traces); training form is P1/guided-anchor designs already
   in `reviews/20261228_eos2/`. Upstream distillation proves guided
   states *can* be supervised with frozen heads — UPB currently
   supervises neither guided z nor guided EOS.
3. **Run E-B (`end_on_pause` A/B) before any prompt-policy change.**
   Cheapest open serving divergence; upstream predicts onset-only effects.
4. **Do not adopt** min-6 guard, threshold moves, bucketing (EOS-neutral
   here), or upstream weights/configs wholesale. Each is either wrong-
   direction (D4), falsified (D2), throughput-only (D7), or a different
   language/data regime (#344/#353).
5. **Measure runaways like Farsi does:** median + runaway count over
   ≥3 seeds for checkpoint selection; single-seed means are unrankable
   (their 0.586 swing on identical weights). UPB's caps8 pooled-seed
   discipline already points this way; extend it to raw-vs-EMA pairs (D10).

## 8. NOT VERIFIED / worker checks owed (exact)

No SSH was performed (scope). Each item names the exact check:

1. **Vendored tree identity (column 1).** On each DGX:

===== FILE 2: negatives audit counts + R1-R3 spec =====
  (Viterbi state encoding, duration bands as content rates, uncalibrated
  recogniser, replay-as-serving-selector). The underlying quantity is unknown,
  not negative.
- **NOT ACTUALLY EXECUTED** — design-only, gated off, refused as written, or
  absent from the record. An untested form is not a falsified form.
- **REPLICATION WARRANTED** — exactly three items (§5), each with a concrete
  defect or new evidence, a redesigned causal test, and a reason to precede
  the planned §13.43 GPU order.

Every row carries receipt citations. A row whose decisive receipt could not be
read in this checkout is marked UNVERIFIED-in-part in §6 (numbers then rest on
`FINDINGS.md`/`STATE.md` transcription, which is itself cited).

## 2. Defect-class accounting (where each known class bites)

| Defect class | Instances in this audit | Disposition |
|---|---|---|
| Replay-language filtering / stale launcher | SEQ46-01 (DE slice silently excluded, §37 verdict invalid), SEQ46-02 (dgx2 hard-coded r9pool7s; SEQDIST-S23/SEQZ1 misattributed), S74-01 (TAMIL1 zero-AR pool, research-only) | NEG-37 INVALID IMPLEMENTATION. Matched PV-only comparisons survive with reduced scope; §37 "capability replay falsified" must never be cited. |
| Viterbi-state misinterpretation (S69-04) | §69/69b/69c span contrasts + Part-A final-phone test (`s == 2*j+1` vs phone-index path; 1816/3621 empty spans by construction) | NEG-16/NEG-15 INVALID MEASUREMENT. Reasons superseded; §68 untouched; D1 fix-only rerun already repaired the sweep (AUC 0.53–0.58 → 0.93–0.96, empty spans 1816 → 0). |
| Wrong checkpoint / encoder-bundle mismatch | S62-04 (endpoint GENs ran ckpt2000 on 3000-step trains; byte-identical duplication), S74-06 D1/D2 clone defects (silent substitution measured parent; env-vs-positional bundle rev conflict) | NEG-44 INVALID IMPLEMENTATION (first-pass). Corrected @3000 / R2 / R4 reruns PASS with contract checks; `clone_guard.py` now guards pre-queue (PATCHED, worker redeploy owed — guard absence does not retroactively validate first passes). |
| Silent clone substitution failures | Same S74-06 D1 class; S61-01 `--save-every` scalar-vs-list (missing curve checkpoints, endpoints unaffected) | NEG-44. No EOS verdict rested on a substituted artifact after recovery; any citation of first-pass Gate-1 numbers is invalid. |
All three below run on existing artifacts at 0 GPU-h (R2 has a gated ≤0.6 GPU-h
fallback only if taps are absent). They sequence *with* Stage −1 / Stage 0
battery registration, not instead of S0's GPU diagnostic: S0 stays the first
GPU spend; R1–R3 decide what S0/M0/M1/M2 results will be allowed to mean.

### R1 (NEG-15 + NEG-06 hardening) — Fixed-measurer content-leg recomputation

(a) **Defect/new evidence.** Part-A trigger evaluated with an unsatisfiable
final-phone test (S69-04): 0/23 on-time stops certifiable, trigger vacuous,
−13.9f PT free-run offset undiagnosed. Separately, the oracle's coverage 1.0
counts a 1-frame spurious visit; the strict minimum-duration audit over receipted
`end_frame_by_phone` spans was never run — yet "zero premature headroom" is the
premise on which §13.43 targets late/cap/babble and drops delay interventions.

(b) **Redesigned test (CPU, existing artifacts).** Inputs: EOSDUMP pv11/pt11 wavs +
`oracle_v1.json` / `oracle_ar_v1.json` spans (all already on worker/Mac receipts).
Fixed phone-index alignment (post-S69-04 convention, regression-tested), stop-sliced
audio (not full-cap head-silenced wavs), two computations sharing one code path:
(i) Part-A trigger re-evaluation under the locked ≥50% rule; (ii) strict coverage
recomputation requiring final-phone span ≥2 recogniser frames (40 ms), reported
with sensitivity at 1/2/4 frames, abstentions as cells with worst-case bounds.
Controls: on-time stops (|offset|≤0.1 s) must certify complete at a preregistered
rate (proposed ≥80%) or the run FAILS CLOSED as INCONCLUSIVE-measurer — no
trigger number reported. **Falsification rule:** if ≥50% of pt early stops show
genuine missing terminal phones under strict coverage (upper Wilson bound
reported), the truncation premise reopens and delay-family exclusions narrow to
the strict-audit scope; if content-complete holds under strict audit, NEG-06
hardens from visited-phone to realised-phone evidence. Either outcome is decisive
for endpoint definitions; neither costs GPU time.
**GPU-h: 0** (CPU recomputation; D1 precedent ~9 min diagnostic class; budget
≤1 CPU-h including review).

(c) **Why before planned M1/M2.** Planned EOS-1/EOS-2 train against late/cap
endpoints *because* NEG-06 killed the premature premise. If strict audit flips
even a minority of premature-band items to genuinely incomplete, M1/M2 acceptance
criteria (content-truncation guard) and the permanent battery's primary estimand
change before 2.5–7 GPU-h are spent. S0 (attention diagnostic) does not subsume
this: S0 measures a cursor correlate, R1 measures realised content. R1 is a
Stage −1 CPU prerequisite in the §13.43 table's own terms (battery registration).

### R2 (NEG-31) — G2a PT→AR frozen-transfer census + screen

(a) **Defect/new evidence.** G2a never ran: both residual receipts say NOT_TESTED
("AR panel not provided", transfer_detail empty). The frozen-route closure
(NEG-28) is thus PT/D3A3000-scoped, while every general statement ("no frozen
readout lifts", monitor designs rejected for AR serving) cites it panel-wide.
AR tap presence (L12/L20/z_pre_eos in screen form) was never censused.

(b) **Redesigned test (verbatim screen, existing captures first).** Step 1 (CPU,
fail-closed): tap census on AR free-run captures via
`experiments/r9/next/residual_head_screen.py --taps-census-only`; absent taps ⇒
record NOT_TESTED-capture and stop (no silent skip, no RT-trained substitute —
prohibited by NEG-24). Step 2: G2a exactly as preregistered — PT-best carried arm
(refit on all PT FREECAP27 items) → AR free-run, elapsed-matched (t, Lsym),
speaker+text-disjoint union-find split, bootstrap ≥1000, baselines clock /
EOS-logit-raw / Z-ceiling / dur_prior on the same table; diagnostic threshold
matched AUC ≥0.75 with margin rule reported. Matched control is the in-panel AR
raw EOS logit (the NEG-28 bar). **Falsification rule:** carried AUC <0.75 or
margin ≤0 closes AR frozen transfer (PT closure generalises to the second panel);
carried AUC ≥0.75 *with* ≥+0.15 margin over AR baselines reopens a frozen-monitor
preregistration for AR only (never a controller claim without battery-v2).
**GPU-h: 0** if AR taps exist; else a separately-gated capture block ≤0.6 GPU-h
(anchored estimate, `EOS_TAXONOMY.md` §2.5/§4.1) — decision recorded, not assumed.

(c) **Why before planned M1/M2.** Planned M1's premise ("frozen signal already
owned by EOS tap; adaptation must change states") cites NEG-28 panel-wide. R2
either finally closes the last frozen loose end on existing captures for ≤0.6
GPU-h, or finds the one panel where a cheap monitor still lives — information
that changes whether M1 immunity claims ("heads dropped, serving unchanged")
need a monitor-arm comparator. S0 does not subsume it (S0 = attention weights on
D3A3000 PT; R2 = tap readout transfer PT→AR).

### R3 (NEG-25) — Phone-level GEN-domain discriminative completeness head

(a) **Defect/new evidence.** Tested completeness forms used broad-class posteriors
(or word-granular labels): DP likelihood TRUNC 0.522, discriminative head 0.720.
Since then, three repairs landed without a completeness rerun: phone-granularity
RT premise positive (0.877–0.942, NEG-24), GEN-trained emission recovery
(0.835–0.907), and S69-04-fixed span alignment validated on real speech (D1,
NEG-16). The receipt's own next step — phone-level heads + richer temporal
features under own preregistration — is the untested form.

(b) **Redesigned test (CPU, existing FREECAP captures).** GEN-domain only
(RT-trained prohibited): phone-level emission heads on FREECAP Z with oracle-span
labels (fixed-span recogniser, training-only), speaker/voice-disjoint split;
discriminative completeness head on path/tail features (per-token quantiles,
tail-residual, argmax agreement, full-vs-truncated path margin) evaluated paired
full-vs-TRUNC25 exactly as in `m3_complete_head_v1.json` (45-item test protocol,
enlarged if frames allow with the enlargement preregistered). Matched controls
on every table: alignment-likelihood functionals (bars 0.522/0.433/0.616),
length/clock predictor, shuffled-target negative. **Falsification rule:** paired
AUC <0.80 (usable-verifier bar as preregistered in the original screen) ⇒
frozen GEN-domain completeness verification dead at phone granularity; planned
M2's linguistic factor must then be judged behaviourally (battery-v2 content
leg) with no probe-AUC mechanism legit. AUC ≥0.80 with CI excluding 0.5 ⇒ a
completeness readout exists in-domain and M2/S0 mechanism legs may cite it as a
comparator. **GPU-h: 0** (captures exist; original M3 screens were CPU 0 GPU-h
beyond captures).

(c) **Why before planned M2 (EOS-2), sequenced after S0.** Planned M2 factorises
linguistic completion × acoustic end; its L-factor mechanism leg needs to know
whether *any* frozen GEN-domain completeness signal is readable with valid
phone labels before 2.5–4.0 GPU-h of factorised training are interpreted through
probe AUCs. R3 bounds that interpretation for free. It does not displace S0
(attention diagnostic, different object) and must not be cited as M2 evidence
either way beyond the comparator role stated.

### 5.3 Considered and rejected (no manufactured reruns)

- **H1 both-trim fix rerun** (donor+replay trimmed, content-leg endpoints, both
  seeds): the §67 form tested replay-only trim at −1.62% dose shift with adverse

===== FILE 3: R1 receipt =====
# R1(ii) strict-coverage recomputation — receipt (2026-12-28 night, dgx1 CPU)

Spec: NEGATIVES_AUDIT.md §5 R1 (NEG-15). Scope executed tonight: part (ii)
only — strict minimum-duration coverage over existing oracle spans.
Part (i) Part-A trigger re-evaluation (S71B stop-frame join) NOT executed;
recorded as remaining R1 item below.

Code: `r1_strict_coverage.py` (this dir; deployed copy
`~/upb-runtime/staging-night28/r1_strict_coverage.py`, run via `$STAGE/cpu.sh`).
Inputs (worker, unmodified):
- PT: `~/upb-runtime/exp/nc1/TFPROBE-M1/EOSORACLE/oracle_v1.json` (100 rows)
- AR: `~/upb-runtime/exp/nc1/ARORACLE/oracle_ar_v1.json` (rows per file)
Outputs fetched to this dir: `r1_strict_pt.json`, `r1_strict_ar.json`.

Definition: strict-complete at k iff `nat_align.reached_idx == L-1` AND
final-phone span `end[L-1]-end[L-2] >= k` recogniser frames. Primary k=2
(40 ms per spec); sensitivity k=1,4. Control gate (fail-closed): complete-band
strict-complete rate at k=2 must be ≥0.80 else INCONCLUSIVE-measurer.

## Measured results (executed numbers)

| panel | band | n | strict-incomplete k=2 | frac (decided) | Wilson95 | k=1 | k=4 |
|---|---|---|---|---|---|---|---|
| PT | premature | 18 | 4 | 0.2222 | [0.090, 0.452] | 0.0 | 0.7222 |
| PT | complete (control) | 80 | — | rate 0.9125 ≥0.80 PASS | | | |
| AR | premature | 30 | 1 | 0.0333 | [0.006, 0.167] | 0.0 | 0.3333 |
| AR | complete (control) | — | — | rate 0.9571 ≥0.80 PASS | | | |

Abstentions: 0 in all premature cells (no missing/non-monotone spans).
Falsification rule (spec): premise reopens iff premature incomplete frac
≥0.50 at k=2 with control gate passing. **Outcome: premise HOLDS at the
preregistered k=2 on both panels** (PT upper Wilson bound 0.452 < 0.50;
AR 0.167). Sensitivity note: at k=4 (80 ms) PT premature incomplete rises
to 0.722 — final phones in the premature band are predominantly short;
the k=2 primary and control gate are the preregistered readings, k=4 is
reported as a limitation, not a verdict. At k=1 both panels are 0.0
(the original oracle's visited-phone definition).

## NOT done / remaining R1 items

- Part (i): Part-A trigger re-evaluation under the locked ≥50% rule with
  fixed phone-index alignment and stop-sliced audio (needs S71B receipt
  join + EOSDUMP stop frames; EOSDUMP run dirs S71-D3A3000-pv11/pt11 exist
  on the worker under `worker/standalone/runs/`).
- No GPU-h spent (CPU recomputation over receipted spans; recogniser was
  not re-run — spans are the original oracle's, so this audit inherits
  that recogniser's calibration limits, stated in NEG-16).
- Evidence class: MEASURED recomputation on existing artifacts; the
  zero-premature-headroom premise survives at k=2 as *realised-phone*
  (≥40 ms final span) rather than visited-phone evidence.


===== FILE 4: Arabic sec.d receipt =====
# Arabic §d worker checks — executed 2026-12-28 night (dgx1)

Spec: `reviews/20261228_cont/arabic/ARABIC_DIAG.md` §(d) (items 1–4) +
errata post-Neon round-3. All checks CPU/read-only on dgx1 (`$STAGE/cpu.sh`
where Python ran). Zero GPU-h.

## §d.2 Serving consumption of prompt_ipa — RESOLVED (source-verified)

Pinned bundle `eval_0e369e6…_upbn_e58f996…/eval_upb_native.py`:
- Voice conditioning is `tts.voice_latents(row["prompt_audio"])` only
  (lines 474, 515; `v_emb = speaker_proj(voice_latents)` at :235).
  `prompt_ipa` is never an acoustic input.
- `prompt_ipa` read exactly once, line 106 in `select_prompt`:
  `prompt_ipa == ipa` (stripped) ⇒ row rejected as
  `prompt_shares_target_text`. So stale `prompt_ipa` (S74-13) has no
  acoustic pathway; its only serving effect could be a spurious skip.
  The gallery alt rows did generate, so under this bundle their stale
  values were not equal to the target IPA (inference from survival,
  marked HYPOTHESIS-free reading of `assign_prompts`).

## §d.1 Training-pool IPA inventory — MEASURED on worker pools

Files: `~/upb-runtime/staging-step4/ar_donor/ar_train_full_written.jsonl`
(10,074 rows), `ar_heldout_written.jsonl` (193 rows). Row keys include
`ipa`, `ipa_g2p`, `g2p`, `g2p_mode`, `ipa_flags`.

- **Stress: 0/10,074 training rows contain `ˈ`.** Per the round-3 gate
  (Neon Q2: drop arm C if stress is untrained/stripped), **Arm C is
  DROPPED** — feeding stress marks to the frozen checkpoint would be an
  OOD/no-op confound, not a test of stress encoding.
- IPA convention is word-level tokens with length (`ː`), gemination
  (doubled consonants) and emphatics (`sˤ tˤ dˤ ðˤ`, incl. geminate
  emphatic tokens such as `sˤː…`) all represented in training targets.
- Diagnostics-pack id leakage check (substring search, both files):
  `24039826` and `24052986` → **heldout**; `25190608`, `28272318`,
  `32907365`, `19532641` → **neither** file. No diag id is in the staged
  train file. Caveat (UNVERIFIED tonight): byte-identity between
  `ar_train_full_written.jsonl` and the manifest D3B@3000-R1 actually
  trained on (`ar_donor/R1.jsonl` in the D3A3000 config lineage;
  `build1.sha256`/`build2.sha256` exist in that dir) was not established;
  the checker must confirm before any Arm D training use.

## Arm B source (corrected IPA) — identified, panel build owed

Pool IPA (`ipa_g2p`) for heldout rows is the same-convention verified
target: no OOD-notation confound (Neon Q2 gate). Powered panel build
(≥30 heldout texts stratified emphatic/twin, pharyngeal, uvular,
long/short vowel, geminate/singleton; ≥3 seeds) is CPU work from the
193-row heldout file; generation entries queue after Stage-0 battery
(see PLAN §13.44). Arm A (current route) for new panel rows requires
reproducing the gallery's undocumented ar frontend — its identity is
still UNKNOWN (S74-13); until the gallery27 generation code is traced,
arm A for new texts is DESIGN-ONLY and arm B-vs-A on the original
10-row pack (with its recorded `used_ipa`) is the executable A.
**§d.4 zipa REF floor: NOT run tonight** (GPU busy with Stage-0 battery;
CPU zipa deferred, owed before any powered-panel readout).

## Evidence classes

§d.2: MEASURED from pinned-bundle source. §d.1 counts: MEASURED by
executed script on worker pools. Pool-to-training-manifest identity:
UNVERIFIED. Perceptual pronunciation: UNVERIFIED (no listening).


===== FILE 5: eosfix LAN prerequisites (EOSFIX.md 156-220) =====
## LAN prerequisites that remain (exact gates/inputs)

From `reviews/20261228_eos2/neon/RECONCILIATION.md` (S0 gate:
lines 24-30; staged order M0/M1/M2: lines 75-79; battery: lines 83-88):

- **S0 SDPA-parity gate (not run here; needs a worker + frozen parent):**
  N>=20 utterances, fixed seeds. (i) Uninstalled-vs-disarmed proxy:
  bit-exact `max|z_diff|==0.0`, `max|eos_logit_diff|==0.0`, 100%
  stop-frame identity, median latency delta <1%. (ii)
  Armed-vs-uninstalled: bit-exact EOS-logit and stop-frame identity
  (closes the unresolved 97/100 capture-vs-nocapture non-identity).
  (iii) SDPA fidelity on >=1 prefill + decode step across all 24
  layers: `max |(recomputed_w @ v) - real_sdpa_out| < 1e-3`.
  Queue inputs: recorded `layout=[n_b,n_v,n_seg]` per row (pinned via
  `cursor_contract`, step-0 history=1), row-0 summaries + value norms
  + real SDPA outputs, realised content from decoded audio
  (alignment/phone recognition/human audit), not hidden states.
  Null cursor on S0 => cursor gating dropped permanently.
- **M0/M1 queue entries:** matched parent/recipe/data/steps, 2 seeds;
  M0 ordinary continuation control; M1 on-manifold flow-feedback
  (teacher context replaced by stop-gradient generated flow) with a
  reviewed rollout hook. Preregistered gate: TF->free shift (0.639)
  narrowing + late-tail/caps8 change, retention guard.
- **M2 queue entry (conditional on the above):** causal A labels from
  `causal_labels` with `energy_threshold`/`tail_k` calibrated on real
  frame energies (see NOT-verified); C labels from alignment-coverage
  segments via `c_label_from_segments`; text-negative C=0,A=1 rows;
  this log-space loss ported into the trainer (no `p_end` BCE term;
  stop-gradient on `logit_C` if the A|C head consumes it); readouts
  M2-drop (`out_eos` only) vs M2-fact (`pC*p(A|C)`) on the same
  checkpoint; dual gate = compositional-holdout pause safety +
  free-run (C=1,A=1) late-tail efficacy; label-matched joint-aux
  control (`joint_aux_loss`) run if M2 shows signal. All arms need
  the registered EOS battery (multiple languages, >=2 seeds,
  first-pause>0.8s, quiet terminal consonants, caps, excess terminal
  silence) and symmetric-deployment SHA/environment recording on both
  workers before queueing.

## NOT verified

- External `pocket_tts` internals: causal mask, RoPE/scale/GQA, pad
  masking, KV slicing (in particular whether the captured SDPA `k`
  includes the current query — the in-repo `width+1` prefill shape is
  verified above, but the worker capture must confirm `kv_len` per
  step; `cursor_contract` fails closed until the caller pins it).
- No S0 parity/fidelity numbers, no decodability against audio-aligned
  realised content, no GPU/checkpoint/worker execution of any kind.
- STIT `speech_bounds` itself was not read; the offline builder in
  the tests is reconstructed from the reconciliation's description
  (whole-file final speech end), so the leak proof is logic-level on
  synthetic energies, not a measurement of STIT output.
- `energy_threshold`/`tail_k` are uncalibrated placeholders in tests
  (0.5 / 3): quiet terminal consonants and corpus room-tone shortcuts
  are unexamined on real audio/latents.
- LAN C-segment source quality (alignment coverage; `words[]` QA)
  is untouched; `c_label_from_segments` only guarantees the crediting
  logic given correct segments.
- Torch/trainer port of the loss (autograd graph, grad-norm scope,
  flow co-training) does not exist; the finite-difference proof is a
  property of the loss form, not of a training run.
- Speaker/utterance id availability and group sizes in real LAN
  panels: on speaker-poor panels `deterministic_group_split` may
  fail closed (demonstrated in tests) rather than leak.
- Independent review of these four modules (author != reviewer) is
  still owed; until then treat all downstream use as PROVISIONAL.

END OF INPUT
