# Recovery of the original (November 2026) EOS repair procedure

**Date of recovery:** 2026-12-17 · **Scope:** read-only search of this repository
(git history included), the sibling `mynah-s2s` / `mynah-stit` checkouts on the
development Mac, `~/research-provenance-20261206/`, `~/upb-independent-reviews/`,
and read-only text searches on both DGX workers (`dgx` = spark-950f,
`dgx2` = edgexpert-944a). No checkpoint was loaded, no GPU touched, nothing
outside `reviews/20261217_eosrepair/` was created or edited.

## 0. Answer in one paragraph

The procedure the owner remembers **exists and is recovered below**. It is not
one procedure: in November 2026 three interventions were tested against matched
controls on the 21-language model, and only the first "improved termination
sensibly":

1. **D1 — refit only the linear EOS head (`flow_lm.out_eos`, 1,025 parameters)
   on the checkpoint's own free-running backbone states**, swap the two tensors
   into a *copy* of the checkpoint, keep every acoustic weight and the decoder
   unchanged. Caps AFR 15–20 % → 0, EU clone .042/.018 → 0, wasted
   2.5–3.5 s/item → .01–.02 s/item, 2/1008 ASR-confirmed truncations,
   WER/CER equal or better, phonemic contrasts unchanged. This produced
   **R2h = R2@13000 + D1 head** ("Mixed21 V2" release candidate).
2. **E4 / `eos_pad1` — a training-supervision correctness fix**: pad every
   all-complete training batch by one all-padding frame so the longest row
   (which otherwise gets *no* EOS positive) gets one. Modest, consistent cap
   reduction (.10 → .07 raw AFR at +1000), **not a recovery**. This is the one
   piece that *was* carried forward — current UPB-native code has the "+1
   terminal slot" built in (§7).
3. Two **negative** arms that must not be conflated with the repair:
   data-only EOS-target correction (experiment X, §10.5/§11 below) and
   `eos_loss_weight` 0.1 → 0.3 (R1). Neither beat matched controls.

The December items with similar names are **different applications** of (1),
not the original: the 2026-12-03 Mixed23/UPB-23 head refit (A1, evaluated, not
adopted) and the 2026-12-04 Tamil `eos_repair` programme (arms F/R/RF, a
6-frame no-stop floor plus a regime-matched refit). They are reported
separately in §5–§6 so the genealogy is not conflated.

## 1. Genealogy — which checkpoint each result belongs to (do not conflate)

Verbatim from `docs/history/memory/02_PRE_UPB_PHONEME_LINE.md:24-43`:

> ```
> English foundation (text table reset)
>  └─ s1 it → s2 +es → s3 +fr de                      s3@5000 = common ancestor
>      ├─ s4 … s9 (+en nl pt pl, +cs ru tr et hi ko, stress marks at s8)   s9@15000 = EU14, published
>      │    └─ EU-B (frontend 2, 1,000 steps) → B2 (Mixed21, 70 % African) → B2@10000
>      │                                           └─ R2 (+3,000 steps at 5e-5, deficit-aware sampling) = R2@13000
>      │                                                ├─ R2h = R2@13000 + refitted stop head (D1) = "Mixed21 V2" candidate
>      │                                                ├─ R3 (+2,000) — not better
>      │                                                └─ pilot arms to 14250: A, A′ (Mixed21), N (+xh, sn) = "Mixed23"
>      └─ a1 sw → a2 +am → a3 +zu yo ha → a4 → a5 +lg rw → a6          a6@11000 = AFR7, published
> ```

Reading rules, verbatim (`02_PRE_UPB_PHONEME_LINE.md:40-43`):

> - **R2@13000 raw** (sha256 `a88ec6d0…`) is the training parent of everything after it. **R2h is never a training
>   parent**: its stop head was refitted on free-running states; the resume check refuses it.
> - **"Mixed23" = arm N at step 14250**: R2's training lines verbatim plus Xhosa and Shona at 15 % of samples each.
>   Its inference weights were later published; it is the frozen backbone of UPB generation 0.

And from the November training record itself
(`mynah-s2s` branch `phon-v2`, `docs/phoneme-tts-training.md` §3.19, retrieved
read-only by `git show`):

> - **Training parent ≠ V2 release candidate (VERIFIED).** Every pilot arm starts from **R2@13000 raw** …
>   The Mixed21 V2 release candidate is a different file: **R2h**, the same backbone with the D1 refitted EOS head (§3.17–3.18). R2h is never a training
>   parent: `resume_check.py parent` refuses a refitted-head checkpoint, and no arm applies the D1 head refit. Results
>   of the pilot therefore describe continuations of R2@13000, not of the published V2 model.

Timeline (`docs/history/memory/01_TIMELINE.md:17`):

> | 26 Nov | Stage T (EMA weights), stage U (phoneme-aware sampling A/B), stages V-W: the models often **do not stop** (30 s cap, 15-35 % of African items). Root cause traced to end-of-speech targets with trailing silence; recovery by refitting only the stop head (D1) → R2h | training record §3.12-3.17; `docs/EOS_PLAYBOOK.md` |

So, applied to the four lineages named in the task:

| lineage | relation to the November EOS work |
|---|---|
| Pocket TTS **English original** (24L foundation, hub `db04f0e`) | *Not* repaired. It is the ancestor and the external control: "Kyutai it / es / fr / de / nl / pt 24L: 0 caps on our EU items at every threshold −1…−4" (§3.15). Its head cosine to the fine-tuned heads was ≥ .985–.990, i.e. the head did not drift; the backbone states did (§3.14.3, §3.15). |
| **EU14 / AFR7** (published single-group models) | *Not* repaired in November. They are the "good" published checkpoints (s9@15000 caps 1.0 %, a6@11000 caps 0.1 %) whose measured distributions defined the native gates. a6's head was tested as a *donor* (D2, weaker than D1). |
| **Mixed21** (B2 → R2@13000) | **This is where D1 was developed and validated.** R2h (primary candidate) and B2h_10000_ema (secondary, D1 head transferred to B2 EMA) are the two recovered checkpoints. |
| **Mixed23** (arm N@14250, from R2 raw — *not* R2h) | Entered with the **original, un-refitted head**. D1 was transferred to it only on 2026-12-03 (A1, §5 below), evaluated, and **not adopted**. |
| **UPB-native** (G1, from the English foundation, 9 Dec onward) | D1 was **not** baked in. The E4 "+1 terminal slot" *is* in the trainer. Standalone D1-style tools exist in `experiments/r9/next/` but are marked NOT YET RUN (§7). |

## 2. Mechanism of D1 — verbatim

### 2.1 What the EOS head is and why a refit can work

`docs/EOS_PLAYBOOK.md:24-27`:

> The EOS decision is a linear head (`flow_lm.out_eos`, 1,025 parameters) on the guidance-combined backbone state,
> thresholded at −1. Any training that moves the backbone (new languages, adapters) leaves the head fitted to states
> the model no longer produces in free running. The backbone state still separates "speaking" from "done": refitting
> only the head on the model's OWN free-running states recovers stopping without changing one acoustic weight.

Sign convention (VERIFIED, `docs/phoneme-tts-eos.md` §10.1, `mynah-s2s@phon-v2`):

> - The decoder stops when 2·(w·z_c + b) − (w·z_u + b) = w·(2 z_c − z_u) + b > −1, so the bias enters once.
> - A negative bias shift s is therefore the same as raising the threshold to −1 − s: the head stops later and
>   truncates less.
> - Check: with the head swapped in, the offline first-fire frame equals the free-running stop frame on 560 / 560
>   items (seed 1), with |Δ logit| ≤ .005 (fp16 states).

### 2.2 The fit tool (the surviving code, byte-identical on the worker)

`tools/eos/eos_head_refit.py` in this repo is md5-identical
(`60dc17704eea5ee25bb078a593de6cfe`) to the worker file
`~/frankenstein-lab/code-84ea639/labs/phoneme_tts/eos_head_refit.py` on both
DGX (`dgx` spark-950f and `dgx2` edgexpert-944a, verified 2026-12-17), and to
the canonical `code-84ea639` tree named by the archived R2h README ("code
`labs/phoneme_tts/` at the commit recorded in `docs/phoneme-tts-eos.md` §10").

Its own docstring (`tools/eos/eos_head_refit.py:1-2, 25-30`):

> """D1: can the existing free-running backbone states recover EOS with only a refitted head (no acoustic weight
> changed, no runtime dependency)? Evaluation only.
> …
> Fit: logistic regression on one branch's states (cond, uncond, or the CFG combination u + cfg (c - u) the decoder
> thresholds), L2 towards the existing head, item-balanced (each item's positive and negative frames weigh 1 in total,
> so the long tails of capped items do not turn the head into a silence detector); the bias is then set on the fit items so that the
> production rule (logit > -1) fires before min(ends) - 0.1 s on at most 2 % of them.

Labelling (`eos_head_refit.py:15-23`):

> Labels (conservative; energy alone is not ground truth): per item, two independent speech-end estimates on the
> generated audio, the energy end (last 20 ms frame within 35 dB of the clip's peak) and the end of the last non-blank
> Omni CTC emission (20 ms frames); the item is LABELLED only if the CTC transcript matches the reference reasonably
> (CER < 0.5), the two ends agree within 0.5 s and no speech island follows a > 1 s pause (hallucinated continuation).
> Frames are negative ("keep going") up to min(ends) - 0.1 s and positive ("should have stopped") from max(ends) +
> 0.3 s; frames in between are not used. Unlabelled items are reported, never used as positives. With
> `--neg-rejected`, items rejected only because the two ends disagree (CER < 0.5) contribute NEGATIVE frames up to
> min(ends) - 0.1 s (certainly still speech, whichever end is right): without them the fit never sees the
> mid-sentence pauses those items contain, and the head fires on such pauses in free running (consolidation, D1).

The pure functions that define the margins/targets (`eos_head_refit.py:51-57, 73-83`):

```python
def frame_labels(n_steps: int, end_min: float, end_max: float, neg_margin: float = 0.1, pos_margin: float = 0.3) -> list:
    """Per step 0..n_steps-1: 0 (keep going), 1 (should have stopped) or None (unused) (pure)."""
    out = []
    for t in range(n_steps):
        sec = t / FPS
        out.append(0 if sec <= end_min - neg_margin else 1 if sec >= end_max + pos_margin else None)
    return out
```

Fit loss (`eos_head_refit.py:168-176`): weighted BCE + `a.l2 * ((w - w0) ** 2).sum()`,
LBFGS, defaults `--branch cfg --cfg 2 --l2 1e-3` (`eos_head_refit.py:299-300`).
Eval is offline replay only, explicitly not a result (`eos_head_refit.py:32-37`):

> Eval (offline replay on the logged trajectories; MUST be confirmed by real free-running generation with
> `fleurs_eval.py say --eos-head HEAD.pt`, since after an earlier stop the trajectory would differ)

### 2.3 The exact consolidation procedure as run (archived R2h README)

Worker A, `~/frankenstein-lab/phon/v3_060/candidates_20261126/R2h_13000_d1/README.md`
(read-only `cat`, 2026-12-17), "Procedure (all commands as run…)":

> 1. Dumps (GPU, job d-001):
>    - `fleurs_eval.py say --ckpt R2_13000=RUN:CK --seed 2 --eos-log --dump-z eos_d1/dump_fit_{af,eu}` on the fit
>      sets (`recovery/sets/fit_{af,eu}.json`: full AFR7 / EU14 items not in the half sets);
>    - the same with seed 1 on the half sets (`recovery/sets/half_{af,eu}.json`), the CALIBRATION set.
> 2. ASR and labels (GPU):
>    - `fleurs_eval.py asr`, then `eos_head_refit.py label` → `recovery/labels/labels_{fit,half}_{af,eu}.json`;
>    - a label is kept only when the energy end and the Omni CTC end agree within 0.5 s, CER < 0.5, and there is no
>      speech after a > 1 s pause.
> 3. Fit (CPU):
>    - `eos_head_refit.py fit --fit dump_fit_af:labels_fit_af --fit dump_fit_eu:labels_fit_eu --head R2_13000/checkpoint
>      --branch cfg --neg-rejected --out head_cfgN.pt`;
>    - logistic regression on 2 z_c − z_u, L2 1e-3 towards the original head, item-balanced;
>    - hard negatives: frames ≤ min(ends) − 0.1 s of "ends_disagree" items (81);
>    - result: 458 labelled + 81 negative-only items, 65,988 frames.
> 4. Bias (CPU):
>    - `calib_sweep.py --head head_cfgN.pt --cal af:dump_half_af:labels_half_af --cal eu:dump_half_eu:labels_half_eu`
>      → `recovery/calib_sweep_cfgN.json`;
>    - pre-registered rule: the least negative shift with 0 premature stops and caps within the gates (AFR ≤ 1 %,
>      EU ≤ 2 %); otherwise the fewest premature stops within the cap gates;
>    - evaluated shift: **−2.8**. On the 0.25 grid the rule chose −2.75, displayed rounded as −2.8; on a 0.1 grid it
>      chooses −2.6, with equal premature stops and one cap fewer. Recorded, not hidden.
> 5. Build (CPU): `mk_head_ckpt.py --src R2_13000/checkpoint_00013000.pt --head head_cfgN.pt --shift -2.8 --out DIR`.

And what the built file is (same README):

> - `checkpoint_00013000.pt` is R2@13000 (`candidates_20261126/R2_13000`, sha256 in its SHA256SUMS) with only
>   `model["flow_lm.out_eos.weight"]` and `model["flow_lm.out_eos.bias"]` replaced.
> - The other tensors are bit-identical (verified by `mk_head_ckpt.py`; see MANIFEST.json).
> - The EMA state inside the file is R2's original. Do NOT evaluate this file with `@ema`.
> - No optimizer is included: this is not a training checkpoint. Resume training from `R2_13000`.
> - Decoder: unchanged (cfg 2, stop when the CFG-combined EOS logit > −1, countdown 1, max 375 frames).

**Two cautions on the bias number, both recorded in the sources:**
(a) the evaluated shift is −2.8, but the rule on a 0.1 grid selects −2.6
(`phoneme-tts-eos.md` §10.4 "Correction (found when archiving, P0)"); the final
evaluation never informed the choice. (b) The shipped tool's *internal* bias
rule (`eos_head_refit.py:178-189`, ≤2 % early on fit items) is **not** the
consolidation rule above; the consolidation chose its shift afterwards with
`calib_sweep.py` on the calibration half-sets under the pre-registered rule.
Conflating the two is the "−2.75 / −2.8" lesson already recorded at
`docs/EOS_PLAYBOOK.md:81`:

> - Selecting a bias / threshold on a grid without recording the grid (the "−2.75 / −2.8" lesson of D1).

### 2.4 Classification of the mechanism (task's taxonomy)

| category | D1? | evidence |
|---|---|---|
| training data (silence trim/pad, target slicing) | **No** (that was experiment X, negative) | §4 below |
| loss (eos_weight, masking, normalization) | **No** for D1 (eos_weight 0.3 was R1, negative; item-balancing *inside the offline fit* is new, §2.2) | §4 |
| EOS target position/label | **Only inside the offline fit** (labels from generated audio, negatives ≤ end−0.1 s, positives ≥ end+0.3 s) | §2.2 |
| inference (threshold/bias) | **Bias inside the head file** (−2.8 shift); decoder threshold −1.0, CFG 2, countdown 1 unchanged | §2.1, §2.3 |
| checkpoint surgery | **Yes — the whole intervention**: replace `flow_lm.out_eos.weight/bias` in a copy; all other tensors bit-identical; never a training parent | §2.3 |

## 3. Quantitative results — D1 on Mixed21 (November, MEASURED)

Source: `phoneme-tts-eos.md` §10.5 + STIT `docs/case-study-eos-recovery.md` §3.
Final sets are independent (new FLEURS/Common Voice test utterances, 24/AFR
language + 12/EU language = 168 per group per seed, seeds 5 and 6, 1008
generations total, counts on **attempted** items):

| set | caps before | caps after | mean duration | WER before → after | CER before → after |
|---|---|---|---|---|---|
| AFR clone s5 | 33 (.196) | 0 | 13.40 → 8.95 s | .358 → .351 | .107 → .107 |
| AFR clone s6 | 25 (.149) | 0 | 12.60 → 9.05 | .347 → .343 | .098 → .105 |
| EU clone s5 | 7 (.042) | 0 | 9.26 → 7.85 s | .194 → .191 | .073 → .066 |
| EU clone s6 | 3 (.018) | 0 | 9.14 → 7.80 s | .181 → .182 | .065 → .067 |
| EU native s5 | 0 | 0 | 7.41 → 7.20 s | .153 → .148 | .050 → .041 |
| EU native s6 | 0 | 0 | 7.39 → 7.16 s | .156 → .146 | .054 → .043 |

(`docs/phoneme-tts-eos.md` §10.5 table; STIT case-study §3 repeats it.)

Other recorded numbers:

- **Calibration (half sets):** selected shift −2.8 → premature 2 AFR + 1 EU,
  caps AFR 3/336 (.009), EU 0; original head: premature 0, caps 43 + 7
  (§10.4). First D1 fit (shift −1.5): stops 27/27 labelled capped items within
  1 s after speech end, 2 early among 461 labelled; original head frame
  AUC .9994 — "the failure is calibration in free running, not ranking" (§10.1).
- **Free-running confirmation, first fit:** AFR seed 3 caps 53/336 (.158) →
  0/336, head-induced premature 2; AFR seed 1: 3 premature; EU seed 1: 0 caps,
  1 premature (§10.1 table). All premature stops sat on items the conservative
  labelling had rejected (internal pauses) — the offline replay's blind spot.
- **Truncation (final):** stopped earlier on 290/1008, 4 candidates reviewed
  one by one, **2/1008 (.002) truncated** (es 3 s6, pt 3 s6) (§10.5).
- **Native gates:** "R2h PASS on both seeds (every gate measured, none NOT
  MEASURED); R2 FAIL on both" — caps, wasted .01–.02 s/item (R2: 2.5–3.5 s AFR),
  speech-after-pause .006–.018, repeats ≤ .006, prompt leak 0, failed 0,
  short-text no-audio .106/.111 (gate .15) (§10.5).
- **Long-text regression (recorded, outside the fit's ≤30 s range):** 4-sentence
  texts cap 3/84 per seed (R2: 1/84, 0/84), all on generations R2 already
  degrades (CER .62–.92); on clean long speech R2h is *better* (caps 1 → 0,
  7 s less audio, no truncation, §11.5).
- **Transfer to B2 EMA:** "calibration caps .301 → .003 (AFR) and .085 → .004
  (EU), 0 premature, after a further shift of −0.5 chosen on B2's own
  calibration"; final B2h: caps → 0 with WER unchanged, but seed 6 narrowly
  FAILs premature (.006) and very short texts weaker → B2h archived, not
  promoted (§11.5, §11.7; `phoneme-tts-training.md` §3.17).

**Phonetic preservation (at the time):** §10.5 "Phonemic control and function
words": EU contrast bench + AFR lg/yo pairs + gold pairs (4 seeds, 55
contrasts) "every value is unchanged or within noise; no contrast changes sign
and none gets worse beyond its seed noise. Fix suite native WER: .307/.196 (R2)
vs .307/.191 (R2h)". Speaker margins (WavLM-SV, pooled): EU .107, AFR .129
(R2 .108/.129). Serving-path V-4 (§3.18): "no contrast lost systematically
(MEASURED)" within ~1–1.5 seed-noise sd. This is expected mechanically — the
acoustic frames before the stop are bit-identical; only termination differs
(`case-study-eos-recovery.md:119-120`).

**Listening:** none recorded for D1. The training record repeatedly marks
owner listening as pending ("listening pending", §3.18; "owner listening is
pending" for segmentation). The archived R2h README lists no listening step.
Do not cite D1 as listening-validated.

## 4. The two negative November arms (NOT the repair)

**Experiment X — data-only EOS-target correction** (`eos_target_fix.py` plan v2,
the same rule now in STIT as `stit eos-fix`,
`reviews/20261204_independent/evidence/…/stit/profiles/pocket_eos_fix.py:20-23`):

> MEASURED limit: applying such a correction (v2 parameters, 12 % of the manifest lines) in a matched +1000-step
> recovery run did NOT reduce the free-running no-EOS cap rate of the trained model; checkpoint-to-checkpoint
> variance dominated (docs/failure-modes.md section 6). The proposal removes a documented dataset risk; it has not
> been shown to repair a model.

Numbers: AFR caps control .193/.090 (raw +500/+1000) vs corrected .242/.116;
EMA .164/.161 vs .173/.167 (§3.16). The STIT copy states the exact rule
(`pocket_eos_fix.py:8-13`): `est` = end of last 10 ms frame within 50 dB of the
row peak; `new_end = est + 0.25 s`; modify only if shift ≥ 0.2 s and the removed
span stays 30 dB below the last word's peak.

**R1 — `eos_loss_weight` 0.3:** raw AFR caps at +250/+500/+1000 = .161/.147/.152
vs controls .152/.113 and .193/.090; "C is never below both controls… Not a
credible improvement" (§10.3). Control-to-control spread .08 at +500.

**Root-cause context that motivated (but did not by itself repair) the work:**
trained targets kept >1 s trailing silence in 26–43 % of zu/yo/ko rows
(aligner ends last word +0.4–0.5 s late), Spearman .89 with per-language AFR
cap rate — but a6 with the same data class had 0 caps, and teacher-forced AUC
was .98–.997 everywhere. Recorded hypothesis (§3.15): "trailing-silence targets
make the model generate variable silence before a one-frame EOS event" —
labelled HYPOTHESIS, not separated. `docs/EOS_PLAYBOOK.md:12` summarises:

> | output runs to the frame cap, or seconds of trailing silence | EOS head fires late on this backbone's own free-running states | corrected EOS targets in the data alone (measured: cap rate did not move) |

## 5. E4 / `eos_pad1` — the training-supervision fix (separate November result)

Defect (`docs/phoneme-tts-eos.md` §11.2; STIT `pocket_eos_positives.py:6-14` in
the evidence tree):

> - ``mask[b, t] = t < n_b`` over ``T`` = the padded length of the batch …;
> - the EOS target is ``~mask`` with frame 0 forced to 0, and the EOS loss is taken over ``mask`` shifted right by one
>   frame, i.e. over frames ``0 .. n_b``;
> - so a row gets its single EOS positive (frame ``n_b``) only when ``1 <= n_b < T``. The longest row of every batch,
>   and every row tied with it, gets **no EOS positive**

Measured exposure (replay, 1000 steps = 32,000 rows): 1,041–1,045 completed
rows (3.25 %) without a positive; 32 % of 200–249-frame and 87 % of 250–299-frame
targets; zu 12.8 %, ha 7.8 %, yo 6.4 %, lg 6.1 % (§11.2; STIT case study 2 §2:
1,045 rows, 30,955 positive / 1,045 missing, reproduced exactly by
`stit eos-positives`).

Fix, verbatim from the worker file `eos_pad1.py` (both DGX,
`~/frankenstein-lab/code-84ea639/labs/phoneme_tts/eos_pad1.py`, md5
`53d94cfda391c435e8e6ef3e9638157f`):

> The rule (the same as upstream's teacher-cache collate, "longest row + 1 so every row's stop position is in the
> loss"): encode_batch returns one extra all-padding frame, latents [B, T+1, C] and mask [B, T+1] (last column False).
> - The model input is [bos, latents[:-1]], so the extra frame is never an input. …
> - Incomplete targets (cut by max_duration_sec, or by the end of the stored latents beyond a 1-frame rounding
>   tolerance) must never get a positive. A batch that contains one is left exactly as today: no padding…

Result (§11.6 / STIT case study 2 §5): 1023/1038 rows per 32,000 gained their
positive; at +1000 AFR caps raw .060/.074 (replicas) vs .119/.089 (controls),
EMA .131/.116 vs .182/.161, 5 of 8 paired McNemar tests significant;
teacher-forced end logit on 250–375-frame targets +.28…+.43 (EMA), margin over
speech frames barely moves. Verdict, verbatim (§3.17):

> - E4 is a verified, cost-free correctness fix of the EOS supervision with a modest measured benefit.
> - …
> - **D1 (head refit on the checkpoint's own free-running states, separate calibration and final sets) is the
>   validated checkpoint-level recovery procedure.** It is a reusable tool, not a runtime component.

And the explicit non-transfer warning (`case-study-eos-supervision.md:6-13`):
the two case studies "must not be read as one"; E4 is "the training recipe
(every future run)", D1 is "one checkpoint (a different head in one file)".

Live receipts of the same hook in later runs are preserved in this repo, e.g.
`reviews/20261205_overnight/evidence/workerB/g2p_microtrain/arms/NEW/eos_pad1_14250_00015000.2460144.json`:
`{"train_batches": 750, "padded": 750, "fallback_incomplete": 0, …, "rows_gaining_positive": 776, "rows": 24000, …}`.

## 6. The December applications (separate from the November original)

### 6.1 2026-12-03: D1 transferred to Mixed23 / UPB-23 (A1) — evaluated, NOT adopted

Same mechanism, new backbone (Mixed23 frozen + UPB-23 encoder), fit on
603 trajectories (cosine to original head .79, bias −.34 → 2.18), offline
replay early .08 → .02, late .17 → .00 (298 eval trajectories). Free-running
(65 held-out items × 2 seeds): Mixed23 normal sentences trailing silence
>0.6 s .429 → .000, mean duration 5.28 → 3.44 s; UPB-23 isolated-word empty
.531 → .031 (guidance 2, no floor); phone error unchanged
(`docs/history/NEXT_LOG.md:645-686`; `docs/EOS_PLAYBOOK.md:71-77`):

> Open on the Mixed23 refit: possible early stop on Mixed23 normal sentences at guidance 2 (5 vs 2 of 42, recogniser
> flag; job `A2-eos-confirm-sentences23`), echo with guidance 2 (`cand_refit`). Files: `regression/eos_refit_mixed23/` on
> worker A. Not adopted, nothing published.

Budget of that run (`EOS_PLAYBOOK.md:63-64`): dump 70 GPU-min (1,242
trajectories), fit+replay 2 CPU-min, confirmation 36 GPU-min.

### 6.2 2026-12-04: Tamil `eos_repair` (arms F/R/RF) — a *different* failure

`overnight/eos_repair.md` (worker B lane 2) concerns 1–3-frame empty outputs
after LoRA adaptation of Mixed23 — an *early*-stop spike at frames 1–2
(`EOS_PLAYBOOK.md:112-116`), not November's late-stop caps. Arms: **F** =
6-frame no-stop floor (head unchanged), **R** = regime-matched multilingual
refit (same D1 tool/L2, only trajectories change to the gate's prompt path),
**RF** = both (`eos_repair.md:46-48`). The December refit TAE2 had *damaged*
non-Tamil replay (frames_rel_replay −.275) because its fit used a different
prompt path than the gate (`eos_repair.md:11-19, 36-38`) — the regime-match
lesson that matters for §8. The repo report ends before results
(`eos_repair.md:100` "None yet at the time of writing"); on worker B the
preserved gate `regression/eos_repair/gates/ER-F-ta-eval-20261204T123737Z/adapt_gate.txt`
records `lora4000f: PASS` (empty +.000, cap −.025, long_trail −.374 vs base
.4421, n=570). Evidence class: recogniser/probes/frame counts; "**no listening**"
(`eos_repair.md:7`). Nothing was adopted or published from this programme
either (`eos_repair.md:120-122`).

## 7. Why it was not carried into UPB-native — and what *is* in current code

### 7.1 Stated reasons (quotes)

1. **A refitted head cannot be a training parent — ever.** `EOS_PLAYBOOK.md:30-32`:

   > - A refitted head belongs to one backbone state. After further backbone training it must be refitted again; a
   >   refitted checkpoint is never a training parent (the trainer would retrain the head and the optimizer state would
   >   be stale). Train from the raw parent, refit the candidate at the end.

   `experiments/r9/next/derive_eos_ckpt.py:6`: "A refitted checkpoint is never a training parent."
   Consequence already in November: Mixed23 was trained from **R2 raw, not R2h** (§1 above), so it re-inherited the original head.

2. **The December Mixed23 refit was not adopted** (`EOS_PLAYBOOK.md:75-77`, quoted in §6.1): possible early stop at guidance 2 (5 vs 2 of 42), echo open, and publishing needs owner GO (`EOS_PLAYBOOK.md:60-61`: "Publishing changes weights: owner GO, new tag, old tags untouched").

3. **UPB-native restarted the basis.** 9 Dec: "generation 0 (encoders bolted onto a frozen multilingual model) was abandoned as the basis; UPB restarted from the English foundation with its own encoder and trainer" (`01_TIMELINE.md:56-58`). A head fitted to Mixed23/R2 states has no meaning for a backbone trained from the foundation.

4. **The ported tools were written but not run.** `experiments/r9/next/eos_dump.py:15-17`:

   > NOT YET RUN: written off the worker on 2026-12-11; needs a smoke and the parity check against a served readout
   > (validation/eos_dump_check.py: …)

   `eos_fit_adapter.py:10`: "CPU, worker only for the run … NOT YET RUN." `derive_eos_ckpt.py:11`: "CPU. NOT YET RUN: written off the worker on 2026-12-11."

### 7.2 Mapping old mechanism → current code paths (file:line)

| old piece | current UPB-native equivalent | status |
|---|---|---|
| **E4 eos_pad1** (+1 padding frame so batch-max rows get an EOS positive) | `upbn/train.py:180-183` collate: `"""Batch of cached rows: latents with one terminal EOS slot, …"""` / `t_max = max(int(x["latents"].shape[0]) for x in items) + 1`; mask zero-padded (`train.py:187-195`). Loss: `upbn/objective3.py:93-99` `_eos_loss` (`is_eos = ~mask; is_eos[:,0]=False`, shifted mask) and identically `upbn/train.py:248-253`. | **Built in, unconditional.** Stronger/simpler than the November hook: no completeness fallback (cached rows are complete by construction; the terminal slot is a zero latent). Every row, longest included, has its positive at its terminal slot. |
| **D1 head refit** (fit tool) | `tools/eos/eos_head_refit.py` (identical to November worker file, §2.2); modernised wrappers `experiments/r9/next/eos_dump.py:2-21` (head silenced at threshold ≥1e6, hook-recorded states), `eos_fit_adapter.py:184` (calls the D1 tool unchanged with `--branch cfg --cfg 1 --l2 1e-3` on the native dump), `eos_replay.py:5-9` (exact replay rationale), `derive_eos_ckpt.py:19` (raw/ema head keys), `:2-6` (one weight set only, whole-checkpoint equality proof). | **Exists, NOT YET RUN** (§7.1.4). Valid-for metadata enforced in `eos_fit_adapter.py:110-119` (one checkpoint sha, one weight set, one cfg, `never_a_training_parent`). |
| **Bias/threshold** (production −1.0; D1 shift −2.8 on calibration) | Serving/eval standard `experiments/nc1/audit_entries.py:33`: `"eos_threshold": -1.0, "eos_countdown": 1`; trace summary `experiments/nc1/eos_trace_summary.py:93` (`stop_threshold_of_the_generation: -1.0`). A D1-style refit today would carry its calibration in the head bias (tool's internal rule `eos_head_refit.py:178-189`, shift grid −6…6 for ≤2 % early — *not* the November calib rule, §2.3 caution (b)). | Threshold unchanged at −1.0; no refitted bias has been applied to any UPB-native checkpoint. |
| **eos_weight** (0.1 default; 0.3 negative) | `upbn/objective3.py:102` `eos_weight=0.1`; `upbn/acquire3.py:134` `--eos-weight` default 0.1; total `flow_loss + eos_weight * eos_loss` (`objective3.py:149`). | November default retained; R1's 0.3 was not adopted. |
| **Data-only target trim** (X, negative at that dose) | STIT `pocket_eos_fix.py` (proposal only, §4); edge trim in the historical recipe `UPB_TRIM_SILENCE=0.10,0.15` — in current code guarded, not default-persisted: `upbn/train.py:344-346` ("UPB_TRIM_SILENCE must be unset for the prosody receipt-backed recipe"). Playbook diagnosis unchanged (`EOS_PLAYBOOK.md:15`): untrimmed targets cause lead/trail silence, "fix the data", not the head. | Kept as data contract, distinct from D1. |
| **New since November: ANCHOR-EOS** (training-time prevention instead of post-hoc refit) | `upbn/objective3.py:111-119` (anchor matches EOS logits to frozen parent on selected rows) + `anchor_terms:177-190`; CLI `upbn/acquire3.py:117-118` `--anchor-eos-weight` (default 0.0 = off), scope `acquire3.py:405,561`. Explicit limit (`objective3.py:114-117`): "there is no separate unconditional/CFG pass in this trainer … the serving-time guided combination … is NOT anchored; only the single conditioned pass … is matched." | The current training-side candidate; it does not reproduce D1's CFG-combined-state fit. |

**Transferability assessment.** (i) E4 already transferred completely.
(ii) D1 transfers mechanically: `eos_dump`/`eos_fit_adapter`/`derive_eos_ckpt`
are written for exactly `acquire3` checkpoints (raw *and* ema sets, one at a
time), but the fit must be regenerated per checkpoint/weight-set/guidance
regime served (playbook §2, `EOS_PLAYBOOK.md:33-35`) — a head fitted at cfg 2
says nothing about cfg 1 or a guidance schedule, and November's own transfer
to B2-EMA needed its own −0.5 calibration shift. (iii) The November fit
labelled from *generated* audio with a calibrated recogniser; on UPB-native
panels the labeller is again the gate (`eos_fit_adapter.py:16-19` splits by
speaker; undecidable languages stay INCONCLUSIVE). (iv) Nothing in D1 fixes
early-stop spikes, prompt echo or onsets — playbook §1 table lists those as
NOT fixed by a head refit.

## 8. Relation hypothesis to T3 (fragment donor prevents caps)

Current T3 facts (MEASURED, `FINDINGS.md:400-406`; `docs/SUPERVISED_TRACK.md` §35–38):

> - Fragment/self-split FR donor (T3, §35): PV500 caps 3/2 and frag-panel
>   caps 0/98 both seeds (B3: 10/13, 8/98) at full-FR PER cost +0.040 —
>   caps prevented, tradeoff real; donor-seconds confound unresolved
>   (mechanism INCONCLUSIVE per preregistered guard).
> - T3 fragment structure proven vs seconds (C1 full@⅓sec caps 11; C2 frag@matched sec caps 5/6, PER +0.011/+0.024) — tradeoff curve, no free win. (`FINDINGS.md:400-402`)

And the inference-side pre-check (§35, `SUPERVISED_TRACK.md:1946-1951`):
B3@500 on the 3–6 s self-split FR-frag panel caps 8/98 vs ~1/100 on the full
panel — "Fragment conditioning alone reproduces a PV-like cap elevation for B3
but not the full PV500 phenomenon … — partial contributor."

**Shared-mechanism candidates — all HYPOTHESIS unless marked MEASURED:**

- **H-A: EOS-positive density / target-position distribution (HYPOTHESIS).**
  E4 showed positives can be systematically missing, concentrated by length
  (87 % of 250–299-frame targets). Fragment rows (3–6 s ≈ 38–75 frames) each
  carry exactly one terminal positive per row in the current collate
  (`train.py:183`), i.e. ~3× more EOS events per donor-second than 14.7 s
  full rows (§38: "T3 frag donor exposes ~1/3 donor-seconds/step of B3 (5.0 s
  vs 14.7 s rows at equal draws)"). T3 may therefore train the terminal-slot
  state far more often — the same *slot* E4 repaired. Not separated from
  seconds/prompt confounds in the T3 design itself.
- **H-B: Regime match between training targets and served conditioning
  (MEASURED analogue).** November D1 worked because the fit used the model's
  *own free-running* states in the *served* regime (CFG 2·cond − uncond);
  the December TAE2 refit failed on non-Tamil replay precisely because its
  trajectories came from a different prompt path (`eos_repair.md:36-38`).
  T3 trains on self-split fragment conditioning and is evaluated largely on
  self-split PV fragments — regime match is a plausible shared driver, and
  the §35 pre-check (fragment conditioning alone elevates B3 caps) is
  consistent with it. Still HYPOTHESIS for T3's cap prevention specifically.
- **H-C: Trailing-silence content of the target (HYPOTHESIS, bounded by a
  NEGATIVE).** November targets kept up to 2 s trailing silence and caps
  followed per-language — but correcting 12 % of lines (X) did not move caps
  at +1000 steps. T3 fragments are cut at speech troughs/gaps
  (`SUPERVISED_TRACK.md:1954-1955`), so their targets carry little trailing
  silence; whether that (rather than fragment length per se) matters is
  exactly what X warns against assuming.
- **H-D: What sits in the last frames (HYPOTHESIS, with MEASURED partial
  support).** D1's failures-to-stop were a calibration offset on
  end-of-speech states (capped items peak −1.4…−1.8 vs stopped −0.3…−0.6,
  §9.1), not a final-phone effect. For T3, a *different* last-frame
  distribution exists: fragments end mid-utterance on arbitrary phones,
  whereas full FR rows end utterance-finally, 16 % on nasal vowels
  (`SUPERVISED_TRACK.md:1971-1972`); FRNAS (0 % nasal-final) caps 7/7 vs B3
  10/13 and PT (13.8 % nasal-final) caps 12/11 (`FINDINGS.md:398-400`) —
  "Nasal-final donor load partially causal" is MEASURED at that level, but
  its link to the D1 mechanism (head calibration on free-running states) is
  not established. Mark HYPOTHESIS.

What D1 does **not** predict: that fragment training preserves content.
D1 changed no acoustic weights by construction; T3 pays +0.040 full-FR PER
(`FINDINGS.md:404`). Any claim that T3 "is D1 by other means" would need the
discriminating measurement the November programme used: teacher-forced vs
free-running EOS-logit separation on the *same* checkpoint, plus a refit
screen (`experiments/r9/next/eos_replay.py`) on B3 vs T3 trajectories.

## 9. Exhaustive search evidence

Commands actually run (development Mac, this repo unless stated):

| search | result |
|---|---|
| `git log --all --since=2026-11-01 --until=2026-12-05 --oneline \| wc -l` | 145 commits (1091 total). Subject/body grep for `eos\|repair\|terminat\|stop\|silence\|tail\|padding\|mask` hits: `8f93b470` Record completed attention audit…, `2c3b8484` Record CFG and EOS regime factors, `1de348fb` Add guided CFG and EOS factorial controls, `26bcd103` Record EOS controls…, `41173845` Record matched 2x2 and EOS-aware campaign results, `d0d3e0dc` Add matched 2x2 and EOS-aware timeline experiments (all Nov-30 campaign records; the November *phoneme-line* work is not in this repo's history — it is in `mynah-s2s@phon-v2`, below). |
| pickaxe `git log --all -S <t>`: `eos_repair` / `repair_eos` / `EOS_REPAIR` / `fix_eos` / `eos-repair` / `derive_eos` / `PHON_EOS_PAD1` / `eos_pad1` | 5 / 0 / 0 / 0 / 3 / 14 / 0 / 1 commits. The `eos_repair` hits are the Dec-04 migration/consolidation commits (`4136a905`, `3f67c478`, `33ab461a`, `6f0e8569`, `9269dff4`), not a November procedure. |
| `grep` repo-wide for `eos_repair\|repair_eos\|EOS_REPAIR\|fix_eos\|derive_eos` | 100 matches (truncated at limit): `overnight/eos_repair.md`, `docs/EOS_PLAYBOOK.md`, `docs/history/STATE_LOG.md:58`, `experiments/r9/next/derive_eos_ckpt.py`, Dec review evidence trees. |
| `grep -ril eos` in `experiments/r9/next` / `experiments/prosody` / `scripts` / `tools/eos` | 28 / 47 / 67 / 1 files; repair/pad-specific hits 8 / 3 / 0 / 0. |
| `docs/EOS_PLAYBOOK.md` read in full (151 lines); `docs/history/{CURRENT_STATUS,EXECUTION_RECOVERY_20261130,HANDOFF_20261204,DIRECTION_20261203,CONSOLIDATION_20261205}.md`; `docs/history/memory/{01_TIMELINE,02_PRE_UPB_PHONEME_LINE}.md` | Playbook §4/§6 names the November procedure "D1", R2h, and the frankenstein-lab paths; DIRECTION table line 117: "Mixed21 D1 \| EOS head refit on free-running states \| VALIDATED on Mixed21 (R2h: caps .29 → 0); NOT applied to Mixed23 → track A". |
| `mynah-s2s` (sibling checkout): branch `phon-v2` exists locally; `git show phon-v2:docs/phoneme-tts-training.md` (1776 lines) and `docs/phoneme-tts-eos.md` (1092 lines) | **The primary November record.** §3.14–3.19 of the training record and §§1–11 of the EOS document are quoted throughout this report. Also `50dbbc6 Pin the phoneme TTS language contract in tests` at the tip. |
| `mynah-stit` (sibling): `docs/case-study-eos-recovery.md`, `docs/case-study-eos-supervision.md`, `docs/failure-modes.md` | Public path-free accounts of D1 and E4; quoted in §3–§5. |
| `~/research-provenance-20261206/` grep (`eos\|R2h\|refit`) over `*.md/*.csv` | 32 files hit. Key lines: `MIXED21_MIXED23_CREATION.md:46-47` "R2h is an EOS-head-repair…"; `PRE_MIXED_RESEARCH_HISTORY.md:48-49` "explicitly says it is raw R2@13K with a refitted EOS head and an extended 4,006-piece tokenizer"; `COMPLETE_MODEL_GENEALOGY.md:36` "Mixed21 R2h \| raw R2@13000 \| EOS-head refit \| VERIFIED as manifest claim". |
| `~/upb-independent-reviews/` grep (`eos\|R2h`) | Hits are the Nov-30/Dec deepseek/fable packages (`checks.py` eos_supervision, patches) — interface-contract work, **not** the November D1 procedure; labelled NOT the repair. |
| Workers (read-only ssh, text only): `dgx` (spark-950f) `ls ~/frankenstein-lab/phon/v3_060/` + `cat …/candidates_20261126/R2h_13000_d1/README.md` + `cat …/code-84ea639/labs/phoneme_tts/eos_pad1.py`; md5 of `eos_head_refit.py`/`eos_pad1.py` on both workers | R2h archive present on both (`candidates_20261126/{R2_13000,R2h_13000_d1,B2h_10000_ema_d1}` on dgx2); `eos_head_refit.py` md5 `60dc1770…` identical on both workers and identical to local `tools/eos/eos_head_refit.py` (diff = 0 lines); `eos_pad1.py` md5 `53d94cfd…` both workers. Worker A `regression/eos_refit_mixed23/{fit_l2_1e-3,fit_union_tv,cand_refit}` and `regression/short_utterance_20261202/{eos_dump,eos_fit,eos_confirm,…}.py` present; worker B `regression/eos_repair/` present with `gates/ER-F-ta-eval-…/adapt_gate.txt` (PASS, §6.2). `~/upb-remote-evacuation-20261129/` listed (coordinator/evaluator-runtime/upb-remote/worker-runtime); no additional EOS-repair procedure found there beyond the trees above. |
| Deploy-commit anchors noted in sources | Mixed21 trainer `b4508ae` (africa-tts vendored Kyutai trainer); STIT evidence trees `stit_06ba2d8`; consolidation STIT integration `986d853` (`CONSOLIDATION_20261205.md:14,94-100`); phoneme record branch `phon-v2` commit `50dbbc6` (`02_PRE_UPB_PHONEME_LINE.md:3`). |

**Closest EOS artifacts that are NOT the November repair** (labelled to avoid
re-conflation): (a) Dec-04 Tamil `eos_repair` F/R/RF programme (§6.2);
(b) Dec-03 Mixed23 A1 refit (§6.1) — same tool, different checkpoint, not
adopted; (c) STIT `pocket_eos_fix` target-correction *proposal* (§4, negative
as a repair); (d) DeepSeek/Fable interface packages' `eos_supervision` checks
(static contract checks, no refit); (e) `scripts/timeline_eos_conditioner.py:142-147`
(an experimental conditioner loss, `eos_target[:, -1] = 1.0` — unrelated
timeline work, not D1/E4); (f) the many `eos_pad1_*.json` receipts (§5) —
those *are* E4 hook counts, the supervision fix, not the D1 head refit.

## 10. NOT VERIFIED / limits of this recovery

- The November dumps, `head_cfgN.pt`, `calib_sweep_cfgN.json` and gate outputs
  were **not** re-derived here (read-only task; no checkpoint loaded). Their
  existence is attested by the archived README's file list (`recovery/{heads,labels,sets,gates}`) and `SHA256SUMS_ALL` on worker A.
- Numbers in §3 are as recorded in `phoneme-tts-eos.md` §10–11 and the STIT
  case studies; this recovery did not recompute them from raw audio.
- Whether the −2.8 bias (vs the fine-grid −2.6) would change any November
  conclusion: recorded as not affecting the final evaluation (§10.4
  correction), not re-run.
- No listening evidence for D1 was found in any searched tree.
