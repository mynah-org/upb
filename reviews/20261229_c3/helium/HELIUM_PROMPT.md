You are the independent scientific reviewer for UPB (universal phonetic backbone TTS). Read-only review: do not edit, execute commands, launch jobs, access credentials, or grant GO.
First line MUST confirm the END OF INPUT marker and the number of FILE sections received. Classify each finding CONFIRMED / RISK / QUESTION with file evidence. Separate MEASURED facts from HYPOTHESES. End with a ranked verdict.

Task: adjudicate UPB's EOS/termination research history and the newest C2 result. Distinguish for each major mechanism:
(1) genuinely falsified (valid measurement, adequate power);
(2) specific implementation falsified (instrument/bundle/label defects);
(3) limited by invalid or insufficient measurement;
(4) promising but abandoned before receiving causal authority (never wired to stopping);
(5) the smallest architecture capable of reliable bounded termination with measured completeness, cheap at inference (12.5 latent fps, CFG, KV cache, no external ASR at serve time);
(6) mechanisms that could preserve EOS through future phonetic acquisitions (each acquisition must pass a permanent regression battery).
Require yourself to name concrete falsifiers and cheap recomputations. Do not reopen every negative: prioritize load-bearing conclusions.

Established measurements (from receipts in bundle):
- Track A RMS controller: torture battery 616 gens/arm: served trail>2s 0/616 all languages vs native 9.9% (p99 21.9s), but served p95 1.04s (gate <0.8 FAIL) and adjudicated content cuts 11/616 (1.79%, FAIL). Not adopted.
- C2 shootout (500-step TF progress+ending heads): primary trail>2s CI includes 0 (kill fired); flow +1.04%. Free-running head MAE 0.039 vs clock 0.144; AUC saturated 1.0 for all signals. Representation present-but-unused (heads had no stop authority).
- M0/D3 guided-EOS pilot: negative (TF supervision did not transfer free-running).
- Gate (iii): per-step SDPA fidelity exact; strict full-trajectory 1e-3 fails on en by autoregressive amplification.
Known historical defects to account for: replay-language filtering/stale launchers, Viterbi-state misinterpretation, wrong-checkpoint/encoder-bundle mismatches (clone_guard now catches), silent clone substitution failures, CTC recognizers blind to emphatic units, donor-pool coverage bias (Arabic 2541/4000 labeled).
A C3 controller (progress+ending+RMS+eos signals, explicit states, bounded recovery) is being implemented separately; judge whether that direction + M1 v2 (free-running on-manifold supervision) is the right decomposition, or propose the smaller sufficient architecture.

Files follow. END OF INPUT after the last file.

===== FILE: reviews/20261229_night/stage0/TRACKA_RECEIPT.md =====
# Track A zero-training inference controller — receipts (2026-12-29)

Design: streaming state machine around the existing generation loop.
Signals (all causal): per-branch EOS logits, decoded-audio RMS activity
(Mimi streaming decode in 2-frame chunks, hysteresis vs running p90),
frame count. Stop authority: silence hangover (default 12 frames = 0.96 s
of inactive decoded audio after >= 8 active frames and >= 16 frames);
native EOS remains a parallel stop; frame cap bounds everything;
non-finite latent/EOS aborts as FAILED_NUMERICAL. Every item emits
{reason, completeness, stop_frame, silence_run, active_frames} — no
silent trimming: served audio is exactly the generated prefix and the
termination reason is part of the record. Implementation:
`controller_gen.py` (fork of the parity-checked factorial loop; disabled
path bit-identical, verified 6/6 wav sha vs factorial baseline).

## Offline replay on existing battery generations (188/arm, C0 shown)

| rule | served trail>2s | trail p95 | cut rate |
|------|----------------|-----------|----------|
| native | 17.0% | 7.2 s | — |
| hangover 6f | 0.0% | 0.48 s | 9.6% |
| hangover 12f (hyst.) | 0.0% | 0.96 s | 0.53% (1/188) |
| hangover 25f | 0.0% | 2.0 s | 1.6% |
| 12f + EOS gate (>−4) | 11.2% | 6.5 s | 0.5% |

EOS-gating hurts: the broken EOS logit stays < −4 through long terminal
silences. Internal-pause distribution in generated audio: p99 = 0.8 s,
so a 0.96 s hangover sits just above natural pauses. Causal-p90 activity
misclassifies quiet babble stretches as silence (yo__2150 in-loop smoke:
stopped at frame 38 while native activity continues — a real premature
risk on babble/quiet-speech items; prompt-anchored thresholds replayed
worse on cuts). Latent→activity linear probe unreliable across item
folds (AUC 0.54–0.98) → decoded RMS is the activity signal.

## In-loop smoke (6 factorial items, D3A3000-EMA, seed 11)

OFF parity: 6/6 wav sha identical to the factorial baseline.
ON: en__1819 native_eos at 125 (genuine long speech untouched);
cs__2073 native at 22; sw__1046 controller stop 48 (native 125, ~7 s
silence → ~1 s served trail); yo__1427 stop 50 (native 125);
yo__4875 stop 74 (native 96, reference 6.0 s — matches); yo__2150
controller stop 38 (native 343 babble frames; post-stop activity exists
— premature-cut risk item, see above). Prefix audio identical to OFF
(max abs diff ≤ 9.2e-5, decode-path numerics).

## Fixed-Tv content (XLSR floor, paired vs identity, 16 items)

Permuting the voice prefix degrades content, not only timing:
PER diff shuffle +7.6pp, swap2 +5.7pp, reverse +2.3pp (recall −4.4/−4.6/
−1.2pp). Duration compression from prefix disorder is therefore NOT
evidence of temporal control — it is realization damage. (Identity PER
0.284 absolute: recogniser floor; paired diffs are the signal.)

## CTRL94 in-loop validation (188 gens/arm, D3A3000-EMA, seeds 11/29)

Native baseline (OFF): trail>2s 12.77%, trail>5s 6.38%, trail p95 6.02 s.

| config | served >2s | served >5s | p95 | activity-cuts | adjudicated content cuts |
|---|---|---|---|---|---|
| v1 (winsorized causal-p90, hangover 12f) | 0.0% | 0.0% | 1.04 s | 8/188 (4.26%) | 2/188: it10446 (genuine long internal pause), it12428 (final word) |
| ONF (hangover 25f + EOS veto −8) | 6.91% | 0.0% | 2.08 s | 5/188 (2.66%) | 1/188 confirmed (it12428 final word, segment decodes “…amavaluː”); 1 ambiguous (sw29791174, garbled 8-phone segment); 3 babble tails (empty segments) |

Reasons v1: native_eos 111, controller_silence 76, FAILED_BOUNDED 1.
Reasons ONF: native_eos 159, controller_silence 27, FAILED_BOUNDED 2.
**Frontier verdict:** no RMS-activity config satisfies both boundedness
(trail>2s ≈ 0, p95 < 0.8 s) and content safety (cuts ≤ ~0.5%) — the
activity estimator is the binding constraint (quiet babble and quiet
speech are not separable by decoded RMS). v1 is the stronger
boundedness fail-safe (deterministic bound, explicit FAILED_BOUNDED
accounting) with a measured ~1% content-cut risk concentrated on
long-pause/quiet-final items; ONF trades most of the tail elimination
for fewer cuts but still cuts it12428. Neither is adopted into serving
on CTRL94 alone; the torture battery (below) is the adoption test.
Serving integration has NOT been done (fork-only) — nothing to roll back.

## S0 gate (iii): in-situ SDPA vs explicit-softmax fidelity

EAGER2 produced NaNs from decode step 1: pocket KV caches are
NaN-pre-filled, masked slots carry NaN k/v, and `0 * NaN` poisons a
naive eager `w @ v` (flash SDPA is immune). Fixed with `nan_to_num` on
k/v in the eager clone (s0gate3_gen.py sha256
`4680d23a…`, deployed hash-verified); EAGER3 PASS. Comparison vs SDPA2
(3 items): stop frames identical 3/3 (125/125/22), stop EOS agrees to
0.002. Per-frame divergence starts at bf16 quantum (~1e-3 by frame 10)
and amplifies autoregressively (en: eos 8.1e-2 by frame 40) — the
pre-registered strict "<1e-3 over the full trajectory" criterion FAILS
on en/yo-z as written; per-step kernel fidelity and decision-level
identity hold. Recorded as strict-fail/mechanism-pass; the in-situ
attention probe (explicit softmax on captured qk each step) is
validated for per-step readout use.

## Torture battery evaluation (complete, 2026-12-29)

Panel v1 (308 items) prompt repair 2026-12-29: 102 rows (es/it/de/pt)
lacked resolvable `prompt_audio`; filled by existing conventions
(mls23split wav/prompt 40, ebtrim_prompts 2, mls23prompt/prompts 60;
remaining 206 rows already carried mls23clean/ar_donor paths). First
queueing (SA-N28-TORTURE*-S*) failed fast on `KeyError: prompt_audio`
(no generations burned); requeued as `-R2` OFF/ON x seeds 11/29,
clone-guard verified. All 4 entries PASS; readout
(`torture_readout.py`, same hysteresis-RMS estimator as CTRL94;
616 gens, 0 missing wav; reasons: native_eos 424,
controller_silence 191, FAILED_BOUNDED 1).

| metric | native (raw) | served (v1 controller) |
|---|---|---|
| trail >2 s | 9.9% | **0.0% (0/616)** |
| trail >5 s | 5.68% | 0.0% |
| trail p95 | 5.86 s | 1.04 s |
| trail p99 / max | 21.91 s / 24.88 s | 1.04 s / 1.04 s |

Per-language served >2s = 0.0% in all 12 languages (native worst:
yo 48.3%). Item-level 0/308 → rule-of-three 95% upper bound ~0.97%.
Activity cuts 33/616 (5.36%), CTC-adjudicated on the post-stop
segments of the OFF audio: **11 content cuts (1.79%)**, 3 ambiguous
fragments, 19 babble/empty tails. Content cuts: it10446, it12428,
it5077_000018, it5077_000032, it6807, pt10250, de2506_000033,
de3731, de2506_000029, cs16534201460580009056, es13697 (several after
genuine long internal pauses; it12428/pt10250 lose final content).

**Gate adjudication (TORTURE_SPEC v1):** (1) served trail>2s zero
observed — PASS (0/616; not a population-zero claim). (2) served
p95 < ~0.8 s — FAIL (1.04 s; structural hangover floor 12f = 0.96 s).
(3) no material premature-cut increase — FAIL (1.79% adjudicated
content cuts). (4) retention battery — UNMEASURED in this run
(inference-only fork; prefix-identity property stands from CTRL94).
**Verdict: v1 controller NOT adopted as the release fail-safe.**
The torture panel confirms the CTRL94 frontier at scale: decoded-RMS
activity cannot jointly pass boundedness and content safety. The
permanent path is the B/C2 progress shootout (`SHOOTOUT_PREREG.md`),
with M1 v2 behind it; the controller remains available fork-only
behind explicit completeness labeling if an interim bound is wanted.

## Status / next gate

Torture OFF/ON readout against `TORTURE_SPEC.md` gates decides the
interim fail-safe adoption. The permanent fix remains Track B/C
(cursor/event progress) or D (M1 on-manifold) per the Helium
reconciliation; a latent activity probe (v2) is only justified if the
torture readout shows cuts — not tails — dominating.

===== FILE: reviews/20261229_night/stage0/C2_READOUT_RECEIPT.md =====
# C2 shootout readout — verdict (2026-12-29)

Arms: A0/A1 500 steps from D3A3000-EMA on labeled D1-clean pools
(C2_ARMS_RECEIPT.md). Battery: preserve panel_test8, EMA weights,
seeds 11+29, 188 gens/arm (`c2_battery.json`, STIT speech_bounds
trails via analyze_battery.py; paired readout c2_readout.py).

Paired endpoints A1 − A0 (item bootstrap 95% CI, n=188):
- trail>2s: −1.06pp [−4.26, +1.60] — CI includes 0
- trail>5s: −1.06pp [−3.19, +1.06]
- capped: −0.53pp [−1.60, 0.00] (A0 4/188, A1 3/188)
- dur_ratio<0.6 proxy: −1.06pp [−2.66, 0.00]
- trail medians identical 0.34 s; p90 3.10 s (A0) vs 2.48 s (A1)
- flow loss steps>50: A0 0.2855 vs A1 0.2884 (+1.04%)

Kill criteria (SHOOTOUT_PREREG, frozen):
- (ii) FIRED: primary trail>2s CI includes 0 (caps point-improve
  but CI touches 0). No credited improvement.
- (iii) not fired: flow degradation +1.04% < 2%.
- (i) free-running progress accuracy MEASURED afterwards (capture
  SA-N28-C2CAP-S12, `c2_auc.json`, 83/94 items): head MAE 0.039 vs
  clock 0.144 (diff CI95 [-0.115, -0.085]) — the representation IS
  present free-running and far better than elapsed-time. AUC for
  content-complete detection saturates at 1.0 for head, clock and
  ending head alike (diff CI [-0.012, -0.002]) and is uninformative
  as operationalized. So: representation present-but-unused (heads
  had no stop authority; joint TF training did not reshape stopping
  in 500 steps). Kill (ii) stands regardless; a future preregistered
  variant wiring the head into a controller, or M1 v2 on-manifold
  EOS training, would be a different mechanism — not a tuning of
  this one.

**Verdict: NEGATIVE for the tested form** (joint TF progress/ending
heads, weights 1.0/1.0, heads lr 1e-3, 500 steps). The heads fit
teacher-forced labels almost exactly (progress MSE 0.0995→0.0026)
yet free-running tails do not significantly move — the TF→FR
distribution shift again, now shown for progress supervision
exactly as for guided-EOS in the M0 pilot. No weight/lr tuning
(epilogue forbidden by prereg). Per adopted ordering the next
mechanism is M1 v2 (on-manifold, free-running externally-labelled
trajectories); the AUC capture lane remains scientifically useful
for M1 design (representation present-but-unused vs absent
free-running) and is queued as a diagnostic, not as a rescue.

Raw battery trails remain poor in absolute terms (p90 ~2.5–3.1 s):
the shootout does not change the interim controller picture
(torture gates stand: v1 not adopted).

===== FILE: reviews/20261229_night/stage0/PILOT_RECEIPT.md =====
# M0 pilot readout — guided EOS (D3) vs plain EOS controls (2026-12-28 night)

Pre-registration: `PILOT_M0_PREREG.md` (written before any result).
Implementation: Neon-High reviewed (`../review/NEON_D3_RECONCILIATION.md`);
trainer revision r10 / stage GUIDED10 (finding G10-01).

## Arms (500 steps from D3A3000 EMA, D3A recipe, seed 23, anchors identical)

| arm | eos_weight | guided | train entry | checkpoint |
|-----|-----------|--------|-------------|------------|
| C0 | 0.1 | off | SA-N28-TR6C0S23R2R3R5 PASS | SEQSTEP6C0-S23/train/checkpoint_000500.pt |
| C2 | 0.2 | off | SA-N28-TR6C2S23R2R3R5 PASS | SEQSTEP6C2-S23/train/checkpoint_000500.pt |
| D3 | 0.0 | 0.1 @ cfg 2.0 | SA-N28-TR6D3S23R2R3R5 PASS | SEQSTEP6D3-S23/train/checkpoint_000500.pt |

Battery: preserve panel_test8, EMA weights, seeds 11+29, 188 gens/arm
(entries SA-N28-BATT6{C0,C2,D3}-EMA, clone_guard verified against the
deployed-HEAD bundle). Readout: `analyze_battery.py` over raw wavs
(STIT speech_bounds, trail_s), paired by (filename, seed), CIs by item
bootstrap (`pilot_readout.py`). Data: `pilot_battery.json`.

## Paired results (D3 − control, percentage points)

| endpoint | D3−C0 | 95% CI | D3−C2 | 95% CI |
|----------|-------|--------|-------|--------|
| trail > 2 s | +2.13 | [0.00, +4.79] | +1.06 | [−1.60, +3.72] |
| trail > 5 s | +2.13 | [−0.53, +5.32] | 0.00 | [−2.66, +2.66] |
| capped (trace) | +2.13 (10→14) | [0.00, +4.79] | +0.53 (13→14) | [−1.06, +2.13] |
| dur_ratio < 0.6 (proxy) | −1.06 | [−3.19, +1.06] | −0.53 | [−1.60, 0.00] |

Trail medians/p90: C0 0.52/6.26 s, C2 0.56/7.02 s, D3 0.48/7.20 s
(parent D3A3000-EMA baseline: 0.88/6.08 s, capped 11/188).
D3 `eos_null` telemetry flat over 500 steps (first-50 mean 0.0077,
last-50 mean 0.0077): no null-branch drift at this dose. Dev EOS BCE
≈0.0055–0.0063 in all arms: the parent is already converged on this
term, so 500 steps at lr 1e-5 barely move the EOS behaviour.

## Verdict against the pre-registration

- Primary endpoint (trail>2s reduction with CI excluding 0 vs C0, and
  beating/matching C2): **not met** — point estimate is adverse vs C0
  and D3 ties the plain-weight C2 arm everywhere.
- Guardrail proxy (dur_ratio<0.6): no premature-stop signal.
  ASR probe scoring executed (SA-N28-SCO6*-EMA PASS) but the Kabyle
  pair-probe yields **no calibrated cells** on the preserve panel
  (`gen_pv_probe.json` cells empty in all three arms): the ASR
  guardrail component is UNMEASURED on this panel, not passed.

**Classification: NEGATIVE for the tested form** — teacher-forced
guided-EOS supervision at weight 0.1/cfg 2 for 500 steps from a
converged parent. The guided formulation is unnecessary at this dose
because plain `eos_weight=0.2` matches it; and no EOS-weight variant
improves the tails, consistent with the pre-registered reading that
the binding limitation is the teacher-forced/free-running state
distribution, not the logit being supervised. Next mechanism per
preregistration: on-manifold supervision (M1), not more weight tuning.
A larger-dose D3 arm remains scientifically open but is not justified
by this readout alone.

===== FILE: reviews/20261229_night/upstream2/UPSTREAM2_AUDIT.md =====
# Upstream extension 2 — timestamped fork, issue #66, newest trainer vs UPB

**Date:** 2026-12-29 (Mac-only: GitHub primary sources + clones + this checkout; no SSH, no GPU, no model run).
**Ownership:** only `reviews/20261229_night/upstream2/`. Companion code-level file: `fork_mechanism.md`.
**Relation to prior audit:** extends `../upstream/UPSTREAM_AUDIT.md` (2026-12-29,
UPB @ `499618b4`, upstream v4.0.2) — read first, **not repeated**. This file
adds only: (a) the timestamped fork, (b) issue #66/PR #280 + a fresh
EOS/silence/timestamp scan, (c) trainer changes/confirmations since that audit
including two items it marked UNVERIFIED, (d) the NeuTTS summary. Where this
file and the prior audit disagree, §1 says so explicitly.

**Revisions pinned**

- UPB checkout HEAD `4d04dd17478153069687bf4460d108cf124ba0c8`. Local SHA-256:
  `upbn/train.py 08e8bc07…` (unchanged from prior audit),
  `upbn/objective3.py f4cd6b28…` and `upbn/acquire3.py 0a3aaee0…`
  (**changed** since `499618b4` — guided-EOS, §3.2).
- Fork: `dpm63/pocket-tts-timestamped` @ `dd0beb98de56fc56f516113a23279a6be937a85c`
  (v1.5.0, 2026-12-22 read from commit; pushed 2026-12-28), shallow clone
  `/tmp/upb_ts_fork/repo`.
- Upstream: `kyutai-labs/pocket-tts` `main` @ `cf3c1807c2d78b9776cb99c77f4186665a07041f`
  (2026-12-28). Latest release still **v4.0.2** (`5d508ed…`, 2026-12-28);
  post-v4.0.2 commits touch only `training/modules/muon.py`, the local align
  script (#491), tests, and Rust version (compare API, `MEASURED`). Trainer
  facts below are therefore also v4.0.2 facts.

**UPB failure baseline for plausibility judgements** (coordinator-provided
this pass, not re-measured here): terminal-trail p90 ≈ 6–7 s, cap rate
≈ 5–7%, Yoruba (`yo`) catastrophic. These are worse than the prior audit's
96-pack numbers (19.8% excess silence, caps8 2.26%) — presumably a different /
newer battery. Rankings below use the provided baseline; magnitudes from the
prior audit are not carried over.

## 0. Head findings

1. **The timestamped fork is a causal, read-only attention readout — not an
   aligner and not a fix for anything.** Per generated frame it softmaxes
   2–5 searched heads' queries over text keys only, maps tokens→word units,
   and runs a monotonic FSM gated by decoded-audio voicing. No new parameters,
   <0.1% FLOPs, ~0.05 ms/frame capture-only on this Mac (synthetic probe).
   It cannot influence EOS/latents/audio. **For UPB its value is diagnostic**,
   not therapeutic: a causal per-word clock during generation — including,
   potentially, an online wasted-trail measure (last-word close frame vs
   stop frame). It does **not** port as-is: UPB serves CFG=2 with IPA-segment
   conditioning, the fork serves single-pass SentencePiece text; both the
   capture site (cond row only) and the token→unit mapping (encoder segments,
   not tokenizer offsets) and the head search itself must be redone for UPB
   checkpoints (§2.3). License of the fork code is MIT, byte-identical to
   upstream's `LICENSE` (`MEASURED`).
2. **Issue #66 ("Word-level timestamps") was closed 2026-09-03 as done-via-fork,
   with no upstream merge.** The implementing PR #280 (dpm63, 2026-09-01) was
   closed unmerged 2026-09-02; maintainer gabrieldemarmiesse closed #66 pointing
   at the standalone fork. Upstream `main` today has **no timestamp code**
   (`MEASURED`, normalized diff). So "upstream timestamps" = adopt the fork's
   mechanism (MIT), not wait for upstream.
3. **Newest upstream trainer = prior audit's trainer, plus primary-source
   confirmation of the RL stage it had only secondarily.** EOS loss, shifted
   mask, target-end trim (`TRAIL_SEC=0.2`), audio/latent paths, bucketing
   default 5, distill-with-frozen-heads — all byte-for-byte the mechanisms
   already tabled (`MEASURED` on `cf3c180`). Newly verified from source:
   Gaussian-Z GRPO (#453/#456) and ReFL (`training/rl/refl.py`) **both freeze
   `flow_net` and `out_eos`** in the distillation setup they require, and
   roll out free-running generations (no-EOS rows get no reward / are dropped).
   Upstream's current fine-tuning stance really is "never move the EOS head;
   move backbone state (guided distillation, RL anchor) or fix data ends."
4. **One UPB-side change since the prior audit matters:** `objective3.py` now
   contains guided-EOS supervision (default **off**, `guided_weight=0.0`) —
   BCE on exactly the serving logit `out_eos(z_null + cfg·(z_cond−z_null))`.
   The prior audit's D3 ("UPB trains no guided pass in any objective") is now
   **stale as a code statement**; it remains true for any run that didn't turn
   the flag on. This is the upstream-distillation idea implemented UPB-side in
   EOS-head space rather than backbone-z space (§3.2, D3 update).
5. **Nothing in the newest upstream trainer explains the provided baseline
   (trail p90 6–7 s, caps 5–7%, yo catastrophic) better than the prior audit's
   ranking.** D1 (target-end truth) still first, D3 (CFG-guided EOS) second
   and now actionable in-code, D11-new (no free-running reward/rollout term
   UPB-side) is the only genuinely new divergence row — plausibility as an
   *amplifier-remover*, untested form in UPB. The fork contributes measurement,
   not a mechanism fix (§3.3).
6. **Issue scan found no new upstream EOS/silence fix beyond the prior audit's
   list.** Relevant open items remain #113 (max-length-without-EOS, stale-voice
   cause suggested), #6/#242 (in-text pauses, PR open/draft), #347 (end repeats,
   already known). New since prior audit: #490/#491 local forced-alignment
   duration (aligner tooling, not serving), #369 (config EOS threshold default,
   already in main).

## 1. Corrections/updates to the prior audit

| # | Prior audit statement | Update (evidence) |
|---|---|---|
| U1 | §8.6: "#459 Gaussian-Z RL primary page (frozen-EOS claim currently secondary)". | **Resolved primary-source.** `training/rl/gaussian_z_rl.py`, `training/args.py:111-139,299-304`, `training/modules/builders.py:118-119` on `cf3c180`: RL requires a distillation setup (`distill_cfg_coef>0`); `attach_distillation` does `disable_grad(flow_lm.flow_net)` and `disable_grad(flow_lm.out_eos)`. Claim confirmed from code, not search snippets. |
| U2 | D3: "UPB trains no guided pass in any objective" (@499618b4). | **Stale.** `upbn/objective3.py:135-203` (guided-EOS, 2026-12-28) + `upbn/acquire3.py:151-156,420-423` flags, default `guided_eos_weight=0.0`. Anchor z/EOS still conditioned-only (`objective3.py:128-130` limit text unchanged). |
| U3 | §2 context/#280 absent (fork known only as README link). | **Added.** #66 closed-via-fork; PR #280 closed unmerged; fork mechanism audited (§2, companion file). Upstream main has no timestamps. |
| U4 | "Upstream main post-v4.0.2" horizon open-ended. | **Pinned:** main `cf3c180` differs from v4.0.2 only in muon/align-script/Rust-version. No trainer drift to re-audit. |
| U5 | §5.6 RL described from secondary sources ("Gaussian-Z GRPO, PR #459"). | **Superseded by §3.2 D11** with primary file:line. (PR numbers #453/#456 per search API; the #459 numbering in the prior audit was not re-verified — cite code, not the PR number.) |

Everything else in the prior audit (D1–D10, §2 PR table, corrections C1–C7)
was spot-re-verified against `cf3c180` where this pass re-read the files
(loader, model, args, encode) and stands.

## 2. Timestamped fork + issue #66

Full code detail: `fork_mechanism.md`. Summary verdicts here.

### 2.1 Issue #66 record (`MEASURED` via `gh`, 2026-12-29)

- **#66 "Word-level timestamps"** — opened 2026-01-19 by vvolhejn (contributor),
  label `enhancement`, **closed 2026-09-03**. Body: track interest in
  word-level timestamps "when was each word of the input said?"; Pocket has
  none natively; would integrate an extraction pipeline if interest is
  significant. References Kyutai TTS 1.6B timestamps and issue #37 (visemes).
- **Community demand comments:** alexboone29 (2026-02-20, needs it, rejects
  post-processing overhead on-device), gabrielcsapo (Whisper post-hoc sync
  works, memory juggling), damageboy, leonaaardob (2026-06-20, voice cloning
  needs timestamps).
- **Maintainer/contributor position:** vvolhejn (2026-06-22): unlikely to be
  prioritized; would welcome a PR but warns it is "definitely a research
  project", suggesting whisper-timestamped-style attention inspection adapted
  to a decoder-only model. gabrieldemarmiesse (collaborator, 2026-09-03,
  closing): fork added to README, "We can consider this issue done then."
- **Linked PR:** cross-reference timeline shows **PR #280 "Implement word-level
  timestamps"** by dpm63 (created 2026-09-01, **closed 2026-09-02, not merged**).
  Its body is the design record: searched heads attend to current/next word;
  RMS −60 dB silence gate disambiguates; alternatives (argmax jump, any-future
  dominates) rejected; per-head MAE vs CrisperWhisper 2.0 small **as reported
  in the PR** (e.g. English 2026-04 L3H8: 44.5 ms, 552 samples); stated
  limitation that streaming==non-streaming algorithm leaves DTW accuracy on
  the table; overhead claim +0.8 ms first frame / +0.2 ms subsequent on
  i5-12400F (author-reported).
- **No upstream fix exists to port.** Upstream `main` `cf3c180` contains no
  timestamp module, config field, or API (`MEASURED`, normalized diff + grep).

### 2.2 Fork mechanism verdict (one line each; detail in companion file)

| Question | Verdict |
|---|---|
| How extracted? | Searched backbone attention heads, read out per frame — no separate model, no forced alignment, no ASR. Softmax over text keys only, tokens→units overlap mapping, head-averaged. |
| Causal during generation? | **Yes, with decoder lag.** Scores use query *t* vs keys ≤*t*; monotonic FSM, ≤1 word advance/frame, never revised. Events emit from the decoder thread per decoded 80 ms frame, so wall-clock lags generation by queue/batch, not by lookahead. Non-streaming API uses the identical causal algorithm. |
| Realized speech or expected alignment? | **Hybrid, attention-led.** Times are frame indices on the realized decoded audio and opening requires a voiced frame; word *identity* is the attention pointer. Skipped/mispronounced words with normal attention movement are timed by the plan, not the sound; never-opened words are absent. Fork's own Rust README: "not proof that every word was pronounced". |
| Word/char? | Words (plus punctuation units internally). **No character timestamps.** |
| KV-cache/streaming? | Compatible by construction: re-reads existing KV keys post-SDPA, prefill ignored, per-chunk alignments with time re-basing, teacher-forced continuation handled (prev chunk = untimed context). |
| CFG interaction? | **Fork has no CFG serving at all** (single conditioned pass; grep `MEASURED`). Capture returns batch row 0 and slices one text span for all rows — incompatible as-is with UPB's 2-row CFG batch (§2.3). |
| Cost? | 0 params. ≈7.6k MACs/frame (<0.1% of backbone) at chunk cap. Capture-only probe 0.05 ms/frame (2 heads, Mac). PR-reported end-to-end +0.2 ms/frame unverified here. |
| Accuracy? | Fork-reported vs CrisperWhisper-2.0-medium: MAE 38–72 ms, skip 0–0.16% across 28 checkpoints (1,500/500-sample protocols). **Not reproduced** (no weights run). |
| License? | Code: **MIT**, `LICENSE` byte-identical to upstream (`MEASURED`). Weights/voices: separate upstream/HF terms, not audited here. |

### 2.3 What porting to UPB would actually require (gaps, `HYPOTHESIS` effort)

1. **Conditioning mismatch (the big one).** Fork mapping assumes conditioner
   tokens at known KV offsets (`tts_model.py:1153-1162` + tokenizer offset
   mapping, `text.py:185-265`). UPB serving conditions on encoder embeddings
   of IPA segments (`factorial_branch_gen.py:176-181`: `cpe.encode_texts([ipa])`
   → `t_emb` rows), right-aligned with the null row (`:183-194`). A UPB port
   needs segment→word mapping from the encoder pack (`features/seg_ids`
   small ints UPB-side) instead of SentencePiece offsets — doable, but it is
   new code, and "word" for UPB diagnostics is arguably the IPA segment group.
2. **CFG batch.** `finish_frame` returns row 0 (`alignment.py:114`) and the
   text slice is row-independent. In UPB's batch row 0 *is* cond, but its text
   starts at `width − n_seg` offset due to right alignment, and the null row
   would be sliced at meaningless positions (wasted compute, garbage scores,
   fortunately discarded). Port = capture cond row only, per-row `text_start`
   from the pad lengths (`factorial_branch_gen.py:191-194` already computes them).
3. **Head search per checkpoint/language.** Fork heads are per-checkpoint YAML
   constants found against CrisperWhisper references (`scripts/timestamp_eval/`).
   UPB's backbone is fine-tuned multilingual IPA — aligning heads may differ
   or not exist for some languages (yo included). Search cost = one
   instrumented generation sweep per checkpoint with a reference aligner;
   UPB already records per-layer mean-head attention (`factorial_branch_gen.py:111-132,224`)
   but **averaged over heads** — head identity, the thing the fork needs, is
   exactly what that recording discards.
4. **Training-time teachers-stats path:** `capture_attention` no-ops for
   seq>1 queries (`alignment.py:67-68`), so there is no teacher-forced
   timestamp readout without new code. UPB's stateless training transformer
   (`model_state=None`) would need its own capture path if labelled timings
   from reference audio were wanted.

**Diagnostic value if ported:** online last-word-close vs stop-frame gap =
wasted terminal trail measured during generation, per item, without ASR —
directly relevant to the provided baseline (trail p90 6–7 s). Caveat from
§2.2: with attention-led timing, a *silent tail after the last word* is
precisely the case where heads likely sit on the last word/next-word
boundary ambiguously; the final-word silence-close rule
(`alignment.py:179`) or `finish(audio_end)` (`:201`) may just echo the EOS
decision. Whether the fork clock detects UPB tails or merely restates them
is an empirical question — `HYPOTHESIS`, cheapest test = head-search +
capture on existing capped generations (CPU replay of recorded traces is
impossible: traces store mean-head masses, not per-head scores; needs one
new instrumented generation pass on a worker).

### 2.4 Fresh issue/PR scan (EOS / silence / termination / timestamps / duration)

`MEASURED` via `gh api search/issues` (repo-wide, 25/page) + `gh issue/pr view`
for the items below, 2026-12-29. Only items not already disposed of in the
prior audit are listed in full; known items (#347, #393, #319, #334, #394,
#397, #353) are not repeated.

| # | Title · state | Relevance |
|---|---|---|
| #113 | "Generation stops mid-sentence with 'Maximum generation length reached without EOS'" · **open** | Reporter: specific inputs hit max-length warning, final word skipped. Maintainer asks for real-world trigger; follow-up commenter traces his case to a **stale 1.x voice safetensors on 2.0** (recreated export fixes it). No maintainer fix/code change. Consistent with prior audit's "weights/state, not stop rule" pattern; no new mechanism. |
| #6 / PR #242 | "Adding silence in the text input to generate pauses" (issue, open) / "Add pause support via [pause] and SSML `<break>`" (PR #242, **open draft**) | Draft PR implements in-text silence tokens (0.25–10 s clamped) closing #6. Not merged; serving-text feature, no EOS interaction claimed. Fork README still lists #6 as unsupported. |
| #369 | "Config default for the EOS threshold (default_eos_threshold)" · closed PR | Already reflected in main (`utils/config.py:161-163` default −4.0). No change since prior audit. |
| #453 / #456 | Gaussian-Z RL PRs · closed | Primary-sourced in §3.2/D11. (Prior audit's "#459" number unverified; code is the cite.) |
| #490 / #491 | "Local forced alignment reads the entire chapter…" (issue, closed) / "Respect the first utterance's duration during local forced alignment" (PR, merged post-v4.0.2) | Aligner tooling (`training/scripts/align_data.py`) duration handling. Training-data preparation only; no serving/EOS effect. Noted because it is the only post-v4.0.2 training-tree change besides muon. |
| #280 | "Implement word-level timestamps" · closed unmerged | §2.1. The fork's upstream PR; superseded by standalone fork. |
| #37 | "Is it possible to get viseme outputs?" · open | Cross-referenced from #66; untouched. |

No issue or PR found in this scan proposing timestamp-based stopping,
attention-based termination, or a terminal-silence remedy beyond the prior
audit's set. (Search terms: EOS, silence, termination, timestamp, duration,
trailing, pause; the final `"without EOS"` query was terminated mid-run after
#113 was already captured via the EOS query — recorded as incomplete, low risk.)

## 3. Newest upstream trainer vs UPB trainer + serving

Files re-read this pass at the pins above: upstream `training/modules/model.py`
(310 lines), `training/dataloader/loader.py`, `training/dataloader/encode.py`,
`training/args.py`, `training/modules/builders.py`, `training/rl/*.py`,
`training/reward/whisper_wer.py`; UPB `upbn/train.py`, `upbn/objective3.py`,
`upbn/acquire3.py`, `reviews/20261229_night/stage0/factorial_branch_gen.py`
(recording loop mirrors serving; EOS on guided z at `:209,216,225-231`,
threshold/countdown/max_frames from the evaluator contract).

### 3.1 Confirmations (unchanged from prior audit, re-read on `cf3c180`)

- EOS loss identical formula/weight: upstream `model.py:124-131,151`
  (`eos_loss_weight` default 0.1, `args.py:177`) = UPB `train.py:249-259` =
  `objective3.py:96-102,176-184`.
- Target-end trim: upstream `loader.py:109,190-198,211-214,239-246`
  (last-word + 0.2 s, both audio and latent paths; unaligned-last-word keeps
  file end, `:130-143`) vs UPB whole-file targets (prior audit D1; UPB code
  unchanged in this respect).
- Padding/terminal slot: upstream `encode.py` pads to batch-max `T`, no +1
  (longest row lacks a positive) vs UPB unconditional +1 (`train.py:183`).
- Flow: LSD/flow-matching on valid frames only, `flow_batch_multiplier=1`
  default upstream now (`args.py:176`; prior audit noted FBM 4 in some UPB
  arms — UPB `train.py:73` default 4, `objective3.py` fbm param). No EOS
  consequence identified.
- Trainer `generate()`: CFG-combined z, EOS threshold −1.0, countdown 1,
  firing frame excluded (`model.py:220-221,278,294-310`) — UPB serving loop
  matches (`factorial_branch_gen.py:209,225-232`). Public serving differs
  (−4.0, kept tail frames, 6-frame minimum) as prior audit D2/D4.
- Distillation: student regresses teacher's **guidance-combined** z
  (`model.py:111-122,166-175`, `distill_cfg_coef`, `args.py:215`), heads
  frozen (`builders.py:118-119`), teacher-cache variant (#402) drops the live
  teacher after seeding. UPB has no equivalent backbone-z distillation target.

### 3.2 Updates since prior audit

**Guided-EOS now exists UPB-side (default off).** `objective3.py:135-146,188-203`:
with `guided_weight>0`, a null pass (text+voice dropped) runs on the same
teacher-forced history under restored RNG, and BCE is applied to
`out_eos(z_null + guided_cfg·(z_cond − z_null))` on fully-conditioned rows —
docs verified against the serving loop. Flags: `acquire3.py:151-156`
(`--guided-eos-weight` default 0.0, `--guided-cfg` default 2.0), resume-locked
(`:71-72`). Differences vs upstream's approach: upstream supervises the
*guided backbone state* (z-space MSE, EOS head frozen, `model.py:172-175`);
UPB's new term supervises the *guided EOS logit* directly (head + both
branches get gradients). Neither was run at scale in evidence available here;
which form moves caps is `UNVERIFIED` — the prior audit's P1/guided-anchor
designs in `reviews/20261228_eos2/` remain the discriminator.

**Reward/RL stage, primary-source (new row D11).** Two distinct mechanisms:

- *Gaussian-Z GRPO* (`training/rl/gaussian_z_rl.py:1-22,111-206`): roll out
  `group=64` free-running generations per text/voice feeding `z + σ·ε` to the
  **frozen** sampler head; reward = −Whisper WER (`reward/whisper_wer.py:1-44`,
  English-only normalizer, empty transcript = full error); group-standardized
  advantages; one teacher-forced pass with gradients gives the score-function
  surrogate `-A·(ε·z)/σ`; plus an anchor MSE to the frozen teacher's
  guidance-combined z on every rolled row. Rollouts hitting `max_sec=20` s
  without EOS are counted (`rl_no_eos`) and — because their frames still enter
  `lens`/`keep` if ≥ MIN_FRAMES — can enter the anchor term but rewardless
  rows get no policy gradient beyond group standardization. Requires
  distillation setup (`args.py:299-304`): live teacher, `distill_cfg_coef>0`,
  heads frozen. Optional weight-noise exploration (#454) perturbs backbone
  Linears per rollout instead of z.
- *ReFL/DRaFT* (`training/rl/refl.py:1-97`): rollout without gradients, then
  teacher-forced backbone + re-applied sampler on the rollout's own noise →
  frozen Mimi → differentiable UTMOS and wav2vec2-CTC rewards
  (`reward/utmos_ctc.py`); rows emitting no EOS in time are excluded
  (`ok`, `:58,66-70`), length ratio logged. Also mutually exclusive with
  Gaussian-Z RL (`args.py:299-302`).

Neither touches `out_eos` gradients (frozen in distill setup; ReFL's backbone
pass is conditioned, `cfg_dropout=False`, and its loss has no EOS term).
UPB-side equivalents: **none** — UPB training is purely teacher-forced
(`native_loss3`, `objective3.py:105ff`) with optional `history_noise`
(default 0, `acquire3.py` parse) as the only off-manifold mitigation, plus the
new guided-EOS term above. Twin/anchor terms are retention devices, not
free-running reward rollouts.

### 3.3 Updated divergence table (D1–D10 carried, D11 new; judged vs provided baseline)

Plausibility = expected share of trail-p90 6–7 s / caps 5–7% / yo-catastrophic
if removed alone. Baseline numbers are coordinator-provided (§header), prior
audit's measured evidence is cited, not re-derived.

| ID | Divergence (upstream → UPB) | Can it explain the baseline? |
|---|---|---|
| D1 | Target-end truth: upstream cuts at last-word+0.2 s (`loader.py:109,190-198`) → UPB whole-file targets. | **Still #1 candidate.** Prior audit: prevention SUPPORTED (SEQTRIM caps 5→0 ×3 seeds), cure INCONCLUSIVE. A 6–7 s trail p90 is far outside upstream's 0.2 s allowance by construction. Unchanged this pass. |
| D2 | Stop rule: public −4.0/keep 1–3 vs trainer/UPB −1.0/exclude (`model.py:294-310`; `factorial_branch_gen.py:225-232`). | **No (wrong direction).** UPB stop is stricter/shorter-tailed yet trails persist; prior audit falsified threshold moves (#347 −10, UPB bias shifts). Unchanged. |
| D3 | CFG-guided EOS: upstream public = single pass; upstream distill supervises guided z, heads frozen (`model.py:172-175`, `builders.py:118-119`) → UPB serves guided logit; **now has guided-EOS BCE option, default off** (`objective3.py:188-203`). | **#2 candidate, now testable in-code.** Guided logit remains off-manifold for any run with the flag off. Prior measured decomposition (cfg1 54/100 caps vs cfg2 1) stands. yo-catastrophic is consistent with a per-language guided-crossing failure, but that is `HYPOTHESIS` — no per-language guided/cond crossing join was run this pass. |
| D4 | Min-6-frames guard public-only upstream → absent UPB. | **No.** Delays stops; UPB has ~0 premature headroom (prior audit). Adopting worsens trails. |
| D5 | `end_on_pause` upstream serving → absent UPB (raw 5 s cut both sides). | **Low for tails** (onset bursts upstream-measured). E-B A/B still unrun UPB-side. Unchanged. |
| D6 | Prompt-length regime: matched 5 s train/serve UPB-side. | **Nil.** Unchanged. |
| D7 | +1 terminal slot UPB (beyond upstream) + no bucketing UPB vs default 5 upstream (`args.py:41`). | **Low.** UPB already favourable on the slot; bucketing is throughput. Unchanged. |
| D8 | Teacher-forced everywhere; upstream mitigations = guided-z distill + RL rollouts (D11) → UPB `history_noise` default 0, anchors conditioned-only. | **High as amplifier** (prior audit). D11 is the concrete form of this row. |
| D9 | Chunking/continuation: upstream ≤50-token chunks, #401 continuation → UPB single-pass `max_frames` cap. | **Medium for long items only.** Unchanged; no duration-stratified join run. |
| D10 | EMA 0.999 both; UPB short continuations + fork-from-EMA vs eval-raw conventions. | **Low-medium alone; delivery mechanism for D1.** Unchanged; paired raw/EMA caps still owed. |
| **D11 (new)** | **Free-running reward stage upstream** (Gaussian-Z GRPO + ReFL, frozen `out_eos`/`flow_net`, anchor to guided teacher z; no-EOS rollouts unrewarded/excluded) → **absent UPB** (TF-only + optional history noise + optional guided-EOS). | **Plausible amplifier-remover, unproven for tails.** This is the only upstream mechanism that optimizes *realized* generations (including their endings) rather than teacher-forced frames. But note its rewards never penalize EOS timing directly (WER/UTMOS/CTC; no-EOS ⇒ no reward/drop is an indirect signal), and heads are frozen by design — upstream treats EOS failures as backbone-state/data problems even here. Transfer cost is high (ASR reward per language; yo/Whisper coverage is exactly the weak spot). `HYPOTHESIS` until a UPB-side rollout experiment exists. |

**Bottom line vs baseline:** nothing new in upstream explains a 6–7 s trail
p90 except via D1+D3(+D8/D11 amplification) — the same ranking as the prior
audit, with D3 now having an in-code UPB implementation to test and D11 as
the expensive beyond-upstream option. The timestamp fork (§2) is a measurement
instrument for this, not a remedy: it could localize *where* tails occur
(last-word close vs EOS) cheaply **if** heads exist for UPB checkpoints —
existence is the open empirical question.

## 4. NeuTTS Mini — what this repo already established (summary only)

No new NeuTTS audit was done. Existing record:
`reviews/20261223_mac_research/NEUTTS_AUDIT.md` (primary, Q1–Q7) +
`NEUTTS_DEEPENING.md`, summarized in `STATE.md`/`FINDINGS.md` and reused in
`reviews/20261228_eos2/` designs. Established points relevant here:

- **Mechanism is the opposite pole from the fork:** Mini 1 generates symbolic
  timing events (`START/DUR/END`, 20 ms grid) interleaved with acoustic frames
  by the same backbone, under a hard grammar FSM (`done == n_units` before
  EOS is even allowed) — timings are causal *intentions* emitted before the
  word's audio finishes, never acoustically verified at inference.
- **Termination is structural there:** skip/repeat/early-EOS are
  unrepresentable in the normal path; overrun hits a labelled frame cap
  (`cut_short`). This is precisely the guarantee Pocket/UPB lacks — and the
  repo's Q7 already maps the transfer (phoneme-unit FSM for UPB) as
  ideas-only.
- **License blocks adoption:** NeuTTS Open License 1.1 (commercial use only
  below $1M revenue, extends to outputs; HF-gated weights; no Mini training
  code public). Repo verdict: ideas-only transfer in UPB's own code/data;
  no weights/code copying.
- **Contrast for §2:** fork = attention readout over realized frames (no
  control authority); NeuTTS = generated plan with control authority (no
  acoustic verification). UPB's open problem (tails despite a stricter stop
  rule) sits between them: neither mechanism, as-is, would have prevented a
  6 s silent tail — NeuTTS's FSM would (EOS unrepresentable before plan
  completion, tail bounded by stated `DUR`), the fork's would not (passive).

## 5. NOT VERIFIED / owed checks

1. **Fork runtime**: no generation run, no accuracy/overhead reproduction,
   no listening; clone-only + synthetic capture probe. Fork test suite not run.
2. **UPB baseline numbers** (trail p90 6–7 s, caps 5–7%, yo catastrophic):
   coordinator-provided; battery identity, n, and per-language split not
   re-read this pass. Plausibility calls inherit that uncertainty.
3. **Guided-EOS effect**: code read (`objective3.py:188-203`), no run results
   reviewed; whether any baseline-battery checkpoint was trained with
   `guided_eos_weight>0` is **UNVERIFIED** here.
4. **D11 transfer**: Gaussian-Z/ReFL code read on `cf3c180`; upstream's
   reported RL outcomes (WER-RL checkpoints) not re-measured; no UPB-side
   rollout experiment exists to cite.
5. **Search completeness**: one API query (`"without EOS"`) terminated
   incomplete (§2.4); HF discussions not scanned (prior audit §8.7 still owed);
   fork Rust port audited by README only.
6. **Worker-side facts** (vendored tree hashes, foundation sha, Mixed doses):
   unchanged from prior audit §8 — still owed, not re-checked (Mac-only scope).
7. **NeuTTS**: summary of prior repo audits only; Mini 1 GGUF internals remain
   NOT-VERIFIED per that audit's list.

## Appendix — fetch provenance

Clones: `/tmp/upb_ts_fork/repo` @ `dd0beb98…`; `/tmp/upb_upstream_main/repo`
@ `cf3c1807…` (both shallow, 2026-12-29). `gh` 2.96.0: issue #66 (body +
6 comments + timeline), PR #280 (body), issues #113/#6, PR #242, PR #369,
search API (EOS/silence/termination/timestamp/duration/trailing/pause),
releases list, compare v4.0.2...main, fork repo metadata. UPB files read at
HEAD `4d04dd17`: `upbn/train.py`, `upbn/objective3.py`, `upbn/acquire3.py`,
`reviews/20261229_night/stage0/factorial_branch_gen.py`; prior audit
`reviews/20261229_night/upstream/UPSTREAM_AUDIT.md` + `divergences.json` read
in full first. No files outside `upstream2/` were written; no commit made.

===== FILE: upbn/objective3.py =====
"""Corrected training objective and instrumentation (recipe revision 3).

The trainers of revision 2 (`train.py`, `acquire.py`) are kept unchanged: every result recorded before 2026-12-10
was produced by them. This module holds the corrections verified on 2026-12-10
(`reviews/20261210_neon_training_review/VERIFICATION.md`); revision-3 entry points import from here.

1. Fixed loss weight. The flow objective carries a learned log-variance network (`model.flow.w_s_t`) that is zero
   in the released base model and was trained inside the backbone group: one scalar drifting linearly, lowering
   every logged loss and dominating the clipped gradient norm. `fix_flow_weight` replaces it by a constant
   REFERENCE_LOGVAR = 0.0 (weight exp(0) = 1, i.e. the objective of the base model at its released state). The
   module keeps its tensors as buffers under the same names, so checkpoints of both revisions load each other
   strictly; the stored values are inert. It has no parameters: it cannot enter an optimiser, a clipped group or
   an EMA.
2. Separate terms. `native_loss3` returns the unweighted per-dimension flow_diag and flow_distill errors and the
   EOS loss separately (flow_distill is None on the steps where the objective skips it).
3. Contrast pass. `contrast_terms3` encodes the true and the twin text under the SAME dropout draws (language,
   interaction, unknown-symbol), the same voice-dropout decision, the same noise and the same flow time, and uses
   the instantaneous flow_diag error only: no gradient of the margin goes through the self-distillation term.
   An optional frame selection restricts the margin to the frames where the two texts change the conditioning
   most (top fraction of ||z_true - z_twin|| per row, detached).
4. Function-space anchor. `anchor_terms` keeps the student's conditioning vector and EOS logit on selected rows
   close to those of a frozen copy of the parent under identical inputs and dropout draws. `anchor_vel_term`
   (r8) additionally matches the instantaneous flow velocity itself on the selected rows: the parent velocity
   at the same interpolant point is a zero-variance distillation target (exact at the fork), unlike the
   ground-truth flow-matching target, and it constrains the flow net that `anchor_terms` cannot see.
5. `grad_report` gives the gradient norm per parameter group and the clipping decision, for telemetry.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

REFERENCE_LOGVAR = 0.0
RECIPE_REVISION = 3


class FixedLogVar(nn.Module):
    """Constant log-variance in place of the learned network; same state-dict keys, no parameters."""

    def __init__(self, old: nn.Module, value: float = REFERENCE_LOGVAR):
        super().__init__()
        self.value = float(value)
        for module in old.modules():                           # any depth: no parameter of the old network survives
            holder = self if module is old else module         # tensors held by the old module itself move here
            for pname in list(module._parameters):
                t = module._parameters.pop(pname)
                if t is not None:
                    holder.register_buffer(pname, t.detach().clone())
        for pname, t in list(old._buffers.items()):
            if t is not None and pname not in self._buffers:
                self.register_buffer(pname, t)
        for name, child in old.named_children():
            self.add_module(name, child)

    def forward(self, input: torch.Tensor, *rest: torch.Tensor) -> torch.Tensor:  # noqa: A002
        return input.new_full((*input.shape[:-1], 1), self.value)


def fix_flow_weight(model, value: float = REFERENCE_LOGVAR) -> dict:
    """Replace the learned loss weight of `model.flow` by a constant. Idempotent. Returns what was found."""
    flow = model.flow
    old = getattr(flow, "w_s_t", None)
    if old is None:
        return {"present": False, "reference_logvar": value}
    if isinstance(old, FixedLogVar):
        old.value = float(value)
        return {"present": True, "already_fixed": True, "reference_logvar": value}
    found = {k: float(v.detach().abs().max()) for k, v in old.state_dict().items()}
    flow.w_s_t = FixedLogVar(old, value)
    assert not list(flow.w_s_t.parameters())
    return {"present": True, "already_fixed": False, "reference_logvar": value, "abs_max_before": found}


def rng_snapshot(device: torch.device):
    return torch.random.get_rng_state(), (torch.cuda.get_rng_state_all() if device.type == "cuda" else None)


def rng_restore(state) -> None:
    cpu, cuda = state
    torch.random.set_rng_state(cpu)
    if cuda is not None:
        torch.cuda.set_rng_state_all(cuda)


def _backbone_z(fl, x: torch.Tensor, prefix: torch.Tensor, T_audio: int) -> torch.Tensor:
    out = fl.out_norm(fl.transformer(x, model_state=None))
    if fl.z_proj is not None:
        out = fl.z_proj(out)
    idx = prefix[:, None] + torch.arange(T_audio, device=out.device)[None, :]
    return out.gather(1, idx[:, :, None].expand(-1, -1, out.shape[-1]))


def _eos_loss(fl, z: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    shifted = torch.cat([mask[:, :1], mask[:, :-1]], dim=1)
    is_eos = ~mask
    is_eos[:, 0] = False
    logits = fl.out_eos(z).squeeze(-1)
    loss = ((is_eos * F.softplus(-logits) + (~is_eos) * F.softplus(logits)) * shifted).sum() / shifted.sum().clamp_min(1)
    return loss, logits


def native_loss3(model, enc, batch, *, assemble, text_dropout=0.0, voice_dropout=0.0, fbm=1, eos_weight=0.1,
                 force_null=False, history_noise=0.0, anchor=None, voice_dropout_rows=None,
                 guided_weight=0.0, guided_cfg=2.0, progress_heads=None, progress_weight=0.0,
                 ending_weight=0.0):
    """The revision-2 objective with a fixed loss weight expected on the model, its terms reported separately,
    optional noise on the teacher-forced audio history (inputs only, targets clean) and an optional function-space
    anchor: anchor = {"model": frozen, "enc": frozen, "rows": bool (B,), "z_weight": w, "eos_weight": w} plus the
    optional r8 keys "vel_weight" (default 0) and "vel_null_prob" (default 0, see below).
    `voice_dropout_rows` (B,) gives each row its own voice-dropout probability (donor rows against replay rows); it
    consumes the same random draw as the scalar whenever the scalar would draw, and one draw when only the per-row
    probabilities are non-zero.

    The anchor (docs/SUPERVISED_TRACK.md section 28, ANCHOR-EOS) runs the frozen parent on the SAME inputs and the
    SAME dropout draws (the teacher pass restores both RNG snapshots, so it never shifts the student's stream) and
    adds z_weight * anchor_z + eos_weight * anchor_eos on the selected rows only; either weight may be 0 (EOS-only
    anchoring leaves the z term computed but unweighted). With vel_weight > 0 the frozen parent's instantaneous
    velocity is matched too (`anchor_vel_term`, same interpolant point for student and teacher, per-dimension
    units like the native flow term; the velocity noise/time and the null-row draw come from a domain-separated
    local Generator seeded by one draw from the restored-RNG block, so the student's stream and the native
    flow/EOS terms are bit-identical to the vel_weight = 0 path and the velocity draws alias no later stream
    segment). With vel_null_prob > 0 a random subset of the anchor rows additionally gets a sliced
    student/teacher pass (only the drawn rows) with keep_text forced off, anchoring the unconditional velocity
    branch that cfg serving combines (`anchor_vel_null`, scaled by the drawn fraction n_null/n_anchor so its
    expected weight is vel_null_prob * vel_weight at any replay row count); text embeddings are reused from the
    conditioned pass, which is exact because `assemble` writes no text token for a dropped row. LIMIT: the
    z/EOS anchors and the guided combination itself are still not anchored -- only the conditioned pass (per-row
    random text/voice dropouts shared with the teacher) and, when vel_null_prob > 0, the unconditional velocity
    on the drawn subset are matched. With the anchor active the metrics carry
    `anchor_eos_ratio` = anchor_eos / (eos_weight * eos), the section-28 lambda-calibration audit ratio (0 when the
    denominator is 0); with no anchor the returned dict and total are exactly as before.

    Guided-EOS supervision (2026-12-28, D3): with guided_weight > 0 an
    unconditional pass (keep_text=keep_voice=False, the bos-only row
    serving combines -- verified against the serving recording loop)
    runs on the same teacher-forced history, sliced to the rows whose
    conditioned branch kept both text and voice (dropped rows define
    no serving guided logit), under body_rng restore so both branches
    share backbone draws and the training stream is untouched. BCE is
    added on out_eos(z_guided) with z_guided = z_null + guided_cfg *
    (z_cond - z_null) -- the exact logit serving thresholds -- and the
    detached unconditional-branch BCE is reported as `eos_null`.
    Gradients flow through both branches and the head. guided_weight=0
    (default) is bit-identical to the pre-D3 objective.

    C2 progress supervision (2026-12-29, SHOOTOUT_PREREG): with
    progress_weight > 0 (resp. ending_weight > 0) a linear head on z
    predicts the per-frame remaining-content fraction (sigmoid + masked
    MSE against batch["progress_remaining"]) resp. acoustic completion
    (BCE against batch["acoustic_done"]); batches carry per-frame masks
    ("progress_mask" / "ending_mask") from the alignment label builder.
    Only rows whose text was kept supervise (a dropped-text row defines
    no linguistic progress), and only masked-in frames count. Both
    weights 0 (default) attach nothing and are bit-identical to the
    pre-C2 objective. Heads are trainer-side diagnostics: they are not
    part of the checkpointed model state dict (acquire3 saves them under
    their own payload key) and carry no serving stop authority here."""
    from functools import partial
    if not math.isfinite(guided_weight) or guided_weight < 0:
        raise ValueError(f"guided_weight must be finite and >= 0, got {guided_weight}")
    if not math.isfinite(guided_cfg) or guided_cfg <= 0:
        raise ValueError(f"guided_cfg must be finite and > 0, got {guided_cfg}")
    if not math.isfinite(eos_weight) or eos_weight < 0:
        raise ValueError(f"eos_weight must be finite and >= 0, got {eos_weight}")
    if not math.isfinite(progress_weight) or progress_weight < 0:
        raise ValueError(f"progress_weight must be finite and >= 0, got {progress_weight}")
    if not math.isfinite(ending_weight) or ending_weight < 0:
        raise ValueError(f"ending_weight must be finite and >= 0, got {ending_weight}")
    if progress_weight > 0 or ending_weight > 0:
        if not isinstance(progress_heads, dict):
            raise ValueError("progress/ending weights > 0 require progress_heads dict of linear heads")
        if progress_weight > 0 and ("progress" not in progress_heads or "progress_remaining" not in batch or "progress_mask" not in batch):
            raise ValueError("progress_weight > 0 requires progress_heads['progress'] and batch progress_remaining/progress_mask")
        if ending_weight > 0 and ("ending" not in progress_heads or "acoustic_done" not in batch or "ending_mask" not in batch):
            raise ValueError("ending_weight > 0 requires progress_heads['ending'] and batch acoustic_done/ending_mask")

    fl = model.flow_lm
    normalized = (batch["latents"] - fl.emb_mean) / fl.emb_std
    B, T, _ = normalized.shape
    enc_rng = rng_snapshot(normalized.device)
    text_emb = enc(batch["pack"])
    if force_null:
        keep_text = keep_voice = torch.zeros(B, dtype=torch.bool)
    else:
        keep_text = torch.rand(B) >= text_dropout if text_dropout > 0 else torch.ones(B, dtype=torch.bool)
        if voice_dropout_rows is not None and (voice_dropout > 0 or bool((voice_dropout_rows > 0).any())):
            keep_voice = torch.rand(B) >= voice_dropout_rows.to(torch.float32).cpu()
        else:
            keep_voice = torch.rand(B) >= voice_dropout if voice_dropout > 0 else torch.ones(B, dtype=torch.bool)
    history = normalized
    if history_noise > 0 and model.training:
        history = normalized + history_noise * torch.randn_like(normalized) * batch["mask"].unsqueeze(-1)
    lens, voice, vframes = batch["pack"]["lengths"], batch["voice"], batch["voice_frames"]
    body_rng = rng_snapshot(normalized.device)                 # for the anchor teacher: same draws in the backbone too
    x, prefix = assemble(fl, history, text_emb, lens, voice, vframes, keep_text, keep_voice)
    z = _backbone_z(fl, x, prefix, T)
    mask = batch["mask"]
    eos_loss, eos_logits = _eos_loss(fl, z, mask)
    sel_z, target = z[mask].float(), normalized[mask].float()
    if fbm > 1:
        sel_z, target = sel_z.repeat(fbm, 1), target.repeat(fbm, 1)
    vec, metrics, _ = model.flow.loss(partial(fl.flow_net, sel_z), torch.randn_like(target), target)
    flow_loss = vec.mean()
    total = flow_loss
    if eos_weight > 0:                       # never attach 0.0 * eos_loss to the graph
        total = total + eos_weight * eos_loss
    guided_loss = None
    eos_null_value = None
    guided_rows = 0
    if guided_weight > 0:
        eligible = keep_text & keep_voice    # only fully conditioned rows define a serving guided logit
        guided_rows = int(eligible.sum())
        if guided_rows > 0:
            _gsnap = rng_snapshot(normalized.device)
            _idx_dev, _idx_cpu = eligible.to(normalized.device), eligible.cpu()
            _false = torch.zeros(guided_rows, dtype=torch.bool, device=keep_text.device)
            rng_restore(body_rng)            # the null pass shares the conditioned pass's backbone draws
            _nx, _nprefix = assemble(fl, history[_idx_dev], text_emb[_idx_dev], lens[_idx_cpu],
                                     voice[_idx_dev], vframes[_idx_cpu], _false, _false)
            _nz = _backbone_z(fl, _nx, _nprefix, T)
            rng_restore(_gsnap)
            guided_loss, _ = _eos_loss(fl, _nz + guided_cfg * (z[_idx_dev] - _nz), mask[_idx_dev])
            total = total + guided_weight * guided_loss
            with torch.no_grad():            # telemetry only: watch for null-branch drift (Neon review)
                eos_null_value = float(_eos_loss(fl, _nz, mask[_idx_dev])[0].detach())
    progress_loss = ending_loss = None
    progress_frames = ending_frames = 0
    if progress_weight > 0 or ending_weight > 0:
        keep_t = keep_text.to(mask.device)
        if progress_weight > 0:
            pm = batch["progress_mask"].to(mask.device) & mask & keep_t[:, None]
            progress_frames = int(pm.sum())
            if progress_frames > 0:   # index first (sel_z pattern): dtype-safe, masked NaNs never enter
                pred = torch.sigmoid(progress_heads["progress"](z[pm].float())).squeeze(-1)
                tgt = batch["progress_remaining"].to(device=z.device, dtype=torch.float32)[pm]
                progress_loss = ((pred - tgt) ** 2).mean()
                total = total + progress_weight * progress_loss
        if ending_weight > 0:
            em = batch["ending_mask"].to(mask.device) & mask & keep_t[:, None]
            ending_frames = int(em.sum())
            if ending_frames > 0:
                logits_e = progress_heads["ending"](z[em].float()).squeeze(-1)
                tgt_e = batch["acoustic_done"].to(device=z.device, dtype=torch.float32)[em]
                ending_loss = F.binary_cross_entropy_with_logits(logits_e, tgt_e)
                total = total + ending_weight * ending_loss
    dim = target.shape[-1]
    out = {"flow": float(flow_loss.detach()), "eos": float(eos_loss.detach()),
           **({"eos_guided": float(guided_loss.detach()), "eos_null": eos_null_value,
               "guided_rows": guided_rows} if guided_loss is not None else {}),
           **({"progress": float(progress_loss.detach()) if progress_loss is not None else None,
               "ending": float(ending_loss.detach()) if ending_loss is not None else None,
               "progress_frames": progress_frames, "ending_frames": ending_frames}
              if (progress_weight > 0 or ending_weight > 0) else {}),
           "flow_diag": float(metrics["flow_diag"].detach()) / dim,
           "flow_distill": float(metrics["flow_distill"].detach()) / dim if "flow_distill" in metrics else None,
           "dropped_text": int((~keep_text).sum()), "dropped_voice": int((~keep_voice).sum())}
    if anchor is not None and bool(anchor["rows"].any()):
        vel_weight = float(anchor.get("vel_weight", 0.0))       # r8: absent in pre-r8 anchor dicts, where it was off
        vel_null_prob = float(anchor.get("vel_null_prob", 0.0))
        if not math.isfinite(vel_weight) or vel_weight < 0:
            raise ValueError(f"anchor vel_weight must be finite and >= 0, got {vel_weight}")
        if not 0.0 <= vel_null_prob <= 1.0:
            raise ValueError(f"anchor vel_null_prob must be in [0, 1], got {vel_null_prob}")
        if vel_null_prob > 0 and vel_weight == 0:
            raise ValueError("anchor vel_null_prob needs vel_weight > 0 (it only adds an unconditional pass to the velocity anchor)")
        after = rng_snapshot(normalized.device)
        with torch.no_grad():
            rng_restore(enc_rng)                               # the frozen encoder sees the same dropout draws
            t_emb = anchor["enc"](batch["pack"])
            rng_restore(body_rng)                              # and the same draws in the backbone, if it has any
            tx, tprefix = assemble(anchor["model"].flow_lm, history, t_emb, lens, voice, vframes, keep_text, keep_voice)
            tz = _backbone_z(anchor["model"].flow_lm, tx, tprefix, T)
            t_logits = anchor["model"].flow_lm.out_eos(tz).squeeze(-1)
        vel_noise = vel_t = vel_null_noise = vel_null_t = vel_null_rows = None
        rows_cpu = anchor["rows"].detach().cpu()
        if vel_weight > 0:
            # Domain-separated local generator (Neon #8): one int64 seed is drawn from the restored stream and
            # rewound, then every velocity draw comes from a private Generator seeded by it. The student's
            # stream (CPU and CUDA: rng_snapshot always saves both) is bit-identical after the block, and the
            # velocity draws alias no segment of any later global-stream consumer (they come from the local
            # generator, not from re-reading the rewound segment). The seed advances every step because the
            # native draws between steps advance the stream the seed is drawn from.
            rng_restore(after)
            seed = int(torch.randint(0, 2**62, (1,), dtype=torch.int64).item()) ^ 0x5EED5EED
            gen = torch.Generator(device=normalized.device).manual_seed(seed & ((1 << 63) - 1))
            sel = mask & anchor["rows"].to(mask.device)[:, None]
            vel_noise = torch.randn(normalized[sel].shape, dtype=torch.float32, device=normalized.device, generator=gen)  # randn_like(x, generator=) equivalent; portable to torch builds without that kwarg
            vel_t = torch.rand((int(sel.sum()), 1), device=normalized.device, dtype=torch.float32, generator=gen)
            if vel_null_prob > 0:
                draw = torch.rand(rows_cpu.shape[0], device=normalized.device, generator=gen)
                vel_null_rows = rows_cpu & (draw.cpu() < vel_null_prob)
                nsel = mask & vel_null_rows.to(mask.device)[:, None]
                vel_null_noise = torch.randn(normalized[nsel].shape, dtype=torch.float32, device=normalized.device, generator=gen)
                vel_null_t = torch.rand((int(nsel.sum()), 1), device=normalized.device, dtype=torch.float32, generator=gen)
            rng_restore(after)
        else:
            rng_restore(after)                                 # as before r8: the teacher pass never shifts the stream
        a_z, a_eos = anchor_terms(z, tz, eos_logits, t_logits, mask, anchor["rows"].to(mask.device))
        if anchor.get("eos_weight", 0.0) > 0:                   # never attach 0.0 * a_eos to the graph (as for a_z below)
            total = total + anchor["eos_weight"] * a_eos
        if anchor.get("z_weight", 0.0) > 0:                     # never attach 0.0 * a_z to the graph (section-28 EOS-only mode)
            total = total + anchor["z_weight"] * a_z
        denom = eos_weight * float(eos_loss.detach()) + (guided_weight * float(guided_loss.detach())  # section 28: ratios to the total active EOS supervision (guided included, D3)
                                                            if guided_loss is not None else 0.0)
        out.update({"anchor_z": float(a_z.detach()), "anchor_eos": float(a_eos.detach()),
                    "anchor_eos_ratio": float(a_eos.detach()) / denom if denom > 0 else 0.0,
                    "anchor_eos_weighted_ratio": anchor.get("eos_weight", 0.0) * float(a_eos.detach()) / denom if denom > 0 else 0.0})
        if vel_weight > 0:
            a_vel, vel_rel = anchor_vel_term(model, anchor["model"], z, tz, normalized, mask,
                                             anchor["rows"].to(mask.device), noise=vel_noise, t=vel_t)
            total = total + vel_weight * a_vel
            fdenom = float(flow_loss.detach())                 # ratios of the velocity anchor to the native flow term
            v = float(a_vel.detach())
            out.update({"anchor_vel": v,
                        "anchor_vel_ratio": v / fdenom if fdenom > 0 else 0.0,
                        "anchor_vel_weighted_ratio": vel_weight * v / fdenom if fdenom > 0 else 0.0,
                        "anchor_vel_rel": float(vel_rel.detach()) if vel_rel is not None else None})
            if vel_null_prob > 0:
                # Sliced null pass (Neon #8): only the drawn rows go through assemble/backbone, so compute and
                # retained activations scale with n_null, not B. The contribution is scaled by the drawn
                # fraction n_null/n_anchor, so its expected weight is vel_null_prob * vel_weight times the
                # per-row term -- invariant to the replay row count (the unscaled form's expected factor was
                # 1-(1-p)^n_anchor, which silently rescales with batch_size/donor_share). Keys are emitted on
                # every vel_null_prob > 0 step, including 0-row draws.
                n_anchor = int(rows_cpu.sum())
                n_null = int(vel_null_rows.sum()) if vel_null_rows is not None else 0
                frac = n_null / n_anchor if n_anchor > 0 else 0.0
                if n_null > 0:
                    idx_dev, idx_cpu = vel_null_rows.to(mask.device), vel_null_rows
                    keep_text_sub = torch.zeros(n_null, dtype=torch.bool, device=keep_text.device)
                    keep_voice_sub = keep_voice[vel_null_rows.to(keep_voice.device)]
                    rng_restore(body_rng)                      # student/teacher null passes share backbone draws
                    kx, kprefix = assemble(fl, history[idx_dev], text_emb[idx_dev], lens[idx_cpu],
                                           voice[idx_dev], vframes[idx_cpu], keep_text_sub, keep_voice_sub)
                    kz = _backbone_z(fl, kx, kprefix, T)
                    with torch.no_grad():
                        rng_restore(body_rng)
                        ktx, ktprefix = assemble(anchor["model"].flow_lm, history[idx_dev], t_emb[idx_dev], lens[idx_cpu],
                                                 voice[idx_dev], vframes[idx_cpu], keep_text_sub, keep_voice_sub)
                        ktz = _backbone_z(anchor["model"].flow_lm, ktx, ktprefix, T)
                    rng_restore(after)                         # the student's stream is still untouched
                    a_vel_null, null_rel = anchor_vel_term(
                        model, anchor["model"], kz, ktz, normalized[idx_dev], mask[idx_dev],
                        torch.ones(n_null, dtype=torch.bool, device=mask.device),
                        noise=vel_null_noise, t=vel_null_t)
                    total = total + vel_weight * frac * a_vel_null
                    vn = float(a_vel_null.detach())
                    out.update({"anchor_vel_null": vn,
                                "anchor_vel_null_ratio": vn / fdenom if fdenom > 0 else 0.0,
                                "anchor_vel_null_weighted_ratio": vel_weight * frac * vn / fdenom if fdenom > 0 else 0.0,
                                "anchor_vel_null_rel": float(null_rel.detach()) if null_rel is not None else None,
                                "anchor_vel_null_rows": n_null, "anchor_vel_null_frac": frac})
                else:
                    out.update({"anchor_vel_null": None, "anchor_vel_null_ratio": 0.0,
                                "anchor_vel_null_weighted_ratio": 0.0, "anchor_vel_null_rel": None,
                                "anchor_vel_null_rows": 0, "anchor_vel_null_frac": 0.0})
    out["total"] = float(total.detach())
    return total, out


def anchor_terms(z, tz, eos_logits, t_logits, mask, rows):
    """Mean squared distance to the frozen parent on the valid audio frames of the selected rows: conditioning
    vector (per dimension, relative to the parent's mean square so the weight is scale-free) and EOS logit
    (every slot that carries an EOS target, i.e. the valid frames and the terminal slot). The two terms are
    independent: with z_weight = 0 (section 28 EOS-only anchoring) the EOS term above is unchanged by any z
    distance, and slots outside the selected rows or outside the shifted EOS mask contribute nothing."""
    m = (mask & rows[:, None]).unsqueeze(-1).float()
    n = m.sum().clamp_min(1)
    scale = (tz.float().square().mean(-1, keepdim=True) * m).sum() / n
    a_z = ((z.float() - tz.float()).square().mean(-1, keepdim=True) * m).sum() / n / scale.clamp_min(1e-8)
    shifted = torch.cat([mask[:, :1], mask[:, :-1]], dim=1)
    e = (shifted & rows[:, None]).float()
    a_eos = ((eos_logits.float() - t_logits.float()).square() * e).sum() / e.sum().clamp_min(1)
    return a_z, a_eos


def anchor_vel_term(model, t_model, z, tz, normalized, mask, rows, *, noise, t):
    """Mean squared instantaneous-velocity distance to the frozen parent on the valid frames of the selected
    rows, in the same units as `flow_diag_frames`: the student reads its own conditioning `z`, the teacher
    (under no_grad) reads `tz`, and both read the SAME interpolant x_t = t * x1 + (1 - t) * noise at the same t.
    Units are per-dimension MSE (mean over frames and latent dims): the native `flow_loss` is likewise
    per-dimension (the LSD objective sums `flow_diag` over the latent dim and divides by it under the fixed
    loss weight, as `native_loss3`'s own flow_diag reporting does), so `anchor_vel` and `flow` are directly
    comparable and a vel_weight is calibrated against the native flow term. `noise` is shaped like the
    selected x1 frames and `t` is (n_frames, 1). Returns (term, rel) where rel = term / mean(v_teacher^2)
    is a scale-free diagnostic, None when the teacher velocity is exactly zero or no frame is selected (an
    exact-zero denominator has no meaningful ratio; these terms are diagnostics, unlike the clamped scale
    in `anchor_terms`).

    Both flow_net calls are bracketed by an RNG snapshot/restore (student entry state restored before the
    teacher call and again after it): if a flow net ever gained a stochastic layer in train() mode, student
    and teacher would still see identical draws and the caller's stream would be untouched."""
    sel = mask & rows[:, None]
    if not bool(sel.any()):
        return z.new_zeros(()), None
    z_s, z_t, x1 = z[sel].float(), tz[sel].float(), normalized[sel].float()
    x_t = t * x1 + (1.0 - t) * noise
    state = rng_snapshot(z.device)
    v_s = model.flow_lm.flow_net(z_s, t, t, x_t)
    rng_restore(state)
    with torch.no_grad():
        v_t = t_model.flow_lm.flow_net(z_t, t, t, x_t)
    rng_restore(state)
    term = (v_s - v_t).square().mean()
    denom = float(v_t.square().mean().detach())
    return term, (term.detach() / denom if denom > 0 else None)


def flow_diag_frames(model, z_sel: torch.Tensor, target: torch.Tensor, noise: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """Instantaneous flow-matching error per frame (mean over latent dimensions), at given noise and time."""
    x_t = t * target + (1 - t) * noise
    pred = model.flow_lm.flow_net(z_sel, t, t, x_t)
    return (pred - (target - noise)).square().mean(-1)


def frame_selection(z_true: torch.Tensor, z_twin: torch.Tensor, mask: torch.Tensor, frac: float) -> torch.Tensor:
    """Bool (B, T): the valid frames kept for the margin. frac <= 0 keeps all valid frames; otherwise, per row, the
    ceil(frac * valid) frames where the two texts move the conditioning vector most."""
    if frac <= 0:
        return mask.clone()
    d = (z_true.detach().float() - z_twin.detach().float()).norm(dim=-1).masked_fill(~mask, -1.0)
    keep = torch.zeros_like(mask)
    for b in range(mask.shape[0]):
        n = int(mask[b].sum())
        if n:
            keep[b, d[b].topk(min(n, max(1, math.ceil(frac * n)))).indices] = True
    return keep & mask


def local_anchor(z: torch.Tensor, tz: torch.Tensor, sel: torch.Tensor) -> torch.Tensor:
    """Mean squared distance between the student's and a frozen teacher's conditioning vectors on the selected
    frames, per dimension, relative to the teacher's mean square there (scale-free, as `anchor_terms`)."""
    m = sel.unsqueeze(-1).float()
    n = m.sum().clamp_min(1)
    scale = (tz.float().square().mean(-1, keepdim=True) * m).sum() / n
    return ((z.float() - tz.float()).square().mean(-1, keepdim=True) * m).sum() / n / scale.clamp_min(1e-8)


def contrast_terms3(model, enc, batch: dict, twin_pack: dict, *, assemble, margin: float, voice_dropout: float = 0.0,
                    frame_frac: float = 0.0, history_noise: float = 0.0, detach_twin: bool = False,
                    keep: dict | None = None, terms: dict | None = None) -> tuple[torch.Tensor, dict]:
    """Hinge on (twin error - true error) per row, flow_diag only, everything random shared between the two texts.

    Revision 6 (audit ledger D12-16; both off by default, and then no extra random number is drawn and the pass is
    bit-identical to revision 5):
    `detach_twin`  the twin text's error enters the hinge as a constant. Before, the hinge could be met by RAISING
                   the error of the plain twin's text on the marked segment's audio — by any change to the plain
                   segment, damage included. Detached, the only way to meet it is to lower the true text's error.
    `keep`         {"model": frozen, "enc": frozen}: the stage-start model. The student's conditioning vectors under
                   the TWIN text are pulled to the teacher's under the same twin text, same inputs and same random
                   draws, on the frames the hinge uses: the plain twin keeps the function it had before the stage,
                   in the very contexts where the marked segment is learned. Both read the twin text under the NULL
                   language (independent review 2026-12-12): under the donor language the anchor would hold the new
                   language's own FiLM row at its untrained value on every segment. This is one more student pass.
                   The term is returned as a tensor in `terms["keep"]` (the caller weights it; the metrics stay
                   plain numbers, "twin_keep" is its value). `keep` without `terms` is an error.

    `history_noise` (revision 4, audit ledger NA-I03): the teacher-forced audio history of the contrast pass gets
    the same kind of noise as the main pass (inputs only, targets clean, training mode only), ONE draw shared by the
    true and the twin text, so that a donor arm trained with history noise does not see a clean history in the
    margin and a noised one in the main loss. With 0 no random number is drawn: the pass is bit-identical to
    revision 3. `twin_history_rms` reports the measured noise level on the valid frames.

    Units. The errors are multiplied by the flow objective's own weight of the flow_diag term (`model.flow.p_equal`,
    0.75 in the base recipe), so margin and weight mean what they mean in the main loss at the fixed loss weight
    (flow = p_equal * flow_diag on the steps without self-distillation). The revision-2 margin was computed on
    that weighted loss (times exp of the drifting log-variance, about 0.80-0.81 in all); the first revision-3
    version used the bare per-dimension error, i.e. a margin about 1.25 times looser in flow_diag units and a
    gradient 1.24-1.33 times larger than revision 2 at the same options (implementation audit 2026-12-10, D-10).
    `twin_gap_diag` reports the gap in bare flow_diag units."""
    fl = model.flow_lm
    normalized = (batch["latents"] - fl.emb_mean) / fl.emb_std
    B, Ta, _ = normalized.shape
    dev = normalized.device
    keep_text = torch.ones(B, dtype=torch.bool)
    keep_voice = torch.rand(B) >= voice_dropout if voice_dropout > 0 else torch.ones(B, dtype=torch.bool)
    c_history, c_rms = normalized, 0.0
    if history_noise > 0 and model.training:
        c_delta = history_noise * torch.randn_like(normalized) * batch["mask"].unsqueeze(-1)   # one draw for both texts
        c_history = normalized + c_delta
        # measured on what the backbone will really get (history minus clean history), valid frames only
        c_rms = float((c_history - normalized)[batch["mask"]].float().square().mean().sqrt()) if bool(batch["mask"].any()) else 0.0
    if keep is not None and terms is None:
        raise ValueError("keep needs terms: the anchor term is returned through it")
    twin_free = detach_twin                                    # revision 6: nothing differentiates through the twin branch of the hinge
    state = rng_snapshot(dev)
    true_emb = enc(batch["pack"])
    rng_restore(state)
    twin_emb = enc(twin_pack)
    if twin_free:
        twin_emb = twin_emb.detach()
    lens = batch["pack"]["lengths"]
    if not torch.equal(lens, twin_pack["lengths"]):
        raise ValueError("true and twin texts must have the same segment counts")

    def run(emb):
        with torch.set_grad_enabled(torch.is_grad_enabled() and not (twin_free and emb is twin_emb)):   # no graph for a detached twin
            x, prefix = assemble(fl, c_history, emb, lens, batch["voice"], batch["voice_frames"], keep_text, keep_voice)
            return _backbone_z(fl, x, prefix, Ta)

    body = rng_snapshot(dev)
    z_true = run(true_emb)
    rng_restore(body)                                          # same draws in the backbone for the twin, if it has any
    z_twin = run(twin_emb)
    mask = batch["mask"]
    sel = frame_selection(z_true, z_twin, mask, frame_frac)
    target = normalized[sel].float()
    noise = torch.randn_like(target)
    t = model.flow.sample_t(target)
    head = rng_snapshot(dev)
    e_true = flow_diag_frames(model, z_true[sel].float(), target, noise, t)
    rng_restore(head)
    if detach_twin:
        with torch.no_grad():
            e_twin = flow_diag_frames(model, z_twin[sel].float(), target, noise, t)
    else:
        e_twin = flow_diag_frames(model, z_twin[sel].float(), target, noise, t)
    keep_term = None
    if keep is not None:
        after = rng_snapshot(dev)
        null_pack = {**twin_pack, "lang_ids": torch.zeros_like(twin_pack["lang_ids"])}      # id 0 = the null language
        rng_restore(state)
        s_emb = enc(null_pack)                                 # the student's twin text under the null language
        rng_restore(body)
        z_keep = run(s_emb)
        with torch.no_grad():
            rng_restore(state)                                 # the frozen encoder takes the same dropout draws
            t_emb = keep["enc"](null_pack)
            rng_restore(body)
            tx, tprefix = assemble(keep["model"].flow_lm, c_history, t_emb, lens, batch["voice"], batch["voice_frames"], keep_text, keep_voice)
            tz = _backbone_z(keep["model"].flow_lm, tx, tprefix, Ta)
        rng_restore(after)
        keep_term = local_anchor(z_keep, tz, sel)
    scale = float(getattr(model.flow, "p_equal", 1.0))
    rows = torch.arange(B, device=dev)[:, None].expand_as(sel)[sel]
    count = sel.sum(1).clamp_min(1)
    gap = scale * torch.zeros(B, device=dev, dtype=e_true.dtype).index_add_(0, rows, e_twin - e_true) / count
    twin = F.relu(margin - gap).mean()
    out = {"twin_gap": float(gap.mean().detach()), "twin_gap_diag": float(gap.mean().detach()) / scale,
           "twin_scale": scale, "twin": float(twin.detach()),
           "twin_active": float((gap.detach() < margin).float().mean()),
           "twin_frames": float(sel.sum()) / max(float(mask.sum()), 1.0),
           "twin_dropped_voice": int((~keep_voice).sum()), "twin_history_rms": c_rms}
    if detach_twin or keep is not None:                        # revision-6 telemetry only when a revision-6 option is on
        scale_rows = torch.zeros(B, device=dev, dtype=e_true.dtype)
        out["twin_err_true"] = float((scale * scale_rows.index_add(0, rows, e_true.detach()) / count).mean())
        out["twin_err_twin"] = float((scale * scale_rows.index_add(0, rows, e_twin.detach()) / count).mean())
    if keep_term is not None:
        out["twin_keep"] = float(keep_term.detach())
        terms["keep"] = keep_term
    return twin, out


def retain_terms(model, enc, batch: dict, edit_pack: dict, teacher: dict, *, assemble, voice_dropout: float = 0.0,
                 frame_frac: float = 0.0, history_noise: float = 0.0) -> tuple[torch.Tensor, dict]:
    """Retention of a capability acquired BEFORE this stage, without its audio (revision 6).

    The rows are rows of the current stage whose text holds the PLAIN counterpart of an earlier acquired segment;
    `edit_pack` is the same text with that plain segment replaced by the acquired one (same segment count). The
    stage-start model (`teacher`, frozen, it holds the capability) and the student both read the EDITED text over
    the same audio history with the same random draws; the student's conditioning vectors are pulled to the
    teacher's on the frames where the TEACHER separates the edited text from the true one most (`frame_frac` of the
    valid frames per row; <= 0: all valid frames). What is kept is the function "this text makes these vectors",
    which is what generation uses; no audio of the earlier capability is needed.
    Limits: the audio history is that of the plain segment, not of the acquired one; and nothing here is positive
    supervision of the earlier capability, it only resists drift away from the stage-start function."""
    fl = model.flow_lm
    normalized = (batch["latents"] - fl.emb_mean) / fl.emb_std
    B, Ta, _ = normalized.shape
    dev = normalized.device
    keep_text = torch.ones(B, dtype=torch.bool)
    keep_voice = torch.rand(B) >= voice_dropout if voice_dropout > 0 else torch.ones(B, dtype=torch.bool)
    r_history = normalized                                     # (own names: the pinned mutation checks of the main pass locate its lines by text)
    if model.training and history_noise > 0:
        r_history = normalized + history_noise * torch.randn_like(normalized) * batch["mask"].unsqueeze(-1).to(normalized.dtype)
    lens = batch["pack"]["lengths"]
    if not torch.equal(lens, edit_pack["lengths"]):
        raise ValueError("true and edited texts must have the same segment counts")
    state = rng_snapshot(dev)
    s_emb = enc(edit_pack)
    body = rng_snapshot(dev)
    x, prefix = assemble(fl, r_history, s_emb, lens, batch["voice"], batch["voice_frames"], keep_text, keep_voice)
    z = _backbone_z(fl, x, prefix, Ta)
    after = rng_snapshot(dev)
    tfl = teacher["model"].flow_lm

    def t_run(pack):
        rng_restore(state)
        emb = teacher["enc"](pack)
        rng_restore(body)
        tx, tprefix = assemble(tfl, r_history, emb, lens, batch["voice"], batch["voice_frames"], keep_text, keep_voice)
        return _backbone_z(tfl, tx, tprefix, Ta)

    with torch.no_grad():
        tz_edit, tz_true = t_run(edit_pack), t_run(batch["pack"])
    rng_restore(after)
    sel = frame_selection(tz_edit, tz_true, batch["mask"], frame_frac)
    term = local_anchor(z, tz_edit, sel)
    moved = 0.0
    if bool(sel.any()):                                        # an empty selection (no valid frame) must not write NaN
        moved = float((tz_edit.float() - tz_true.float()).norm(dim=-1)[sel].mean() / tz_true.float().norm(dim=-1)[sel].mean().clamp_min(1e-8))
    return term, {"retain": float(term.detach()), "retain_frames": float(sel.sum()) / max(float(batch["mask"].sum()), 1.0),
                  "retain_teacher_separation": moved}


def group_of(name: str) -> str:
    """Parameter group of a `model.` / `cpe.` qualified name (same grouping as the gradient anatomy)."""
    if name.startswith("cpe."):
        return "upb_encoder"
    name = name.removeprefix("model.")
    if name.startswith("flow_lm.transformer.layers."):
        return "layer_%02d" % int(name.split(".")[3])
    for key in ("flow_lm.flow_net", "flow_lm.out_eos", "flow_lm.input_linear", "flow_lm.speaker_proj_weight",
                "flow_lm.out_norm", "flow."):
        if name.startswith(key):
            return key.split(".", 1)[1].rstrip(".") if key != "flow." else "flow_objective"
    return "other_backbone"


def grad_report(named: dict[str, torch.Tensor]) -> dict[str, float]:
    """Gradient L2 norm per parameter group, over the parameters that received a gradient."""
    sq: dict[str, float] = {}
    for name, p in named.items():
        if p.grad is not None:
            g = group_of(name)
            sq[g] = sq.get(g, 0.0) + float(p.grad.detach().float().square().sum())
    return {g: math.sqrt(v) for g, v in sorted(sq.items())}

===== FILE: reviews/20261229_night/stage0/controller_gen.py =====
#!/usr/bin/env python3
"""FORK (2026-12-29, reviews/20261229_night/stage0) of factorial_branch_gen.py:
adds the Track-A zero-training inference controller (brief section 4A): causal
decoded-audio activity (Mimi streaming decode, 2-frame chunks, hysteresis vs
running p90) with a silence hangover stop that does not wait for the native EOS
head. Env: UPB_CTRL=1 enables; UPB_CTRL_HANGOVER (frames, default 12),
UPB_CTRL_MIN_ACTIVE (default 8), UPB_CTRL_MIN_FRAMES (default 16). Disabled =
bit-identical to the factorial fork (no decode in the loop). Every item logs
{reason, completeness, stop_frame, silence_run, active_frames} to
diag_dir/ctrl_records.jsonl. Reasons: native_eos / controller_silence /
FAILED_BOUNDED (frame cap) / FAILED_NUMERICAL (non-finite latent or eos).
Storing the generating loop unchanged otherwise; the evaluator parity probe
still compares this loop with the serving bridge before anything is generated,
but note the probe row runs with the controller ON when enabled — a controller
stop during the probe changes frames vs the bridge and fails parity loudly
(desired: fail closed, never silently measure a different generator).

FORK (2026-12-28 night, reviews/20261229_night) of eos_factorial_gen.py:
identical recording loop plus per-branch records z_cond, z_null [frames, dim]
(float16) and eos_cond, eos_null (float32) in each diag npz, for the
cond/null/guided decomposition (FACTORIAL_D3_DESIGN.md). Branch logits are
computed in-loop with the same out_eos head; offline recompute from saved
float16 branch z must match them (guided path verified to 0.0026 on
tf_freecap captures). Everything else byte-identical to upstream fork base.

Instrumented generation for the stopping factorial: the pinned evaluator, unmodified, with a recording loop.

The evaluator file is loaded as it is (its contract, journal, prompt rules and parity check all run); only its
`generate` function is replaced by a copy of the same loop that also records, per generation:

  eos      per-frame EOS logit (the evaluator's own trace, unrounded)
  lat      generated latents, normalised space [frames, ldim]
  z        guided conditioning state before the flow head [frames, dim] (the vector the EOS head reads)
  attn     per frame and layer, attention of the newest position of the conditional row, mean over heads:
           mass on [bos, voice prefix, text, generated frames], centre of the text mass in [0, 1], and the
           mass on the last text segment          -> [frames, layers, 6]
  layout   lengths of bos / voice / text in the prefix

Noise interventions (`--noise-plan PLAN.json`, inference only). A seed listed in the plan is a CONDITION, not a
stream: its per-frame noise is composed from real streams (switch at a frame, replace a block, shift the sequence,
copy a block elsewhere), each stream being drawn exactly as the unmodified loop draws it. The model, the stop rule
and every other input are untouched. A condition with no operations must reproduce the real stream frame for
frame: that identity is the validity check of the composition and is read before anything else.

The evaluator's parity check compares this loop with the serving bridge on a probe row before anything is
generated, so a recording loop that changed the output cannot produce a result. Nothing here changes the stop
rule, the threshold or the noise draw.

usage: eos_factorial_gen.py EVALUATOR.py DIAG_DIR [evaluator options...]
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from functools import partial
from pathlib import Path

CAPTURE = {"on": None, "prompt": None}
import os as _os
CTRL = {"on": _os.environ.get("UPB_CTRL") == "1",
        "hangover": int(_os.environ.get("UPB_CTRL_HANGOVER", "12")),
        "min_active": int(_os.environ.get("UPB_CTRL_MIN_ACTIVE", "8")),
        "min_frames": int(_os.environ.get("UPB_CTRL_MIN_FRAMES", "16")),
        "eos_veto": float(_os.environ["UPB_CTRL_EOS_VETO"]) if _os.environ.get("UPB_CTRL_EOS_VETO") else None}
PLAN = {"conditions": {}, "baseline": {}, "content": {}, "tables": {}}


def resolve(value, w, c=None):
    """A frame bound of a plan: an integer, or an anchor with an offset ("w", "w-3", "c+2") (pure). `w` is the
    item's baseline stop frame, `c` its verified content-completion frame. Returns None when the bound needs an
    anchor the item does not have."""
    if isinstance(value, int):
        return value
    v = str(value).replace(" ", "")
    if v[:1] not in ("w", "c"):
        return int(v)
    anchor = w if v[0] == "w" else c
    if anchor is None:
        return None
    return int(anchor) + (int(v[1:]) if len(v) > 1 else 0)


def noise_scales(spec, w, c, n):
    """Per frame, the factor applied to the composed noise draw (1.0 = unchanged), or None when an anchored bound
    cannot be resolved. `spec["scale_ops"]` = [{"from": a, "to": b, "scale": s}, ...]; later ops override (pure)."""
    out = [1.0] * n
    for op in spec.get("scale_ops", ()):
        a, b = resolve(op["from"], w, c), resolve(op["to"], w, c)
        if a is None or b is None:
            return None
        for t in range(max(a, 0), min(b, n)):
            out[t] = float(op["scale"])
    return out


def noise_sources(spec, w, n):
    """Per frame, (stream, index in that stream) under a plan, or None when an anchored bound cannot be resolved.

    `spec` = {"base": seed, "ops": [{"from": a, "to": b, "source": seed, "offset": k}, ...]}: frame t in [a, b)
    takes the noise the stream `source` has at frame t + k; later ops override earlier ones; every other frame takes
    the base stream's own frame (pure)."""
    out = [(int(spec["base"]), t) for t in range(n)]
    for op in spec.get("ops", ()):
        a, b = resolve(op["from"], w), resolve(op["to"], w)
        if a is None or b is None:
            return None
        k = int(op.get("offset", 0))
        if op.get("offset_to") is not None:          # copy a block that starts at an anchored frame
            start = resolve(op["offset_to"], w)
            if start is None:
                return None
            k = start - a
        for t in range(max(a, 0), min(b, n)):
            if t + k < 0:
                return None
            out[t] = (int(op["source"]), t + k)
    return out


def region_masses(w, n_b, n_v, n_t):
    """Attention weights over key positions -> [bos, voice, text, generated, text centre, last text segment].
    `w` is a 1-D sequence of non-negative weights summing to about 1 (pure, list or tensor)."""
    w = [float(x) for x in w]
    a, b, c = n_b, n_b + n_v, n_b + n_v + n_t
    text = w[b:c]
    tm = sum(text)
    centre = (sum(i * x for i, x in enumerate(text)) / tm / max(n_t - 1, 1)) if tm > 0 else 0.0
    return [sum(w[:a]), sum(w[a:b]), tm, sum(w[c:]), centre, text[-1] if text else 0.0]


def install_attention_capture(att_mod):
    """Wrap the functional namespace the attention module uses: same result, plus the weights of the newest query
    of row 0 when a capture list is active."""
    import torch
    real = att_mod.F

    class Proxy:
        def __getattr__(self, name):
            return getattr(real, name)

        @staticmethod
        def scaled_dot_product_attention(q, k, v, attn_mask=None, **kw):
            cap = CAPTURE["on"]
            if cap is not None:
                with torch.no_grad():
                    s = (q[0, :, -1:].float() @ k[0].float().transpose(-1, -2)) / (q.shape[-1] ** 0.5)
                    if attn_mask is not None:
                        s = s.masked_fill(~attn_mask[0, :, -1:], float("-inf"))
                    cap.append(s.softmax(-1).mean(0)[0].cpu())
            return real.scaled_dot_product_attention(q, k, v, attn_mask, **kw)

    att_mod.F = Proxy()


def make_generate(diag_dir: Path, index: dict):
    def generate(flow_lm, cpe, ipa, voice_latents, *, language, mimi, cfg, temp, eos_threshold, eos_countdown,
                 max_frames, seed, n_steps=1):
        import numpy as np
        import torch
        import torch.nn.functional as Fn
        from pocket_tts.models import flow_lm as F
        from pocket_tts.modules.stateful_module import increment_steps, init_states

        decode = {"lsd": F.lsd_decode, "flow_matching": F.ot_decode, "drifting": F.drifting_decode,
                  "pointwise": F.pointwise_decode}[flow_lm.flow_type]
        dev, dtype = flow_lm.bos_emb.device, flow_lm.bos_emb.dtype
        torch.manual_seed(int(seed))
        if dev.type == "cuda":
            torch.cuda.manual_seed_all(int(seed))
        zs, attn = [], []
        zcs, zns, eos_cs, eos_ns = [], [], [], []  # branch-z fork records
        name = index.get((CAPTURE["prompt"], ipa))
        spec, sources, scales = PLAN["conditions"].get(str(int(seed))), None, None
        if spec is not None:
            w = (PLAN["baseline"].get(name) or {}).get(str(spec.get("anchor_stream", spec["base"])))
            c = (PLAN.get("content", {}).get(name) or {}).get(str(spec["base"]))
            sources = noise_sources(spec, w, max_frames)
            scales = noise_scales(spec, w, c, max_frames)
            if sources is None or scales is None:    # an anchored condition on an item without that anchor
                sources = [(int(spec["base"]), t) for t in range(max_frames)]
                scales = [1.0] * max_frames
                spec = {**spec, "unanchored": True}

            def table(stream):
                # the stream exactly as the unmodified loop draws it: one draw of one frame per step after seeding
                if stream not in PLAN["tables"]:
                    torch.manual_seed(int(stream))
                    if dev.type == "cuda":
                        torch.cuda.manual_seed_all(int(stream))
                    PLAN["tables"][stream] = [torch.randn(1, flow_lm.ldim, device=dev, dtype=torch.float32)
                                              for _ in range(max_frames + 64)]
                return PLAN["tables"][stream]
            for stream in {s for s, _ in sources}:
                table(stream)
        with torch.no_grad():
            emb, lens = cpe.encode_texts([ipa], languages=[language])
            n_seg = int(lens[0])
            t_emb = emb[0, :n_seg].to(dev, dtype)
            v_emb = Fn.linear(voice_latents[None].to(dev, flow_lm.speaker_proj_weight.dtype), flow_lm.speaker_proj_weight)[0]
            n_b, n_v = int(flow_lm.bos_before_voice[0].shape[0]), int(v_emb.shape[0])
            row_cond = torch.cat([flow_lm.bos_before_voice[0], v_emb, t_emb], dim=0)
            use_cfg = cfg != 1.0
            rows = [row_cond, flow_lm.bos_before_voice[0]] if use_cfg else [row_cond]
            width = max(r.shape[0] for r in rows)
            pads = [width - r.shape[0] for r in rows]
            R = len(rows)
            prefix = torch.zeros(R, width, row_cond.shape[-1], device=dev, dtype=dtype)
            for b, r in enumerate(rows):
                prefix[b, width - r.shape[0]:] = r
            state = init_states(flow_lm, R, width + max_frames + 2)
            pad_t = torch.tensor(pads, device=dev, dtype=torch.long)
            for s in state.values():
                if isinstance(s, dict) and "pad" in s:
                    s["pad"].copy_(pad_t)
            x_lat = flow_lm.bos_emb.view(1, 1, -1).expand(R, 1, -1)
            ctrl = {"reason": None, "stop": False, "silence_run": 0, "active_seen": 0,
                    "rms": [], "act_state": False}
            _ctrl_on = CTRL["on"] and max_frames > 60   # the 60-frame parity probe row is never controller-stopped
            if _ctrl_on:
                _ratio = int(round(mimi.encoder_frame_rate / mimi.frame_rate))
                ctrl["mstate"] = init_states(mimi, 1, (max_frames + 2) * _ratio)
                ctrl["chunk"] = []
            first, countdown, kept, ended, trace = True, -1, [], False, []
            for _ in range(max_frames):
                inp = flow_lm.input_linear(x_lat)
                if first:
                    inp = torch.cat([prefix, inp], dim=1)
                    first = False
                CAPTURE["on"] = []
                out = flow_lm.out_norm(flow_lm.transformer(inp, state))
                layers, CAPTURE["on"] = CAPTURE["on"], None
                if flow_lm.z_proj is not None:
                    out = flow_lm.z_proj(out)
                increment_steps(flow_lm, state, increment=inp.shape[1])
                z_all = out[:, -1].float()
                z = (z_all[1:2] + cfg * (z_all[0:1] - z_all[1:2])) if use_cfg else z_all[0:1]
                if sources is None:
                    noise = (temp ** 0.5) * torch.randn(1, flow_lm.ldim, device=dev, dtype=z.dtype)
                else:
                    st_, ix_ = sources[len(trace)]
                    noise = (temp ** 0.5) * scales[len(trace)] * PLAN["tables"][st_][ix_].to(z.dtype)
                latent = decode(partial(flow_lm.flow_net, z), noise, n_steps)
                eos_val = float(flow_lm.out_eos(z).squeeze().item())
                trace.append(eos_val)
                zs.append(z[0].detach().cpu())
                if use_cfg:
                    zcs.append(z_all[0].detach().cpu())
                    zns.append(z_all[1].detach().cpu())
                    eos_cs.append(float(flow_lm.out_eos(z_all[0:1]).squeeze().item()))
                    eos_ns.append(float(flow_lm.out_eos(z_all[1:2]).squeeze().item()))
                attn.append([region_masses(w.tolist(), n_b, n_v, n_seg) for w in layers])
                if eos_val > eos_threshold and countdown < 0:
                    countdown = int(eos_countdown)
                if countdown > 0:
                    countdown -= 1
                if countdown == 0:
                    ended = True
                    break
                if _ctrl_on:
                    import math as _math
                    if not (bool(torch.isfinite(latent).all()) and _math.isfinite(eos_val)):
                        ctrl["reason"] = "FAILED_NUMERICAL"
                        break
                    ctrl["chunk"].append(latent[0].detach())
                    if len(ctrl["chunk"]) >= 2:
                        _ch = torch.stack(ctrl["chunk"], dim=0).unsqueeze(0)  # [1,K,C] normalized
                        _raw = (_ch.float() * flow_lm.emb_std + flow_lm.emb_mean).to(dev, dtype)
                        _aud = mimi.decode_from_latent(_raw, ctrl["mstate"])
                        increment_steps(mimi, ctrl["mstate"], increment=_ratio * _raw.shape[1])
                        _pcm = _aud[0, 0].detach().float().cpu().numpy()
                        _spf = int(round(getattr(mimi, "sample_rate", 24000) / mimi.frame_rate)) or 1920
                        for _f in range(_raw.shape[1]):
                            _seg = _pcm[_f * _spf:(_f + 1) * _spf]
                            _rms = float(np.sqrt(np.mean(_seg ** 2))) if len(_seg) else 0.0
                            ctrl["rms"].append(_rms)
                            _arr = np.asarray(ctrl["rms"])
                            _med = float(np.median(_arr)) if len(_arr) else 0.0
                            # winsorized causal p90: transient loud bursts (clicks) must not
                            # inflate the activity threshold for the rest of the utterance
                            _p90 = float(np.percentile(np.minimum(_arr, 3.0 * _med) if _med > 0 else _arr, 90)) if len(_arr) else 0.0
                            if ctrl["act_state"] and _rms < 0.05 * _p90: ctrl["act_state"] = False
                            elif not ctrl["act_state"] and _rms > 0.12 * _p90: ctrl["act_state"] = True
                            if ctrl["act_state"]:
                                ctrl["active_seen"] += 1; ctrl["silence_run"] = 0
                            else:
                                ctrl["silence_run"] += 1
                        ctrl["chunk"] = []
                    _t = len(trace) - 1
                    if (ctrl["active_seen"] >= CTRL["min_active"] and _t >= CTRL["min_frames"]
                            and ctrl["silence_run"] >= CTRL["hangover"]
                            and not (CTRL["eos_veto"] is not None and eos_val <= CTRL["eos_veto"])):
                        # eos veto: a deeply negative native EOS logit is positive evidence the
                        # content is NOT complete (it10446-class genuine long pauses: eos -13);
                        # the silence stop must not override it. Replay-selected 2026-12-29.
                        ctrl["reason"] = "controller_silence"; ctrl["stop"] = True
                kept.append(latent[0].detach().cpu())
                x_lat = latent[:, None, :].to(dtype).expand(R, 1, -1).contiguous()
                if _ctrl_on and ctrl["stop"]:
                    ended = True
                    break
            if _ctrl_on and ctrl["reason"] is None:
                ctrl["reason"] = "native_eos" if ended else "FAILED_BOUNDED"
            if _ctrl_on and name is not None:
                _comp = {"native_eos": "native_eos_unverified", "controller_silence": "controller_silence_unverified",
                         "FAILED_BOUNDED": "failed_bounded", "FAILED_NUMERICAL": "failed_numerical"}[ctrl["reason"]]
                with (diag_dir / "ctrl_records.jsonl").open("a") as _f:
                    _f.write(json.dumps({"item": name, "seed": int(seed), "reason": ctrl["reason"],
                                         "completeness": _comp, "stop_frame": len(trace),
                                         "kept_frames": len(kept), "silence_run": ctrl["silence_run"],
                                         "active_frames": ctrl["active_seen"],
                                         "eos_at_stop": round(float(trace[-1]), 3) if trace else None}) + "\n")
            if kept:
                lat_norm = torch.stack(kept, dim=0)
                lat_raw = lat_norm * flow_lm.emb_std.detach().cpu() + flow_lm.emb_mean.detach().cpu()
                ratio = int(round(mimi.encoder_frame_rate / mimi.frame_rate))
                mstate = init_states(mimi, 1, (lat_raw.shape[0] + 2) * ratio)
                audio = mimi.decode_from_latent(lat_raw[None].to(dev, dtype), mstate)
                wav = audio[0, 0].detach().float().cpu().numpy().copy()
            else:
                lat_norm = torch.zeros(0, flow_lm.ldim)
                lat_raw = torch.zeros(0, flow_lm.ldim)
                wav = np.zeros(0, dtype=np.float32)
        if name is not None and max_frames > 60:      # the parity probe (60 frames) is not a design cell
            key = f"{name}__s{int(seed)}__cfg{cfg:g}__{'true' if language else 'null'}"
            widths = {len(a) for a in attn}
            np.savez_compressed(
                diag_dir / (key + ".npz"), eos=np.asarray(trace, dtype="float32"),
                lat=lat_norm.float().numpy().astype("float16"),
                z=torch.stack(zs).float().numpy().astype("float16"),
                z_cond=(torch.stack(zcs).float().numpy().astype("float16")
                        if zcs else np.zeros(0)),
                z_null=(torch.stack(zns).float().numpy().astype("float16")
                        if zns else np.zeros(0)),
                eos_cond=np.asarray(eos_cs, dtype="float32"),
                eos_null=np.asarray(eos_ns, dtype="float32"),
                attn=(np.asarray(attn, dtype="float16") if len(widths) == 1 and 0 not in widths else np.zeros(0)),
                layout=np.asarray([n_b, n_v, n_seg], dtype="int32"), ended=np.asarray(ended),
                unanchored=np.asarray(bool(spec and spec.get("unanchored"))))
        return {"latents_raw": lat_raw, "waveform": wav, "frames": int(lat_raw.shape[0]), "hit_max_frames": not ended,
                "segment_length": n_seg, "eos_trace": [round(x, 3) for x in trace]}
    return generate


def main() -> int:
    evaluator, diag_dir = Path(sys.argv[1]).resolve(), Path(sys.argv[2])
    argv = sys.argv[3:]
    diag_dir.mkdir(parents=True, exist_ok=True)

    def opt(name, default=None):
        return argv[argv.index(name) + 1] if name in argv else default

    if "--noise-plan" in argv:                       # consumed here, not passed to the evaluator
        i = argv.index("--noise-plan")
        plan = json.loads(Path(argv[i + 1]).read_text())
        PLAN["conditions"], PLAN["baseline"] = plan["conditions"], plan.get("baseline", {})
        PLAN["content"] = plan.get("content", {})
        del argv[i:i + 2]
    manifest = Path(opt("--manifest"))
    index = {}
    for line in manifest.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            index[(str(Path(r["prompt_audio"]).resolve()), r["ipa"])] = r["filename"]
    # the evaluator's own import roots, set the same way it sets them, so the modules it imports are the ones patched
    spec = importlib.util.spec_from_file_location("eval_upb_native", evaluator)
    ev = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ev)
    sys.path.insert(0, str(evaluator.parent))
    sys.path.insert(0, str(opt("--cpe-root", ev.DEFAULT_CPE_ROOT)))
    sys.path.insert(0, str(opt("--phoneme-root")))
    sys.path.insert(0, str(opt("--pocket-root")))
    from hybrid.tts.phonemes import batch as serving
    import pocket_tts.modules.attention as att_mod

    install_attention_capture(att_mod)
    original = serving.PhonemeBatchTTS.voice_latents

    seen_prompts = set()

    def voice_latents(self, path, *a, **k):
        CAPTURE["prompt"] = str(Path(path).resolve())
        lat = original(self, path, *a, **k)
        if CAPTURE["prompt"] not in seen_prompts:       # what Mimi returned for this prompt, once per file
            seen_prompts.add(CAPTURE["prompt"])
            n = lat.float().norm(dim=-1)
            with (diag_dir / "prompt_latents.jsonl").open("a") as f:
                f.write(json.dumps({"prompt": CAPTURE["prompt"], "frames": int(lat.shape[0]), "dim": int(lat.shape[-1]),
                                    "norm_mean": round(float(n.mean()), 4), "norm_min": round(float(n.min()), 4),
                                    "norm_max": round(float(n.max()), 4),
                                    "mean_abs": round(float(lat.float().abs().mean()), 5)}) + "\n")
        return lat

    serving.PhonemeBatchTTS.voice_latents = voice_latents
    ev.generate = make_generate(diag_dir, index)
    (diag_dir / "instrument.json").write_text(json.dumps({
        "evaluator": str(evaluator), "evaluator_sha256": hashlib.sha256(evaluator.read_bytes()).hexdigest(),
        "wrapper_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "attn_columns": ["bos", "voice", "text", "generated", "text_centre", "last_text_segment"],
        "controller": CTRL}, indent=1) + "\n")
    sys.argv = [str(evaluator)] + argv
    return int(ev.main() or 0)


if __name__ == "__main__":
    raise SystemExit(main())

===== FILE: reviews/20261229_night/stage0/c2_auc.py =====
#!/usr/bin/env python3
"""C2 kill-(i) diagnostic: free-running progress-head accuracy vs clock baseline.

Per battery item: z_cond trajectory (capture diag npz) -> head remaining
fraction; CTC forced alignment of the generated wav -> ground-truth
frame-start remaining fraction (upbn.progress_labels). Clock baseline uses
the panel reference duration only. Reports MAE (head vs clock) and AUC for
content-complete detection (CTC remaining <= 0.05) with item bootstrap CIs.

usage (worker): c2_auc.py CAP_OUT_DIR A1_CKPT MANIFEST OUT.json
"""
import glob, importlib.util, json, random, statistics, sys
from pathlib import Path

sys.path.insert(0, "/home/gabriele/upb-runtime/stit/current/src")
sys.path.insert(0, "/home/gabriele/upb")
import numpy as np, soundfile as sf, torch
from scipy.signal import resample_poly
from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2ForCTC
from stit.ctc_tail import map_phones, viterbi_states
from stit.phonetics import segment
from upbn import progress_labels as pl

torch.set_grad_enabled(False); torch.set_num_threads(4)
cap_dir, ckpt_path, man_path, out_path = sys.argv[1:5]
ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
heads = ck["progress_heads"]
lin_p = torch.nn.Linear(len(heads["progress"]["weight"][0]), 1)
lin_p.weight.data = heads["progress"]["weight"]; lin_p.bias.data = heads["progress"]["bias"]
lin_e = torch.nn.Linear(len(heads["ending"]["weight"][0]), 1)
lin_e.weight.data = heads["ending"]["weight"]; lin_e.bias.data = heads["ending"]["bias"]

home = Path.home()
ctc = next(Path(d) for d in sorted(glob.glob(str(home / "upb-remote-evacuation-20261129/upb-remote/hf_models/hub/models--facebook--wav2vec2-xlsr-53-espeak-cv-ft/snapshots/*"))))
vocab = json.loads((ctc / "vocab.json").read_text(encoding="utf-8"))
blank = int(vocab.get("<pad>", 0))
fx = Wav2Vec2FeatureExtractor.from_pretrained(ctc)
xmodel = Wav2Vec2ForCTC.from_pretrained(ctc).eval()
man = {json.loads(l)["filename"]: json.loads(l) for l in open(man_path) if l.strip()}

def auc(scores, labels):
    pos = [s for s, y in zip(scores, labels) if y]; neg = [s for s, y in zip(scores, labels) if not y]
    if not pos or not neg: return None
    wins = 0.0
    for p in pos:
        for n in neg:
            wins += 1.0 if p > n else 0.5 if p == n else 0.0
    return wins / (len(pos) * len(neg))

rows = []
for npz_path in sorted(glob.glob(f"{cap_dir}/diag/*.npz")):
    d = np.load(npz_path)
    if "z_cond" not in d: continue
    fn = Path(npz_path).stem.rsplit("__s", 1)[0]
    item = man.get(fn)
    if item is None: continue
    zc = torch.from_numpy(d["z_cond"].astype(np.float32))
    head_rem = torch.sigmoid(lin_p(zc)).squeeze(-1).numpy()
    end_logit = lin_e(zc).squeeze(-1).numpy()
    wavs = glob.glob(f"{cap_dir}/ev/wav/*{fn}*__s11.wav")
    if not wavs: continue
    x, sr = sf.read(wavs[0], dtype="float32", always_2d=True); x = x.mean(1)
    y = x if sr == 16000 else resample_poly(x, 16000, sr).astype("float32")
    words = [segment(w) for w in (item.get("ipa") or "").split()]
    phones = [p for w in words for p in w]
    mp = map_phones(phones, vocab)
    if mp["unmapped"] or not phones: continue
    logits = xmodel(fx(y, sampling_rate=16000, return_tensors="pt").input_values).logits[0]
    lp = torch.log_softmax(logits.float(), dim=-1).numpy()
    st_tok = viterbi_states(lp, mp["ids"], blank)
    if st_tok is None: continue
    st_phone = [mp["owner"][s] if s >= 0 else -1 for s in st_tok]
    try:
        gt = pl.remaining_fraction(st_phone, len(phones))
    except ValueError:
        continue
    T = min(len(gt), len(head_rem))
    t_ref = max(1, int(round(float(item.get("duration") or 0) * 12.5)))
    clock_rem = np.clip(1.0 - np.arange(T) / t_ref, 0.0, 1.0)
    gt_t, hr_t, cr_t, el_t = gt[:T], head_rem[:T], clock_rem, end_logit[:T]
    done = (gt_t <= 0.05).astype(int)
    rows.append({"item": fn, "T": T,
                 "mae_head": float(np.mean(np.abs(hr_t - gt_t))),
                 "mae_clock": float(np.mean(np.abs(cr_t - gt_t))),
                 "auc_head": auc(list(1 - hr_t), list(done)),
                 "auc_clock": auc(list(1 - cr_t), list(done)),
                 "auc_ending": auc(list(torch.sigmoid(torch.from_numpy(el_t)).numpy()), list(done))})

def med(key):
    v = [r[key] for r in rows if r[key] is not None]
    return round(statistics.median(v), 4) if v else None

rng = random.Random(7)
def boot_ci(key_a, key_b):
    pairs = [(r[key_a], r[key_b]) for r in rows if r[key_a] is not None and r[key_b] is not None]
    if len(pairs) < 5: return None
    diffs = []
    for _ in range(2000):
        s = [pairs[rng.randrange(len(pairs))] for _ in range(len(pairs))]
        diffs.append(statistics.mean(a - b for a, b in s))
    diffs.sort()
    return [round(diffs[int(0.025 * len(diffs))], 4), round(diffs[int(0.975 * len(diffs))], 4)]

summary = {"n_items": len(rows), "median_mae_head": med("mae_head"), "median_mae_clock": med("mae_clock"),
           "median_auc_head": med("auc_head"), "median_auc_clock": med("auc_clock"), "median_auc_ending": med("auc_ending"),
           "mae_diff_head_minus_clock_ci95": boot_ci("mae_head", "mae_clock"),
           "auc_diff_head_minus_clock_ci95": boot_ci("auc_head", "auc_clock")}
json.dump({"summary": summary, "rows": rows}, open(out_path, "w"), indent=1)
print(json.dumps(summary, indent=1))

===== FILE: reviews/20261229_night/stage0/build_c2_pool.py =====
#!/usr/bin/env python3
"""C2 shootout pool builder (worker-side): D1-clean labeled donor+replay pools.

Per row (fail-closed; rejects counted in the receipt, never repaired):
  1. read wav -> mono -> convert_audio 24 kHz (trainer-identical path;
     UPB_TRIM_SILENCE unset, as in the pilot entries, so no edge trim).
  2. STIT speech_bounds measure: if trailing silence > 0.25 s, write a wav
     trimmed to speech_end + 0.1 s (D1-clean) and use it; else keep original.
  3. Mimi-encode the exact wav the trainer will encode -> n_lat frames.
  4. XLSR CTC forced alignment (STIT map_phones + viterbi_states, full
     target) -> frame-start remaining fractions via upbn.progress_labels.
     Unmapped phones / infeasible / incomplete alignments reject the row.
  5. acoustic_done[t] = 1 iff t >= ceil(speech_end_s / 0.08) (frame-start).
  6. Label arrays fitted to exactly n_lat frames; length mismatch > 1 vs
     the builder's own frame count rejects the row (collate re-checks +-1).

usage (worker, via cpu.sh):
  build_c2_pool.py --donor IN.jsonl --replay IN.jsonl --out-dir DIR
                   [--n-donor N] [--n-replay M] [--seed 23] [--model-dir D] [--pocket-root R]
Writes DIR/donor_labeled.jsonl, DIR/replay_labeled.jsonl, DIR/pool_receipt.json.
"""
import argparse, glob, hashlib, importlib.util, json, sys, time
from collections import Counter
from pathlib import Path

sys.path.insert(0, "/home/gabriele/upb-runtime/stit/current/src")
sys.path.insert(0, "/home/gabriele/upb")
import numpy as np, soundfile as sf, torch
from scipy.signal import resample_poly
from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2ForCTC
from stit.ctc_tail import map_phones, viterbi_states
from stit.phonetics import segment
from upbn import progress_labels as pl
from upbn import train as T
sys.path.insert(0, "/home/gabriele/upb-remote-evacuation-20261129/upb-pocket-tts")  # make_model's pocket root (default below)
from pocket_tts.data.audio_utils import convert_audio

torch.set_grad_enabled(False); torch.set_num_threads(4)
ap = argparse.ArgumentParser()
ap.add_argument("--donor", required=True); ap.add_argument("--replay", required=True)
ap.add_argument("--out-dir", required=True)
ap.add_argument("--n-donor", type=int, default=0); ap.add_argument("--n-replay", type=int, default=0)
ap.add_argument("--seed", type=int, default=23)
ap.add_argument("--model-dir", default="/home/gabriele/fable-upb-staging/regression/upb_native/english24l")
ap.add_argument("--pocket-root", default="/home/gabriele/upb-remote-evacuation-20261129/upb-pocket-tts")
a = ap.parse_args()

out = Path(a.out_dir); (out / "wav").mkdir(parents=True, exist_ok=True)
spec = importlib.util.spec_from_file_location("stit_sb_pool", "/home/gabriele/upb-runtime/stit/current/src/stit/speech_bounds.py")
sb = importlib.util.module_from_spec(spec); spec.loader.exec_module(sb)

home = Path.home()
ctc = next(Path(d) for d in sorted(glob.glob(str(home / "upb-remote-evacuation-20261129/upb-remote/hf_models/hub/models--facebook--wav2vec2-xlsr-53-espeak-cv-ft/snapshots/*"))))
vocab = json.loads((ctc / "vocab.json").read_text(encoding="utf-8"))
blank = int(vocab.get("<pad>", 0))
fx = Wav2Vec2FeatureExtractor.from_pretrained(ctc)
xmodel = Wav2Vec2ForCTC.from_pretrained(ctc).eval()
_, mimi = T.make_model(a.model_dir, a.pocket_root, 1, torch.device("cpu"))

def slug(r, i):
    base = str(r.get("filename") or f"row{i}")
    return "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in base)

def fit_len(arr, n):
    arr = list(arr)
    if len(arr) > n: arr = arr[:n]
    while len(arr) < n: arr.append(arr[-1] if arr else 0.0)
    return arr

def process(rows, tag, stats):
    kept = []
    for i, r in enumerate(rows):
        fn = r.get("filename") or f"{tag}{i}"
        try:
            x, sr = sf.read(str(r["audio"]), dtype="float32", always_2d=True)
            wav = convert_audio(torch.from_numpy(x.T.copy()).mean(0, keepdim=True), sr, 24000, 1).clamp(-1, 1)[0].numpy()
            m = sb.measure(wav, 24000)
            if not m.get("speech_found"):
                stats["reject_no_speech"] += 1; continue
            end_s = float(m["speech_end_s_est"]); dur_s = len(wav) / 24000.0
            audio_path = str(r["audio"])
            if dur_s - end_s > 0.25:
                cut = int(min(len(wav), (end_s + 0.1) * 24000))
                audio_path = str(out / "wav" / (slug(r, i) + ".wav"))
                sf.write(audio_path, wav[:cut], 24000, subtype="FLOAT")
                wav = wav[:cut]; dur_s = len(wav) / 24000.0
                stats["trimmed_tail"] += 1
            lat = mimi.encode_to_latent(torch.from_numpy(wav)[None, None].float()).float().cpu()[0]
            n_lat = int(lat.shape[0])
            # labels from the exact wav above (24 kHz by construction), resampled to 16 kHz for CTC
            y = resample_poly(wav, 16000, 24000).astype("float32")
            words = [segment(w) for w in (r.get("ipa") or "").split()]
            phones = [p for w in words for p in w]
            phone_word = [j for j, w in enumerate(words) for _ in w]
            if not phones:
                stats["reject_empty"] += 1; continue
            mp = map_phones(phones, vocab)
            if mp["unmapped"]:
                stats["reject_unmapped"] += 1; continue
            logits = xmodel(fx(y, sampling_rate=16000, return_tensors="pt").input_values).logits[0]
            lp = torch.log_softmax(logits.float(), dim=-1).numpy()
            st_tok = viterbi_states(lp, mp["ids"], blank)
            if st_tok is None:
                stats["reject_viterbi"] += 1; continue
            st_phone = [mp["owner"][s] if s >= 0 else -1 for s in st_tok]
            try:
                rem = pl.remaining_fraction(st_phone, len(phones))
            except ValueError:
                stats["reject_labels"] += 1; continue
            if abs(len(rem) - n_lat) > 1:
                stats["reject_len_mismatch"] += 1; continue
            t0 = int(np.ceil(end_s / 0.08))
            done = [1.0 if t >= t0 else 0.0 for t in range(n_lat)]
            stats["kept"] += 1
            stats["done_positive_frames"] += int(sum(done))
            stats["done_rows_with_positive"] += int(sum(done) > 0)
            kept.append({**r, "audio": audio_path,
                         "progress_remaining": [round(float(v), 4) for v in fit_len(rem, n_lat)],
                         "acoustic_done": done})
        except Exception as e:
            stats[f"reject_error:{type(e).__name__}"] += 1
    return kept

rng = np.random.default_rng(a.seed)
def subset(path, n):
    rows = [json.loads(l) for l in open(path) if l.strip()]
    if n and n < len(rows):
        idx = sorted(rng.choice(len(rows), size=n, replace=False).tolist())
        rows = [rows[i] for i in idx]
    return rows

t0 = time.time()
stats = Counter()
donor = process(subset(a.donor, a.n_donor), "donor", stats)
replay = process(subset(a.replay, a.n_replay), "replay", stats)
for name, kept in (("donor_labeled.jsonl", donor), ("replay_labeled.jsonl", replay)):
    with open(out / name, "w") as f:
        for r in kept: f.write(json.dumps(r, ensure_ascii=False) + "\n")
receipt = {"stats": dict(stats), "donor_kept": len(donor), "replay_kept": len(replay),
           "elapsed_s": round(time.time() - t0, 1),
           "stit_speech_bounds_sha256": hashlib.sha256(Path("/home/gabriele/upb-runtime/stit/current/src/stit/speech_bounds.py").read_bytes()).hexdigest(),
           "progress_labels_sha256": hashlib.sha256(Path("/home/gabriele/upb/upbn/progress_labels.py").read_bytes()).hexdigest()}
(out / "pool_receipt.json").write_text(json.dumps(receipt, indent=1))
print(json.dumps(receipt, indent=1))

===== END OF INPUT =====
