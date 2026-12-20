# Pocket Duplex → UPB transfer verification (2026-12-20, waves 69–78)

> **Preliminary duplex results are hypotheses until verified on UPB artifacts.**
> Every Pocket Duplex (PD) number below is taken from its checked-in receipt
> as written; none was recomputed here. A PD-local measurement, even when its
> receipt is internally consistent, does not become UPB evidence until the
> corresponding UPB code path, panel or worker receipt has been measured.

Scope: `~/source/personal/pocket-duplex/research/UPB_TRANSFER.md` items added
or updated 2026-12-19/20 — T69-1, T70-1, T71-1, T72-1, T73-1, T74-1, T75-1,
T76-1, T77-1, T78-1 (PD commits `0cf0d24`…`932bcbb`, 2026-12-20), plus the
adjacent still-live T62-1 (waves 62/65, 2026-12-19) and the T56-2 wave-67/68
update. Evidence files read in full: `experiments/results-wave{69-detector,
70-scale,71-tone,72-graceful-codec,73-policy-ratio,74-bridge-pool,
75-policy-calib,76-shard2,77-prototype-ratio,78-lag-ratio,65-multilingual2}.md`
under `~/source/personal/pocket-duplex`, head of `results-wave62-multilingual-policy.md`.
UPB side checked at HEAD `694100fe` (2026-12-20) by grep/read of `upbn/`,
`inference/`, `scripts/`, `docs/`, `FINDINGS.md`, `STATE.md`. Prior checks:
`reviews/20261217_duplex/REPORT.md`, `reviews/20261217_duplex2/REPORT.md`
(no adopted claims; C3 stops OPEN — re-confirmed below).

Verdict taxonomy (tasking): **CONFIRMED-TRANSFERABLE** (PD receipt supports
the claim *and* a UPB surface exists on which it is already applicable or
already practiced) / **CONFLICTING-WITH-UPB-EVIDENCE** (UPB measurements, or
PD's own later correction, contradict the claim as stated) /
**UNVERIFIABLE** (decidable only on worker/GPU artifacts or unreadable
caches, none accessed) / **HYPOTHESIS-ONLY** (PD-local measurement with no
UPB counterpart surface; transfer is a conjecture, not a finding).

## Bottom line

No wave 69–78 item is adopted as UPB evidence. UPB is a multilingual TTS
phonetic backbone (`inference/upb_tts.py`: whole-prompt voice encode +
flow-matching utterance synthesis; `upbn/encoder.py`, `upbn/schema_v3.py`):
it has no barge detector, echo canceller, duplex policy, live loop, yield
actuator, or recognizer-training pipeline — grep for `barge|NLMS|duplex`
in `upbn/ inference/ scripts/ docs/` returns only the mynah-s2s boundary
pointer (`docs/ECOSYSTEM.md:13`, `docs/boundaries.md:9`, duplex belongs to
mynah-s2s). Six of the ten items therefore have no UPB surface to transfer
*to*; one (T77-1) is withdrawn by its own successor (T78-1); T70-1's
log-linear extrapolation is withdrawn by T76-1 in the same PD series. The
one transferable item is methodological and already UPB practice (T71-1
alignment-validity gate). **C3 stands OPEN and untouched**: `FINDINGS.md:236` still records
crude measures only, "NOT informative for stops"; `docs/DONOR_ATLAS.md:115,153`
still lists VOT/aspiration as NO INSTRUMENT / NOT MEASURED. No wave 69–78
receipt bears on burst/VOT codec separability.

## Per item

### T69-1 — played-aligned ratio barge detector (5.8× fewer false events)

**HYPOTHESIS-ONLY.** The receipt (`results-wave69-detector.md`) is
internally consistent: trailing-median-3 `mic_dB − played_dB`, jump ≥12 dB
vs trailing-min, train-selected threshold, test false/tick 0.0165 vs 0.0958
(5.8×), 54/60 detected vs 57/60, median latency 2 vs 1 tick, plus a stack
probe (4 vs 10 fires, snapshot/restore verified). But UPB has no detector,
no played reference signal and no streaming loop to apply it to: serving is
offline utterance synthesis (`inference/upb_tts.py` `voice()`/`synthesize()`),
and duplex runtime is explicitly mynah-s2s territory
(`docs/ECOSYSTEM.md:13`, `docs/boundaries.md:9`). The syllabic-rise
false-trigger mechanism is plausible for a future UPB *streaming* user-encode
only as an untested conjecture; as a UPB claim today it is inapplicable, not
confirmed. The cached panel (`/tmp/w66_episodes.pkl`) was not re-run (see
§Not verified).

### T70-1 — recognizer PER log-linear in utterances; alignment is the bottleneck

**CONFLICTING-WITH-UPB-EVIDENCE** as a scaling law; bottleneck sub-claim
**HYPOTHESIS-ONLY**. Receipt (`results-wave70-scale.md`): EN PhonGRU64 PER
.561@500 → .380@4771, "roughly log-linear with no saturation", encode 714 s
vs teacher alignment 1733 s for 2636 utts. Two problems for transfer.
First, PD itself withdraws the extrapolation two waves later: T76-1 measures
.368@7407 (−.012 for the last 1.55×) and states saturation at ~5–7k
contradicts the wave-70 projection — a claim and its reversal cannot both
transfer. Second, UPB's own dose evidence warns against reading any
single-regime curve as a law: French acquisition saturates at 500 steps and
*degrades* by 4k under plain exposure (`docs/SUPERVISED_TRACK.md:1181-1182`,
RAW 0.100/0.106/0.188 at 500/2k/4k, paired Δ>0) — different axis (steps on
repeated donor rows vs unique recognizer utterances), which is exactly why
UPB comparisons are steps-matched (`docs/SUPERVISED_TRACK.md:699,1226`).
The alignment-bottleneck observation has no UPB counterpart pipeline:
UPB forced alignment exists only as per-item evaluator span tools
(`scripts/audit_stop_voicing_endpoint.py:74`), not as recognizer training
supervision at shard scale, so "batch alignment pays first" is unmeasured
for UPB.

### T71-1 — weak tonal alignments collapse even an F0 sanity probe

**CONFIRMED-TRANSFERABLE (method discipline only; already UPB practice).**
Receipt (`results-wave71-tone.md`) is an explicit instrument-failure null:
proportional-split and top-K-nucleus alignments both collapse Mimi-32 and
F0-only probes to majority (.340–.347 vs majority .346–.353), F0 medians
flat by tone, verdict "Tone exposure … is **unmeasured**, not absent", with
the smallest credible fix being an alignment-validity gate (F0 contour
features ≫ majority) *before* any latent probe. That discipline is exactly
UPB's standing posture for tone: tone is a schema lane with explicit
KNOWN/UNKNOWN semantics (`upbn/schema_v3.py:45,166`), the only tone
instrument is an F0-contour classifier gated on Yo H/L (AUC .767 group-level,
`docs/DONOR_ATLAS.md:111`; STIT late-vowel F0 AUC .78/.76 held-out,
`docs/STIT_CAPABILITY_MATRIX.md:34`), and tone donors are sequenced *after*
that instrument passes (`docs/DONOR_ATLAS.md:225`). So the transferable
content — pooled-median F0 is not a tone diagnostic; validity-gate the
alignment first — is confirmed as sound method and already implemented.
No PD tone-representation result transfers: the receipt measures none.

### T72-1 — boundary-anchored yield; linear probes under-read codec content

**HYPOTHESIS-ONLY** (both sub-claims). Receipt
(`results-wave72-graceful-codec.md`): tilt fade at next phone boundary vs at
dip anchor — tail slope −1.25 vs +0.16, full-ref PER .332 vs .417, +50 ms
mean delay, hard cut at boundary still clicks (.065); and Linear(32→170) on
Mimi-32 alone PER .549 vs PhonGRU64 (dsp+lat) .426. (a) UPB has no yield
actuation, fade, or audio-splicing surface: grep for yield/tilt/fade
actuation in `upbn/ inference/ scripts/` finds only the queue lane-yield
flag (`scripts/eval_upb_native.py:90-93`); UPB stopping is generation-time
EOS, not waveform actuation. (b) The linear-probe gap is confounded as
stated — the .549 arm differs from the .426 referent in *features*
(latents-only vs dsp+lat) as well as head class, so it does not isolate
"linearity" as the cause; and UPB does not gate codec choice on a linear
probe at all (codec validity is dual-tier real+round-trip per contrast,
`docs/SUPERVISED_TRACK.md:1244`; stops remain OPEN, `FINDINGS.md:236`).
"Do not gate codec choice on linear probes alone" is reasonable generic
caution, but on UPB artifacts it is untested and currently action-free.

### T73-1 — better detector, worse learned policy (false yield .05→.20)

**HYPOTHESIS-ONLY.** Receipt (`results-wave73-policy-ratio.md`) confirms
the PD-local phenomenon cleanly: RULE FSM improves with ratio events
(E3 pauses 4.80→2.20), but the retrained LEARNED policy converts false
pauses into false yields (E1/E2/E4 yield .05→.20) at unchanged true yield
(.55). UPB has no learned policy, no FSM consumer and no event stream of
this kind in its serving or training code (same grep evidence as T69-1).
The closed-loop lesson — retrain and price false yields when swapping an
event source — is a sound general warning, but there is no UPB component it
currently constrains. It would become testable only if UPB grew a duplex
policy surface, which `docs/boundaries.md` assigns to mynah-s2s.

### T74-1 — weak PER→WER transfer near PER .4; beam ≈ argmax

**HYPOTHESIS-ONLY.** Receipt (`results-wave74-bridge-pool.md`): poolALL
recognizer PER .385 buys predicted-phone WER .807 vs .84 at PER .43
(ΔPER −.045 → ΔWER −.033), beam .807 ≈ argmax .815 at λ=0.3, oracle .161.
UPB's operating point and machinery are disjoint: UPB PER is a
TTS-intelligibility score against real-speech floors of .10–.18 on matched
panels (e.g. French 0.104 vs floor 0.178, `docs/SUPERVISED_TRACK.md:1171`),
its acceptance contract is PER + twin false-alarm (AGENTS rule 2), and it
has no prefix-beam + lexicon/LM bridge in serving (`inference/upb_tts.py`
is flow-matching generation; no lexicon DP). The PD predicted↔oracle gap
(.81 vs .16) is a property of its 12.5 Hz latent recognizer at PER≈.38;
importing "−.03 WER per doubling" or "budget by WER not PER" into UPB
gates would be a category error, and may not override UPB's PER/FA contract
without UPB-side measurement.

### T75-1 — threshold/loss calibration cannot fix inseparable policy features

**HYPOTHESIS-ONLY.** Receipt (`results-wave75-policy-calib.md`) is a clean
three-way rejection: threshold sweep cliff (τ≤.6 false-yield .644; τ≥.7 E3
yield→0), BCE penalty wrong-signed (test yield 1.00 everywhere), FP-only
penalty degenerate (never yields); verdict "representational — the 13-d
tick features do not separate a true barge from a backchannel burst".
UPB has no such policy/threshold controller (its EOS threshold is a
generation stopping rule with its own tomographic evidence, not a learned
event policy). The transferable residue — diagnose feature separability
before tuning controllers — restates UPB's existing probe/FA discipline
and needs no adoption; the specific cliff numbers are PD-policy facts with
no UPB surface.

### T76-1 — scaling saturates ~5–7k utts; hand Viterbi exact but zero speedup

**HYPOTHESIS-ONLY** for saturation; **UNVERIFIABLE** for the aligner
speedup as a UPB statement. Receipt (`results-wave76-shard2.md`): PER
.380@4771 → .368@7407, explicitly "contradicting the Wave 70 log-linear
extrapolation (.33–.35 projected)"; torch Viterbi frame agreement 1.0000
vs saved gold on 200 items but 1695 s vs 1733 s — DP loop is the bottleneck
either way. The saturation point is a PhonGRU64-on-DailyTalk recognizer
fact at one recipe/seed; UPB dose curves saturate far earlier by a
different mechanism (repeated-exposure overfitting, T70-1 above), so
neither the 5–7k location nor the shape transfers to backbone training.
The Viterbi observation ("profile the DP loop before optimizing") is
plausible for UPB's per-item `forced_align` evaluator tools
(`scripts/audit_stop_voicing_endpoint.py:74`), but PD profiled its own
teacher pipeline on its own caches (`/tmp/w76_shard2_*`); whether UPB's
alignment calls are DP-bound at UPB panel sizes is decidable only by
profiling on a worker, which was not done and must not be inferred.

### T77-1 — ratio detector regresses in-loop under 40 ms echo delay

**CONFLICTING-WITH-UPB-EVIDENCE** (withdrawn by PD itself in T78-1).
Receipt (`results-wave77-prototype-ratio.md`) reported in-loop false
suspends ≈.096/hop vs .0165 offline and attributed the regression to the
40 ms echo delay breaking played/mic alignment. Wave 78 re-mixes show the
cause was the live-loop noise floor, not delay: lag-compensated arm E
false/tick .0806 ≈ shipped rule on noisy mixes .0774 (`results-wave78-lag-ratio.md`).
T77-1 as stated in `UPB_TRANSFER.md` ("or lag-compensate the reference
signal") is therefore superseded and must not be cited to UPB; UPB
additionally has no echo path or detector for either version to apply to.

### T78-1 — correction: noise-floor guard, not lag compensation (~40×)

**HYPOTHESIS-ONLY.** Receipt (`results-wave78-lag-ratio.md`): noisy-mix
false/tick .0774 (shipped) → .0017 at thr12 with mic guard −70→−50 dB
(arm C), lag compensation .0806 (arm E, no help), floor subtraction .0937
(worse); in-loop rerun fires exactly once at hop 151 vs GT onset 150, zero
false suspends, RTF .462. As a PD correction it is well supported. For UPB
it has no surface: there is no live mic/played loop, and the receipt itself
warns the guard arithmetic must be re-derived per front-end (AGC upstream
changes it). UPB's level QC instruments (STIT loudness/level) are
offline-file measurements on TTS outputs/prompts, not streaming ratio
guards. Nothing here changes any UPB gate or prompt-QC rule.

### T62-1 — shared EN+IT trunk rescues IT recognition; benefit is optimization, not representation

**HYPOTHESIS-ONLY.** Receipts (`results-wave62-multilingual-policy.md`,
`results-wave65-multilingual2.md`): shared GRU trunk IT PER .923→.740@480
(.994→.765@240) at zero EN cost; fresh linear heads on frozen trunks are
identical shared-vs-separate (frame acc .646–.649); FiLM neutral (±.006);
absolute IT PER .74 remains poor ("rescue, not solution"). UPB sharing is
a different mechanism on a different task: a shared Pocket-TTS backbone
with a schema-v3 phonetic encoder and low-rank language FiLM
(`upbn/encoder.py:148,457`), trained sequentially with replay and judged
by PER + twin-FA retention gates (Track S) — not joint recognizer training
with per-language heads at 6 epochs. PD's attribution (head optimization
under short training) is a recognizer-training-scale hypothesis; it neither
confirms nor contradicts UPB's transfer/retention measurements, and
"FiLM neutral" at PD scale must not be read onto UPB's FiLM, which carries
language conditioning for the encoder. The one portable suggestion —
probe head optimization before attributing transfer to representations —
is already the shape of UPB's trunk-probe discipline (cf. T43-2).

### T56-2 update (waves 67/68) — stateful O(1) cleaners, bit-identical to batch

**HYPOTHESIS-ONLY / no UPB surface.** Cited receipt
(`results-wave67-prototype.md`, not re-read in full here beyond the
transfer line) claims NLMS per-hop flat 8.8 ms vs batch 522 ms@5s→3188 ms
@30s, maxdiff 0.0. UPB serving encodes whole clips
(`inference/upb_tts.py` `voice()`), has no streaming cleaners, and its
only streaming-adjacent concern (mynah-s2s runtime) is out of UPB scope
per `docs/boundaries.md`. The per-hop-cost audit principle is generic and
already covered by UPB's whole-chain latency/RTF reporting where relevant.

## Standing item re-confirmed: C3 (codec destroys stops) — still OPEN

No wave 69–78 item addresses codec stop separability. UPB state is
unchanged since the 2026-12-19 night check: `FINDINGS.md:236` (crude
measures; stops barely separable even raw; NOT informative),
`docs/DONOR_ATLAS.md:115,153` (VOT NO INSTRUMENT / NOT MEASURED),
`docs/STIT_CAPABILITY_MATRIX.md:44` (VOT extractor design only, not built).
T72-1's linear-probe result does not bear on C3 (different question:
phone decodability from latents, confounded feature sets — see above).
Burst/VOT ≤5 ms measures remain owed in both projects; nothing in this
delta discharges them.

## What was NOT verified

- **No PD number was recomputed.** Receipts were read as documents;
  scripts (`w69_detector.py`, `w70_scale.py`, …) were not executed and
  their caches (`/tmp/w66_episodes.pkl`, `/tmp/w70_shard1_*`,
  `/tmp/w71_samples*.npz`, `/tmp/w76_shard2_*`) were not inspected —
  they live outside both repos and were treated as unreadable here.
  Internal consistency (tables vs interpretation, train/test selection
  claims) was checked; raw episodic data was not.
- **No worker/GPU evidence was accessed — no SSH attempted.** Anything
  decidable only on the DGX workers (deployed-tree hashes, queue/ledger
  state, panel audio, STIT-on-worker receipts, profiling of UPB
  `forced_align` at scale, any claim about streaming on UPB hardware)
  is UNVERIFIABLE in this review and labeled as such. UPB-side facts
  above are from this checkout at `694100fe` only.
- `results-wave67-prototype.md` (T56-2 update) was not read in full;
  only the transfer line and its wave-68 successor claims were assessed.
- PD files beyond the cited receipts (synthesis/cross-review docs,
  stack code `stack/duplex_stack.py`) were not audited; T69/T78 stack
  integration claims are taken from the receipts' own statements.
- mynah-s2s was not inspected; statements about duplex ownership rest on
  UPB's own boundary docs (`docs/ECOSYSTEM.md`, `docs/boundaries.md`).

## Disposition

Adopt nothing from waves 69–78 as UPB evidence. If UPB later grows a
streaming front-end (via mynah-s2s) or a recognizer-training pipeline,
T69-1/T78-1 (validate under the deployed noise floor; absolute-level
guards are load-bearing), T70-1/T76-1 (profile the aligner; do not
extrapolate early scaling segments), and T71-1 (alignment-validity gate
before probes — already UPB practice for tone) are the items to re-test
on UPB artifacts first. T77-1 must be cited only in its T78-1 corrected
form. C3 remains OPEN.
