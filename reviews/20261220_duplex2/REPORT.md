# Pocket Duplex → UPB transfer verification (2026-12-20, waves 80–90 delta)

> **Preliminary duplex results are hypotheses until verified on UPB artifacts.**
> Every Pocket Duplex (PD) number below is taken from its checked-in receipt
> as written; none was recomputed here. A PD-local measurement, even when its
> receipt is internally consistent, does not become UPB evidence until the
> corresponding UPB code path, panel or worker receipt has been measured.

Scope: delta since the previous check (`reviews/20261220_duplex/REPORT.md`,
PD HEAD then `932bcbb`, waves 69–78). PD HEAD now `d2e0299` (2026-12-20).
New `research/UPB_TRANSFER.md` items (diff `932bcbb..d2e0299`, additions only):
T80-1, T81-1, T82-1, T83-1, T84-1, T87-1. New wave receipts without TRANSFER
lines: waves 85, 86, 88, 89, 90. Evidence files read in full:
`experiments/results-wave{80-shared-pool2,81-policy-ling,82-tone2,
83-policy-scale,84-bridge-pool2,85-listen-panel,86-prototype-pool2,
87-echo-stress,88-thr16,89-long-scenario,90-ratio-reset}.md` and
`research/OVERNIGHT_REPORT_2026-12-20.md` (waves 69–88 consolidation, as
corrected by `056f66c`/`b850acc`/`d2e0299`) under
`~/source/personal/pocket-duplex`. No wave-79 receipt exists (no
`results-wave79*` file; wave 79 appears only as W78/79 detector-guard
shorthand in the overnight report). Untracked PD scripts `w91_lattice.py`,
`w92_kroko.py`, `w93_mimi_tap.py`, `w94_policy_window.py` have no receipts
and no results — inventoried, nothing to verdict (see §Not verified).
UPB side checked at HEAD `f2e46566` (2026-12-20) by read of `upbn/`,
`inference/`, `docs/`, `FINDINGS.md`. Prior checks:
`reviews/20261220_duplex/REPORT.md` (all verdicts below for waves ≤78 stand
unchanged; one line each in the table).

Verdict taxonomy (tasking): **CONFIRMED** (UPB evidence supports the claim,
incl. method discipline already practiced) / **CONFLICTING** (UPB evidence
or PD's own later correction contradicts it as stated) / **UNVERIFIABLE**
(evidence absent, or claim refers to duplex-only artifacts with no UPB
surface) / **ALREADY-ADOPTED / NOT-ADOPTED** (where UPB stands on the
practice the claim recommends).

## Bottom line

No wave 80–90 item is adopted as UPB evidence, and none contradicts UPB
evidence. Two items confirm method discipline UPB already practices
(T80-1 explicit per-language sampling ratios — UPB's stratified replay +
fixed donor-share is the adopted form of exactly this knob, now itself
under matched titration in Block B1; T82-1 tone validity gates). The rest
(T81-1, T83-1 policy; T84-1 bridge; T87-1 and waves 85/86/88/89/90 stack
integration) have no UPB surface: UPB is offline utterance TTS
(`inference/upb_tts.py:78,93` whole-clip voice encode), duplex runtime
belongs to mynah-s2s (`docs/ECOSYSTEM.md:13`, `docs/boundaries.md:9`), and
grep for `barge|yield` in `upbn/ inference/` returns nothing. One internal
qualification: T87-1's "graceful at −14 dB" (1 false suspend) is
scenario-bound — PD's own wave 89 long scenario at the same −14 dB shows
3 false suspends (wave 90: 2 persist after history reset). **C3 stands
OPEN and untouched** (`FINDINGS.md:236` unchanged at current HEAD). No new
receipt bears on EOS/stop behaviour, prosody/timing representations beyond
the tone-gate discipline, or causal patching/compositionality; the two
PD scripts that could bear on them (w93 Mimi taps, w94 window stop head)
are untracked and unreceipted.

## Per-claim verdicts (new/changed items)

### T80-1 — pooled sampling degrades the low-resource language; oversample ×8 fixes it

**CONFIRMED as method discipline; ALREADY-ADOPTED in UPB's sequential form;
PD numbers NOT-ADOPTED as UPB evidence.** Receipt
(`results-wave80-shared-pool2.md`): shared EN+IT GRU trunk, EN 2,135→7,407
moves IT .740→.777 at plain sampling (15:1 item ratio); IT×8 oversampling
gives IT .717 at EN .368 (unchanged); controls replicate wave 62 exactly.
The overnight report adds seeds 11/12/13 for ×8 (IT .717/.669/.679, mean
.688; EN .362–.368) — the TRANSFER line cites the seed-11 value only.
UPB already sets its ratios explicitly and never pools-joint-samples:
Track S baseline is new speech at half of each batch + parent replay
*stratified over the seven languages* at the other half
(`docs/SUPERVISED_TRACK.md:46`), `--donor-share` defaults to 0.5
(`upbn/acquire3.py:107`), `--replay-stratified` draws an equal quota per
language into the pool (`upbn/acquire3.py:514-524`) and cycles languages
per replay slot (`upbn/acquire3.py:820-826`). PD's failure mode —
length-sorted pooled batches under-sampling short-segment languages —
has no UPB counterpart (UPB draws are shuffled-pool draws,
`upbn/acquire3.py:725,834`). The live UPB analog experiment is Block
B1-REPLAY-TITRATION, which varies replay *composition* at fixed
`--donor-share 0.5` exposure (`docs/SUPERVISED_TRACK.md:1173-1175`). The
×8 optimum itself is a joint-recognizer-with-heads fact; it neither
predicts a UPB donor-share optimum nor needs one. Discriminating UPB test
if ever wanted: the B1 arms as pre-registered (already running as UPB's
own design).

### T81-1 — recognizer-evidence (entropy/margin) features don't separate barge from backchannel

**UNVERIFIABLE for UPB (duplex-only surface); NOT-ADOPTED.** Receipt
(`results-wave81-policy-ling.md`): BASE13 arm replicates wave 73 exactly
(E3 yield .55, false-yield .20 — internal consistency good); LING16
(entropy/margin/p-blank from the PER-.385 pool recognizer on mixes) leaves
false-yield at .20 and costs true yield (.55→.45). UPB has no learned
policy, no tick-feature controller and no recognizer-evidence wiring
(evidence as in Bottom line); its EOS stopping is a generation-internal
frame-level logit (`upbn/acquire3.py` EOS loss; calibration evidence
`FINDINGS.md:293-317`), a different mechanism the receipt does not measure.
The generic residue — measure evidence under deployment conditions before
wiring it in — restates UPB's existing matched-condition evaluation
discipline (e.g. codec round-trip tier, `docs/SUPERVISED_TRACK.md:1244`
per prior check) and needs no adoption.

### T82-1 — even F0-contour features fail the tone gate under nucleus alignment

**CONFIRMED as method discipline; ALREADY-ADOPTED posture; no UPB tone
result transfers.** Receipt (`results-wave82-tone2.md`): third heuristic
alignment family exhausted — contour-shaped, speaker-normalized F0 probe
.343 vs majority .352 (pre-registered gate: majority +.15); latent probe
correctly not run. This extends T71-1 (prior verdict: confirmed-transferable
method, already practiced) and is consistent with, not contradictory to,
UPB's tone state: the stress/tone cell is NO INSTRUMENT with yo H/L .767
group-level only (`docs/DONOR_ATLAS.md:111`; STIT late-vowel F0 AUC
.78/.76 held-out, `docs/STIT_CAPABILITY_MATRIX.md:34`), tone is a schema
lane with KNOWN/UNKNOWN semantics (`upbn/schema_v3.py:45,166`), the owed
instrument is an "F0-contour classifier on syllable spans, calibrated per
language" (`docs/DONOR_ATLAS.md:155`), and tone donors are sequenced
*after* that instrument passes (`docs/DONOR_ATLAS.md:225`). PD's added
content: heuristic (nucleus) syllable spans will not pass such a gate —
spans must be learned-alignment grade (CTC segmentation). It does not
bear on the yo H/L group-level number (binary, different corpus/spans).
Discriminating UPB test is already the owed instrument itself: yo
F0-contour classifier on forced-alignment spans, held-out speakers, gate
before any tone-donor claim.

### T83-1 — 5× policy episodes don't fix discrimination; single-draw variance is large

**UNVERIFIABLE for UPB (duplex-only surface); NOT-ADOPTED.** Receipt
(`results-wave83-policy-scale.md`): within-panel 160→800 episodes moves
LEARNED from never-yield to E3 .24 vs false .18, far-bin acc flat
(.689→.699); the 160-arm degenerates on this draw vs .55-yield on the
wave-66 draw at the same recipe. UPB has no such policy (Bottom line
evidence). The multi-draw/multi-seed discipline the receipt recommends is
already UPB practice (e.g. "a second R1 seed is run before the claim",
`docs/SUPERVISED_TRACK.md:79-80`; two-seed readouts `:71`), and UPB has its
own sampling-variance precedent in the EOS line (`FINDINGS.md:574`,
"§58 A2 caps PASS was sampling variance"). Nothing here changes any UPB
panel-size or seed rule.

### T84-1 — PER→WER transfer is zero at PER≈.37 (extends T74-1)

**UNVERIFIABLE for UPB (no bridge surface); NOT-ADOPTED.** Receipt
(`results-wave84-bridge-pool2.md`): predicted WER .807 flat at PER .385
and .366 (lexicon +25% to 4,602) while oracle WER falls .196→.132.
Same disposition as T74-1 (prior check): UPB's PER is a TTS-intelligibility
score at floors of .10–.18 on matched panels (French 0.104 vs floor 0.178,
`docs/SUPERVISED_TRACK.md:1171`), its contract is PER + twin false-alarm,
and it has no prefix-beam/lexicon bridge in serving. The PD result
amplifies a PD-regime fact; importing "stop scaling for word gains" into
UPB gates would be a category error, and may not override UPB's PER/FA
contract without UPB-side measurement.

### T87-1 — ratio detector degrades gracefully at −14 dB echo

**UNVERIFIABLE for UPB (no detector/echo surface); NOT-ADOPTED; internally
qualified by PD waves 89/90.** Receipt (`results-wave87-echo-stress.md`):
thr-12/guard-−50 dB loop at −14 dB echo fires one false suspend (hop 80)
+ one on-target barge (151 vs GT 150), clean resume. But wave 89's second
scenario at the same −14 dB (different text/seed) shows 3 false suspends
in the resumed-speech window (`results-wave89-long-scenario.md`), and
wave 90's history-reset hook removes only one
(`results-wave90-ratio-reset.md`). "Stress at the loudest specified echo"
is sound generic advice for a future duplex consumer (mynah-s2s); UPB has
no echo path, mic guard, or dB-ratio threshold to stress — its EOS
threshold is a logit bias (`FINDINGS.md:294`), a different quantity that
must not be conflated with PD's 12→16 dB ratio threshold (wave 88).

### Waves 85/86/88/89/90 receipts (no TRANSFER lines)

**UNVERIFIABLE for UPB (duplex-stack integration only); NOT-ADOPTED.**
Wave 85 (`results-wave85-listen-panel.md`): owner listening assets
generated (32 wavs, tilt variants); no preference result yet — no claim.
Wave 86 (`results-wave86-prototype-pool2.md`): pool2 recognizer (PER .366)
in-loop, one `barge_ratio` at hop 151, RTF .453. Wave 88
(`results-wave88-thr16.md`): threshold 12→16 dB adopted in
`stack/duplex_stack.py` after in-loop A/B (removes the −14 dB false
suspend in the wave-87 scenario). Wave 89 (`results-wave89-long-scenario.md`):
first mid-generation suspend/resume exercised (hop 105, GT 105), 3 further
false suspends recovered, RTF .471. Wave 90
(`results-wave90-ratio-reset.md`): `reset_ratio()` on suspend/resume
removes 1 of 3 post-resume false suspends. None touches UPB surfaces:
suspend/resume actuation is waveform/playback control with no counterpart
in UPB's generation-internal EOS stopping, and no UPB gate, panel or
prompt-QC rule is implicated.

### Changed sub-claim — T76-1 aligner exactness now full-shard (d2e0299)

**PD-internal strengthening; UPB verdict UNCHANGED (UNVERIFIABLE for UPB).**
Commit `d2e0299` corrects the overnight report: hand-Viterbi agreement
1.0000 exact on 500/500 shard1 items *and* all 2639 shard2 items vs an
independent torchaudio recompute (prior check cited the 200-item statement
in `results-wave76-shard2.md`). Exactness was never the transferable part;
"profile the DP loop before optimizing" remains decidable for UPB only by
profiling UPB's per-item `forced_align` tools on a worker — not done here,
must not be inferred.

## Unchanged since waves ≤78 (one line each; prior verdicts stand)

T69-1/T78-1 detector (hypothesis-only, no UPB surface); T70-1 scaling law
(conflicting as stated, withdrawn by T76-1 in PD's own series); T71-1 tone
gate (confirmed method, already practiced — strengthened by T82-1 above);
T72-1 boundary yield + linear probes (hypothesis-only); T73-1/T75-1 policy
(hypothesis-only); T74-1 bridge (hypothesis-only — extended by T84-1
above); T76-1 saturation (hypothesis-only; aligner note above); T77-1
(conflicting, superseded by T78-1); T62-1 shared trunk (hypothesis-only —
its sampling-ratio corollary is T80-1 above); T56-2 stateful cleaners
(hypothesis-only). TRANSFER text for all of these is byte-identical in the
`932bcbb..d2e0299` diff.

## Bearing on UPB's current lines (task item 3)

- **EOS/stop behaviour: no bearing.** No new receipt measures generation
  stopping. Waves 89/90 suspend/resume is external actuation, not UPB's
  EOS-logit stopping (`FINDINGS.md:293-317` calibration line unchanged);
  wave 88's 16 dB ratio threshold is not UPB's EOS logit bias
  (`FINDINGS.md:294`). The only PD script in this space, untracked
  `w94_policy_window.py` (window-likelihood stop head for the *policy*),
  has no receipt — nothing to verdict; it would still be a policy claim,
  not an EOS-head claim, if receipted.
- **Prosody/timing representations: method bearing only (T82-1).** PD adds
  evidence that heuristic syllable spans cannot ground a tone instrument;
  UPB's owed yo F0-contour instrument (`docs/DONOR_ATLAS.md:155`) should
  budget learned-alignment spans. Untracked `w93_mimi_tap.py` (Mimi
  intermediate taps vs 32-d latents) has no receipt — if it later shows
  richer taps recover phone content, the discriminating UPB test would be
  the same probe shape on UPB's encoder states, not adoption of the PD
  number.
- **Cumulative acquisition/replay: confirming, no change (T80-1).** UPB
  already stratifies replay and fixes donor-share; B1-REPLAY-TITRATION
  (`docs/SUPERVISED_TRACK.md:1169-1177`) is the matched UPB experiment on
  replay composition. PD's joint-training oversample optimum does not
  transfer to sequential acquisition and changes no UPB recipe decision.
- **Causal patching/compositionality: no bearing.** No new or changed item
  touches interventions, patching, or held-out composition; Track C
  premises are unaffected either way.

## What was NOT verified

- **No PD number was recomputed.** Receipts read as documents; scripts
  (`w80_shared_pool2.py`, `w81_policy_ling.py`, …) not executed; caches
  (`/tmp/w80_*`, `/tmp/w83_episodes.pkl`, `/tmp/w82_samples.npz`,
  `/tmp/w84_phongru_pool2.pt`) not inspected — outside both repos.
- **Untracked waves 91–94 not verified**: `experiments/w91_lattice.py`
  (joint lattice+LM bridge), `w92_kroko.py` (Kroko-IT comparator),
  `w93_mimi_tap.py` (Mimi taps), `w94_policy_window.py` (window stop head)
  exist only as scripts in the PD working tree — no receipts, no results,
  no TRANSFER lines. Re-check when receipted; w93/w94 are the two with
  potential UPB bearing (representations / stop supervision form).
- **No wave-79 receipt exists** to verify; wave 79 is cited only inside
  the overnight report's detector summary.
- **No worker/GPU evidence accessed — no SSH attempted.** UPB-side facts
  are from this checkout at `f2e46566` only; anything decidable only on
  the DGX workers (panel audio, STIT-on-worker receipts, `forced_align`
  profiling, B1 titration state) is UNVERIFIABLE here.
- **W85 listening outcome unverified**: assets exist per the receipt; the
  owner's blind preference (≥65% rule) has no recorded result in PD.
- PD `stack/duplex_stack.py` internals (thr16, `reset_ratio()`) taken from
  receipts' statements, not audited line-by-line.
- mynah-s2s not inspected; duplex-ownership rests on UPB's own boundary
  docs.

## Candidate actions for coordinator (none adopted here)

1. **Tone instrument design note**: when UPB builds its owed yo
   F0-contour instrument, require CTC/forced-alignment spans (not
   heuristic nuclei) as the gate design — T82-1 is the second PD
   measurement of heuristic-span failure. No UPB decision changes today;
   the instrument is already owed (`docs/DONOR_ATLAS.md:155,225`).
2. **Watch w93/w94 on receipt**: if PD receipts land, re-verify w93
   (representation taps) against UPB encoder probes and w94 (stop-head
   supervision form) against UPB EOS supervision — both would still need
   UPB-side matched tests before any adoption.
3. **No action**: T80-1 (already adopted as stratified replay + B1),
   T81-1/T83-1/T84-1/T87-1 and waves 85/86/88/89/90 (no UPB surface);
   cite T87-1 only with the wave-89/90 scenario qualification. C3 remains
   OPEN; burst/VOT measures still owed in both projects.

## Disposition

Adopt nothing from waves 80–90 as UPB evidence. T80-1 and T82-1 confirm
discipline UPB already practices (explicit sampling ratios; alignment-
validity gates before tone claims). Everything else is duplex-local.
Re-verify when PD receipts waves 91+ (w91–w94 scripts currently
unreceipted).
