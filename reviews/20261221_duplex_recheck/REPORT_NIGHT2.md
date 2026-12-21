# Pocket Duplex → UPB transfer recheck, night 2 (2026-12-21, waves 117–134 delta)

> **Preliminary duplex results are hypotheses until verified on UPB artifacts.**
> Every Pocket Duplex (PD) number below is taken from its checked-in receipt
> as written; none was recomputed here. A PD-local measurement, even when its
> receipt is internally consistent, does not become UPB evidence until the
> corresponding UPB code path, panel or worker receipt has been measured.

Scope: delta since `REPORT.md` in this directory (waves 91–116, PD HEAD then
`93882e2`). PD HEAD now `0762445` ("Publish the Wave 91-134 overnight
research report"); 19 commits since `93882e2` (`e91bb8a`..`0762445`).
New receipts read in full: waves 117–134 (18 receipts,
`experiments/results-wave117-*.md` … `results-wave134-*.md`). New TRANSFER
lines: only T117-1…T122-1 (`research/UPB_TRANSFER.md:156-161` in the
pre-delta numbering; waves 123–134 have receipts and `EVIDENCE_LEDGER.md`
entries but **no TRANSFER lines** — the overnight report's appendix states
TRANSFER coverage as T91-1…T122-1). Also read:
`research/OVERNIGHT_REPORT_2026-12-21.md` (waves 91–134 index) and the
untracked wave-135 script (below). UPB side checked read-only at HEAD
`43b70965` by targeted reads of `docs/architecture.md`, `docs/EOS_PLAYBOOK.md`,
`docs/PROSODY_AND_DURATION.md`, `docs/DONOR_ATLAS.md`, `docs/evaluation.md`,
`docs/ECOSYSTEM.md`, `docs/IPA_FRONTEND.md`, `docs/SUPERVISED_TRACK.md`,
`FINDINGS.md`, `inference/upb_tts.py`, `upbn/encoder.py`, `upbn/acquire3.py`.
The UPB working tree had unrelated dirty files at check time (gallery /
anchored-span); none of the files cited here is among them.

Verdict taxonomy (tasking): **CONFIRMED-transferable** (PD receipt supports
the claim *and* it maps as method discipline onto a UPB surface UPB already
practises — no PD number is imported) / **CONFLICTING** (the claim as stated
conflicts with PD's own later receipt or with UPB evidence) /
**UNVERIFIABLE** (no receipt, single-seed precision below the stated effect,
or decidable only on workers) / **NOT-RELEVANT** (PD-internal fact stands,
but UPB has no corresponding surface, so no number or recipe transfers).
Where a verdict is NOT-RELEVANT or CONFIRMED-transferable (method only),
the PD receipt-internal status is stated explicitly so "not adopted" is
never confused with "PD measured it wrongly".

## Bottom line

**Adopt nothing from waves 117–134 as UPB evidence.** No new receipt
measures UPB's EOS-logit stopping, generation duration/prosody, held-out
phonetic composition, or sequential acquisition/retention. The delta's
real content for UPB is three evaluation-method confirmations UPB already
practises (T119-1 duration-matched controls, T122-1 per-feature causality
pricing, W123 seed-variance reporting) and one settled PD-internal
correction (T117-1 closes the T93-1 tap dispute left open in `REPORT.md`).
One TRANSFER line is unsafe at its stated precision: T121-1's
teacher-gap shrink (+.058→+.042) is smaller than the teacher-arm seed
variance PD itself measures in W123 (±.045), and no second seed exists at
the hid384 scale. Waves 123–134 otherwise extend PD-local recognizer
sizing/latency (W125–W130, W131–W134) with no UPB surface. Wave 135 exists
only as an untracked script. C3 stands OPEN and untouched
(`FINDINGS.md:236` unchanged; no new receipt bears on burst/VOT measures).

## EOS / stopping dynamics

**No candidate in waves 117–134.** No receipt measures TTS generation
stopping on any model: no caps, EOS logit, min-frames/tail or serving
regime (cfg_flow, cfg_eos, thr, R). The nearest items are duplex-side:
T119-1 is recognizer-lexical evidence at a policy decision tick, T122-1 is
recognizer boundary prediction, W129/W130 are per-tick CPU latency — none
is a generation stop decision. UPB stopping remains what it was:
a 1,025-parameter linear EOS head on the guidance-combined state, served
threshold −1 (`docs/architecture.md:3-5`; `docs/EOS_PLAYBOOK.md:19-27`
"measure stopping separately from content", refit on the model's own
free-running states; Lead A calibration line `FINDINGS.md:293`).
`inference/upb_tts.py:95-107` exposes `eos_threshold`/`eos_countdown`
explicitly. Nothing in this delta confirms, conflicts with, or substitutes
for that line; any future EOS proposal still needs UPB-side matched panels
under a stated serving regime.

## Temporal representation

- **T117-1 — NOT-RELEVANT for UPB (PD numbers CONFIRMED; resolves T93-1).**
  Receipt (`results-wave117-tap-adjudication.md`): learned stride-6 conv
  downsamplers on 75 Hz taps collapse (tapA 1.000, tapB .926) while the
  codec's own downsample output (lat32) probes at .426 — mechanism corrected
  from "encoder discards" to "information present (DPI) but not extractable
  at probe scale; pretrained temporal compression is load-bearing".
  TRANSFER exact. UPB check: UPB consumes only the quantized 32-d Mimi
  latents at 12.5 Hz as its flow-matching target
  (`docs/architecture.md:3`); `upbn/encoder.py:169-202` has no 75 Hz tap,
  DSP frontend or recognizer path. So the result neither licenses nor
  forbids anything in UPB today; it closes the open item flagged in
  `REPORT.md` §T93-1 *inside PD*. If a tap is ever proposed for UPB, the
  standing precondition (phone-decodability probe vs the quantized baseline,
  ≥2 seeds) is unchanged.
- **W127-1 / W134-1 (receipt-only, no TRANSFER line) — NOT-RELEVANT.**
  Lat-only BPE student .565 (hid256, W127) and .469 at hid384@50ep (W134,
  ≈ dsp+lat .477, "within seed noise ±.01" per the receipt itself): DSP
  features are marginal *for PD's recognizer student*. UPB's encoder input
  is IPA segments (`upbn/encoder.py:169-202`), not dsp+lat recognizer
  features; no UPB surface corresponds.
- **T122-1 causality pricing — see Prosody/timing** (method transferable).

## Prosody / turn-taking timing

- **T119-1 — CONFIRMED-transferable (method only; PD numbers CONFIRMED).**
  Receipt (`results-wave119-duration-matched.md`): within char_len-quartile
  buckets, lexical AUROC at decision tick (onset+2) is .50–.51 for all
  features; W113's burst-end separation is predominantly a duration proxy.
  TRANSFER exact. Transferable content is the control, not the number:
  match duration/position before claiming an intent (or prosody) signal at
  decision time. UPB already practises this shape — paired common samples,
  `missing=attempted`, validated cells (`docs/PROSODY_AND_DURATION.md:99-102`;
  `docs/evaluation.md:9-11`) — and UPB has no yield policy of its own
  (duplex runtime belongs to mynah-s2s, `docs/ECOSYSTEM.md:13`). The
  causal human-oracle ceiling PD names as still unmeasured remains
  duplex-local. Bearing on UPB prosody proper: none directly — UPB's
  prosody line is generation-side duration/pauses with no explicit
  duration/F0 objective and an EOS term that labels terminal frames
  (`docs/PROSODY_AND_DURATION.md:48-50`), not recognizer boundary timing.
- **T122-1 — CONFIRMED-transferable (method only; PD numbers CONFIRMED).**
  Receipt (`results-wave122-boundary-causal.md`, W116 subset): causal
  (prefix-only) Moonshine embeddings degrade phone-boundary MAE to .77 vs
  .55 codec latents and .33 full-context (word .810/2.76 vs .859/2.46);
  causal+lat ≈ lat-only. TRANSFER exact, subset numbers correctly used
  (full-data W110 numbers differ and are offline-only, as `REPORT.md`
  already recorded). UPB check: `inference/upb_tts.py:78-93` encodes the
  voice prompt whole-clip offline (`encode_to_latent` on the full clip);
  UPB makes no streaming-embedding claim for this audit to gate. The
  transferable residue — price causality per feature before any streaming
  claim — restates T114-1/T116-1 discipline already adopted. No UPB
  boundary-timing number is added or subtracted.
- **W124-1 / W128-1 (receipt-only) — NOT-RELEVANT.**
  Kroko-IT partials prefix-stable .669 at 100 ms slices (W124) and
  Moonshine cadence-independence .658@200 ms → .680@500 ms (W128) confirm
  across architectures that streaming partials are revisable hypotheses.
  UPB consumes no ASR partials; streaming consumption is mynah-s2s's
  surface (`docs/ECOSYSTEM.md:13`). Duplex-local consumption guidance only.
- **W129-1 / W130-1 tick budget (receipt-only) — NOT-RELEVANT.**
  Mimi encode 7.8 ms/chunk + student/boundary steps ≈8.0 ms of an 80 ms
  tick on PD's Mac CPU. UPB has no 80 ms duplex tick and no Mac-CPU
  deployment budget (training/inference evidence lives on DGX workers);
  the hardware, features and heads are PD's. No UPB latency claim can cite
  these numbers.

## Continual acquisition

**No candidate in waves 117–134.** Nothing trains sequentially, replays,
measures retention/forgetting, or varies acquisition order on a shared
backbone. The nearest items do not change character: T120-1/T121-1/W123/
W125–W127/W134 are from-scratch joint training of a PD recognizer student
on a fixed 7.4k-utterance pool; W131–W133 are per-language pretrained ASR
fleet sizing (procurement, not acquisition — and, as recorded for T111-1
in `REPORT.md`, the opposite shape from UPB's one-shared-backbone
objective). Prior verdicts stand unchanged: explicit sampling ratios as
discipline, already adopted in UPB's sequential form (stratified replay,
`docs/SUPERVISED_TRACK.md:1203-1205`; `--donor-share 0.5` default,
`upbn/acquire3.py:107`). UPB-side evidence for any continual-learning
claim remains UPB's own matched acquisition arms with retention + twin
false-alarm readouts (`docs/evaluation.md:9-11`).

## Evaluation methodology

- **T118-1 — NOT-RELEVANT (PD numbers CONFIRMED).** Gold-phone oracle
  through PD's lexicon+bigram bridge reaches WER .147; best-of-20 lattice
  oracle .686, i.e. ≤.116 WER headroom in hypothesis selection at current
  posteriors (`results-wave118-bridge-oracle.md`). TRANSFER exact. UPB has
  no phone-bridge/lattice decoder: its readout contract is calibrated pair
  probes with recall + twin false alarm + coverage + missing bounds
  (`docs/evaluation.md:6-11`), with reusable instruments owned by STIT
  (`docs/ECOSYSTEM.md:12`). "Decoder healthy, hypothesis quality binds" is
  a PD-bridge decomposition with no UPB counterpart to decompose.
- **T120-1 — NOT-RELEVANT (PD numbers CONFIRMED).** BPE-CTC student scales
  .990 (char) → .547 (hid256@25ep) → .477 (hid384@50ep) on codec features
  (`results-wave120-bpe-scale.md`). TRANSFER exact. UPB trains no
  BPE-CTC recognizer student; acquisition is flow-matching TTS training of
  the backbone on real speech (`docs/architecture.md:3-10`). The
  scale direction exceeds W123's gold seed noise (±.014 at hid256), so the
  PD-internal scaling statement stands — at PD scale, on PD features. It
  transfers no number, capacity or epoch guidance to UPB backbone training.
- **T121-1 — UNVERIFIABLE as stated (direction not established at scale).**
  Teacher-vs-gold gap +.058 (hid256@25ep) → +.042 (hid384@50ep)
  (`results-wave121-bpe-teacher-scale.md`; TRANSFER exact as arithmetic).
  But PD's own W123 measures teacher-arm seed variance ±.045 around .58 at
  hid256 (seed7 .605 vs seed8 .560), larger than the .016 shrink; W121 has
  no second seed at hid384@50ep, so "larger students absorb teacher noise"
  is not measured beyond seed noise. Do not quote the shrink as a scaling
  law. Independently, the surface is NOT-RELEVANT to UPB: UPB has no
  ASR-teacher-transcript training route, and any such route would be a new
  declared frontend route under the provenance contract
  (`docs/IPA_FRONTEND.md:33-52`: stable frontend id, hashes, per-row route,
  fail-closed) — none exists.
- **W123-1 seed variance (receipt-only) — CONFIRMED-transferable (method).**
  Gold .547→.533 (±.014), teacher .605→.560 (±.045) across seeds 7/8 at
  hid256@25ep; receipt instructs reporting both seeds
  (`results-wave123-bpe-seed8.md`). This is the discipline UPB already
  requires (matched multi-seed designs with paired-bootstrap margins,
  e.g. `docs/SUPERVISED_TRACK.md:707,897`); recorded here because it
  directly bounds T121-1 above. No PD WER number transfers.
- **W125-1 / W126-1 latency & stepper (receipt-only) — NOT-RELEVANT.**
  Decode 1.8 ms/utt (RTF .0005 excl. features, W125) and batched-vs-stepped
  argmax identity 150/150, max|Δlogit| 3.05e-05 (W126) are PD-student
  deployment facts on PD hardware. UPB generation is stateful frame-by-frame
  (`inference/upb_tts.py:104-105` imports `increment_steps`), but PD's
  GRUCell-stepper equivalence for a recognizer student measures no UPB
  code path; the generic "prove stepped ≡ batched before streaming claims"
  gate is already UPB/PD shared discipline (cf. `REPORT.md` on W114/W116)
  and needs no adoption from this receipt.
- **W131-1 / W132-1 / W133-1 Moonshine EN sizing (receipt-only) —
  NOT-RELEVANT.** Base offline .110 (W131), small-streaming final .103
  (W132), medium-streaming final .088 (W133) on PD test150, all MIT, all
  CPU-real-time on PD's Mac; prefix stability declines with size
  (.658→.613→.599). UPB has no ASR-frontend serving surface and no
  Moonshine receipt of its own in the files checked
  (`docs/ECOSYSTEM.md`, `docs/architecture.md`, `docs/evaluation.md`:
  recogniser calibration is STIT's, `docs/evaluation.md:19-21`). PD-panel
  WER/RTF/footprint numbers cannot be quoted as UPB frontend evidence;
  any future benchmark use would need a UPB-side panel under UPB's
  licence/provenance contract first.
- **W135 — UNVERIFIABLE (no receipt).** `experiments/w135_bpe_boundary_integrated.py`
  exists only as an untracked PD script (present in `git status`, no
  `results-wave135-*` file): one causal trunk jointly delivering
  BPE + phone/word boundary heads vs independent controls at the W134
  config. The question is the multitask-sharing shape of W107/W112, but
  there is no result to classify. Do not cite; recheck when receipted.

## Summary table (one line per item)

| Item | Class | Evidence (PD receipt → UPB check) |
|---|---|---|
| T117-1 taps | NOT-RELEVANT | Conv-probes .926–1.000 vs lat32 .426 → UPB uses lat32 only (`architecture.md:3`, `encoder.py:169-202`) |
| T118-1 bridge oracle | NOT-RELEVANT | Gold .147 / lattice-oracle .686 → UPB has no bridge (`evaluation.md:6-11`) |
| T119-1 duration-matched | CONFIRMED-transferable (method) | Onset AUROC .50–.51 within buckets → matching already required (`PROSODY_AND_DURATION.md:99-102`) |
| T120-1 BPE scaling | NOT-RELEVANT | .547→.477 hid384@50ep → no UPB recognizer student (`architecture.md:3-10`) |
| T121-1 teacher gap shrink | UNVERIFIABLE | +.058→+.042 < W123 teacher seed noise ±.045; no seed 2 at scale |
| T122-1 boundary causality | CONFIRMED-transferable (method) | Causal MAE .77 vs lat .55/full .33 → UPB encodes offline, makes no streaming claim (`upb_tts.py:78-93`) |
| W123 seed variance | CONFIRMED-transferable (method) | Gold ±.014 / teacher ±.045 → multi-seed already required (`SUPERVISED_TRACK.md:707,897`) |
| W124 Kroko partials | NOT-RELEVANT | Prefix-stable .669@100 ms → no UPB partials consumer (`ECOSYSTEM.md:13`) |
| W125/W126 latency/stepper | NOT-RELEVANT | 1.8 ms/utt; argmax 150/150 → PD student/Mac only |
| W127/W134 lat-only | NOT-RELEVANT | .565 / .469≈.477 → UPB input is IPA segments (`encoder.py:169-202`) |
| W128 cadence | NOT-RELEVANT | Stable .680@500 ms ≈ .658@200 ms → duplex consumption only |
| W129/W130 tick budget | NOT-RELEVANT | ≈8/80 ms Mac CPU → UPB has no duplex tick |
| W131–W133 Moonshine sizing | NOT-RELEVANT | .110/.103/.088 PD test150 → no UPB ASR surface (`evaluation.md:19-21`) |
| W135 integrated probe | UNVERIFIABLE | Untracked script only; no receipt file exists |

EOS/stopping: no candidate (see §EOS). Continual acquisition: no
candidate (see §Continual acquisition). **Nothing in waves 117–134 is
adopted into UPB — not as evidence, not as a recipe input, not as a gate
threshold.** The three CONFIRMED-transferable items cover discipline UPB
already practises; every PD number behind the NOT-RELEVANT items remains
PD-local until the UPB-side test named in each verdict is run and
receipted on workers.

## What was NOT verified

- **No PD number was recomputed.** Receipts read as documents; scripts
  (`w117_*.py` … `w134_*.py`, `w135_bpe_boundary_integrated.py`) not
  executed; caches named in receipts (`/tmp/w117_tapb75.npz`,
  `/tmp/w125_bpe_student.pt`, `/tmp/w113_lexical.pkl`, incumbent
  recognizer checkpoint) not inspected — outside both repos.
- **Waves 123–134 have no TRANSFER lines.** Classifications for W123–W134
  are from receipts + `EVIDENCE_LEDGER.md` + overnight report only; PD has
  not (yet) promoted them to transfer claims, so there is no PD wording
  beyond the receipts to check line-by-line.
- **Wave 135 not verified**: untracked script, no receipt, no results.
  Its multitask-sharing question stays open until receipted.
- **T121-1 at hid384 scale not verified beyond seed noise**: no second
  seed at hid384@50ep exists in PD; the ±.045 teacher variance is measured
  only at hid256@25ep (W123) and is used here as a bound, not a re-measurement.
- **Mynah X1–X8 primaries not inspected** (unchanged from `REPORT.md`):
  no new X-items in this delta; X2's EOS second-hand lines remain unverified.
- **No worker/GPU evidence accessed — no SSH attempted.** UPB-side facts
  are from this checkout at `43b70965` only (excluding unrelated dirty
  files noted in Scope); anything decidable only on the DGX workers
  (panel audio, STIT-on-worker receipts, any probe re-run on UPB encoder
  states, tone-instrument state beyond `DONOR_ATLAS.md:111,155,225`) is
  UNVERIFIABLE here.
- PD model assets (Moonshine/Kroko weights, licences, catalog downloads)
  taken from receipts' statements, not audited; PD `stack/` code not read
  line-by-line (no new stack claim was in the delta).

## Candidate actions for coordinator (none adopted here)

1. **Citation hygiene**: T117-1 may now be cited as settling T93-1's
   mechanism *inside PD* (extractability, not absence) — still not as UPB
   evidence. Do not quote T121-1's +.058→+.042 shrink without the W123
   seed-noise bound. Quote T122-1/W110 numbers only as offline/causal-priced
   (unchanged from `REPORT.md`).
2. **Watch items**: W135 receipt (multitask integrated probe — first
   PD item that would bear on shared-trunk capacity with boundary heads);
   any future PD receipt that actually measures TTS generation stopping,
   held-out composition, or sequential acquisition — still absent from
   waves 117–134 and still the shapes with direct UPB bearing. C3 remains
   OPEN; burst/VOT measures still owed (`FINDINGS.md:236`).
3. **No gate, panel or recipe changes** follow from this delta. The tone
   instrument design note from `REPORT.md` (budget label-realism checks)
   is unchanged; T119-1 adds nothing to it beyond the duration-matching
   control UPB already requires for probe readouts.

## Disposition

Adopt nothing from waves 117–134 as UPB evidence. T119-1, T122-1 and W123
confirm evaluation discipline UPB already practises (duration/position
matching, per-feature causality pricing, multi-seed reporting); T117-1
settles PD's own tap dispute with no UPB tap surface to apply it to;
T121-1 is unverifiable at its stated precision; W135 is unreceipted;
all other items (T118-1, T120-1, W124–W130, W131–W134) are PD-local
recognizer/duplex facts with no corresponding UPB surface. No EOS,
compositionality or continual-acquisition receipt appears in the delta.
Re-verify when PD receipts W135 or any EOS/composition/acquisition
receipt on a TTS backbone.

