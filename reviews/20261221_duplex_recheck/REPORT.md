# Pocket Duplex → UPB transfer recheck (2026-12-21, waves 91–116 delta)

> **Preliminary duplex results are hypotheses until verified on UPB artifacts.**
> Every Pocket Duplex (PD) number below is taken from its checked-in receipt
> as written; none was recomputed here. A PD-local measurement, even when its
> receipt is internally consistent, does not become UPB evidence until the
> corresponding UPB code path, panel or worker receipt has been measured.

Scope: delta since the previous recheck (`reviews/20261220_duplex2/REPORT.md`,
PD HEAD then `d2e0299`, waves 80–90 verdicts stand unchanged). PD HEAD now
`93882e2` (2026-12-21). New since `d2e0299`: 25 commits (`4ca2591`..`93882e2`),
25 wave receipts (waves 91–99, 100–108, 110–116; no wave-109 receipt, TRANSFER
line or ledger entry exists), 25 new `research/UPB_TRANSFER.md` lines
(T91-1, T93-1, T92-1, T94-1, T95-1, T96-1, T97-1, T98-1, T99-1, T100-1,
T101-1, T102-1, T104-1, T103-1, T105-1, T106-1, T108-1, T107-1, T110-1,
T111-1, T112-1, T113-1, T114-1, T115-1, T116-1) plus the 8-line Cross-project
block (X1–X8, Mynah-S2S-sourced). All 25 receipts were read in full and their
numbers compared line-by-line against the TRANSFER lines. Untracked PD
scripts `experiments/w117_tap_conv.py` and `w117_tapb75.py` have no receipt
and no results (see T93-1). UPB side checked read-only at HEAD `b7197a9c`
(2026-12-21) by targeted reads of `FINDINGS.md`, `docs/DONOR_ATLAS.md`,
`docs/SUPERVISED_TRACK.md`, `docs/ECOSYSTEM.md`, `upbn/`.

Verdict taxonomy: **CONFIRMED** (receipt numbers support the claim as stated,
with any qualification named) / **CONFLICTING** (PD's own later receipt or
UPB evidence contradicts the claim as stated) / **UNVERIFIABLE** (evidence
absent, contested inside PD, Mynah-sourced with no PD receipt, or the claim
has no UPB surface). Each verdict separates the PD-internal fact from the
UPB disposition (**ADOPTED / NOT-ADOPTED** as UPB evidence).

Candidate filter (tasking): EOS prevention, prosody/timing, phonetic
compositionality, continual learning. The inventory below covers every new
TRANSFER item; items outside the four themes are dispositioned in one line
each (§Out-of-theme inventory) so nothing new is silently dropped.

## Bottom line

**Adopt nothing from waves 91–116 (or X1–X8) as UPB evidence.** No new
receipt measures UPB's EOS-logit stopping, caps, min-frames/tail or serving
regime; the closest items (T97-1/T104-1 turn-end teachers, T94-1 window loss,
X2 EOS-hazard second-hand) are duplex policy/endpoint supervision, and two
of them are rejections. No new receipt tests held-out phonetic composition;
T111-1's per-language pretrained fleet must not be read as compositionality
evidence (it is the per-language-model shape UPB's objective forbids as a
solution). No new receipt touches sequential acquisition, replay or
retention; T80-1's prior verdict (already adopted as stratified replay +
donor-share, cf. Block B1 titration) carries over unchanged. Two method
points confirm discipline UPB already practices (T98-1: learned-alignment
spans are necessary and still not sufficient for a tone gate; T114-1:
rate-matching and causal audits before streaming-embedding claims). Three
TRANSFER lines are unsafe to cite unqualified: T96-1 (superseded by PD's own
W114/W115), T106-1/T108-1/T110-1 (offline-embedding gains qualified by
W114(b)/W116 right-context leakage), and T93-1 (interpretation contested by
the unreceipted wave-117 adjudication). C3 stands OPEN and untouched
(`FINDINGS.md:236` unchanged; no new receipt bears on burst/VOT measures).

## Inventory: new items by theme

| Theme | Items | Detail below |
|---|---|---|
| EOS prevention / stop & endpoint supervision | T94-1, T97-1, T104-1, X1, X2, X4 | §EOS |
| Prosody / timing | T98-1, T100-1, T103-1, T107-1, T110-1, T112-1 | §Prosody/timing |
| Phonetic compositionality / representations | T93-1, T96-1, T101-1, T102-1, T105-1, T106-1, T108-1, T111-1, T114-1, T115-1, T116-1 | §Representations |
| Continual learning / multilingual acquisition | (none new) T102-1, T107-1, T111-1, T112-1 nearest | §Continual learning |
| Out-of-theme (duplex-local) | T91-1, T92-1, T95-1, T99-1, T113-1, X3, X5, X6, X7, X8 | §Out-of-theme |

## EOS prevention / stop & endpoint supervision

### T97-1 — Marimba turn-end readout as decision teacher (AUROC .852, silence .980)

**CONFIRMED receipt-internal as qualified; UNVERIFIABLE for UPB; NOT-ADOPTED.**
Receipt (`results-wave97-marimba.md`): END-vs-MID AUROC .852 (means
.763/.333), VAD 1.000, 234 ms/window CPU — but EN pool only (n=200), and
END-vs-SIL is **inverted** (.165; silence scores .980, *above* true ends
.763), stronger than TRANSFER's "saturates". Language-choice was NOT
MEASURED (terminated ~12 min CPU, no output; receipt states none claimed).
TRANSFER omits both qualifications. For UPB there is nothing to adopt:
UPB stopping is a generation-internal EOS frame logit with its own
calibration line (`FINDINGS.md:293` Lead A), not a monologue turn-end
teacher distilled into a policy; PD's own W104 (T104-1) rejects exactly
that distillation for the duplex policy. UPB-side evidence still needed
for any EOS claim: a matched UPB panel under a stated serving regime
(cfg_flow, cfg_eos, thr, min-frames/tail, R) measuring caps/EOS behaviour
— no PD turn-end number substitutes.

### T104-1 — Marimba turn-end on duplex episodes is chance/inverted (rejects T97-1 use)

**CONFIRMED receipt-internal (negative); UNVERIFIABLE for UPB; NOT-ADOPTED.**
Receipt (`results-wave104-marimba-episodes.md`): mic AUROC E3vE1 .549 at
onset+2, .219 at burst_end (inverted); user-only .020/.040 — more extreme
than TRANSFER's ".55 / .22" (which cites the mic cells only). This is a
PD-internal bound on T97-1, not a UPB EOS result: it shows monologue
turn-end supervision is semantically the wrong target for duplex yield
intent. UPB trains no such teacher and its EOS supervision is not
post-FSM/turn-end derived, so neither the .852 nor the .22 transfers.
Generic residue (audit label semantics before training on derived
labels) restates existing UPB discipline; needs no adoption.

### T94-1 — window-likelihood event loss vs frame BCE (policy, not EOS head)

**CONFIRMED receipt-internal with qualification; UNVERIFIABLE for UPB;
NOT-ADOPTED.** Receipt (`results-wave94-policy-window.md`): at
val-selected τ, window reaches false-yield 0 at E3 .52 vs frame E3 1.00 /
false-yield .253; window_aux .44. TRANSFER's "true yield halves" is
accurate for E3 but omits the E2 collapse (.64→.00) — the qualification
matters if the line is ever quoted. The prior recheck flagged the then-
untracked `w94_policy_window.py` as a possible stop-supervision bearer;
now receipted, it remains a *policy* loss on tick features with
future-defined labels. It does not measure, and cannot be imported as,
evidence about UPB's EOS-head supervision form. UPB-side test if ever
wanted: a pre-registered EOS-supervision ablation on UPB panels at
matched serving regime — not run, not licensed by this receipt.

### X1/X2/X4 — Mynah-sourced decision-head/EOS items (no PD receipt)

**UNVERIFIABLE from PD receipts; NOT-ADOPTED.** TRANSFER attributes X1
(predicted- vs emitted-label training, BOS F1 0.000→0.400), X2 (EOS-hazard
auxiliaries negative/neutral; teacher system-state features collapse EOS
.491→.159) and X4 (Tyger streaming vs window feeding, endpoint 1/4 vs 4/4)
to a subagent inventory of `mynah-s2s` HEAD `f50d10b` (branches not on
`main`). No PD receipt, path or number in this repo supports them; by
this task's rule (verify against the duplex repo's own receipts) they
stay unverified. X2 is the closest thing in the whole delta to an
"EOS prevention" claim and it is second-hand: the .491→.159 collapse,
if it survives a primary check in mynah-s2s, would be a caution against
teacher-state features for EOS heads — it is not evidence about UPB's
EOS logit. Coordinator option: verify X1/X2/X4 against mynah-s2s
primaries as a separate task; do not cite TRANSFER's X-lines until then.

## Prosody / timing

### T98-1 — CTC-segmentation alignment also fails the F0 tone gate (third family)

**CONFIRMED as method discipline; ALREADY-ADOPTED posture (extends T82-1);
no UPB tone result transfers; NOT-ADOPTED as evidence.** Receipt
(`results-wave98-tone-ctcseg.md`): XLSR-53-zh teacher (CER .276, same
FLEURS cmn-300 panel/protocol as W71/W82), F0-contour probe .354 vs
majority .346 (margin +.007 < pre-registered +.15); latent probe correctly
withheld. TRANSFER numbers exact. New content beyond T82-1: the failure
now survives learned (CTC-seg) spans, so PD's residual suspects move
upstream (citation-vs-realized tone labels, F0 extraction). This
*strengthens* the design constraint on UPB's owed instrument — an
"F0-contour classifier on syllable spans, calibrated per language"
(`docs/DONOR_ATLAS.md:155`), with tone donors sequenced only after it
passes on yo (`docs/DONOR_ATLAS.md:225`; yo H/L .767 group-level only,
stress/tone cell NO INSTRUMENT, `:111`) — spans must be
learned-alignment grade **and** the gate may still fail on label
realism. PD's suggested next step (UPB-TTS generated minimal tone sets
with known contours) is an offer, not a result, and is circular if used
as UPB tone evidence: synthetic material validating the generator that
produced it, against X8's own synthetic→real caution (BOS .079 base
rate, unverified per X2 above). UPB-side evidence still needed: the
owed yo instrument on forced-alignment spans of *real* speech,
held-out speakers, pre-registered gate — unchanged by this wave.

### T100-1 / T103-1 / T110-1 — predictive phone/word boundary timing (actuation)

**CONFIRMED receipt-internal; UNVERIFIABLE for UPB; NOT-ADOPTED.** Receipts:
W100 (`results-wave100-boundary-pred.md`) phone-boundary MAE 0.47 ticks
vs duration prior 1.40 (AUROC .983 base-rate-inflated, base .830 —
receipt itself flags MAE as the meaningful metric; TRANSFER quotes MAE
correctly); W103 word-completion AUROC .870, MAE 2.34 vs prior 3.97;
W110 on moon+lat features phone MAE .23, word AUROC .927/MAE 1.62
(`results-wave110-boundary-moon.md`, rerun reproduces W100/W103).
TRANSFER numbers exact in all three lines. Two bounds govern any
reading: labels are gold-derived (deployment would compound recognizer
boundary errors, per W103 receipt), and W110's features are the offline
Moonshine embeddings qualified by W116 (T116-1 below). For UPB this is
recognizer-side *actuation* timing for duplex yield scheduling; UPB has
no actuator, no tick grid and no yield decision (duplex runtime belongs
to mynah-s2s, `docs/ECOSYSTEM.md:13`). It bears nothing on UPB prosody
*representations* in the TTS backbone — predicting where a phone ends
in codec features of read speech is not evidence about generated
prosody, duration modelling or composition. UPB-side test if ever
wanted: boundary-timing probes on UPB encoder states against gold
forced alignments, with position-matched controls (cf. prior wave-5
position-confound lesson already in TRANSFER).

### T107-1 / T112-1 — multitask boundary head interferes, capacity-dependent

**CONFIRMED receipt-internal; consistent with UPB posture; NOT-ADOPTED.**
Receipts: W107 (`results-wave107-multitask-state.md`) phone PER
.366→.430 (+.064) when the boundary head joins a hid64 shared GRU,
boundary MAE .50 retained; W112 (`results-wave112-multitask-moon.md`)
on embedding features hid128 PER .230 vs hid64 .276, interference
shrinks to +.017 (.230→.247, MAE .21), seed variance ±.004
(.276/.280/.276). TRANSFER exact. UPB bearing is posture-only: Track S
already forbids adding a loss/module without a matched comparison
against the plain baseline (`docs/SUPERVISED_TRACK.md`), and these
recognizer-trunk receipts (6-epoch CPU GRUs on codec/ASR features)
measure neither UPB's flow-matching objective nor its trunk. They
neither license nor forbid any UPB multitask change; a UPB claim would
need its own matched ablation at UPB scale on workers.

## Phonetic compositionality / representations

No new receipt performs a held-out-composition (causal patching /
unseen-combination) test. Track C premises are untouched either way.
The representation items below concern PD recognizer *features*;
each would need the same probe shape re-run on UPB encoder states
before any UPB sentence could cite it.

### T93-1 — Mimi 512-d taps hold less phone information than 32-d latents

**Numbers CONFIRMED; interpretation UNVERIFIABLE (contested inside PD);
NOT-ADOPTED.** Receipt (`results-wave93-mimi-tap.md`): tapA/tapB pooled
linear/GRU PER .974–1.000, tapA75 native-rate .924, lat32 control
.548/.426 reproduced — TRANSFER (.92–1.00 vs .548/.426) exact. But the
receipt's "encoder discards phone structure" reading is now explicitly
challenged by PD's own queued adjudication: W114 receipt records "the
Mimi tap re-verification Wave 117" as pending, and the untracked
`w117_tap_conv.py`/`w117_tapb75.py` headers state the pooling-artifact
hypothesis (mean-pool6 of 75 Hz vs the codec's own learned conv
downsample) with the discriminating test specified and **no receipt or
result**. Until W117 is receipted, T93-1 must not be quoted as a settled
"quantization is not the bottleneck" law — in either project. For UPB:
any frontend-tap proposal still needs a phone-decodability probe on
UPB's own encoder states against the quantized baseline (≥2 seeds);
PD's numbers decide nothing about UPB's encoder.

### T96-1 — transcript-CTC distillation fails (char targets)

**CONFLICTING — superseded by PD's own W114/W115; NOT-ADOPTED.**
Receipt (`results-wave96-distill.md`): gold/teacher char-CTC WER
.990/.981, train WER .862@8ep. TRANSFER T96-1 states this as a
distillation failure. PD then falsified its own premise: W114(a)
(`results-wave114-agy-checks.md`) shows char-CTC at 12.5 Hz is
length-infeasible on 55.5% of train (4,110/7,407; median T/L .97), and
W115 (T115-1) with length-feasible BPE-512 targets reaches WER
.547 gold/.605 teacher (0 violations, overfit sanity .000). TRANSFER
carries T96-1 and its supersession side by side; T96-1 as stated must
not be cited. UPB has no sequence-distillation-into-recognizer surface
in any case (acquisition trains the TTS backbone on real speech).

### T101-1 / T105-1 — from-scratch mel/conv frontends trail codec latents

**CONFIRMED receipt-internal; UNVERIFIABLE for UPB; NOT-ADOPTED.**
Receipts: W101 (`results-wave101-mel-frontend.md`) ctrl37 .366
replicated, mel64 .554, mel+lat .367, dsp+mel .543; W105 capacity
doubling mel .554→.495, learned convFE .554
(`results-wave105-conv-frontend.md`). TRANSFER exact. Scale-bounded:
≤7.4k utterances, CPU recipes tuned for lat features, recognizer
objective. UPB trains a multilingual TTS encoder on DGX workers from
real speech; nothing here measures that encoder, its objective or its
data scale, and "pretrained latents beat naive mel at 7k utts" neither
predicts nor forbids any UPB frontend choice. Generic residue
(benchmark pretrained assets before from-scratch investment) already
matches UPB practice (STIT-first reuse, candidate-frontend provenance
contract); no adoption recorded.

### T106-1 / T108-1 — Moonshine embeddings as phone features / bridge trunk

**CONFLICTING as unqualified trunk claims (qualified by PD W114/W116);
CONFIRMED only as offline-feature facts; UNVERIFIABLE for UPB;
NOT-ADOPTED.** Receipts: W106 (`results-wave106-moonshine-emb.md`)
within-protocol lat32 linear/GRU .455/.400 vs Moonshine288 .365/.344,
combined GRU .296; W108 (`results-wave108-moon-bridge.md`) moon+lat
PER .276 → bridge WER .753 vs incumbent .366/.807 (teacher .145).
TRANSFER numbers exact — but PD itself then bounded them: W114(b)
(`results-wave114-agy-checks.md`) shows the sherpa offline encoder is
non-causal (full-vs-truncated cosine .859 at the cut), and W116
(`results-wave116-causal-emb.md`, T116-1) shows prefix-only causal
embeddings collapse (linear .771 / GRU .875 vs full-context .457 and
lat32 .532 on the subset protocol). TRANSFER's T106-1/T108-1 lines carry
no such qualification; quoting ".344 beats .400" or "PER .276" as a
*streaming/trunk* result contradicts PD's own later receipts. The
offline facts themselves stand, with W116's caveats (160 ms stride +
nearest-repeat jitter; linear<GRU anomaly — direction, not magnitude,
is claimed settled by PD). For UPB: there is no Moonshine-embedding
perception trunk to adopt (UPB inference encodes the voice prompt
whole-clip offline, `inference/upb_tts.py`), and no bridge to improve.
Any UPB proposal to tap a pretrained ASR encoder would need, first,
the T114 causal audit on the exact extraction path proposed, then a
phone-decodability probe on UPB panels — neither exists.

### T114-1 / T116-1 — rate-matching and causality audits (method)

**CONFIRMED receipt-internal; discipline ALREADY-ADOPTED in spirit;
NOT-ADOPTED as new UPB evidence.** W114(a) 55.5% char-CTC violations
(median T/L .97) retroactively voids T96-1's premise (see above);
W114(b)/W116 causality numbers as in T106-1. TRANSFER exact. UPB
bearing: (a) is a recognizer-training feasibility check with no UPB
counterpart (UPB trains no char-CTC recognizer on 12.5 Hz codec
features, and its frontend route is provenance-recorded per row);
(b) gates *streaming-embedding* claims UPB does not currently make.
Both restate UPB's standing fail-closed / matched-condition
discipline. Recorded here so the qualifications on T96-1/T106-1/
T108-1/T110-1 are not lost; no UPB gate, panel or recipe changes.

### T102-1 — teacher pseudo-gold bootstrapping at zero downstream WER cost

**CONFIRMED receipt-internal; UNVERIFIABLE for UPB; NOT-ADOPTED.**
Receipt (`results-wave102-pseudogold.md`): Moonshine transcripts →
lexicon phones → Viterbi on incumbent posteriors → retrained recognizer
PER .459 vs gold .366 (+.093), bridge WER .789 vs .807. TRANSFER exact,
including the precondition PD itself states: a strong ASR teacher +
pronunciation lexicon + incumbent posteriors must already exist. This
is a *label-acquisition* route for PD recognizers, not continual
learning and not TTS acquisition: UPB's binding IPA-frontend
provenance contract requires the effective frontend, table/rewrite
hashes and route per row, with silent substitution forbidden — a
teacher-transcript route would be a new declared frontend route
requiring its own review, licence audit and matched-panel evidence
(PER + twin false-alarm) before any training row could carry it. None
of that exists; nothing adopted. (W102 also explicitly does not raise
the bridge ceiling — .789 vs teacher .145.)

### T115-1 — BPE-CTC distillation works at matched target rate (supersedes W96)

**CONFIRMED receipt-internal; UNVERIFIABLE for UPB; NOT-ADOPTED.**
Receipt (`results-wave115-bpe-ctc.md`): BPE-512 student on dsp+lat
features, gold WER .547 / teacher .605 vs incumbent bridge .807
(teacher .145); teacher-label cost +.058. TRANSFER exact, including
"supersedes W96 reading". The supported claim is narrow: sequence
distillation is viable *when target rate matches frame rate* on these
features at this scale. It licenses no general "distillation works"
sentence for UPB, whose acquisition path trains the backbone on real
speech through the declared frontend, not via ASR-teacher transcripts
into a recognizer student. UPB-side evidence for any distillation
proposal: provenance-declared route + matched TTS panel (see T102-1).

### T111-1 — Moonshine/Kroko multilingual fleet is "composition-ready"

**Numbers CONFIRMED (one qualifier omitted); CONFLICTING as a UPB
compositionality claim; NOT-ADOPTED.** Receipt
(`results-wave111-moonshine-zh.md`): Moonshine base-zh CER .166 @1
thread / .170 @4 threads on FLEURS cmn-300 (XLSR .276 same panel);
TRANSFER quotes .166 without the thread qualifier (immaterial to the
verdict). EN .145 (W95) and Kroko-IT .082 (W92) points are PD-panel
facts. The word "composition-ready" must not be imported: a fleet of
per-language pretrained models is composition by *procurement*, with
separate weights/licences per language (MIT Moonshine vs CC-BY-SA
Kroko repack, checksum still pending per W92 receipt) — the opposite
shape from UPB's objective (one shared backbone acquiring composable
phonetic representations, no per-language models). PD's own caveat
stands too: seq2seq posteriors are unavailable for alignment-shaped
supervision. No UPB compositionality evidence is added or subtracted.

## Continual learning / multilingual acquisition

**No new candidate.** Nothing in waves 91–116 (or X1–X8) trains
sequentially, replays, measures retention/forgetting, or varies
acquisition order on a shared backbone. The nearest items do not
change character under this theme: T102-1 is recognizer label
bootstrapping (§Representations), T107-1/T112-1 are joint-training
capacity effects on a recognizer trunk (§Prosody/timing), T111-1 is a
pretrained-model fleet (§Representations). T62-1/T80-1 sampling-ratio
lines are byte-unchanged in the delta and their prior verdicts stand:
explicit ratios CONFIRMED as discipline, already adopted in UPB's
sequential form (stratified replay over seven languages at half the
batch, `docs/SUPERVISED_TRACK.md:46`; `--donor-share 0.5` default),
with Block B1-REPLAY-TITRATION as UPB's own matched test. PD's
joint-training oversample optimum transfers no number to sequential
acquisition. UPB-side evidence still needed for any continual-learning
claim remains UPB's own: matched acquisition arms (same parent,
recipe, seed, panel) with retention + twin false-alarm readouts.

## Out-of-theme inventory (considered, duplex-local, NOT-ADOPTED)

- **T91-1** lattice rescoring −.005 WER (.802 vs .807 rerun identical,
  `results-wave91-lattice.md`): CONFIRMED receipt-internal; UPB has no
  phone-bridge/lattice serving path and its PER/FA contract is
  unaffected.
- **T92-1** Kroko-IT WER .082 @ RTF .050, streaming≡offline 120/120
  (`results-wave92-kroko.md`): CONFIRMED receipt-internal (params
  counted from initializers; CC-BY-SA repack, checksum vs k2-fsa
  originals still pending per receipt); UPB has no ASR-frontend
  serving surface. Licence/provenance would gate any future benchmark
  use; no adoption.
- **T95-1** Moonshine EN WER .145 @ RTF .012 vs bridge .807
  (`results-wave95-moonshine-en.md`): CONFIRMED receipt-internal;
  same disposition as T92-1.
- **T99-1** streaming finals .121 vs non-streaming .153, 66% prefix-
  stable partials (`results-wave99-moonshine-stream.md`): CONFIRMED
  receipt-internal; duplex streaming consumption only.
- **T113-1** lexical policy evidence chance at decision tick
  (.47–.50), burst-end via duration proxy (`results-wave113-policy-
  lexical.md`): CONFIRMED receipt-internal (negative); no UPB policy.
- **X3/X5/X6/X7/X8** (Mynah ages-features, Tyger distillation ladder,
  STIT funnel, Sophon shelved, synergies): UNVERIFIABLE from PD
  receipts for the same reason as X1/X2/X4; X8's synthetic→real gate
  is noted as a flagged hypothesis only. No PD receipt exists for any
  X-item; none adopted.

## Bearing on UPB's current lines (task item 3)

- **EOS prevention: no bearing, nothing adopted.** No wave 91–116 receipt
  measures generation stopping (caps, EOS logit, min-frames/tail, serving
  regime) on any TTS model. T97-1/T104-1 bound monologue turn-end teachers
  for a duplex policy; T94-1 is a policy loss; X2's EOS-hazard lines are
  Mynah-second-hand and unverified here. UPB's EOS calibration line
  (`FINDINGS.md:293` Lead A) is unchanged and unchallenged by this delta.
  Any future EOS proposal still needs UPB-side matched panels under a
  stated serving regime, with caps + twin false-alarm style readouts.
- **Prosody/timing: method bearing only (T98-1).** The tone-instrument
  design constraint strengthens (learned spans necessary, not
  sufficient); the owed yo instrument (`docs/DONOR_ATLAS.md:155,225`)
  is unchanged. T100-1/T103-1/T110-1 predict boundaries in recognizer
  features of real read speech; they say nothing about generated
  prosody or duration representations in the UPB backbone.
- **Phonetic compositionality: no bearing.** No held-out-composition,
  causal-patching or unseen-combination test appears in the delta.
  T93-1 (taps) is unsettled pending W117; T111-1's fleet is not
  compositionality evidence. Track C tests must still be run on UPB
  artifacts with UPB interventions.
- **Continual learning: no new bearing.** No sequential-acquisition,
  replay-composition or retention receipt in the delta. T80-1 remains
  the already-adopted statement (explicit ratios; UPB stratified
  replay + `--donor-share 0.5`, B1 titration as the live matched
  test). T102-1/T115-1 label routes would each need a declared,
  reviewed frontend route plus matched PER/FA panels before touching
  any UPB training row.

**Explicit adoption statement: nothing in waves 91–116 or X1–X8 is
adopted into UPB — not as evidence, not as a recipe input, not as a
gate threshold.** The confirmations above (T98-1, T114-1) cover
discipline UPB already practices; the PD numbers behind every other
item remain PD-local until the UPB-side tests named in each verdict
are run and receipted on workers.

## What was NOT verified

- **No PD number was recomputed.** Receipts read as documents; scripts
  (`w91_lattice.py` … `w116_causal_emb.py`) not executed; caches
  (`/tmp/w93_taps.npz`, `/tmp/w96_teacher.pkl`, `/tmp/w84_phongru_pool2.pt`,
  `/tmp/w104_marimba_scores.pkl`, `/tmp/w106_emb.npz`, `/tmp/w98_samples.npz`,
  `/tmp/w83_episodes.pkl`) not inspected — outside both repos.
- **Wave 109 does not exist** in PD: no receipt file, no TRANSFER line,
  no ledger entry, no commit subject found. Numbering skip only.
- **Untracked wave 117 not verified**: `w117_tap_conv.py` /
  `w117_tapb75.py` exist only as scripts in the PD working tree — no
  receipt, no results. T93-1's interpretation stays open until receipted.
- **Mynah X1–X8 primaries not inspected**: taken from TRANSFER's
  attribution to a `mynah-s2s` inventory (HEAD `f50d10b`); verifying
  them needs that repo's branches, out of scope for this recheck.
- **No worker/GPU evidence accessed — no SSH attempted.** UPB-side
  facts are from this checkout at `b7197a9c` only; anything decidable
  only on the DGX workers (panel audio, STIT-on-worker receipts, B1
  titration state, any probe re-run on UPB encoder states) is
  UNVERIFIABLE here.
- PD model assets (Kroko/Moonshine/Marimba weights, licences, checksums)
  taken from receipts' statements, not audited; PD `stack/` code not
  read line-by-line (no new stack claim was in the delta).

## Candidate actions for coordinator (none adopted here)

1. **No adoption; citation hygiene**: quote T106-1/T108-1/T110-1 only
   with the W116 offline/causal qualification; do not quote T96-1
   without its W115 supersession; do not quote T93-1 as settled until
   W117 is receipted; do not quote X1/X2/X4 (esp. the EOS .491→.159
   line) until verified against mynah-s2s primaries.
2. **Tone instrument (already owed, design note updated)**: T98-1 adds
   that CTC-seg spans alone may still fail the gate — budget label-
   realism checks (realized vs citation tone) into the yo instrument
   design (`docs/DONOR_ATLAS.md:155`). No decision changes today.
3. **Watch items**: W117 receipt (T93-1 adjudication); any future PD
   receipt that actually measures TTS generation stopping, held-out
   composition, or sequential acquisition — those three shapes are
   absent from waves 91–116 and would be the first with direct UPB
   bearing. C3 remains OPEN; burst/VOT measures still owed.

## Disposition

Adopt nothing from waves 91–116 / X1–X8 as UPB evidence. T98-1 and
T114-1 confirm discipline UPB already practices (alignment-validity
gates for tone; rate/causality audits). T96-1 is superseded inside
PD; T106-1/T108-1/T110-1 are offline-only; T93-1 is contested pending
W117; X1–X8 are unverifiable from PD receipts. Re-verify when PD
receipts a wave-117 adjudication or any EOS/composition/acquisition
receipt on a TTS backbone.
