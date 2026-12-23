# Pocket Duplex ↔ UPB — second pass (post-W219 delta, read-only, 2026-12-23)

Scope: read-only second pass over `/Users/gabrielemastrapasqua/source/personal/pocket-duplex`,
covering only material **newer than the W219 block** in the first-pass file
[DUPLEX_CROSSPROJECT.md](DUPLEX_CROSSPROJECT.md). That file is not repeated here;
its §9a/§9b imports and offers stand unless corrected below. Nothing in
pocket-duplex was written, executed or tested. This file is the only write, in UPB.

Duplex HEAD at audit: `fe09aa5` (2026-12-23, "Record Wave 229 and Wave 230
results; launch unpooled 50Hz KD"), on top of the W219 commit `8a228f3`.
Working tree: one uncommitted one-line fix in `experiments/w231_kd_50hz.py`
(aux-indexing), noted in §6 — in-flight, not a result.

Sources read for this pass: [OVERNIGHT_REPORT_2026-12-23.md](/Users/gabrielemastrapasqua/source/personal/pocket-duplex/research/OVERNIGHT_REPORT_2026-12-23.md:289)
(W220–W230 continuations, lines 289–352), [STATE.md](/Users/gabrielemastrapasqua/source/personal/pocket-duplex/STATE.md)
(tail summary, line 1479), [PLAN.md](/Users/gabrielemastrapasqua/source/personal/pocket-duplex/PLAN.md:457)
(lines 457–461), [EVIDENCE_LEDGER.md](/Users/gabrielemastrapasqua/source/personal/pocket-duplex/research/EVIDENCE_LEDGER.md:474)
(lines 474–480), [UPB_TRANSFER.md](/Users/gabrielemastrapasqua/source/personal/pocket-duplex/research/UPB_TRANSFER.md:346)
(T221 entries, lines 346–376), and every post-W219 receipt named in §0.
Labels map onto duplex receipts: **MEASURED** = parent-verified receipt;
**FALSIFIED** = receipt verdict rejected/invalid at its tested point;
**HYPOTHESIS** = queued/scripted, no receipt. Where a receipt carries a
W226 correction banner, the banner wins over the original headline.

## 0. Date diff: what exists post-W219, and where the living docs lag

Post-W219 receipts present on disk (all 2026-12-23, Mac-local, no DGX run):

- W220 scaling×representation matrix + W220b fixed-step emits
  ([results-wave220-scaling-matrix.md](/Users/gabrielemastrapasqua/source/personal/pocket-duplex/experiments/results-wave220-scaling-matrix.md:1),
  [results-wave220b-emits-fixed.md](/Users/gabrielemastrapasqua/source/personal/pocket-duplex/experiments/results-wave220b-emits-fixed.md:1)) —
  the W219 queue's item 1, executed and then rescoped (§3).
- W221 Neuphonic inventory ([results-wave221-neuphonic-inventory.md](/Users/gabrielemastrapasqua/source/personal/pocket-duplex/experiments/results-wave221-neuphonic-inventory.md:1));
  W222/W223 have **no receipts** — blocked on HF gating (§7).
- W224 corrected KD ([results-wave224-kd-fixed.md](/Users/gabrielemastrapasqua/source/personal/pocket-duplex/experiments/results-wave224-kd-fixed.md:1)),
  W225 System-1 head + W225b detector onset ([results-wave225-system1-head.md](/Users/gabrielemastrapasqua/source/personal/pocket-duplex/experiments/results-wave225-system1-head.md:1)),
  then W226 dual adjudication banner-ing both ([results-wave226-agy-adjudication.md](/Users/gabrielemastrapasqua/source/personal/pocket-duplex/experiments/results-wave226-agy-adjudication.md:1)).
- W228 matched-lookahead decomposition ([results-wave228-lookahead-decomp.md](/Users/gabrielemastrapasqua/source/personal/pocket-duplex/experiments/results-wave228-lookahead-decomp.md:1));
  W229 spike-preserving KD retest ([results-wave229-kd-spike.md](/Users/gabrielemastrapasqua/source/personal/pocket-duplex/experiments/results-wave229-kd-spike.md:1));
  W230 System-1 repaired rerun ([results-wave230-system1-fixed.md](/Users/gabrielemastrapasqua/source/personal/pocket-duplex/experiments/results-wave230-system1-fixed.md:1)).
- W227 has a script only (`experiments/w227_emits_fixed.py`, fixed-step emit
  extraction feeding W220b/W228); W231 has a script only, no receipt (§6).

Lag warnings (cite receipts/banners, not these lines): the ledger ends at
W226 ([EVIDENCE_LEDGER.md](/Users/gabrielemastrapasqua/source/personal/pocket-duplex/research/EVIDENCE_LEDGER.md:480));
STATE's tail stops at "W220b+W226" (line 1479); PLAN still carries the
pre-correction W224/W225 headlines as checked items (lines 457–458) with
W228–W230 under one unchecked queue line (line 460); and the overnight
report's W229/W230 slots still read "[PENDING …]" (lines 341–347) although
both receipts were committed in `fe09aa5`. There is no
`OVERNIGHT_REPORT_2026-12-24.md` and no wave beyond W231 at audit time.

## 1. Causal content verification / actually-pronounced recognition — no post-W219 update

There is **no new receipt** in W220–W230 that recognises, verifies or scores
actually-pronounced content (of generated or played audio) against a plan.
W220/W228 WERs are ASR students scored against gold transcripts on real
dailytalk speech (te504) — capability of the student, not a verification
verdict on any utterance's realised content. The nearest new validity
instruments are about *targets and labels*, not pronounced audio: the
collapsed-PER preflight for KD targets (§6) and the zero-audio lookup
control for conditioning claims (§5). Round 1 §6 stands unchanged:
pseudo-gold (W102) remains the only PD mechanism whose labels describe
teacher-heard pronunciation, and no post-W219 work extends it.

## 2. Boundary detection, phone posteriorgrams, progress tracking (beyond cont12?)

**No new boundary or posteriorgram result.** No W214 successor, no new
causal boundary probe, and no phone-posteriorgram measurer appears in
W220–W230. Phone posteriors appear only as KD *targets*, where the news is
negative and methodological (§6): both natural temporal poolings destroy
the CTC spikes they are meant to carry.

**Progress tracking beyond cont12: none, and the monotone falsification
stands.** The only progression-adjacent post-W219 work is the System-1
typed head itself predicting cont12 continuation (W225 void → W230 null,
§5) — a binary continuation hazard, not a remaining-content tracker.
Explicitly: the round-1 falsification is **confirmed untouched, not
reopened**. W181's independent/monotone cumulative-hazard heads and W184's
cont12-anchored multi-horizon variant lost at every horizon (round 1 §3);
their stated reopening condition (~10× panel data, PLAN line 461:
"cont12-anchored redesign only at 10x data") is not met — the AMI panel is
still 3 meetings and the scale-up blocker is unchanged (Edinburgh mirror
503, no channel-separated CC-BY source,
[EVIDENCE_LEDGER.md](/Users/gabrielemastrapasqua/source/personal/pocket-duplex/research/EVIDENCE_LEDGER.md:456)).
No new hypothesis for a monotone head is stated anywhere in W220–W230, and
none should be re-proposed from this block. The §71b mirror (UPB-side,
§8) remains the live progress evidence on either side.

## 3. Codec latents as measurers / representation ceiling — the W220/W228 delta

**MEASURED-scoped — the lat32 ceiling, decomposed.** W220 (matched nested
subsets of 1,482 train items, te504 corpus micro-WER, hid384, REG recipe)
put Moonshine-v2 streaming emits far ahead of Mimi lat32 at every scale
(.705/.536/.443 vs .823/.753/.632 at 25/50/100%), with neither slope
plateauing and a small consistent REG effect (−.017 lat32 / −.008 emits),
confirming W210's memorisation confound as real but second-order
([results-wave220-scaling-matrix.md](/Users/gabrielemastrapasqua/source/personal/pocket-duplex/experiments/results-wave220-scaling-matrix.md:15)).
Two corrections govern citation. First, W226 rescoped the emit arm: W136
extraction used step=40 frames/window, giving 0.32–1.10 s lookahead, not
the receipt's "<80 ms delay-accounted" (banner, W220 line 3; W226 lines
29–39). Second, W220b's fixed-step (step=10, ~320–400 ms intrinsic delay)
re-extraction lands within .01 micro-WER of the buggy arm at every scale
(.446 vs .443 @100%), so the gap is **not** bug-driven
([results-wave220b-emits-fixed.md](/Users/gabrielemastrapasqua/source/personal/pocket-duplex/experiments/results-wave220b-emits-fixed.md:17)).
W228 then decomposes the bundle at matched delay (te504,
conversation-cluster bootstrap over 56 conversations): lat32 .630;
lat32+400 ms lookahead **.666** (+.036, CI [+.022,+.051] — lookahead
significantly *hurts*); emit_fixed .438 (−.193, CI [−.211,−.174]);
frontend-only features .826 (+.196, CI [+.177,+.217])
([results-wave228-lookahead-decomp.md](/Users/gabrielemastrapasqua/source/personal/pocket-duplex/experiments/results-wave228-lookahead-decomp.md:7)).
Lookahead-closed fraction of the emit gap: −0.19 (W228 line 14).

Transferable reading, scoped: at this scale the quantised 32-d latent is a
hard substrate ceiling for a from-scratch student, and the emits advantage
lives in the ASR-pretrained encoder layers — not the frontend, not the
delay budget, and not width alone (the representation+pretraining+dim
bundle inside "encoder layers" is explicitly not separated, W228 lines
25–29). For UPB this extends round 1 §5: any claim that a codec-latent
probe ceiling is a *measurer* ceiling must first survive the same
decomposition (frontend-only and matched-lookahead arms, cluster
bootstrap). Scope limits: single seed, subset-train (every-5th item),
EN dailytalk only, te504 is a reused development panel, item-level CI in
W220 understates width (56 conversations — W226 caveat; W228 uses the
cluster version). Maturity: **MEASURED-scoped**; the consequence PD draws
(encoder-function distillation *from* emits, not lat32 scaling) is a
queued direction, not a measured distillation (§6).

## 4. Revision handling (partial-transcript revision) — no post-W219 update

No post-W219 receipt extends revision handling. W218's chunked causal
decode + revision traces and W139's holdback-k stable prefix (round 1 §1)
remain the latest revision evidence on either side of this pass; no new
cadence, holdback, or revision-aware consumer was measured in W220–W230.
For a UPB verifier design the importable state is therefore unchanged:
k=1 tentative / k=2 committed two-tier consumption, with the ≥320 ms emit
delay priced in (round 1 §1, §9c.4). Any verifier that consumes streaming
partials must still budget that delay explicitly.

## 5. EOS / EOT / interruption / yield; System-1 conditioning; planned-vs-played; panel defect

**No new EOS threshold, EOT, barge or yield-splice receipt post-W219.**
The §71b-relevant delta is indirect, in three parts.

(a) **System-1 conditioning: VOID, then null after repair (MEASURED).**
W225 claimed action-context conditioning gains +.055 AUROC on cont12
(.844 vs .788 unconditioned, 3 seeds separated, 21k typed head,
~9 µs/frame) with a slight type-head cost (.817 vs .842)
([results-wave225-system1-head.md](/Users/gabrielemastrapasqua/source/personal/pocket-duplex/experiments/results-wave225-system1-head.md:16)).
W226 voided it: a parent-reproduced **zero-audio fitted lookup** (y_act
.794; +oracle bucket .855; +bucket+agent_active .861) exceeds the
conditioned GRU with no audio at all — the gain was oracle-onset leakage
through panel construction, and W225b's first-active-frame proxy hits the
same leak (W225 banner; W226 lines 12–20). The deployable salvage
(agent_active-only) was +.002, null. W230 reruns with the Neon repair
recipe (frame-0 excluded from loss/metrics, detector-energy onset instead
of annotated onset, zero-audio controls, t≥98 masked): lookup y_act .793
(no longer leaks: +detector-bucket .778), GRU unconditioned .809,
agent_active +.010, detector-bucket +.006 — both below the +.02 bar
([results-wave230-system1-fixed.md](/Users/gabrielemastrapasqua/source/personal/pocket-duplex/experiments/results-wave230-system1-fixed.md:9)).
Verdict: NeuDecide-style dynamic conditioning is **not supported for this
task/panel with causal inputs**; what survives from W225 is only the
typed-head latency/params accounting, and the untouched RES10 ensemble
candidate (its inputs never used onset buckets, W230 lines 29–31).
Transferable controls, now mandatory for any UPB conditioning/verifier
claim: zero-audio lookup baseline, detector-estimated (never annotated)
onset, and frame-0/label-edge exclusion.

(b) **Panel frame-0 label defect (new, MEASURED).** `w162`
`window_words_active` forces `user_active[0]=1` in 100% of train / 95.7%
of test non-ECHO episodes (0% ECHO) and `agent_active[0]=1` always
([EVIDENCE_LEDGER.md](/Users/gabrielemastrapasqua/source/personal/pocket-duplex/research/EVIDENCE_LEDGER.md:478)).
It voids W225/W225b's onset proxies and touches t=0 labels in all
AMI-panel waves (1/110 frames/episode — recorded as not material to
W177+ aggregate conclusions, W226 lines 47–52). UPB panels built by
windowed word-activity rules need the same t=0 audit before any
conditioning claim.

(c) **Planned-vs-played: no played-cursor revival.** No post-W219 receipt
implements a played cursor, a played-content tracker, or a
planned-vs-played separation mechanism; the round-1 finding (offered in
`UPB_TRANSFER.md:45-46`, never built) stands. The nearest post-W219
artefact is external and planned-side only: NeuTTS-Mini's event grammar
masks EOS until every *planned* text unit has emitted END, with explicit
GAP/DUR pause events and a length-proportional frame cap — with the
ASR-in-loop (played-content recognition) hypothesis explicitly refuted
for that system (W221 lines 59–77; transfer T221-2,
[UPB_TRANSFER.md](/Users/gabrielemastrapasqua/source/personal/pocket-duplex/research/UPB_TRANSFER.md:360)).
W226 adds the complementary caution for any agent-state conditioning:
`agent_active` on AMI is human speaker-A behaviour, not controller state,
so the legitimacy claim was retracted for that panel (W226 lines 17–19).
Round 1 §7's four-mechanism inventory (EOS / EOT / interruption / YIELD)
is otherwise unchanged by this block.

## 6. ASR distillation — W224/W229 invalid, W231 intact test still queued

This is the block's sharpest correction chain, and it supersedes round 1
§4's "staged/logit KD untested (W220 queue item 2)" in a specific way:
**the pooled-target form has now been tested twice and destroyed its own
targets both times; the intact-target form remains untested.**

- **W224 (FALSIFIED-as-executed, closure INVALID).** With W216's fixes
  applied (per-item KL normalisation so α_eff = configured, EN-47 masking,
  fw from raw pre-temperature blank), joint soft-KL at α_eff=0.5 scored
  .511 vs gold .471 (harm +.040) and staged pretrain→finetune .477 on
  te150 ([results-wave224-kd-fixed.md](/Users/gabrielemastrapasqua/source/personal/pocket-duplex/experiments/results-wave224-kd-fixed.md:14)).
  The receipt's "KD closed for this pairing" verdict was then retracted
  by W226: parent-verified collapsed PER of the (mean-pooled) targets vs
  gold is .970 with blank-argmax .986 — the targets were mush in both
  W216 and W224, so neither measured KD (W224 banner line 3; W226 lines
  21–28). The +.040 α-harm observation survives only as a measurement
  *about the corrupted target*.
- **W229 (MEASURED — pooling destroys spikes, by both schemes).** The
  spike-preserving retest used fp32 max-pooled posteriors (α=0.1/T=1
  joint and staged arms, te504): K1 .641 [−.015,+.010], K2 .657
  [−.003,+.029] vs A0 .644 — and its decisive preflight shows collapsed
  PER **0.972**, identical destruction to mean-pooling, because
  independently max-pooled blank (~0.99 in some frame of nearly every
  80 ms bin) wins after renormalisation
  ([results-wave229-kd-spike.md](/Users/gabrielemastrapasqua/source/personal/pocket-duplex/experiments/results-wave229-kd-spike.md:9)).
  Verdict as receipted: "KD-NOT-REAL applies to pooled-target KL only."
  Recorded lesson: any temporal pooling of CTC posteriors must pass a
  collapsed-PER-vs-gold preflight before training (W229 lines 25–28).
- **W231 (HYPOTHESIS/queued — first intact-target test, no receipt).**
  Scripted and launched in `fe09aa5`: fp32 teacher posteriors at native
  50 Hz, EN-47 masked per frame, student aux logits repeated ×4 to 50 Hz,
  α=0.1/T=1, collapsed-PER preflight required "« .97 to proceed"
  (`experiments/w231_kd_50hz.py` docstring lines 1–12). No results file
  exists at audit time and the script carries a one-line uncommitted
  indexing fix, so **no intact-target KD number exists yet on either
  side**. The W220 "gate" for distillation is therefore still open, but
  narrower than W219 left it: representation-side (encoder-function)
  distillation from emits is now PD's stated GPU priority (W228 lines
  34–38), while posterior-KL survives only in its unpooled form pending
  W231.

Also in this block, for completeness: W221 inventories Neuphonic
(below) — NeuDecide's shipped inference is whole-utterance with no
chunk/state API despite a streaming-pretrained encoder, abstention is
grammatical `[]` with admitted noise firing and no calibrated confidence,
and all weights are HF-gated (local token 403), blocking W222/W223
([results-wave221-neuphonic-inventory.md](/Users/gabrielemastrapasqua/source/personal/pocket-duplex/experiments/results-wave221-neuphonic-inventory.md:28)).
W226's nuances (config constants are README/HF-sourced; grammar
constrains names/keys, not values; encoder-graph causality unverifiable
while gated) govern citation of W221's stronger lines (W226 lines
40–46). Maturity: **MEASURED-inventory** (code-verified); no local
Neuphonic experiment exists.

## 7. Corrected values for W220–W231 (the post-W219 delta)

| wave | superseded headline | corrected surviving claim | maturity |
|---|---|---|---|
| W220 | emits <.80 ms delay-accounted, −.189 decisive | step=40 → 0.32–1.10 s lookahead; gap survives fixed step (W220b), bundle undecomposed until W228; item-CI understated (56 convs) | MEASURED-scoped |
| W220b | — | fixed-step emits within .01 of buggy at all scales (.446 vs .443 @100%); delay-accounted emits beat lat32 ~.19 | MEASURED (fixed) |
| W221 | NeuDecide streaming-pretrained ⇒ streaming | shipped inference whole-utterance, no chunk/state API; abstention unreliable; Mini grammar = planned-unit EOS masking, ASR-in-loop refuted; all weights gated 403, W222/W223 blocked | MEASURED-inventory |
| W224 | "KD closed, α=0.5 harms +.040" | closure INVALID: mean-pooled targets destroyed (collapsed PER .970); α-harm is about corrupted target | INVALID |
| W225/225b | conditioning +.055/+.069 cont12 | VOID: zero-audio oracle lookup .861 > GRU .844; aa-only +.002; onset proxy = frame-0 episode-class bit | VOID |
| W226 | — | dual adjudication; convergent next test = W228 decomposition; frame-0 panel defect recorded | process |
| W228 | emits gap = lookahead suspect | lat32+400 ms hurts (+.036); frontend-only +.196; encoder layers drive −.193 gap; lookahead exonerated | MEASURED-scoped |
| W229 | spike-preserving (max-pool) KD tested | max-pool also destroys targets (collapsed PER .972); K1/K2 vs A0 measure pooled-target KL only | MEASURED (method) |
| W230 | conditioning pending detector onset | repaired null: aa +.010 / detbk +.006 < +.02 bar; lookup no longer leaks (.778 < .793); typed-head accounting stands | MEASURED-scoped |
| W231 | — | unpooled 50 Hz intact-target KD scripted/launched, no receipt | HYPOTHESIS |

No wave in this block revisits boundary probes (W214 lineage), monotone
or multi-horizon hazards (W181/W184), revision/holdback (W139/W218),
RES10/RIR (W217 lineage), or EOS rendering (W180–W190 lineage). Those
round-1 falsifications and scoped positives are neither confirmed nor
weakened here — they are simply untouched, with panel scale unchanged.

## 8. Bidirectional transfer note (UPB-side draft)

Short form for adoption into the next UPB↔PD transfer sync. Round 1
§9a/§9b remains the base; this section adds only the post-W219 delta
plus the three UPB offers named for this pass.

**PD → UPB imports (new or sharpened post-W219, with maturity):**

1. **Collapsed-PER preflight for any pooled posterior target** (W229):
   before training on temporally pooled CTC posteriors, collapse the
   targets and score PER vs gold; both mean-pool (.970) and max-pool
   (.972) fail here because blank dominates most 80 ms bins. Any UPB
   posterior-KL or span-label distillation must pass this gate first.
   Maturity: **MEASURED-method** (two independent pooling schemes,
   parent-verified).
2. **Zero-audio lookup + detector-onset controls for conditioning
   claims** (W225→W230): a fitted lookup on panel metadata alone must
   not beat the conditioned model; onsets must be detector-estimated,
   never annotated; frame-0/label-edge rows excluded and reported.
   Maturity: **MEASURED-scoped** (AMI 3 meetings; controls are
   panel-side and portable as-is).
3. **Matched-lookahead decomposition protocol** (W228): lat32 vs
   lat32+400 ms vs emit_fixed vs frontend-only, conversation-cluster
   bootstrap, lookahead-closed fraction reported. Reusable verbatim
   before any UPB claim that a representation gap is (or is not) a
   delay effect. Maturity: **MEASURED-scoped method**.
4. **NeuTTS-Mini grammar pattern** (W221/T221-2): mask EOS until planned
   units complete; explicit GAP/DUR pause events with silent fill;
   length-proportional frame cap. A graceful-yield/duration-control
   shape over UPB phoneme units — planned-side only, explicitly *not*
   played-content verification. Maturity: **HYPOTHESIS** (external
   inventory, code-verified there; untested in UPB).
5. **Standing round-1 imports, unchanged by this block:** masked
   within-utterance scoring (W214b), K-surrender causality audits
   (W114/W146), holdback-k two-tier revision consumption (W139),
   first-fired eval contract (W161), pool-hygiene profile (W215),
   pseudo-gold frame labels (W102). See round 1 §9a items 1–10.

**UPB → PD offers (restated with post-W219 hooks):**

1. **§71b mechanism** ([S71B_READOUT_RECEIPT.md](/Users/gabrielemastrapasqua/source/personal/upb/reviews/20261222_neon_h1/S71B_READOUT_RECEIPT.md);
   [SUPERVISED_TRACK.md](/Users/gabrielemastrapasqua/source/personal/upb/docs/SUPERVISED_TRACK.md:3312)
   §71b): EOS behaves as content-plan completion × acoustic end —
   RATE_SLOW fires at warped completion (pure timer rejected),
   TRUNC_ONLY suppresses firing ~−10 logits far past original end
   (pure progress×silence rejected). Offer to PD: before retuning the
   eos∨cap hybrid or any System-1 successor on phrase-length regimes,
   run the same warp/truncation TF battery on PD generations to
   separate content-completion from elapsed-time effects; and treat
   Mini-style planned-unit EOS masking (§5c) as the planned-side
   complement, not a substitute for played-content evidence.
2. **S69-04 cautionary pattern for span pooling**
   ([ACOUSTIC_LEG_RECEIPT.md](/Users/gabrielemastrapasqua/source/personal/upb/reviews/20261223_a2acoustic/ACOUSTIC_LEG_RECEIPT.md:3)):
   lv60 segment-mean LDA collapsed because the median aligned vowel
   span is 1 frame (segment-mean ≡ centre-3). Post-W219 this is the
   same family as PD's own pooling failures (W216/W224/W229): pooling
   over collapsed or spike-dominated spans destroys the target.
   Offer: audit span-length/posterior-concentration distributions
   before any pooled measurer, and prefer peak-window features around
   the CTC peak over Viterbi-span means where spans collapse.
3. **decide69c gates** ([ACOUSTIC_LEG_RECEIPT.md](/Users/gabrielemastrapasqua/source/personal/upb/reviews/20261223_a2acoustic/ACOUSTIC_LEG_RECEIPT.md:65)
   §69c): effect floor ≥0.25·G_ac against the clean-anchor gap,
   muffling + norm-matched random-vector controls, non-target
   preservation, and CI-contains-zero = INCONCLUSIVE (equivalence-bound
   NEGATIVE only on a stated margin). Offer as the promotion-gate
   template for W231's intact-target KD read, for any encoder-function
   distillation spend justified by W228, and for any System-1 successor
   claiming conditioning gains — each would have caught its W224/W225
   predecessor at the gate PD's reviewers eventually applied by hand.

Explicit non-offers, confirmed by this pass: no monotone/multi-horizon
tracker to import in either direction (§2), and no played-cursor
mechanism to revive (§5c). If either project wants one, it needs the
~10×-data hypothesis stated fresh, not a reuse of the falsified forms.

## NOT verified

- No PD script, job or test was executed for this pass; every number
  above is a citation from a committed receipt, banner or living doc,
  not a reproduction. PD-side runtime state (queue, DGX, caches) was
  not inspected beyond the local git tree and file timestamps.
- W231: script read (docstring + committed body); its run output,
  preflight collapsed-PER, and the effect of the uncommitted one-line
  indexing fix were **not** verified — no receipt exists. The fix was
  observed via `git diff` only; whether the launched run used the old
  or new indexing is unknown.
- W222/W223: no receipts and no PLAN entries found by grep; the
  overnight report's "designs recorded" (line 298/350) could not be
  located in PLAN/STATE — recorded-place unverified.
- W227 exists as a script only; emit-cache contents
  (`/tmp/w137_emits_pooled.npz`, fixed-step extracts, W231 posterior
  cache) and all `/tmp` checkpoints were not inspected.
- W220/W224/W228/W229/W230 raw outputs (JSONL/tables behind receipts)
  not re-derived; bootstrap details taken as receipted (item-level in
  W220, cluster in W228). Single-seed scope taken as stated.
- Neuphonic code (`/tmp/neudecide_code`), HF gating (403 with the local
  token), NeuCodec/NeuTTS internals: taken from W221 as
  parent/subagent-verified there, with W226 nuances; not re-read here.
- AMI panel construction beyond the frame-0 ledger entry (line 478);
  raw audio, mirror-503 state, and W177+ aggregate sensitivity to the
  t=0 defect taken as receipted ("not material" is PD's recorded
  judgement, not re-measured).
- UPB-side items (§71b, S69-04, decide69c) taken from committed UPB
  receipts/docs as cited; their raw JSON/worker artifacts were not
  re-examined in this pass. Cross-project recommendations are import
  candidates requiring preregistration and calibration on the receiving
  side, not adopted results.
