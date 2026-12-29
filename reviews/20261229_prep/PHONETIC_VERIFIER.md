# Phonetic verifier beyond a closed inventory — Track-C design study (2026-12-29)

Status: **design study only, Mac-only, no implementation, no training run.**
This file feeds a Helium XHigh challenge; it changes nothing in the M-R2
ladder. The M-R2 v1 default stands (`reviews/20261229_mr2/MR2_PROTOCOL.md`):
phone-CTC emissions, OOV wildcard, downgraded label, Track-C composed
targets diagnostic-only. Every claim below is marked **MEASURED** (repo
fact, with source) or **HYPOTHESIS** (design inference, untested).

## 1. Question and non-goals

Can the G verifier (50 Hz emissions + known-text DP, `g50_dp.py`) certify
content whose phones were never in its training inventory — zero-shot
composed phones (new base×modifier combinations) and newly acquired
phones — by scoring articulatory features instead of a closed phone set?
Non-goals: delaying or re-opening M-R2 Tier-1/Tier-2 v1; changing any gate
threshold; per-language thresholds (protocol forbids them); giving native
`out_eos` any authority.

## 2. MEASURED repo facts

### 2.1 UPB's own feature registry (the only feature set this study uses)

- **MEASURED** (`upbn/phonetics_v2.py`, `upbn/schema_v3.py`, counted locally):
  106 base symbols in `BASES_V2` (75 consonants, 31 vowels); 105 distinct
  v3 vectors (sole collision `ɡ`/`g`, both velar voiced stop — harmless).
  Places (11): bilabial, labiodental, dental, alveolar, postalveolar,
  retroflex, palatal, velar, uvular, pharyngeal, glottal. Manners in
  `EVENT_NAMES` (9): stop, fricative, nasal, trill, tap, approximant,
  lateral, click, implosive (`affricate` is not an output: it is the
  two-phase composition stop→fricative in v3 events e1/e2, verified on
  `t͡ʃ`). Heights (7, encoded cumulatively `height_ge_*`), backness (3),
  plus `voiced`, `sibilant`, `round`, `rhotic_vowel` → **33 single-event
  binary features** (`EVENT_NAMES`).
- **MEASURED**: modifier registry = 33 names (`MODIFIER_NAMES`: 31
  secondary-articulation/quantity/voice-quality modifiers — `long`,
  `half_long`, `aspirated`, `breathy`, `labialized`, `palatalized`,
  `velarized`, `pharyngealized`, `ejective`, `prenasalized`, `nasalized`,
  `click_nasal`, … — plus `stress_primary`, `stress_secondary`).
  Tone lane = 15 dims (start/mid/end × Chao 1–5); v2 keeps start/end (10).
  Full v3 vector = **129 dims** (core 74 incl. 2×33 events, modifier 33,
  tone 15, state 6, unknown 1). The v2 vector is 87 dims.
- **MEASURED**: feature labels are **deterministically derivable from the
  IPA string alone** — `schema_v3.segment_feature_vector` / v2 equivalent
  parse each bundled segment (base + spacing/combining diacritics + tone
  marks + ties) into the vector above. No extra annotation is needed *if
  the frontend IPA is right*. Tone, length (`ː`→`long`) and stress marks
  live **inside the segment string** attached to their bearer segment
  (`segment_word` bundles them; stress attaches as prefix when
  `stress="attach"`). They are not separate streams.
- **MEASURED**: v3 `state_*` lane encodes per-language annotation status
  (known / unknown / inapplicable) for stress, tone, quantity. This is
  load-bearing for a verifier: a dimension the frontend did not annotate
  is UNKNOWN, not negative. Scoring it as negative manufactures false
  omissions (protocol already requires pinning the serving frontend,
  diacritics included, for exactly this reason).
- **MEASURED** (encoder, `upbn/encoder.py`): the *generator-side* segment
  inventory is corpus-built (`atomic_vocab` = attested segment strings
  plus stress-free keys; feature arms need no vocab at all and compose
  unseen base×modifier segments on the fly). A closed phone-CTC verifier
  therefore has P = attested-segment count of its training pools — a LAN
  number to pin with `inventory_hash` (already required by the protocol),
  not a constant of the schema. Bases alone would be 106 outputs.

### 2.2 What the DP consumes today (`reviews/20261229_arch/g50_dp.py`)

- **MEASURED**: emissions are a categorical log-prob vector of length
  P+1 (blank + phones); `_check_logp` enforces finite, ≤0, logsumexp
  ≤0.05 (normalization sanity, fail-closed). `_emit` is O(1): blank →
  `logp[0]`, phone k → `logp[1+target[k]]`. OOV phone → `max(logp[1:])`
  (wildcard: best other phone), plus one-time `kappa_oov` entry penalty;
  OOV slots must still be occupied ≥1 VAD-active subframe (backtrace
  occupancy guard) and success downgrades to
  `COMPLETE_PARTIAL_OOV_VERIFIED`.
- **MEASURED**: per-subframe cost is O(NS) constrained Viterbi + O(NS)
  Forward + O(NS) shadow track (NS=2L+1 states) plus the unconstrained
  competitor track O(P log P) (a sort for top-2). Protocol records the DP
  itself as negligible (~11 KB state) against the ~1.3M-param emission
  net. Any option that keeps `_emit` O(1)-ish preserves this; options
  that score a feature vector per phone state multiply the phone-state
  part by the active-feature count (see §4).
- **MEASURED** (protocol): emission net is frozen across phonetic
  acquisitions; retrained only when the inventory grows beyond its seen
  set, and any retrain forces full DP/VAD recalibration and receipt
  pinning (`verifier_ckpt_hash`, `inventory_hash`, `dp_config_hash`).
  Track-C composed targets run Tier-2 **diagnostic-only, never
  authoritative**.

### 2.3 Coverage gaps that bound any feature design

- **MEASURED** (`reviews/20261229_c3/ARABIC_AUDIT.md`): emphatics `sˤ/tˤ`
  occur in only 3/6 unique diagnostic texts; `dˤ`, `ðˤ`, `ɣ` occur 0/6;
  Arabic `used_ipa` carries **zero stress marks**; `ː` conflates long
  vowels and geminates (41 unique-text tokens, indistinguishable in the
  string); 3/6 texts undiacritised, so short vowels/length/emphatic
  readings were guessed by an unrecorded frontend; frontend provenance
  complete for **0/12** rows. No local recogniser may serve as emphatic
  ground truth (zipa-small and XLSR floors emit zero `ˤ`); human
  listening is the emphatic gate.
- **MEASURED** (`FINDINGS.md`, encoder side): in the anchor's training
  texts every consonant feature-value pair is carried mostly by ONE
  dominant phone (effective hosts 1.0–1.8); by the strict criterion **no
  consonant is a valid held-out composition cell** (20 vowels are); the
  emphatic+sibilant pair was absent from block C1. Coverage of pairs with
  balanced hosts is recorded as **necessary at most, not sufficient**.
  The verifier faces the *inverse* problem (audio→features), but the
  same inventory arithmetic applies: a feature seen on one host only may
  be learned as that host, not as the feature. No verifier-side
  measurement of this exists yet (**HYPOTHESIS** that it transfers).
- **MEASURED** (`FINDINGS.md`): held-out `zˤ` generated audio is decoded
  as its base `z`; switching the modifier on moves the **following
  vowel's** spectral centre by −158…−206 Hz to the real-emphatic value.
  I.e. the main acoustic cue of the `pharyngealized` modifier sits on
  the *neighbouring vowel*, not inside the consonant slot. A per-frame
  feature head trained with segment-aligned labels will see vowel frames
  labelled `pharyngealized=0` carrying the cue — label noise by
  construction, unless scoring accounts for spread (see §5.2). The same
  source warns the relevant instruments are fragile on generated/codec
  audio (`sˤ` probe fails on real speech; `q` recall collapses after
  Mimi round-trip while signal measures do not move).
- **MEASURED** (`docs/DONOR_ATLAS.md`, DEVELOPMENT-grade detectors):
  click *presence* AUC 0.84 (zu) / 0.89 (xh) but click *type/place*
  AUC 0.53–0.70 (not separable); labialised `zʷ|z` AUC 0.815 measured
  only before /a,i/ (context-dependent). Precedent: a coarse manner
  feature can be learnable while the fine place contrast carried by the
  same segment is not — exactly the emphatic/plain risk shape.

## 3. Verifier feature set (derived from UPB's registry, not invented)

Proposed scoring subsets, in increasing size. All counts are logit outputs
of the emission net (before the blank/VAD treatment in §5.1):

| subset | dims | contents | verifier use |
|---|---:|---|---|
| **F-core** (single event) | 33 | 11 place + 9 manner + voiced + sibilant + 6 cumulative height + 3 backness + round + rhotic_vowel (EVENT_NAMES) | base identity for simple segments |
| **F-mod** | 31 | MODIFIER_NAMES minus 2 stress dims | secondary articulation incl. pharyngealized, long |
| **F-tone** | 15 (or 10) | v3 tone lane (v2 start/end only) | vowel-bearer tones, masked when UNKNOWN |
| **F-full-v3** | 129 | core events ×2 (66) + segment flags (8) + F-mod + stress (2) + F-tone + state (6) + unknown (1) | what the encoder sees; **not** all verifier-scoreable (word_initial/final, state, punctuation are not acoustic identities) |

Two-phase segments (`t͡ʃ`, `a͡ɪ`) need both events scored (e1+e2 terms);
double articulations (`k͡p`) set two place bits in each event. A verifier
subset must state its handling explicitly — recommended: F-core scored
once for simple segments, e1+e2 summed for `two_phase` targets, and
`is_consonant/is_vowel` as two of the heads so DP phone states of the
wrong class are penalised. Stress dims are excluded from scoring by
default (frontend often does not annotate them; see §2.1 state lane) —
they remain available as masked diagnostics. This is a **design choice
(HYPOTHESIS)**, to be challenged by Helium (§9).

## 4. Options compared

Summary first (detail per option follows). "Outputs" = emission-net
logits per 50 Hz frame, excluding the separate VAD head the protocol
already mandates.

| aspect | (1) closed phone CTC (current v1) | (2) pure feature multi-label | (3) factorized base+modifier | (4) hybrid phone CTC + feature heads | (5) explicit unknown/abstention |
|---|---|---|---|---|---|
| outputs | P+1 (P≈106 bases; attested segments on LAN) | ~66–96 sigmoids + blank handling (§5.1) | 107 base-CTC + 31 mod + 15 tone ≈ 153 | P+1 + ~66 aux sigmoids | P+2 (UNK class) or P+1 + abstain gate |
| new composed phone | OOV wildcard only | scoreable, no new output | scoreable, no new output | phone side OOV; feature side diagnostic | UNK slot, occupancy only |
| new feature value | retrain + recalibrate | +1 head, retrain | +1 base row or +1 mod head | +1 aux head (diagnostic) | absorbed by UNK |
| DP change | none (shipped) | new emission adapter + new competitor track | emission adapter (sum of terms) | none if aux-only; adapter if in DP | small (UNK emission + floor) |
| certifies unseen identity? | **No** (by construction) | in principle, unproven | in principle, unproven | No (diagnostic only) | **No** (explicitly) |
| main risk | false omission on valid new phones | unnormalized scoring breaks LLR (§5.1); spread labels (§5.2) | weight calibration between terms; double-counting | aux heads ignored or over-trusted | UNK becomes a garbage sink hiding omissions |

### (1) Closed phoneme CTC — current v1

- **Training data:** licence-clean real + Mimi-roundtripped audio with
  serving-frontend IPA transcripts; standard CTC needs no frame labels.
  Feature labels are not needed, but the *transcript inventory* is the
  contract: rows containing segments outside P must be excluded or
  wildcarded at training time (the C2 pool builder already drops
  unmapped rows fail-closed — 35.7–36.5% of Arabic donor attempts were
  inventory-filtered out, `ARABIC_AUDIT.md` §3.1, which is also a
  warning that P built from one pool may censor the next language).
- **Generalization:** none for identity. A composed phone is OOV → wildcard
  + downgraded label (protocol-safe), or, if the serving frontend emits
  it as a seen segment string, it must have been in P. False-omission
  risk on valid zero-shot speech is contained by the diagnostic-only
  rule for Track-C, not solved.
- **Newly acquired phones:** retrain emission net (new row + data),
  full DP/VAD recalibration, new receipt hashes. Frozen otherwise.
- **DP cost:** shipped; `_emit` O(1).
- **Tier-1 interaction:** `oov_frac>0.25` → Tier-2 not authoritative,
  Tier-1 governs with Tier-1 label. This failover is the safety valve
  every other option must preserve (§6).

### (2) Pure articulatory-feature multi-label emissions

- **Outputs:** per-frame independent sigmoids for F-core (33) + F-mod
  (31) + F-tone (15) = 79, optionally ×2 events for two-phase targets
  (heads shared; target vector carries e1/e2 separately). Blank/VAD
  still required: either a CTC blank logit trained jointly, or
  frame-classifier emissions consumed by the same DP with blank =
  P(no phone this frame) from a separate head. **HYPOTHESIS:** a
  factorized-CTC variant (one CTC per feature group sharing the trunk)
  is cleaner than frame labels, because no trusted frame aligner exists
  for held-out phones (§7) — but then "emission per phone state" needs
  the adapter in §5.1 either way.
- **Training data:** feature targets derived deterministically from IPA
  via `segment_feature_vector` — zero new annotation, *conditional on
  frontend correctness*. UNKNOWN-state dims must be masked out of the
  loss per language (v3 state lane), never trained as negatives. This
  masking is where Arabic stress/tone and undiacritised-vowel errors
  enter: the derived labels inherit every frontend guess (§2.3).
- **Generalization:** the only option that can *in principle* certify a
  never-trained combination with no new output and no retrain — **if**
  each feature head learned the feature, not its dominant host (§2.3:
  effective hosts 1.0–1.8 in the anchor pool). Sum-of-Bernoulli-LLR
  scoring can also certify a phone whose one decisive feature (e.g.
  pharyngealized) is wrong, because 30+ correct bits outvote it. Any
  certification rule needs per-feature floors on the *contrastive* dims
  of the target (dims where the twin differs), not only a total score.
  **HYPOTHESIS, untested either way on the verifier side.**
- **Failure modes:** emphatic/plain twins differ in exactly one bit
  (`mod_pharyngealized`; verified locally on s/sˤ, t/tˤ, d/dˤ, ð/ðˤ).
  Whether that bit is acoustically learnable at 50 Hz from
  Mimi-roundtripped audio is unknown; the measured cue sits largely on
  the following vowel (§2.3), spreads beyond the slot, and the codec
  round-trip already degrades `q|k` place recall under an existing
  recogniser. Tone dims risk the same shape (voiced/height confusions).
  `long` scoring per frame confounds identity with duration, which CTC
  stay/blank already absorbs.
- **DP cost:** emission per phone state = sum over target-active dims
  of Bernoulli log-likelihood, O(F_active) ≈ 5–40 ops vs O(1) today;
  still negligible next to the emission net, but the DP's
  normalization check and unconstrained competitor track must be
  redesigned (§5.1) — that, not FLOPs, is the integration cost.
- **Retrain scope:** none for new combinations; +1 sigmoid head (and
  trunk fine-tune) only for a genuinely new feature *value*.

### (3) Factorized base-phone CTC + modifier heads

- **Outputs:** base CTC over 106 bases + blank (107, softmax) + 31
  modifier sigmoids + 15 tone sigmoids ≈ 153 logits. DP emission for
  target segment (base b, modifiers M, tone τ):
  `logp_base[b] + Σ_{m∈M} w_m · ll_m(1) + Σ_{m∉M} w_m · ll_m(0) [+ tone terms]`,
  with per-modifier weights `w_m` calibrated on dev (protocol: global
  constants, worst-language floors, locked before held-out eval).
- **Training data:** same IPA-derived labels as (2); base CTC supervises
  the base (modifier-stripped key), modifier heads supervise the bundled
  diacritics. Bases here are the 106 `BASES_V2` symbols, *not* attested
  segments — a smaller, schema-fixed inventory that does not censor
  pools the way (1)'s P can (see (1) pool-filter warning).
- **Generalization:** new base×modifier combos scoreable with no retrain
  when both parts are trained. Certification of the *modifier* on a new
  base is exactly the host-transfer question of §2.3 — measurable
  (§7), not assumable. Base identity for a new base (e.g. a place value
  with no trained host) still needs a new CTC row = partial retrain.
- **Failure modes:** double-counting (base CTC already encodes some
  modifier evidence implicitly; adding sigmoid terms double-rewards);
  weight `w_m` mis-calibration makes `pharyngealized` either decisive or
  decorative; negatives for absent modifiers on every frame dominate
  the loss unless class-weighted. All **HYPOTHESIS** until probed.
- **DP cost:** O(1 + |M| + tone dims) per phone state; needs the same
  adapter/competitor redesign as (2), but retains a normalized phone
  term so the unconstrained track can stay phone-based (§5.1).

### (4) Hybrid: phone CTC + feature heads as auxiliary LLR

- **Outputs:** (1)'s P+1 plus F-core+F-mod sigmoids (~64) sharing the
  trunk, trained as an auxiliary loss. Two sub-variants:
  **(4a) diagnostic-only** — DP unchanged; feature heads produce a
  per-slot diagnostic score logged with the receipt, never gating.
  **(4b) auxiliary-in-DP** — emission = `logp_phone + λ·feature_LLR`
  with small global λ; DP adapter needed, competitor track unchanged
  in kind.
- **Training data:** identical to (1) plus derived feature labels;
  masking as in (2). Cheapest option that *measures* feature learnability
  on the verifier trunk without touching authority — this is the
  recommended probe vehicle (§7).
- **Generalization/authority:** (4a) certifies nothing new (safe);
  (4b) still cannot certify an OOV phone's identity (phone term is
  wildcard) but can *refuse* better: a composed slot whose features
  contradict the target can block the PARTIAL label. **HYPOTHESIS:**
  refusal-only use may be the realistic first win.
- **Retrain scope:** phone side as (1); feature heads extend by +1 dim
  for new values, diagnostic-only until recalibrated.

### (5) Explicit unknown/abstention state (generalized wildcard)

- **Outputs:** (1) plus a trained UNK logit (P+2), or (1) with a
  per-frame abstention gate (max-probability / entropy threshold →
  frame counts as unknown rather than as its argmax phone).
- **Training data:** UNK trained on held-out-phone audio, codec hiss,
  breathy babble, quiet loops (the protocol's VAD negative regimes are
  the natural UNK curriculum, kept disjoint from VAD's job). Threshold
  variant needs only calibration data.
- **Semantics:** makes today's implicit wildcard explicit and
  *calibrated*: DP emission for an OOV/target-UNK slot = `logp_UNK`
  (floored), occupancy guard unchanged, label downgrade unchanged.
  Generalizes "OOV" from inventory-membership to per-slot evidence:
  a *seen* phone slot whose frames mostly abstain becomes unverified
  too (counted in `unverified_frac`, §6) instead of silently passing on
  argmax noise. This is the one option that strictly improves honesty
  without claiming new certification power.
- **Failure modes:** UNK as garbage sink (omitted phone acoustically
  matches "unknown" and latch passes on occupancy alone) — mitigated by
  keeping the occupancy guard, the `kappa_oov` entry cost, and the
  failover fraction; UNK rate must itself be gated on clean refs.
- **DP cost:** O(1); smallest change of all options.

## 5. Cross-cutting integration problems (apply to (2)/(3), partly (4b))

### 5.1 Normalization and the unconstrained competitor

The DP's LLR is `V* − U*`: constrained known-text path vs the best
unconstrained phone path. That competitor exists only because emissions
are a normalized categorical distribution over phones. Bernoulli feature
scores are unnormalized across phones: two different target phones get
incomparable totals, and "best unconstrained" has no definition without
an inventory to maximize over. Options that add feature terms to the DP
must therefore either (a) keep a normalized phone term for the
competitor (options 3/4b), or (b) redefine U* as the best path over the
*attested segment inventory scored through features* — which reintroduces
the closed inventory through the back door and still cannot represent
the held-out phone in U* (arguably correct: U* is the "any other phone"
alternative; but then a composed target can beat U* trivially whenever
its feature vector is unusual). `_check_logp`'s normalization sanity
check likewise needs a per-option replacement (finite + bounded
log-likelihood range). **This redesign, plus recalibration of
`kappa_skip`, latch floors and word-LLR floors, is the real cost of
(2)/(3) — not emission FLOPs.** A frame-level feature classifier also
still needs a blank semantics: babble/silence frames must score low on
*every* phone state, which independent sigmoids do not guarantee
(a hiss frame can fire `fricative`+`sibilant`); the separate VAD head
gates activity but not phone-blank competition.

### 5.2 Spread and label smearing

Emphasis spreads onto neighbouring segments (MEASURED, §2.3); nasalisation,
labialisation and length plausibly do too (**HYPOTHESIS** per feature).
Segment-aligned feature labels are then wrong on the very frames that
carry the cue. Mitigations to be tested, in order of invasiveness:
score modifier dims only on transition frames (the blank between slots);
smear modifier labels ±1 slot at training; or drop `pharyngealized`
from DP scoring and keep it diagnostic until a spread model exists.
Any of these changes what "the feature head learned" means and must be
ablated in the probe (§7) rather than assumed.

### 5.3 Tone, length, stress confounds

- **Tone** lives on vowel bearers as 1–5 level/contour marks. At 50 Hz
  log-mel, F0 is visible only indirectly (harmonic spacing); whether
  tone_start/end heads can separate 5 levels after Mimi round-trip is
  unmeasured. Mask tone dims wherever the language profile says UNKNOWN.
- **Length** `ː` is one symbol for long vowels and geminate consonants
  in Arabic labels (MEASURED conflation). Scoring `long` per frame
  double-counts duration already modeled by CTC stay transitions; the
  DP's geminate invariant (identical adjacent phones must pass through
  blank) is the existing guard and must not be weakened by a length head.
- **Stress** is unannotated in the Arabic diagnostic set (0 marks) and
  profile-UNKNOWN for most languages; scoring it certifies frontend
  guesses. Excluded from scoring by default (§3).

## 6. Abstention semantics in controller terms (binding for all options)

Unknown content must never silently become certified. Generalizing the
protocol's OOV rule, define per-slot status from evidence, then map to
existing controller labels — no new success label may read as full
verification:

| slot evidence | slot status | counts toward |
|---|---|---|
| phone in seen set, DP occupies it, LLR floors pass | VERIFIED-SEEN | `COMPLETE_VERIFIED` eligibility |
| phone unseen/composed, feature score (if any) passes its calibrated floor, occupied ≥1 VAD-active subframe | VERIFIED-FEATURE (identity claimed by features only) | `unverified_frac` unless/until §7 promotes it |
| unseen, wildcard/UNK only, occupied | OCCUPIED-UNVERIFIED (identity explicitly not claimed) | `unverified_frac` |
| any slot unoccupied, or contrastive-feature floor failed, or abstention-dominated | FAILED slot → latch blocked | `FAILED_OMISSION` via tail timeout (existing path) |

Controller mapping (protocol constants unchanged: failover fraction
0.25, config-owned):

- `unverified_frac == 0` and latch conditions met →
  `COMPLETE_VERIFIED` (unchanged meaning: every slot phone-verified).
- `0 < unverified_frac ≤ 0.25` and latch met →
  `COMPLETE_PARTIAL_OOV_VERIFIED` today; under (2)/(3) the label must
  distinguish provenance, e.g. `COMPLETE_PARTIAL_FEATURE_VERIFIED`
  ("non-feature slots verified; feature slots occupied and
  feature-scored, identity UNVERIFIED pending promotion gate"), with
  `verifier_ckpt_hash` + `inventory_hash` + feature-set version in the
  receipt. It is a **partial** success, never merged into the
  `COMPLETE_VERIFIED` rate.
- `unverified_frac > 0.25` → Tier-2 not authoritative (existing
  failover): Tier-1 governs and the utterance carries the Tier-1 label
  (`COMPLETE_PROGRESS_RMS` etc.), Tier-2 state retained as diagnostic
  evidence only. Feature evidence does **not** raise this fraction's
  allowance until the §7 gate passes on held-out data.
- Tier-1 also uncertain/babbling → existing explicit failures
  (`FAILED_UNCERTAIN_END`, `FAILED_BABBLE`, …). A feature-verified slot
  never overrides a Tier-1 babble guard.
- Track-C composed targets remain diagnostic-only in Tier-2 until a
  promotion decision recalibrates the ladder (protocol rule; this study
  does not pre-empt it).

## 7. Smallest decisive experiment (probe before any DP change)

Question: can feature heads trained on *other hosts* recognize the
contrastive feature on a held-out host, on Mimi-roundtripped audio, well
enough to ever certify — and does that beat the wildcard baseline?
This is option (4a) as a measurement vehicle: no DP change, no authority.

**Data (LAN CPU, existing licence-clean pools; no new recording, no GPU
training):** donor/replay pools with serving-frontend IPA already on the
workers, in two matched conditions per clip: clean real audio and
Mimi-roundtripped audio (CPU encode/decode batch). Frame/segment
alignment taken from the pools' existing alignments where present;
otherwise from a phone-CTC aligner trained on seen phones only, with
held-out-host segments aligned by the wildcard — the circularity risk is
named and bounded by also evaluating on *segment classification* (below),
which needs only clip-level segment identity, not frames.

**Host-balanced holdout cells** (the §2.3 lesson: one-host features do
not compose): pick modifiers with ≥2 trainable hosts and ≥1 held-out
host, e.g. `pharyngealized` (train sˤ+dˤ, test tˤ+ðˤ, and the reverse
split), `labialized` (kʷ/gʷ/sʷ/zʷ rotations), `aspirated` (pʰ/tʰ/kʰ
rotations), `long` vowels, `nasalized` vowels. Plus a place cell
(`q|k` uvular/velar on roundtripped vs clean) and a click-presence cell
as calibration anchors with known DEVELOPMENT-grade precedents.
Each cell: twin pairs (base vs base+modifier) in matched contexts from
the same speakers where pools allow.

**Models (matched, frozen features):** per-frame log-mel features from
the same frozen front-end for all arms; (i) closed phone classifier
(seen segments only — the (1) baseline, wildcard on held-out hosts);
(ii) feature probes: logistic/linear heads for F-core+F-mod trained on
train hosts only. Same train clips, same speakers split by host, same
threshold calibration on a dev split of train hosts.

**Metrics (pre-registered before running):** per contrastive feature:
AUROC on held-out host; twin recall at false-alarm ≤0.05 (target token
called modified) **and** twin false alarm (plain called modified) —
both numbers, per protocol rule 2; segment-classification accuracy of
feature-decoded phone (argmax over inventory scored by features) vs
wildcard occupancy baseline; clean-vs-roundtripped delta per cell.
Secondary (only if primary passes): DP-level false-certify rate —
composed-target utterances with a deleted/wrong modifier slot must not
latch PARTIAL at a rate above the (1) wildcard baseline.

**Kill criteria (proposed, owner freezes before the run):**

- `pharyngealized` held-out-host AUROC < 0.80, or twin recall@FA5% < 0.60
  on roundtripped audio → pure/factorized feature certification is dead
  for emphatics; fall back to (1)+(5) with human-listening emphatic gate.
- Feature probe ≤ wildcard baseline on held-out hosts (CI includes 0) →
  no compositional gain; stop at (4a) diagnostics.
- Clean→roundtripped AUROC drop > 0.10 on any primary cell → verifier
  must train on roundtripped audio for that feature (cost note, not a
  kill of the idea; a kill of clean-trained probes).
- Any cell where the probe certifies the *wrong twin* above the FA
  budget → per-feature floors (see (2)) are mandatory in any DP design.

**Cost:** 0 GPU-hours for probes + round-trip (CPU batch on a worker via
`$STAGE/cpu.sh`); optional TTS-generated composed panel ≤0.5 GPU-h only
if real held-out-host clips are too sparse — real audio preferred.
Output: a receipt per cell (hosts, speakers, counts, AUROCs with CIs,
clean/roundtripped split) — no verifier checkpoint is promoted by this
experiment; it only decides whether (3) enters the ladder as a
diagnostic DP variant.

## 8. Schema sketch (interface only, no implementation)

```text
EmissionModel (per 50 Hz subframe, causal, from waveform log-mel + VAD head)
  phone_logp:   float[P+1]          # blank + seen phones (options 1,3,4,5)
  feature_logit: float[F]           # F-core+F-mod[+F-tone], masked by profile
  unk_logp:     float               # option 5 trained abstention evidence
  inventory_hash, feature_set_version, verifier_ckpt_hash   # receipt pinning

DP adapter (per target segment: base_id, modifier_mask, tone, oov_flag)
  emit(state) = phone_logp[target]                      # (1)(4a)(5): unchanged
              = phone_logp[base] + Σ w_m·ll_m(target_m) # (3)
              = Σ Bernoulli-LL(target_vector)           # (2): needs new U*
  contrastive_floor(slot) = min over twin-differing dims of margin  # (2)(3) certification guard
```

## 9. Recommendation and questions for Helium

**Recommendation (HYPOTHESIS until §7 returns):** keep (1) as M-R2 v1
authority unchanged; add (5)'s explicit UNK/abstention accounting as the
first hardening step (strictly more honest, no new claims); run §7 as
option (4a) diagnostics to decide whether (3) earns a diagnostic DP
variant on Track-C. Treat (2) pure-feature certification as unjustified
until §7 passes on held-out hosts *and* the §5.1 competitor redesign is
specified. Feature scoring must never raise the 0.25 failover allowance
by assertion.

**Explicit questions for the Helium XHigh challenge:**

1. §5.1: is keeping a normalized phone term for U* (option 3) sufficient,
   or does any feature term in the emission invalidate the V*−U* LLR
   semantics (incl. `llr_win`/word floors) in a way that needs a new
   competitor definition? Propose the exact U* for (2) if you defend it.
2. §5.2: label smearing vs transition-only scoring for spread features
   (pharyngealized measured on the following vowel) — which does the DP
   geometry actually support, given blank states sit between slots?
3. §3 subset: is excluding stress from scoring right, and should
   `is_consonant/is_vowel`/`two_phase` be scored dims or structural?
   Should F-tone be 15 (v3) or 10 (v2 start/end) for a 50 Hz log-mel net?
4. (2): per-feature certification floors on contrastive dims — how to
   calibrate globally (no per-language thresholds) across features with
   wildly different base rates, without the floors becoming per-language
   thresholds in disguise?
5. §7: are the proposed kill thresholds (AUROC 0.80, recall@FA5% 0.60,
   roundtrip drop 0.10) the right falsifiers, and is segment
   classification (no frames) a valid decisive level, or must the probe
   be frame-level from the start despite the aligner circularity?
6. §6: is `COMPLETE_PARTIAL_FEATURE_VERIFIED` the right provenance label,
   and should feature-verified slots count toward `unverified_frac` at
   all before promotion — or is there a defensible partial-credit
   semantics that still cannot move the failover fraction?
7. Does (5)'s trained UNK risk becoming the garbage sink the protocol
   removed by separating VAD (no SIL/GARBAGE in CTC)? Specify the guard.
8. Inventory P for (1): attested segments vs 106 bases — which does the
   pool-filter evidence (see (1)) argue for, given a new language's rows
   must not be censored by the verifier's P?

## 10. NOT verified

- No trained verifier of any option exists; all learnability claims
  above are HYPOTHESIS except the cited MEASURED precedents (§2).
- Exact P (attested segment count) for a LAN verifier pool: not counted
  (needs worker pools); 106 is the schema base count only.
- Whether the `pharyngealized` bit is learnable at 50 Hz from
  Mimi-roundtripped log-mel: unknown; §7 is the test, human listening
  remains the emphatic gate until then.
- DP redesign for (2)/(3) (§5.1) and its recalibration cost: sketched,
  not prototyped.
- Tone-head learnability from log-mel at 50 Hz: unmeasured.
- This study read no worker-side pool files and ran no audio; counts in
  §2.1/§2.3 were recomputed locally from `upbn/` sources and cited
  receipts only.



---

## Addendum (coordinator, 2026-12-29) — Helium XHigh challenge

Independent review: `reviews/20261229_prep/helium/HELIUM_ANSWER.txt`
(27,635 B, marker-confirmed, read-only). Verdict: **NO GO** for
feature-based certification implementation; M-R2 v1 (closed `P+1`
softmax + VAD) unchanged through Stages 0–3. Load-bearing corrections
to this document:

1. **Feature certification of unseen phones: NO as certification.**
   Marginal feature presence is strictly weaker than joint segmental
   identity, and emphatic/plain twins differ in exactly one bit —
   30+ agreeing bits outvote the decisive one without contrastive
   joint gating. Any pre-promotion label must be
   `COMPLETE_PARTIAL_FEATURE_SCORED` inside `unverified_frac`.
2. **`U*` competitor (§5.1 of this doc) incoherent as written.**
   Bernoulli-sum `V*` vs base-only `U*` compares incomparable
   likelihood spaces (strict negative bias ∝ modifier entropy).
   Only coherent redesign: blank factor × mutually-exclusive
   categorical softmax heads per orthogonal group (place/manner/
   height/backness/voicing/rounding), with per-slot contrastive
   floors. Keep `F-tone=0`, structural dims (`is_consonant`,
   `two_phase`) unscored.
3. **Emphasis scoring must be post-alignment.** The pharyngealization
   cue lives on the FOLLOWING vowel (−158…−206 Hz measured); no
   segment-aligned 50 Hz labeling can localize it. Score spread
   modifiers on committed `(k, k+1)` pairs via `timestamps()` —
   zero mutation to frame emissions. Expected added latency
   ~80–350 ms for that slot decision.
4. **§7 probe as drafted: unrunnable cells + leakage.** Revised
   decisive probe (0 GPU-h, LAN CPU, downstream of the Stage-3
   Mimi-RT cache): 3 cells only — voiced stops (positive ceiling),
   `fr` nasalized vowels, `kab` pharyngealized with orthogonal
   host holdout `{tˤ, zˤ} ↔ {sˤ, ðˤ}` + leave-one-host-out, medial
   CV matched on following vowel. Plain-base forced alignment
   (strip modifiers both sides). Windows W0 (C slot), W1
   (following vowel +100 ms), W2 ([C,V] concat, linear AND MLP).
   Falsifiers: F1 spread (`W1−W0` AUROC CI-lo > 0 bans
   frame-aligned emphatic heads); F2 paradigm (W2-MLP AUROC CI-hi
   < 0.70 while ceilings pass → STOP); F3 shortcut (plain-vs-plain
   AUC > 0.65 → INCONCLUSIVE-confounded). Reconcile the `sˤ`
   calibration contradiction (DONOR_ATLAS layer-3 `.928` vs
   FINDINGS "probe fails on real speech") before using `sˤ`.
5. **UNK hardening order:** untrained abstention gate (max-prob/
   entropy floor on `P+1`) FIRST after Stage-3 baseline; trained
   UNK only on VAD=1 held-out speech, never on hiss/babble.
6. **Two g50_dp.py bugs found by Helium, FIXED by coordinator**
   (with regression tests in `tests/test_arch_prototypes.py`):
   OOV occupancy now requires a VAD-active subframe; `_word_llrs`
   skips the pre-frame initial state and honors the 8192-frame
   truncation offset (`_llr_at`).

Track C remains optional research behind Stage 3; it does not
delay the M-R2 ladder.
