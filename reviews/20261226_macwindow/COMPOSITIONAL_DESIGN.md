# Compositionality design — next LAN window (2026-12-26, Mac-only design)

Status: DESIGN ONLY. No SSH/DGX/network access was used; no job queued.
Local evidence base: `reviews/20261225_phonetic/KA_DOSE_READOUT_V1.md`,
`PREREG_V2.md`, `PREREG_DRAFT.md`, `SELECTION.md`, `ATLAS.md`,
`AMHARIC_PREP.md`, `ka_readout.py`, `readout_*.json` (parent, donor
100/250/500/1000, FS0 100–1000, FS0AR-1000, AR2-1000),
`upbn/phonetics_v2.py`, `upbn/schema_v3.py`, `upbn/encoder.py`.
Bounds/Fisher numbers below are computed locally by
`ka_manski_bounds.py` (same directory; output in Appendix A).
No checkpoint, wav, or per-token score exists on this Mac — every
LAN-side item is labelled as such.

## 0. Where the evidence stands (claim ceilings, binding)

Last night's screen (`KA_DOSE_READOUT_V1.md`) is a **screen result**:

- At D1000, aligned-token EJ recall points: lab .625 (10/16), vel .500 (7/14),
  vs parent .062/.143 and FS0-1000 .188/.071. Δ-vs-FS0 points +.437/+.429
  meet the preregistered point threshold; the **CI-lo ≥ +.20 leg is NOT
  established** (no paired sentence-cluster bootstrap exists; Wilson CIs
  overlap; new Fisher token-level p=.029 lab / .033 vel is supportive
  only and does not substitute — Appendix A).
- **Manski bounds (new, Appendix A):** at density s=1 the full-panel
  D1000 recall bounds are lab [.356,.786], vel [.285,.715], and the
  independent-worst-case Δ bounds are lab [−.181,+.679], vel [−.186,+.674]
  — they include zero. Under the stated density assumption the donor
  effect is **not** worst-case-proven over the 43% unaligned items.
- Coverage 0.57 (57/100 items aligned; `ka_readout.py:191-192`), identical
  token counts at every dose (paired aligned set, asserted in script).
- Single pseudo-speaker panel (`female_dev`, prompt≠target rotation;
  `ka_panel_build.py:64-65`): speaker generalisation **untested**.
- Letter-route IPA (deterministic Mkhedruli), **not** MIT-frontend output.
- Coronal tʼ: exploratory only (codec-tier measurer below gates).
- H2 in registered form (§62 dual-bulk): **NOT TESTED**. Diagnostics only:
  PT/DE/ES retention intact at D1000 (100-item panels), AR degrades
  donor-specifically and dose-monotonically (median ΔPER +.062 @1000,
  vowel-dominant excess, not a pharyngeal-space story). EOS diagnostic:
  no cap breach at D1000.
- Parent velar ASP-FA .508 collapses to ≤.08 from D100 (donor), FS0 stays
  .35–.43: descriptor suppression is donor-attributable at point level.

Nothing below promotes, weakens, or re-reads these verdicts. Gates are
copied from PREREG_V2 (binding) with PREREG_DRAFT §3/§5 forms where V2
defers to them. A failed gate closes its hypothesis for the tested form.

## 1. Four hypotheses — kept distinct

| # | hypothesis | one-line claim | what would falsify it (tested form) |
|---|---|---|---|
| H1 | Donor-host memorisation | Trained hosts (pʼ, kʼ) in trained contexts are realised above parent/FS0 | FS0 matches donor; or recall ≤ parent on trained hosts |
| H2 | Shared trait acquisition | The glottalic modifier is realised as a trait across trained hosts **and untrained contexts of those hosts** | H1 passes but held-out contexts of trained hosts stay at parent level |
| H3 | Compositional transfer | The modifier composes onto a **never-trained host** (held-out place/context/language frame), base identity intact | Held-out host realised as plain twin (kʼ→k) or as affricate-neighbour template win |
| H4 | Reduced acquisition cost later | A checkpoint carrying the trait needs **strictly fewer steps** to reach criterion on a new host/language than the parent | Equal dose-to-criterion (ka-line vs parent, matched) |

H1 is the only hypothesis last night's data speaks to, and only at
point level. H2 is partially suggested (two places, trained contexts,
primary contexts only) but its context leg is untested. H3 was
explicitly deferred in PREREG_V2 ("with lab+vel both trained, no
held-out place remains") — the LOHO arm below re-opens it by design.
H4 (the PLAN §0 "acquire cheaply next time" claim) has no measurement
at all yet. Memorisation (H1-only success) is a legitimate negative
for compositionality, not a failure of the screen.

## 2. IPA representation audit (verified in code on this Mac)

### 2.1 How ʼ is tokenised today

- `upbn/phonetics_v2.py:39`: `SPACING_MODIFIERS["ʼ"] = "ejective"`.
  Unless listed in `sequential_modifiers`, ʼ **attaches to the preceding
  segment** (`segment_word`, lines 243–253): `pʼ`, `kʼ`, `tʼ` are each
  **one segment**, not base+modifier tokens.
- `upbn/schema_v3.py:42-49,56-62`: `ejective` ∈ `MODIFIER_NAMES`;
  feature `mod_ejective` sits in the **modifier lane** (dims 74–107 of
  129; `mod_ejective` index 83, lane-offset 9 — recomputed locally).
  Segmentation is shared v2 (`feature_version=2` via
  `EncoderConfig.segmenter`, `upbn/encoder.py:126-128`).
- Verified by execution (pure Python, this Mac): `p` vs `pʼ` differ by
  exactly one feature (`mod_ejective`); likewise `k/kʼ`, `t/tʼ`;
  `pʰ` differs by `mod_aspirated` instead. Place/manner/voicing core
  events are identical within each pair. So the IPA **toggle is a
  one-bit intervention** — the cleanest causal handle available.
- Affricate caveat: tied `t͡sʼ`/`t͡ʃʼ` are single two-phase segments
  with `mod_ejective`; **untied** `tsʼ` splits into `t` + `sʼ`.
  Any LAN panel builder must use the tied spelling for affricate
  hosts or it silently changes the segment inventory.
- Hull exposure before ka: `mod_ejective` seen only on affricates
  (73 tokens, `ATLAS.md` §1) — stop hosts are the new composition.

### 2.2 The gated modifier lane (`hybrid_v3`, `upbn/encoder.py:184-196,444-448`)

```
core  = additive(x_without_modifier_lane)              # Linear(129-33=96 → 256)
gate  = sigmoid(mod_gate(core)) * x_modifier_lane      # per-modifier gating
h     = core + mod_scale * (gate @ modifier) + inter   # inter: low-rank residual,
                                                       # dropped per segment in training (p=0.3)
```

Tensors a LAN genealogy script will find (names from construction;
**actual checkpoint key names unverified — enumerate `state_dict`
keys on the worker before trusting any of them**; EMA weights primary):

| tensor | shape (d_enc=256, rank=32) | role |
|---|---|---|
| `encoder.modifier` | (33, 256) | one vector per modifier; row 9 (0-based in lane) = ejective |
| `encoder.mod_gate.weight` `.bias` | (33, 256), (33,) | gate per modifier; init W=0, b=2.0 (sigmoid≈.88) |
| `encoder.mod_scale` | scalar | lane gain |
| `encoder.additive.weight` | (256, 96) | core-event projection (typed-boundary mode widens input; verify) |
| `encoder.inter_in.weight` / `inter_out.weight` | (32, 129), (256, 32) | interaction residual — where host-specific memorisation can hide |

### 2.3 LAN-side genealogy analyses (design; none run — no checkpoints here)

1. **Delta geometry per save.** For parent → donor{100,250,500,1000} and
   FS0-1000: Δnorm and cosine of the ejective row vs the `aspirated`
   row (twin control) and `long`/`pharyngealized` rows (distant
   controls); same for `mod_gate` row/bias. Trait learning predicts a
   specific, large ejective-row move; drift predicts generic movement
   shared with FS0. Saves are checkpoints along one constant-LR
   trajectory (PREREG_V2 caveat) — genealogy is dose-ordered, not
   independent-seed evidence.
2. **Host/modifier subspace decomposition.** At the encoder front,
   decompose each segment vector into core + gated-modifier +
   interaction terms. Compute the modifier contribution
   `c(host) = mod_scale · gate_ej(core(host)) · modifier[ej]` for
   pʼ/kʼ/tʼ/t͡sʼ and the interaction difference `inter(ej)−inter(plain)`
   per host. Memorisation predicts the dose effect rides the
   interaction term host-by-host; a shared trait predicts aligned
   `c(host)` directions (cross-host cosine ↑ parent→donor1000, FS0-flat).
3. **Causal lane ablation (LAN, inference-only).** Zero the ejective
   gate row (and separately the ejective modifier row) at generation
   on donor1000: probe EJ recall must collapse toward FS0 levels while
   ASP/VOI behaviour is unchanged. No collapse ⇒ the lane is not the
   causal site, whatever the geometry shows. This is the encoder-side
   twin of the IPA-toggle test in §3.4.

## 3. Experiment design for the next LAN window

Common contract for every training arm below (copied, not re-derived):
parent D3a@3000 seed 23 EMA (sha re-hashed on worker), `acquire3` joint
scope, donor-share 0.25, twin-weight 0, VELDIST8-equivalent
(λ_vel=1.0, anchor-eos 0.01), flow-batch-multiplier 4, constant LR,
saves 100/250/500/1000, replay pool identical to D3a, FS0 control
(donor-share 0) at matched dose/seed/parent, parent zero-shot on the
same panels/prompts/gen-seeds. Queue governance, budget guard
COMPLETE, SHA-256 receipts on both workers, readout **on a worker**,
and per-token dump (§6) are preconditions of every stage. Dose rules
are PREREG_DRAFT §3 (verbatim forms in §4.2); no stage extends past
1000 steps except the single §3 EXTEND exception.

Power prerequisite (Stage 0 output, before any training is queued):
last night's panels have 14–16 aligned EJ tokens/place (Wilson
half-width ≈.25) — too small for the CI-lo leg at any plausible point
delta. Stage 0 must compute, from the per-token dump variance, the
panel size whose expected cluster-bootstrap CI half-width ≤.10, and
build the next panels to it (target: ≥40 aligned EJ tokens/place;
PREREG_DRAFT §9.4's <100-target-token do-not-run line is for the full
screen, but the same arithmetic binds here). If the ka dev pool cannot
supply that many held-out-context/held-out-place tokens, the arm is
**not queued** and the blocker is recorded — not averaged away.

### 3.1 Stage 0 — CPU, 0 GPU-h (unblocks everything)

1. Retrofit the readout extractor to emit the per-token dump (§6) and
   re-score the **existing** `KAEG/*` wavs (parent, donor, FS0): paired
   sentence-cluster bootstrap for Δ-vs-FS0 at every dose/place. This
   settles whether last night's H1 point-pass also passes its CI leg —
   no new training, no new generations.
2. Embedding genealogy script (§2.3.1–2) over parent/donor/FS0 saves.
3. Amharic measurer build (CPU): receipted fidel table (letter-route,
   labelled; eSpeak `-v am` collapses ejectives — unusable for the
   trait, `AMHARIC_PREP.md`), token extraction on real speech with
   real speaker-disjoint splits, per-place probe validation incl.
   codec round-trip tier. Amharic ejectives are coronal only
   (ጠ tʼ 12,368 tok; ጸ/ፀ tsʼ; ጰ pʼ n=4 — no labial/velar gate possible).
   No Amharic readout claim exists until this passes the ka gates.
4. Context census of the ka donor/dev pools: token counts by
   (place × position × following vowel) to fix the held-out-context
   cells of §3.3 and the LOHO slice of §3.2, receipted before use.

### 3.2 H3 primary — leave-one-host-out (velar out)

- **Arm LOHO-vel:** donor slice = ka rows containing pʼ/tʼ/t͡sʼ/t͡ʃʼ
  EJ tokens with **every row containing a `kʼ` segment excluded**
  (row-level exclusion, `apply_compositional_holdout` semantics in
  `upbn/phonetics_v2.py:463-488`; qʼ rows, if any exist in the slice,
  are excluded too and counted — census is Stage-0 item 4). Natural
  EJ:ASP:VOI ratio otherwise; no enrichment (rejected a priori in
  the ka screen). 1000 steps, saves as common contract.
- **Matched controls:** parent zero-shot and FS0-LOHO (replay-only is
  identical to FS0 — run once, reuse) on the **kʼ panel**: ≥ the
  Stage-0-sized count of held-out kʼ tokens (intervocalic+initial
  primary cells first) plus kʰ/k twins, from dev rows never trained.
- **Licence to read H3:** trained places must pass the H1 gate form
  (§4.1) in the same arm; if pʼ fails, the arm is INCONCLUSIVE for
  transfer, not negative. Reverse LOHO-lab (pʼ out) is a second,
  separately-gated arm only if LOHO-vel passes — no parallel
  multiplicity shopping.
- **Prediction fork:** PASS ⇒ modifier composes velarward (H3).
  kʼ realised as plain kʰ/k ⇒ place templates win, composition
  falsified for this form (cf. held-out q→k NEGATIVE, `ATLAS.md` §2).
  kʼ realised as affricate-like ⇒ worst-neighbour fail (§4.1).

### 3.3 H2 — held-out contexts of trained hosts

- **Arm CTX:** donor slice filtered to primary contexts only
  (intervocalic + word-initial before a vowel — the cells the current
  readout scores, `ka_readout.py:21,177-180`); all word-final,
  pre-consonantal/post-consonantal and cluster-context EJ rows
  excluded from training. Full donor (all places) otherwise.
- **Readout:** H1 gate form per place on the **held-out contexts
  only**, with primary-context cells in the same panel as the
  within-arm positive control. H2 passes iff held-out contexts pass
  the same form; primary-pass + held-out-fail = context memorisation
  (H1-only reading), reported as such.
- Note the asymmetry: if the Stage-0 census shows Georgian EJ tokens
  are (near-)absent in some candidate context, that cell is dropped
  before training, not after — phonotactics are part of the design.

### 3.4 Causal IPA-toggle battery (generation-only, on existing checkpoints)

Cheap generations on parent / FS0-1000 / donor1000 (and LOHO-vel when
it exists), identical prompt/text-frame/gen-seed, IPA differing in
exactly one bit per pair:

1. **Identity toggle:** `…pʼ…` ↔ `…p…` (and kʰ spelling of the plain
   twin, since ka plain voiceless is aspirated: `kʼ ↔ kʰ`).
   PREREG_V2 falsifier: null toggle ⇒ prompt copying, close the claim.
2. **Wrong-modifier toggles:** `kʼ → kʰ` (aspirated), `kʼ → kʷ`
   (labialized), `kʼ → kː` (long). Ejective probe score must fall to
   the corresponding twin level. If `kʷ`/`kː` also score as ejective,
   the probe is detecting "extra modifier", not glottalisation —
   marking-shortcut falsifier (PREREG_V2), claim ceiling drops to nil.
3. **Distant-span falsifier:** plain `kʰ` target segment with `ʼ`
   inserted ≥3 segments away (different word) vs without. Target-score
   must not rise; a rise = sentence-level style leakage, any
   token-local claim fails.
4. **Multi-prompt replication:** every toggle run under ≥2 prompt
   voices (ka `female_dev` rotation **and** PT host prompts per
   PREREG_V2's voice-independence leg). One voice reporting only =
   speaker-locked result, labelled.

### 3.5 H4 — reduced acquisition cost

- **Clean within-ka leg (H4a):** parent-vs-LOHO-vel-checkpoint,
  both continued on a **kʼ-only** donor slice at doses 100/250/500
  (same recipe/seed/replay; the kʼ slice is the rows LOHO excluded).
  Criterion = H1 gate form at kʼ. H4a passes iff the LOHO line reaches
  criterion at a strictly earlier dose with the paired bootstrap CI
  on dose-to-criterion favouring it. Same-host reuse is impossible
  here by construction (the line never saw kʼ) — this is the clean
  "trait already present ⇒ cheaper" test.
- **Cross-language leg (H4b, confounded — ceiling stated):**
  parent-vs-ka-donor1000 continued on an Amharic coronal slice
  (only after Stage-0 item 3 passes; Amharic training is otherwise
  prohibited, `SELECTION.md` §3.1: floor .483 INVALID, probe-only).
  Confound: ka line has already seen **tʼ**, Amharic's main host —
  cheapening here may be host reuse (H1), not trait transfer (H3).
  H4b therefore never upgrades H3; it is reported as a cost
  measurement with the confound attached.
- **Amharic zero-shot transfer probe (H3 cross-language leg, no
  Amharic training):** ka-donor1000 (+parent/FS0 controls) generating
  Amharic-style frames via IPA toggle (`tʼ↔t`, `t͡sʼ↔t͡s` in
  Amharic-vowel frames, e.g. ə-contexts absent from the ka panel
  vowel set {ɑ ɛ i ɔ u}), language = null (am not in encoder
  languages ⇒ unknown-language null, counted — `upbn/encoder.py:254-255,370-375`;
  no `add_language` mid-experiment). Scored first by the Stage-0
  Amharic-validated probe (speaker-disjoint); until that exists, the
  ka coronal probe may be used **exploratory-only** (its codec tier
  is below gates, lo .754 — a pass there promotes nothing).

## 4. Gates (copied forms — none weakened)

### 4.1 Contrast gate, per place (PREREG_V2 §H1, binding form)

> recall_EJ ≥ .40 OR Δrecall vs zero-shot/FS0 ≥ +.30 (CI-lo ≥ +.20),
> FA_RTASP ≤ .05 pt (CI-up ≤ .15), FA_TTSplain twin ≤ .10, AUC ≥ .85.
> Sentence-cluster bootstrap CIs; alignment coverage + Manski bounds
> reported beside every rate.

PREREG_DRAFT §5 precursor (recorded for lineage; V2 form above governs
execution): recall ≥.40 OR Δrecall ≥+.30 (CI-lo ≥+.20), AND FA point
≤.15 AND CI-up ≤.25, AND AUC ≥.75; worst-neighbour control mandatory —
ejective tokens scored against the plain twin **and** affricate
templates (tʃʼ/tsʼ), success = worst margin; alignment coverage +
Manski missing-token bounds beside every rate, tokens the scorer
cannot align counted, never dropped silently.

Applicability per hypothesis — same form, different cell; no form is
specially relaxed for transfer arms:

| hypothesis | cell the form is applied to | extra conjuncts |
|---|---|---|
| H1 | trained host × trained (primary) context | FS0 falsifier: FS0 matching donor closes the claim |
| H2 | trained host × **held-out** context | primary-context cells in-panel must pass too (positive control) |
| H3 | **held-out host** (kʼ in LOHO-vel), or held-out context-as-host | trained-place H1 pass in-arm (§3.2 licence); worst-neighbour margin > 0 vs plain twin AND vs tʃʼ template; Δ vs FS0 (not only vs parent) |
| H4 | criterion dose itself is defined by the form above | dose-to-criterion strictly earlier, paired CI favouring the trait-carrying line (§3.5) |

Claim ceilings by measurer tier (unchanged): lab/vel domain-adapted
probes support marking-level claims only (PREREG_V2); coronal stays
exploratory until its codec tier passes; no utterance-PER claim for
ka (recogniser has no ejective tokens); no identity claim from a
marking probe (ATLAS rung (d)≠(e)).

### 4.2 Dose rules (PREREG_DRAFT §3, verbatim substance)

- **STOP-advance:** H1 PASS form met at 500 with AUC ≥.75 and FA
  controlled ⇒ 1000 still generated (curve completeness), no
  extension beyond 1000. (Note: §3's AUC ≥.75 is the advance trigger;
  the PASS form itself requires AUC ≥.85 per §4.1 — do not conflate.)
- **EXTEND (only exception):** AUC monotone rising 500→1000 AND
  recall < PASS point ⇒ one extension to 2000 steps, labelled
  dose-extension. (On last night's curve this was not triggered:
  recall already ≥.40 points at 1000 lab/vel.)
- **STOP-flat:** AUC Δ(250→500) and Δ(500→1000) both ≤.05 with
  recall <.20 ⇒ close dose line, generation-gap negative for the
  tested dose. (Not triggered last night.)
- **STOP-harm:** any retention dual-bulk FAIL or EOS guardrail breach
  at 500 ⇒ no extension, no second seed.
- **STOP-FA:** ejective FA rises with AUC flat ⇒ FAIL form, close;
  enrichment/dose cannot rescue FA.

Retention gate for every arm (H2-chain form, PREREG_DRAFT §4 /
PREREG_V2 §H2): DE/ES/PT/AR/PV dual-bulk conjunctive vs parent
(§56–§62 forms; AR q|k + ʕ|ħ legs included) — the 100-item diagnostics
never substitute. EOS guardrail at each dose (premature/late/cap;
§4 of the draft: Δcaps >+2, PV-late +10pp, PT-premature +10pp at 500
⇒ STOP-harm). Replay-stop FA leg at every dose (ES/PT plain, DE
aspirated generated stops). Second seed (11) only on H1+H2 PASS at
the same checkpoint (draft §7); a 1-of-2 pass is PARTIAL.

### 4.3 Falsifiers (any one closes its claim)

FS0 matches donor (continuation effect); FA_TTS explodes with AUC
flat (marking shortcut); IPA-toggle null (prompt copying);
wrong-modifier toggle retains ejective score (any-modifier detector);
distant-span insertion raises target score (style leakage);
worst-neighbour margin ≤0 (affricate template wins); ejective
exposures ≈0 in audit (contract breach — run void, not negative).

## 5. Confounders matrix

| confounder | how it bites here (measured) | control in this design |
|---|---|---|
| Aspiration — plain series phonetics | ka plain voiceless stops are aspirated [pʰ tʰ kʰ] (`SELECTION.md` correction); a binary EJ probe can shortcut on absence-of-aspiration. Parent velar: ASP tokens score ejective at .508 FA. Amharic plain series is **unaspirated** — shortcut structure differs, must be re-derived | Hard negatives mandatory: RT ASP/VOI + TTS-PT **unaspirated** plain (frozen probe recipe, PREREG_V2); ASP-FA leg per dose/place; wrong-modifier toggle kʼ↔kʰ (§3.4.2); Amharic probe negatives built from am's own plain series (Stage-0.3) |
| Place | Per-place probes/thresholds differ (vel AUC .978 real+RT; lab/cor RT-only); affricate template is the nearest trained neighbour (hull EJ = affricates only) | Separate frozen gate per place; worst-neighbour scoring vs plain twin AND tʃʼ/tsʼ templates; LOHO arm (§3.2); untied-affricate spelling audit (§2.1) |
| Speaker | Panel = **one** pseudo-speaker (`female_dev`); FLEURS ka has no speaker_id (gender+split only). Voice-independence leg (PT prompts) is in PREREG_V2 but was not in last night's readout scope | Claim ceiling: single-voice until replicated; §3.4.4 requires ≥2 prompt voices (ka rotation + PT hosts) for any toggle/transfer claim; Amharic leg uses real speaker_ids (493 spk) speaker-disjoint |
| Vowel context | Readout primary cells = intervocalic + initial only; release realisation depends on following vowel; ka panel vowels {ɑ ɛ i ɔ u}, Amharic frames add ə | Stratify panels by following vowel (Stage-0 census); CTX arm (§3.3) tests unseen positions; Amharic toggle frames declared in advance, vowel-stratified scoring |
| Rate / duration | Prompt duration and generation rate shift burst/VOT windows the probe reads; EOS pathology lives here too (parent PV late .42–.47) | Fixed gen config (cfg2) across arms; duration-ratio vs parent ∈ [0.85,1.15] reported (draft §6); prompt≠target with ≥5 s prompts; EOS guardrail per dose (§4.2) |
| Release / burst (codec tier) | 12.5 fps codec: fast laryngeal cues occupy 1–2 frames; coronal probe fails codec tier (lo .754); burst measures alone barely separate stops | Codec round-trip tier beside real tier at every gate (draft §5); burst/acoustic cues corroboration only, never sole judge; coronal claim stays exploratory until codec tier passes |

Plus standing confounds inherited by every arm: retention/EOS
regression (AR-specific degradation already measured dose-monotone —
the LOHO/CTX arms must re-run the AR legs, not assume last night's
diagnostics carry over); alignment coverage (Manski bounds beside
every rate, §4.1); constant-LR trajectory checkpoints (dose reads are
not independent seeds).

## 6. Per-token dump specification (LAN readout retrofit)

The readout JSONs aggregate away everything the registered CI leg
needs (item/sentence identity, per-token scores). Before Stage 0.1,
the extractor must dump one row per scored token:

```
{item_id, sentence_id, checkpoint, arm, gen_seed, prompt_id,
 place (lab/cor/vel), cls (EJ/ASP/VOI), segment, ctx (intervocalic/initial/other),
 following_vowel, score, thr, aligned (bool), frames}
```

plus one row per **unaligned** item (item_id, reason) so coverage and
Manski denominators are recomputed from rows, not assumed. The paired
sentence-cluster bootstrap (resample sentences, all their tokens
together, donor and FS0 paired identically, ≥10,000 replicates, seed
recorded) then yields the §4.1 CI-lo leg and the H4 dose-to-criterion
CI. Until this dump exists, only Appendix-A aggregate statistics may
be quoted, labelled as such. No bootstrap number in this document is
fabricated — none is reported.

## 7. LAN sequencing (order is binding; each stage gates the next)

| stage | content | GPU-h class | exit condition |
|---|---|---|---|
| 0 | per-token dump + bootstrap on existing wavs; genealogy; am measurer + fidel receipt; ka context census; panel sizing | 0 (CPU) | bootstrap verdict on last night's H1 CI leg; sized panels receipted. If panels cannot be sized from ka dev → blocker recorded, training stages held |
| 1 | IPA-toggle battery (§3.4) on parent/FS0-1000/donor1000, ≥2 prompt voices | generation-only | identity toggle non-null + wrong-modifier/distant-span falsifiers pass; else compositionality work stops at the shortcut reading and Stages 2–5 are re-preregistered, not queued as-is |
| 2 | LOHO-vel training + matched FS0 reuse + kʼ readout (§3.2) | ~1.3 h train charged + gens (D3a-calibrated, PREREG_V2) | H3 gate (§4.1) on kʼ with trained-place licence |
| 3 | CTX arm (§3.3) — only after Stage 0 census fixes viable held-out cells | ~1.3 h + gens | H2 gate on held-out contexts |
| 4 | H4a cheapening (§3.5) from the LOHO checkpoint | two short continuations (≤500 steps each) + gens | dose-to-criterion strictly earlier, paired CI |
| 5 | Amharic legs (§3.5): zero-shot toggle probe; H4b only if Stage-0.3 measurer passes | generation-only probe; H4b separately preregistered | probe-tier gates; exploratory ceiling until codec tier passes |

Every stage: budget guard COMPLETE read before queueing, SHA-256 of
deployed scripts + checkpoints recorded per worker (symmetric
deployment), one-entry-first for any wrapper never run, readout on a
worker chained after generation (never left for the Mac), and the
failed-stage retry rule (preserve artifacts, repair, retry only the
failed stage within authorised budget). Stage order encodes the
logic: there is no point training LOHO (Stage 2) if the causal toggle
(Stage 1) shows the existing effect is prompt copying.

## 8. NOT verified (explicit)

- No checkpoint, wav, per-token score, or worker state was inspected
  (none exists on this Mac; zero SSH/network used). Tokenisation and
  encoder claims are verified against **source code** (`phonetics_v2`,
  `schema_v3`, `encoder.py` read this session; feature vectors
  recomputed by execution), not against checkpoint files.
- Actual `state_dict` key names/shapes/shas in the deployed
  checkpoints: unverified — §2.2 names come from `UPBEncoder.__init__`.
- Paired sentence-cluster bootstrap (the registered CI-lo leg):
  **not computed** — impossible from aggregate JSONs (§6). Fisher and
  Manski numbers in Appendix A are aggregate-level and do not fill it.
- Manski bounds rest on the stated density-extrapolation assumption
  (s=1, sensitivity s∈{0.5,1,1.5,2} in Appendix A); the assumption-free
  bounds are vacuous [0,1]. Unaligned-item token counts are unknown.
- ka context census (held-out-context viability), LOHO slice counts,
  Amharic fidel table and Amharic probe validation: not built — Stage 0.
- Speaker diversity beyond `female_dev`, and whether PREREG_V2's PT-host
  voice leg was ever generated: not in the local readout scope; treated
  as untested.
- AR2/FS0AR arms appear in Appendix A for completeness; they are not
  the registered FS0 control and support no gate reading.
- GPU-hour figures are the PREREG_V2 D3a-calibrated estimates, not
  measured for the new arms.

## Appendix A — ka_manski_bounds.py output (verbatim, run locally 2026-12-26)

Command: `python3 reviews/20261226_macwindow/ka_manski_bounds.py` (stdlib only).
Reading: Fisher p=.0290/.0329 at D1000 lab/vel reproduce the readout's token-level
values; Manski delta bounds include zero at every dose/sensitivity shown — the
donor effect is not worst-case-established over unaligned items. Coronal = exploratory.

```
ka Manski/Fisher summary -- source dir: /Users/gabrielemastrapasqua/source/personal/upb/reviews/20261225_phonetic
coverage=0.57  aligned items=57/100  unaligned=43 items
  paired token-n invariant OK: lab EJ=16 ASP=26 VOI=151
  paired token-n invariant OK: vel EJ=14 ASP=63 VOI=55
  paired token-n invariant OK: cor EJ=30 ASP=44 VOI=99

== EJ recall: aligned point (Wilson95) and Manski bounds (density s=1) ==
arm         place k/n      point   Wilson95         Manski lo-hi (s=1)  m(s=1)
parent      lab   1/16    0.062   [0.011,0.283][0.036,0.466]       12.1
parent      vel   2/14    0.143   [0.040,0.399][0.081,0.511]       10.6
parent      cor * 17/30    0.567   [0.392,0.726][0.323,0.753]       22.6
donor100    lab   2/16    0.125   [0.035,0.360][0.071,0.501]       12.1
donor100    vel   4/14    0.286   [0.117,0.546][0.163,0.593]       10.6
donor100    cor * 5/30    0.167   [0.073,0.336][0.095,0.525]       22.6
donor250    lab   6/16    0.375   [0.185,0.614][0.214,0.644]       12.1
donor250    vel   1/14    0.071   [0.013,0.315][0.041,0.471]       10.6
donor250    cor * 10/30    0.333   [0.192,0.512][0.190,0.620]       22.6
donor500    lab   6/16    0.375   [0.185,0.614][0.214,0.644]       12.1
donor500    vel   4/14    0.286   [0.117,0.546][0.163,0.593]       10.6
donor500    cor * 18/30    0.600   [0.423,0.754][0.342,0.772]       22.6
donor1000   lab   10/16    0.625   [0.386,0.815][0.356,0.786]       12.1
donor1000   vel   7/14    0.500   [0.268,0.732][0.285,0.715]       10.6
donor1000   cor * 22/30    0.733   [0.556,0.858][0.418,0.848]       22.6
fs0-100     lab   3/16    0.188   [0.066,0.430][0.107,0.537]       12.1
fs0-100     vel   3/14    0.214   [0.076,0.476][0.122,0.552]       10.6
fs0-100     cor * 12/30    0.400   [0.246,0.577][0.228,0.658]       22.6
fs0-250     lab   1/16    0.062   [0.011,0.283][0.036,0.466]       12.1
fs0-250     vel   1/14    0.071   [0.013,0.315][0.041,0.471]       10.6
fs0-250     cor * 14/30    0.467   [0.302,0.639][0.266,0.696]       22.6
fs0-500     lab   2/16    0.125   [0.035,0.360][0.071,0.501]       12.1
fs0-500     vel   0/14    0.000   [0.000,0.215][0.000,0.430]       10.6
fs0-500     cor * 16/30    0.533   [0.361,0.698][0.304,0.734]       22.6
fs0-1000    lab   3/16    0.188   [0.066,0.430][0.107,0.537]       12.1
fs0-1000    vel   1/14    0.071   [0.013,0.315][0.041,0.471]       10.6
fs0-1000    cor * 10/30    0.333   [0.192,0.512][0.190,0.620]       22.6
fs0ar1000   lab   1/16    0.062   [0.011,0.283][0.036,0.466]       12.1
fs0ar1000   vel   2/14    0.143   [0.040,0.399][0.081,0.511]       10.6
fs0ar1000   cor * 18/30    0.600   [0.423,0.754][0.342,0.772]       22.6
ar2_1000    lab   9/16    0.562   [0.332,0.769][0.321,0.751]       12.1
ar2_1000    vel   5/14    0.357   [0.163,0.612][0.204,0.634]       10.6
ar2_1000    cor * 14/30    0.467   [0.302,0.639][0.266,0.696]       22.6
  * coronal exploratory (codec-tier measurer below gates, PREREG_V2).
  Wilson recomputation cross-checked vs JSON receipts: OK (asserted).

== Manski sensitivity: EJ recall bounds by density multiplier s ==
arm/place       s=0.5            s=1.0            s=1.5            s=2.0           
parent/lab      [0.045,0.319]   [0.036,0.466]   [0.029,0.560]   [0.025,0.626]  
parent/vel      [0.104,0.378]   [0.081,0.511]   [0.067,0.598]   [0.057,0.658]  
donor100/lab    [0.091,0.365]   [0.071,0.501]   [0.059,0.590]   [0.050,0.651]  
donor100/vel    [0.207,0.481]   [0.163,0.593]   [0.134,0.665]   [0.114,0.715]  
donor250/lab    [0.272,0.546]   [0.214,0.644]   [0.176,0.707]   [0.149,0.751]  
donor250/vel    [0.052,0.326]   [0.041,0.471]   [0.034,0.564]   [0.028,0.630]  
donor500/lab    [0.272,0.546]   [0.214,0.644]   [0.176,0.707]   [0.149,0.751]  
donor500/vel    [0.207,0.481]   [0.163,0.593]   [0.134,0.665]   [0.114,0.715]  
donor1000/lab   [0.454,0.728]   [0.356,0.786]   [0.293,0.824]   [0.249,0.851]  
donor1000/vel   [0.363,0.637]   [0.285,0.715]   [0.235,0.765]   [0.199,0.801]  
fs0-100/lab     [0.136,0.410]   [0.107,0.537]   [0.088,0.619]   [0.075,0.676]  
fs0-100/vel     [0.156,0.429]   [0.122,0.552]   [0.101,0.631]   [0.085,0.687]  
fs0-250/lab     [0.045,0.319]   [0.036,0.466]   [0.029,0.560]   [0.025,0.626]  
fs0-250/vel     [0.052,0.326]   [0.041,0.471]   [0.034,0.564]   [0.028,0.630]  
fs0-500/lab     [0.091,0.365]   [0.071,0.501]   [0.059,0.590]   [0.050,0.651]  
fs0-500/vel     [0.000,0.274]   [0.000,0.430]   [0.000,0.531]   [0.000,0.601]  
fs0-1000/lab    [0.136,0.410]   [0.107,0.537]   [0.088,0.619]   [0.075,0.676]  
fs0-1000/vel    [0.052,0.326]   [0.041,0.471]   [0.034,0.564]   [0.028,0.630]  
fs0ar1000/lab   [0.045,0.319]   [0.036,0.466]   [0.029,0.560]   [0.025,0.626]  
fs0ar1000/vel   [0.104,0.378]   [0.081,0.511]   [0.067,0.598]   [0.057,0.658]  
ar2_1000/lab    [0.408,0.682]   [0.321,0.751]   [0.264,0.795]   [0.224,0.826]  
ar2_1000/vel    [0.259,0.533]   [0.204,0.634]   [0.168,0.698]   [0.142,0.744]  
  s=0 (aligned-only point, not a bound) omitted; unbounded-density Manski = [0,1] vacuous.

== Donor vs FS0 (matched dose): delta point, Manski delta bounds, Fisher ==
dose  place  donor k/n  fs0 k/n  delta   Manski delta s=1   Manski delta s=2   Fisher p (2-sided)
100   lab    2/16      3/16    -0.062   [-0.466,+0.394]   [-0.626,+0.576]    p=1.0000
100   vel    4/14      3/14    +0.071   [-0.389,+0.471]   [-0.573,+0.630]    p=1.0000
100   cor *  5/30      12/30    -0.233   [-0.563,+0.297]   [-0.694,+0.508]    p=0.0840
250   lab    6/16      1/16    +0.312   [-0.252,+0.608]   [-0.477,+0.726]    p=0.0829
250   vel    1/14      1/14    +0.000   [-0.430,+0.430]   [-0.601,+0.601]    p=1.0000
250   cor *  10/30      14/30    -0.133   [-0.506,+0.354]   [-0.655,+0.548]    p=0.4296
500   lab    6/16      2/16    +0.250   [-0.288,+0.573]   [-0.502,+0.701]    p=0.2200
500   vel    4/14      0/14    +0.286   [-0.267,+0.593]   [-0.488,+0.715]    p=0.0978
500   cor *  18/30      16/30    +0.067   [-0.392,+0.468]   [-0.575,+0.628]    p=0.7948
1000  lab    10/16      3/16    +0.438   [-0.181,+0.679]   [-0.427,+0.776]    p=0.0290
1000  vel    7/14      1/14    +0.429   [-0.186,+0.674]   [-0.431,+0.772]    p=0.0329
1000  cor *  22/30      10/30    +0.400   [-0.202,+0.658]   [-0.442,+0.761]    p=0.0040
  Fisher is unpaired token-level; registered leg is paired sentence-cluster bootstrap CI-lo >= +.20 (see docstring; not computable from these JSONs).
  suppl. donor1000 vs fs0ar1000 lab: 10/16 vs 1/16, delta +0.562, Fisher p=0.0021 (different replay recipe; not the registered FS0 control)
  suppl. donor1000 vs fs0ar1000 vel: 7/14 vs 2/14, delta +0.357, Fisher p=0.1032 (different replay recipe; not the registered FS0 control)

== NOT computed (needs LAN per-token dump; see docstring) ==
  paired sentence-cluster bootstrap CI for delta (preregistered CI-lo >= +.20 leg)
  ASP/VOI false-alarm Manski bounds and cluster CIs
  * coronal rows exploratory throughout.
```
