# Track C A3 design — composition / shared-direction test (2026-12-22, DRAFT)

Status: DESIGN DRAFT (no implementation, no GPU entry). Diagnostic-only.
Branch precondition: Gate-0b A1 positive at L12 on TRIM25P-S23@500
(`reviews/20261221_gate0a/GATE0B_RECEIPT.md` + falsifier addendum:
A1 L12 a1.0 frozen median +1.15, DIST +0.04, WRONGMOD −0.36). Per the
locked Neon #18 branch rule (`reviews/20261221_neon18/RECONCILIATION.md`,
`reviews/20261220_trackc/TRACKC_V2_DESIGN.md` Addendum 2): A1 passes ->
A3. Independent review + worker smoke gate any GPU entry (§10).

## 0. Finding: A3 as specified in Neon #18 is underdetermined for the
##    composition question as posed — minimal instantiation proposed

Neon #18 defines A3 **not** as two-transplant composition. It is a
suffix *steering direction* test (stronger claim on top of A1):

> A3 should not run first: it tests a stronger claim (linear cross-pair
> shared direction) on top of A1's site. ... If A1 passes, A3 (strictly
> leave-one-pair-out, contrasted against a matched 2-token
> wrong-identity mean difference) upgrades the claim from pair-specific
> mediation to shared feature geometry. (Neon #18 Q1)

> A3 (Suffix steering direction): ... Δ_l = E[mod[m+2+j] − host[m+j]]
> ... conflates [phonetic modifier] with [+2 positional/length shift]
> unless contrasted against ... Δ_wrong. ... With 28 pairs split
> across two panels (~14 pairs per contrast), a full-dimensional mean
> difference is high-variance (must be strictly LOO, never in-sample).
> (Neon #18 Q1, objections)

> Branch rule: If A1 passes → advance to A3 (strict LOO, contrasted
> with Δ_wrong and zero-shift mod_target − mod_wrong) to test shared
> linear feature geometry. (Neon #18, Single Recommendation)

The documents therefore leave the following unspecified for a
two-feature composition reading ("nasalization span + a second
articulator feature from a donor pair sharing the host frame combine
without interference"):

1. **Second feature identity.** No second articulator feature with an
   anchored span exists in the Gate-0b pool. The PT panel pairs are
   single-symbol diffs (ɐ -> ɐ̃; `pt_nasal_pairs.jsonl`, 15 pairs);
   the only synthetic same-host contrast built is the length-mark
   wrong-modifier (ɐ̃ -> ɐː, `build_wrongmod.py`), which is a
   same-site donor-identity control, not an independent articulator.
   Neon #18 mentions Kabyle emphasis as another 2-token insertion
   contrast in passing, but no Kabyle panel/captures are in the
   Gate-0b pool (NOT verified present; §10 decision 2).
2. **Composition algebra.** Neon #18 never defines "both" (vector sum?
   sequential row transplants at two spans? joint application order?),
   an interference metric, or an additivity tolerance.
3. **Machinery.** `activation_patching.py` anchored mode resolves ONE
   span per item (modes A1/A2/A1D, `experiments/prosody/anchored_span.py`)
   applied at declared site layers, with donor = same-pair host/mod
   (or synthetic same-host wrong-modifier capture). There is no
   additive steering-vector mode and no two-span mode. `sites[]`
   multiplicity patches the same span at several layers; it is not
   composition. A3 in either reading needs new machinery (§5).
4. **Donor construction for composition.** "Donor pair sharing the
   host frame" transplanting rows cross-pair reintroduces exactly the
   confound Neon #18 Falsifier 3 forbids: donor suffix token identity
   s_j' != s_j confounds feature with context. Neon-faithful A3
   avoids row transplant across pairs by averaging per-pair deltas
   into Δ (LOO). A row-transplant composition cell would need the
   cross-pair rows to share suffix tokens — not guaranteed by any
   current panel (selection criterion would have to be built, §2).

**Minimal concrete instantiation (this design).** Primary A3 = the
Neon #18 test verbatim (LOO Δ_tgt vs Δ_wrong vs zero-shift Δ_zs at the
Gate-0b-positive site L12, k=1), which the branch rule actually
authorises. Composition is tested at the strength the current assets
support: a same-site additivity cell (Δ_tgt + Δ_wrong jointly vs
singly, §4 C6) plus a contingent two-site variant (C13) that is
explicitly BLOCKED pending a coordinator decision on a new synthetic
double-site panel. Same-site additivity with a null-direction partner
is a weak interference test and is labelled as such; it must not be
reported as two-articulator composition. The strong (two-site,
two-feature) form is specified only as contingent cells so its cost
and blockers are visible before anyone promises it.

## 1. Question

Primary (Neon #18, H4): is the A1-effective suffix shift a *shared*
linear direction across pairs — does a leave-one-pair-out (LOPO) mean
difference Δ_tgt, estimated without the target pair, applied at the
anchored suffix position of the held-out pair, move its frozen-leg
readout donor-ward, beyond Δ_wrong (matched wrong-modifier mean) and
the zero-shift contrast Δ_zs = mean(mod_target − mod_wrong)?

Composition extension (parent question, weak form): does applying
Δ_tgt and Δ_wrong jointly at the same anchored site behave additively
(both ≈ sum of singles), dominantly (both ≈ stronger single), or
interferingly (both < both singles / sign conflict)? The contingent
strong form (two independent spans, two features, one generation) is
C13, blocked per §0.

Explicit non-claims carried from A1: sufficiency/mediation at the
tested site only; reverse (abolition) direction is diagnostic only
([d1,d2] KV bypass is structural, Neon #18 D4); no segment-necessity
claim; no binary-flip endpoint on the saturated host baseline
(continuous paired deltas only, as Gate-0b).

## 2. Pair selection (from existing panels/captures)

Pool: the Gate-0b 15-pair PT nasal panel (`pt_nasal_pairs.jsonl`,
30 rows), checkpoint TRIM25P-S23@500, i.e. the identical pool that
produced the L12 positive. No pooling across panels (Gate-0a rule);
no new corpus in the primary design (branch rule: no new corpus
before the A1/A2 branch decision — that decision is now taken).

A pair qualifies for the primary stratum iff ALL hold (fail-closed,
per-pair asserts recorded; failures are a counted missing-sample
stratum, never silently dropped):

1. Single-diff minimal pair: host/mod IPAs differ at exactly one
   symbol (ɐ-class base -> nasalized), same speaker/audio/prompt
   (panel construction; verify per pair from panel rows).
2. Anchored geometry exists in ONE locked coordinate system (§10
   decision 3). Gate-0b ran symbol coordinates: equal-length
   single-segment substitution (`substitution_span`, diff width 1;
   `anchored_span.py` docstring: measured 35/35 pairs in CPE segment
   space). The token-space reading of the same pairs is
   INSERTION_2TOK (28/35) with 7/35 COMPLEX_DIFF excluded from the
   primary stratum (`PRECHECK_ROUTE_A.md` via TRACKC_V2 Addendum 2).
   The resolver accepts both verdicts; A3 must lock one and report
   the other stratum with bounds. This design assumes symbol
   coordinates (Gate-0b continuity) — coordinator to confirm.
3. Suffix length >= 1 segment after the diff (A1 k=1 primary);
   k=2 secondary only where suffix >= 2 (missing-sample stratum
   otherwise, `a1_span`/`segment_suffix_span` refusals are explicit).
4. Distant-span availability for the falsifier OP cell: suffix
   >= diff + 4 + k (`segment_distant_span` refuses otherwise —
   counted, never fallen back to a nearer span).
5. Complete captures: host + mod prefill captures incl. layer 12,
   plus synthetic wrong-modifier capture incl. layer 12 (built for
   all 15 pairs, `wrongmod_manifest.json`: 15 built, 0 skipped).
   A pair missing any capture is excluded from Δ estimation AND
   from readout, counted in bounds.
6. Polarity assert: inserted/combining tokens follow the base
   segment token (H1; verified 5/5 sampled PTACQ pairs,
   Neon #18 reconciliation — per-pair assert in all 15 required).
7. Cap-frame accounting as Gate-0b: items with frames >= 240
   (cap) excluded from deltas, counted per cell (Gate-0b: <=1/cell).

LOPO note: LOPO here holds out one *pair*. Pairs may share speakers
(panel rows show pt-12249, pt-2959, pt-5677, ...); same-speaker pairs
remaining in Δ estimation is a leakage risk Neon #18 does not address
for A3. Primary design keeps Neon-faithful LOPO; leave-one-speaker-out
is listed as a decision (§10.8), not silently substituted.

Contingent C13 qualification (only if approved): synthetic
double-site items built by extending the `build_wrongmod.py`
symbol-replacement trick to two independent diffs in one host IPA
(e.g. two nasalized vowels at ledgered positions, each with its own
anchored span, spans non-overlapping and separated by >= 4 segments
so neither span sits in the other's distant-control zone), each with
host / single-A / single-B / double captures at L12. No such item
exists today; panel build + capture cost in §9.

## 3. LOPO donor (direction) construction

All vectors at layer 12 (the Gate-0b-positive layer; L0 falsifier
cell C10 needs layer-0 rows — Gate-0b captures include layers
{0,6,12,18,23}, wrong-modifier captures include L12 only, so Δ_wrong
at L0 is unavailable without recapture; C10 therefore uses Δ_tgt at
L0 only, labelled). Vectors are prefill residual-stream rows at the
anchored position(s), k=1, in the locked coordinate system, read
from the same captures A1 patched from. Whether the steering hook
applies Δ to the residual stream output (cumulative into KV layers
>= l, Neon #18 D5) or KV-only must be specified at implementation and
held identical across cells; this design assumes residual-stream,
matching A1's specified-at-implementation choice (to be confirmed
from the Gate-0b runner specs before locking, §10.4).

For held-out pair i (strictly out-of-sample; Δ never sees pair i):

- Δ_tgt,-i = mean_{j != i} ( mod_j[anchor_j] - host_j[anchor_j] )
- Δ_wrong,-i = mean_{j != i} ( wrong_j[anchor_j] - host_j[anchor_j] )
  (wrong_j = same-host synthetic length-mark capture of pair j)
- Δ_zs,-i = mean_{j != i} ( mod_j[anchor_j] - wrong_j[anchor_j] )
  (zero-shift: both donors at +2-matched positions; removes the
  shared +2 positional/length component by construction)

Application: host_i generation with prefill row at anchor_i replaced
by host_i[anchor_i] + alpha * Δ (alpha in {0.5, 1.0}); C6 applies
alpha*(Δ_tgt,-i + Δ_wrong,-i). Distant cells (C7/C8) apply the same
LOPO vectors at the distant anchor (>= 4 segments downstream, same
+2 shift family) instead of the target anchor. Norm note: Δ is a raw
mean difference (no unit-normalisation in Neon #18); alpha scaling
therefore interacts with panel heterogeneity — record ||Δ|| per
held-out pair as a covariate, do not renormalise post-hoc.

## 4. Cell matrix (exact)

Factors: donor/direction identity {correct Δ_tgt, wrong Δ_wrong,
zero-shift Δ_zs, both Δ_tgt+Δ_wrong, none α=0} x span {target anchor,
distant anchor} x dose α {0.5, 1.0} x layer {12 primary, 0 falsifier}.
Target = host (creation) throughout except diagnostic C11. All cells
run on all qualifying pairs (§2); clean host/mod references are the
existing Gate-0b capture-run generations (no new cost), reused as
paired baselines exactly as in Gate-0b.

| Cell | Vector x span | α | Layer | Role |
|---|---|---|---|---|
| C1 | Δ_tgt @ target | 1.0 | 12 | PRIMARY (correct donor, one transplant) |
| C2 | Δ_tgt @ target | 0.5 | 12 | dose / monotonicity |
| C3 | Δ_wrong @ target | 1.0 | 12 | donor-identity falsifier (wrong donor) |
| C4 | Δ_wrong @ target | 0.5 | 12 | dose for falsifier |
| C5 | Δ_zs @ target | 1.0 | 12 | zero-shift contrast (Neon #18) |
| C6 | Δ_tgt+Δ_wrong @ target | 1.0 ea. | 12 | BOTH (weak composition / additivity) |
| C7 | Δ_tgt @ distant | 1.0 | 12 | span falsifier (off-target) |
| C8 | Δ_wrong @ distant | 1.0 | 12 | double control (optional, cut first if budget tight) |
| C9 | Δ_tgt @ target | 0.0 | 12 | NONE / plumbing identity (must be bit-exact 0) |
| C10 | Δ_tgt @ target | 1.0 | 0 | zero-signal falsifier (inverted L0 anchor) |
| C11 | −Δ_tgt @ target, target=mod | 1.0 | 12 | abolition DIAGNOSTIC only (KV bypass) |
| C12 | Δ_tgt @ target, k=2 | 1.0 | 12 | secondary (suffix>=2 stratum only) |
| C13* | two-span transplants (see below) | 1.0 | 12 | CONTINGENT strong composition — BLOCKED |

* C13 cells (only on coordinator-approved double-site panel, §2):
both spans patched from own-item double-mod capture; one = only
site-A span; one = only site-B span; none = α=0. Same-site
additivity on C6 does NOT substitute for C13. If C13 is not approved,
the deliverable claim ceiling is "shared direction + same-site
additivity", never "two-feature composition".

Parent-factor mapping: correct = C1/C2/C5/C12; wrong = C3/C4;
both = C6 (+C13-both); one = C1, C3, C13-singles; none = C9 (+C13
α=0, +clean host); target span = C1–C6, C9–C12; distant span =
C7/C8. Deliberately excluded: prefix-position controls (bit-identical
no-op under causal masking — forbidden, Neon #18 F2), L23 cells
(structural zero in Gate-0b at both doses; zero information, saves
budget), A2 geometry (Gate-0b positive is A1; A2 adds base-segment
corruption risk with no A3 need).

Interference/additivity metrics (pre-registered, paired per item,
frozen-leg deltas d(·) vs own clean host — §6):
- Direction specificity: S = median[d(C1) − d(C3)] (paired). S > 0
  with C1 > 0 supports shared-direction claim.
- Additivity deficit (weak form): A = median[d(C6) − d(C1) − d(C3)].
  A ≈ 0 additive; A < 0 interference/occlusion (both < sum);
  dominance if d(C6) ≈ d(C1) while d(C3) ≈ 0 (expected under a null
  partner direction — labelled weak, see §0).
- C13 (if run): I = d(both) − d(A) − d(B) per item, and
  occlusion if d(both) <= max(d(A), d(B)) with integrity intact.

## 5. Machinery delta owed (no source edits in this design)

`activation_patching.py` anchored mode today resolves one span and
blends toward a donor capture row (`blend_row`/`blend_rows`); sites
are {layer, alpha, frame_range}. A3 needs, as a new opt-in spec mode
(fail-closed, recorded in every patch_run):

1. **Steering-vector donor**: donor row = target row + alpha * Δ_file,
   Δ_file = per-held-out-pair LOO vectors (host of Δ computation
   done offline from captures; the runner must verify Δ provenance:
   estimator pair list, held-out id, layer, coordinate system,
   capture hashes — a Δ that includes the target pair is a recorded
   refusal, mirroring `assert_donor_aligned` discipline).
2. **Two-vector application** for C6 (sum semantics explicit in spec).
3. **Two-span resolution** for C13 only (each span resolved
   independently via `anchored_span`; overlapping spans refuse).
4. **Wrong-modifier steering**: Δ_wrong/Δ_zs from synthetic captures
   via the existing `wrong_modifier` capture lineage (captures
   already built; only the vector arithmetic is new).

Pure tests owed (in the repo's existing test style): LOO exclusion
(Δ_{-i} invariant to pair i's rows; mutating pair i changes nothing),
α=0 bit-equality plumbing, distant-span refusal on short suffix,
+2-shift bookkeeping in both coordinate systems, vector-norm
recording. Independent review (OpenCode wrapper) + one-entry worker
smoke incl. α=0 bit-equality (Gate-0b machinery standard) precede
the batch, per Neon #19 stage ordering (pure tests -> review ->
smoke -> batch) and `docs/REVIEW_POLICY.md`. This is a substantive
evaluation-contract change: until reviewed, any result is
PROVISIONAL.

## 6. Readout (same frozen legs as Gate-0b — no new evaluator)

Identical to `readout_gate0a.py` / `sweep_readout_falsify.py` pattern:
frozen atilde LDA legs fit on R1 pools (win/L10 rel1.0 + span/L12
rel0.1), applied unchanged. Legs per item: `probe_frozen_score`
(primary continuous), `probe_primary_score` (secondary continuous),
`posterior_f5` (tertiary; sentinel −1e9 recurs incl. α=0 — median
only, never mean; Gate-0b found it ~0/insensitive in all cells, so it
cannot carry the claim). Binary nasal flags reported for continuity
but carry no endpoint weight on the saturated baseline.

Estimand per cell: paired per-item delta = cell score − own clean
condition score (host clean for C1–C10/C12; mod clean for C11),
median + mean over qualifying pairs, cap-frame items excluded and
counted (§2.7). Clean host->mod gap as effect-size ruler (Gate-0b:
median +3.43, 14/15 positive). Report aligned/unaligned length
strata separately (TRACKC_V2 falsifier 4) and k=2 (C12) stratum
separately; no pooling across strata or panels.

Integrity (fail-closed, per cell): patch_run records (applied
positions, frames, status, Δ provenance per §5) with 15/15 applied
required to read the cell (Gate-0b standard; a cell below that is
reported as machinery-failed, not as a null); α=0 bit-equality (C9:
delta exactly 0.00, frames + wav hash vs clean); STIT audio/EOS/
duration gates as Gate-0b. Neon #18 F6 *local* gates (base-segment
identity + immediate-suffix intelligibility) were NOT part of the
Gate-0b readout — A3 must either land them (§10.5) or carry the
limitation explicitly in every claim sentence. Neon #19 additions
adopted where cheap: prefill assertions (one prefill forward,
seq_len check), pre-insertion prefix zero-delta check, RNG-lock
recording. Final-layer/KV reach check (Neon #19) is satisfied by
design here via the L12-only primary (L12 is above the bypass floor
in the sense that A1 already showed reach; L23 excluded) — state
this explicitly rather than re-deriving a depth profile.

## 7. Falsifiers carried over (all mandatory, pre-registered)

1. **Plumbing identity** (C9, α=0): exact 0.00 paired delta.
   Gate-0b: reproduced panel-wide. Any nonzero = machinery falsified,
   batch stops.
2. **Distant-suffix off-target** (C7; C8 double control): same +2
   shift family, span >= 4 segments downstream. Gate-0b DIST L12
   a1.0 median +0.04 (mean −0.30) vs A1 +1.15. A3 pass requires C7 ≈ 0
   by the §8 null rule while C1 > 0. Prefix controls forbidden.
3. **Wrong-identity donor at same site** (C3/C4, Δ_wrong; C5 Δ_zs):
   Gate-0b WRONGMOD L12 a1.0 median −0.36 (mean −0.77), a0.5 −0.46.
   Builds on the same synthetic same-host length-mark captures.
   Note the asymmetry: C5 (zero-shift) is the cleaner +2-removal
   contrast; if C1 ≈ C5 > C3, the +2-shift reading is excluded even
   if C1−C3 is noisy at N=15.
4. **Layer-0 zero-signal** (C10): inverted anchor — must yield ~0
   (Gate-0b L0 A1 medians +0.15/+0.19, mean outlier-driven at a1.0).
   A C10 effect comparable to C1 falsifies positional-leakage-free
   interpretation (absolute-PE leakage check, Neon #18 F5).
5. **Bidirectional symmetry — diagnostic only** (C11): no pass/fail
   weight (KV bypass); reported with the structural caveat verbatim.
6. **On-manifold / local integrity** (§6): application records +
   STIT gates; local F6 gates if landed. Probe-rise-with-degradation
   = fail closed.
7. **Dose monotonicity** (C1 vs C2; C3 vs C4): Gate-0b primary-leg
   pattern (a0.5 median −0.85 -> a1.0 +1.33) is the cautionary
   template — non-monotone dose downgrades to INCONCLUSIVE, never
   read as support.

## 8. Decision rules (PROPOSED — to be locked before any run)

Calibration anchors from Gate-0b (frozen leg, L12): A1 a1.0 median
+1.15 (mean +1.14, n=22 cell items in falsifier readout); clean gap
median +3.43; DIST +0.04; WRONGMOD −0.36. A3 thresholds below are
proposals for coordinator/Neon to lock or amend BEFORE results;
nothing here is yet pre-registered by virtue of being written down.

- **A3 shared-direction SUPPORTED** iff at L12: (a) C1 median paired
  delta > 0 AND >= 25% of the median clean gap (Gate-0b A1 achieved
  ~33%); (b) specificity S = median[d(C1)−d(C3)] > 0 (paired);
  (c) monotone C2 < C1 (medians, primary leg does not reverse sign);
  (d) C7 within the null band |median| <= 0.25 x C1 median;
  (e) C10 within the same null band; (f) C9 exactly 0 and integrity
  pass in C1/C3/C7. C5 reported alongside: C5 > 0 corroborates,
  C5 ≈ 0 with C1 > 0 reopens the +2-shift explanation (downgrade to
  INCONCLUSIVE on mechanism, direction effect still reported).
- **Composition (weak form)**: additive iff A (§4) median within
  ±0.25 x d(C1) median of 0 AND C6 > C1 (strictly, paired median);
  interference iff A < −0.25 x d(C1); dominance/occlusion otherwise
  (expected default under null partner — must not be upgraded to
  "composes" in prose).
- **NEGATIVE (tested form only)** iff C1 <= 0 or S <= 0 with C3/C7
  nulls intact and machinery verified: LOO-shared direction at L12
  k=1 is not supported on this panel/checkpoint. Per branch-rule
  spirit this routes to the Neon #18 pivot family (equal-length
  mod_A<->mod_B + AR KV masking), NOT to larger-N steering.
- **INCONCLUSIVE** iff any falsifier fails, integrity fails, dose
  non-monotone, interval for C1 or S contains 0, or qualifying N
  drops below 12 pairs after §2 exclusions (bounds reported on the
  full 15). An interval containing zero is not equivalence.
- C11/C12/C13 never rescue a failed primary; C12 is secondary-only,
  C13 claims require their own locked rules if ever approved.
- Scope on any positive: one checkpoint (TRIM25P-S23@500), one panel
  (15 PT nasal pairs), continuous deltas, saturated baseline —
  PROVISIONAL mechanism claim pending independent replication,
  exactly as Gate-0b's verdict was scoped.

## 9. GPU cost estimate

Basis: Gate-0a/0b accounting (`DESIGN.md`: capture ~0.1 GPU-h;
patch entry ~0.2 GPU-h entry-wall). Gate-0b ran 12 entries + 2 DIST
+ 2 WRONGMOD = 16 entries on the same pool.

- Primary A3 (C1–C7, C9–C12; C8 optional): 11–12 patch entries x
  ~0.2 GPU-h ≈ **2.2–2.4 GPU-h**. No new capture entry: Δ_tgt from
  existing host/mod prefill captures (layers 0/6/12/18/23 stored),
  Δ_wrong/Δ_zs from existing wrong-modifier captures (L12 stored;
  sufficient for the L12 primary; C10 L0 uses Δ_tgt only, §3).
  Readout/scoring is CPU (existing readout script pattern).
- Contingent C13 (if approved): double-site panel build (CPU,
  symbol-replacement extension) + 1 capture entry ~0.1–0.3 GPU-h +
  4 cells (both/A/B/none) ~0.8 GPU-h ≈ **+0.9–1.1 GPU-h**, plus the
  two-span machinery (§5.3) which is the real cost centre.
- Non-GPU costs (schedule, not budget): steering-mode implementation
  + pure tests, Δ computation + provenance files, independent review
  (OpenCode wrapper), one-entry worker smoke. These gate the GPU
  spend; do not queue entries before smoke passes.
- Estimate uncertainty: entry-wall 0.2 GPU-h is Gate-0a's estimate,
  not a measured mean over many entries; treat totals as ±50% and
  re-estimate after the smoke entry's wall time is observed.

## 10. Ambiguities / risks needing coordinator or Neon decision

1. **A3 identity (blocking).** Approve the minimal instantiation
   (Neon-faithful LOO steering primary + weak same-site additivity
   C6, C13 contingent) vs. requiring true two-feature composition
   before any A3 run. If composition-first is required, A3 cannot
   start on current assets (§0) and the branch rule needs an owner
   amendment — say so explicitly rather than relabelling C6.
2. **Second feature for C13.** Which articulator feature, from which
   panel? Candidates need verification of existence/captures:
   Kabyle emphasis (mentioned in Neon #18 Q4; no panel found in
   `experiments/prosody/` during this design — NOT verified), a
   second PT site (same nasal feature, two sites — tests span
   composition, not feature composition), or a synthetic second
   symbol diff (length is already used as the wrong-modifier;
   reusing it as feature B confounds falsifier and treatment).
3. **Coordinate system lock.** Symbol (CPE segment) vs token
   INSERTION_2TOK geometry for Δ averaging and anchoring (§2.2).
   Gate-0b continuity argues symbol; Neon #18 text argues token
   (+2 shift, PRIMARY_PURE_INS2). Lock one; report the other stratum
   with bounds. Mixing them inside one Δ is forbidden.
4. **Steering semantics.** Residual-stream (cumulative >= l) vs
   KV-only application; confirm what Gate-0b's A1 blend actually did
   at implementation and mirror it, or justify the change. Also:
   raw-mean Δ (Neon) vs norm-scaled Δ — this design assumes raw
   mean + recorded norms (§3); any scaling changes alpha meaning
   across cells and must be locked with decision rules.
5. **Local integrity gates (F6).** Base-segment identity + suffix
   intelligibility were not in the Gate-0b readout. Decide: land
   them for A3 (extra evaluator work) or pre-register their absence
   as a scope limitation on every claim.
6. **Threshold lock.** §8 numbers (25% of clean gap, 0.25x null bands,
   N>=12 floor, additivity tolerance) are calibrated proposals, not
   locked gates. Coordinator/Neon to lock before implementation;
   changing them after seeing smoke results would void the
   pre-registration.
7. **Panel N and capture completeness.** Primary uses the 15-pair
   pool with complete host/mod/wrongmod captures. Confirm on the
   worker that all 15 wrong-modifier captures + host/mod captures
   at L0/L12 are present and hash-match the Gate-0b lineage before
   locking N; the 28-pair PRIMARY_PURE_INS2 pool would need
   wrong-modifier captures for the other 13 pairs (extra capture
   entry) if the coordinator prefers the larger stratum (also
   changes LOO variance).
8. **LOPO vs leave-one-speaker-out.** Same-speaker pairs in Δ
   estimation (§2) may inflate apparent sharing. Decide whether
   primary stays LOPO (Neon-faithful) with speaker-held-out as a
   sensitivity readout, or speaker-grouped folds replace it
   (fewer, larger folds at N=15 — variance cost).
9. **Review + smoke gate.** New steering mode = substantive
   evaluation-contract change (`docs/REVIEW_POLICY.md`): independent
   review reading actual source/tests + worker smoke (incl. α=0
   bit-equality, Neon #19 prefill assertions) before the batch.
   Results before that are PROVISIONAL; no queue entry stems from
   this draft alone.
10. **Negative-result routing.** §8 routes a clean negative to the
    Neon #18 pivot (mod_A<->mod_B + KV masking). Confirm this is
    still the wanted branch owner-side, since A2 was never run and
    the branch rule says "A1 (or A2) passes -> A3".

## 11. NOT verified by this design

- Token->AR-step alignment in existing captures (TRACKC_V2 already
  records it ABSENT; A3 inherits the anchored-prefill workaround,
  it does not fix alignment).
- Whether stored capture rows suffice for Δ at L0 for Δ_wrong
  (wrong-modifier captures store L12 only per builder flags —
  assumed, to be confirmed on worker before locking §3).
- Whether Gate-0b A1 blend semantics = residual-stream cumulative
  (§10.4) — design assumes; runner specs are the authority.
- Existence of any second-feature panel/captures (§10.2).
- GPU cost beyond the Gate-0a entry-wall basis (§9 caveat).
- Any claim about held-out composition (two features never trained
  together) — C6/C13 test intervention composition in one
  generation, which is necessary but not sufficient evidence for
  the Track C compositionality claim proper.




