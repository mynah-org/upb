# Next phonetic acquisitions after KAVEL — velar-ejective sources audit + scored candidates (Mac-only, 2026-12-28)

Status: DESIGN/ANALYSIS ONLY. Zero SSH/GPU/dataset-downloads. Light web use:
two searches (Common Voice Georgian scale; Amharic ejective inventory) and one
Wikipedia fetch (Amharic phonology) — all labelled DOCUMENTED-WEB below and
requiring re-receipt at acquisition. No candidate authorizes training until
its preregistration is committed and reviewed (AGENTS.md).
Budget context: 230.23/380 GPU-h used, 149.77 remaining (night-2 snapshot
2026-12-27T23:23Z, `reviews/20261227_night2/staging-stage0/out/budget_snapshot_night2.json`).
All GPU-h figures are labelled charged-band estimates (SHORTLIST precedent).

Sources read: `PLAN.md` §13.40; `FINDINGS.md` (S72-02/06/07, S73-01/03);
`reviews/20261227_prep/acquisition/SHORTLIST.md` + configs;
`reviews/20261227_evening/CURRICULUM_UPDATE.md` + `KAVEL_V1_PREREG.md` +
`tamil/*`; `reviews/20261227_night2/NIGHT2_RECEIPT.md`;
`reviews/20261225_phonetic/{SELECTION,ATLAS,AMHARIC_PREP,RERANK_DECISION_NOTE,NEON_RECONCILIATION,KA_DOSE_READOUT_V1}.md`
+ probe receipts; `docs/{MODEL_CAPABILITY,DONOR_ATLAS,MODEL_REGISTRY}.md`;
`docs/datasets/REGISTRY.md`.

## 0. Corrections to inherited premises (read first)

1. **"Amharic has no velar ejective" is refuted as stated; velar density in
   snapwre is UNKNOWN, not absent.** The repo census
   (`RERANK_DECISION_NOTE.md` addendum, worker-verified 2026-12-26) counted
   only four ejective fidels (ጠ 12,368; ጸ 2,597; ፀ 844; ጰ 4) and never
   counted the ቀ-series. The fetched Amharic phonology inventory
   (DOCUMENTED-WEB) lists ejectives pʼ tʼ tʃʼ **kʼ kʷʼ** and assigns the
   ቀ-series rows to /kʼ/. `DONOR_ATLAS.md` Mixed23 labels independently
   carry am kʼ 3,154 unique tokens (legacy labels, different corpus — not
   merged with the snapwre census). What survives from the old claim:
   coronal mass is certain (ጠ 12,368 tok / 439 spk), qʼ is genuinely absent
   (no uvular-ejective row in either record; `RERANK_DECISION_NOTE.md`
   "qʼ absent" stands), and snapwre kʼ supply is **uncounted**. Any velar
   claim for Amharic waits on a ቀ/ቈ-series recount (LAN CPU step 0, Card 2)
   and route-freeze confirmation of the series value against a published
   inventory — Wikipedia alone never freezes a route.
2. **Georgian exhaustion is split-specific.** KAVEL v1 (120) + v2 (99) =
   219 unique velar sentences consumed the FLEURS `ka_ge` **train-donor**
   velar supply (v2 receipt: filename-disjoint from v1 + 31 KABIG vel ids;
   "Panel v2 exhausted the velar-EJ donor supply", NIGHT2_RECEIPT addendum).
   Combined vel/EJ paired n=34; velar deltas +0.09/+0.15/−0.06 (CI and
   Manski incl. 0) stay unestablished at doubled n, while labial deltas
   +0.49/+0.51/+0.37 exclude 0 (Manski@1.0 still incl. 0). Dev/test velar
   sentences were never donor supply — they are the remaining FLEURS eval
   reserve (VE1). Do not repeat KAVEL on the train pool; VE1/VE2 below are
   different supply with different separation contracts.
3. **Parent naming.** The frozen acquisition parent is **D3A3000**
   (`SEQSTEP5D3AAR-S23/train/checkpoint_003000.pt`, sha `cdcf1bf1…`; ATLAS
   lineage table; SHORTLIST parent note). D3b@3000-R1
   (`SEQSTEP5D3BAR-S23R1`, `ee831b2b…`) is the same recipe plus PT replay
   context-expansion (196 rows/52 spk) and serves as gallery candidate.
   Cards below name D3A3000 as primary parent for comparability with the
   ka dose curve (read vs D3a parent); a preregistration may substitute D3b
   only before any run, never mid-comparison. TAMIL1 stays excluded as a
   parent (research-only; Gate-1 aggregate leg FAIL, §13.40/4).

## 1. Velar-ejective source audit

Current backbone need: labial ejective pʼ is CONFIRMED-acquired at ≤500
steps (3 seeds; S74-07); velar kʼ is the only open leg of an otherwise
confirmed trait, and coronal tʼ is exploratory-only (codec tier FAIL,
lo .754). Marginal gain below = gain vs D3A3000/D3b lineage + screens
(KABIG, KAVEL1+2, KA dose v1), i.e. what each source adds beyond "ʼ on
labial hosts, velar undecided".

| ID | Source | Licence (record) | Hours / speakers | IPA route readiness | Contrast density | Measurement path | Verdict |
|---|---|---|---|---|---|---|---|
| VE1 | FLEURS `ka_ge` dev+test remainder (eval supply) | CC BY 4.0, rev `70bb2e84…` RECORDED | ka-specific dev/test counts BLOCKED-absent locally (census 2,879 rows / 16,519 EJ tok incl. kʼ 2,842, qʼ 2,253 measured on worker; per-config train ~2,100–3,400) | READY: `letter_route_mkhedruli_v1_NOT_MIT` receipted per-row in FLEURS builds; same builder re-run receipts the remainder | Velar sentences exist by construction (dev built from dev+test in `ka_donor_prep.py`); exact velar-sentence count uncounted locally | BEST: frozen domain-adapted lab/vel probes (KABIG/KAVEL readout instrument, legs PASS) apply unchanged — same corpus/channel as calibration | **READY-FOR-LAN (measurement-only, Card 1)** after CPU census |
| VE2 | Mozilla Common Voice `ka` scripted speech (Data Collective) | CC0 card tag CONDITIONAL: HF repos withdrawn Oct 2025; Data Collective terms must be pinned at download (REGISTRY `common_voice_22_mirror`) | Locally `null`. DOCUMENTED-WEB: CV 28.0 datasheet 334,228 clips / 494.01 h recorded (261.94 h validated) / 3,151 speakers; CV 23.0: 227,211 clips / 331 h (167 h validated) / 2,771 speakers — re-receipt at pin | READY-BY-TRANSFER: CV transcripts share Mkhedruli orthography; letter route transfers, new per-row receipt required; never MIT claim | Sentence prompts are crowd-read sentences (140,703 unique in CV28.0); velar-EJ sentence yield must be counted at build (est. ample at this scale, NOT verified) | Frozen ka probes need channel re-validation (CV mic/channel vs FLEURS studio): REAL+codec tiers on CV real speech before readout counts confmatory | **READY-FOR-LAN conditional (Card 1 preferred supply; CPU channel check first)** |
| VE3 | snapwre/amharic-speech (coronal certain; velar uncounted) | CC BY 4.0 rev `4861d644…` RECORDED; provenance audit still required at receipt | 51.547 h / 16,866 clips / 493 spk (train 360), speaker+prompt-disjoint; LUFS median −27.8 (gain staging + level QC at donor prep) | BLOCKED-spec: orders 1/6 arbitrated (§13.34); labialised series, QH/KX functions, tied/untied affricates, final order-6 schwa, CH recount open; no freeze/receipt/review; eSpeak `-v am` collapses ejectives (cross-check only) | Coronal tʼ 12,368 tok/439 spk + tsʼ 3,441 tok certain; **kʼ/kʷʼ density UNKNOWN** (ቀ-series never counted — §0.1); qʼ absent | NONE today: am floor .483 INVALID (PER void); ka-recipe probe rebuild required; coronal codec tier is the known failure point (ka cor lo .754) | **DESIGN-ONLY (Card 2)**; CPU unblock sequence is LAN-executable, training is not |
| VE4 | FLEURS `am_et` | CC BY 4.0, same rev `70bb2e84…` | Per-config ~10 h card; no speaker_id (gender only) | Same BLOCKED fidel route as VE3 (own build still required) | Coronal ejectives present; velar uncounted; smaller than VE3 on every axis | NONE (same as VE3) + pseudo-speaker ceiling | **REJECTED (dominated by VE3)** — listed for completeness |
| VE5 | Hausa kʼ (BibleTTS / CV22 `ha`) — outside named scope, noted | CC BY-SA 4.0 (ShareAlike quarantine) + CV22 CC0 conditional | BibleTTS 101.5 h but **2 speakers**; Mixed23 labels ha kʼ 1,133 | No receipted route locally | kʼ phonemic; implosive/tone co-occur | NONE; floor .408 INVALID (ZS1) | **RULED OUT** (2-speaker cap + ShareAlike + invalid floor); no LAN action |
| VE6 | Other Georgian: `foldl/deda-ena`, LDC Babel/MATERIAL, MLS | deda-ena ~1,185 h "noncommercial research" (DOCUMENTED-WEB snippet) — incompatible; LDC packs membership-commercial; MLS has no `ka` (8 languages) | — | — | — | — | **RULED OUT** (licence/availability); CV (VE2) is the open Georgian supply |

### 1.1 Per-candidate notes (separation + marginal gain)

- **VE1 FLEURS dev/test remainder.** Train/eval separation: dev+test were
  the eval side of every ka build (`ka_donor_prep.py`: donor=train,
  dev=dev+test); using their velar remainder as *eval* items preserves
  separation vs the train donor by construction. Caveat: the KA dose-v1
  panel (57 aligned items, female_dev pseudo-speaker) already drew from
  dev — the Card-1 census must subtract every previously-used sentence id
  (KABIG vel 31 ids, dose panel, KAVEL excluded sets) before freezing.
  Marginal gain: **high per GPU-h** — it is the only velar supply where the
  calibrated probe transfers without a channel re-validation, and it
  decides the open leg on the *existing* D500/D1000 checkpoints (0 training).
  If the remainder velar count is <100 unique sentences after subtraction,
  VE1 alone cannot meet the ≥100-cluster precondition and VE2 becomes
  primary (pre-registered fallback in Card 1, not an ad-hoc mix).
- **VE2 Common Voice ka.** Separation: CV carries `client_id` + official
  train/dev/test splits — speaker-disjoint donor/eval assertable (unlike
  FLEURS pseudo-speakers), and sentence-disjointness vs KAVEL panels is
  checkable by normalized-text hash. Two costs VE1 avoids: (a) Data
  Collective terms pin + archive hash at download (symmetric both workers,
  AGENTS rule 11); (b) probe channel re-validation — CV recordings are
  crowd microphones, so REAL+codec tiers must pass on CV speech or the
  readout caps at exploratory. Marginal gain: **highest ceiling** — at
  DOCUMENTED-WEB scale (262–494 h, ~3k speakers) VE2 ends the supply
  problem permanently and also enables a *training* donor if Card 1 reads
  velar-absent (conditional follow-on, Card 1 falsification branch).
  Velar sentence yield is uncounted — counted at build, never assumed.
- **VE3 snapwre Amharic.** Separation is the strongest in the audit
  (real speaker_ids, prompt-disjoint splits; AMHARIC_PREP). Marginal gain
  vs current backbone is **trait-generality**, not velar supply per se:
  coronal tʼ/tsʼ on untrained hosts in an untrained language is the
  cross-language host-composition leg the ka screens cannot provide, and
  *if* the ቀ recount finds kʼ mass, an Amharic kʼ cell would test velar
  transfer without Georgian phonotactics (CCC clusters) confounding.
  Until the recount + route freeze + probe validation land, expected gain
  is unpriceable — training today buys INCONCLUSIVE by construction
  (SHORTLIST C4). Gain staging is mandatory donor-prep (median −27.8 LUFS).
- **VE4/VE5/VE6** contribute no marginal gain at any price available to
  this program; recorded so they are not re-proposed.

Exact blockers (fail-closed wording for STATE):
VE1 — dev/test velar remainder count + used-id subtraction (CPU census).
VE2 — Data Collective pin; velar yield count; probe channel tiers.
VE3 — fidel route freeze (5 open points, §1 VE3) + ቀ recount + am coronal
probe REAL+codec tiers. VE4 dominated. VE5 licence/speakers/floor. VE6 licence.

## 2. Additional high-marginal-value candidates (beyond ejectives)

Scored from repo evidence only. "Measurable now" = a calibrated joint cell
exists today; "measurer-blocked" = identity claims impossible regardless of
training until a CPU instrument passes (marking-level reads may still exist).

| ID | Candidate | Measurable now? | Marginal-value rationale | Exact blocker / CPU path | Verdict |
|---|---|---|---|---|---|
| X1 | **Clicks refinement**: place-type discrimination ǃ\|ǀ (+ ǂ) on hull xh / zu speech | **NO — measurer-blocked.** Presence only: DEVELOPMENT detectors (zu AUC .839, xh .892, old lab 2026-11-27, not re-verified); type .53–.70 not separable; recogniser emits no clicks; zu floor .341 fails quotable gate | Clicks are hull trait (xh in G1; Mixed23 ǀ 1,337 / ǃ 980 / ǁ 836 unique) never jointly measured (rungs d/e UNKNOWN, ATLAS §5). ǂ is the only absent click place (zu 105 tok, below min). A type classifier grades the hull's existing exposure at 0 GPU-h and prices any future accompaniment (aspiration/nasal) claim | CPU click-type classifier, speaker-disjoint + codec tier (`DONOR_ATLAS` §6 priority 4); no new donor needed ("no new click donor" in the atlas recipe) | **CPU tranche READY-FOR-LAN; training BLOCKED-measurer** |
| X2 | **Retroflex lateral ɭ joint measurer** (ta donor slice) | **NO (joint) — measurer-blocked.** Latest calibration: FAIL_REAL both runs (TAMIL_TRANSFER §3; PLAN §1934-35). Marking pooled .93 / final .986 validated per DONOR_ATLAS — marking ≠ identity (NDR-02) | ɭ has zero Hindi donor mass to reuse (no Mixed23/G1 labels) and 4,032 ta tokens (medial 2,941 / final 1,091): it is the purest "new segment, no reuse shortcut" cell in the retroflex system, and TAMIL1's stop curve (.880→.991) cannot speak for it. Per-context availability is ample for a rebuild | CPU per-context joint rebuild (medial/final cells separate; pooled cells REJECTED before); Tamil donor already on workers (1,667 rows staging-ta1). Training any ɭ claim waits on the joint pass; TAMIL1 lateral reads stay NO-CLAIM meanwhile | **CPU tranche READY-FOR-LAN; acquisition BLOCKED-measurer** |
| X3 | **Emphatic extension**: tˤ\|t per-context joint rebuild + U6 cross-voice (kab probes on ar speech) | **PARTIAL — closest to measurable-now.** zˤ\|z joint YES (only (e)-YES sibilant cell; marking .976, identity .9952); q\|k place identity YES (.981). But tˤ\|t REJECTED pooled, sˤ identity INVALID, ħ/ʕ identity NONE | ˤ is the one axis with causal (f) evidence (ablation 0.73→0.07; injection +0.45 [0.36,0.55]) yet its stop-host leg — the pair-coverage question — is unmeasured. Per-context tˤ availability is sufficient (initial 140, medial 883, final 114 marked vs twins, DONOR_ATLAS:457). U6 revalidation (0 GPU-h) decides whether kab-calibrated cells transfer to ar voices before any extension training is priced | CPU recalibrations only: tˤ per-context joint cells + U6 on ar real speech. No donor download (kab1b on workers; tarball-hash gap still bars *new* kab training pools, not CPU measurement on receipted real speech — confirm scope at prereg) | **READY-FOR-LAN (CPU measurement tranche); extension training DESIGN-ONLY until cells pass** |
| X4 | **Tone axis**: yo F0 instrument (H\|L, M\|L separate cells) → Igbo tone + k͡p readiness | **NO today — measurer-blocked, CPU-buildable.** Tone UNTESTED (yo H\|L .78 PARTIAL, M\|L .59 unusable; STIT drops tone by default); yo floor .446 uncalibrated; k͡p NONE | Tone is the only suprasegmental axis with hull mass (yo H/L labels, M unmarked). One 0-GPU-h instrument on existing yo real speech decides two languages (SHORTLIST C8) and is the precondition for any tonal acquisition claim — highest axis novelty per CPU-hour in this set | CPU F0-contour classifier, speaker-disjoint validation (H\|L and M\|L separate; codec tier per lab precedent). Igbo (FLEURS `ig_ng` CC BY; CV22 `ig` conditional) training stays BLOCKED until instrument passes; yo EOS fragility (19/60 caps) is co-primary on any yo-touching arm | **READY-FOR-LAN (yo instrument CPU); ig training BLOCKED-measurer** |

Considered and deferred (for the record): **nasal-vowel joint extension**
(PT ɐ̃\|ɐ / ũ\|u REJECTED at AUC .837/.838; FR marking QUOTABLE/PARTIAL) —
marking-level measurable now, joint blocked twice over, and the axis is
partially covered (PT in lineage, FR diagnostic arms). Revisit only if a
joint rebuild is attempted for X1–X4-class reasons; no LAN slot proposed.
Also deferred unchanged from SHORTLIST: Gujarati breathy (VOT unbuilt),
Finnish/Japanese quantity (no duration instrument), Zulu-as-language
(click-blind recogniser; X1 subsumes its decidable question).

Ranking logic: X3 and X4 are 0-GPU-h CPU tranches that unblock training
questions (emphatic stop-host composition; tonal axis). X2 is the same
class for the retroflex system. X1 is slightly behind X3/X4 only because
its detector needs re-verification from an old lab before the type build
starts. None of X1–X4 authorizes training in the next window; all four
are sequenced as Stage-0 CPU work (§4) so their verdicts price the
window after.

## 3. Top-2 LAN-ready experiment cards

Machine-readable companion: `candidates2.json` (same directory). "LAN-ready"
= preregistration text frozen here with gates written before results;
queueing stays with the coordinator after hash-pinning both workers
(AGENTS rule 11). Pool-build rules below are specifications, not executed.

### Card 1 — KA-VEL2: velar decisiveness on fresh eval supply (measurement-only, 0 training)

- **Hypothesis.** The ka-trained ejective trait holds on velar hosts:
  existing D500/D1000 checkpoints beat matched FS0 on velar kʼ recall
  (twin FA controlled) on sentences never used in KABIG/KAVEL1+2.
  Null (decisive form): velar Δrecall excludes the PASS region at
  preconditions met → capability is place-memorised (labial only) at
  tested doses; any velar *training* follow-on then needs its own
  preregistration (CV donor candidate, VE2) — this card authorizes none.
- **Prior evidence.** For: labial CONFIRMED (combined Δ +0.49/+0.51/+0.37,
  CI excl. 0; D500 point-negative velar on 2/3 seeds is the counterweight).
  Against decisiveness so far: combined vel n=34 paired, Δ +0.09/+0.15/−0.06
  incl. 0; coverage below Manski decisiveness. This card exists because
  the train-donor panel route is exhausted (§0.2), not because the
  question changed.
- **Parent / arms (exact lineage roles).** No new training. Arms are the
  existing KAEJ2AR2-lineage checkpoints read by KAVEL1+2 — **FS0**
  (D3A3000-era replay-only control), **D500**, **D1000** — identities +
  SHA-256 recorded in Stage-0 (KAVEL_V1_PREREG Stage-0.2 form, verified
  not assumed; BLOCKED-absent locally). Parent of the lineage is
  D3A3000 (`cdcf1bf1…`). TAMIL1 plays no role.
- **Pool build rules (specification only).** Eval supply, in priority
  order: (1) VE2 CV `ka` held-out slice (official test split preferred;
  speaker-disjoint from any future donor by `client_id`); (2) VE1 FLEURS
  dev+test velar remainder **only if** VE2 pin/channel check fails —
  never mixed into one panel. Selection: rows containing ≥1 kʼ (letter
  route ქ) in initial/intervocalic primary contexts (KAVEL selection rule
  verbatim), normalized-text-disjoint from KABIG vel (31 ids), KAVEL v1
  (120) and v2 (99), and the KA dose-v1 panel; duration 2–20 s; prompt ≠
  target utterance. Target 120 unique sentences (range 110–150 per Stage-0
  ρ audit; resize once, new SHA). Manifest frozen by SHA-256 and committed
  **before any generation**; per-item source id, IPA + route
  (`letter_route_mkhedruli_v1_NOT_MIT` for FLEURS/CV text — never MIT
  claim), licence status (FLEURS CC BY 4.0 / CV CC0-as-pinned), speaker id
  or gender+split pseudo-tag recorded. Two-build equality receipt required.
- **Controls.** FS0 matched continuation is the primary contrast; KABIG
  lab panel reused as-is is the positive control (known PASS must
  reproduce or the readout is invalid). No parent-arm training control.
- **Measurement instrument + calibration plan.** Frozen domain-adapted
  ka vel/lab probes (KAVEL readout instrument; thresholds unchanged, no
  recalibration inside this preregistration). For VE2 supply only,
  Stage-0 channel check first (0 GPU-h): REAL + codec round-trip tiers
  on CV real speech, speaker-disjoint; **fail → readout caps at
  EXPLORATORY-channel** and VE1 fallback governs. For VE1 supply the
  instrument transfers unchanged (same corpus as calibration).
- **Gates (frozen, KAVEL form).** Preconditions: coverage ≥0.74; ≥100
  sentence clusters with selected tokens; Δ CI halfwidth ≤0.15.
  Primary: velar Δrecall (D500−FS0, D1000−FS0), sentence-cluster bootstrap
  10,000× (seed fixed in prereg), Manski bounds beside every rate,
  alignment coverage reported. PASS: KABIG-form legs all PASS (Δ CI-lo
  beyond registered threshold) with twin FA ≤ gate; conjunctive gate =
  lab PASS (known) AND vel decisive. Retention legs: none (no training);
  generation EOS caps reported descriptively vs FS0.
- **Falsification / stop rules.** Preconditions met + decisive FAIL →
  velar absent at D500/D1000 (tested form); trait claim narrows to
  labial. Preconditions unmet → INCONCLUSIVE-power; panel resized once
  with new SHA (no gate weakening). Coverage <0.74 → selection audit
  before re-panel. Probe recalibration need → STOP (new prereg).
  Channel-tier fail on VE2 → EXPLORATORY cap or VE1 fallback (above).
- **Cost (labelled estimate).** Generation ~0.3–0.6 GPU-h (3 arms ×
  3 seeds × ~120 sentences ≈ 1,080 items; KABIG 389 wav ≈21 min/arm
  precedent). Stage-0 census/channel check 0 GPU-h (worker cpu.sh).
  Training 0 GPU-h.
- **Status.** **READY-FOR-LAN after Stage-0** (pool census + used-id
  subtraction + checkpoint identities + VE2 pin/channel check if VE2).
  Exact blockers until then: velar remainder/yield counts (uncounted
  locally), FS0/D500/D1000 SHA identities (worker registry), CV terms
  pin if VE2. Clone shapes: KABIG GEN family via deployed queue JSON +
  `ka_readout2` trio-v2 rescore + paired cluster bootstrap (KAVEL form).

### Card 2 — AM-EJ1: Amharic coronal (± velar if counted) ejective transfer screen (DESIGN-ONLY)

- **Hypothesis.** The ʼ trait trained via Georgian transfers across
  language/hosts: D3A3000 + snapwre coronal-ejective donor (FS0-matched)
  acquires am tʼ/tsʼ joint recall (twin FA controlled) where FS0 does
  not. Secondary (only if Step-0 recount earns it): am kʼ cell —
  velar transfer without Georgian cluster phonotactics. Null: no
  coronal gain at dose → trait is donor-language-bound in tested form.
- **Prior evidence.** For: labial trait CONFIRMED cross-host within ka
  (pʼ at ≤500 steps); snapwre is the best-documented donor in the repo
  (51.547 h, 493 spk, disjoint; ጠ 12,368 tok). Against: ka coronal probe
  codec tier FAIL (lo .754) — the am coronal measurer inherits exactly
  this risk; am floor .483 INVALID voids PER legs; route unfrozen.
- **Parent checkpoint (exact).** D3A3000 =
  `SEQSTEP5D3AAR-S23/train/checkpoint_003000.pt` (EMA, sha `cdcf1bf1…`).
  D3b@3000-R1 substitution only by pre-run prereg amendment (§0.3).
  TAMIL1 excluded as parent. EOS note: parent caps8 2.26% > 2.0% —
  EOS deltas vs parent are co-primary (paired form), never threshold-fudged.
- **Pool build rules (specification only; no build executed).** Donor =
  snapwre **train** split only; eval = snapwre **test** split
  speaker-disjoint (official speaker-disjoint splits asserted in receipt;
  clip→speaker dedupe audit first). Inclusion: rows with ≥1 ጠ/ጸ/ፀ ejective
  in primary contexts; twin balance ≈1:1 plain/aspirated/voiced tokens
  from same series rows (am plain series is unaspirated — hard-negative
  structure re-derived at freeze, not copied from ka); speaker cap and
  ≥5 tokens/(place×context) cells by coverage selection; bounds-trimmed
  audio, prompt ≠ target, ≥5 s prompts; gain staging + LUFS QC (median
  −27.8 LUFS). IPA = hand-built fidel letter route validated against a
  published inventory + eSpeak cross-check, labelled NOT-MIT, frozen as
  `letter_route_ethiopic_v1_NOT_MIT` with per-row route status; **no row
  trains before the freeze receipt exists**. Velar rows (ቀ/ቈ series)
  enter **only** via the Step-0 recount gate below; until then kʼ labels
  are excluded, not guessed. Reception: two-build equality + STIT receipt.
- **Arms (FS0/dose).** FS0 control (replay-only, matched to max dose,
  same saves) + donor arms at **500 and 1000 steps** (saves 100/250/500/
  1000; 1000-step primary per ka dose precedent; extension to 2000 only
  on monotone pre-registered rise). Seeds 11+23 for primary dose;
  seed 47 held as replication reserve. Donor share/replay frozen from
  trainer config at prereg (exposure math recorded, never assumed).
- **Controls.** FS0 matched continuation (primary); parent D3A3000
  generations on the am panel (zero-shot cell — without it, transfer
  readings cap at DESCRIPTIVE_NO_PARENT); ka labial panel as positive
  control that the lineage checkpoint still carries the trait.
- **Measurement instrument + calibration plan (CPU, blocking).** Step 0:
  ቀ/ቈ-series recount over snapwre `sentence` (kʼ/kʷʼ tokens + speakers)
  — minutes on retained metadata; result recorded either way (supply
  found / not found). Steps 1–4 (AMHARIC_PREP order): token extraction
  speaker-disjoint; per-place multiclass probes (coronal tʼ/tsʼ;
  velar kʼ only if Step 0 earns mass ≥ probe minimums); validation tiers
  REAL → codec round-trip (**blocking**; ka coronal lo .754 precedent) →
  RT-hull FA → TTS-domain FA with domain adaptation frozen before
  readout. Bars: identity_calib form (AUC ≥.90 point / BA ≥.85,
  ≥20/class/half) or pre-registered downgraded ceiling (marking-level,
  exploratory) — chosen **before** results. PER legs void (floor .483).
- **Gates (acquisition + retention, conjunctive).** Acquisition PASS:
  joint recall + twin-FA legs vs FS0 (paired, common samples; Manski
  bounds + coverage beside every rate) at primary dose, both seeds'
  point form per prereg. Retention PASS (all required): AR q\|k +
  ʕ\|ħ probe legs NI −0.10/twin FA ≤.05-form vs parent; DE/ES/PT paired
  PER point ≤+.015 AND CI-hi ≤+.015 (else RETENTION_SCREEN_PROVISIONAL
  + n=500 escalation); EOS paired-delta STOP-harm form. Replay-protected
  pool mandatory (`replay_plusar` shape incl. ar minima, EXPECTED draws
  pre-registered; Σm_c > D refuses the pool) — **never the KAEJ1
  zero-AR shape** (S72-07 dose-monotone AR damage +.022/+.042/+.062).
  Any leg INCONCLUSIVE ⇒ no promotion claim (fail-closed).
- **Falsification / stop rules.** Route freeze fails review → STOP
  (design stays). Coronal codec tier fails → claim caps at
  marking/exploratory; no acquisition PASS possible. Step-0 velar supply
  absent/thin → velar leg recorded NO-SUPPLY, coronal primary stands.
  Retention FAIL with FS0 intact → donor-interference reading; screen
  result scoped to recipe, lineage use barred until AR-protected retrain.
- **Cost (labelled estimate).** CPU unblock (recount + freeze + probe
  tiers) 0 GPU-h. Screen *if unblocked*: ≈2–3 GPU-h charged (2 seeds ×
  1000-step primary + FS0 + readouts; ka screen precedent ~2–3 h).
  Routine-readout/generation inside the same band.
- **Status.** **DESIGN-ONLY / BLOCKED.** Exact blockers, in order:
  (1) fidel route freeze — 5 open draft points (labialised series,
  QH/KX functions, tied-vs-untied affricates, final order-6 schwa,
  CH-series recount) + independent review; (2) ቀ-series velar recount
  (determines whether a velar leg exists at all); (3) am coronal probe
  REAL+codec validation. LAN window may execute (1)–(3) as CPU work;
  no training entry is queueable until all three receipt PASS.

## 4. Recommended LAN order (next window)

1. **Stage-0 CPU (0 GPU-h):** Card-1 census (VE1 remainder + used-id
   subtraction; VE2 pin + velar yield + probe channel tiers; checkpoint
   SHAs) → Card-2 Step-0 recount → X3/X4/X2/X1 instrument tranches in
   that value order (all 0 GPU-h; X1 starts with detector re-verification).
2. **Card 1 generation** (~0.3–0.6 GPU-h) as soon as Stage-0 receipts pass.
3. **Card 2** enters the queue only on freeze + probe PASS receipts;
   otherwise its CPU steps are the deliverable and GPU stays for
   already-gated work. No card here bypasses preregistration review.

## NOT verified

- VE1 dev/test velar counts; VE2 velar yield, pinned terms, and probe
  channel tiers (web scale figures are DOCUMENTED-WEB snippets, CV28.0/
  CV23.0 datasheets — not locally receipted); FS0/D500/D1000 checkpoint
  SHAs (worker registry); snapwre ቀ-series counts and series→/kʼ/ value
  confirmation against a published inventory (Wikipedia fetch is one
  web source, processed page truncated — fidel-table line quoted, full
  table not independently checked); am probe feasibility (codec tier
  unbuilt); X1 detector re-verification; X2/X3/X4 instrument builds.
  No worker was contacted; no pool was built; no result above is new
  measurement — every number is quoted from a cited local receipt or
  labelled DOCUMENTED-WEB.
