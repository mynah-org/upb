You are an independent scientific co-investigator reviewing LAN-readiness
preparation for UPB (compact shared phonetic backbone TTS). Read-only
review: judge the five documents below; do not propose editing files or
running commands. Confirm the END OF INPUT marker and file count in your
first line. Separate measured facts from hypotheses. End with a verdict
per question (Q1-Q4) and one overall verdict.

Coordinator-verified facts you may take as given: (a) voice conditioning
in this architecture is a per-frame LINEAR map producing sequential
prefix tokens — NO pooling anywhere (upbn/train.py assemble, verified);
(b) the Tamil screen inherited a zero-Arabic replay pool (builder-proved)
so its checkpoints are research-only pending a fail-fast retention gate;
(c) ka labial-ejective trait acquisition is confirmed, velar is
inconclusive-power; (d) PLAST selective-freezing adoption gates are met
in only 1/2 seeds and a step-size screen is still owed; (e) PT Mimi-latent
domain shift: RT->RT .868, RT->GENmimi .511, GENmimi->GENmimi .527 <
GENmimi->GENflow .618 (possible frame-lag capture defect).

Q1 (acquisition shortlist): is the ranking by information gain sound?
Which candidate's measurer/blocker analysis is weakest? Is any proposed
"READY" actually blocked by a hidden dependency (parent identity, replay
census, panel existence)? What is the single most informative experiment
for the next LAN window given a 380 GPU-h cumulative ceiling with ~152
remaining?

Q2 (expressive fidelity): given sequential (unpooled) voice conditioning,
the proposed causal battery crosses prompt content x speaker x style
manipulations at fixed target/IPA/seed. Does it isolate content vs style
transfer? What confounders remain (prompt length in tokens confounding
style manipulations? same-seed determinism overstating stability?
measures not calibrated for generated speech)? Is any cell unnecessary
or any decisive cell missing?

Q3 (EOS prep): E1 trains a residual-content head on free-running
captures; E2 Stage-0 sweeps frame lag -5..+5 on GENmimi posteriors
before any representation-space claim. Are the negative controls
sufficient toiti distinguish clock/VAD/text-leakage? Is the lag sweep the
right first diagnostic for the .527 anomaly, or could alignment/span
pooling dominate it?

Q4 (regression battery): SCREEN (donor-cell + FS0 delta + EOS) then FULL
retention legs only for passers, with a replay-superset census as
fail-fast Gate 0. Are the tier gates statistically sound (paired NI
forms, INCONCLUSIVE-by-construction for uncalibrated legs)? Where could
the battery still pass a bad acquisition or block a good one?

For each question give the single most important correction. Be decisive:
ADOPT / REVISE / REJECT per question.

=== FILE 1: acquisition/SHORTLIST.md ===

=== FILE 1: acquisition/SHORTLIST.md ===
# Next phonetic acquisitions — information-gain shortlist (Mac-only, 2026-12-27 prep)

Status: DESIGN/ANALYSIS ONLY. Zero SSH/GPU/downloads used. Every number is
quoted from a local receipt cited inline; anything needing a worker is
labelled BLOCKED-absent with a retrieval note. No candidate below authorizes
training until its preregistration is committed and reviewed (AGENTS.md).
Budget context: ceiling 380 GPU-h (owner-set, unchanged); last snapshot
227.751/380 at the §13.36 last gate (`PLAN.md` §13.36). All GPU-h figures are
**labelled estimates** (charged-band precedent, not metered GPU-seconds —
`CURRICULUM_DESIGN.md` §1.5).

Sources read: `docs/MODEL_CAPABILITY.md` (capability atlas), `docs/DONOR_ATLAS.md`
(six-layer donor atlas), `docs/MODEL_REGISTRY.md`, `reviews/20261225_phonetic/SELECTION.md`
+ `ATLAS.md` (the SELECTION/DONOR selection docs), `reviews/20261227_macwindow/CURRICULUM_DESIGN.md`,
`reviews/20261227_evening/CURRICULUM_UPDATE.md`, `reviews/20261227_evening/tamil/*`,
`reviews/20261227_evening/plasticity/PLASTICITY_AUDIT.md`, `reviews/20261227_evening/KAVEL_V1_PREREG.md`,
`reviews/20261226_night/NIGHT_NOTES.md`, `PLAN.md` §13.33–13.37, `FINDINGS.md`.

## 0. Four distinctions the atlas forces (never conflated)

The capability atlas grades seven rungs that **do not imply the next**
(`ATLAS.md` “How to read”): (a) in schema inventory → (b) observed in a named
manifest → (c) exposed in training (donor draws × passes, replay rows actually
drawn) → (d) recognised by a calibrated measurer (speaker-disjoint real-speech
gate, marking-only ≠ joint) → (e) learned (generated recall **and** twin FA on
common samples, paired vs parent; PER alone never reaches (e)) → (f) causally
controllable → (g) compositional generalisation to never-trained hosts.
`capability_atlas.py` fail-closed grades: `MEASURED` requires `calibrated`
exactly True, scored ≥20, fractions ≥0.9; `UNSUPPORTED_INSTRUMENT`
(`calibrated:false`) beats sample grades; `NO_EVIDENCE` recall is null, never 0
(`CURRICULUM_DESIGN.md` §1.2). The donor atlas says the same in six layers:
labels/exposure (L2) are never read as capability (L4–L6) (`DONOR_ATLAS.md` §1,
§5 items 1–5: “labelled but not a capability”, “demonstrated in-language,
bound to the donor voice”, “labelled, never verified”).

Consequences applied to every candidate below:

- **Coverage-only** (a)+(b) present, grade ≠ MEASURED → still needs exposure;
  never counted acquired.
- **Exposure-only** (c) present, no passing (d)+(e) verdict → competence
  undecided. EXPECTED draws are never relabelled realised.
- **Marking-only** (modifier detected at expected position) ≠ segment identity
  (NDR-02). Detector evidence is a prior, not an acquisition.
- **Recognizer coverage ≠ measurer validity.** PER floors >0.30 are
  UNCALIBRATED, >0.40 INVALID_EVALUATOR (hi .547, ta .479, am .483 fail closed;
  `MODEL_CAPABILITY.md` §2/§4.1, `ATLAS.md` §6). A floor blocks PER legs only;
  a calibrated hidden-state probe can still decide its cell.

Candidate categories used (one primary tag each, sub-tags where needed):
**ABSENT** segment (no (b) mass) · **PRESENT-NOT-ACQUIRED** (b)+(c) yes,
(e) undecided/absent · **MODIFIER-ON-SOME-HOSTS** (e) yes on trained hosts
only · **NEW-HOST×MODIFIER** untrained combination of carried parts ·
**MISSING-CONTRAST** twin cell never jointly measured · **MISSING-CONTEXT**
position/quantity/prosody cell untrained · **MEASURER-BLOCKED**
(d) absent/rejected → claims impossible regardless of training.

## 1. Candidate table (8 trait-first candidates, ranked)

Ranking follows `CURRICULUM_UPDATE.md` LAN order where it applies (KAVEL →
Tamil retention → PLAST control → Amharic arbitration), then
`CURRICULUM_DESIGN.md` §3 / `SELECTION.md` value order among blocked rows
(value sequences the CPU unblock; it never exempts a gate). Cost classes are
step-precedent classes (DE PER@100/contrast@500; PT floor@250; Kabyle
emphatics 3–4k; Arabic q 3k; new-axis 500–3000; in-hull access ~100 —
`SELECTION.md` rules; `CURRICULUM_DESIGN.md` §1.5), quoted as charged-band
GPU-h estimates.

| # | Candidate (trait, not language) | Category | Info-gain rationale | Cost est. (labelled) | Data / licence (repo record) | Measurer validity | Composition value | Regression risk | Transfer verifiable? | Verdict |
|---|---|---|---|---|---|---|---|---|---|---|
| C1 | **ka velar ejective kʼ decisiveness** (KAVEL-V1 blind panel) | PRESENT-NOT-ACQUIRED (trait trained; velar leg INCONCLUSIVE-power) | Closes the only open leg of a CONFIRMED trait: labial ejective acquired (FS0→D500 Δ+0.271 [0.143,0.400]; →D1000 +0.427 [0.292,0.552], all legs PASS) while velar is power-limited (39 tok/3 clusters, Δ+0.154 CI incl. 0; ASP-FA diag 0.373→0.015). One panel decides “trait on 2 hosts vs 1 host” — the pair-coverage question the emphatic cliff made binding. | 0 train; ~0.3–0.6 GPU-h generation (360 items × 3 arms, KABIG precedent) | Existing ka pool family; per-item licence/route audited Stage-0 (`KAVEL_V1_PREREG.md` §Stage-0.3) | Calibrated lab/vel cells (`measurer_domain_v2` legs PASS); blocker is power/coverage (0.578 < 0.74 Manski-flat), not calibration | High: posterior decides whether ʼ composes across place or memorises labial | None (no training) | Yes — conjunctive lab+vel gate; vel PASS = trait confirmed at panel scope | **READY-FOR-LAN** (after Stage-0 dump audit) |
| C2 | **Tamil retroflex retention + parent/A0 transfer cells** (ʈ singleton; Gate-1 R-AR) | MODIFIER-ON-SOME-HOSTS + MISSING-CONTEXT + MEASURER-BLOCKED (ɭ/ɳ/ɖ subcells) | Stop fast-acquired (donor GEN .880/.940/.991 @100/250/500 vs FS0 .350/.316/.368, JOINT_CALIBRATED) but under zero-AR replay: whether TAMIL1 damaged Arabic is unmeasured, and whether the gain is Hindi-reuse vs Tamil-donor learning is undecided (no parent zero-shot cell). Highest lineage risk × cheapest decisive read. | Gate1 ~0.6–1 GPU-h (2 arms × 100-item AR panel, §13.37 fail-fast); full Gate2/A0 band 2.5–4 GPU-h | FLEURS `ta_in` rev `70bb2e84`, CC BY 4.0; staging-ta1 1,667 donor + 704 dev rows (`NIGHT_NOTES.md`) | Stop JOINT_CALIBRATED (REAL AUC .995; codec lo95 .965, FA_twin .045; perm-null PASS); approximant marking-max; lateral/nasal FAIL_REAL; ta PER floor .479 INVALID (probe-only) | High: place×context (initial/final/geminate) + place×manner discrimination armed in `TAMIL_TRANSFER.md` §4 | **High if unmeasured**: S72-07 archetype (AR median dPER +.062 unprotected) | Yes — A0 caps reading at DESCRIPTIVE_NO_PARENT until parent cell measured | **READY-FOR-LAN** (Gate 0 census → Gate 1; training arms DESIGN-ONLY, §2) |
| C3 | **PLAST matched-update control** (L4-LRA vs L3 selective freezing) | Enabler (not a segment): prices every future acquisition | L3 conditional (ES-NI both seeds; DE superiority 1/2 seeds: S23 −0.0209 CI excl. 0, S11 −0.0040 incl. 0); step-size screen owed. Decides whether future doses price at L3 or L4 — multiplies every other row's cost. L1 encoder-only already falsified as sufficient (ES .1287/.1281). | Stage-0 screen 0 GPU-h; L4-LRA 2×500-step trains ≈0.7–1.4 GPU-h charged *only if screen earns it* | Existing DE→ES panels (floors de .109 / es .109 quotable) | PER legs calibrated; per-item paired deltas (`plast_paired_delta.py` form) | None direct; de-risks all training rows | Low (screen is read-only) | N/A (method comparison) | **READY-FOR-LAN** (Stage-0 screen; L4-LRA conditional) |
| C4 | **Amharic coronal ejectives tʼ / t͡sʼ (+ gemination system)** | ABSENT hosts (hull ʼ = 2 affricate hosts/73 tok) + NEW-HOST×MODIFIER; gemination = MISSING-CONTEXT | Best data in repo (snapwre 51.547 h, 16,866 clips, 493 spk, speaker-disjoint; ጠ tʼ 12,368 tok/439 spk) for the coronal transfer leg of the ka-trained trait. Coronal-only inventory isolates host-composition from place breadth. | New-axis screen precedent 500–3000 steps ≈2–3 GPU-h charged *if* ever unblocked (SELECTION §3.1 est., not measured for am) | snapwre/amharic-speech CC BY 4.0 rev `4861d644…`; FLEURS `am_et` CC BY | **NONE** (no calibrated cell; ka coronal codec lo .754 below gates); floor .483 INVALID | High if built: H3 host-composition + held-out vowel-order legs (`AMHARIC_ROUTE_DRAFT.md` §10) | High until replay minima set (AR-neighbourhood donor) | No — undecidable today | **BLOCKED-spec** (exact blockers §1.1) |
| C5 | **Georgian completion legs tʼ + affricates + qʼ** | NEW-HOST×MODIFIER (untrained hosts of trained ʼ trait) | Coronal/uvular hosts of the ka-trained trait; qʼ census 2,253 tok. Tests whether ʼ spreads beyond trained labial/velar places. | Screen precedent ~1000 steps ≈2–3 GPU-h charged (SELECTION §1) — **not quotable until measurer exists** | FLEURS `ka_ge` CC BY 4.0 rev `70bb2e84…` (~2,100–3,400 cfg, NO speaker_id); CV22 `ka` CC0 CONDITIONAL (terms unpinned); IPA route NONE receipted | **BLOCKED**: recognizer `representable()` FAILS all six ejectives (S72-02; collapse-PER 0.583); coronal codec lo .754; qʼ probe NONE | High (LOHO-style place spread) | Medium (aspiration-shortcut twin must be carried) | No — confirmatory claims impossible today | **BLOCKED** (measurer + IPA route) |
| C6 | **Kabyle completion: spirants β ç ʝ + geminate emphatics tˤː** | ABSENT segments (β ç ʝ bases +5) + NEW COMBO long×ˤ (0 hosts) | Only empty quantity×secondary cell (tˤː 407 tok; hull long×ˤ = 0) + spirant series in a second phonotactic system (DE ç\|x is the one (e)-YES spirant cell, different system). | ≈1.1 GPU-h realised / ≈4 h charged (SELECTION §2 est.) | `kab1b` CV17 CC0 recorded, 9,793 rows/144 spk/10.0 h — **tarball-hash gap OPEN** (diagnostic-only until receipted) | Spirants PARTIAL (ç\|x portability NOT VERIFIED); β recognizer-blind (signal-only, exploratory); geminate NONE usable; tˤ\|t REJECTED, ħ identity NONE | Medium: quantity×ˤ composition if geminate instrument existed | Medium (donor on workers; q/ˤ retention legs required) | Partial (spirant legs only, post-revalidation) | **BLOCKED** (measurer + receipt) |
| C7 | **Hindi retroflex joint cells on G1 lineage (ʈ\|t, ɖ\|d)** | EXPOSURE-ONLY → MISSING-CONTRAST (labels drawn, joint never measured) | The donor-language control capability: grades the hull’s retroflex exposure-only state and anchors every Tamil transfer gap (`DONOR_ATLAS` U4). Zero new-language risk; unblocks C2 readings. | 0 GPU-h (CPU calibration on hi real speech + generation-only A0) | G1 hi rows (1,518, FLEURS train); Mixed23 hi ʈ 1,758 / ɖ 697 / ɳ 559 unique (proxy, not G1 census — G1-pool census BLOCKED-absent) | Marking VALIDATED on ta; **hi joint cells never run** (hi floor .547 uncalibrated; PER decides nothing) | High (enables C2 attribution) | None (measurement only) | Yes — parent/donor-floor rule applies verbatim | **READY-FOR-LAN** (folded into C2 Gate 2 / A0; CPU-first) |
| C8 | **yo tone F0 instrument → Igbo tone + k͡p** | yo: EXPOSURE-ONLY hull trait · ig: ABSENT (tone beyond yo; k͡p mass unverified) | Tone is the only suprasegmental axis with hull mass (yo H/L labels; M unmarked); one CPU build decides two languages. Igbo adds nasal vowels + labial-velar double articulation. | Instrument 0 GPU-h; ig training unpriceable until instrument passes | FLEURS `ig_ng` CC BY; CV22 `ig` CC0 conditional; yo real speech already on workers | Tone UNTESTED (H\|L .78 PARTIAL, M\|L .59 unusable; STIT drops tone by default); k͡p NONE; yo floor .446 uncalibrated + yo STOPPING FAILED (19/60 caps) | High (suprasegmental axis; H/M/L separate cells) | Medium (yo EOS fragility is co-primary) | No today; yes after instrument | **READY-FOR-LAN (yo instrument CPU)** / **BLOCKED** (ig training) |

### 1.1 Blockers stated exactly

- **C4 Amharic — BLOCKED-spec (training) + BLOCKED-measurer.** Route:
  orders 1/6 were arbitrated in §13.34 (order 1 ⟨ä⟩ = ə, order 6 ⟨ə⟩ = ɨ;
  Amharic inventory + fidel chart + espeak probe agree), but the frozen route
  does not exist: labialised-series vowels, QH/KX series functions, tied-vs-
  untied affricates, word-final order-6 schwa and the CH-series recount remain
  open draft points (`AMHARIC_ROUTE_DRAFT.md` §6/§9 step 1), no
  `letter_route_ethiopic_v1_NOT_MIT` freeze, no §8 receipt, no independent
  review. `CURRICULUM_UPDATE.md` therefore correctly keeps the route
  BLOCKED-spec; this shortlist does not upgrade it. Measurer: ejective probe
  NONE for am (ka recipe must be rebuilt with am-own unaspirated negatives;
  coronal codec tier failed for ka at lo .754). Floor .483 INVALID. Data are
  strong; the blockers are route-freeze + measurer, both CPU. Sequence:
  freeze (independent review) → census recount → steps 4–7 probe tiers →
  only then a preregistered screen (parent D3A3000, §2.4 conditions).
- **C5 Georgian — BLOCKED-measurer + BLOCKED-data(route).** §13.36-era ka
  screens trained lab/vel via hidden probes, but the pinned recognizer still
  cannot represent any ejective (S72-02 STOP, `FINDINGS.md` ka-floor entry):
  PER legs are void and coronal/qʼ confirmatory claims have no calibrated cell.
  IPA route NONE receipted. Exploratory coronal readout on existing saves is
  permitted labelled as such; it promotes nothing (`CURRICULUM_DESIGN.md` §3.4).
- **C6 Kabyle completion — BLOCKED-measurer (+receipt).** Geminate leg has no
  usable instrument (label-induced .90 → class-blind .57); spirant portability
  to kab voices unverified; tarball-hash gap keeps the slice diagnostic-only.
- **C8 Igbo training — BLOCKED-measurer** until the yo F0 instrument passes
  speaker-disjoint validation with codec tier (H|L and M|L as separate cells).

Explicitly not ranked (for the record): ka share/dose frontier (repair, HOLD
per REPLAY_DESIGN §7 — excluded as T2=0 re-training); Zulu ǂ/ɬ (floor .341
fails quotable gate + click-blind recognizer); Gujarati breathy (VOT unbuilt,
heaviest QC); Hausa (floor .408 INVALID + CC BY-SA + 2-speaker cap);
Finnish/Japanese quantity (hull long-massed already, duration instrument
NONE); Arabic second-donor cross-voice validation (`DONOR_ATLAS` U6: kab
probes revalidated on ar real speech — a CPU instrument slice of C2-class
value, sequenced inside the Stage-0 CPU block, not a separate acquisition).

Parent-lineage note (applies to every training row): the designated lineage
parent is **D3A3000** = `SEQSTEP5D3AAR-S23/train/checkpoint_003000.pt`
(sha `cdcf1bf1…`) = TRIM25P (DE→ES→PT) + CV17-ar (`ATLAS.md` lineage table;
`RETENTION_PANEL_PREREG.md` §0). **TAMIL1 is excluded as a parent**: strictly
research-only, never a lineage parent, until retention Gate 1 + Gate 2 pass
under the §13.37 amendment; if the census confirms 0 AR rows, any future
anchor must be retrained on `replay_plusar.jsonl` (the .880@100 curve is
measured for the zero-AR recipe only). D3A3000 itself carries EOS pathology
(caps8 2.26% > 2.0%) — EOS deltas vs parent are co-primary on every arm,
never threshold-fudged (S72-09).

## 2. Ranked top-3 — full LAN-ready specs

Machine-readable companions: `kavel_v1_config.json`, `tamil_gate1_config.json`,
`plast_screen_config.json` (same directory). “LAN-ready” means: preregistration
text frozen here, entry-builder clone shapes cited, gates written before
results. It does **not** mean queued — queueing stays with the coordinator
after hash-pinning both workers (AGENTS rule 11) and the Stage-0 preconditions.

### 2.1 TOP-1 — C1 KAVEL-V1: prospective blind velar ka panel (0 training)

- **Hypothesis.** The ka-trained ejective trait transfers across place:
  velar kʼ is acquired at D500/D1000 dose (Δrecall vs matched FS0 decisively
  > 0 with twin FA controlled), as labial already is. Null (panel-artefact-
  excluded): velar decisively absent at those doses → capability is
  place-memorised, not trait-shared (feeds H3/H4 falsifiers,
  `CURRICULUM_DESIGN.md` §4).
- **Prior evidence. For:** lab CONFIRMED trait-level (FS0→D500 +0.271
  [0.143,0.400] pt-route PASS; →D1000 +0.427 [0.292,0.552] all legs PASS;
  FS0→AR2 +0.448); velar point estimates positive at every dose
  (.154→.231→.308; AR2 .205) with ASP-FA diagnostic collapse 0.373→0.015
  (diagnostic, not a gate leg). **Against:** velar n=39 tokens / 3 sentence
  clusters at full 389-row panel; Δ CI [-0.050,+0.359] incl. 0; Manski bounds
  incl. 0; coverage 0.578. Conjunctive lab+vel gate FAIL recorded as power
  failure, not capability evidence (`NIGHT_NOTES.md` KABIG; `PLAN.md` §13.36).
- **Parent / arms (exact lineage roles).** No new training. Arms are existing
  checkpoints of the KAEJ2AR2 lineage used by KABIG — identities (run names +
  SHA-256) recorded in the Stage-0 amendment, verified not assumed
  (`KAVEL_V1_PREREG.md` Stage-0.2): **FS0 control** (D3A3000-era parent,
  replay-only continuation), **D500**, **D1000**. Lab control cell reuses the
  KABIG lab panel as-is (known PASS) for the conjunctive gate; no new lab
  generation. TAMIL1 plays no role.
- **Dataset / manifest.** New prospective panel: 110–130 unique velar-
  ejective contrast-bearing ka sentences (target 120), KABIG-disjoint at
  sentence level (no normalised-text overlap), same selection rule as the
  KABIG vel cell applied blind to outcomes. Manifest frozen by SHA-256 and
  committed **before any generation**; per-item source pool id, IPA + route,
  licence status recorded (Stage-0.3 pool audit on worker).
- **Config.** Generation only: 3 fixed generation seeds × 120 sentences ×
  3 arms (≈1,080 items). Frozen ka probe cells (lab/vel thresholds unchanged;
  no recalibration inside this preregistration). Dose/share/replay N/A (no
  training) — the replay-protected pool precondition applies to any *future*
  frontier training, which this panel does not authorize.
- **Controls.** FS0 (matched continuation, no donor) is the primary contrast;
  lab cell is the positive control (known PASS must reproduce or the panel
  readout is invalid). No parent-arm training control needed.
- **Metrics + gates (frozen).** Per arm: velar recall + twin FA (all legs),
  paired FS0-relative Δ with sentence-cluster bootstrap 10,000× (seed fixed
  in prereg), Manski bounds `[hit/read,(hit+read−scored)/read]` beside every
  rate, alignment coverage. **Decisiveness preconditions:** coverage ≥0.74;
  ≥100 sentence clusters with selected tokens; Δ CI halfwidth ≤0.15.
  **PASS:** vel Δrecall CI-lo > +0.20-form legs all PASS (KABIG gate form)
  with twin FA ≤ gate; conjunctive gate = lab PASS (known) AND vel decisive.
- **Falsification.** Vel decisive FAIL (preconditions met, Δ CI excludes the
  PASS region) → velar capability absent at D500/D1000 for the tested form;
  trait claim narrows to labial (+ coronal exploratory). Preconditions unmet
  → INCONCLUSIVE-power recorded; panel resized **once** with new SHA (no gate
  weakening).
- **Stop rules.** Coverage <0.74 → selection-rule audit before any re-panel.
  ρ (ICC) >0.3 in Stage-0 → unique-sentence count rises to 150 pre-freeze.
  Probe recalibration need → STOP (new preregistration required).
- **Cost (labelled estimate).** ~0.3–0.6 GPU-h generation (KABIG precedent:
  389 wav ≈21 min/arm); readout CPU-only. Stage-0 dump audit (σ_c/ρ,
  coverage-loss breakdown: 30 sentences × 3 seeds × ~3 tok → 39 selected)
  0 GPU-h, worker cpu.sh.
- **LAN command template (clone shapes).** Stage-0:
  `$STAGE/cpu.sh <kavel_dump_audit>` on dgx1 (per-cluster velar deltas);
  generation via the KABIG direct-eval shape (`SA-E1-DGX-KABIG-PARENT` GEN
  command family, `ta_screen_entries.py:6` cites it as the proven GEN shape —
  coordinator clones from the deployed queue JSON, never hand-writes);
  readout via existing `ka_readout2` trio-v2 rescore + paired cluster
  bootstrap 10,000× seed 23 (`ka_paired_bootstrap.py` form,
  `reviews/20261226_night/`). Chain GEN→SCORE with SHA-256 per script.
- **Dependencies / blockers.** Stage-0.1 dump audit → Stage-0.2 checkpoint
  identities → Stage-0.3 pool audit → panel SHA freeze. Nothing GPU-blocking.
  Verdict: **READY-FOR-LAN** once Stage-0 items are receipted.

### 2.2 TOP-2 — C2 Tamil retention Gate 1 (+ A0 parent cells) — fail-fast

- **Hypothesis.** H-ret: 500 steps of Tamil retroflex donor training
  (TAMIL1, zero-AR replay inheritance) did **not** materially damage Arabic
  (paired ΔPER within NI margins, FS0 intact). H-reuse (read via A0, §2.2
  below): parent D3A3000 already partially realises Tamil ʈ via Hindi-carried
  place features (FS0 flat .32–.37 is the weak-partial signature). Forge
  honestly: the S72-07 precedent predicts H-ret FAIL is the likely outcome —
  the panel exists to measure it cheaply before any other GPU is spent.
- **Prior evidence. For fast access:** donor stop JOINT_CALIBRATED at every
  save (.880/.940/.991 monotonic; REAL AUC .995 BA .98; codec lo95 .965;
  perm-null 0/1000). **Against retention:** builder-proved zero-AR pool
  (`ta_screen_entries.py` clones KAEJ1, zero replay overrides — grep 0 hits;
  `REPLAY_AUDIT.md` §1, S74-01); S72-07 unprotected AR degraded dose-
  dependently (median +.022/+.042/+.062; +360 AR rows/≈639 draws restored
  fully). **Against reuse attribution:** no parent zero-shot Tamil cell, no
  Hindi cell on any checkpoint, no held-out-context/host arm
  (`TAMIL_TRANSFER.md` §3.2 — four live readings).
- **Parent checkpoint (exact).** Parent/control: D3A3000
  `SEQSTEP5D3AAR-S23/train/checkpoint_003000.pt` (EMA). Test: TAMIL1-S23
  `checkpoint_000500` (+ descriptives @100/@250). Control: TAMIL1FS0-S23
  `@000500`. **TAMIL1 is research-only and excluded as a parent** for every
  downstream candidate until Gate 1 + Gate 2 pass (§13.37 amendment §6);
  A3-style Hindi-only training, if ever run, starts from D3A3000, never
  from TAMIL1.
- **Dataset / manifest.** Existing worker panels by reference, hash-pinned
  at queue time (AGENTS rule 10): AR leg = `ar_donor/dev.jsonl` retention
  panel seed 11 (100-item diagnostic; enlarged 213-marked/81-spk q panel
  preferred if present on dgx1 — BLOCKED-absent locally, LAN check);
  Tamil leg = as-run 200-row panel minimum (`ta_panel.jsonl` shape,
  `ta_screen_entries.py:57-61`), stratified v2 (≥4 prompt voices, context ×
  vowel stratification, generated plain-t twin panel) preferred for Gate 2.
  Floors CPU-first: de/es/pt/fr quoted (≤.30); AR panel floor measured on
  worker — if > .40 the AR PER leg is INVALID and only q|k / ʕ|ħ probe legs
  decide (`RETENTION_PANEL_PREREG.md` §1).
- **Config (training: none new in Gate 1).** Gate 1 is generation/readout
  only on existing checkpoints. **Replay-protected pool mandatory for any new
  training arm** (Gate-2 A3 or retrain): `replay_plusar.jsonl` form (3,381
  rows = 3,021 + 360 AR, expected ≈639 AR draws/1000 steps at D=6,000;
  ≈320 at the Tamil 500-step dose) with `--replay-languages …,ar`, minima
  table (`CURRICULUM_DESIGN.md` §2.2.5) computed pre-training; allocator
  infeasibility (Σm_c > D) refuses the pool. Diagnostic-only allocator
  caveat: repetition cap still owed — pool must pass exposure_contract
  **and** the minima gate (validity ≠ protection, REPLAY_DESIGN §2.3).
- **Controls.** Matched FS0 (TAMIL1FS0@500, replay-only, same parent/pool-
  family/seed 23) separates donor interference from continuation drift;
  D3A3000 parent generations (reuse hash-identical existing AR generations
  if present) are the paired baseline.
- **Metrics + gates (amended §13.37 form governs).** Fail-fast sequence:
  **Gate 0** census L0–L3 (0 GPU-h, `REPLAY_AUDIT.md` §4) → **Gate 1**
  R-AR + paired R-EOS only → **Gate 2** (Gate-1 PASS only) R-PT/R-DE/R-ES/
  R-HI/R-TA-v2. R-AR PASS: median paired ΔPER ≤ +.010 AND aggregate Δ ≤ +.010
  with CI-hi ≤ +.015; q|k recall NI −0.10 vs parent, twin FA ≤ .05 (ʕ|ħ same
  form if calibrated); FS0AR median Δ ≤ +.010 sanity. R-EOS paired form:
  STOP-harm on paired delta vs parent (absolute caps8 ≤2.0% is a separate
  promotion blocker — parent itself sits at 2.26%). DE/ES/PT (Gate 2):
  point ≤ +.015 **and** CI-hi ≤ +.015; point in (0,+.015] with CI-hi > +.015
  ⇒ `RETENTION_SCREEN_PROVISIONAL` + pre-registered n=500 escalation.
  R-TA-stop: stays JOINT_CALIBRATED, recall NI −0.10 vs .991 (≥.891).
  R-HI (new): calibrated hi ʈ|t/ɖ|d joint probes, parent and child, paired.
  Conjunctive PASS requires every leg; INCONCLUSIVE blocks like FAIL.
  A0 (0-train, Gate-2 companions): D3A3000 generations on Tamil + Hindi
  panels (parent cells) — without A0 every transfer reading caps at
  DESCRIPTIVE_NO_PARENT.
- **Falsification.** R-AR FAIL with FS0 intact → S72-07 repeat: Tamil claim
  scoped to zero-AR recipe, TAMIL1 permanently research-only, AR-protected
  retrain required for any lineage use. R-AR+FS0 both FAIL → continuation
  drift owns it; Tamil acquisition claim unaffected, promotion still blocked.
  A0 Hindi-high + Tamil≈FS0 + (future A3) Tamil PASS → hi-reuse supported for
  the tested form; A0 both-low → Tamil-donor acquisition reading governs.
- **Stop rules.** Gate-1 FAIL ⇒ STOP: no DE/ES/PT GPU spent (optional AR-only
  read of TAMIL1@100 to test early-save escape). EOS paired breach ⇒
  STOP-harm (no extension, no seed 2). Floor INVALID on a leg ⇒ probe legs
  only, never quote PER.
- **Cost (labelled estimate).** Gate 0: 0 GPU-h. Gate 1: ≈0.6–1 GPU-h
  (2 child arms × 100-item AR generations ≈0.3 GPU-h/100 items precedent +
  CPU scoring). Gate 2 + A0: total band 2.5–4 GPU-h (`TAMIL_TRANSFER.md` §4.3).
- **LAN command template (clone shapes).** Gate 0: `REPLAY_AUDIT.md` §4
  L0–L3 verbatim (hash-pin, `UPB_REPLAY_MANIFEST` grep on
  `staging-ta1/ta_screen_entries.json`, config read, language census,
  `exposure_replay.py` EXPECTED draws via `$STAGE/cpu.sh`). DE/ES readout
  entries cloned from `reviews/20261225_phonetic/ka_ret_dees_entries.py`
  swaps retargeted to TAMIL1@500/TAMIL1FS0@500/D3A3000; PT from
  `ka_ret_pt2_entries.py` plain-eval clone (never FREECAP);
  Tamil GEN/SCORE shapes from `reviews/20261226_night/ta_prep/ta_screen_entries.py`
  (`gen_entry`/`score_entry`, run.sh-gen route, frozen REAL thresholds).
  Any future training entry must clone the KAEJ2AR2 protected shape
  (`reviews/20261226_armitigation/ka_armit_entries.json`:
  `staging-ka1/replay_plusar.jsonl` + `…,ar`) — **never the KAEJ1 shape the
  Tamil screen inherited**.
- **Dependencies / blockers.** Worker manifest hashes + as-run config sha
  (Gate 0). Hi joint-probe CPU calibration before R-HI/A0 readings count
  (0 GPU-h, sequenced first). Verdict: **READY-FOR-LAN (Gate 0→1 now;
  Gate 2/A3 DESIGN-ONLY until Gate 1 passes)**.

### 2.3 TOP-3 — C3 PLAST step-size screen → matched-update L4-LRA (conditional)

- **Hypothesis (two live forms, code-audit disciplined).** H-loc: L3’s DE
  retention edge comes from *where* updates land (layers 1–12 + `flow_net`
  frozen), not how much the backbone moved in total. H-size: DE retention is
  a function of total backbone displacement ‖Δ‖ alone. Naive per-parameter
  step-size cannot explain the edge: AdamW step ≈ lr per trained tensor in
  both scopes; freezing shrinks support (‖Δ‖ ∝ √N), not per-tensor steps
  (`PLASTICITY_AUDIT.md` §5). Encoder trains at 2e-4 vs backbone 1e-5 in
  every arm; per-group clipping (backbone/encoder separately, clip 1.0).
- **Prior evidence. For L3 (conditional):** ES-NI both seeds (paired
  −0.0026 / +0.0056); DE superiority (−0.015 + CI-hi<0) met seed 23 only
  (−0.0209 [−0.0312,−0.0112]; seed 11 −0.0040 CI incl. 0) → adoption gates
  NOT fully met. **Against L1:** encoder-only insufficient both seeds
  (ES .1287/.1281, paired vs L4 +0.038/+0.040 CIs excl. 0) despite best DE
  retention — pure step-size stories already incomplete on acquisition.
  **Confounder status:** OPEN (audit this window; §13.37 Stage-0 screen
  first). Until resolved, curriculum cost model keeps **L4 pricing**.
- **Parent / arms.** Parent DEACQ-S{11,23} `checkpoint_000500` (EMA).
  Existing arms L1/L3/L4 @500 (saves 100/250/500 as present — BLOCKED-absent
  locally). New arm only if earned: **L4-LRA** = L4 joint clone with
  `--lr-backbone` scaled by α_s = ‖Δ_backbone(L3,s,500)‖₂ /
  ‖Δ_backbone(L4,s,500)‖₂ (measured, per seed; sanity band [0.3,1.0], expect
  ≈0.7). Scaling L4 *down* (never L3 up) keeps per-parameter steps ≤ original
  (`PLASTICITY_AUDIT.md` §7).
- **Dataset / manifest.** Existing n=100 ES/DE panels (`exp/s1/es_dose/`,
  `de_dose/eval_manifest.jsonl` by reference); floors es .109 / de .109.
- **Config (new training, only if screen earns it).** Clone PLAST-L4 TRAIN
  entry verbatim except `--scope joint`, `--lr-backbone <α_s × PLAST value>`,
  `--steps 500`, seeds 11+23, donor es share 0.25 (as-run values from
  `config.json` — BLOCKED-absent, §6 LAN retrieval). **Replay-protected pool
  mandatory**: AR-inclusive pool form (never the zero-AR KAEJ1 inheritance;
  DE/ES retention is the endpoint here, AR rows guard the neighbourhood).
  Dose-validity gate: re-audited ‖Δ_L4-LRA‖ within 20% of L3 target, else
  *dose-invalid* — neither hypothesis confirmed, no α sweep authorised.
- **Controls.** L4 (full dose) and L3 (selective) at matched seeds/panels;
  Stage-0 interpolation θ₀+α·Δ_L4 (WiSE-FT, exact ‖Δ‖ match, 0 GPU-h) is the
  free control that can kill L4-LRA before it is queued.
- **Metrics + gates (pre-registered, paired per-item, `plast_paired_delta.py`
  form).** H-loc NOT supported if full 90% CI of ΔDE(L4-LRA,L3) ⊆
  [−0.015,+0.015] both seeds AND L4-LRA ES NI vs L4 (point ≤ +0.015) both
  seeds. H-loc supported if ΔDE > +0.015 point with CI-lo > 0 at seed 23 AND
  same-signed point at seed 11, ES NI holds. Else INCONCLUSIVE (CI incl. 0 is
  never equivalence — repo rule 1). Secondary: encoder ‖Δ‖ comparability,
  per-layer ‖Δ‖ @100/250/500, telemetry clip shares.
- **Falsification.** Screen match/dominance by L4@250 or interpolation on
  (ES,DE) ⇒ selective freezing falsified on Pareto grounds; L4-LRA not queued.
  Dose-invalid ⇒ arm records the fact; no adoption claim either way.
- **Stop rules.** §6 item 1 shows scope-dependent `--lr-backbone` in as-run
  entries ⇒ matrix itself confounded: escalate config correction, do not run.
  α outside [0.3,1.0] ⇒ resolve config/clip overrides first.
- **Cost (labelled estimate).** Stage-0 screen 0 GPU-h (auditor
  `plast_update_audit.py` Mac selftest PASS; worker run via cpu.sh).
  L4-LRA if earned: 2×500-step trains + readouts ≈0.7–1.4 GPU-h charged
  (one PLAST seed-set precedent, §13.36 budget snapshots).
- **LAN command template (clone shapes).** Screen:
  `python3 plast_update_audit.py --parent <DEACQ-S{seed}/checkpoint_000500.pt>
  --parent-weights ema --arm L3-S{seed}-500=<path>:scope=selective:layers=0,13-23:modules=out_eos
  --arm L4-S{seed}-500=<path>:scope=joint --arm L1-S{seed}-500=<path>:scope=encoder
  --out <receipt>.json` (via `$STAGE/cpu.sh` on dgx1; `PLASTICITY_AUDIT.md` §6).
  Training (conditional): PLAST-L4 TRAIN clone under gate PLAST9/r9 per §7
  template; readouts cloned from
  `reviews/20261226_night/plast_readout_entries.py` (ES500/DE500 GEN→SCORE,
  EMA, n=100). GEN revision must equal training-time revision (e58f996
  contract lesson).
- **Dependencies / blockers.** Worker `config.json` ×6, telemetry/progress
  logs, checkpoint inventory, deployed-tree hashes (all BLOCKED-absent
  locally — retrieval checklist `PLASTICITY_AUDIT.md` §6). Verdict:
  **READY-FOR-LAN (screen now; L4-LRA conditional on screen)**.

### 2.4 Conditions for the blocked acquisitions (no LAN spec until unblocked)

- **C4 Amharic (BLOCKED-spec).** Unblock sequence (all CPU, 0 GPU-h):
  (1) freeze `letter_route_ethiopic_v1_NOT_MIT` with §8 receipt + independent
  review, arbitrating the §9-step-1 open points from verifiable linguistic
  sources (no invented route; eSpeak `-v am` collapsed ejectives make it a
  cross-check only, orders 1/6 already arbitrated per §13.34 — do not
  re-litigate); (2) full-snapwre census recount (CH gate ≥200 tok/≥30 spk;
  KW count decides any kʷ leg); (3) speaker-disjoint splits on real
  speaker_ids, assertion re-executed; (4)–(7) probe tiers mirroring ka
  (multiclass; codec tier blocking — coronal risk inherited). Only then a
  preregistration: parent D3A3000, FS0 matched control, doses 100/250/500/1000
  saves, AR-protected replay minima, coronal places only, no PER claims
  (floor .483 void). Any shortcut (training on the draft CSV, copying ka
  aspirated negatives) repeats a falsified form (§3).
- **C5 Georgian / C6 Kabyle / C8-Igbo.** Same discipline: CPU instrument +
  receipt first (coronal/qʼ probe + IPA route for ka; spirant portability
  revalidation + tarball receipt for kab; yo F0 instrument for ig), then a
  fresh preregistration. Training any of them today buys INCONCLUSIVE by
  construction (`CURRICULUM_DESIGN.md` §3).

## 3. Do-not-repeat list (already-falsified forms relevant to this shortlist)

1. **Zero-AR replay inheritance (S72-07).** KAEJ1’s 3,021-row zero-AR pool
   degraded AR dose-dependently (+.022/+.042/+.062; FS0 0.000). Tamil screen
   repeated it verbatim (KAEJ1 clone, zero overrides). Never clone a replay
   pool without the minima check + `…,ar` languages (`REPLAY_AUDIT.md`).
2. **Encoder-only (L1) acquisition.** ES .1287/.1281 both seeds, paired vs L4
   +0.038/+0.040 excluding 0 — best retention, acquisition fails. Do not price
   future acquisitions at L1 (PLAST matrix, §13.36).
3. **Bilinear composer.** DROPPED (Neon Q1): wins only under bilinear truth;
   loses under additive/nonlinear truth; LOCO audit BLOCKED (no h16 caches).
   No LAN experiment queued (§13.35).
4. **PER with an invalid/uncalibrated floor.** hi .547, ta .479, am .483,
   yo .446, xh .366 rows decide nothing; recognizer emits 0 retroflex phones
   on ta and no ejectives at all on ka (`representable()` FAIL, S72-02).
   Quote probe cells or nothing.
5. **Binary EJ-vs-plain probes / aspiration shortcut.** Superseded by
   multiclass (plain + voiced + hull negatives); ka plain series is aspirated
   [pʰ tʰ kʰ] — hull unaspirated hard negatives + wrong-modifier toggle are
   mandatory (SELECTION correction; `AMHARIC_ROUTE_DRAFT.md` §9 step 5).
6. **Twin-margin term at rev 5.** Destroys plain twins (h 0–1/31; ðˤ FA up);
   plain supervision (twin-weight 0) preserves twins. Marking gains bought
   by twin damage are not acquisitions (ATLAS §2).
7. **Small-panel point gates.** n=14–16 velar/labial point verdicts without
   CIs/Manski bounds are INCONCLUSIVE by construction; KABIG confounder
   (coverage .578, Manski incl. 0 at s=1) is the standing warning.
8. **eSpeak `-v am` as ejective route.** Collapses ejectives (measured);
   letter route only, frozen + reviewed. No silent fallback, ever (IPA
   provenance contract).
9. **Self-prompt panels + GEN-revision mismatch.** prompt==target ⇒ 0
   admissible rows; GEN bundle rev ≠ training rev ⇒ CONTRACT_VIOLATION rc2.
   Both bit the Tamil/PLAST chains live (§13.36 defects).
10. **EOS threshold fudges / stop-head refits.** No threshold-delay headroom
    (S72-09); no yo stop-head refit passed its controls (`EOS_PLAYBOOK.md`);
    EOS-anchor rescue seed-11-specific, seed-23 FAILED. EOS is co-primary
    paired readout, never patched post hoc.
11. **Remedies that already failed at s11:** capability-replay-alone,
    encoder-freeze, +EOS-anchor against step-2 DE erosion (all ≈ +0.032–
    +0.037, ATLAS §4); PT-ANCHOR family-proximity cheapening (FR parent
    −0.006 ns @100); AR enrichment (factorial no monotone effect,
    PT-damaging); duration-weighted PT replay E4 (NOT adopted). Do not
    re-price candidates with these levers.
12. **TAMIL1-as-parent / screen-as-promotion.** Single-seed, single-voice,
    zero-AR screen promotes nothing; retention Gate 1 owed first (§13.37
    amendment §6). Likewise “smaller donor–host gap = independence” from a
    worse donor (repo rule 3; `--donor-floor` tags DONOR_NOT_ACQUIRED).

## 4. NOT verified (worker-only facts — LAN retrieval notes)

- **BLOCKED-absent:** Tamil as-run queue strings / train `config.json` /
  replay census (Gate 0 L1–L3, `REPLAY_AUDIT.md` §4); G1-pool hi retroflex
  census + realised draws (worker `phonetic_coverage` + `exposure_replay`);
  PLAST ×6 `config.json`/telemetry/checkpoint inventories + α values +
  deployed-tree hashes (`PLASTICITY_AUDIT.md` §6); KAVEL Stage-0 σ_c/ρ,
  checkpoint identities, pool licence/route per item; AR enlarged-panel
  availability on dgx1; ka_ge download pin + speaker-embedding cap receipt;
  kab tarball hash; snapwre per-char/per-order census recount; symmetric
  deployment fingerprints (interpreter/STIT/wrapper hashes) on both workers.
- **Inferred, not measured:** all cost bands (charged precedent, labelled);
  H-size vs H-loc (screen decides); Hindi-reuse reading (A0/A3 decide);
  Amharic orders-1/6 arbitration rests on §13.34’s cited sources — the frozen
  receipt + independent review do not yet exist locally.
- Nothing in this file was trained, generated, or measured this window.

=== FILE 2: expressive/EXPRESSIVE_PATH.md ===
# Expressive fidelity — voice-prompt path trace (§3)

Date: 2026-12-27. Scope: Mac-only code reading, zero SSH/GPU/downloads.
Question: why can timbre match while expressive style (rate, pauses, tension)
does not (owner listening, IT prosody rows), and which stage is responsible?
Method: every stage below cites the code that implements it. `UNKNOWN` marks
where the code in this checkout does not decide the behaviour.

## 0. Inputs examined

- Owner note: `reviews/20261227_evening/owner_listening/OWNER_LISTENING_20261227.md`
  (gallery checkpoint `SEQSTEP5D3BAR-S23R1/train/checkpoint_003000.pt` D3b@3000,
  seed 11, cfg 2.0, temp 0.3, voice_sec 5.0; IT prosody rows
  `it__it__13092_11418_000025`, `it__it__5014_4125_000190` heard tenser/more
  aggressive than reference with similar timbre).
- Gallery manifest (only local copies found; `~/Downloads/UPB_listening_latest/`
  does not exist on this Mac — read
  `~/Downloads/UPB_listening_latest_BUILD/pack_final3/manifest.json`, 78 rows,
  schema `upb-listening-gallery/1`, identity block matches the owner note).
- Serving path: `hybrid/tts/phonemes/batch.py` (`PhonemeBatchTTS`), as exported
  under `reviews/20261221_trackc_review/export/.../hybrid/tts/phonemes/batch.py`
  and imported by `experiments/r9/listening/gen_baseline.py:14` and
  `scripts/eval_upb_native.py` (see `experiments/prosody/codec_ceiling.py:52-58`).
- Training path: `runtime/cpe/bin/train_cpe_distill.py:162-179`
  (`cache_audio_rows`), `upbn/train.py:204-228` (`assemble`),
  `upbn/train.py:231-261` (`native_loss`), `upbn/objective3.py:309-322`.
- Gallery builder: `experiments/prosody/listening_gallery.py`.

## 1. Stage map

```
prompt file ──► mono mixdown ──► resample 24 kHz ──► FIRST 5.0 s only ──► Mimi encode
   (no loudness norm, no silence trim on the model path)
        ──► voice latents [Tv≈62, C] at 12.5 fps
        ──► speaker_proj (per-frame linear) ──► prefix tokens
            [bos_before_voice, voice×Tv, text×L] ──► causal transformer (KV cache)
        ──► z_t per frame ──► flow_net (pointwise, LSD 1-step) ──► next latent
        ──► Mimi decode (12.5 fps → 24 kHz) ; EOS head stops the row
```

### Stage A — Prompt file handling (what the model actually hears)

| Operation | Training | Serving/gallery generation | Evidence |
|---|---|---|---|
| Mono mixdown | channel mean | channel mean | `train_cpe_distill.py:171-172`; `batch.py` `voice_latents` (mean over dim 0) |
| Resample | `convert_audio(..., 24000, 1)` | `convert_audio(wav, sr, self.sr, 1)`, `sr=24000` | `train_cpe_distill.py:172`; `batch.py:229` |
| Loudness norm | **none** | **none on model path** | see below |
| Silence trim | **none for prompt** (`trim_edges` applied to target only) | **none** | `train_cpe_distill.py:170` vs `:172-173` |
| Window | first `prompt_s` s, default 5.0 | first `voice_sec` s, default 5.0 | `train_cpe_distill.py:173`; `batch.py:229`; defaults `upbn/train.py:94`, `batch.py:31-32` |

- **Loudness norm is gallery playback only.** `listening_gallery.py:9` states
  players are loudness-normalised copies with originals retained;
  `:361-362` records `norm_gain_db`/`norm_applied`; `:678-688` writes the
  normalised copy. The IT prompt gains (+10.01 dB, +13.01 dB in the manifest)
  therefore describe what the owner *heard in the player*, not what the model
  encoded. The model encoded the raw file. Any argument of the form "the
  prompt was boosted, so it sounded tenser" is structurally impossible for
  generation — but level *does* reach the model unnormalised (Stage C).
- **Crop is a hard head-truncation, not a selection.** Both paths take samples
  `[0, 5.0 s)` verbatim (`pwav[..., : int(prompt_s*24000)]`,
  `train_cpe_distill.py:173`; `batch.py:229`). There is no speech-bounds
  window, no "skip the lead silence", no best-window search in either path.
  Consequence for the gallery IT rows: prompt files are 11.61 s and 10.32 s
  (manifest `prompt.qc.duration_s`), so the model heard only their first
  5.0 s — including whatever lead silence and opening words those files
  contain — while the gallery player presents the full file. The owner note
  already flags "verify the actual voice-prompt segment used vs the one
  reproduced in the gallery" (`OWNER_LISTENING_20261227.md:37-38`); the code
  confirms the mismatch is guaranteed whenever the file exceeds 5 s or opens
  with silence. The AR example row shows the same shape: prompt file 3.888 s
  with `lead_s_est 0.92` (manifest), i.e. ~18% of a 5 s window can be silence.
- **Prompt ≠ target utterance by construction (training).**
  `assign_independent_prompts` (`train_cpe_distill.py:120-139`) deliberately
  assigns each training row a *different* utterance of the same
  (language, speaker), or the row's own recording only when no speaker
  identity exists (`self_prompt`). `upbn/train.py` further refuses
  prompt==target (`train.py:401-402` region: "prompt equals target recording"
  check). Serving has no such constraint, but the model was only ever trained
  under decorrelation. This is the single most important fact for §2.
- **Manifest identity gaps (gallery).** Both IT prosody rows have
  `prompt_speaker = null`, `prompt_text = null`, `prompt_ipa = null`
  (verified in `pack_final3/manifest.json`); every IT row has
  `prompt_text = null`. The `speaker` field (`it-13092`, `it-5014`) is the
  *target-row* speaker, not a verified prompt speaker. Playback identity is
  carried only by `prompt.audio.raw.path` + `prompt.qc.source_name`
  (`13092_11418_000027.flac` for target `..._000025` — same session prefix,
  different utterance). Whether the two files truly share a speaker is
  **UNKNOWN** from the manifest alone.

Preserved / attenuated / lost at Stage A:
- Identity/timbre: preserved (raw level and spectrum intact) *within the
  first 5 s*.
- Rhythm/F0/pause/articulation of the prompt *beyond* 5 s: **structurally
  lost** (never read).
- Lead/trail silence inside the first 5 s: **preserved as tokens** (wasted
  prefix budget; see Stage D) — the prompt's own pause *sequence* enters,
  but see §2 for why the trained network largely ignores its order.
- Absolute loudness/energy: preserved into the codec (no normalisation);
  relative dynamics within the window preserved.

### Stage B — Mimi encode (12.5 fps latents)

- Encode: `mimi.encode_to_latent(wav[None])` (`train_cpe_distill.py:175-176`;
  `batch.py` `voice_latents`). Target and prompt use the identical encoder.
- Frame rate: **12.5 fps** — `samples_per_frame = round(sr / mimi.frame_rate)`
  = 24000/12.5 = 1920 samples (80 ms) per latent frame (`batch.py:172`);
  `frame_limit(..., frame_rate=12.5)` (`batch.py:431`); durations computed as
  `frames/12.5` (`experiments/prosody/eos_repair.py:2310`);
  `upbn/train_repa.py:4` "the flow loss supervises 12.5 Hz codec latents".
  The encoder runs at a higher internal rate and is decimated:
  `ratio = round(encoder_frame_rate / frame_rate)` (`batch.py:173`).
- Latent width `C`/`ldim`: **UNKNOWN** from this checkout (weights/config live
  on workers); code shape is `[Tv, C]` and `Tv ≈ 62-63` for 5.0 s.

What 80 ms frames imply (information-theoretic, independent of weights):
- **Timbre/spectral envelope:** well preserved — this is what a 12.5 fps
  semantic-acoustic codec is optimised for; consistent with owner "timbre
  relatively similar".
- **F0 level:** partially preserved (pitch is encoded in latents, since
  decode must reconstruct voicing), but the *contour* is sampled at 12.5 Hz
  with 80 ms averaging: micro-prosody, jitter/shimmer, and fast pitch
  movements inside a frame are **attenuated/lost**. Median F0 can transfer
  while contour shape cannot be verified from medians (owner note makes the
  same point for row `..._000190`, lines 64-67).
- **Pauses:** preserved only down to ~80 ms granularity; sub-80 ms gaps merge
  into neighbouring frames. Pause *placement* in the prompt is representable;
  whether it is *used* is a Stage-D/E question.
- **Articulation rate / rhythm:** representable as frame-energy patterning,
  again subject to §2.
- **Energy/tension cues:** encoded, but the codec was not trained to preserve
  expressive stress as a first-class channel; **UNKNOWN** how much
  "tension" survives encode→prefix. The codec-ceiling tool
  (`experiments/prosody/codec_ceiling.py`) exists precisely because codec
  attenuation of probe verdicts is an open measured question — it has not,
  in the material read here, been run on expressive attributes.

### Stage C — Voice conditioning (prefix construction)

Sequence, identical in training and serving:

```
voice_emb = Linear(voice_latents, speaker_proj_weight)   # per-frame, no pooling
x = [bos_before_voice, voice_emb (Tv tokens), text_emb (L tokens), bos, audio…]
```

- Training: `upbn/train.py:211` (`F.linear(voice, fl.speaker_proj_weight)`),
  `:217-222` (placement after `bos_before_voice`), docstring `:205`.
- Serving: `batch.py` `stream()`: `v_emb = Fn.linear(voice[None], speaker_proj_weight)[0]`,
  `row = cat([bos_before_voice[0], v_emb, t_emb])`. The prosody tools repeat
  the identical construction (`activation_patching.py:2432-2434`,
  `cfg_tomography.py:328-331`, `activation_capture.py:1289-1291`,
  `prefix_rollout.py:1764-1766`).
- **No pooling, no mean, no statistics vector anywhere in this path.**
  `speaker_proj_weight` is a single linear map applied frame-wise; the full
  `[Tv, C]` sequence becomes `Tv` prefix tokens. The conditioner embedding
  (`flow_lm.conditioner.embed`) is the *text* lookup: it is frozen/bypassed
  in UPB training (`train.py:497` "bypassed by the encoder", `acquire3.py:192`)
  and is not on the voice path at all.
- CFG unconditional row is `[bos_before_voice]` alone — one token, no voice,
  no text (`batch.py` stream; `cross_trajectory_audit.py:69-70`). Voice
  dropout in training zeroes the voice span the same way
  (`train.py:213,239-240`).

### Stage D — Transformer prefix

- One causal transformer consumes prefix + audio tokens; training gathers
  `z` at audio positions after the prefix (`train.py:243-247`); serving runs
  the same transformer with a KV/state cache, prefix first, then one audio
  token per step (`batch.py` stream loop: `inp = input_linear(x_lat)`,
  first step concatenated with prefix, then `fl.transformer(inp, state)`).
- Architecturally, every generated frame can attend to **every** prompt frame
  (subject to the model's attention window — window size **UNKNOWN** in this
  checkout; `batch.py` `rebase_amount` shows a finite `context` is supported
  but its value is config-resident). Sequential prompt prosody is therefore
  *representable*: nothing in the wiring pools it away.

### Stage E — Flow net + autoregressive decode

- Per frame, the transformer output `z` conditions a pointwise flow head:
  `flow_net(z, t, t, x_t)` (`objective3.py:309,322`; serving `_decode` =
  `lsd_decode` with `n_steps=1`, `batch.py:34-36`). The head sees no
  neighbours — all temporal context must already be in `z`.
- The sampled latent (noise scale `temp=0.3`) is fed back as the next audio
  token (`input_linear`), decoded by Mimi in streaming chunks
  (`x * emb_std + emb_mean` → `decode_from_latent`, `batch.py` flush).
- Stopping is a learned per-frame EOS head (`out_eos(z) > -1.0` with
  countdown 1 in the gallery config) plus `max_frames` (375 gallery / 240 in
  `gen_baseline.py:23`). **Duration is not modelled explicitly**: total
  length, pause placement, and articulation rate all emerge from the AR/EOS
  dynamics conditioned on (text prefix, voice prefix, history). This is why
  rate compression (owner screen: IT row 1 generated 6.16 s vs reference
  9.06 s, ratio 0.68) is a generation-prior symptom to test, not a
  preprocessing artefact by itself.

## 2. Identity vs expressivity channels — as implemented

**Disproved hypothesis: "conditioning is a pooled embedding, so prompt
prosody cannot transfer."** The code applies no pooling (Stage C). The voice
enters as ~62 sequential tokens trained end-to-end (the `speaker_proj_weight`
is a trained parameter, grouped with the backbone in `objective3.py:523`).

**The actual mechanism is subtler: sequential in architecture, pooled by
training.** Because `assign_independent_prompts` decorrelates prompt content
and prosody from the target on every training row, any loss reduction that
depends on the prompt's *sequence* (its pauses, its pitch contour, its
words' rhythm) is noise during training; only order-invariant statistics
(speaker timbre, average pitch level, average energy, channel) reliably
predict the target. Gradient descent therefore has every incentive to learn
attention that reads the voice prefix as a *bag of frames* — effectively
pooling inside the transformer — even though the wiring permits sequence
reading. Three supporting observations:

1. Voice dropout forces a usable unconditional path (`train.py:239-240`),
   so the voice prefix is an enhancement, not a hard condition.
2. Prompt content is never supervised: no loss term ever rewards copying
   prompt rhythm/pitch shape to the output. The flow loss supervises only
   the *target* utterance's latents (`train.py:257-258`).
3. The text side, by contrast, *does* carry explicit timing structure:
   word-boundary/stress bits (`PROSODY_BITS`, `upbn/encoder.py:28`) and
   typed boundary events (`attach_boundary_events`, `train.py` cache path)
   shape where pauses/stress can fall — but they encode *where*, not *how
   long* or *how tense*.

Predicted signature (testable in §3): prompt swaps that change only order
(time-stretch, pause removal, F0 contour reshaping at constant mean) should
leave generations nearly unchanged, while swaps that change pooled stats
(different speaker, mean-F0 shift) move the output. If confirmed, the locus
is **training-induced pooling in Stage D**, not Stage A/B/C wiring. Note the
training-time prompt is also head-truncated at 5 s without trim
(`train_cpe_distill.py:173`), so the model additionally learned to expect
possible lead silence inside the voice prefix — another reason lead silence
in gallery prompts (§1A) is unlikely to be the main expressive culprit,
though it wastes ~18% of the voice budget in the worst observed case.

Channel summary (as implemented):

| Attribute | Carried by | Status |
|---|---|---|
| Speaker identity / timbre | voice-prefix frames (sequence) | Preserved; owner-consistent |
| Mean F0 level | pooled frames (learned) | Partially transferable; medians in owner screen roughly match |
| F0 contour shape | sequence (representable, untrained) | Attenuated by 12.5 fps + decorrelated training |
| Pause placement/duration | sequence (representable, untrained) | Same; generation prior decides instead |
| Speaking/articulation rate | sequence (representable, untrained) | Same; AR/EOS prior decides (row-1 compression symptom) |
| Energy / perceived tension | frame energy (present in latents) | Largely prior-driven; no supervision ties it to prompt |
| Prompt words/content | voice frames | Correctly ignored (decorrelated by design) |

## 3. Causal localisation — interventions and predictions

All are inference-only prompt manipulations; text/IPA/seed/cfg/temp frozen.
Hypotheses: **H-pre** (Stage A/B loses it: crop/codec), **H-pool** (Stage D
learned pooling ignores prompt sequence), **H-prior** (Stage E generation
prior imposes its own rate/pause/tension regardless of prompt).

| Intervention | Isolates | H-pre predicts | H-pool predicts | H-prior predicts |
|---|---|---|---|---|
| Prompt swap: same speaker, different utterance (neutral) | sequence use | Output prosody follows new prompt's tail (sensitive to 5 s window content) | ≈ unchanged (same pooled stats) | ≈ unchanged |
| Time-stretch prompt ×0.8 / ×1.25 (resample-speed, pitch-coupled) | rhythm channel | Rate/pauses follow stretch | ≈ unchanged | ≈ unchanged; rate stays at prior |
| Pause-strip prompt (silences removed) vs pause-stretch (×2) | pause channel | Pause pattern follows | ≈ unchanged | ≈ unchanged |
| F0-shift prompt by resample (×0.85 / ×1.18, duration-coupled — state coupling!) | pitch level vs contour | F0 level follows shift | Level follows (pooled stat), contour shape unchanged | Level pulled to speaker prior |
| Same words, different speaker (crossed cell) | content vs style | — | Timbre follows speaker, rhythm unchanged | Timbre follows, rhythm = prior |
| Silence-only / zero-length voice (if code allows: `voice_latents` of silence file; zero frames may break `speaker_proj`/prefix shapes — **verify on worker**) | voice contribution ceiling | — | Falls back to unconditional-like neutral voice | Same prediction; distinguishes "voice matters at all" |

Decision rules:
- Sequence interventions (stretch, pause-strip) move output prosody →
  H-pre/H-pool rejected; sequence *is* read; look downstream (flow/EOS).
- Only pooled-stat interventions (speaker swap, F0-level shift) move output →
  **H-pool confirmed**: training decorrelation is the cause; no inference
  prompt engineering will transfer expressive sequence. Fix would be a
  training change (out of scope here).
- Nothing moves output prosody except seed → **H-prior**: the AR/EOS prior
  dominates; prompt battery then becomes a *negative* control proving the
  prompt path is not the lever.
- Crop-specific signature: prompt variants differing only after 5.0 s produce
  **bit-identical** voice latents (checkable directly: hash `voice_latents`
  output) — a pure Stage-A proof, independent of listening.

## 4. Inference-only battery (LAN-ready; spec in companion JSON)

Fixed across all cells: target texts = the two IT prosody rows (plus their
human references as descriptive comparators, never as generation targets);
sent IPA = manifest `used_ipa` per row; seed 11 (gallery seed) + one held-out
seed (e.g. 12) as robustness; cfg 2.0, temp 0.3, n_steps 1, max_frames 375,
voice_sec 5.0 (gallery identity block). Checkpoint D3b@3000 pinned by SHA.

Crossed design separates CONTENT from STYLE: prompt-content factor
(same words as reference / different words) × prompt-speaker factor
(same speaker / different speaker), plus manipulation cells P4/P5 on the
original prompt, plus P6 ceiling. Same-speaker different-utterance prompts
must come with verified speaker identity (manifest `prompt_speaker` is null
for IT — resolve from source pool metadata on the worker, or the cell is
INCONCLUSIVE by construction).

Measures (existing tools only):
- Duration, speech bounds, pause inventory: `stit.speech_bounds.measure_file`
  + `stit.audio.level_stats` (gallery QC instruments,
  `listening_gallery.py:295-349`; level-invariant bounds are the right choice
  since raw files are unnormalised).
- Prompt-window QC: `stit.prompt_quality.measure` (peak/RMS/clip/activity,
  `listening_gallery.py:349`) — verifies manipulations didn't clip/shift
  level unintentionally. `stit.acoustic` is EXPERIMENTAL energy triage
  (STIT capabilities registry) — usable descriptively, not as a gate.
- Rate/pauses: articulation rate (syllables-or-frames per speech second) and
  pause count/max/median from `stit.speech_bounds` frame levels; F0 median
  and contour correlation prompt↔gen: **gap** — no calibrated F0-contour tool
  was found in-repo (owner screen used uncalibrated numpy autocorrelation).
  Battery specifies median-F0 + contour correlation via a thin LAN script
  reusing the screen's estimator, labelled UNCALIBRATED, or drops contour
  corr until STIT provides one. No emotion attribution from F0/energy ever.
- Speaker similarity: `experiments/prosody/speaker_leakage.py`
  (`sim(gen,prompt) − max donor gap`, embedder-agnostic; default RawNet3 via
  STIT runner). Without a calibration cell (AUC ≥ 0.90, ≥30 pairs/kind) all
  verdicts are `DESCRIPTIVE_UNCALIBRATED` by that tool's own contract — the
  battery therefore includes a same/different-speaker calibration cell from
  real pool pairs before any identity claim.
- Frame counts / EOS behaviour: generation frames + `hit_max_frames`
  (manifest `measures` shape) — detects prior-driven truncation masquerading
  as rate change.

Gates: fail-closed. A cell with unverified prompt speaker, missing sent IPA,
or uncalibrated similarity is INCONCLUSIVE, never PASS. Interpretive pattern
→ verdict mapping is §3's table; the JSON encodes it as `decision_rules`.

## 5. Connection to timing/progress work (no new architecture)

Timing in this model is text-side and qualitative: word-initial/final and
stress bits (`upbn/encoder.py:28`, `PROSODY_BITS`) plus typed boundary events
tell the transformer *where* boundaries are; nothing supervises *how long*
each span lasts — duration emerges from AR/EOS (Stage E). The REPA variant
(`upbn/train_repa.py:140-181`) adds sub-frame teacher grounding on the
*target* side only; it does not touch the voice prefix. The "residual
content" programme (content that remains after timed structure is accounted
for) meets this battery at one point: if H-pool is confirmed, prompt prosody
belongs to the residual the current recipe cannot express, and any future
timing supervision should be evaluated first by whether P4/P5-style prompt
manipulations start to move generations — a cheap inference-only probe
before any training change is proposed.

## 6. NOT verified

- `~/Downloads/UPB_listening_latest/manifest.json` does not exist on this Mac;
  read `UPB_listening_latest_BUILD/pack_final3/manifest.json` instead (same
  checkpoint/78 rows; treated as the gallery manifest, flagged here).
- Mimi latent width, transformer depth/context window, and exact
  `speaker_proj_weight` shape: config/weights live on workers (UNKNOWN).
- Whether `build_prompt_variants.py` trim/swap panels (which exist:
  `experiments/prosody/build_prompt_variants.py`) were ever run on IT rows.
- STIT F0 instrumentation and any calibrated pause/rate verdict thresholds.
- Prompt speaker identity for the two IT rows (null in manifest).
- Zero/silence prompt acceptance by serving code (prefix-shape risk noted).
- No generation was run; every causal claim above is a prediction from code.

=== FILE 3: eos/EOS_PREP.md ===
# EOS prep — E1/E2 execution-ready plan (Mac-only, 2026-12-27)

Scope: executable preparation only, from
`reviews/20261227_evening/EOS_DOMAINSHIFT_NOTES.md` E1/E2 as amended by
Neon Q4 (sign-corrected E1(b) rule, `dur_prior` required, GENmimi lag
Stage-0 before any E2 space claim, matched native vs re-encoded paths,
wrong-plan control for FlowLM taps). No new EOS theory, no new
thresholds: every gate below is quoted from the notes or from
`experiments/r9/next/residual_head_screen.py` constants. Teacher-forced
(TF) results are mechanistic diagnostics only (screen G2b), never
deployment evidence.

Deliverables in this prep: `standalone/genmimi_lag_sweep.py` (+
`tests/test_genmimi_lag_sweep.py`), `manifest_template.json` (this
directory). Nothing else was modified.

## 0. Proven on this Mac (quoted output)

Lag tool self-test (`python3 standalone/genmimi_lag_sweep.py --selftest`):

```
"planted": {"best_lag": 2, "best_auc_macro": 0.9999, "auc_by_lag": {"0": 0.9227, "1": 0.9610, "2": 0.9999, "3": 0.9653, ...}}
"null_shuffled_labels": {"best_lag": 4, "best_auc_macro": 0.5712, "mean_auc_macro": 0.5547}
SELFTEST PASS: planted lag +2 recovered; null at chance
```

Test suite (`python3 -m pytest -q tests/test_genmimi_lag_sweep.py`):
`16 passed in 1.28s` — planted +2/-3/+5 recovery, shuffled null,
lag-boundary edge dropping, speaker-disjoint recording, bootstrap CI,
spans conversion/refusal, degenerate-input refusal, CLI end-to-end.

Manifest template vs `experiments/r9/next/panel_validate.py` (row fields
substituted with two existing local files, in a `$TMPDIR` smoke dir):

```
OK: 1 row(s) admissible in .../PANEL.jsonl            (exit 0)
VIOLATION: row 1 (...): prompt_is_target_recording: realpath(prompt_audio) == realpath(audio) (...)
FAIL: 1 violation(s), 0 warning(s), 1 row(s) in .../BAD.jsonl   (exit 2)
```

## 1. Exact worker inputs (per `reviews/20261226_night/domshift_v1.json` `inputs`)

| Key | Worker path |
|---|---|
| `rt_dir` | `/home/gabriele/upb-runtime/exp/nc1/TFPROBE-M1/FREECAP/real_rt_pt196` |
| `rt_traces` | `.../TFPROBE-M1/FREECAP/pt196_traces.jsonl` |
| `rt_manifest` | `.../TFPROBE-M1/FREECAP/pt196_manifest.jsonl` |
| `rt_label_sidecar` | `.../TFPROBE-M1/FREECAP/m3_phone_v1_labels.npz` (keys `X,y,spk,item_meta`; recorded `sidecar_X_shape` [35611, 96] — recheck at census) |
| `gen_flow_dir` | `.../TFPROBE-M1/FREECAP/pt/tf/probe` |
| `gen_traces` | `.../TFPROBE-M1/FREECAP/pt/ev/eos_traces.jsonl` |
| `gen_manifest` | `.../TFPROBE-M1/FREECAP/pt/ev/eval_manifest.jsonl` |
| `gen_oracle` | `.../TFPROBE-M1/EOSORACLE/oracle_v1.json` |
| `gen_mimi_dir` | `.../TFPROBE-M1/FREECAP/pt_gen_mimi_rt` (GENmimi cell, 100 items) |

Screen layout expected by `residual_head_screen.py:load_panel`:
`<freecap>/tf/probe/item_*.npz` + `<freecap>/ev/eval_manifest.jsonl` +
`<freecap>/ev/eos_traces.jsonl` + oracle rows keyed by `filename` with
`nat_align.end_frame_by_phone`. The FREECAP/pt cell above matches that
shape on paper (`gen_flow_dir`/`gen_traces`/`gen_manifest`); the RT and
GENmimi layouts are NOT proven — census (§2) decides, fail-closed.

## 2. Census commands (run FIRST on the worker, via `$STAGE/cpu.sh`)

```bash
RES=experiments/r9/next/residual_head_screen.py
FREECAP_PT=/home/gabriele/upb-runtime/exp/nc1/TFPROBE-M1/FREECAP/pt
ORACLE=/home/gabriele/upb-runtime/exp/nc1/TFPROBE-M1/EOSORACLE/oracle_v1.json

# E1 free-run panel taps census (primary panel)
$STAGE/cpu.sh python3 $RES --freecap $FREECAP_PT --out census_pt.json --taps-census-only

# RT panel candidate (fails closed if layout differs -- that is the answer)
$STAGE/cpu.sh python3 $RES --freecap /home/gabriele/upb-runtime/exp/nc1/TFPROBE-M1/FREECAP/real_rt_pt196 --out census_rt.json --taps-census-only

# GENmimi sidecar key/shape census for the lag export (one npz at a time)
$STAGE/cpu.sh python3 -c "
import numpy as np, glob
for d in ['/home/gabriele/upb-runtime/exp/nc1/TFPROBE-M1/FREECAP/pt_gen_mimi_rt']:
    fs = sorted(glob.glob(d + '/**/*.npz', recursive=True))
    print(d, 'n_npz=', len(fs))
    for p in fs[:2]:
        z = np.load(p, allow_pickle=False); print(p, {k: z[k].shape for k in z.files}); z.close()
z = np.load('/home/gabriele/upb-runtime/exp/nc1/TFPROBE-M1/FREECAP/m3_phone_v1_labels.npz', allow_pickle=False)
print('rt_sidecar', {k: z[k].shape for k in z.files})"
```

Read-out: `has_Z/has_L12/has_L20/has_z_pre_eos` must hold on every npz
for the matching screen arm to be testable. Also resolve at census:
(a) the TF capture dir for E1 arm (b) — the dir (with matching oracle)
whose `tf/probe/item_*.npz` produced the original TF screen receipt
`staging-step4/residual_pt_v1.json`; not named in `domshift_v1.json`,
do not guess it; (b) whether FREECAP rows carry working oracle labels
for E1's exact cell schema (notes NOT-verified item).

## 3. E2 Stage-0 — GENmimi lag sweep (runs before any space claim)

Lag convention (tool docstring, binding): lag L pairs `X[t+L]` with
`y[t]` in-sequence; peak at L>0 = features delayed by L frames.

Export step (worker, after §2 census): produce ONE npz matching the
tool schema — `X [frames,d]`, `y` frame broad-class labels (or
`spans` [start,end,class]), `spk [frames]`, `seq [frames]` (derive
from the sidecar `item_meta` filename slices; without `seq` the tool
treats the file as one sequence and lag would cross item boundaries —
acceptable only for the pipeline smoke, not for the audit run).
Pipeline smoke on the existing RT sidecar (schema already
`X,y,spk,item_meta`; expected: runs, lag 0 strong — pipeline check
only, NOT GENmimi evidence):

```bash
$STAGE/cpu.sh python3 standalone/genmimi_lag_sweep.py \
  /home/gabriele/upb-runtime/exp/nc1/TFPROBE-M1/FREECAP/m3_phone_v1_labels.npz \
  --out rt_sidecar_lag_smoke.json --max-lag 5 --seed 20261226
```

Audit run (GENmimi cell, seed/bootstrap mirror `domshift_v1.json`
`seed=20261226, bootstrap_b=500`):

```bash
$STAGE/cpu.sh python3 standalone/genmimi_lag_sweep.py GENMIMI_EXPORT.npz \
  --out genmimi_lag_sweep.json --max-lag 5 --seed 20261226 \
  --bootstrap 500 --null-shuffle
```

Expected output fields: `lags[]` per-lag `auc_macro`/`auc_per_class`/
`excluded_classes`/`ci95`/`lo95`, `best_lag`, `split` (speaker lists),
`null_shuffle` arm. Phone-span pooling (notes Stage-0 second check) is
NOT in this tool: if the lag sweep is flat, pooling is a separate
upstream step (average `X` within phone spans, then the same
speaker-disjoint probe form) — record it as not-yet-done, not as done.

## 4. E1 — free-run residual head vs TF-carried (screen, existing code)

Run form (arm (a) = primary free-run panel, speaker-disjoint by
construction in the screen; arm (b) = `--freecap-tf` G2b block,
TF-trained heads evaluated on the SAME primary free-run test items,
`transfer_gate` diagnostic):

```bash
$STAGE/cpu.sh python3 $RES --freecap $FREECAP_PT --oracle $ORACLE \
  --freecap-tf TF_DIR --oracle-tf TF_ORACLE \
  --out e1_residual_screen.json --seed 20261226 --n-bootstrap 1000
```

(`TF_DIR`/`TF_ORACLE` from §2 census resolution; `--n-bootstrap 1000`
per notes E1, screen default is 200 — do not accept the default run
as E1.)

Gates (screen constants, unchanged): G1 best plan tap
(`L12/L20/L12+L20/EOS`) elapsed-matched AUC ≥ 0.80, bootstrap
lo95 ≥ 0.75, margin ≥ 0.15 over best baseline, PLUS the
active-contrast (1–2-left vs ≥6-left) co-gate at the same floor +
margin. Carried TF arm: G2 form ≥ 0.75 on the free-run test,
DIAGNOSTIC ONLY.

**BLOCKED — `dur_prior`:** the amended E1 gate includes a `dur_prior`
baseline (elapsed frames vs text-length-expected remaining; notes
E1, Neon Q4). Verified absent from `residual_head_screen.py` code
(present only in notes/review docs). Nearest existing arms are
`clock_t_lsym` / `clock_t_lsym|mlp` (ridge/MLP on `[t, Lsym, t/Lsym]`)
— related, NOT `dur_prior`; never relabel them. Until the coordinator
adds a `dur_prior` arm (out of this prep's ownership), any E1 run is
PROVISIONAL "G1-form without dur_prior" and its margin is computed
vs the existing best baseline only. The screen output JSON strips
scores (`strip_block`), so `dur_prior` cannot be reconstructed
post-hoc from the receipt alone.

Sign-corrected decision rule (notes E1, Neon Q4 — compare arm (b)
G2b carried AUC vs arm (a) on the same free-run test):

| Observed | Reading |
|---|---|
| (a) passes G1-form | Plan readout exists in deployment domain; residual head viable as serving-side monitor (FSM governance still separate) |
| (b) ≪ (a) | TF-specific leakage inflated the original TF screen (AUC 1.000 TF artefact) |
| (b) ≈ (a) ≥ 0.75 | TF readout transfers to free-run; leakage reading not supported |
| (a) fails, Z ≈ plan | Remaining content is acoustics-bound; serving verification should be acoustic-verifier style (SSL frontend, Tamil pattern), not a plan head |
| plan ≈ clock/dur_prior | Position/duration tracking, not remaining content — H_readout dead for tested taps |

## 5. E2 main — three spaces, matched paths (after Stage-0)

PT phone-span broad-class probes, TFPROBE-M1 labels,
speaker-disjoint, frozen thresholds (notes E2). Space and path are
never pooled; each row below is its own cell:

| Space | Native path | Waveform-re-encoded path |
|---|---|---|
| (i) Mimi codec latents | RT sidecar / GENflow latents | GENmimi cell (`gen_mimi_dir`), lag-corrected per §3 |
| (ii) wav2vec2-xlsr SSL h8/h12 | RT wavs (`rt_dir` items) | GEN wavs (`gen_manifest`/`gen_flow_dir` items); Tamil frontend identity: `ta_probe_extract.py` wav2vec2-xlsr-53 SSL h8 (corrected identity, notes §3) |
| (iii) Pocket FlowLM L12 taps | native FREECAP L12 taps (`gen_flow_dir` `tf/probe/item_*.npz`) | L12 extracted from re-encoded wavs — extraction reuse/census is a worker step, not proven here |

Wrong-plan control (iii only): variant-(a) wrong-plan generations.
L12 AUC surviving a wrong plan reads acoustics; collapsing reads the
plan echo. Historical falsifier stands: deranged cells ≈ 0.50 are
expected (faithful to the wrong plan), not a specificity failure.
Decision (notes E2): SSL-space transfer with latent collapse after
lag correction ⇒ acoustic verifiers live in SSL space; FlowLM-tap
transfer counts only with the wrong-plan control passed; all-spaces
collapse ⇒ GEN-domain training required everywhere. Probe code for
(ii)/(iii) is existing worker-side tooling (domshift/Tamil lineage) —
this prep does not rewrite it; §3's tool covers the Stage-0 Mimi cell.

## 6. Failure interpretation (both experiments)

| Observed | Reading | Next action |
|---|---|---|
| Lag peak at L≠0, GENmimi AUC ≫ 0.527 there | Capture-alignment defect; domshift H1 reading revised, E2 re-scoped | Re-extract/relabel GENmimi at corrected lag; rerun (i) |
| Lag 0 peak, ≈0.527 reproduced, null ≈ chance | Alignment defect not supported; H1 conditional stands for tested contrasts | Proceed to §5 as designed |
| Flat ≈ chance all lags (and pooling, when run, ≈ chance) | Phonetic erasure in Mimi space for tested contrasts | §5 (ii)/(iii) decide deployment space |
| Inverted AUCs (CI < 0.5) at best lag | Systematic geometry/sign misalignment, not a pure lag | Do not flip signs post-hoc; record as measured |
| Split/support refusal, missing taps/labels | INCONCLUSIVE (unmeasured cell), never negative | Census gap → fix inputs, rerun stage |
| E1: coverage <0.999 dominates test items | Primary contrast undefined on truncated items (screen excludes them) | Report counts; do not quote truncated-silence AUCs |

## 7. Negative-controls checklist (mapped to existing outputs)

| Control | Where it already exists | Expected behaviour |
|---|---|---|
| Shuffled labels | Screen arm `shuffled|<tap>|ridge` (primary panel) + lag tool `null_shuffle` arm / `--selftest` null | ≈ 0.50 matched/macro; above-chance ⇒ leakage in split or labels |
| Clock-only | Screen arms `clock_t_raw`, `clock_t_lsym`, `clock_t_lsym\|mlp` | ≈ 0.50 elapsed-matched by construction; global AUC is sensitivity only |
| VAD / acoustic ceiling | Screen arms `vad_energy_clock`, `vad_energy_clock\|mlp`; `Z\|*`/`Zw\|*` heads (classified baseline) | Plan must lift ≥0.15 over best of these (G1) |
| Raw EOS logit | Screen arm `eos_logit_raw` (skipped with reason if traces short) | Baseline in the same margin |
| `dur_prior` | **ABSENT from screen code** (§4 BLOCKED) | Required in amended E1 margin before authoritative E1 |
| Wrong-plan | E2 (iii) variant-(a) generations — not in `residual_head_screen.py` | Deranged ≈ 0.50 expected; L12 transfer claims void without it |
| Coverage sensitivity | Screen `coverage_sensitivity` block (≥0.999 items only) | Primary reading must survive it |

## 8. Manifest template

`manifest_template.json` (this directory): cell schema (`panel`, mode,
`labels_source`, `taps` in screen canonical names) + one
`panel_row_example` reusing `panel_validate.py` field names exactly
(`filename, audio, ipa, language, prompt_audio, prompt_ipa,
prompt_source_filename, self_prompt, split{prompt_s,
target_start_s}`). Prompt≠target rule encoded in the template and
enforced by the validator (§0 smoke). Placeholder paths fail the
validator by design until worker paths are substituted.

## 9. READY vs BLOCKED per step

| Step | Status |
|---|---|
| Lag tool + tests + selftest | READY (Mac-proven §0); worker deploy + SHA-256 recording is a coordinator step |
| Manifest template form | READY (Mac-proven §0/§8); worker PANEL rows BLOCKED on real paths |
| Census commands (§2) | READY to run; results BLOCKED until LAN window |
| E2 Stage-0 export (`seq` from `item_meta`) | BLOCKED on GENmimi layout census |
| E2 Stage-0 audit run (§3) | BLOCKED on export |
| Span-pooling companion check | BLOCKED (separate step, not built here) |
| E1 arm (a) authoritative | BLOCKED on census + missing `dur_prior` arm (provisional form runnable) |
| E1 arm (b) TF-carried | BLOCKED on TF panel path resolution (§2) |
| E2 three-space probes + wrong-plan | BLOCKED on Stage-0 outcome + extraction-reuse census |

## NOT verified on this Mac

- Any worker path, capture layout, oracle-label coverage, or GENmimi
  npz key set (all census §2 items).
- The TF capture dir/oracle for E1 arm (b); variant-(a) wrong-plan
  capture locations for E2 (iii).
- `rt_label_sidecar` exact `X` width/layout beyond the recorded
  integrity block; whether its frames admit a `seq` derivation
  without touching worker files.
- Span-pooling behaviour (not implemented here), SSL/L12 extraction
  reuse on the GEN wavs, and every E1/E2 number — no GPU, SSH, or
  download was used; TF numbers, when produced, stay diagnostic.


=== FILE 4: battery/REGRESSION_BATTERY.md ===
# Per-acquisition regression battery — consolidation spec (2026-12-27 prep)

Status: DESIGN + PREP ONLY (Mac-local, zero SSH/GPU/downloads used to
write it). This battery is **not a new framework**: it is a spec
(`battery_spec.json`, instantiated per acquisition) plus entry
templates/builder (`battery_entries.py`) that clone the existing
readout/entry machinery inventoried in §1. Gates are copied verbatim
from their precedents (§3); where a precedent was amended, the
amendment governs and is cited. Nothing here has run yet — every leg
is READY-template or BLOCKED until its worker inputs are pinned (§7).

## 1. Inventory — existing machinery reused (cite before reuse)

| machinery | file | reuse in this battery |
|---|---|---|
| PLAST GEN+SCORE entry cloning | `reviews/20261226_night/plast_readout_entries.py:2-8,40-75` (clones `SEQDEES11R` E500/DE500 GEN/SCORE, fixes the `gen_fr500e` clone bug, strips run-state fields, wires GEN→TRAIN, SCORE→GEN, backs up the queue) | `gen_score` mode template shape |
| PLAST paired PER delta | `reviews/20261226_night/plast_paired_delta.py:2-8,29-48` (per-item PER = edits/ref_len by filename, 10,000-rep bootstrap seed 23, hit-max counts, missing pairs reported never imputed) | paired-PER leg readout (PLAST-shaped `*_preserve/recognition.json`) |
| PLAST aggregate table | `reviews/20261226_night/plast_readout_table.py:1-13` (PER+CI+hitmax+floor per arm/lang, MISSING never invented) | SCREEN summary glance only, never a gate |
| Canonical paired recognition | `experiments/nc1/paired_recognition.py:1-15,42-47` (STIT paired core, sentence units, missing `hit_max_frames` is an error, uncalibrated languages kept out of ALL_CALIBRATED) | preferred paired-PER readout when the recognition.json shape matches; `plast_paired_delta.py` remains the legacy item-bootstrap form — record which one decided each leg |
| KA retention entries DE/ES | `reviews/20261225_phonetic/ka_ret_dees_entries.py:1-12,22-55` (plain-eval clone of `KAEG-PARENT`, manifest/out/languages swapped to `exp/s1/{de,es}_dose/eval_manifest.jsonl`, parent/D1000/FS0 triple; explicitly 100-item diagnostic, NOT §62 dual-bulk) | `plain_eval` mode; FULL DE/ES legs |
| KA retention entries PT v2 | `reviews/20261225_phonetic/ka_ret_pt2_entries.py:1-12,28-48` (plain-eval clone; FREECAP capture template must NOT be reused — v1 rc6 lesson) | FULL PT leg |
| KA retention entries AR/PT v1 | `reviews/20261225_phonetic/ka_retention_entries.py:1-11` (`FREECAP-PT` / `ARORACLE-NAT` clones, parent controls pre-exist) | AR template precedent only; PT leg uses the v2 plain-eval form above |
| KA retention/EOS analyzer | `reviews/20261225_phonetic/ka_retention_analyze.py:1-11,82-88,119-143` (collapse-PER vs first arm paired by filename + EOS duration-ratio bands / cap rate from eval records) | EOS bands + paired collapse-PER support readout (CPU, `cpu.sh`) |
| KABIG readout form | `reviews/20261226_night/ka_readout2.py` (per-token dump retrofit) + `reviews/20261226_night/ka_paired_bootstrap.py:1-50` (sentence-cluster bootstrap 10,000× seed 23, Manski bounds, fail-closed dump parity) + outcome record `reviews/20261226_night/NIGHT_NOTES.md` KABIG section (lab CONFIRMED, vel INCONCLUSIVE-power at 3 clusters, conjunctive FAIL recorded) | generalization/context + donor-cell probe legs; power-short cell = INCONCLUSIVE, never negative |
| Tamil screen entries | `reviews/20261226_night/ta_prep/ta_screen_entries.py:1-19,45-51,62-81,92-94,100-144` (donor/FS0 clones, saves 100/250/500, prompt≠target enforcement at build, GEN `gpu_h=0.3`, SCORE CPU `gpu_h=0.0`) | SCREEN donor-leg shape + cost precedent |
| Tamil retention prereg + amendment | `reviews/20261227_evening/tamil/RETENTION_PANEL_PREREG.md` §1–§5 and Amendment lines 158–186 (fail-fast Gate 1/2, R-HI leg, paired EOS, repaired AR gate, CI-hi rule) | FULL tier structure and every FULL gate below |
| Replay audit (S74-01) | `reviews/20261227_evening/tamil/REPLAY_AUDIT.md` §1 (builder-proved zero-AR inheritance), §4 L0–L5 (exact LAN census commands) | Gate 0 precondition, §4 |
| Acquisition cost | `experiments/prosody/acquisition_cost.py:2-23,116-135,163-170` (imports `retention_curves.evaluate_gates`, never reimplements gates; missing/INCONCLUSIVE blocks `first_promotion_pass`; `first_candidate` is a screening knee, explicitly NOT a pass) + `experiments/prosody/retention_curves.py` | F-COST leg |
| EOS trace summary | `experiments/nc1/eos_trace_summary.py:1-15,48-67,111-113` (per-frame stop logit vs measured speech end; caps/premature-sweep; completeness enforced) | S-EOS / F-EOS readout (CPU over existing traces) |
| EOS offline ROC | `experiments/prosody/eos_offline_roc.py` (premature/late classification vs reference triggers) | available EOS instrument where traces+references exist; not a separate battery entry |
| Exposure audit | `experiments/prosody/exposure_replay.py:1-40` (EXPECTED/BOUND/REALISED/UNKNOWN labels; without `--realised` never REALISED), `experiments/r9/next/exposure_audit2.py:1-25` (encoder-segment presence, every phone field scanned), `reviews/20261226_night/allocator_audit_prep/census.py:1-10` (holder census) | Gate 0 sizing + F-EXPOSURE receipt leg |
| Panel validator | `experiments/r9/next/panel_validate.py:1-37` (fail-closed: required fields, prompt≠target recording/text, unique filenames, audio exists) | precondition §4 step 3 |
| Queue/budget | `docs/STANDALONE.md` (standalone queue, `qadd.py`, run_train/run_generate budget contract), `experiments/r9/qadd.py:1-4` (flock, refuses duplicates/unknown deps), `standalone/budget.py:5-16` (fails closed; refuses standalone queues holding non-`SA-` entries) | §5 execution; **battery entry ids must start `SA-`** |

Deliberately NOT reused: any new evaluator, threshold, or gate number.
A leg whose measurer is uncalibrated (no floor/calibration receipt) is
marked **INCONCLUSIVE-by-construction** in the spec and can never PASS —
it is reported, not dropped.

## 2. Two tiers and stop rules

**SCREEN (always first, cheap).** Donor cell at every save of the
training run itself (100/250/500) vs matched FS0, EOS on the donor
panel, PER-floor validity. Purpose: kill a dead arm for ~1 GPU-h
before any retention GPU is spent.

Stop rules (any one stops the battery; later tiers get no GPU):
1. Gate 0 replay census FAIL → STOP before GPU (S74-01 archetype).
2. Donor primary-dose gate FAIL, or INCONCLUSIVE-by-construction on a
   leg that was required to be calibrated → STOP.
3. EOS paired STOP-harm breach at primary dose → STOP-harm (no dose
   extension, no second seed, no threshold fudge).
4. PER floor invalid → that PER leg INCONCLUSIVE-by-construction
   (probe legs may still decide); never quote PER.

**FULL (only for SCREEN-pass candidates).** Fail-fast sequential form
(amendment): Gate 1 = primary critical-language retention leg +
paired EOS; Gate 1 FAIL → STOP, no further legs spent. Gate 2 =
remaining lineage legs + shared-symbol leg + donor-cell re-read +
generalization/context cells where calibrated + voice spot check +
cost accounting. Conjunctive rule verbatim in spirit:
FULL PASS requires the primary leg AND every lineage leg AND the
donor-cell leg; any INCONCLUSIVE blocks the conjunctive PASS exactly
like FAIL, with leg verdicts reported beside it (`RETENTION_PANEL_PREREG.md:80-85`).

## 3. Per-leg table (gates verbatim; amendment governs conflicts)

| leg | capability | panel (by reference) | metric | gate form (verbatim precedent) | failure interpretation |
|---|---|---|---|---|---|
| S-DONOR | donor cell acquired at 100/250/500 vs FS0 | donor panel (e.g. `staging-ta1/ta_panel.jsonl`, `ta_screen_entries.py:57-81`) | probe recall+twin FA at frozen thresholds and/or paired PER | per-acquisition prereg text copied into the spec; Tamil precedent: Δrecall vs FS0 ≥ +.30, CI-lo ≥ +.20, twin FA ≤.05 real / ≤.15 codec (`TAMIL_TRANSFER.md:346-349`); KABIG lab precedent: CI-lo > +.20 (`NIGHT_NOTES.md` KABIG) | donor≈FS0 at primary dose ⇒ no acquisition; STOP. Dose descriptives at 100/250 never re-gate post hoc |
| S-EOS | stopping on donor panel | same generations as S-DONOR (records + traces) | cap (`hit_max_frames`) paired vs parent; premature/late (`eos_trace_summary.py`) | paired-vs-parent STOP-harm (amended; absolute caps8 ≤2.0% is a separate promotion blocker) (`RETENTION_PANEL_PREREG.md` Amendment:3) | breach ⇒ STOP-harm; EOS track owns, never threshold-fudged |
| S-FLOOR | PER measurer validity | real-speech floor panel per language | real-speech PER floor | floor >.30 ⇒ UNCALIBRATED/INVALID_EVALUATOR (`SUPERVISED_TRACK.md:223` form; `RETENTION_PANEL_PREREG.md:43-48` incl. AR >.40 probe-only special case) | invalid ⇒ PER leg INCONCLUSIVE-by-construction |
| F-RET-AR (primary; clone per critical language) | critical-language retention | AR retention panel seed 11 (`RETENTION_PANEL_PREREG.md:36`) | paired collapse-PER (median+aggregate) + calibrated contrast probes | median ΔPER ≤+.010 AND aggregate Δ ≤+.010, CI-hi ≤+.015; probe recall NI −0.10, twin FA ≤.05 (Amendment:4) | donor↓+FS0 intact ⇒ unprotected-replay interference (S72-07 form); both↓ ⇒ pool/continuation drift, promotion still blocked |
| F-RET-ES/DE/PT | lineage retention | `exp/s1/{lang}_dose/eval_manifest.jsonl` n=100 seed 11 (`ka_ret_dees_entries.py:30`, `ka_ret_pt2_entries.py:25`) | paired PER vs parent +EOS; contrast probe only if panel carries tokens AND calibrated | **CI-hi ≤ +.015 required**; point∈(0,+.015]+CI-hi>+.015 ⇒ `RETENTION_SCREEN_PROVISIONAL` + pre-registered n=500 escalation (Amendment:5 — supersedes the original point-only form) | any FAIL with primary PASS ⇒ partial tradeoff; no promotion language |
| F-RET-HI (shared-symbol) | donor-sharing symbol interference | hi retroflex panel, calibrated on hi real speech first | joint probe recall+FA, paired parent/child | recall NI −0.10 vs parent, twin FA ≤.05 where calibrated (Amendment:2) | FAIL ⇒ add language to replay critical set for any retrain |
| F-GEN-CONTEXT | held-out context generalization | held-out context panel if one exists | per-cell/context recall+FA, cluster bootstrap + Manski (KABIG form) | per-acquisition prereg verbatim (KABIG: CI-lo ≥+.20 + measurer legs, conjunctive across places) | trained-context-only ⇒ marking-bound; few clusters ⇒ INCONCLUSIVE-power, not negative |
| F-VOICE | voice-conditioning independence | donor texts × ≥2 prompt speakers crossed | donor−FS0 delta per voice | pre-register per-voice (or voice-stratified) PASS form; ≥2 speakers minimum for any PASS, single-voice caps the claim (`RETENTION_PANEL_PREREG.md:109-115`) | voice-only effect ⇒ prompt familiarity, not capability |
| F-COST | cost-to-first-pass | joins SCREEN/FULL reports over 100/250/500 saves | `acquisition_cost.py` milestones | missing/INCONCLUSIVE blocks promotion pass like FAIL; `first_candidate` ≠ pass (`acquisition_cost.py:13-15,116-135`) | no pass ⇒ cost reported null, never invented |
| F-EXPOSURE | pool exposure receipt (support, not conjunctive) | as-run donor+replay manifests/config | EXPECTED draws + segment presence | no PASS gate; REALISED label only with a trainer counter dump (`exposure_replay.py:1-40`) | expected-0 critical exposure predicts retention FAIL from the pool |

Conflicts resolved by the amendment (recorded so no implementer
re-litigates them): DE/ES/PT point-only → CI-hi form; EOS absolute
2.0% trigger → paired-vs-parent trigger; AR aggregate ≤0 → paired NI
form. All three are `RETENTION_PANEL_PREREG.md` Amendment lines
171–182.

## 4. Preconditions — fail-fast order (all 0 GPU-h, before any entry)

Run in this order on the worker; stop at the first failure. The order
is cheapest-and-most-discriminating first: a refused budget/entry
costs seconds, a failed census costs minutes, GPU costs hours.

0. **Budget + disk + identity.** Budget guard must READ COMPLETE for
   the tier estimate (ceiling unchanged by this battery); ≥100 GB free
   (`docs/dgx.md`); `date -u` + queue state read on the worker.
1. **Replay census (Gate 0, the S74-01 lesson).** The as-run replay
   manifest's languages must be a **superset of the lineage critical
   set**, each critical language >0 rows. A builder cloned from a
   template must assert this — a cloned template silently inherits
   the template's pool (`REPLAY_AUDIT.md` §1: zero hits for `replay`
   in the screen builder). Verify (worker, CPU):
   ```bash
   grep -o 'UPB_REPLAY_MANIFEST=[^ ]*' <ASRUN_ENTRIES.json> | sort -u
   python3 reviews/20261227_prep/battery/battery_entries.py check-replay \
       <ASRUN_REPLAY_MANIFEST.jsonl> ar,de,es,pt,hi   # <-- lineage critical set
   # equivalent one-liner census (REPLAY_AUDIT.md §4 L2 form):
   python3 -c "import json,collections; rows=[json.loads(l) for l in open('<ASRUN_REPLAY>') if l.strip()]; c=collections.Counter(r.get('language') for r in rows); print(sorted(c.items())); print('total',len(rows))"
   ```
   Exit ≠0 or any critical language missing/zero ⇒ STOP. Also record
   manifest SHA-256 + row count and EXPECTED draws at the **as-run** step
   count (`exposure_replay.py`; never reuse another run's dose figure).
2. **Measurer floors/calibration (CPU first) per leg.** Real-speech
   PER floor per panel language; probe calibration receipts (frozen
   thresholds, AUC/BA/FA on real speech). Uncalibrated ⇒ pre-mark the
   leg INCONCLUSIVE-by-construction in the spec *before* GPU spend.
3. **Panel validation.** `panel_validate.py` exit 0 on every manifest
   — this includes prompt≠target recording and prompt≠target text,
   unique filenames, audio existence (`experiments/r9/next/panel_validate.py:7-25`):
   ```bash
   $STAGE/cpu.sh experiments/r9/next/panel_validate.py <PANEL.jsonl>
   ```
   0 admissible prompt rows ⇒ fail closed; never patch prompts ad hoc.
4. **Checkpoint identity.** SHA-256 + weight form (EMA/raw) + trainer
   revision/config SHA recorded for parent, every donor save used,
   and FS0 (`RETENTION_PANEL_PREREG.md` §0 cross-revision caveat form).
   Generation must use the training-time revision (`run.sh gen` route,
   `ta_screen_entries.py:47-51`), asserted in the GEN template.
5. **Pin + dry-run.** SHA-256 of every deployed script on the worker
   vs the locally tested revision (AGENTS rule 10, symmetric both
   workers), then `qdryrun.py` on the emitted entries before `qadd`.

## 5. Exact LAN command sequence (worker; coordinator queues)

Assumes the instantiated spec is committed and deployed (rule 11:
same tree both workers, update only an idle worker). `$STAGE` =
`~/fable-upb-staging` (`docs/dgx.md`); standalone queue =
`~/upb-runtime/queues/standalone.json` (`docs/STANDALONE.md`).
Replacement values in `<...>` come from the instantiated spec.

```bash
# --- on dgx1 (or dgx2), in ~/upb (checkout, never the repo tops) ---
export STAGE=$HOME/fable-upb-staging
cd ~/upb && git status --short && git log -1 --oneline && date -u
df -h ~ | tail -1                                   # >=100 GB free required

# Gate 0 (step 1 above) + panel validation (step 3) + floors (step 2, CPU):
$STAGE/cpu.sh reviews/20261227_prep/battery/battery_entries.py check-replay \
    <ASRUN_REPLAY_MANIFEST> <CRITICAL_LANGS_CSV>
for P in <PANEL1.jsonl> <PANEL2.jsonl>; do
  $STAGE/cpu.sh experiments/r9/next/panel_validate.py "$P" || exit 2
done
sha256sum <PARENT_CKPT> <DONOR_CKPT_100> <DONOR_CKPT_250> <DONOR_CKPT_500> <FS0_CKPT>

# Budget pre-read for the SCREEN estimate (exit 0 = fits; standalone/budget.py:5):
python3 standalone/budget.py <SCREEN_ESTIMATE_H e.g. 1.2> /tmp/batt_budget_screen.json || exit 2

# Emit entries (builder reads LIVE queue templates; writes OUT only, never the queue):
$STAGE/cpu.sh reviews/20261227_prep/battery/battery_entries.py \
    reviews/20261227_prep/battery/<INSTANTIATED_SPEC>.json \
    ~/upb-runtime/queues/standalone.json /tmp/batt_screen_entries.json \
    --tier SCREEN --replay-manifest <ASRUN_REPLAY_MANIFEST> --check-panels

# Dry-run, then add (qadd refuses duplicates / unknown deps by construction):
python3 experiments/r9/qdryrun.py standalone/queue_worker.py \
    ~/upb-runtime/queues/standalone.json
python3 experiments/r9/qadd.py ~/upb-runtime/queues/standalone.json < /tmp/batt_screen_entries.json
python3 experiments/r9/qstat.py ~/upb-runtime/queues/standalone.json
```

GPU generations run only as queue entries (budget guard inside
`run_generate.sh`/`run_train.sh`, `docs/STANDALONE.md`); CPU scoring
via `$STAGE/cpu.sh` entries or suffix commands in SCORE entries.
Readouts after SCREEN (worker, CPU, over the generated dirs):

```bash
# paired PER (PLAST shape) and/or EOS bands + collapse-PER (ka forms):
$STAGE/cpu.sh reviews/20261226_night/plast_paired_delta.py <NC1_DIR> <ARM_A> <ARM_B>
$STAGE/cpu.sh reviews/20261225_phonetic/ka_retention_analyze.py \
    /tmp/batt_retention.json PARENT=<PARENT_EV> DONOR=<DONOR_EV> FS0=<FS0_EV>
# EOS traces (only where eos_traces.jsonl + STIT observations exist):
$STAGE/cpu.sh experiments/nc1/eos_trace_summary.py /tmp/batt_eos.json \
    <MANIFEST.jsonl> <OBSERVATIONS.jsonl> PARENT=<PARENT_GEN> DONOR=<DONOR_GEN> FS0=<FS0_GEN>
```

SCREEN verdict → only on PASS, repeat emit with `--tier FULL`
(Gate 1 legs first), then the KABIG-form bootstrap for probe legs:

```bash
$STAGE/cpu.sh reviews/20261226_night/ka_paired_bootstrap.py --help   # confirm flags on deployed rev
# cost accounting last, over the joins of all reports above:
$STAGE/cpu.sh experiments/prosody/acquisition_cost.py --help         # confirm flags on deployed rev
```

No polling loops: one waiter, completion notification (AGENTS.md
adaptive-wait rule). Readouts run on a worker, never left to the Mac.

## 6. Cost estimates (labelled ESTIMATE-precedent, never measurements)

This battery has never run; every number below is borrowed from a
named precedent and labelled as such. Training cost belongs to the
acquisition run, not the battery.

- **SCREEN ≈ 1.2 GPU-h ESTIMATE** = donor GEN at 100/250/500 (3×0.3)
  + FS0@primary (1×0.3); +0.6 if FS0 at every save. Basis:
  `ta_screen_entries.py:121` (`gpu_h=0.3` per GEN entry) and `:144`
  (SCORE `gpu_h=0.0`); Tamil screen charged band ~2–4 GPU-h for
  donor+FS0 including training (`TAMIL_TRANSFER.md:367`). EOS/floor
  legs: CPU-only, 0 GPU-h.
- **FULL ≈ 2–4 GPU-h in the Tamil shape** (4 lineage legs × 3 arms +
  donor re-read), formula **~0.3 GPU-h per 100-item leg-arm × arms ×
  legs** → 3–8 GPU-h for a full lineage (`RETENTION_PANEL_PREREG.md:130-133`).
  Corroboration: KABIG 389-item generations took ~21–22 min per arm
  (`NIGHT_NOTES.md` KABIG section) ≈ 0.35 GPU-h/100 items.
- F-COST / F-EXPOSURE: CPU-only, 0 GPU-h (pure manifest/report joins).

## 7. Builder (`battery_entries.py`) — what it does and does not do

Trivially feasible, therefore built — but deliberately narrow:

- `check-replay MANIFEST lang,...` — Gate 0 census (stdlib only).
- `emit SPEC QUEUE OUT [--tier] [--replay-manifest] [--check-panels]` —
  clones `plain_eval` (KAEG-PARENT substitution form) and
  `gen_score` (PLAST/Tamil GEN+SCORE form) entries from the **live
  worker queue**, asserts every substitution lands, strips run-state
  fields, wires depends, refuses duplicates/unknown deps/unresolved
  `<...>` placeholders, and writes an OUT_ENTRIES file only (never
  touches the queue — `qadd` stays the coordinator's step, exactly as
  in `ka_ret_dees_entries.py` / `ta_screen_entries.py`).
- `cpu_only` legs emit nothing: EOS/cost/exposure commands consume
  outputs that exist only after generation, so §5 gives their command
  templates and the builder lists them as skipped. Inventing their
  flag strings at emit time would be a new, untested shape — refused.

Verified on the Mac with a synthetic queue/spec/panels (plain_eval +
gen_score emission, Gate 0 pass/fail, template-refusal, placeholder
refusal, panel_validate gate); **not** verified against any live
worker queue, template string, or real panel (§8).

## 8. READY / BLOCKED per element

| element | status |
|---|---|
| `battery_spec.json` template + `battery_entries.py` + this doc | READY (Mac files exist; builder synthetic-tested) |
| Entry shapes (plain_eval, gen_score), paired readouts, KABIG bootstrap, EOS summary, cost tool, exposure tools, panel_validate | READY—code exists in repo (cited §1); worker deployment/hash-pin is a §4 step 5 check, not re-proven here |
| Live queue templates (`KAEG-PARENT`, PLAST GEN/SCORE ids) | BLOCKED—absent locally by design (live queue is worker-only); builder fails closed without them |
| Panels/manifests, replay pool, checkpoints, floors, traces for any future acquisition | BLOCKED—worker-held, by reference only; pin hashes at instantiation |
| F-VOICE multi-voice crossed panel; F-GEN-CONTEXT held-out panel; F-RET-HI hi calibration | BLOCKED until built/calibrated on worker; until then those legs are INCONCLUSIVE-by-construction |
| Any battery number (cost or capability) | NOT measured — §6 values are labelled precedent estimates |

## NOT verified

- Builder against a live worker queue or any real template string
  (synthetic fixtures only); `qdryrun`/`qadd` on emitted battery
  entries; symmetric deployment of this directory on dgx1/dgx2.
- Worker manifest hashes/sizes/seeds, as-run replay pool and trainer
  revisions for any acquisition (Gate 0/step 4 receipts pending).
- Flags of `ka_paired_bootstrap.py` / `acquisition_cost.py` CLIs are
  cited from their docstrings; §5 runs `--help` on the deployed
  revision before use rather than trusting this doc.
- Whether `gen_score` SCORE templates on the live queue still match
  the PLAST/Tamil shapes assumed in §1 (builder asserts substitutions,
  but a changed template body is a worker-side read).


=== FILE 5: gallery/GALLERY_LAN_PREP.md ===
# Gallery LAN prep — missing text, SW/XH/YO candidates, route recovery (2026-12-27)

Mac-only light prep. Zero SSH, zero GPU, zero downloads, no audio generated, no UX
code touched. Read-only inputs; the only writes are the three files in this
directory. Machine-readable companions: `missing_text.json`,
`swxhyo_candidates.json` (both emitted mechanically from the local records cited
below and JSON-validated).

## Inputs actually used (and one path substitution)

- `~/Downloads/UPB_listening_20261227_preview2/gallery_coverage.json` +
  `gallery_coverage.md` — 78 source rows; 9 languages present (ar cs de en es fr
  hi it pt); sw/xh/yo absent (`new_generation_needed`); actions:
  `missing_text` ×7, `route_not_recorded` ×78, `compute_metrics` ×78,
  `reusable` ×71.
- `~/Downloads/UPB_listening_20261227_preview2/manifest.json` — 78 rows, identity
  `UPB D3b@3000`, checkpoint `SEQSTEP5D3BAR-S23R1/train/checkpoint_003000.pt`.
- **Requested** `~/Downloads/UPB_listening_latest/manifest.json` **does not exist
  on this Mac.** The substitute used: `~/Downloads/UPB_listening_latest_BUILD/
  pack_final3/manifest.json`. Its 78 rows are identical to preview2's (0 differing
  rows), and its file SHA-256 (`4b126fd1…9651e4`) matches preview2's
  `html_rebuild.source_manifest_sha256` / `source_pack: UPB_listening_latest`.
  So pack_final3 **is** the source pack locally.
- Build inputs beside it: `UPB_listening_latest_BUILD/inputs/pool.jsonl`
  (round-1, 73 rows, placeholder identity) and `inputs2/pool.jsonl` +
  `inputs2/pool_licensed.jsonl` (78 rows, the current pack's build pool).
- Generation handoff mirror: `~/Downloads/upb_gallery_handoff/gen/`
  (`results.json`, `eval_manifest.jsonl`, `texts.jsonl`, `eos_traces.jsonl`).
- Repo records: `docs/datasets/REGISTRY.md`, `docs/IPA_FRONTEND.md`,
  `docs/DONOR_ATLAS.md`, `reviews/20261225_phonetic/ATLAS.md` + `SELECTION.md`,
  `releases/mit-inference-compat-20261215/` (README, `PANEL_RECEIPT.json`,
  `records_G1_A0.jsonl`, `records_A1.jsonl`),
  `reviews/20261222_neon_h1/phase0/gate_manifest.jsonl`,
  `reviews/20261227_evening/gallery/RECEIPT.md` (read-only; its LAN backlog
  agrees with the coverage counts above).

Join sanity (measured locally): manifest `used_ipa` == handoff `eval_manifest`
`ipa` == handoff `results.json` `ipa` for **78/78 rows** (joined on
`variant_label`). `results.json` reports `elapsed_s` 103.19 for its 78 renders.

## 1. The 7 `missing_text` rows — all Czech, 3 distinct items

Every cs row in the pack is affected (7/7). The missing fields on each row are
`text`, `target_text`, `prompt_text` and `reference_transcript` (all null;
`expected_ipa`/`prompt_ipa` are also null on all 78 rows, but only the text
fields are flagged `missing_text`). What **is** recorded per row: the sent
(`used_ipa`) IPA, speaker label, prompt/reference/generated players, and a
`reference_source` with worker path + licence (MLS clean pool, CC BY 4.0;
prompt licence CC0-1.0 in `inputs2/pool_licensed.jsonl`).

| row id | distinct item | sent IPA (`used_ipa`) |
|---|---|---|
| `cs__cs__common_voice_cs_25922309` | 25922309 | `kˈomise a ʃpˈaɲelskeː pr̝̊ˈet͡sedɲˌit͡stviː` |
| `cs__cs__common_voice_cs_22465834` (+`_altA`, `_altB`) | 22465834 | `fʃˈak mˈuːʒe biːt ˈuːspjeʒnaː pˈoʊze dˈemokrˌatit͡skaː ˈevropa` |
| `cs__cs__common_voice_cs_23963045` (+`_altA`, `_altB`) | 23963045 | `prˈostr̝̊edɲˌit͡stviːm ˈozbrojˌeniːx sˈil rˈuskeː fˈederˌat͡se` |

Local search log (all negative — this is why the status is BLOCKED-absent):

- preview2 / pack_final3 manifest: text fields null on all 7 cs rows.
- `inputs2/pool.jsonl` + `pool_licensed.jsonl`: same 7 ids, text fields null;
  these pool files do not even carry `frontend_id`/`ipa_route` keys.
- handoff `texts.jsonl`: explicit `{"text": null}` entry for every cs filename.
- handoff `eval_manifest.jsonl` + `results.json`: IPA only; no text field, no
  route/frontend keys (key lists in `missing_text.json`).
- Round-1 pool (`inputs/pool.jsonl`) cs rows are *different* items
  (`pub-cs__13856974835316716349…`, `mit-cs__…36650783…`, `ms-cs__…10044796727923260407…`);
  none of the three missing ids appears there. Repo-wide search for
  `22465834|23963045` finds only the round-1 receipt's audio-path mention of
  25922309 (no text).

Recovery source (worker-only): the source pool that produced the reference
audio. `eval_manifest` records, per item, `split.source_audio` =
`/home/gabriele/frankenstein-lab/phon/recipe_eu/data/cs.cv/audio/common_voice_cs_<id>.wav`
(Common Voice 17 cs) and the reference wav under
`/home/gabriele/fable-upb-staging/data/mls23clean/wav/target/cs__common_voice_cs_<id>.wav`.
The orthographic transcript should sit in the cs.cv pool metadata (CV sentence
table) and/or mls23clean transcript sidecars — **exact sidecar filename:
BLOCKED-absent locally** (no local record names it). Do not reconstruct text
from IPA; that would fabricate orthography.

Exact LAN retrieval (read-only; discovery first, then text-only extraction;
`$STAGE` = `~/fable-upb-staging` per `docs/dgx.md`):

```bash
# 1) discovery — confirm transcript sidecars exist and their names (dgx = worker 1)
ssh dgx 'ls ~/frankenstein-lab/phon/recipe_eu/data/cs.cv/; ls ~/fable-upb-staging/data/mls23clean/'
# 2) extraction — text sidecars only, no audio/model load
ssh dgx 'STAGE=~/fable-upb-staging; $STAGE/cpu.sh python3 -c "
import pathlib
ids=[\"25922309\",\"22465834\",\"23963045\"]
roots=[pathlib.Path.home()/\"frankenstein-lab/phon/recipe_eu/data/cs.cv\", pathlib.Path.home()/\"fable-upb-staging/data/mls23clean\"]
for root in roots:
  for p in root.rglob(\"*\"):
    if p.is_file() and p.suffix in (\".txt\",\".tsv\",\".jsonl\",\".json\",\".csv\"):
      for ln in p.open(errors=\"ignore\"):
        if any(i in ln for i in ids): print(p, ln.strip()[:400])
"'
```

Then backfill the 3 distinct texts into a **new** manifest revision (see §3
procedure — never edit the pack in place). The `_altA/_altB` variants share
their base item's text/IPA, so 3 lookups close all 7 rows. Per-row detail,
worker pointers and the local-search log: `missing_text.json`.

## 2. SW / XH / YO candidate inventory (local records only)

Zero sw/xh/yo rows in the current pack: no reference, prompt, generation or
metrics for the current checkpoint. What exists **locally** is records, not
usable gallery rows. Four local record families (full detail in
`swxhyo_candidates.json`):

1. **Round-1 pool** (`UPB_listening_latest_BUILD/inputs/pool.jsonl`, 73 rows):
   sw ×4 — all renders of one item (`mit-sw__sw__common_voice_sw_29859709`,
   G1/A0 × HIST/MIT), **no text, no prompt** (`prompt_wav` null);
   xh ×6 — two `pub-xh` FLEURS rows (same text, prompts `donor-0a67` /
   `donor-1410`, `voice__0a67.wav` / `voice__1410.wav`, prompt licence CC0,
   reference FLEURS CC BY 4.0) + four `mit-xh` renders of item
   `xh__9010459134397514512` (no text/prompt);
   yo ×8 — four `pub-yo` FLEURS rows (two texts × the same two donor prompts,
   same licence pattern) + four `mit-yo` renders of `yo__6713804320134205385`.
   **All referenced audio files are absent on this Mac**
   (`~/Downloads/UPB_listening_gallery_v3/` does not exist; verified
   `prompt_wav_local_exists=False` on sampled rows), and these renders are
   G1/A0-era, not D3b@3000. They cannot be relabelled into the current pack.
2. **MIT-compat panel** (repo, `releases/mit-inference-compat-20261215/`):
   2 items per language — sw `29859709`, `36003676`; xh `9010459134397514512`,
   `2982973636291836064`; yo `6713804320134205385`, `7803682351272351716` —
   all `CANDIDATE_RULE_EXECUTION_CLEAN`, PASS renders on G1/A0/A1. Records
   only: no text, prompt, reference or audio in the bundle (by its README).
   Candidate-clean ≠ MIT-verified: `table_lineage_verified=false`.
3. **Neon H1 gate manifest** (repo, 170 rows; 12 per sw/xh/yo): filename,
   per-utterance speaker label, worker audio path, IPA. No text, prompt or
   licence fields. Shows worker audio pools exist (`mls23clean/wav/target/…`,
   `r9pool7/wav/target/…`, `upb-runtime/staging-trim3/audio/…`) — contents
   unverified tonight (zero SSH by design).
4. **Registry pools** (`docs/datasets/REGISTRY.md`): G1-original pool
   `data/r9pool7s/train.jsonl` on both workers (SHA-256 `44005561…e86bd09`;
   FLEURS rows sw 362 / xh 348 / yo 1,739 CC BY 4.0; CV17 sw 1,638 CC0);
   MIT sidecar **dgx2 only** (`mixed23_data_N_mit`; unsafe quarantined
   sw 32 / xh 119 / yo 230 + 2 yo alignment); `r9pool7s_xhbal` dgx2-only with
   licence `null`; `recipe_africa` (23G, contents/licences unenumerated);
   SLR86 Yoruba CC BY-SA candidate (not downloaded). `DONOR_ATLAS.md`: sw/xh/yo
   are Mixed23 incumbents (unique h 28.18 / 9.33 / 7.51); speakers unknown for
   CV/FLEURS rows (client-id map not on worker).

Per-language gaps (all three): **reference** missing locally (worker audio per
registry/gate paths, unverified); **prompt** missing locally (only round-1
xh/yo donor-prompt *paths*, files absent, SHA unverified; sw has no prompt
record at all); **generation** needed with the current checkpoint;
**metrics** needed (ASR/PER pass exists for none of the 78 present rows
either; xh clicks are recogniser-invisible and yo tone is UNTESTED per
`SELECTION.md`, so PER cannot carry those claims); **licence/IPA blockers**:
FLEURS CC BY 4.0 + CV17 CC0 are pool-clean but per-prompt redistribution rights
must be recorded at selection; HIST routes are eSpeak-family (registry:
yo=`rules`, sw=`espeak`, xh=`espeak`); MIT candidate tables are
execution-clean only — lineage/licence open (`docs/IPA_FRONTEND.md`), and
`r9pool7s_xhbal` must not be used until receipted.

Grouping plan:

- **Present 9 languages (current pack, computed from manifest):** 18
  same-text/different-voices groups of 3 (ar×2, cs×2, de×2, en×2, es×2, fr×2,
  hi×2, it×2, pt×2; each: 1 text/IPA, 3 distinct prompt SHA-256, all players
  present). Same-voice/different-texts: see §4.
- **sw:** no group constructible locally (one text-less item, no prompts).
  Needed: recover one item's text on worker → ≥2 independent prompts → ≥2
  current-checkpoint generations (same-text group); +1 generation for a
  2-text same-voice group.
- **xh:** same-text/different-voices *candidate by prompt path only*
  (round-1 pub-xh item `14542567226151356185`, prompts donor-0a67/1410).
  BLOCKED locally: files absent, SHA unverified, old-era renders. Rebuild =
  verify prompts on worker, regenerate 2 rows. Same-voice: +1 generation
  once a prompt is verified.
- **yo:** both group types exist *by prompt path only* in round-1 records
  (2 texts × {donor-0a67, donor-1410}); same BLOCKED-locally caveats.

## 3. Route metadata recovery (`route_not_recorded`, 78 rows)

Local evidence (all checked): per-row `frontend_id`, `ipa_route`,
`ipa_route_status` are **null on 78/78 manifest rows**; the pack identity
carries only the descriptive string `"true IPA per row (results.json ipa; sent
IPA on each card)"`; `inputs2` pool files lack those keys entirely; handoff
`results.json` / `eval_manifest.jsonl` / `texts.jsonl` have no route/frontend
keys at all. Joining across records changes nothing: `used_ipa` is identical
everywhere (78/78), but no local record states *which frontend/route produced
that IPA per row* for the D3b@3000 generation. The round-1 pool shows the
shape a recorded route takes (`EXACT IPA INPUT TO THE G1 LOADER`,
`CANDIDATE_RULE_EXECUTION_CLEAN`, `NO_MIT_TABLE`) — for different rows/era.
`docs/IPA_FRONTEND.md` forbids inferring routes per language from genealogy;
the G1-receipt language defaults (cs/en/hi/it historical eSpeak) describe the
G1 pool, and these 78 rows arrived via the eval "true IPA" path, so copying
language defaults into rows would be fabrication.

**Status: BLOCKED-absent locally for all 78.** Exact LAN backfill (read-only
extraction → new revision; never edit a pack in place silently):

```bash
# 1) locate the source pack manifest on the worker (path not recorded locally)
ssh dgx 'find ~/Downloads ~/fable-upb-staging -maxdepth 5 -name manifest.json 2>/dev/null'
# 2) read-only extraction, join on variant_label (verified join key, 78/78 IPA-equal)
ssh dgx 'STAGE=~/fable-upb-staging; $STAGE/cpu.sh python3 -c "
import json,pathlib
src=pathlib.Path(\"<FOUND_SOURCE_PACK>/manifest.json\")
rows=json.loads(src.read_text())[\"rows\"]
for r in rows: print(r.get(\"variant_label\") or r.get(\"id\"), r.get(\"frontend_id\"), r.get(\"ipa_route\"), r.get(\"ipa_route_status\"))
"'
```

Procedure: (a) record source path + SHA-256 of every file read; (b) write an
overlay sidecar + `manifest.rev2.json` in a **new** pack directory with a
provenance note (extractor, date, sources); originals untouched; (c) rows the
source does not cover stay null → the fail-closed "route not recorded" label
stays (per `RECEIPT.md`: record at generation — if the upstream generation
records also lack route, the honest fix is recording it at the next licensed
regen, not backfilling by inference); (d) HTML-only refresh via
`listening_gallery.py --from-pack` (0 GPU-h) + `verify_pack` if the
coordinator wants the recovered route displayed.

## 4. Same-voice / different-texts — verdict: 2 true groups exist

Criterion (per task): identical prompt-audio raw SHA-256, different target
texts. Result over all 78 rows (76 distinct prompt SHAs):

| language | prompt SHA-256 | rows |
|---|---|---|
| it | `6d22e59a8a3e6f6b48a6fcb277a0a68144c0bedbe3f45255632ee386bfd064f6` | `it__it__7444_6589_000148_altB` + `it__it__13092_11418_000025` |
| pt | `37078a336cae0acd52fd3b0e9e91fe4ebb8773602afccd6ed37f619d06380c52` | `pt__pt__2961_10229_000120` + `pt__pt__12865_13396_000016_altB` |

Corroborated by re-hashing the local pack prompt files
(`raw__…__prompt.flac`): hashes match the manifest exactly, in minutes, on
this Mac. Both rows in each pair have prompt+reference+generated players
included. The pairs cross demo_groups (each `altB` was borrowed as a prompt
for another text's same-text group), so today they are unlabelled as a
same-voice demo — regrouping needs **zero new generations**. Caveat: the
it pair's texts are long natural sentences, not a minimal pair; and one pair
per language is thin evidence for any voice-consistency claim.

For ar/cs/de/en/es/fr/hi **no** same-prompt multi-text group exists
(prompt-speaker labels also show no shared prompt). Creating one 2-text group
per such language = **7 generations** (reuse one existing prompt per language
with a second text/IPA). Cost class (estimate, not tonight's measurement):
handoff `results.json` measured 103.19 s elapsed / 78 renders ≈ 1.3 s per
render GPU compute (load/queue excluded); the evening receipt estimates
≤1 GPU-h for ~30 generations. Either way: seconds-to-minutes class, ≪0.01
GPU-h expected — but queue/budget rules still govern the actual run.

## NOT verified

- Anything on either worker (zero SSH by design): cs transcript sidecar
  existence/name, source-pack manifest path/route fields, sw/xh/yo pool
  contents, prompt files for round-1 donor prompts.
- Round-1/MIT-panel/gate-manifest audio: files absent locally; existence on
  workers asserted only as recorded paths in local records.
- Whether `results.json`'s 103.19 s elapsed includes load/queue time (cost
  class is an estimate from that number + the receipt's ≤1 GPU-h estimate).
- Coverage `demos` column definition (cs shows 3 while manifest has 6
  same-text rows in 2 groups); grouping above is computed directly from the
  manifest, not from that column.
- Prompt-SHA equality is taken from manifest `raw.sha256` fields, corroborated
  by local re-hash for the 2 same-voice pairs only (not all 78 prompts).


END OF INPUT
