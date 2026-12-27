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
  `config.json` — BLOCKED-absent, §6 LAN retrieval). **Replay pool = the
  as-run PLAST pool cloned verbatim** (matched control governs: parent is
  DEACQ-S{11,23}@500, pre-AR lineage; injecting `replay_plusar.jsonl`
  would break comparability with historical L3/L4 — coordinator
  correction per Neon Q1, 2026-12-27 evening. AR-protection mandates
  apply to lineage trainings from D3A3000 onward, not to this control).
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

## Coordinator amendment 2026-12-27 (Neon Q1 adopted; governs ordering/status where it conflicts)

1. **Reorder by information-per-GPU-h:** PLAST Stage-0 screen (0 GPU-h)
   FIRST — it prices every future training. KAVEL-V1 and A0 next
   (eval-only). Tamil Gate 1 demoted to diagnostic-only (see 2).
2. **Decouple A0/C7 from TAMIL1 Gate 1.** A0 (parent D3A3000 zero-shot
   on Tamil + calibrated Hindi cells) evaluates the PARENT and is not
   gated on the retention survival of TAMIL1. TAMIL1 fails Battery
   Gate 0 by construction (0 AR rows, builder-proved): Gate 1 becomes
   an explicitly waived diagnostic read (expected-fail confirmation of
   the S72-07 archetype on a doomed checkpoint), sequenced AFTER A0;
   no promotion path runs through TAMIL1 regardless of outcome.
3. **C1 coverage risk (MNAR):** Stage-0 dump audit must test whether
   KABIG selection failure (39/~270, coverage 0.578) correlates with
   velar realization before resizing; a larger panel does not fix
   non-random selection. Disjoint-sentence supply + ka route/licence
   audit (C5 blockers) are Stage-0 exit criteria, not assumptions.
4. **C7 aspiration confound:** Hindi retroflex cells (ʈ/ʈʰ/ɖ/ɖʱ vs
   t/tʰ/d/dʱ, 4-way laryngeal) require aspiration/breathiness hard
   negatives in calibration — Tamil recipe does not transfer cleanly.
5. **C8 status corrected:** yo F0 instrument BUILD is CPU-ready;
   yo CALIBRATION is BLOCKED pending a speaker-ID map for CV/FLEURS yo
   rows (speaker-disjoint splits otherwise impossible); Igbo training
   remains BLOCKED-measurer. "One instrument decides two languages"
   withdrawn (tone systems differ; ig nasal vowels/k͡p unmeasured).
