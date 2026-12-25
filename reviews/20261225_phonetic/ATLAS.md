# UPB capability atlas — evidence-graded inventory (2026-12-25, Mac-local records only)

Scope: what the current UPB lineage provably has, per symbol/contrast, graded on
seven separate rungs. No rung implies the next. Inventory presence is never
upgraded into learned capability. Anything needing a worker-side re-check is
marked `TODO-COORDINATOR`; no SSH/GPU evidence was collected for this file.

## How to read

| rung | meaning | what counts as evidence |
|---|---|---|
| (a) in inventory | symbol/feature value exists in the schema tables | `upbn/phonetics_v2.py` bases + `upbn/schema_v3.py` lanes; STIT label predicates are inventories, not measurers |
| (b) observed in data | ≥1 token in a named corpus/manifest actually used or receipted | coverage counts on a named manifest; PHOIBLE listing alone is DOCUMENTED, not (b) |
| (c) exposed in training | tokens were in the effective exposure contract of a trained checkpoint (donor draws × passes, replay rows actually drawn) | training records + exposure accounting; a manifest on disk that the trainer never drew is not (c) (cf. SEQ46-01/02) |
| (d) recognised by calibrated measurer | speaker-disjoint real-speech (+ codec where required) gate passed for that contrast | AUC ≥0.90, BA ≥0.85, ≥20/class/half (`identity_calib.py` contract); PER floor ≤0.30 for panel claims; marking-only ≠ (d) joint |
| (e) acoustically learned | generated audio separates target vs twin: recall AND twin false-alarm measured on common samples, paired vs parent | probe + identity legs together; PER alone never reaches (e) |
| (f) causally controllable | single-feature edit changes that property and only that, graded | intervention with dose curve + specificity controls (PLAN §0 G-ctl) |
| (g) compositional generalisation | held-out combination realised with base intact, worst-neighbour scoring (PLAN §13.5 control) | held-out host/place/context never trained, base identity retained |

Grades used below: `YES` (measured in records), `PARTIAL` (one leg / one host /
one seed / exploratory decode), `NO` (measured absent or falsified for the tested
form), `UNKNOWN` (no measurement in records). Sources are cited per row; the
ledger (`reviews/20261210_neon_r3_audit/`) and `FINDINGS.md` govern where they exist.

## Lineage covered

Foundation: `kyutai/pocket-tts` English 24-layer, rev `db04f0e`
(`docs/MODEL_REGISTRY.md`). Encoder: hybrid `hybrid_v3`, schema v3, 129 features
in lanes core/modifier/tone/state/unknown (`upbn/schema_v3.py:48-62`;
`docs/architecture.md`). Codec 12.5 fps — fast-segment contrasts live in 1–2 latent
frames, the structural limit behind several `UNKNOWN`s below (PLAN §13.2 D3).

| checkpoint | genealogy | hull added | status in records |
|---|---|---|---|
| G1 = W2-HYBRID @8000, sha `0eedf70c…` | 7 langs cs en hi it sw xh yo, 11,412 rows / 22.3 h, 64k draws | anchor hull (§1) | research anchor; `v0.2.0-preview.1` staged, owner GO pending (`docs/MODEL_CAPABILITY.md` §5) |
| G1.1 / A0 EMA (A0b@2000) | G1 + DE/ES/PT qualified 2-of-3 seeds | de/es/pt PER-level; ç contrast (below) | BEST VALIDATED PUBLIC MODEL; release-manifest cross-check PENDING (`reviews/20261224_night/MODEL_MATRIX.md` #1) |
| Cumulative step-3 TRIM25P (SEQSTEP3TRIM25P-S23) | DE→ES→PT, λ_vel=1.0, trimmed targets, 25% replay pool 629 eff. rows | PT retained; caps cured at step 2, fragile at step 3 | designated step-4 parent; no promotable parent under §37 as written (PLAN §13.18) |
| D3a@3000 (SEQSTEP5D3AAR-S23, sha `cdcf1bf1…`) | TRIM25P-S23 + CV17-ar natural dose 3000, seed 23 (+ seed-11 replica) | ar q/ʕ (below) | AR recipe FROZEN; promotion HALTED on EOS gates (§59/§62) |
| D3b@3000-R1 (SEQSTEP5D3BAR-S23R1, sha `ee831b2b…`) | D3a recipe + PT replay context-expanded 196 rows/52 spk | = D3a + ar | research candidate for gallery; owner listening preference is non-blind qualitative, not a verdict (MODEL_MATRIX #3) |
| E4@3000 | D3a + duration-weighted PT replay | = D3a | NOT adopted: PT premature 0.238 vs 0.280 noise; caps8 pooled 2.26% FAIL (§63) |

Budget at writing: 217.396/380 GPU-h COMPLETE (`STATE.md` LAN night 2026-12-24/25).
Training seeds (S23/S11) and generation seeds (gallery seed 11, cfg 2) are distinct
quantities throughout; every atlas claim names which it rests on.

## 1. Anchor hull (G1 pool) — symbolic coverage, explicitly not capability

MEASURED counts (`reviews/20261215_research/PHONETIC_COVERAGE_G1_20261215.md`,
tool `experiments/prosody/phonetic_coverage.py`, 11,412 usable rows, 0 skipped):
70 base segments, 70 (base,modifier) combos by proxy, 12 modifier names.
`rw` is NOT in the anchor (zero-shot row only, floor 0.484 invalid);
`docs/MODEL_CAPABILITY.md` §2. Xhosa contributes only 348 pool rows.

| modifier | hosts | tokens | (a) | (b) | (c) | reading |
|---|---:|---:|---|---|---|---|
| long ː | 23 | 41,058 | YES | YES | YES | only strong hull modifier; includes vowel length + geminates pooled — the tool does not split them, so geminate (b) alone is UNKNOWN from this table |
| aspirated ʰ | 18 | 3,752 | YES | YES | YES | present as labels (xh/hi); acoustic aspiration never measured (§6) |
| nasalized ̃ | 7 vowels | 6,992 | YES | YES | YES | yo/hi mass; French/PT nasal claims are acquisitions, not hull proof |
| syllabic | 5 | 558 | YES | YES | YES | thin |
| breathy ʱ | 4 (b + 3 clicks) | 102 | YES | YES | YES | token-thin; breathy ≠ aspirated in hi labels (ʰ conflation, DONOR_ATLAS §3) |
| click_nasal (on clicks) | 3 | 109 | YES | YES | UNKNOWN* | *pool (b) YES; effective draws in G1 runs not receipted per-checkpoint — TODO-COORDINATOR |
| voiced_diacritic (clicks) | 3 | 22 | YES | YES | UNKNOWN* | negligible mass |
| ejective ʼ | 2 (t͡s, t͡ʃ) | 73 | YES | YES | YES | affricates only; stop ejectives effectively absent |
| dental / raised / devoiced | 1–2 | 7 / 1,078 / 631 | YES | YES | YES | single-host collinearity (centralized on `a` alone: 13,380) |
| palatalized ʲ, labialized ʷ | — | — | YES (schema) | NO in tool's 12-name list | NO | absent as hull modifiers; encoder can be *told* them, hull never showed them |
| pharyngealized ˤ | 0 | 0 | YES (schema) | **NO** | **NO** | entire modifier axis absent from G1 (MEASURED) |

Design warning (MEASURED count, PLAN §13.12): under pair+triple coverage with
effective hosts ≥2, 0 of 113 G1 types qualify as valid held-out consonant cells;
20 vowels qualify. Every consonant feature pair rides mostly on one dominant host
(effective hosts 1.0–1.8). This is why (f)/(g) claims below are narrow.

## 2. Pharyngealisation ˤ — the one axis with (e) evidence

Schema: emphatic differs from plain twin by one bit `mod_pharyngealized`;
voicing privative (`docs/architecture.md`; `upbn/schema_v3.py` modifier lane).
Kabyle donor (`kab_train.jsonl`, CV17 kab, CC0 recorded; 9,793 rows, ~10 h /
144 spk per DONOR_ATLAS Layer-2) adds ˤ on r/s/t/z/ð +20 combos + bases
ç ħ ʕ ʝ β (coverage receipt). Arabic CV17-ar (CC0 RECORDED, §56.1) is the second
ˤ donor.

| contrast | (a) | (b) | (c) | (d) measurer | (e) learned (recall+FA) | (f) causal | (g) composition |
|---|---|---|---|---|---|---|---|
| zˤ\|z (sibilant) | YES | YES kab+ar | YES (K0/N2/D3 arms) | YES marking AUC .976; identity z-rest AUC .9952 — legs separately calibrated, codec condition absent in original receipt | YES plain: joint (marked∧z) at real level 3–4k steps, 2–3 seeds (N2 EMA 116/110, 121/117 of 150; real 132) | YES for marking: ablation 0.73→0.07, lane-zero 0.09, injection +0.45 [0.36,0.55]; graded vowel cue saturates ≤1.0, cliff >1.0 | PARTIAL: held-out zˤ marked 0.69–0.81, base kept 70–86/150 in 3/4 seeds; seed 2 joint 30/150 = flat level → NOT replicated |
| sˤ\|s (sibilant) | YES | YES kab | YES | PARTIAL marking AUC .928 (57 tokens); probe FAILS real-speech calibration in later audit — counts INVALID as identity | PARTIAL plain seen: at real level at 4k (16.1); twin-term joint 18–24/57 exploratory | PARTIAL (marking ablation only; hybrid−flat +0.10 [−0.06,0.27] in single holdout = neither difference nor equivalence) | UNKNOWN — no valid held-out identity reading exists |
| ðˤ\|ð | YES | YES kab (960 tok) | YES | marking VALIDATED per-context (.952 medial/final); joint UNTESTED | PARTIAL seen-arm marking high; joint base retention seed-dependent (identity fragility, §17-27) | UNKNOWN | PARTIAL as *trained neighbour*, not as held-out test |
| tˤ\|t, rˤ\|r | YES | YES kab (220 / 286 tok) | YES | tˤ\|t REJECTED (all cells); rˤ no probe | UNKNOWN — incapable of measurement today | UNKNOWN | UNKNOWN |
| q\|k (uvular place, core) | YES base | YES kab+ar; G1 yo-loanword tokens only | YES kab/ar arms | YES place identity AUC .981 BA .93 one-vs-rest; marking pooled 1.0 | YES partial→PASS: kab plain q 0.49@2k, rising <0.5 real @4k (120/434 vs real 261); ar dose .074→.556, enlarged panel D3a .446 / D3b .502 PASS §59 form (213 marked/81 spk) | PARTIAL: q amplitude vs strength; twin damage observed (k→ɡ 26/73 under twin term; plain preserved under plain supervision) | **NO**: held-out q 0.05 vs seen 0.78, realised as k — new place NOT composed (1 parent/1 seed, twin term; plain test absent) |
| ħ\|h, ħ\|χ, ʕ\|ħ, ʕ\|ʁ | YES bases | YES kab+ar | YES | marking VALIDATED medial (ħ\|h .973, ħ\|χ 1.0, ʕ\|ħ .999); ʕ\|ʁ per-context only | PARTIAL: ħ marking leg strong in ar step-4 (ʕ\|ħ rec .969 FA 0); ħ\|h descriptive only | UNKNOWN | UNKNOWN |
| ħ, ʕ identity | YES | YES | YES | **NONE**: ħ\|h identity not_tested (n<20/half); no ʕ identity receipt | UNKNOWN — capability B (ħ) has NO valid evaluator (control 0.70 vs ≤0.40 required) | UNKNOWN | UNKNOWN |

Reading limits (all MEASURED): marking is *modifier detection at expected position*,
not consonant identity (NDR-02). The twin-margin term (rev 5) destroys plain twins
(h decoded 0–1/31; ðˤ\|ð FA rises 14–20/164 vs parent 7) and can be satisfied by
damaging the twin — plain supervision (twin-weight 0) preserves twins in both seeds.
Above modifier strength 1.0 the held-out host loses sibilance (z 110–117→4–36/150)
while trained ðˤ does not — backbone confound (emphatic seen only on non-sibilants,
65% ðˤ), amplified by fixed-norm encoder geometry (modifier norm ~1.75× core).
Cross-voice access partial in every arm (INCONCLUSIVE, probe drift unbounded).

## 3. Arabic D3 specifics (parent for the next screen)

CV17-ar donor 10,074 rows (written subset) + enriched slice sha `0ed4037e…`;
licence CC0-1.0 RECORDED (Mozilla terms at CV17.0, `reviews/20261219_licence/`).
Dose (natural, share 0.25): q|k .074@500 → .241@1000 → .370@2000 (B3b) →
.446/.502@3000 enlarged; AUC .548→.922; FA flat ≤.055. Enrichment never beneficial
(factorial .074/.241/.241/.185, no monotone effect) and PT-damaging at 500 steps,
unrescued by ×3 PT replay boost. ʕ|ħ retained-form PASS (.938–.969). AR PER PASS
(0.259–0.280 vs bound floor+0.05). EOS_PATHOLOGY at every dose: PV late-stop
.42–.47 (inherited, parent .50), PT premature .24–.32 from step 1000, caps8
2.26% > 2.0% FAIL. Promotion HALTED; AR recipe frozen at D3a-3000-natural (§62).
Generated AUC 0.525 at 500 steps with donor real recall 1.000 = genuine generation
gap, not threshold/jitter (jitter audit .48–.53).

## 4. DE / ES / PT / FR acquisitions (from W2-HYBRID, B3 recipe, §31/§39)

All MLS donors CC BY 4.0 RECORDED (FR pattern); PT donor CC0-1.0 RECORDED
(196 rows/28 spk/0.81 h custom build). Floors (100-row panels, EMA): de .109,
es .109, pt .223, fr .178 — all valid (≤.30). Zero-shot: de .226, es .132
(already ≤ floor), pt .367, fr .354 (ZS1).

| contrast | (a) | (b) | (c) | (d) | (e) | (f) | (g) |
|---|---|---|---|---|---|---|---|
| DE ç\|x (palatal fricative) | YES | YES de (14,125 tok; 0 in parent pool) | YES @100–500 | YES QUOTABLE incl. codec (recall .996/.991; FA form: EXP n=210 codec FA 4–9/210, paired ΔFA ≈0 ns) | YES: PER at floor @100 (0.109/0.113), contrast measured @500; retention-clean R1/R2 (caps 1/0, 1/1) | UNKNOWN (no dose-edit study) | UNKNOWN |
| DE vowel length ː, final devoicing | YES | YES de (65,125 ː tok) | YES | NO validated instrument (length) / label-categorical only (devoicing) | UNKNOWN — any length claim INCONCLUSIVE by preregistration | UNKNOWN | UNKNOWN |
| ES ɾ\|r, lenition β\|b ð\|d ɣ\|ɡ | YES | YES es (only β unseen in ZS1 inventory) | YES | NO — cells REJECTED on real speech | NO beyond PER: PER flat from @100 (.088→.087) = access, not contrast separation | UNKNOWN | UNKNOWN |
| PT nasal vowels ɐ̃\|ɐ etc. | YES | YES pt | YES standalone + step-3 | NO joint: ɐ̃\|ɐ, ũ\|u cells REJECTED (AUC .837/.838, CIs <.90); hidden LDA marking QUOTABLE (AUC CI-lo ≥.968, fresh speakers) but decodability ≠ realised contrast; ũ identity blocked; twin separation 0/88 pairs (oral ctx 2/3, nasal ctx 6/285) | PARTIAL marking retained SEQSTEP3 0.772 at PTACQ level; binary identity UNKNOWN | PARTIAL continuous only: patching moves probe/posterior bidirectionally (L6/L12/L18, saturates α0.5) §57, but clean oral twins already call nasal → binary flips undefined; §61 falsifier INCONCLUSIVE (off-manifold collapse) | UNKNOWN |
| FR nasal vowels (3 cells) | YES | YES fr MLS | YES (diagnostic arms only, NOT cumulative) | PARTIAL: 3 D1-QUOTABLE marking probes (§29); recogniser recall/FA .90/.01 doc-only, unseen-speaker NOT VERIFIED | PARTIAL: acquired by 500 steps PER .104–.105; FRNAS ablation: nasal-final load partially causal for caps (7/7 vs 10/13, PER +0.012) | UNKNOWN | UNKNOWN |
| FR front-rounded y ø, ʁ | YES | YES fr (donor +2 bases/+3 combos over G1) | YES diagnostic | PARTIAL recogniser .75/.00 doc-only | UNKNOWN per-contrast (PER-level only; no calibrated cell run) | UNKNOWN | UNKNOWN |

Cumulative reading (MEASURED): step-2 DE→ES erodes DE Δ+0.037 CI>0; all three
preservation remedies fail at s11 (capability replay +0.037, encoder freeze
+0.032, +EOS anchor +0.036). With DE-inclusive replay + λ_vel=1 distillation +
TRIM, step-3 DE→ES→PT retains DE/ES and acquires PT on both lineages (PER-clean)
but PV safety does not seed-replicate (caps step3 s23 5, s11 12). PT-ANCHOR
transfer falsified as cheapening lever: FR parent −0.006 PER @100 vs DE parent
(ns) despite −0.022 zero-shot screen — family proximity does not buy speed.

## 5. Remaining hull traits — inventory without measurers

| trait | (a) | (b) in G1 | (c) | (d) | (e)/(f)/(g) | source |
|---|---|---|---|---|---|---|
| Ejective stops pʼ tʼ kʼ | YES ʼ modifier | NO (73 affricate tok only) | NO for stops | NONE (no calibrated cell; `representable()` gate unpassed) | UNKNOWN×3 | coverage; TRAIT inventory §1 |
| Implosives ɓ ɗ ʄ ɠ | YES bases | UNKNOWN in G1 slice (Mixed23 sn/ha mass does not transfer) | UNKNOWN | NONE | UNKNOWN×3 | DONOR_ATLAS Layer-2 is Mixed23, not G1 — do not upgrade |
| Clicks ǀ ǃ ǁ ǂ + accompaniments | YES | YES via xh (ǀ 1337/ǃ 980/ǁ 836 unique in Mixed23; G1 xh 348 rows — exact G1 counts TODO-COORDINATOR) | PARTIAL (xh in hull; doses unreceipted) | NONE calibrated (presence AUC .84–.89 dev-only, type .53–.70; recogniser emits none) | UNKNOWN×3; legacy Xhosa-click probes not run on G1 (MODEL_CAPABILITY §3) | STIT matrix §1/§3 |
| Lateral fricative ɬ ɮ | YES | YES via xh/zu in Mixed23; G1 UNKNOWN | UNKNOWN | NONE (recogniser recall .00–.06 rejected) | UNKNOWN×3 | STIT matrix |
| Retroflex ʈ ɖ ɳ ɭ ɻ ʂ | YES | YES via hi (ʈ 1758 ɖ 697 ɳ 559 ʂ 354 unique Mixed23; G1 hi floor .547 uncalibrated) | YES (hi in hull) | marking VALIDATED on Tamil real speech (ɖ\|d .999, ɻ\|r .999, ʈ\|t medial .991, ɭ\|l pooled .938); ɳ\|n REJECTED; joint identity UNTESTED | UNKNOWN on G1 (no retroflex cell run on G1; hi row decides nothing) | STIT matrix; DONOR_ATLAS §4 |
| Aspiration ʰ / breathy ʱ | YES | YES labels (3752 / 102) | YES labels | NONE (recogniser emits ʰ 0/45 hi, 0/46 zu; VOT never built) | UNKNOWN×3 | TRAIT inventory |
| Geminate quantity tː\|t etc. | YES long | PARTIAL (pooled long; it geminates present, exact split UNKNOWN) | YES pooled | NONE usable (label-induced .90→class-blind .57; it CTC spans 1 frame) | UNKNOWN×3 | STIT matrix §2 |
| Vowel length aː\|a | YES | YES (41k pooled) | YES | PARTIAL cs only (.73/.01, unseen-speaker NV); beja AUC .718 <.75 bar | UNKNOWN×3 as joint claim | STIT matrix §2 |
| Tone H/M/L, contour | YES lane | YES via yo (H/L labels; M unmarked) + xh | YES | UNTESTED (H\|L .78, M\|L .59; STIT drops tone by default) | UNKNOWN×3 | STIT matrix; schema_v3 tone lane |
| Palatalisation ʲ, labialisation ʷ/ɫ, k͡p | YES | NO (ʲ/ʷ absent; k͡p yo mass in G1 NOT VERIFIED) | NO/UNKNOWN | NONE (zʷ cue .815 dev-only, no held-out control) | UNKNOWN×3 | coverage; DONOR_ATLAS §4 |
| Stop voicing t\|d k\|ɡ p\|b | YES privative | YES (all hull langs) | YES | UNTESTED at joint gate (Beja 2-spk PARTIAL only; fricative acoustic rule REJECTED .89/.77) | UNKNOWN×3 on G1 (signal measures show trained voicing realised ≥ real, exploratory — PLAN §13.11, not a gate) | TRAIT inventory |

ZS1 zero-shot (23 langs, generation-only): INCONCLUSIVE phonetic reading —
15/23 floors pass, `lg` floor broken, generated < real is not success, no paired
intervals or twin control (`FINDINGS.md` ZS1; PLAN §13.16). No C-core claim valid.

## 6. Evaluator floors that bound every claim above

Rule (§31 precedent): measure the real-speech floor on the candidate's own panel
first (CPU, 0 GPU-h); floor >0.30 ⇒ panel UNCALIBRATED, fail closed; >0.40 hard
INVALID (Tamil). Verified floors: de .109, es .109, pt .223, fr .178, es-v4
.122 (239 rows). G1 standard eval (EMA): it .191=en floor, en .202, cs .207,
sw .263 at floor; hi .547, xh .366, yo .446 uncalibrated/weak — those rows decide
nothing about contrasts (`docs/MODEL_CAPABILITY.md` §2/§4.1). Hi/xh/yo PER lines
must never be quoted as capability.

Language-specific contrast baselines: cs/en/it/sw at floor is (e)-adjacent for
*segmental content* only; language-specific contrasts of the seven anchor
languages were NOT MEASURED in G1 (pair probes exist for Kabyle only;
MODEL_CAPABILITY §3). Czech ř, Xhosa clicks, tone probes were legacy-line tools,
never run on G1.

## 7. EOS/stopping — the standing confound on every acquisition

G1 EMA stops reliably on 6/7 (0–2/42–60 caps) except yo FAILED (19/60);
raw weights cap heavily (en 20/60, yo 25/60). Every continuation regresses
stopping (6–22/188 vs 0 with/without twin term). Cumulative line: TRIM cures
step-2 caps (0 valid-only, 3 seeds) but not reliably step-3+; D3 line carries
EOS_PATHOLOGY throughout (PV late .42–.47 inherited; PT premature .24–.32;
caps8 2.26% FAIL). Mechanism (MEASURED, open): stop ~0.2·Tend+0.5·Lsym compression
(E6), TF fires at audio-end not content-end (TF v1/v3), backbone-locus double
dissociation (BB1/BB2 grafts), §28 EOS-anchor rescue seed-11-specific (seed-23
replication FAILED). Any new acquisition inherits this; EOS deltas vs parent are
co-primary readouts, never afterthoughts. PT completeness battery LOCK_FAILED
(no feasible tau; DROP_LAST1 FC .827 descriptive) and ES v4 LOCK_FAILED
(p_complete blind to internal omissions/appends) — automated completeness claims
on pt/es are currently unavailable; see PREREG hooks.

## 8. Unknowns register (do not upgrade)

1. Tamil retroflex/training: recogniser floor .479 INVALID, 0 retroflex emitted;
   reopen gate = floor <.25 AND ≥.85 real retroflex recall (Neon #5). Marking
   probes validated ≠ joint measurer. Training OFF until gate passes.
2. Amharic floor .483 INVALID (ZS1) — ejective data best, evaluator blocks PER.
3. Georgian/Armenian-free floors (ka, ig, vi, gu, ja, fi): NO floor measurement
   exists — UNKNOWN, CPU-measurable before any GPU-h.
4. Kabyle tˤ/rˤ marking, ħ/ʕ identity, geminate quantity: instruments missing or
   REJECTED; claims would be INCONCLUSIVE by tools' own gates.
5. G1-slice exact counts for clicks/lateral/implosive/geminate split and
   per-checkpoint realised exposure (counter dumps): TODO-COORDINATOR (worker
   manifests + `capability_atlas.py` run; no populated atlas JSONL found 2026-12-17).
6. Populated `capability_atlas.py`/`transfer_matrix.py` outputs per checkpoint:
   tools deployed symmetric, no per-checkpoint JSONL on workers at last search —
   TODO-COORDINATOR to confirm current state before quoting any atlas grade.
7. IPA routes for ka/ar/ig/vi/gu (no espeak-ng on dgx/dev at last check; no v3a
   rows): every non-MLS candidate needs a receipted route; silent fallback
   prohibited (AGENTS.md IPA provenance). TODO-COORDINATOR to re-verify binaries.
