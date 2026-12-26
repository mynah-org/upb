# Tamil retroflex joint probe — build + calibration plan (Mac prep, 2026-12-26)

Status: DESIGN ONLY. Zero SSH/network/GPU used to write this. Companion:
`ta_donor_prep.py` (same directory, syntax-checked + synthetic-smoke run
locally; see §6). Sources read in full: `CURRICULUM_DESIGN.md` §1.5/§2/§3.2,
`ARTICULATORY_RECOGNIZER.md` §1.1–1.2/§2/§5, `ka_donor_prep.py`, `ka_gate.py`,
`ka_floor.py`, `ka_probe_extract.py`, `ka_probe_multiclass.py`,
`ka_probe_codec.py`, `docs/datasets/REGISTRY.md` (FLEURS + IndicVoices
records), `docs/dgx.md`, `upbn/phonetics_v2.py` BASES.

**Why this exists.** Tamil retroflex marking probes are VALIDATED on real
speech (ɖ|d .999, ɻ|r .999, ʈ|t medial .991, ɭ|l pooled .938; ɳ|n REJECTED —
`docs/STIT_CAPABILITY_MATRIX.md` §1, SELECTION §3.2) but joint identity is
UNTESTED and the Tamil recogniser floor .479 > .40 is INVALID_EVALUATOR with
0 retroflex phones emitted. Marking ≠ joint (CURRICULUM §3.2). This plan
builds the joint measurer (CPU, 0 GPU-h) that unblocks any future Tamil
retroflex training read; it does not weaken the floor gate.

## 1. Probe design (mirror of ka domain probes, ta instantiation)

Form: **per-family multiclass ridge heads**, not binary pairs — the ka
binary EJ-vs-ASP head learned "−aspirated" (hull FA 0.86–0.93, cross-place
AUC 0.065 inverted); the fix was EJ-vs-{ASP, VOI, HULL} per place
(`ka_probe_multiclass.py` docstring/gates). Tamil analogue, per manner
family (place is the trait under test, so place = the class axis):

| cell | positives (ta real) | same-family plain twins (negatives) | hard negatives | precedent status |
|---|---|---|---|---|
| stop voiceless | ʈ (U+0B9F letter route) | t (U+0BA4) | hull plain t (it/es/cs); other-place stops p/k | ʈ\|t medial .991 validated; pooled REJECTED → per-context cells mandatory |
| stop voiced | ɖ — **no letter-route source** (see §4 blocker B2) | d — no letter either | — | ɖ\|d .999 on ta3 G2P labels; cell BLOCKED until voicing rule receipted |
| approximant | ɻ (U+0BB4) | r (U+0BB0 + U+0BB1, PROVISIONAL collision) | hull r | ɻ\|r .999 validated |
| lateral | ɭ (U+0BB3) | l (U+0BB2) | hull l | ɭ\|l pooled .938 / final validated; medial REJECTED |
| nasal | ɳ (U+0BA3) | n (U+0BA8/U+0BA9, PROVISIONAL collision) | hull n | ɳ\|n REJECTED (pooled+medial) — run as expected-fail control cell, gates below |

- **Joint criterion**: a cell counts JOINT only if (a) retroflex recall at
  the frozen dev threshold, (b) twin FA and hull FA controlled (gates §2),
  AND (c) place identity: retroflex tokens must not be callable as the
  other-place plain stops (ka place-identity-among-ejectives was 99.4%,
  `MEASURER_NOTE.md`). Marking-only passes (a)+(b) without (c) stay
  marking-level claims, never segment identity (NDR-02).
- **Front-end**: pinned `wav2vec2-xlsr-53-espeak-cv-ft` @2c73378 (present
  on workers per `docs/PINS.md`; fingerprint-verify on use). Localization
  by collapsed-ID CTC Viterbi (retroflex→alveolar twin ids; geminate Cː→C),
  label-independent — the recogniser decides *where*, never the class
  (ART §2.3). Hidden-state means over span±1 frame, layers {8,12,16,20}.
  **Primary layer L12** (Tamil precedent: ɖ|d L12 AUC .999), challengers
  8/16/20, lowest-passing-layer rule on dev real speech, selection blind
  to generated cells (ART §5.8). Acoustic feature block as in
  `ka_probe_extract.acoustic_feats` is registered as an arm, not primary
  (1-frame spans made it uninformative for ka: AUC ~0.51–0.72).
- **Contexts**: initial / intervocalic-medial / final cells separately —
  never pooled-blind (ʈ|t pooled REJECTED / medial validated; ʕ|ʁ lesson,
  ART §5.9). Geminate tokens (Cː) are a separate context class; they enter
  stop cells only as their collapsed twin span, flagged in the token JSONL.
- **Splits**: sentence-disjoint filename-hash tri-split (train/dev/test,
  mod-3, ka precedent) on FLEURS ta_in — ceiling **sentence-disjoint
  PROVISIONAL** because FLEURS has no speaker_id (ART §5.1; REGISTRY
  `google_fleurs_upstream` restrictions). True speaker-disjoint cells
  require the speaker-carrying ta3 pool (39 spk) — blocked on B1/B3 (§4);
  if receipted, re-split by speaker id and re-freeze thresholds on real dev.
- **Calibration hygiene**: thresholds/layer from real dev only; generated
  audio never calibrates (ART §5.8). Wrong-label permutation null +
  unseen-word cells via `stit.contrast.validate` per cell (null mean >0.5
  ⇒ cell stays REJECTED regardless of AUC). Coverage + Manski bounds on
  every rate; abstained tokens stay in denominators (ART §5.7).
- **PROVISIONAL-mapping tokens excluded from probe cells**: tokens whose
  letter used a PROVISIONAL mapping (ச s, ந/ன n, ர/ற r, வ ʋ, Grantha
  ஜ/ஸ/ஷ/ஹ) are extracted but tagged `prov=true` and excluded from
  calibration cells until resolved — except r/l/n twins where the twin
  letter itself is provisional (ர/ற, ந/ன): those cells run on the
  CONFIRMED letter only (ல for l; for r: neither letter is CONFIRMED, so
  the ɻ|r cell reports with `twin_route=PROVISIONAL` on its receipt and
  caps at marking-level until B2 resolves it).

## 2. Calibration gates (ka precedent, binding)

Real tier (per cell, per context; `ka_probe_multiclass.py` gates adapted
FA_ASP→FA_twin): **AUC ≥ .90, BA ≥ .85, FA_twin ≤ .05, FA_hull ≤ .10**,
min 20 train/test positives and negatives per subclass else cell SKIPPED-small
(never silently passed). Pooled-across-contexts numbers are descriptive only.

Codec tier (Neon Q1, blocking; `ka_probe_codec.py` docstring, unchanged):
train/threshold on REAL, freeze, test on Mimi round-trip tokens:
**RT AUC-lo95 (utterance bootstrap) ≥ .80, BA ≥ .75, FA_twin ≤ .15**.
Standing warning: ka coronal FAILED here (lo .754, BA .699) while lab/vel
passed — a real-tier pass promotes nothing without the RT leg. RT hull FA
at frozen thresholds is owed in the same run (ka left it open).

Floor leg (unchanged, NOT part of this probe): Tamil PER floor .479 >
.40 INVALID_EVALUATOR stands. Reopen condition (Neon #5): full-utterance
recogniser floor <.25 AND ≥.85 real retroflex recall; only then a PER leg.
This probe calibrates hidden-state joint identity; it never rescues PER.

Passing both tiers on a cell ⇒ that cell's joint probe is CALIBRATED for
real+RT tiers on FLEURS ta_in (sentence-disjoint ceiling stated). Failing
RT ⇒ cell stays marking-level; training reads on generated audio for that
cell remain INCONCLUSIVE (CURRICULUM §1.4 G-measurer).

## 3. Exact worker commands (cpu.sh route, 0 GPU-h)

Coordinator stages first (hash-pinned, symmetric on both workers per
AGENTS rule 11; `$STAGE` = `~/fable-upb-staging` per `docs/dgx.md`):

```
sha256sum ta_donor_prep.py ta_probe_extract.py ta_probe_multiclass.py \
          ta_probe_codec.py rt_audio_capture.py   # record vs local tested hashes
```

Stage `ta_donor_prep.py` + the three probe scripts (generalised from the
ka files; `ta_probe_extract.py`/`ta_probe_multiclass.py`/`ta_probe_codec.py`
do NOT exist yet — building them is this plan's CPU work item W1, §4) under
`$STAGE/ta_prep/`. Then, with `<TA_DIR>` = coordinator-verified FLEURS ta_in
cache dir (TSVs + `audio/<split>/*.wav`; presence check = blocker B3):

```
# 1) donor prep (CPU, seconds-minutes)
$STAGE/cpu.sh $STAGE/ta_prep/ta_donor_prep.py <TA_DIR> $STAGE/ta_prep/out_v1
#    -> ta_donor.jsonl, ta_dev.jsonl, ta_donor.receipt.json (sha256-pinned)

# 2) token extraction, real tier (CPU via cpu.sh; cuda-if-available inside
#    the script is allowed but the launch route stays cpu.sh so the run
#    reports 0 GPU-h; a GPU queue entry is the coordinator's alternative)
$STAGE/cpu.sh $STAGE/ta_prep/ta_probe_extract.py <TA_DIR> \
    $STAGE/ta_prep/out_v1/ta_donor.receipt.json \
    $STAGE/ta_prep/out_v1/hull_manifest.jsonl \
    $STAGE/ta_prep/out_v1/ta_tokens_real.jsonl

# 3) multiclass calibration, real tier (numpy only)
$STAGE/cpu.sh $STAGE/ta_prep/ta_probe_multiclass.py \
    $STAGE/ta_prep/out_v1/ta_tokens_real.jsonl \
    $STAGE/ta_prep/out_v1/probe_multiclass_v1.json

# 4) codec round-trip capture (Mimi encode->decode on worker, ka pattern)
$STAGE/cpu.sh $STAGE/ta_prep/rt_audio_capture.py <TA_DIR> \
    $STAGE/ta_prep/out_v1/ta_tokens_real.jsonl \
    $STAGE/ta_prep/out_v1/rt_audio/ $STAGE/ta_prep/out_v1/ta_tokens_rt.jsonl

# 5) codec-tier validation (frozen real thresholds)
$STAGE/cpu.sh $STAGE/ta_prep/ta_probe_codec.py \
    $STAGE/ta_prep/out_v1/ta_tokens_real.jsonl \
    $STAGE/ta_prep/out_v1/ta_tokens_rt.jsonl \
    $STAGE/ta_prep/out_v1/probe_codec_v1.json
```

Token JSONL schema = ka extractor's (`source, cls, tok, place, ctx, prev,
next, frame0/1`, acoustic features, `h8/h12/h16/h20`, filename/speaker/
gender/split) with ta classes {RET, TWIN, HULLPLAIN} and `prov` flag added.
Read the JSON receipts, not exit codes (AGENTS rule: exit 0 is not a pass).

## 4. Blockers (fail-closed; coordinator-owned checks on worker)

- **B1 licence/source (ta3).** Historical pool `run/ta3` (39 spk, 5.8 h,
  speaker-carrying — the only pool that could give true speaker-disjoint
  cells) has null source/licence in `docs/datasets/REGISTRY.md`
  (SELECTION §3.2 "TODO-COORDINATOR receipt"). Until receipted: FLEURS
  route only, sentence-disjoint ceiling. IndicVoices ta (CC BY gated-auto,
  rev c96f9088…, 422,963 ex spontaneous-majority; _R rev 5f4495c9… 39,292
  read) is the recorded alternative if FLEURS census is too thin — gated
  terms must be pinned at acquisition (REGISTRY gaps field).
- **B2 route (ɖ + PROVISIONAL mappings).** Letter route emits ʈ only; ɖ|d
  cell needs the ta3 G2P voicing rule (worker-side, not in local records)
  receipted by the coordinator — not invented here. Same receipt must
  settle or explicitly accept: ச [s]~[ts], ந/ன and ர/ற collisions, வ
  ʋ~v, ai/au diphthong rows (currently excluded), geminate tt vs tː
  notation (ART §2.2). Until then pool is `CANDIDATE_RULE_EXECUTION_CLEAN`
  at best, never MIT-verified (AGENTS IPA contract).
- **B3 data presence (worker).** REGISTRY `local_locations: none recorded`
  for FLEURS. Coordinator must verify on the assigned worker: FLEURS ta_in
  TSVs+audio in cache, pinned recogniser snapshot 2c73378… (+vocab hash),
  Mimi for RT capture, `cpu.sh` interpreter, ≥100 GB free disk (`docs/dgx.md`).
  None of this was checkable from this Mac (zero SSH by task design).
- **B4 measurer precedent.** ɳ|n REJECTED and ʈ|t pooled REJECTED on ta
  real speech: expect nasal cell to fail and stop cell to pass only
  medially. Gates in §2 are per-context for exactly this reason; a pooled
  pass must not be quoted.

## 5. GPU-h estimate for a first ta screen (ONLY if §2 calibration passes)

Estimate class, not measured (CURRICULUM §1.5 T5 rule). Precedent:
in-hull access ~100 steps (DE PER@100, contrast@500); ka screen charged
~1.3 h train + 0.3 h gen for doses to 1000 (SELECTION §3.1, D3a-calibrated).
Retroflex bases are in-hull via hi labels (ATLAS §5: ʈ 1758 ɖ 697 ɳ 559 ʂ
354 unique in Mixed23), so a first screen mirrors the ka dose pattern:

- one 500-step donor run, saves at 100/250/500, + matched FS0-analog
  control at matched steps/pool/seed/parent (CURRICULUM §2.2.6);
- generation + joint-probe readout on the ta panel per save.

Charged estimate: **≈2–4 GPU-h total for the screen incl. control**
(~1.3 h train per arm + ~0.9 h generation/readout across three saves,
both arms). Realised metered time will be lower (ka realised loop
~0.25 GPU-h at matched doses); quote the charged band until
`acquisition_cost` records this series. Replay minima (§2.2.5 of
CURRICULUM) precondition applies before queueing; 380 GPU-h ceiling
unchanged. If calibration (§2) does not pass, GPU-h = 0 and training
stays blocked-on-measurer.

## 6. Local verification of the companion script

`python3 -m py_compile ta_donor_prep.py` → SYNTAX_OK. Synthetic smoke on a
tiny fake FLEURS dir (stdlib-`wave` wavs, 5 rows incl. diphthong-excluded
and geminate cases) in `/tmp/ta_smoke.fG5Pn3`: donor {'kept': 2,
'provisional_rows': 2, 'unmapped_excluded': 1} census {ʈ:1, r:1, l:1};
dev census {t:1, ɻ:1, ɳ:1}; வணக்கம் → `ʋ a ɳ a kː a m` (geminate kː after
fix); receipt keys match ka schema + `transliteration`/`limitations`.
Smoke proves wiring only — no real Tamil audio was touched.

## NOT verified

- FLEURS ta_in presence, layout, or census on either worker (zero SSH);
  per-config ta_in hours/speakers (REGISTRY: not stated; ~2,100–3,400
  train examples per config is the recorded band).
- ta3 pool source/licence, its G2P voicing rule, and speaker metadata
  quality (registry null; coordinator receipt owed, B1/B2).
- Any probe number on real speech: §2 gates are ka-precedent targets, not
  ta measurements. Tamil L12 precedent cells (matrix §1) are quoted from
  records, not re-derived here.
- Recogniser snapshot hash / Mimi availability on workers (B3 checks).
- Whether letter-route ʈ spans localise cleanly under collapsed IDs
  (extraction run W1 will show; unmapped-span rate is a §3.2 output).
- GPU-h figure in §5 (labelled estimate by precedent, not metered).

*Paths: `reviews/20261226_night/ta_prep/ta_donor_prep.py`,
`reviews/20261226_night/ta_prep/TA_JOINT_PROBE_PLAN.md`.*
