# UPB — Pilot: phonetic-coverage vs conventional donor selection (design, 2026-12-04)

Status: **design and preparation only.** No training, no queue entries, no download. Every GPU line below is an
estimate built from measured costs. The atlas and the set-cover are in `DONOR_ATLAS.md`; machine files are on worker B
in `regression/donor_atlas/` (`DA/`). Path prefixes `EA/` / `EB/` = `regression/night/` on worker A / B.

## 0. Summary

- **Question.** At the same language count, unique hours, training exposure, initialisation and compute, does choosing
  donors for acoustic / articulatory coverage (with redundancy: each feature in ≥ 2 independent languages) give a
  backbone with a broader inventory of *reusable* capabilities than a conventional choice (by population / hours)?
- **Main constraint (MEASURED, `DONOR_ATLAS.md` §6–7).** Validated instruments exist only for retroflex (Tamil probes),
  pharyngeal / emphatic / uvular (Kabyle probes), and content in 6 calibrated languages. The coverage and the
  conventional selections both reach the pharyngeals through Arabic and the retroflexes through an Indo-Aryan
  language. They differ mainly on **implosives, labial-velars, ejectives (coverage) vs aspiration and tone
  (conventional)**, which are the classes with **no instrument today**.
  - A full matched comparison run now would therefore read mostly equivalence on what can be measured.
  - The pilot is split in two:
    - **Stage A = U7, the redundancy instance.** Runnable with data already on the workers, after U6 (Arabic
      calibration of the Kabyle probes). It decides *why* single-donor capabilities stay voice-bound: missing
      cross-language redundancy, or missing speaker diversity.
    - **Stage B = the matched coverage-vs-conventional comparison.** Pre-registered here, gated on (i) an instrument
      tranche on real speech already on the workers (CPU) and (ii) the owner's GO on downloads (sd, ig, cmn, bn).
- **Budget (ESTIMATE from measured costs).**
  - Stage A: about 6 GPU-h for seed 1, about 11 GPU-h with seed 2.
  - Stage B: about 16–20 GPU-h with two seeds.
  - The instrument tranche: CPU only.

## 1. Estimands and hypotheses

| id | estimand (paired on the same items) | read on |
|---|---|---|
| E1 reuse | host-language d (hit on the edited word − false alarm on the plain twin) of a donor-taught capability, arm vs arm, host voice | H1 panel, hosts cs de en es fr it (calibrated recogniser for content; calibrated probes for the contrast) |
| E2 voice gating | difference-in-differences (donor voice − host voice), arm vs floor | the same panel with the H1KV design |
| E3 onboarding cost | steps for a **held-out** language to reach in-language hit ≥ .8 with false alarm ≤ .15 on held-out speakers, plus the hit at a fixed 500 steps | Tamil (ɻ\|r, ʈ\|t, ɖ\|d) and Kabyle (q\|k, zˤ\|z, ðˤ\|ð, ħ\|χ) probes |
| E4 composition | the held-out feature member reached through the feature column after encoder realignment without its rows (Q5 design), ≥ .5 × ceiling and shuffled control ≈ floor | Kabyle sˤ\|s (medial validated) or Tamil ɭ\|l (pooled / final validated) |
| E5 breadth in hosts (Stage B only) | realisation d of a capability in a Mixed23 language that carries its labels (sn ɓ\|b ɗ\|d, ha kʼ\|k ɓ\|b, am tʼ\|t kʼ\|k, yo k͡p\|k, xh / zu pʰ\|p tʰ\|t), arm vs replay-only control | new probes from the instrument tranche, validated on real speech first |
| P preservation | frozen preserve gate (content, empties, EOS, speaker) + 5c original-language contrasts where an instrument exists (Tamil-style probes on hi retroflex after a retroflex donor; fr ʁ) | the frozen gate (`EB/../adapt_gate.py`, unchanged) |

Hypotheses (from `UNIVERSAL_BACKBONE_ROADMAP.md`, INFERRED):
- H-red: a capability attested in ≥ 2 independent languages is reusable in hosts; a single-donor one is voice-bound.
- H-spk: speaker diversity alone (one language, many speakers) is enough.
- H-cov: at fixed language count, coverage-selected donors lower E3 and raise E5 more than conventional donors,
  without worse P.

## 2. Stage A — U7 redundancy experiment (first focused instance)

### 2.1 Arms

All arms share: initialisation Mixed23 hf_v3 (sha 08d0698a…), LoRA r16 on all layers plus table, 4000 steps,
batch 8, target share .5, the same replay manifest, and the same seed per seed set.

| arm | target data (unique audio) | training speakers | what it isolates |
|---|---|---|---|
| A1 `kab-40` | Kabyle 3.0 h | 40 (the 40 speakers with most audio: 3.57 h available) | single language, few speakers (reference) |
| A2 `kab+ar-40` | Kabyle 1.5 h (20 speakers) + Arabic 1.5 h (20 speakers) | 40 | **cross-language redundancy** at equal speakers and hours |
| A3 `kab-120` | Kabyle 3.0 h | 120 (127 Kabyle speakers have ≥ 2 min) | **speaker diversity** at equal language and hours |
| A4 `kab+ar-120` (optional, 2×2 completion) | Kabyle 1.5 h (60) + Arabic 1.5 h (60) | 120 | interaction; needs ≥ 60 Arabic training speakers with emphatic-marked transcripts |
| R replay-only | none | — | replay's own damage. Reuse the existing corrected `K1-kab1b-replay_only` 4000 checkpoint **if** the replay manifest is identical; otherwise retrain |
| F floor | Mixed23 + released UPB-23 / own table | — | H1 floor |

Why 3 h and not 6 h: the Kabyle data on the workers (CV kab, 10.0 h, 144 speakers, median 4.5 min per speaker,
MEASURED) cannot give 6 h from 40 speakers. A 6 h version (40 vs 200 speakers) needs more CV kab audio. The TSV
metadata is on worker B (71,985 train rows not in the downloaded shards). That download is an owner decision.

Matching (enforced by the manifest builder before any training; the dry run fails otherwise):
- **Marked tokens per feature equal across arms within ±5 %**, by subsampling rows. Features: q, ħ, ʕ, sˤ, tˤ, zˤ,
  ðˤ, with plain twins h, k, s, t, z, ð. Only symbols shared by the two languages' transcriptions count for A2 / A4
  (ðˤ is Kabyle ḍ and Arabic ظ; Arabic ض = dˤ is reported, never pooled with ðˤ).
- **Unique hours equal**, per-speaker seconds capped at the same share, and the same utterance-length distribution
  (2–20 s, matched quantiles).
- The same STIT scan thresholds for all arms, with the distributions reported per arm:
  - active level;
  - speech share;
  - trailing silence (the Kabyle raw scan has .198 long trail and must be filtered the same way in every arm).
- Prompts: independent same-speaker recordings only (`stit training-contract`: no prompt / target overlap).

Arabic requirements, handed to the Arabic corpus work in progress (`overnight/arabic_donor.md`, not duplicated here):
- a transcription that marks q, ħ, ʕ and the emphatics;
- the dialect stated (MSA vs Egyptian matters for q);
- ≥ 20 training speakers (A2), or ≥ 60 (A4), with speaker ids. CV17 ar on worker B has 32.3 h but only 23 speakers,
  and FLEURS ar_eg has no reliable speaker ids;
- ≥ 10 held-out speakers for U6 / in-language evaluation;
- `stit inventory` against the PHOIBLE-format Arabic inventories;
- `stit scan`.

### 2.2 Read-outs and pre-registered decision rules (Stage A)

The primary read-out is E1 on the H1 panel extended to **≥ 150 text units (~175 pairs)**:
- q|k in all six hosts, zˤ|z in de fr it (the only usable host cells);
- host voice;
- the arm's own table path, which H1KV showed equals the realigned encoder (kab+table vs kab+realign DID −.094 [−.21, .02]);
- probe cells used only if U6 shows the Kabyle probes reach hit ≥ .8 / FA ≤ .15 on **Arabic** real speech and on
  non-Kabyle voices. Otherwise every host-voice cell is UNSUPPORTED and Stage A stops at the in-language read-outs.

Notation: Δ(X − Y) = paired difference in host d between arms X and Y on the same pairs, with the unit bootstrap of
`h1kv_summary.py`.
- ≫ means Δ ≥ .15 with 95 % lower bound > 0.
- ≈ means the 95 % CI lies inside [−.10, +.10].
- Anything else is INCONCLUSIVE, and the owner rule applies: add independent items before more training.

| outcome | reading |
|---|---|
| A2 ≫ A1 and A3 ≈ A1 | **variety with redundancy** (H-red): cross-language attestation, not speaker count, unbinds the capability → Stage B is worth paying for |
| A3 ≫ A1 and A2 ≈ A3 | **speaker diversity suffices** (H-spk): prioritise many-speaker corpora over new languages |
| A2 ≫ A1 and A3 ≫ A1 | both help; A4 (if run) tells additivity |
| all ≈ A1 | data composition does not unbind it → **explicit mechanism needed** (U8: cross-speaker margin / prompt dropout) before any donor campaign |

Secondary read-outs:
- E2 (DID vs floor) per arm;
- in-language Kabyle hit / FA per validated cell (held-out speakers, K1 evaluation protocol, ≥ 100 marked tokens per
  cell; the current zˤ|z cell has 24 → extend from `kab_eval.jsonl`, 151 zˤ tokens);
- in-language Arabic hit / FA after U6;
- twins (KC lesson: ħ|h FA must be reported);
- P (preserve gate) per arm.

A2 is not allowed to "win" if its preservation fails where A1's passes.

### 2.3 Power (MEASURED basis: `DA/power_reuse.json`, from the 96 H1KV-x pairs / 83 units)

Method: resample units with the same bootstrap as the H1KV readout and take the SE at m units. Power for a true
difference of .15 at two-sided α .05:

| statistic (proxy for the arm comparison) | observed | SE at 83 units | units for power .80 | units for .90 |
|---|---|---|---|---|
| host-voice d, two different systems (realign − floor) | .115 | .038 | 60 | 60 |
| host-voice d, realign − table | .010 | .040 | 60 | 83 |
| donor-voice d, realign − released encoder (d in the .3–.5 range, the variance expected when an arm works) | .344 | .057 | 100 | 150 |
| DID (voice effect, candidate − floor) | .313 | .064 | 120 | 200 |

1.157 pairs per unit. **Plan: ≥ 150 units (~175 pairs) per arm comparison.**
- Power for E1: ≥ .90 when d is in the working range.
- Power for E2: ≈ .90.

Two caveats:
- The bootstrap is over text units with voices assigned per pair. Report a voice-cluster bootstrap as a
  sensitivity, and use ≥ 12 distinct host voices.
- The SE ignores **training-seed variance**, which is unmeasured. Rule: a ≫ needs the same direction in both seeds
  when seed 2 runs. Seed 2 is mandatory when seed 1 shows ≫ or an INCONCLUSIVE whose CI includes .15.

In-language cells: for a .15 paired difference in hit rate with ~30 % discordant tokens (McNemar), about **100 marked
tokens per cell** are needed on held-out speakers (computed: (1.96·√.30 + .84·√(.30 − .0225))² / .15² ≈ 102).

Items to build (CPU, before any GPU):
- about 80 more calibrated host pairs beyond the 96 of H1KV-x (q|k in 6 hosts; zˤ|z in de fr it);
- Kabyle eval cells extended to ≥ 100 marked tokens.

### 2.4 GPU budget, Stage A (ESTIMATE from measured costs)

Measured unit costs (`EB/acquisition_costs.txt`, `NEXT.md` B5b, `EA/H1_reuse.txt`):
- Kabyle adapter 4000 steps: 1,746 s loop / 2,018 s wall;
- replay-only 4000: 2,108 s wall;
- realignment 800 steps: ~16 min;
- in-language evaluation: 3,800 records in ≈ 2,900 s (0.76 s / record);
- H1 generation: 3,100 records in 3,818 s (1.23 s / record).

| item | seed 1 | seed 2 |
|---|---|---|
| train A1 A2 A3 (3 × ~2,050 s; R reused if the replay manifest matches, else +2,100 s) | 1.7 h | 1.7 h |
| in-language Kabyle eval (3 arms × ~950 records) | 0.6 h | 0.6 h |
| in-language Arabic eval after U6 (3 arms + base) | 0.8 h | 0.6 h |
| H1 panel: 175 pairs × 2 texts × 2 voices × 5 systems = 3,500 records | 1.2 h | 0.9 h (arms only) |
| preserve gate (frozen; per-arm time NOT MEASURED here, assumed 30 min) | 1.5 h | 1.5 h |
| encoder realignment (only for the arm read through the encoder, optional) | 0.3 h | — |
| **total** | **≈ 6 h** | **≈ 5 h** |

A4 adds ≈ 1.5 h per seed. U6 (prerequisite) is CPU plus the probe forward on real Arabic speech (minutes).

## 3. Stage B — matched coverage vs conventional (pre-registered; gated)

### 3.1 Arms (from the set-cover with Tamil and Kabyle reserved as held-out onboarding languages; `DA/donor_atlas.json` → `setcover.pilot_reserved_ta_kab`)

| K | coverage-optimised (score) | conventional, population rank (score) | shared | data on the workers |
|---|---|---|---|---|
| 3 | **ar, sd, ig** (22.0) | **cmn, ar, bn** (16.0) | ar | ar only; sd, ig, cmn, bn need a download (owner decision) |
| 4 | ar, sd, ig, ka (24.0) | cmn, ar, bn, ur (18.5) | ar | as above + ka, ur |

What each slot adds (testable contrasts reaching ≥ 2 independent languages):
- Coverage arm:
  - sd: retroflex series, breathy stops, implosives ʄ / ɠ;
  - ig: labial-velars, labialised, nasal vowel;
  - ka: ejectives.
- Conventional arm:
  - cmn: ʂ only (tone and aspiration have no instrument);
  - bn: retroflex + breathy;
  - ur: nothing independent of hi.

The rule is fixed before seeing any result. The conventional rule is applied blindly, including its overlap with
the coverage arm (Arabic): the estimand is the effect of the *selection rule as practised*. It is not a straw man,
and it is not tuned to differ.

K = 3 is primary (cost); K = 4 is the replication if K = 3 is positive.

### 3.2 Held-out capabilities and predictions (pre-registered)

| read-out | coverage prediction | conventional prediction | role |
|---|---|---|---|
| E3 Tamil onboarding (ɻ, ʈ, ɖ) | both arms have a retroflex donor (sd / bn) → **≈** | ≈ | tests arm-general effects; a coverage win here would be unexpected |
| E3 Kabyle onboarding (q, zˤ, ðˤ, ħ\|χ) | both have Arabic → **≈** (negative control for non-specific effects) | ≈ | control |
| E5 implosives in sn / ha hosts | **coverage ≫ replay control** (sd, ig) | ≈ control | discriminating |
| E5 labial-velar k͡p in yo | **coverage ≫** (ig) | ≈ | discriminating |
| E5 ejectives in am / ha (K = 4 only) | **coverage ≫** (ka) | ≈ | discriminating |
| E5 aspiration in xh / zu (and relabelled hi) | ≈ or small | **conventional ≫** (cmn, bn) | discriminating, in favour of the other arm |
| E1 reuse of pharyngeals / q (H1 panel) | equal (shared ar) | equal | control |
| E4 composition (Q5 on each arm) | equal expected | equal | control for interface changes |
| P preservation | coverage adds more novel phones → possibly more interference | — | trade-off, reported |

Primary endpoint (pre-registered): count the discriminating E5 cells where an arm beats the replay-only control by
≥ .15 with lower CI > 0, with preservation PASS. **H-cov is supported** if all of these hold:
- the coverage arm wins ≥ 2 more such cells than the conventional arm, in both seeds;
- the E3 / E1 controls are ≈;
- preservation is not worse (preserve-gate deltas within the frozen tolerance).

H-cov is rejected if the coverage arm wins ≤ the conventional arm.

Everything else is INCONCLUSIVE, which triggers more items, not more training. A coverage win that appears only in
classes with no validated instrument counts for nothing.

### 3.3 Gates before Stage B can be queued

1. **Instrument tranche (CPU).** L12 probes (`kab_probe.py` recipe; STIT `contrast-validate` registry format) on
   real speech already on the workers:
   - ɓ|b, ɗ|d (sn, ha);
   - kʼ|k, tʼ|t (am, ha);
   - k͡p|k (yo);
   - pʰ|p, tʰ|t (xh, zu);
   - each validated on held-out speakers with unseen-word and permutation tests.
   - Hindi breathy and the Korean laryngeal series must be relabelled first (`DONOR_ATLAS.md` §3).
   - A class whose probe is rejected leaves Stage B: its cells are dropped from the endpoint **for both arms**,
     before training.
2. **Downloads (owner decision)**:
   - corpus, licence and speaker ids for sd, ig, cmn, bn (and ka, ur for K = 4);
   - ≥ 3 h unique per donor, ≥ 40 identified training speakers and ≥ 10 held-out speakers per donor;
   - FLEURS alone fails the speaker-id requirement, so prefer CV where it has the hours (NOT VERIFIED per language).
3. **G2P / tokenizer**:
   - per donor, `stit inventory` agreement with the documented inventory;
   - broad agreement ≥ .85 on a WikiPron-style check;
   - every target symbol has a dedicated table row (no byte fallback; Tamil ɻ / ɭ precedent).
   - The coverage arm needs more new rows (ʄ, ɠ, k͡p, ɡ͡b, ejectives). Both arms train their table, and the new-row
     count is reported.
4. **Trainer**: `train_r1.py` takes one plan. A multi-donor arm needs one merged plan (target pool = union of the
   arm's languages). `plan_acquisition.py` accepts a `languages` list, but whether a multi-language, multi-feature
   pool is supported is NOT VERIFIED. A CPU dry run must pass before any queue entry. The minimal change, if
   needed, is a plan merge in the manifest builder, not a new trainer.

### 3.4 Budget, Stage B (ESTIMATE)

| item | per arm-seed | total (2 arms × 2 seeds + shared replay control) |
|---|---|---|
| joint adapter, K = 3 donors, 6000 steps (1.5 × the Kabyle 4000-step cost) | ~0.85 h | 3.4 h + 0.6 h control |
| E3 onboarding from the merged backbone: Tamil 1500 steps (712 s) + Kabyle 4000 (1,746 s), checkpoints 500 / 1500 / 4000, one seed per arm + the existing Mixed23 curves as reference | ~0.7 h train + ~1.6 h eval | 4.6 h (seed 1 only) |
| E5 host cells (~8 cells × ~120 items × 2 per item × 4 systems) | — | ~2.2 h |
| E1 panel (shared Arabic family control, 150 units) | — | ~1.2 h |
| E4 Q5 realignment + eval per arm | 0.75 h | 1.5 h |
| preserve gates | 0.5 h | 2.5 h |
| **total** | | **≈ 16 h** (≈ 20 h with the K = 4 replication arms) |

## 4. Recipe choice: LoRA r16 + table, not a low-LR full continuation (for the pilot)

Use `fable-experiments/r1_acquisition/train_r1.py` unchanged, with these settings:
- rank 16 on all layers, alpha 32;
- lr 1e-4 (LoRA) / 2e-4 (table), warm-up 200;
- target share .5, cfg dropout .2, w_eos .1;
- max 20 s, prompt 5 s.

Reasons:
- It is the only recipe with **measured** acquisition (Tamil, Kabyle), cost and preservation at this scale
  (GK1 / G9 PASS on content, with 5c NOT_MEASURED).
- Capacity is identical across arms.
- The adapter merges into a backbone (`ta2_merged` precedent), so E3 / E4 start from a real "new backbone".

A low-LR full continuation is the **consolidation stage** of the roadmap, but its drift, cost and preservation are
unmeasured here. Its capacity is unbounded, so equal capacity would be harder to argue. Run it only as a replication
of a positive Stage A / B result (same data, same steps, lr chosen from a 2-point sweep read on the preserve
gate). Never as the first test.

## 5. Replay

- The **same replay manifest** for every arm: identical rows, order and seed. The corrected rows only (prompt
  contract fixed), stratified by language and speaker with capped repeats.
- Replay is therefore constant across arms, and the arm contrast cannot come from replay.
- Replay-only is **not a harmless control** (corrected Kabyle replay-only at 4000 steps fails content +.068 and
  empties +.132). The replay-only arm is the comparator for every "≫ control" rule, never Mixed23 alone.
- Once a feature has two donors (A2, Stage B), add rows of the *other* donor of the same feature to replay for any
  later cumulative step. Not used inside the pilot, to keep arms clean.

## 6. Confounds and how each is controlled

| confound | how it could fake a coverage effect | control |
|---|---|---|
| speaker count | more speakers → less voice binding, independent of languages | equal identified training speakers per arm (Stage A: 40 / 40 / 120 by design; Stage B: 40 per donor); speakers per clean hour reported |
| data quality / domain | cleaner corpora learn faster | identical STIT `scan` thresholds; per-arm distributions of level, speech share, trailing silence and length reported; same corpus family where possible (CV vs CV) |
| hours and repetition | more unique audio | equal unique hours per donor; no donor repeated more than the others (weighted / unique ratio reported) |
| marked-token exposure | more target tokens | per-feature marked tokens matched ±5 % (Stage A); per-arm target share and steps fixed (Stage B) |
| tokenizer coverage | a byte-fallback symbol cannot be learned | dedicated table rows for every target symbol in both arms; new-row count reported |
| G2P quality | label errors look like capability gaps (Korean q, Hindi breathy) | `stit inventory` per donor; broad agreement ≥ .85; no arm uses a donor with an INVESTIGATE finding on a target symbol |
| evaluator availability | the coverage rule prefers instrumented classes, so its gains are more *visible* | endpoints fixed in advance and measured identically for both arms; classes whose probe fails are dropped for both arms before training; the arm-favouring cells for the conventional arm (aspiration) are in the endpoint |
| host-voice probe bias | the Kabyle voice moves the floor's hits and false alarms (H1KV) | U6 gate; floor and replay-control cells in every comparison; DID, not raw hits |
| language relatedness to held-out targets | an arm with a related donor onboards faster | declared per read-out in §3.2 (Tamil and Kabyle onboarding are controls, not discriminators) |
| seed | one lucky run | two training seeds; decisions need the same direction in both |
| prompt contract | window-of-target prompts inflate everything | independent same-speaker prompts, `stit training-contract` PASS |

## 7. Preparation list (CPU, can start now; nothing queued)

1. U6: Kabyle probes on Arabic real speech (needs the Arabic manifest from the other agent).
2. U4: Tamil probes on Hindi real speech (Mixed23 hi rows).
3. Stage A manifests and their matching audit:
   - speaker subsets: top-40 Kabyle, 120-speaker Kabyle, 20 + 20 Kabyle / Arabic;
   - per-feature token matching;
   - STIT `scan`, `training-contract`, `atlas`, `inventory` per arm.
4. Merged-plan dry run of `train_r1.py` for the two-language arm.
5. H1 panel extension to ≥ 150 units, and Kabyle eval cells to ≥ 100 marked tokens.
6. Instrument tranche for Stage B (§3.3.1) and the relabelling items (Hindi breathy, Korean laryngeal, Amharic
   labialisation).

Each new defect or evaluator weakness found on the way becomes a STIT case:
- the old-extractor collapse is already covered by `case:segmenter-drops-modifier`;
- the Korean label fallback is a candidate case.
