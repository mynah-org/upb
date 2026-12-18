# Georgian (ka) vs Arabic (ar) as fourth cumulative acquisition — feasibility prep, 2026-12-18 (CPU-only subagent report)

**Question.** Assess `ka` and `ar` as candidate **fourth** cumulative acquisitions — usable
*only if* the `SEQSTEP3TRIM2` readout passes its caps gates (`docs/SUPERVISED_TRACK.md` §55).
This is prep/feasibility only: no training, no queueing, no GPU, no worker writes
(`/tmp` scratch only), nothing edited outside this directory, nothing committed.

**Method and evidence classes.** **MEASURED** = read this session from a repo file or a worker
receipt/cache via read-only `ssh` (Python only via `$STAGE/cpu.sh` = `~/fable-upb-staging/cpu.sh`
on dgx). **DOCUMENTED** = cited repo record, named per claim. **HYPOTHESIS** = my estimate,
labelled. **NOT VERIFIED** = listed in §7. Licence claims carry their source; nothing was
downloaded (one bounded egress HEAD test, §1.4).

**Precondition status (MEASURED today, dgx).** `SEQSTEP3TRIM2-S11` training has run
(`train/results.json` present) and DE/ES/PT/PV500-EMA generation dirs exist, but **no
`recognition.json` exists under `SEQSTEP3TRIM2-S11PV500-EMA/`** at check time — the caps verdict
is **pending, not passed**. The untrimmed-PT-donor predecessor `SEQSTEP3TRIM` failed caps
(valid-only 6 vs ≤3 gate; DOCUMENTED §54 readout). Everything below stays conditional: if
TRIM2 caps fail, **neither** ka nor ar should be queued as a fourth step (a fourth step on a
caps-failing parent would compound the defect; fix caps first).

**Corrections to the 20261217 next-language ranking's premises (verified this session; they
change the ka/ar order for a *fourth cumulative* step):**

1. **An Arabic donor already exists on dgx** (`~/disk/ft-audio/ar_donor_20261204/`, 15 GB,
   MEASURED): CV17-ar manifests with speaker-disjoint held-out speakers, a project-authored
   rule G2P (v1 + independently-reviewed v2, §2.2), and a pre-registered probe-transfer study
   (U6, §4.2). The nextlang report searched the HF cache and `exp/s1/` only and marked ar
   "not downloaded" — true for FLEURS, false for the CV17-ar donor tree.
2. **FLEURS has no speaker ids** (gender only; DOCUMENTED `PUBLIC_DATASET_CANDIDATES` §1,
   re-confirmed from the worker cache README, §1.1). A `build_dose`-style ka donor (which
   requires a same-speaker prompt mate per row) **cannot be built from FLEURS ka_ge alone**.
   The nextlang "clean CC-BY route" for ka omits this blocker.
3. **Halabi Arabic licence is conflicting** (site CC-BY-4.0 vs ELRA "CC-BY or VAR" vs Oxford
   Text Archive CC-BY-NC-SA 3.0; DOCUMENTED `overnight/arabic_donor.md` §1) — the candidates
   report's clean "(V) CC-BY" tag is not safe to rely on. Halabi is excluded below pending an
   owner licence decision.

---

## 1. Data availability

### 1.1 FLEURS (both workers, MEASURED today)

| item | dgx | dgx2 |
|---|---|---|
| HF cache `datasets--google--fleurs` | 19 MB; configs `cs_cz en_us et_ee hi_in it_it ko_kr nl_pl pl_pl ru_ru tr_tr` (+ snapshot `70bb2e84…`) | 32 KB; `sw_ke` only |
| `ka_ge` / `ar_eg` audio in cache | **absent** | **absent** |
| `frankenstein-lab/phon/fleurs_cache/` | 20 configs (am/cs/de/en/es/et/fr/ha/hi/it/ko/lg/nl/pl/pt/ru/sw/tr/yo/zu), 9.1 MB metadata-tier; **no ka_ge/ar_eg** | identical 20-config list |
| `frankenstein-lab/phon/fleurs_text/` TSVs | `ka_ge.tsv` (1,491 lines) and `ar_eg.tsv` (2,104 lines) **present on dgx only** (text + wav filename + `num_samples` + gender; **no speaker id**) | not checked file-by-file; `fleurs_text/ka_ge.tsv` not found in bounded `find` |

- **Licence (MEASURED today from the worker cache):** snapshot README states
  `license: cc-by-4.0` / "All datasets are licensed under the Creative Commons license
  (CC-BY)". Primary-source verification 2026-12-15 (`PUBLIC_DATASET_CANDIDATES` §1:
  `cc-by-4.0`, sha `70bb2e84…`, gated: false) matches the on-worker snapshot hash. **FLEURS
  licence evidence quality: (R)+(V).**
- **Per-config hours/speakers for ka_ge/ar_eg: NOT VERIFIED** (no receipt on either worker;
  API example counts only, DOCUMENTED candidates report: ar_eg train 2,104 by API).
  `ka_ge.tsv` on dgx: 1,491 rows ≈ 5 h by `num_samples` (my back-of-envelope from the column;
  HYPOTHESIS, not a receipt).

### 1.2 Common Voice / MLS (MEASURED today)

- **CV17-ar donor tree exists on dgx** (`~/disk/ft-audio/ar_donor_20261204/`): DOCUMENTED
  inventory (`overnight/arabic_donor.md` §§2,4,6, measured 2026-12-04): CV17-ar train
  28,365 rows/32.3 h, validation 10,468/12.8 h, test 10,464/12.6 h, speaker-disjoint splits;
  built manifests `ar_train_full` (45,695 rows/53.5 h/657 spk), `ar_train_k1match`
  (8,421/10.0 h/657 spk, max speaker share 0.37 %), `ar_eval` (1,227/1.5 h/200 held-out spk),
  `ar_heldout_all` (2,900/3.5 h/200 spk). **Verified present today:** manifests dir lists all
  of the above (`wc -l` matches: 45,695 / 8,421 / 1,227 / 2,900); `find …/wav -name "*.wav"`
  = **49,297 files** on dgx. A `manifests_g2p_v2/` relabel also exists on dgx (§2.2).
- **dgx2 asymmetry (MEASURED):** `ar_donor_20261204/` on dgx2 is **718 MB with 2,035 wavs
  (~4 % of dgx)** and no `manifests_g2p_v2/`. Under the symmetric-deployment rule
  (`AGENTS.md` §11) this must be closed (copy ~15 GB, disk free 443 GB DOCUMENTED) before any
  two-seed ar arm is assigned to dgx2 — or the arm runs dgx-only with the asymmetry recorded.
- **CV ka: absent everywhere.** `fleurs_cache/cv/` holds only `rw`; the fsicoli CV17 HF
  snapshot on both workers holds only `rw` audio/transcript; `mynah-s2s` CV17 cache holds
  et/cs/ru/tr only (DOCUMENTED arabic_donor §2). No ka audio, manifest, or speaker ids exist
  on either worker for ka in any form found.
- **CV17-ar licence: UNVERIFIED at receipt level.** The donor was built from the `fixie-ai`
  mirror (rev `34f78a4`); arabic_donor §1 records CC0-1.0 as DOCUMENTED-ONLY ("the mirror
  card states no licence field"). CV22 (ka and ar) is available only via Mozilla Data
  Collective with terms unpinned (CONDITIONAL, candidates report §2). **Before any ar donor
  becomes authoritative, the CC0 pin must be re-established against Mozilla's original
  release terms and recorded in the dataset receipt** — the mirror provenance alone does not
  meet the reproducibility contract.
- **MLS: no ka/ar exists** (MLS languages are en/de/nl/fr/es/it/pt/pl; DOCUMENTED candidates
  report §5). Nothing to check further.
- **Phoneme-line v3a pool (MEASURED today via `$STAGE/cpu.sh` count over
  `frankenstein-lab/phon/v3_060/v3a/train_ipa.jsonl`, 135,960 rows):** parent-directory
  inventory includes `pt` (2,111), `am`, `ha`, `zu` — **zero `ka` and zero `ar` rows**.
  The PT/ES donor route (v3a IPA) therefore does not exist for either candidate.

### 1.3 Speaker-disjointness consequences

- **ka/FLEURS:** no speaker ids → (a) no same-speaker prompt mate → `build_dose` donor build
  impossible as-is; workarounds are a self-split prompt design (T3-frag precedent, §35 —
  prompt = earlier part of the same recording; confound declared) or CV-ka via Data
  Collective (terms unpinned). (b) Probe calibration cannot be speaker-disjoint *within*
  FLEURS train; only the card's train-vs-dev/test speaker separation can be used (weaker,
  unverifiable per-speaker).
- **ar/CV17:** speaker ids, speaker-disjoint splits, and prompt mates already built
  (MEASURED/DOCUMENTED above). No equivalent blocker.

### 1.4 Network egress from dgx (MEASURED today)

Single bounded test: `curl -sI -m 10 https://huggingface.co/google/fleurs` → **HTTP/2 401**
(the gated dataset *page* response). Egress works; HF is reachable from dgx. No dataset was
downloaded. (A 401 on the HTML page says nothing about parquet download permission for the
ungated `ka_ge` config — NOT VERIFIED beyond reachability.)

---

## 2. IPA frontend route

Binding frame (`AGENTS.md` IPA-frontend section; `docs/IPA_FRONTEND.md`): future authoritative
data uses the candidate MIT frontend with reviewed lineage; a declared historical eSpeak route
may be retained **only as an explicit compatibility control** in a matched intervention —
never a silent fallback, never an authoritative donor route. `NO_MIT_TABLE` is a diagnostic
state, not permission to substitute.

### 2.1 What exists (MEASURED today)

- **MIT tables: `sw`, `xh`, `yo` only.** dgx staging
  `~/upb-runtime/releases/g11-staging-20261215/frontend/` and the identical
  `audit/g11-main-20261215/frontend-src/` on **both** workers contain exactly
  `sw.csv (+rewrites), xh.csv, yo.csv (+pre)` + provenance/derivation JSON. No `ka.*`, no
  `ar.*`. (dgx2 lacks the `releases/g11-staging` copy — audit copy only; known asymmetry
  class, DOCUMENTED STATE.)
- **Cleanroom packs** (`~/source/personal/g2p-cleanroom/packs/`, dev machine): `ha, lg, rw,
  yo, zu` + tools. **No ka, no ar pack.**
- **Epitran maps** in `frankenstein-lab/phon/g2p_maps/epitran/` (dgx2): `hau-Latn, kin-Latn,
  lug-Latn, swa-Latn, yor-Latn, zul-Latn`. **No kat/ara map.**
- **eSpeak:** dgx has legacy `/usr/bin/espeak` 1.48.15 (2015) with a `ka` voice
  (`asia/ka`); **no `ar` voice** in its `--voices` list for ar (Arabic absent — DOCUMENTED
  arabic_donor §3 likewise). **No `espeak-ng` binary on dgx** (checked), none on dgx2, none
  on the dev machine (DOCUMENTED nextlang §2.4). So even the compatibility-control route for
  ka would need an install + pin; for ar it does not exist at all on current binaries.

### 2.2 Arabic: a project-authored rule G2P already exists

`~/fable-upb-staging/regression/ar_donor/ar_g2p_v2.py` (dgx; **MEASURED header read today**):
deterministic MSA reading pronunciation, "VERSION 2 … independent G2P review" (header claim;
the review artifact itself was **not** re-read this session — NOT VERIFIED beyond the
header). Conventions deliberately match the Kabyle donor labels (ق q, ح ħ, ع ʕ, ص sˤ, ض dˤ,
ط tˤ, ظ ðˤ, خ χ, غ ʁ; shadda → ː). `manifests_g2p_v2/` on dgx contains a full relabel
(MEASURED today): `ar_train_full` 45,693 kept / 2 rejected, word agreement v1↔v2 0.781,
**target-phone counts (q/ħ/ʕ/sˤ/dˤ/tˤ/ðˤ) identical between v1 and v2** — the relabel changed
article/vowel handling, not consonant labels.

**Remaining ar G2P debt (DOCUMENTED arabic_donor §§3,7):** short vowels are *guessed* on
unvowelled text (`vowel_guess` flag): only 22.7 % of rows are fully vowels-written.
**MEASURED today:** `ar_eval.jsonl` = 62 written / 1,165 guessed rows. Donor options:
(a) restrict to vowels-written rows (train_full subset: 10,356 rows/13.2 h/159 spk,
DOCUMENTED — skewed to the 23 CV-train speakers), (b) accept guessed vowels with flags
(teaches wrong vowel labels — the floor in §3 is inflated by exactly this), (c) add a
permissively-licensed diacritiser (unevaluated). This is an **owner/design decision**, not a
silent default. Dialect caveat DOCUMENTED: labels encode MSA; Egyptian readers realise
ظ/ذ as z-like and ق less uvular (U6 §4.2) — FLEURS ar_eg as donor would need dialect-aware
labels; CV17-ar (mixed, mostly unlabelled dialect) is the safer donor.

### 2.3 Georgian: no route exists — new table required

Georgian spelling is shallow (33 letters; the voiced/voiceless/ejective series are written
with distinct letters: ბ/პ/ფ, დ/ტ/თ, გ/კ/ქ belt-and-braces — the three-way laryngeal
contrast is orthographically explicit, DOCUMENTED phonology; the *table itself* is not
verified). A cleanroom rule table in the sw/xh/yo mould is therefore **feasible but must be
authored**: grapheme map + rewrite rules + provenance receipt + two-build byte-identical
derivation + independent review. **Build-cost estimate (HYPOTHESIS, no measured precedent
duration found):** the shallow orthography makes the *table* small (one CSV + rules); the
cost driver is the validation/review cycle, not the mapping. I estimate **2–5 working days
of CPU/human time** for table + derivation + receipt, *plus* independent review — labelled
HYPOTHESIS with wide uncertainty; the sw/xh/yo authoring time is not recorded in any receipt
found. The downstream `build_dose`-style subsetting once IPA exists is cheap (the PT custom
build and ES dedup build were CPU-deterministic builds over existing IPA manifests,
DOCUMENTED §31/§39; wall-times not recorded — NOT VERIFIED, but the PTZS-style scoring
precedent in §3 bounds CPU work at minutes-to-hours, not days).

**Implication of the eSpeak-control-only rule for ka:** using legacy-espeak `ka` IPA as the
donor labels would make the ka arm **non-authoritative by construction** (compatibility
control ≠ donor). It is legitimate for exactly one purpose: a *diagnostic* recogniser-floor
screen (§3), where espeak reference errors only inflate the floor (fail-closed direction).
It cannot promote. There is no shortcut around authoring the ka table if ka is to be a real
fourth step.

---

## 3. Recogniser floor plan

### 3.1 Pinned recogniser inventory (MEASURED today)

Evaluator: `facebook/wav2vec2-xlsr-53-espeak-cv-ft`, snapshot `2c733782…`, identical on both
workers (`CTC_ROOT` in `experiments/nc1/preserve_score.sh:11`, both workers read today).
Scoring path: `score_recognition.py` (CPU, greedy CTC) via `preserve_score.sh` /
`$STAGE/cpu.sh`; reference and hypothesis both reduced by `upb_iface.ipa.phone_string`,
which **keeps only base characters** (source read today: diacritics/modifiers dropped,
`ː` kept).

Vocab (392 tokens, read in full today from dgx snapshot `vocab.json`):

| probe | in vocab? |
|---|---|
| `ħ` (137), `ʕ` (109), `q` (101), `χ` (182), `ʁ` (28), `ʔ` (80) | ✅ emittable |
| `dˤ` (205) | ✅ present (the only ˤ-compound token) |
| `ʼ`, `ˤ` alone, `sˤ`, `zˤ`, `tˤ`, `ðˤ`, `tʼ/kʼ/pʼ/tʃʼ/tsʼ`, `kʷ` | ❌ **absent** |
| ka base inventory (p t k b d ɡ q? f s z ʃ ʒ x ɣ h m n l r v, affricates ts tʃ dʒ) | ✅ all present as bases |

**Consequences (MEASURED inventory + MEASURED `phone_string` source):**

1. **ka ejectives are invisible to PER in both directions.** The recogniser cannot emit `ʼ`,
   and `phone_string` strips it from the reference. A PER floor for ka measures base-phone
   recovery only; an acquired ejective and a plain-stop miss score identically. `representable("ejective", …)`
   (STIT pin `phonetics.py:198`, DOCUMENTED) = **False** today. Contrast claims for ka
   *require* the §4.1 probe; PER can only gate "panel calibrated" at base level.
2. **ar pharyngealisation is likewise invisible to PER** (`sˤ/tˤ/ðˤ/zˤ` absent; `ˤ` stripped
   from references — the same defect DOCUMENTED for Kabyle in arabic_donor §3). But ar's
   *place* contrasts (`q ħ ʕ χ ʁ` vs `k h`) **are** emittable, so PER + posterior cells can
   see ar's uvular/pharyngeal *bases* even though ˤ-marking itself needs a probe.
3. The single `dˤ` token makes `dˤ` the lone ˤ-marked segment the recogniser can emit —
   an oddity to note, not a basis for a gate (no calibration exists for it).

### 3.2 Floor protocol and cost (both languages)

Protocol (DOCUMENTED §31/§39 precedent, unchanged): take 100 held-out real rows
(speaker-disjoint from any donor), reference = donor-route IPA, score with the pinned
recogniser on CPU (`score_recognition.py` via `$STAGE/cpu.sh`), floor = PER on real speech.
**Gates: floor ≤ 0.30 ⇒ panel quotable; > 0.30 ⇒ UNCALIBRATED, fail closed; > 0.40 ⇒
INVALID_EVALUATOR** (hard gate, Tamil precedent 0.479).

**Cost (MEASURED precedent):** PTZS preserve-score run on dgx — `recognition_input.json`
07:48:22 → `recognition.json` 07:51:11 (**2 min 49 s** wall for the 100-item panel scoring,
real + generated conditions). Floor-only (100 real rows) is strictly less work; estimate
**≤ 5 min CPU per language, 0 GPU-h** (HYPOTHESIS extrapolation from the measured timestamp
pair — the floor-only wall-time itself was not re-run this session).

**ka-specific:** floor needs reference IPA *before* the MIT table exists (chicken-and-egg).
Two admissible sequencings: (i) author the table first, then floor on table IPA
(authoritative); (ii) screen floor on legacy-espeak diagnostic IPA (dgx only; errors inflate
floor → conservative). (ii) is a legitimate *screen* only. Audio for either requires
downloading FLEURS `ka_ge` (egress MEASURED OK, §1.4; download size/permission NOT VERIFIED)
or CV-ka access.

**ar-specific:** reference IPA exists today (ar_g2p v2 on `ar_eval`), but **62/1,227 eval
rows are fully vowels-written (MEASURED today)** — a floor over all 1,227 rows mostly
measures vowel-guessing, not the recogniser. Admissible floor designs: (a) written-only
subset (62 rows — wide CI, must be reported as such), (b) consonant-skeleton PER (reference
and hypothesis reduced to consonants; a *declared* variant, not the standard floor — gates
must not silently reuse the 0.30 threshold on it), (c) diacritiser first (unevaluated).
Recommendation: (a)+(b) reported side by side, gate on (a) with CI; if (a) is too small,
subsample train rows' held-out speakers similarly. **No floor measurement exists for ka or ar
in any receipt found (MEASURED absence: ZS1 receipt lists 23 languages, neither ka nor ar —
nextlang §2.3, consistent with today's searches).**

---

## 4. Probe status

### 4.1 ka ejectives (tʼ kʼ pʼ tʃʼ tsʼ) — build from zero

**Status: NONE** (DOCUMENTED `TRAIT_MEASURER_INVENTORY` §1: ejective row = "no calibrated
cell"; STIT has only the label predicate `phonetics.py:48` and the `representable()` gate,
which fails per §3.1). Encoder support exists (`ʼ` → `ejective`, `phonetics_v2.py:39`,
DOCUMENTED) — the model can be *told* the contrast; nothing can *measure* it.

Cheapest admissible build (HYPOTHESIS design, following the inventory's §3 recipe and the
Kabyle/Tamil mould): hidden-state pair probes (recogniser SSL features) for
`tʼ|t, kʼ|k, pʼ|p, tʃʼ|tʃ, tsʼ|ts`, each its own cell, fitted on one speaker half and read
on the other (≥20 tokens/class/half, AUC ≥ 0.90, BA ≥ 0.85 per STIT `contrast.validate`),
plus a codec round-trip tier, plus twin-FA reporting. **Panel problem:** FLEURS ka has no
speaker ids (§1.3) — speaker-disjoint halves are not constructible within FLEURS; the
train/dev/test split-disjointness claim is the weak substitute, or CV-ka (access
conditional). CPU cost estimate (**HYPOTHESIS, 2–4 working days** incl. panel assembly
once audio+IPA exist; probe fitting itself is minutes-scale CPU in the Kabyle precedent).
GPU-h: 0. **Until this passes, any ka training returns PER-level evidence only and the
ejective claim stays INCONCLUSIVE — by the tools' own gates, regardless of training cost.**

### 4.2 ar pharyngealisation / uvular place — probes exist, need STIT-grade re-validation

**MEASURED (pre-registered U6, 2026-12-04, DOCUMENTED `arabic_donor.md` §5.1):** the Kabyle
L12 hidden-state probes, *never fitted on Arabic*, applied to held-out CV17-ar test speakers
(≥51 speakers/cell):

|pair|hit|FA|U6 verdict|
|---|---|---|---|
|`q\|k`|.913|.010|USABLE|
|`ħ\|h`|.985|.121|USABLE (FA near bound)|
|`ħ\|χ`|.982|.041|USABLE|
|`ʕ\|ħ`|.977|.012|USABLE|
|`ʕ\|ʁ`|.860|.013|USABLE|
|`ðˤ\|ð`|.841 (n=88)|.028|USABLE (thin)|
|`sˤ\|s`|.737|.066|**INCONCLUSIVE** (recogniser has no `sˤ`; 92 % of marked tokens read `s`)|
|`tˤ\|t`, `dˤ`|—|—|**none** (Kabyle `tˤ` probe REJECTED; no `dˤ` probe)|

Caveats (DOCUMENTED §5.3): U6 used a lab hit/FA rule, **not** the STIT AUC/BA joint gate
with negative controls; the recogniser was fine-tuned on Common Voice (alignment on CV may
be optimistic); `ħ|h` FA .121 is close to any plausible ceiling. **Work needed (CPU):**
re-validate the six USABLE pairs as STIT cells on `ar_heldout_all` (2,900 rows/200 spk,
already on dgx) with speaker-disjoint halves + codec tier; build an **Arabic-fitted `sˤ|s`
probe** for the headline ˤ-on-sibilant cell (the Kabyle sˤ probe does not transfer,
INCONCLUSIVE above). Estimate (**HYPOTHESIS: 1–3 working days**, panel already exists on
dgx; dominant cost is gate/codec bookkeeping, not compute). GPU-h: 0.

**Reading for the ranking:** ar can reach *place-identity* contrast claims (q/ħ/ʕ) sooner
than ka can reach *any* contrast claim, but ar's headline ˤ-marking on sibilants — the
actual "second pharyngeal donor" question — is INCONCLUSIVE until the Arabic-fitted sˤ
probe passes. Both candidates are PER-level-only until their CPU probe work lands; ar's
remaining probe debt is smaller and partially pre-validated.

---

## 5. Ranked recommendation

### 5.1 Ranking for the fourth cumulative step

| rank | candidate | rationale (evidence-weighted) |
|---|---|---|
| **1 (winner for prereg)** | **ar** (CV17-ar donor on dgx) | Only candidate whose preconditions are closable with existing on-worker assets: donor+held-out speakers+prompt mates built (§1.2), project G2P v2 built (§2.2), place probes pre-validated U6 (§4.2), floor measurable today (§3.2). Blockers are decisions+receipts (CC0 pin, vowel policy, dgx2 sync, STIT probe re-validation), all CPU/0-GPU-h. Tests the objectives.md open question (second independent ˤ/uvular donor) — with the honest caveat that ˤ-marking needs the Arabic-fitted sˤ probe. |
| 2 (parallel CPU track) | **ka** (conditional) | Highest novelty (whole missing modifier axis) but *every* precondition is missing: audio download, speaker-id problem (§1.3), MIT table authoring (§2.3), floor (§3.2), ejective probe from zero (§4.1). Correctly sequenced as a **0-GPU-h CPU track in parallel** (table → floor screen → probe), converting ka into a decidable fifth-step candidate. Any GPU-h spent on ka before those land buys an INCONCLUSIVE by construction. |
| 0 (gate) | **neither, if TRIM2 caps fail** | §55 precondition. A fourth step on a caps-failing step-3 parent compounds the defect. Current caps verdict: pending (§0). |

This **reverses** nextlang's ka-above-ar order for the fourth-step slot, on new MEASURED
evidence (ar donor tree on dgx; FLEURS speaker-id blocker for ka). Nextlang's conditional
structure ("ka only if floor ≤0.30 + IPA receipt + probe") is preserved — all three ka
conditions are currently unmet, while ar's analogues are partially met.

### 5.2 Exact next CPU steps (ordered; 0 GPU-h; coordinator queues nothing from this report)

**Arabic track (winner path):**
1. **Licence pin:** establish CV17-ar CC0 against Mozilla's original release (not the
   `fixie-ai` mirror card) and write the dataset receipt fields (name/URL/revision/licence/
   split/selection/transforms) per the reproducibility contract. *Blocker if unresolvable:
   ar donor stays non-authoritative; fall back to FLEURS ar_eg (CC-BY (R)+(V)) with
   dialect-label caveats.*
2. **Vowel policy decision** (§2.2 options a/b/c) — owner/design call, recorded before build.
3. **Floor measurement** (§3.2a+b) on `ar_eval` written subset + consonant-skeleton read;
   gate ≤0.30 on the written subset (CI reported).
4. **Probe re-validation** (§4.2): six U6 pairs as STIT cells on `ar_heldout_all` + codec
   tier; Arabic-fitted `sˤ|s` probe build.
5. **Donor subsample:** from `ar_train_k1match` (or vowels-written subset per step 2),
   `build_dose`-style R1 build with receipt (eval readers = `ar_eval` speakers excluded;
   prompt mates exist). Symmetric copy dgx→dgx2 (15 GB) + hash verification before any
   dgx2 assignment.

**Georgian track (parallel, 0 GPU-h):**
6. **Download FLEURS `ka_ge`** to dgx (egress MEASURED; size/permission NOT VERIFIED —
   record actuals in receipt) *or* open CV-ka Data Collective terms audit (preferred for
   speaker ids if terms allow).
7. **Author MIT-cleanroom ka table** (owner-authored, reviewed lineage; two-build
   byte-identical derivation + receipt). Do **not** substitute legacy-espeak outside the
   §3.2 diagnostic screen.
8. **Floor screen** on table IPA (or espeak-diagnostic first pass, labelled as such).
9. **Ejective probe build** (§4.1) once speaker-labelled panel exists (FLEURS split-disjoint
   substitute documented as weaker, or CV-ka).

### 5.3 GPU-h estimates (only after CPU gates pass and TRIM2 caps pass)

Realised-loop basis MEASURED (nextlang §4: 500-step loop 449–474 s ⇒ 100 steps ≈ 90 s;
100-row gen 171–190 s). Charged basis DOCUMENTED precedent (`stage_estimate_h`: 1.3 h/train
entry, 0.3 h/gen entry — flat, dominates accounting).

| stage | realised GPU-h | charged GPU-h (precedent) |
|---|---:|---:|
| floor screen (both langs) | 0 (≈5 min CPU/lang) | 0 |
| zero-shot gen100 + score | ≈0.05 | 0.3 |
| FS0-analog arm (100-step train + gen100) | ≈0.08 | 1.3 + 0.3 |
| donor arm @100 steps + gen100 | ≈0.08 | 1.3 + 0.3 |
| **screen total** | **≈0.2** | **≈3.5 itemised** (nextlang §4 quoted ≈1.9 for a 2-gen+2-train screen — discrepancy NOT VERIFIED; coordinator declares per entry from the guard) |
| full §31-form arm (2 seeds × 500 steps + FS0 + evals) | ≈1.1 | ≈8.5 (DOCUMENTED precedent) |

Screen gates (fail-closed, §31 precedent): floor >0.30 stop; acquisition = donor@100 PER
within 0.05 of floor **and** paired Δ vs zero-shot CI<0 **and** vs FS0-analog; contrast cell
where calibrated, else PER-level claim labelled so.

---

## 6. Draft preregistration skeleton — Arabic as fourth cumulative step (NOT queued)

> Skeleton only. To be completed, Neon-reviewed, and committed **before** any run, per
> `AGENTS.md` ("new experiment: hypothesis, matched control, acceptance criterion …
> written first"). Nothing here is queued or authorised.

**Title (draft).** AR4-ACQ: Arabic (CV17-ar, MSA labels) as fourth cumulative acquisition
from the step-3 parent, conditional on SEQSTEP3TRIM2 caps PASS.

**Preconditions (all must hold before step 1 queues; each fail-closed):**
- P0: SEQSTEP3TRIM2 readout passes caps gates (§55 form: PV caps valid-only ≤3, macro
  CI-upper ≤ bound) on the step-3 checkpoint. *If P0 fails: STOP — ar is not queued.*
- P1: CV17-ar CC0 licence pinned to Mozilla-original terms in the dataset receipt (§5.2.1);
  vowel policy decided and recorded (§5.2.2).
- P2: ar floor ≤0.30 on the vowels-written held-out subset (§3.2 design (a), CI reported);
  >0.30 ⇒ UNCALIBRATED, no PER gate ⇒ STOP (or re-scope to probe-only diagnostic).
- P3: donor build receipted (manifests, hashes, two-build equality, speaker/text-disjoint
  from eval panel; symmetric deployment hash-verified on both workers).
- P4 (contrast claims only): U6 place probes re-validated as STIT cells (§4.2); sˤ cell
  labelled INCONCLUSIVE unless the Arabic-fitted probe passes.

**Hypothesis.** From the step-3 parent (DE→ES→PT cumulative, TRIM2 recipe), 500 steps at
donor-share 0.25 on ~1 h CV17-ar (B3-form, §31/§39 precedent) acquires Arabic at base-PER
level (within 0.05 of the real-speech floor) by ≤250 steps, **without** cumulative erosion
of DE/ES/PT beyond the §53 anti-ratchet bounds, and produces uvular/pharyngeal place
identity (q, ħ, ʕ) at the U6-validated probe level on held-out Arabic voices.

**Recipe (matched to §31/§39, single donor variable).** Parent = step-3 TRIM2 EMA
checkpoint (exact hash recorded at preregistration). Joint scope, `--donor-share 0.25`,
twin 0, parent-weights ema, 500 steps, `--save-every 100,250,500`, TRIM2-family replay
manifest (DE+ES+PT+PV, fixed-size pool per §53 scaling hypothesis), seeds 11+23 (one per
worker, symmetric deployment first). Controls: step-3 parent zero-shot on the ar 100-row
panel (cfg2, gen seeds 11+29) and FS0-analog replay-only arm (same parent/steps/seeds,
donor-share 0). Donor: `build_dose`-form R1 subset from `ar_train_k1match` restricted per
the P1 vowel policy, eval panel = 100 held-out `ar_eval` speakers' rows (vowels-written
subset preferred for the floor-gated panel; composition recorded).

**Gates.**
- *Acquisition:* ar PER @100/250/500 within 0.05 of floor AND paired Δ vs zero-shot CI<0
  AND vs FS0-analog (the §31 form). Step-to-criterion t* recorded per seed.
- *Contrast (where P4 holds):* q|k, ħ|h, ħ|χ, ʕ|ħ, ʕ|ʁ recall/FA with twin-FA ≤0.05-class
  bounds as calibrated; sˤ/tˤ/dˤ cells reported INCONCLUSIVE unless P4's Arabic-fitted
  probes pass — a PER-only pass is labelled PER-level and **never promotes alone**.
- *Cumulative anti-ratchet (§53, binding):* every step-4 readout reports ΔPER and caps
  **vs the step-3 parent AND vs the frozen step-0 (W2) and step-2 anchors**, not only vs
  the immediate parent. Bounds (to be fixed numerically at preregistration from §37/§53
  forms): DE/ES/PT retention Δ CI-upper ≤ +0.020 vs step-3 parent and ≤ +0.015-class macro
  vs step-0 anchor on calibrated languages; PV caps valid-only ≤3. **A gain bought by
  ratcheting an earlier language past its bound fails the arm even if ar passes.**
- *Promotion:* step-4 checkpoint becomes a cumulative parent only if retention-clean at t*
  on **both seeds** + acquisition gate + contrast cells (where calibrated) + complete
  dataset/IPA/G2P receipts. Otherwise it is a diagnostic checkpoint, labelled as such.

**Falsifiers.**
- F1: ar PER not within 0.05 of floor at 500 steps (both seeds) ⇒ 1 h CV17-ar at this
  recipe is not a 500-step acquisition (dose/dialect/vowel-policy question — labelled
  NEGATIVE for the tested form only).
- F2: ar passes but DE/ES/PT anti-ratchet Δ exceeds bound vs step-3 parent or step-0
  anchor ⇒ cumulativity fails at step 4 with this replay (recipe question, not an ar
  claim).
- F3: zero-shot/FS0 already passes the place cells ⇒ ACCESS finding, no acquisition claim
  (the §31 ES form).
- F4: floor >0.30 (P2) ⇒ panel UNCALIBRATED; the arm is not run for PER gating at all.

**Cost accounting.** Per §5.3 table; step-to-criterion t*, donor rows/hours/tokens seen,
‖Δθ‖ per module recorded (the §31 accounting form). Budget guard re-read before queueing;
charged vs realised both reported.

---

## 7. NOT verified / gaps (explicit)

- **SEQSTEP3TRIM2 caps verdict: pending** — generations exist, PV `recognition.json` absent
  at check time (MEASURED absence this session). Whether it "passes caps" is unknown here.
- ka floor, ar floor: **no measurement exists**; §3.2 is a plan + cost extrapolation from
  PTZS timestamps (floor-only wall-time not re-run).
- FLEURS `ka_ge` download size/permission from dgx; per-config hours/speaker counts for
  ka_ge/ar_eg (no receipt); `ka_ge.tsv` 1,491 rows' split identity (train?).
- CV17-ar CC0 provenance (mirror-only record; §1.2) — receipt-blocking until pinned.
- CV-ka availability/terms via Data Collective (login; unpinned).
- ar_g2p v2's "independent G2P review" — header claim only; review artifact not re-read.
- Whether STIT's pinned `representable("ejective")` and `phone_string` behaviour on the
  *worker* STIT pin match the local mynah-stit / fable-experiments sources read here
  (worker STIT rev not re-derived this session; recogniser snapshot identity IS verified).
- Recogniser `dˤ`-token behaviour (present in vocab; no calibration found) — noted, unused.
- Ka MIT-table and probe build durations (§§2.3, 4.1), ar probe re-validation duration
  (§4.2): HYPOTHESIS estimates, no measured precedents with recorded wall-times found.
- §5.3 charged screen total: itemised 3.5 vs nextlang-quoted 1.9 discrepancy unresolved
  (stage_estimate entry-bundling not re-read from the guard).
- dgx2 `fleurs_text/` completeness (only bounded-find absence for ka recorded).
- No listening performed; no audio was played or downloaded this session.

## Appendix — commands used (all read-only; Python via `$STAGE/cpu.sh` on dgx)

```
ssh dgx/dgx2: ls exp/s1 dirs; HF cache listings (fleurs configs); find ~/upb-runtime,
  ~/frankenstein-lab/phon (+fleurs_cache configs, fleurs_text TSVs, g2p_maps/epitran,
  v3_060/v3a), ~/disk/ft-audio/ar_donor_20261204 (manifests wc -l, wav counts 49,297 dgx /
  2,035 dgx2), frontend staging dirs, espeak/espeak-ng presence+voices
ssh dgx:    curl -sI -m 10 https://huggingface.co/google/fleurs   (egress test, §1.4)
ssh dgx:    cat …/wav2vec2-xlsr-53-espeak-cv-ft/snapshots/*/vocab.json  (full inventory, §3.1)
ssh dgx:    cpu.sh counts over v3a train_ipa.jsonl (135,960 rows; ka=0, ar=0, §1.2)
ssh dgx:    cpu.sh vowel-flag count over ar_eval.jsonl (62 written / 1,165 guessed, §2.2)
ssh dgx:    ls SEQSTEP3TRIM2-S11* run dirs; find recognition.json (absent, §0)
Local reads: reviews/20261217_nextlang/REPORT.md; docs/SUPERVISED_TRACK.md §§31,37,39,49-55;
  docs/IPA_FRONTEND.md; reviews/20261216_measurers/TRAIT_MEASURER_INVENTORY.md;
  reviews/20261215_research/PUBLIC_DATASET_CANDIDATES_20261215.md; overnight/arabic_donor.md;
  experiments/s1/build_dose.py; mynah-stit recognition.py/phonetics.py (pin-side sources);
  ~/source/personal/g2p-cleanroom/packs listing; STATE.md budget/close-state sections.
```
