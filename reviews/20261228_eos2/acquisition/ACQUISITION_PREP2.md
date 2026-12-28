# Acquisition prep 2 — Amharic census correction, KA-VEL2 velar supply, ranked next acquisitions (Mac-only, 2026-12-28)

Status: DESIGN/PREPARATION ONLY. Zero SSH/GPU/downloads this window.
No new measurement: every number is quoted from a cited local receipt,
recomputed locally from a local artifact (labelled as such), or marked
UNVERIFIED. No candidate authorizes training or generation until its
preregistration is committed and reviewed (AGENTS.md).
Budget context: 230.23/380 GPU-h used, 149.77 remaining (night-2
snapshot 2026-12-27T23:23Z,
`reviews/20261227_night2/staging-stage0/out/budget_snapshot_night2.json`).

Sources read first (per brief): `PLAN.md` §13.41 (Mac-only EOS window;
acquisitions pointer to SHORTLIST2) and §13.40 (KAVEL/Tamil outcomes),
`reviews/20261228_acquisition/SHORTLIST2.md` + `candidates2.json`,
`FINDINGS.md` KAVEL/ejective/Amharic/Tamil entries (S72-02/06/07,
S73-01/03 in ledger form; S74-07 KAVEL combined, S74-09 Amharic
correction — `reviews/20261210_neon_r3_audit/AUDIT_LEDGER.md:504,511,520,522`).
Supporting local records cited inline: `AMHARIC_PREP.md`,
`RERANK_DECISION_NOTE.md` (+addenda), `AMHARIC_ROUTE_DRAFT.md` +
`gen_amharic_route_draft.py` + draft CSV (Mac window 2026-12-26/27),
`SELECTION.md`, `ATLAS.md`, `docs/DONOR_ATLAS.md`, `docs/datasets/REGISTRY.md`,
`ka_donor_prep.py`, `PREREG_V2.md`, `KAVEL_V1_PREREG.md`,
`NIGHT2_RECEIPT.md`, KAVEL bootstrap JSONs, `TAMIL_TRANSFER.md`.

**Top findings.**

1. The Amharic "no velar ejective" premise is wrong as a census
   statement but the replacement claim ("ቀ-series = /kʼ/") is **not
   locally settled**: SHORTLIST2 §0.1 rests on one DOCUMENTED-WEB
   Wikipedia fetch, while the local draft route maps Q→q / QW→qʷ
   (`gen_amharic_route_draft.py:33`) and asserts no velar-ejective
   series exists in the block (`AMHARIC_ROUTE_DRAFT.md` §2). The
   route-free fix is to count codepoint series first (§1.3); the
   kʼ exposure count is conditional on the freeze (§1.2, §1.5 A1).
2. KA-VEL2 (SHORTLIST2 Card 1) cannot be sized at 120 sentences:
   realised KAVEL yield was 34 paired vel/EJ tokens in 20 clusters
   from 219 sentences, because only primary-context (initial/
   intervocalic) kʼ counts and most Georgian kʼ sits in clusters.
   Power for the preregistered gate (Δ≥+0.30, CI-lo≥+0.20) needs
   **≥150 paired vel/EJ tokens and ≥100 clusters** at planning
   Δ=0.35 (local calculation, §2.2) — sentence count follows the
   Stage-0 primary-context census, not the reverse.

## 1. Amharic ejective census correction (S74-09)

### 1.1 What was counted, and what was miscounted

Counted (snapwre/amharic-speech rev `4861d644…`, 16,866 rows /
493 speakers / 51.547 h, CC BY 4.0 RECORDED in
`docs/datasets/REGISTRY.md` `snapwre_amharic_speech`, candidate;
provenance audit still owed at receipt):

| fidel (base char) | series | tokens | speakers |
|---|---|---|---|
| ጠ | TH | 12,368 | 439 |
| ጸ | TS | 2,597 | 325 |
| ፀ | TZ | 844 | 209 |
| ጰ | PH | 4 | 4 |

Source: `AMHARIC_PREP.md:16-20`, `RERANK_DECISION_NOTE.md:51-54`
("10,072/16,866 rows contain >=1 ejective fidel"). SHORTLIST2 §0.1
and ledger S74-09 agree this census "counted only four ejective
fidels and never counted the ቀ-series".

Miscounts / omissions (three distinct defects — do not conflate):

1. **Q/QW series never counted.** ቀ-series (Q: U+1240–U+1246,
   +order-8 U+1247) and ቈ-series (QW labialized: U+1248, U+124A–
   U+124D) token/speaker mass in snapwre is absent from every local
   record. This is the S74-09 correction proper.
2. **CH series (ጨ, t͡ʃʼ) also absent from the upstream census.**
   `AMHARIC_ROUTE_DRAFT.md` §2 finding 1: the block has five
   ejective series (TH/CH/PH/TS/TZ); the census counted four and
   CH was never counted either. SHORTLIST2 Card 2 Step-0 names
   only ቀ/ቈ; the LAN census (§1.4) must include CH, or the
   postalveolar place silently drops out of the place list.
3. **Granularity unrecorded.** Records name base characters
   (ጠ/ጸ/ፀ/ጰ) but do not state whether totals sum all vowel
   orders (ጠ U+1320 … ጦ U+1326, +order-8 ጧ U+1327) or count the
   base codepoint only. `AMHARIC_ROUTE_DRAFT.md` §9 step 2 / §12:
   "per-char/per-order breakdown NOT in those records" — the
   recount must reproduce 12,368 under an explicit granularity
   and explain any diff, not inherit the number.

What survives unchanged: coronal mass is certain (TH dominant);
PH/labial pʼ is loanword residue (n=4, excluded from any labial
claim); qʼ (uvular ejective) has no series in either record —
"qʼ absent" stands as a *series* statement (no codepoint series
maps to qʼ in the draft table; if A1 below freezes Q→kʼ, that
still does not create qʼ supply).

### 1.2 The Q-series value conflict — why no kʼ count can be stated yet

Three local sources disagree; none is authoritative alone:

| source | statement | status |
|---|---|---|
| SHORTLIST2 §0.1 (ledger S74-09) | Fetched Amharic phonology inventory (DOCUMENTED-WEB, one Wikipedia fetch, truncated processing) lists ejectives pʼ tʼ tʃʼ **kʼ kʷʼ** and assigns ቀ-series rows to /kʼ/ | Single web source; SHORTLIST2 itself: "Wikipedia alone never freezes a route" |
| Local draft route (`gen_amharic_route_draft.py:33`, CSV sha `0ce531cc…`) | Q→`q`, QW→`qʷ`, QH→`qʰ` (DRAFT / DRAFT_PROVISIONAL); §2: "no velar ejective series in the block at all — the velar row is labialized kʷ (KW), not kʼ" | DRAFT pending published-inventory cross-check; explicitly non-authoritative |
| `DONOR_ATLAS.md` ejective rows (Mixed23 labels, different corpus) | am labels carry tʼ 3,205, **kʼ 3,154**, t͡ʃʼ 637 unique tokens; §3 audit: labialised consonants (kʷ, kʷʼ…) **absent** from Mixed23 am labels although the inventory lists them | Legacy G2P labels (L2), no instrument; proves a Mixed23 route emitted kʼ for am, does not prove which fidel(s) it read or that snapwre Q=kʼ |

Consequence for exposure accounting: **there is currently no
defensible snapwre kʼ token count, and none can be produced by
counting until A1 freezes.** If the freeze assigns Q/QW→kʼ/kʷʼ,
velar-ejective exposure = Q(+QW) series counts from §1.4. If it
assigns Q/QW→q/qʷ (draft), velar-ejective exposure in snapwre is
zero by construction (NO-SUPPLY) and Q mass is uvular-plain
exposure — a different cell that must not be relabelled kʼ.
Mixed23 kʼ 3,154 must never be merged with a snapwre census
(SHORTLIST2 §0.1 already states this; repeated here as a hard rule).

### 1.3 Correct counting rule (route-free first, IPA second)

The recount counts **codepoints**, grouped by Unicode-name series
(generator parse: longest consonant token first,
`gen_amharic_route_draft.py:81-89`), independently of any IPA
assignment. IPA labels attach only through the frozen route
(`letter_route_ethiopic_v1_NOT_MIT`, table SHA recorded per
AGENTS.md IPA-provenance binding); eSpeak `-v am` is a
cross-check only (measured: collapses ጠ/ጸ/ፀ to plain t/ts,
`AMHARIC_PREP.md:28-31`; renders Q/QW with a backtick diacritic
and does not distinguish uvular q, ROUTE_DRAFT §0).

Definitions (freeze these in the LAN preregistration amendment):

- **Ingest:** NFC-normalize each `sentence` once; assert
  idempotence. Never NFKC/NFKD (ʷ U+02B7 compatibility-folds to
  `w`, destroying labialized — ROUTE_DRAFT §7.2). Fidels are
  atomic Lo codepoints, NFC/NFD-stable (executed assert in
  generator).
- **Token:** one fidel codepoint occurrence. Every character is
  exactly one of: route-table row, whitespace, whitelisted
  punctuation (Ethiopic U+1360–U+1368; U+1361 wordspace = word
  separator, receipted by count), Ethiopic combining mark
  (U+135D/U+135E/U+135F, counted, never synthesized into ː),
  or counted-unmapped (row excluded from donor candidacy,
  counted in receipt — mirror `ka_donor_prep.py` discipline).
- **Series totals:** orders 1–7 primary (suffixes A/U/I/AA/EE/E/O);
  order-8 forms (e.g. ጧ `tʼwa`, ቇ `qwa`) reported as a separate
  `order8` bucket, excluded from v1 primary cells per draft
  (`DRAFT_8TH_ORDER_EXCLUDE_V1`) but never silently dropped.
- **Report per series × order × split** (train 13,792 /
  validation 1,526 / test 1,548 clips; speakers 360/28/105 —
  REGISTRY): token count, distinct speaker_id count, distinct
  row count. Series required: TH, TS, TZ, CH, PH, Q, QW, QH,
  QHW, K, KW, KX, KXW, G, GW + twin series T, D, C, J, S, SZ, P, B.
  TS+TZ reported both separately and merged (draft merger to
  t͡sʼ is a freeze decision, §1.5 A7).
- **Velar-ejective exposure (conditional):** `kʼ = Q-series
  orders1–7 tokens IF freeze(A1)=kʼ else NO-SUPPLY`;
  `kʷʼ = QW tokens IF freeze(A1)=kʷʼ else NO-SUPPLY`. QH/QHW/KX/KXW
  never enter either count under any reading (aspirated series).
- **Reproduction assert:** TH/TS/TZ/PH series totals must
  reproduce 12,368 / 2,597 / 844 / 4 under the stated granularity,
  or the diff (per-order table) is reported as a finding. Row
  total 16,866 and speaker total 493 must reproduce exactly.

### 1.4 Exact LAN census specification (CPU only, 0 GPU-h)

Run on a worker through `$STAGE/cpu.sh` (AGENTS.md: every worker
CPU Python job via cpu.sh; symmetric both workers per rule 11).
Inputs: pinned snapwre snapshot rev `4861d6445842…` parquet
shards (32 shards per RERANK addendum; builder records actual
paths + archive SHA at receipt — UNVERIFIED locally which shard
locator the worker cache uses).

```
# worker, idle tree only; regenerate route table first, diff vs draft CSV
python3 reviews/20261226_macwindow/gen_amharic_route_draft.py   # worker unicodedata; diff row-for-row
$STAGE/cpu.sh python3 <stage0>/am_census.py \
  --parquet '<snapwre-snapshot>/**/*.parquet' \
  --route reviews/20261226_macwindow/amharic_route_table_draft.csv \
  --out am_census_v1.json
```

`am_census.py` spec (to be written at LAN; behaviour frozen here):
(1) read `sentence, speaker_id, split, duration_s` (+LUFS/bounds
if present); NFC assert per row; (2) per-character lookup in the
route CSV (`series, vowel_order` columns — IPA column UNUSED for
counting); (3) emit JSON: `rows_total, speakers_total,
per_series_order_split {tokens, speakers[], rows[]}`,
`combining_mark_counts {U+135D,U+135E,U+135F}`, `unmapped_chars`,
`order8_tokens_by_series`, `base_char_only_counts {ጠ:…, ጸ:…,
ፀ:…, ጰ:…}` (granularity reproduction), `speaker_split_intersections`
(must be empty — re-executed, not inherited), top-speaker clip
counts (dedupe audit flag: top speaker 152 clips per RERANK);
(4) second run must reproduce identical SHA-256 (two-build
equality, ka pattern). Outputs to receipt: census JSON SHA +
route CSV SHA + generator SHA + `unicodedata.unidata_version`
+ Python version. Minutes-scale on retained metadata
(SHORTLIST2 Card 2 Step-0); no audio read required for the census.

### 1.5 Unresolved fidel→IPA ambiguities (freeze blockers, with sources needed)

Orders 1↔6 are **arbitrated** (order-1 ⟨ä⟩=ə, order-6 ⟨ə⟩=ɨ;
PLAN §13.34, ROUTE_DRAFT addendum 2026-12-27, CSV rows flagged
`ORDER1_6_ARBITRATED_2026-12-27`) and are not on this list.
Everything else below blocks an authoritative kʼ (or kʷ) label:

- **A1 — Q/QW phonetic value (critical).** kʼ/kʷʼ (SHORTLIST2
  web fetch) vs q/qʷ (local draft) vs any merger. Needed: a
  published Amharic inventory consulted directly (peer-reviewed
  grammar / PHOIBLE `am` inventory wording, not a search snippet)
  + the Mixed23 am route provenance (which G2P emitted kʼ 3,154
  and from which fidels). Until then Q mass is reported as
  "Q-series (value UNFROZEN)", never as kʼ exposure.
- **A2 — QH/QHW/KX/KXW functions.** Draft provisional
  (qʰ/qʷʰ/kʰ/kʷʰ, `DRAFT_PROVISIONAL_SERIES_FUNCTION`). Needed:
  inventory wording per series + census mass (if ~0, exclusion is
  costless; if large, mislabelling corrupts the aspirated twin
  class). Aspirated twins matter: Amharic plain series is
  unaspirated, so ka's aspirated-negative structure does not
  transfer (`AMHARIC_PREP.md:44-46`).
- **A3 — CH series mass in snapwre.** Needed: §1.4 census.
  ROUTE_DRAFT §9 gate: t͡ʃʼ place enters probe/donor plans only
  if recount yields ≥200 tokens / ≥30 speakers (plan target,
  not a measurement).
- **A4 — Labialized-series vowels + missing forms.** Draft
  `LAB_VOWELS` (A→a, I→i, AA→a, EE→e, E→ɨ) is a guess-shape;
  no Unicode fidel exists for labialized+u/o (holes U+1249,
  U+12B1, U+12B6, U+1311… — executed list ROUTE_DRAFT §0).
  Needed: inventory arbitration; builder must count k+w
  spellings if they occur and never invent codepoints. Affects
  KW/GW/QW labels under any A1 outcome.
- **A5 — Tied vs untied affricates.** Draft: tied `t͡sʼ`/`t͡ʃʼ`
  (one segment; untied `tsʼ` segments as [t, sʼ] — executed
  hazard ROUTE_DRAFT §5). Ka letter route uses untied
  (`ka_donor_prep.py:24`). Needed: worker check of the hull
  training-inventory convention; Amharic labels must match the
  parent's convention. Mechanical fix (flip two generator
  values, regenerate, rehash) — but a builder-local mix is
  prohibited.
- **A6 — Final order-6 schwa + unwritten gemination.** Draft:
  keep ə orthographically, exclude word-final order-6 from the
  primary probe cell; never synthesize ː/gemination (marks
  counted if present). Needed: census mark counts (§1.4);
  singleton labels spanning geminate acoustics stated as a
  readout limitation.
- **A7 — Series mergers.** Draft merges H/HH/X→h, S/SZ→s,
  GLOTTAL/PHARYNGEAL→ʔ, TS/TZ→t͡sʼ (option A; distinct labels
  rejected as unlearnable label noise, ROUTE_DRAFT §3).
  Needed: freeze ratification per merger against the A1
  inventory. Receipt keeps pre-merge per-series counts so
  option B stays recoverable.
- **A8 — Inherited granularity.** Whether 12,368 etc. are
  series totals or base-char counts. Resolved by §1.4
  reproduction assert; until then quote them only as
  "upstream census (granularity UNVERIFIED)".

Bottom line for Card 2 (AM-EJ1): the coronal leg (TH/TS/TZ) is
census-certain modulo A5/A7/A8; the velar leg exists only if A1
freezes Q→kʼ **and** §1.4 finds probe-minimum mass (≥20/class/half
for calibration, §4). SHORTLIST2 Card 2 already gates velar rows
on the recount; this prep adds: gate also on A1 freeze, and add
CH to the recount.

## 2. Georgian velar supply — KA-VEL2 measurement-only panel spec

### 2.1 Candidate supplies and licence status (local records only)

Train-donor velar sentences are consumed: KAVEL v1 (120) + v2
(99) = 219 unique sentences exhausted the FLEURS `ka_ge`
train-donor velar supply (v2 receipt sha `5e1d4cc6…`, excluded
v1=120 + KABIG vel 31 ids; NIGHT2_RECEIPT addendum; ledger
S74-09). KA-VEL2 is **eval-only, 0 training**: existing
FS0/D500/D1000 checkpoints (KAEJ2AR2 lineage ex D3A3000
`cdcf1bf1…`) re-read on fresh sentences. Checkpoint SHAs are
worker-registry facts — BLOCKED-absent locally, Stage-0 item.

| supply | licence (local record) | route | separation contract |
|---|---|---|---|
| VE1 FLEURS `ka_ge` dev+test remainder | CC BY 4.0, rev `70bb2e84…` RECORDED (REGISTRY `google_fleurs_upstream`, candidate; same rev verified for G1 slice) | READY: `letter_route_mkhedruli_v1_NOT_MIT` per-row (`ka_donor_prep.py:20-26,97`; ქ→kʼ) | Split-disjoint vs train donor by construction (donor=train, dev=dev+test, `ka_donor_prep.py:117-118`). **No speaker_id** (gender only): pseudo-speakers `female_tr/male_tr` (v2 receipt: 62/37) — speaker-disjointness PROVISIONAL, sentence-disjoint only |
| VE2 Common Voice `ka` (Data Collective) | CC0 card tag CONDITIONAL: HF repos withdrawn Oct 2025; Data Collective terms pin owed at download (REGISTRY `common_voice_22_mirror`, candidate; hours/speakers locally `null`). SHORTLIST2 web figures (CV28.0 494 h/3,151 spk; CV23.0 331 h/2,771 spk) are DOCUMENTED-WEB, UNVERIFIED locally | READY-BY-TRANSFER (same Mkhedruli orthography; new per-row receipt; never MIT claim) | `client_id` + official splits: speaker-disjoint assertable (verify split fields at pin — UNVERIFIED locally) |
| VE6 other Georgian (deda-ena, LDC, MLS) | Noncommercial / membership / no-ka (SHORTLIST2 VE6) | — | RULED OUT (licence/availability); no action |

Inherited build exclusions apply to both supplies: rows
containing ყ (qʼ) excluded entirely, counted
(`ka_donor_prep.py:61-63`); unmapped rows excluded, counted;
duration [2,20] s. The Stage-0 census must apply the qʼ
exclusion **before** quoting velar yield, or yield is
overestimated. Prompt ≠ target utterance (gender-mate prompts
for VE1 per ka precedent, `prompt_source_filename` in v2 panel;
same-speaker other-utterance where client_id allows for VE2).

Used-id subtraction (mandatory, SHA-frozen in manifest):
KABIG vel panel (31 ids), KAVEL v1 (120), KAVEL v2 (99), KA
dose-v1 panel (57 aligned items drawn from dev —
`KA_DOSE_READOUT_V1` via S72-06). Normalized-text-disjointness
vs all four sets, checked by text hash (VE2 sentences are crowd
prompts; overlap with FLEURS sentences is possible in principle
and must be excluded by hash, not assumed absent).

### 2.2 Required n — why n=34 paired is underpowered (local calculation)

Preregistered gate (frozen, `PREREG_V2.md:56-58` H1 form, carried
into `KAVEL_V1_PREREG.md` / SHORTLIST2 Card 1): velar Δrecall
(D500−FS0, D1000−FS0) ≥ +0.30 with CI-lo ≥ +0.20, twin-FA legs,
plus preconditions coverage ≥0.74, ≥100 sentence clusters with
selected tokens, Δ CI halfwidth ≤0.15. This is a *strength* gate
(CI must clear +0.20, not 0), so powering at true Δ=+0.30 exactly
is unattainable by construction; the panel must be sized for a
planning Δ above the floor.

Observed (combined v1+v2, `kavel12_bootstrap_*.json`, executed
locally): vel/EJ paired n=34, clusters=20, FS0 rates
9/34, 13/34, 14/34 (seeds 11/23/47; planning p_ctrl=0.353);
Δ +0.088/+0.147/−0.059, CI halfwidths 0.19/0.20/0.27 — all include
0 and none approaches the +0.20 CI-lo bar. Labial reference (same
panels): Δ +0.49/+0.51/+0.37 at n=75.

Planning calculation (normal approximation, paired-difference
variance under independence — conservative if within-item arm
correlation is positive, as paired generation should induce;
cluster inflation via the ≥100-cluster precondition separately).
Required paired tokens n for CI-lo≥+0.20:

| planning Δ (true) | p_dose | n for 50% pass at gate | n for 80% power at gate | n for halfwidth≤0.15 |
|---|---|---|---|---|
| +0.30 (gate floor) | 0.65 | 175 | 357 | 78 |
| **+0.35 (planning)** | 0.70 | 75 | **152** | 75 |
| +0.40 | 0.75 | 40 | 81 | 71 |
| +0.49 (labial mean) | 0.84 | 16 | 34 | 62 |

Reading: at planning Δ=+0.35, size KA-VEL2 for **≥150 paired
vel/EJ tokens AND ≥100 clusters** (both binds; resize once with
new SHA if Stage-0 ρ/yield audit moves either). Halfwidth≤0.15
alone would need only ~75 tokens — the CI-lo≥+0.20 leg binds.
These are planning numbers under stated assumptions, not
measurements; the preregistration must freeze Δ_plan, the
variance assumption, and the resize rule before generation.
If true velar Δ is ≤+0.30, no feasible panel passes the gate —
that outcome is a decisive FAIL at preconditions met (trait is
labial-only at tested doses), which is the card's purpose.

Why 120 sentences (SHORTLIST2 Card 1 target) does not suffice
unenriched — executed locally on the v2 panel artifact
(`kavel_v2add_panel.jsonl`, IPA split, ka_readout primary rule
`PRIMARY={intervocalic, initial}`): 99 rows carry 177 kʼ tokens
but only **30 primary-context tokens in 18 rows** (30
intervocalic, 0 initial; 147 in clusters/other). Realised
combined yield: 34 paired tokens / 219 sentences = 0.16 per
sentence; v1 alone 11 clusters / 120 sentences. A 120-sentence
KA-VEL2 panel selected the same way would land ~19 paired tokens
— repeat of the power failure. Sentence count must follow
enriched selection (≥1 primary-context kʼ per row, §2.3) and
the Stage-0 yield census; planning range at enriched yield
~0.6–1.0 paired tokens/sentence (UNVERIFIED until census):
**150–300 sentences for 150 tokens, or fewer rows if ≥2 primary
tokens/row are selected**. VE1 remainder size after subtraction
is BLOCKED-absent locally (ka dev/test velar counts never
censused; worker census 2,879 rows / 16,519 EJ tokens is the
whole-config train-side figure in SHORTLIST2 VE1 — do not reuse
as a dev/test count). If VE1 enriched yield cannot reach
150 tokens/100 clusters, VE2 becomes primary per SHORTLIST2
fallback — pre-registered, not an ad-hoc mix; never pool
VE1+VE2 in one panel (different channels, §4).

### 2.3 KA-VEL2 panel/build spec (specification only; no build executed)

- **Supply priority:** (1) VE2 CV `ka` official test slice
  (speaker-disjoint by `client_id`); (2) VE1 FLEURS dev+test
  remainder only if VE2 pin/channel check fails. One supply per
  panel (SHORTLIST2 Card 1, retained).
- **Selection (enriched, primary-context):** rows with ≥1 kʼ in
  initial/intervocalic context under the ka_readout rule
  (prev/next vowel test, `ka_readout.py:177-179`; VOW={ɑ,ɛ,i,ɔ,u});
  ≥1 such token required, ≥2 preferred in Stage-0 sizing;
  clusters/other-context kʼ rows admissible only as filler
  sentences for twin/context cells, never counted toward the
  150-token/100-cluster velar sizing. Apply qʼ-row exclusion,
  unmapped exclusion, [2,20] s window before counting yield.
- **Manifest:** SHA-256 frozen and committed **before any
  generation**; per item: source id, text, IPA + route
  (`letter_route_mkhedruli_v1_NOT_MIT`), licence status,
  speaker id (VE2) or gender+split pseudo-tag (VE1), duration,
  prompt id (≠target). Two-build equality receipt.
- **Arms/controls:** existing FS0/D500/D1000 only (0 training);
  KABIG lab panel reused as positive control (must reproduce
  PASS or readout invalid). Generation ~0.3–0.6 GPU-h labelled
  estimate at 120 sentences (SHORTLIST2); re-estimate at final
  sentence count (150–300 sentences ⇒ ~0.5–1.2 GPU-h, still
  labelled estimate, KABIG 389-wav precedent).
- **Stage-0 (0 GPU-h) before freeze:** (a) supply census with
  used-id subtraction + primary-context yield + qʼ-exclusion
  accounting; (b) checkpoint SHAs from worker registry
  (FS0/D500/D1000 identities verified, not assumed); (c) VE2
  only: Data Collective terms pin + archive hash (symmetric
  both workers) + probe channel tiers (§4); (d) ρ/ICC audit
  form from KAVEL_V1 Stage-0.1 on per-token dumps (worker-side;
  per-token dumps for combined v1+v2 are NOT in this checkout —
  only bootstrap summaries + v2 panel are local).
- **Stop rules (unchanged):** preconditions unmet ⇒
  INCONCLUSIVE-power, resize once new SHA; coverage <0.74 ⇒
  selection audit; probe recalibration need ⇒ STOP (new
  prereg); VE2 channel fail ⇒ EXPLORATORY cap or VE1 fallback.

## 3. Ranked next acquisitions (marginal coverage × measurability × licence readiness)

Ranking inputs are the repo's own instruments, cited per candidate:
capability-atlas rungs (a) inventory / (b) observed / (c) exposed /
(d) calibrated measurer / (e) learned / (f) causal / (g) compositional
(`ATLAS.md:10-18`; tool `experiments/prosody/capability_atlas.py`,
layers a–d kept apart, expected exposure never relabelled realised);
coverage/exposure accounting (`phonetic_coverage.py`,
`exposure_replay.py` EXPECTED/BOUND/REALISED labels); donor-atlas
set-cover layers 1–3 (`docs/DONOR_ATLAS.md` §1/§7, `build_donor_atlas.py`
on worker — JSONL not in this checkout, ATLAS §8.6 TODO-COORDINATOR:
run `capability_atlas.py` per checkpoint on a worker before quoting
grades as current). "Acquired" below = rung (e) with twin FA;
"retained" = (e) surviving a later stage (sequential-chain reading);
"zero-shot" = (g) held-out host/place/context realised with base
intact. Inventory (a/b) or exposure (c) alone never counts as any of
the three.

| rank | candidate | marginal coverage (vs D3A3000 lineage) | measurability | licence/data readiness |
|---|---|---|---|---|
| 1 | **KA-VEL2 velar completion** (measurement-only; §2) | Closes the only open leg of a CONFIRMED trait: labial pʼ acquired ≤500 steps, 3 seeds (S74-07); velar kʼ exposed (c) in donor (census kʼ 374 tokens, PREREG_V2) but (e) UNKNOWN-power. No new training surface — decisiveness value only | BEST in repo: frozen ka lab/vel domain probes, legs PASS (KABIG/KAVEL instrument); VE1 transfers unchanged, VE2 needs channel tiers (§4) | VE1 CC BY RECORDED (remainder count owed); VE2 CC0-conditional (pin owed). 0 training GPU-h |
| 2 | **AM-EJ1 Amharic coronal ejectives** (DESIGN-ONLY; SHORTLIST2 Card 2) | Cross-language/host trait-generality: ʼ trained via ka, tested on am tʼ/t͡sʼ (+t͡ʃʼ iff A3 gate, kʼ iff A1+recount). Parent zero-shot am cell is part of the design (without it reads cap at DESCRIPTIVE_NO_PARENT). This is a *transfer* (g-adjacent) test, not inventory filling | NONE today (§4): probe rebuild + codec tier blocking; PER void (.483) | snapwre CC BY 4.0 candidate, rev RECORDED, provenance audit owed; best separation in set (real speaker_ids, 493 spk). Training blocked until freeze+probe PASS |
| 3 | **X3 emphatic stop-host completion** (CPU tranche first) | ˤ is the sole (f)-causal axis (ablation 0.73→0.07; injection +0.45 [0.36,0.55], ATLAS §2) yet its stop host tˤ\|t is unmeasured (REJECTED pooled). Per-context availability sufficient (initial 140 / medial 883 / final 114 marked vs twins, DONOR_ATLAS App.A). Tests pair-coverage/confound directly | PARTIAL — closest to measurable-now after ka: zˤ\|z joint YES, q\|k place YES; tˤ per-context rebuild + U6 kab→ar cross-voice owed (§4) | Donor on workers (kab1b); CC0 RECORDED with tarball-hash gap — bars *new* training pools until receipt closes, not CPU measurement on receipted real speech (confirm scope at prereg) |
| 4 | **X4 tone axis: yo F0 instrument → ig tone+k͡p** (CPU tranche first) | Only suprasegmental axis with hull mass (yo H/L labels, M unmarked; ATLAS §5 tone (d) UNTESTED). One instrument decides two languages (yo grading + ig acquisition readiness). New-axis value highest, timing latest | NO today (§4): F0-contour classifier owed; H\|L .78 PARTIAL, M\|L .59 unusable | ig: FLEURS `ig_ng` CC BY candidate; CV22 `ig` conditional (REGISTRY). yo speech already held. Training blocked until instrument passes |

Deferred with reasons (from SHORTLIST2 §2 / SELECTION, unchanged):
X2 Tamil ɭ joint (purest no-reuse cell — 0 Hindi donor mass, 4,032 ta
tokens — but joint FAIL_REAL twice; CPU rebuild is LAN-ready and
slots after X3/X4 tranches; any use of TAMIL1 lateral reads stays
NO-CLAIM); X1 clicks type discrimination (presence DEVELOPMENT only,
type .53–.70; detector re-verification owed first); nasal-vowel joint
extension (PT REJECTED twice, FR marking-only); Gujarati breathy
(VOT unbuilt, heaviest QC); Hausa kʼ (2 speakers + CC BY-SA + floor
INVALID — ruled out, SHORTLIST2 VE5); Finnish/Japanese quantity
(no duration instrument). VE4 FLEURS am_et dominated by VE3/snapwre
on every axis — rejected for completeness.

Ranking logic restated: rank 1 spends ~0 training GPU-h to convert a
confirmed trait's open leg into a decisive verdict; ranks 2–4 are
sequenced CPU-first (freeze/probe/instrument) so GPU training is
priced only after measurability passes. None of ranks 2–4 authorizes
training in the next window (SHORTLIST2 §4 LAN order retained, with
§2.2 sizing correction to Card 1).

## 4. Measurement readiness per candidate (calibration owed)

Bars referenced: identity_calib form AUC ≥.90 point / BA ≥.85,
≥20/class/half, speaker-disjoint (`experiments/r9/next/identity_calib.py`
contract via ATLAS rung (d)); codec RT tier AUC-lo ≥.80 / BA ≥.75 /
FA ≤.15 (ka/Amharic-prep forms). Marking (modifier detected at
expected position) ≠ joint identity (NDR-02) — every row states
which ceiling applies.

| candidate / cell | calibrated measurer today? | calibration owed (all CPU unless noted) | claim ceiling until pass |
|---|---|---|---|
| ka vel kʼ\|k + lab pʼ\|p (KA-VEL2) | **YES (frozen)** domain-adapted probes: vel AUC_pooled .978 BA .895, FA_RTASP .042 (`probe_domain_v2.json`); lab/vel legs PASS in KABIG/KAVEL readouts (S73-01/S74-07). Coronal tʼ exploratory only (codec lo .754 FAIL) | VE1: none (same corpus/channel as calibration; thresholds frozen, no recalibration inside prereg). VE2: REAL + codec round-trip tiers on CV real speech, speaker-disjoint, **before** confirmatory readout | VE1: confirmatory (KAVEL form). VE2 fail ⇒ EXPLORATORY-channel cap + VE1 fallback |
| am coronal tʼ/tsʼ (+t͡ʃʼ iff A3; kʼ iff A1+mass) | **NONE.** Floor .483 INVALID (PER void); no am probe exists | §1.4 census → route freeze (A1–A8) → speaker-disjoint extraction (real IDs; val 28 spk / test 105 spk per REGISTRY) → per-place multiclass probes (plain primary twin; no aspirated class) → REAL tier → **codec tier (blocking; ka cor lo .754 precedent)** → RT-hull FA → TTS-domain FA frozen pre-readout. Bars: identity_calib form or pre-registered downgraded ceiling chosen before results | Marking/exploratory at best; no acquisition PASS possible on codec fail |
| kab tˤ\|t (X3) + U6 cross-voice | Marking VALIDATED per-context for ðˤ; **tˤ\|t joint REJECTED pooled**; zˤ\|z joint YES (identity .9952); q\|k YES (.981); sˤ identity INVALID; ħ/ʕ identity NONE (ATLAS §2) | Per-context (initial/medial/final separate — pooled cells rejected before) joint rebuild on kab real speech + codec tier; U6: kab probes revalidated on ar real speech (0 GPU-h) before any cross-voice claim | Marking-level for tˤ until joint pass; extension training DESIGN-ONLY |
| yo tone H\|L, M\|L (X4) | **UNTESTED**: H\|L .78 PARTIAL, M\|L .59 unusable; STIT drops tone by default; yo floor .446 uncalibrated (ATLAS §5) | F0-contour/syllable-span classifier on existing yo real speech, speaker-disjoint, H\|L and M\|L as **separate** cells + codec tier (DONOR_ATLAS §6 priority 3) | No tonal claim (acquired or zero-shot) until pass; ig training blocked |
| ta ɭ\|l (X2, deferred tranche) | Marking pooled .93 / final .986 VALIDATED; **joint FAIL_REAL both calibrations** (TAMIL_TRANSFER §3; S73-03) | Per-context joint rebuild (medial/final separate) on ta real speech (donor already on workers, staging-ta1 1,667 rows) + codec tier | NO-CLAIM for lateral identity; marking-only reads labelled |
| clicks ǃ\|ǀ type (X1, deferred) | Presence DEVELOPMENT only (zu AUC .839, xh .892, old lab 2026-11-27 not re-verified); type .53–.70; recogniser emits no clicks; zu floor .341 | Re-verify presence detector, then click-type classifier speaker-disjoint + codec tier (DONOR_ATLAS §6 priority 4) | No type claim; presence descriptive only |

Cross-cutting: every readout reports target recall **and** twin FA,
alignment coverage, paired common-sample deltas, Manski missing-sample
bounds (AGENTS.md rule 2). EOS deltas vs parent are co-primary on any
training arm (D3A3000 caps8 2.26% > 2.0% gate — never threshold-fudged).

## NOT verified (explicit)

- Snapwre Q/QW/CH/KW token, speaker, and row counts (never censused
  locally); A1 series values (§1.5); inherited TH/TS/TZ/PH granularity
  (A8); worker Unicode version vs Mac 13.0.0 for route regeneration.
- VE1 dev/test velar remainder counts after used-id subtraction and
  qʼ exclusion; VE2 pinned terms, archive hash, velar yield, split
  fields, and probe channel tiers (SHORTLIST2 web scale figures are
  DOCUMENTED-WEB only); FS0/D500/D1000 checkpoint SHAs (worker registry).
- KA-VEL2 enriched primary-context yield and sentence count
  (150–300 is a planning range under stated assumptions, §2.2 — the
  census, not this document, freezes N); ρ/ICC values (KAVEL_V1
  Stage-0.1 audit owed on worker per-token dumps).
- Amharic probe feasibility (codec tier unbuilt); tˤ per-context joint
  cells; U6 transfer; yo tone instrument; ɭ joint rebuild; click-type
  classifier. No worker was contacted, no pool built, no generation
  run — every number above is quoted from a cited local receipt or
  labelled as a local planning calculation with assumptions stated.

