# Acquisition readiness 2 — KA-VEL2 re-derivation, Amharic census readiness (Mac-only, 2026-12-28)

Status: DESIGN/PREPARATION ONLY. Zero SSH/GPU/downloads this window.
This directory (`reviews/20261228_cont/acquisition2/`) is the only
write scope used. No pool, checkpoint or dataset was read on this
machine beyond the cited local receipts: pools live on DGX workers,
so every worker-side count below is either re-derived from a cited
local artifact (labelled) or marked BLOCKED-absent / UNVERIFIED.
No candidate authorizes training or generation until its
preregistration is committed and reviewed (AGENTS.md).

Inputs read: `reviews/20261228_eos2/acquisition/prep2.json` +
`ACQUISITION_PREP2.md`; `reviews/20261228_acquisition/SHORTLIST2.md` +
`candidates2.json`; `PLAN.md` §13.40 (KAVEL-V1) and §13.42
(KA-VEL2 measurement-only after enriched census); `STATE.md`
Amharic notes (orders 1/6 arbitrated 2026-12-27; census CH and
Q/QW never counted; freeze-blocker removed for orders 1/6 only,
census gate remains); `docs/STANDALONE.md`, `docs/dgx.md`,
`docs/datasets/REGISTRY.md` (licence/URL fields quoted in §5);
`reviews/20261226_macwindow/gen_amharic_route_draft.py` (series
parse rule and arbitrated order table);
`reviews/20261225_phonetic/AMHARIC_PREP.md` +
`RERANK_DECISION_NOTE.md` (snapwre snapshot facts).

**Top findings.**

1. prep2.json's KA-VEL2 summary numbers are internally consistent
   and reproduce exactly from the bootstrap/panel artifacts prep2
   cites (present in this checkout under
   `reviews/20261227_night2/staging-stage0/`): combined vel/EJ
   n=34, clusters=20, deltas +0.088/+0.147/−0.059; v2 yield 177
   kʼ tokens, 30 primary in 18 rows. The cluster count itself is
   **UNVERIFIED from prep2.json alone** (no cluster ids there;
   per-token dumps are not in this checkout) — §2 lists the exact
   worker-side counts that close it.
2. The Amharic census script is ready and fail-closed
   (`census_amharic.py`, §3): it counts Q/QW/CH series and the
   arbitrated order-1/order-6 symbols per row, and exits nonzero
   with BLOCKED-absent on any unreadable pool. The real snapwre
   pool is BLOCKED-absent on this Mac, so Q/QW/CH mass in snapwre
   remains **never counted** until the LAN run in §3.2.

## 1. Census script delivered (`census_amharic.py`)

Route-free codepoint-series counting (IPA column never used), same
Unicode-name parse as `gen_amharic_route_draft.py` (longest
consonant token first). Focus sets asserted at runtime against the
generated map: Q = U+1240–U+1247 (orders 1–7 + order-8 separately),
QW = U+1248, U+124A–U+124D (labialized holes U+1249/U+124E absent
by construction), CH = U+1328–U+132F (ጨ series, orders 1–7 +
order-8 separately). Orders 1↔6 use the arbitrated table
(order-1 A-suffix = schwa, order-6 E-suffix = barred-i;
ARBITRATED 2026-12-27, not open). Per pool row it emits, per
series × order × split: tokens, distinct rows, distinct speakers
(sorted ids); plus arbitrated order-1/order-6 subtotals for
Q/QW/CH/TH/TS/TZ/PH, order-8 bucket by series, combining-mark
counts (U+135D–U+135F), unmapped-char counts, pool SHA-256,
`unicodedata` version. Ingest is NFC once (never NFKC/NFKD).
Output is deterministic (sorted keys, no timestamps): two runs on
the same pool are byte-identical (verified by `cmp`, §1.1).
The script decides nothing about A1: Q/QW values stay UNFROZEN
in its output (`series_value_note`), so a Q count can never be
read as kʼ exposure from this receipt alone.
Pool formats: `.jsonl/.ndjson`, `.json` list/`{"rows": [...]}`,
`.csv/.tsv`, `.parquet` (pyarrow required; on a worker this is
supplied by the `cpu.sh` environment, §3.2), or a directory of
such files (sorted). Text/speaker/split fields auto-detected
(sentence|text|transcript; speaker_id|speaker|client_id;
split|partition|subset) or set by flags. Missing pool, unreadable
pool, zero rows, or no text field ⇒ nonzero exit, `BLOCKED-absent`
on stderr, no census JSON.

### 1.1 Tests (run by explicit path; verbatim output)

Fixture `fixture_amharic.jsonl` (4 rows, built from explicit
codepoints, listed in the test docstring): r0 spkA train
Q1/QW-lab1/CH1/TH1/TH6; r1 spkA train Q6/QW-lab6/CH6/CH2/Q8/CH8;
r2 spkB test Q1×2 + CH1×2; r3 spkB test "hello " + TH1 + U+135D.

```
$ python3 -m pytest -q reviews/20261228_cont/acquisition2/test_census_amharic.py
...                                                                      [100%]
3 passed in 0.23s
```

Verbatim census counts on the fixture:

```
Q tokens= 5 rows= 3 speakers= 2 per_order= {'1': 3, '6': 1, '8': 1} order8= 1
QW tokens= 2 rows= 2 speakers= 1 per_order= {'lab1': 1, 'lab6': 1} order8= 0
CH tokens= 6 rows= 3 speakers= 2 per_order= {'1': 3, '2': 1, '6': 1, '8': 1} order8= 1
TH tokens= 3 rows= 2 speakers= 2 per_order= {'1': 2, '6': 1} order8= 0
arbitrated TH order1/order6 2 1
rows_total 4 speakers_total 2 combining {'U+135D': 1} unmapped {'U+0065': 1, 'U+0068': 1, 'U+006C': 2, 'U+006F': 1}
```

Determinism + negative test, verbatim:

```
two-build cmp: identical
d1be9d53afb4c66be29aa97b1443767f1ea5520062aa5f585f5cd08a8a9cea64  /tmp/acq2_run1.json
BLOCKED-absent: pool unreadable: reviews/20261228_cont/acquisition2/does_not_exist_pool.jsonl does not exist; refusing to invent counts (pools live on DGX workers; run there via $STAGE/cpu.sh)
exit=2
```

The three tests are: known-counts on the fixture (incl.
per-series×order×split spot check Q-order1: train 1 / test 2),
missing-path fail-closed (nonzero, BLOCKED-absent, no
`rows_total` in stdout), and two-run byte determinism.
Not verified on this Mac: the parquet path (no snapwre shards
locally; pyarrow branch is code-reviewed only) and any real-pool
count. The script was not run against a real pool.

## 2. KA-VEL2 numbers re-derived from `prep2.json`

Method: (i) internal-arithmetic recompute from `prep2.json`
alone; (ii) cross-check against the artifacts `prep2.json`
itself cites, present in this checkout at
`reviews/20261227_night2/staging-stage0/kavel12_bootstrap_FS0_vs_D1000_S{11,23,47}.json`
and `.../kavel_v2/kavel_v2add_panel.jsonl` (read-only; labelled
as cross-check, not as prep2.json content).

### 2.1 What reproduces exactly

- FS0 rates × n: prep2 `fs0_rates [0.265, 0.382, 0.412]` at
  `paired_vel_EJ_n=34` give 9.006 / 12.988 / 14.008 → 9/34, 13/34,
  14/34 (integers; matches the prep2 companion text §2.2).
- v2 yield, recomputed from the cited panel IPA under the
  ka_readout primary rule (initial = token 0; intervocalic =
  prev and next in VOW={ɑ,ɛ,i,ɔ,u}): rows 99, kʼ tokens 177,
  intervocalic 30, initial 0, other 147, primary rows 18.
  Identical to prep2 `v2_yield_executed_locally`. Internal sums
  also close inside prep2.json: 30+0+147 = 177 = `k_any_tokens`.
- Combined bootstrap, recomputed from the three cited
  `kavel12_bootstrap_FS0_vs_D1000_S*.json` files (vel/EJ recall):
  S11 n=34 clusters=20 k_ctrl=9 k_dose=12 delta=+0.088
  CI-halfwidth 0.194; S23 n=34 clusters=20 13→18 delta=+0.147
  halfwidth 0.196; S47 n=34 clusters=20 14→12 delta=−0.059
  halfwidth 0.272. Labial reference same files: n=75, deltas
  +0.493/+0.507/+0.373. All identical to prep2
  `observed_combined_v1v2` (deltas, halfwidths, labial refs).
- Realised yield: 34 paired tokens / 219 sentences (v1 120 +
  v2 99) = 0.155 → prep2's "0.16 paired tok/sentence" ✓, and
  the derived refutation follows arithmetically: an unenriched
  120-sentence panel would land ≈120×0.155 ≈ 19 paired tokens.
  This is the §13.42 "120-sentence target refuted" (PLAN §13.42:
  KA-VEL2 only ≥150 paired tokens / ≥100 clusters).
- Power table: recomputed under prep2's stated planning
  assumptions (normal approximation, paired-difference variance
  under independence, p_ctrl=0.353, gate CI-lo ≥ +0.20):
  Δ=+0.30 → 175 / 357 / 78 (exact match); Δ=+0.35 → 75 / 153 /
  75 (prep2: 75 / **152** / 75 — difference is z rounding,
  0.84 vs 0.8416); Δ=+0.40 → 40 / 81 / 71 (exact); Δ=+0.49 →
  16 / 34 / 62 (exact). The table is verified **as planning
  arithmetic under stated assumptions**, not as a measurement.
  Sizing rule (planning Δ=0.35 ⇒ ≥150 paired tokens AND ≥100
  clusters, both bind) stands as written in prep2.
- PLAN §13.40's "velar unestablished (n=17)" is the KAVEL-V1
  (v1-panel) figure in the brief; prep2's n=34 is the combined
  v1+v2 figure. Different panels, no contradiction. Labial
  acquired ≤500 steps, 3 seeds (§13.40) is untouched by this
  recompute.

### 2.2 What is UNVERIFIED from `prep2.json` alone — worker counts owed

`prep2.json` carries summaries, not raw per-token/cluster lists,
so the following are **UNVERIFIED-from-prep2.json** (the
bootstrap summaries carry them, but per-token dumps do not):
clusters=20 derivation (no cluster/sentence ids in prep2.json),
paired n=34 derivation from primary tokens (alignment,
coverage and common-sample pairing across FS0/D500/D1000 ×
seeds 11/23/47 are not in prep2.json), and every VE1/VE2
enriched yield (both supplies state BLOCKED-absent/UNCOUNTED
inside prep2.json itself). Exactly these worker-side counts
close KA-VEL2 Stage-0 (0 GPU-h):

1. Per-token dumps for combined v1+v2, arms FS0/D500/D1000 ×
   seeds 11/23/47 (bootstrap files reference e.g.
   `kavel12_FS0_S11_pertoken.jsonl` by SHA-256; a checkout-wide
   find for `*pertoken*` in this window returned none): per
   token — sentence/cluster id, place (vel/lab), context
   (primary initial/intervocalic vs other), aligned-or-not +
   reason, target hit per arm, twin ASP/VOI false-alarm per arm.
   From these only: n=34, clusters=20, coverage/Manski m, and
   the ρ/ICC audit (prep2 blocker) can be recomputed.
2. VE1 enriched census: FLEURS `ka_ge` dev+test rows after
   qʼ-row exclusion (count), unmapped exclusion (count), and
   [2,20] s window (count); primary-context kʼ tokens,
   sentences, and gender pseudo-speakers per split; minus the
   used-id sets (KABIG vel 31 ids, KAVEL v1 120 filenames,
   v2 99 filenames, KA dose-v1 57 dev items) by filename and
   normalized-text hash.
3. VE2 (if primary): pinned Data Collective release id +
   archive SHA-256; `ka` rows by split and `client_id`;
   primary-kʼ yield after the same exclusions; normalized-text
   disjointness vs the four used sets above.
4. Checkpoint identities: SHA-256 of FS0/D500/D1000 from the
   worker registry (prep2 blocker; BLOCKED-absent locally).
5. Amharic census output (§3): rows/speakers reproduction
   (16,866 / 493) and per-order TH/TS/TZ/PH table explaining
   the inherited 12,368 / 2,597 / 844 / 4 granularity (A8).

## 3. Amharic census status and exact LAN sequence

### 3.1 Status (fail-closed)

- **Real pool: BLOCKED-absent on this Mac.** Local check in this
  window: `data/datasets/` holds only `registry.json` +
  `sources.json`; no snapwre shards, parquet or pool manifest
  exist locally. Per the brief and AGENTS.md, datasets live on
  DGX workers only — no snapwre count is stated anywhere in this
  receipt beyond the inherited, cited ones.
- **Never counted (unchanged):** Q (U+1240–U+1247), QW
  (U+1248, U+124A–U+124D) and CH (ጨ U+1328–U+132F) have no
  token/speaker counts in any local record (prep2
  `never_counted`; S74-09). Counted upstream, granularity
  UNVERIFIED (A8): TH ጠ 12,368 tok / 439 spk, TS ጸ 2,597 / 325,
  TZ ፀ 844 / 209, PH ጰ 4 / 4 (loanword residue).
- **Arbitrated, not open:** orders 1↔6 (order-1 schwa,
  order-6 barred-i; STATE.md 2026-12-27 note, PLAN §13.34).
  The orders-1/6 freeze-blocker is removed; ambiguities A1–A8
  (prep2 §1.5) remain, with A1 (Q/QW = kʼ/kʷʼ vs q/qʷ) critical.
  The census gate remains in force regardless of the freeze:
  CH enters probe/donor plans only if the recount yields
  ≥200 tokens / ≥30 speakers (plan target, prep2 A3), and Q/QW
  enter a velar cell only if A1 freezes kʼ/kʷʼ **and** the
  recount finds probe-minimum mass — else NO-SUPPLY by
  construction, never relabelled.

### 3.2 LAN command sequence (coordinator-run, idle worker only)

Conventions quoted: `docs/STANDALONE.md:17` — "data, manifests,
probes | `UPB_STAGE` (kept in place) | nothing is copied";
`docs/dgx.md:20` — CPU wrapper row "`$STAGE/cpu.sh SCRIPT ARGS`"
(memory guard, the right Python), with `$STAGE` =
`~/fable-upb-staging` (`docs/dgx.md:17`); AGENTS.md — "every CPU
Python job goes through `$STAGE/cpu.sh` (unified memory: a large
load can freeze the machine)". Symmetric deployment (AGENTS
rule 11): identical script SHA-256 recorded on both workers
before either run; never update a tree with a live process.

```
date -u
cd ~/upb && git status --short
sha256sum reviews/20261228_cont/acquisition2/census_amharic.py   # record on BOTH workers; must match before use
export STAGE=~/fable-upb-staging
# --- pool discovery (read-only; path is discovered, never assumed) ---
# snapwre/amharic-speech rev 4861d6445842ad365e8a3cd29025bb401b7b37e7
# (REGISTRY snapwre_amharic_speech); snapshot on dgx1 hf-cache, 32 parquet
# shards (AMHARIC_PREP.md:9; RERANK_DECISION_NOTE.md addendum 2026-12-26).
find ~/.cache/huggingface -type d -name "4861d6445842ad365e8a3cd29025bb401b7b37e7" 2>/dev/null
SNAP=<snapshot dir printed above>
find "$SNAP" -name "*.parquet" | sort | wc -l        # expect 32; else STOP, diff-as-finding
# --- verify cpu.sh argv convention on THIS worker before running ---
# (repo examples show both forms: direct script path, and
#  `$STAGE/cpu.sh python3 SCRIPT ...` per prep2 lan_census_spec;
#  use whichever `head` shows cpu.sh actually execs)
head -20 "$STAGE/cpu.sh"
# --- census, two builds (0 GPU-h) ---
$STAGE/cpu.sh reviews/20261228_cont/acquisition2/census_amharic.py "$SNAP" \
  --text-field sentence --speaker-field speaker_id --split-field split \
  --out am_census_v1.json
$STAGE/cpu.sh reviews/20261228_cont/acquisition2/census_amharic.py "$SNAP" \
  --text-field sentence --speaker-field speaker_id --split-field split \
  --out am_census_v1.build2.json
cmp am_census_v1.json am_census_v1.build2.json && sha256sum am_census_v1.json
```

Post-run asserts (fail = diff-as-finding, never silent pass;
prep2 §1.3/§1.4): `rows_total=16866`, `speakers_total=493`;
per-split speaker unions (from `per_order_split` speaker lists)
pairwise disjoint; TH/TS/TZ/PH orders-1–7 totals vs
12,368/2,597/844/4 with the per-order table explaining any diff
(A8); Q/QW/CH per order × split with CH gate ≥200 tok / ≥30 spk.
If the directory holds a `metadata.csv` instead of usable
parquet text, export the 32 shards to one jsonl
(`sentence, speaker_id, split`) on the worker and run the same
command on that file — recorded in the census receipt either way.

## 4. Georgian KA-VEL2 panel spec (measurement-only)

Specification only; no build executed. Supersedes SHORTLIST2
Card 1's 120-sentence target (refuted, §2.1); otherwise retains
Card 1 / prep2 §2.3 contracts.

- **Stage-0 enriched census first (0 GPU-h).** One supply per
  panel, priority VE2 Common Voice `ka` official test slice
  (speaker-disjoint by `client_id`), VE1 FLEURS `ka_ge`
  dev+test remainder only if VE2 pin/channel fails; never mixed
  (prep2 §2.3). Apply inherited exclusions **before** quoting
  yield: qʼ (ყ) rows excluded + counted, unmapped rows excluded
  + counted, duration [2,20] s; subtract used ids (KABIG vel 31,
  KAVEL v1 120, v2 99, KA dose-v1 57-from-dev) by filename and
  normalized-text hash; record FS0/D500/D1000 SHA-256 from the
  worker registry (existing KAEJ2AR2-lineage arms ex D3A3000;
  no new training, no new training seeds — generation seeds
  11/23/47 as in KAVEL readouts); VE2 only: Data Collective
  terms pin + archive hash (symmetric both workers) + probe
  channel tiers (REAL + codec round-trip on CV speech,
  speaker-disjoint; fail ⇒ EXPLORATORY-channel cap + VE1
  fallback). VE1 transfers the frozen probes unchanged.
- **Panel build (enriched selection).** Rows with ≥1 kʼ in
  initial/intervocalic primary context (ka_readout rule,
  VOW={ɑ,ɛ,i,ɔ,u}); ≥2 primary tokens/row preferred at sizing.
  Cluster/other-context kʼ rows admissible as filler only,
  never toward velar sizing. **Targets: ≥150 paired vel/EJ
  tokens AND ≥100 sentence clusters** (planning Δ=0.35, §2.1;
  sentence count follows the census yield — planning range
  150–300 sentences at 0.6–1.0 paired tok/sentence, UNVERIFIED
  until census). Manifest SHA-256 frozen and committed before
  any generation; per item source id, text, IPA + route
  (`letter_route_mkhedruli_v1_NOT_MIT`), licence status,
  speaker/`client_id` or gender+split pseudo-tag, duration,
  prompt id ≠ target. Two-build equality receipt.
- **Measurement-only readout definition.** Existing
  FS0/D500/D1000 checkpoints × seeds 11/23/47 generate on the
  fresh panel; frozen domain-adapted ka vel/lab probes score
  (thresholds unchanged; no recalibration inside the prereg —
  recalibration need ⇒ STOP, new prereg). Primary: velar
  Δrecall (D500−FS0, D1000−FS0), sentence-cluster bootstrap
  10,000× (seed frozen in prereg), Manski bounds + alignment
  coverage beside **every** rate, paired common samples.
  Gates (frozen KAVEL form): preconditions coverage ≥0.74,
  ≥100 clusters, Δ CI halfwidth ≤0.15; PASS requires
  Δrecall ≥ +0.30 **and** CI-lo ≥ +0.20 **and** twin-FA legs
  PASS (ASP/VOI false-alarm ≤ gate), conjunctive with the
  known labial PASS; KABIG lab panel reused as positive
  control (must reproduce PASS or readout invalid).
  0 training GPU-h; generation ≈0.5–1.2 GPU-h labelled
  estimate at 150–300 sentences (re-estimate at final N).
  Stop rules: preconditions unmet ⇒ INCONCLUSIVE-power,
  resize once with new SHA (no gate weakening); coverage
  <0.74 ⇒ selection audit; decisive FAIL at preconditions
  met ⇒ velar absent at D500/D1000 in tested form, trait
  claim narrows to labial.
- **Claim vocabulary (AGENTS rule 2 — recall AND twin FA).**
  *Acquired* = rung-(e) joint recall with CI-lo beyond the
  registered bar **and** twin FA controlled, on paired common
  samples at preconditions met (high recall alone never
  counts). *Retained* = an acquired capability surviving a
  later training stage — **n/a here**: KA-VEL2 trains
  nothing, so it can establish neither retention nor loss.
  *Causally controlled* = rung-(f) intervention evidence
  (ablation/injection) — **not in this card**: a KA-VEL2
  PASS is observational paired-recall evidence, ceiling
  "acquired (tested form)", never causal control.
  *Generalized* = rung-(g) held-out host/place/context —
  velar kʼ was **exposed** (rung c) in the ka donor, so even a
  PASS generalizes only across fresh sentences/speakers, not
  zero-shot place transfer (prep2 rank-1 rungs: (c) YES,
  (d) YES frozen, (e) UNKNOWN-power, (g) n/a).
- **Retention/EOS battery before any promotion.** KA-VEL2
  itself promotes nothing (measurement-only; EOS caps
  reported descriptively vs FS0). Any follow-on that would
  promote — velar-training donor card or lineage promotion —
  first passes the retention battery in frozen form
  (SHORTLIST2 Card 2 gate shape): AR q|k + ʕ|ħ probe legs
  (NI −0.10 / twin-FA ≤.05 form vs parent); DE/ES/PT paired
  PER point ≤ +.015 AND CI-hi ≤ +.015 (else
  RETENTION_SCREEN_PROVISIONAL + n=500 escalation); EOS
  paired-delta STOP-harm form vs parent (D3A3000 caps8
  2.26% > 2.0% — co-primary, never threshold-fudged);
  replay-protected pool mandatory for any training arm
  (never the zero-AR KAEJ1 shape). Any leg INCONCLUSIVE
  blocks promotion like FAIL (fail-closed).

## 5. Alternative contrast-dense candidates, ranked by information per GPU-h

Licence/URL fields are quoted **only** from
`docs/datasets/REGISTRY.md` entries read in this window; where a
field was not read in-repo it is labelled LICENCE-GAP, never
asserted. GPU-h figures are the labelled estimates already in
prep2/SHORTLIST2 (charged-band, not metered).

| rank | candidate | source URL (in-repo) | licence field (in-repo) | info / GPU-h rationale |
|---|---|---|---|---|
| 1 | KA-VEL2 via VE1 FLEURS `ka_ge` dev+test remainder | https://huggingface.co/datasets/google/fleurs (`google_fleurs_upstream.source_url`, REGISTRY) | `cc-by-4.0`, rev `70bb2e84…` RECORDED, commercial compatible (REGISTRY) | Decisive velar verdict on existing checkpoints at ~0.5–1.2 GPU-h generation, 0 training; frozen probes transfer unchanged (same corpus/channel as calibration) — highest decisive info per GPU-h. Remainder count BLOCKED-absent locally |
| 2 | KA-VEL2 via VE2 Common Voice `ka` (Data Collective) | https://huggingface.co/datasets/fsicoli/common_voice_22_0 (`common_voice_22_mirror.source_url`, REGISTRY — mirror locator only, not the authority) | `licence_exact cc0-1.0` **mirror card tag**; commercial `conditional`; Data Collective terms pin owed at download (REGISTRY) → LICENCE-GAP-PIN-OWED (do not assert clean CC0) | Highest supply ceiling (ends velar scarcity permanently; enables conditional training donor under its own prereg) but channel tiers owed before confirmatory readout; prep2 supply priority is VE2 first for speaker-disjointness, VE1 first for info/GPU-h |
| 3 | AM-EJ1 snapwre coronal (±velar iff A1+census) | https://huggingface.co/datasets/snapwre/amharic-speech (`snapwre_amharic_speech.source_url`, REGISTRY) | `cc-by-4.0`, rev `4861d644…` RECORDED, commercial compatible; provenance audit still required at receipt (REGISTRY) | Cross-language/host trait-generality (untrained hosts/language) no ka panel can give; CPU unblock 0 GPU-h, screen ≈2–3 GPU-h **only if** freeze+probe pass (§6) — info is real but currently unpriceable |
| 4 | X3 tˤ\|t per-context joint + U6 (kab→ar) | LICENCE-GAP-URL-UNREAD (donor on workers per prep2; no source_url read in this window) | prep2 records donor CC0 with tarball-hash gap barring **new** training pools (CPU measurement on receipted real speech unaffected — confirm scope at prereg) → field-level LICENCE-GAP | ˤ is the sole rung-(f) causal axis yet its stop host is unmeasured (pooled REJECTED); CPU tranche 0 GPU-h prices the pair-coverage question before any extension training |
| 5 | X4 yo F0 tone instrument → ig tone+k͡p | FLEURS `ig_ng` via the VE1 REGISTRY entry above (languages list includes `ig_ng`, `yo_ng`); yo speech already held (prep2) | FLEURS `cc-by-4.0` rev `70bb2e84…` as VE1 (REGISTRY); CV22 `ig` conditional per prep2 summary | Only suprasegmental axis with hull mass; one 0-GPU-h instrument decides two languages — high axis novelty, but **no** tonal claim until the instrument passes, so acquisition info is deferred |

Deferred (prep2/SHORTLIST2, unchanged): X2 Tamil ɭ joint and X1
click-type (both measurer-blocked; CPU rebuilds slot after the
X3/X4 tranches), nasal-vowel joint extension, Gujarati breathy,
Finnish/Japanese quantity, VE4 FLEURS `am_et` (dominated by
snapwre), VE5 Hausa kʼ (2 speakers + ShareAlike + invalid
floor), VE6 other Georgian (licence/availability ruled out).
No URL or licence is asserted for any deferred candidate here.

## 6. Per-candidate verdicts (single blocking item named)

| candidate | verdict | single blocking item |
|---|---|---|
| KA-VEL2 / VE1 (FLEURS dev+test) | **CONDITIONAL** | Enriched velar census after used-id subtraction + qʼ exclusion (count BLOCKED-absent locally; §2.2 item 2) |
| KA-VEL2 / VE2 (Common Voice ka) | **CONDITIONAL** | Data Collective terms pin + archive hash (LICENCE-GAP-PIN-OWED; channel tiers and yield follow the pin) |
| AM-EJ1 (snapwre, Card 2) | **DESIGN-ONLY** | A1 freeze: Q/QW phonetic value (kʼ/kʷʼ vs q/qʷ) from a published inventory + Mixed23 provenance — census (§3) is executable now and does not unblock training alone |
| X3 tˤ\|t + U6 | **CONDITIONAL** (CPU tranche) | tˤ per-context joint rebuild (initial/medial/final separate) passing REAL+codec tiers |
| X4 tone (yo instrument → ig) | **BLOCKED** (measurer) | F0-contour instrument unbuilt (H\|L .78 PARTIAL / M\|L .59 unusable today); ig training stays blocked until it passes |
| X2 ɭ joint / X1 click-type | **BLOCKED** (measurer, deferred) | Joint measurer FAIL_REAL (ɭ) / type classifier unbuilt (clicks) — CPU rebuilds owed, no LAN slot proposed this window |

No candidate is READY outright: KA-VEL2 is measurement-only and
its Stage-0 census/pin/SHAs are exactly the §2.2 worker counts;
everything training-bearing is gated behind a freeze or a
measurer pass, per AGENTS.md.

## NOT verified (explicit)

- Snapwre Q/QW/CH/KW counts, speakers and rows (pool
  BLOCKED-absent locally; script verified only on the synthetic
  fixture, parquet branch unexecuted); A1–A8 freeze items;
  inherited TH/TS/TZ/PH granularity (A8).
- KA-VEL2: clusters=20 and paired n=34 derivations from raw
  per-token dumps (dumps absent from this checkout; bootstrap
  summaries reproduce prep2 exactly, §2.1); VE1 remainder and
  VE2 yield/pin/channel tiers; FS0/D500/D1000 SHAs; ρ/ICC.
  Power table verified only as planning arithmetic.
- X3/X4/X1/X2 instrument builds; kab licence field and URL
  (LICENCE-GAP-URL-UNREAD, §5); VE2 terms beyond the REGISTRY
  mirror-tagged conditional status. No worker contacted, no
  pool built, no generation or training run — every number
  above is a cited in-repo receipt, a labelled local recompute,
  or explicitly UNVERIFIED/BLOCKED-absent.
