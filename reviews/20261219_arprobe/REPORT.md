# Arabic precondition tracks P1 (licence) + P4 (probe STIT revalidation) — 2026-12-19 (CPU-only subagent report)

**Question.** Per `reviews/20261219_arprep/REPORT.md` §1/§4: (P4) recompute
STIT-grade AUC + balanced accuracy + recall/twin-FA with speaker-cluster
bootstrap CIs for the Kabyle-U6 probes `q|k, ħ|h, ʕ|ħ, sˤ|s` on CV17-ar
held-out speech **from the saved per-token scores** (no recogniser re-run),
at Kabyle-side frozen thresholds; state the codec tier status/cost and spec
the Arabic-fitted `sˤ|s` probe. (P1) capture the CV17-ar donor's licence
evidence (mirror revision `34f78a4…`) from network metadata only and write a
pinning receipt. **No GPU, no training, no queueing.**

**Method and evidence classes.** **MEASURED** = computed/read this session
(2026-12-19, dgx clock `sab 19 dic 2026, 04:22–04:29 UTC`) via ssh; every
worker Python job ran through `~/fable-upb-staging/cpu.sh` over scripts in
`/tmp` scratch, **removed and verified removed on dgx after use**
(`ls /tmp/arprobe*` → absent). **DOCUMENTED** = cited repo/worker record.
**HYPOTHESIS** = labelled extrapolation. Network downloads this session:
HF API/RAW text + Mozilla/MDC HTML pages from dgx under size caps
(§4) — no audio, no corpus, no listening.

**Verdict (read this first).**

> **P4 — Real→Real tier (CV17 held-out, frozen Kabyle threshold 0):**
> `q|k` **QUOTABLE**, `ʕ|ħ` **QUOTABLE**, `ħ|h` **PROVISIONAL** (point gates
> pass, but the twin-FA cluster CI grazes the 0.15 bound seed-sensitively —
> B=2000 upper 0.1483/0.1494/0.1505 across seeds, B=10000 refined 0.1490 —
> and word-initial plain `h` FA is 0.243 in-stratum), `sˤ|s` **REJECTED** at
> the frozen threshold (AUC 0.9118 but BA 0.8357, recall 0.7370). **Codec
> tier NOT DONE for all four pairs** (no roundtripped posteriors exist;
> §2.5 costed at ≈78 min CPU) — so even the two QUOTABLE cells are quotable
> on real speech only, provisionally for any codec/generation claim
> (precedent vocabulary: CODEC_CALIBRATED-not-done,
> `reviews/20261217_contrasts/REPORT.md` §1.4).
> **P1 licence OPEN (PARTIAL, improved):** mirror revision pinned MEASURED
> (live sha == build rev, fresh captures byte-identical to arprep's); a
> Mozilla statement that Common Voice is "a CC0 public dataset" was captured
> today (MDC FAQ page, §4.2), but **no CV17-version-specific licence text was
> present in any fetched text** — receipt in `LICENCE_RECEIPT.json`, owner
> commands ready (§4.4). The donor is **not** authoritative on this evidence.

---

## 1. P4 artifacts located and identity-checked (MEASURED today on dgx)

| artifact | path on dgx | today |
|---|---|---|
| saved posteriors | `~/fable-upb-staging/regression/ar_donor/u6/prereg/tokens.jsonl` | 17,265 rows, sha256 `efed54de…46946c`; pair counts and 196 speakers match `arprep/u6schema.json` exactly |
| scoring summary | `…/u6/prereg/summary.json` | sha256 `14f58c34…cce6`; `manifest_sha256` `f0888ec4…a614` **== sha256 of `prereg_set.jsonl`** (verified in-script) |
| U6 cells | `…/u6/prereg_cells.json` | sha256 `095cf8a8…ef9a` |
| Kabyle probes | `~/fable-upb-staging/regression/kab_acq/probe_L12_neutral/probe_*_L12.npz` | file sha256 == `summary.json` probe shas for all 4 pairs (`q|k 0b0b8bff…`, `ħ|h 8e019833…`, `ʕ|ħ 2821aae6…`, `sˤ|s 5b2a3cbe…` — the arprep §4.1 examples), all `usable_on_kabyle=true` |
| Kabyle calibration | `…/probe_L12_neutral/calibration.json` | sha256 `952d6a75…`; layer 12 prespecified, W0 centre±1, LDA fitted on Kabyle **train** speakers (3,000 utts), held-out AUCs: q\|k 1.000, ħ\|h 0.974, ʕ\|ħ 0.998, sˤ\|s 0.928 |
| STIT registry thresholds | `…/validate/registry_<pair>.json` | pooled (`*`) cells, `threshold` = Youden on Kabyle held-out tokens; n marked/plain cross-checked against `calibration.json` n_eval in-script |

Consistency checks executed in-script (`inventory` block of `results.json`):
`judged_marked == (score > 0)` on **17,265/17,265 rows** (0 mismatches);
**0 exact-duplicate rows**; `source` field vs item-prefix source mapping
agrees on all rows (0 disagreements). **Regression gate PASS:** recomputed
recall/FA at thr=0 reproduce `summary.json` cells and `prereg_cells.json`
rates with max abs diff **0.0004** (their 3-decimal rounding). The file
schema has no token index (keys: pair/phone/member/position/speaker/source/
item/score/judged_marked/recognised/geminate), so duplicate *tokens* (same
phone twice in one item at the same coarse position) cannot be audited
beyond exact-row duplicates — stated as a schema limit (§5).

**Population (primary).** CV17 held-out items only (`item` startswith
`common_voice_ar_`; 1,500 items / 195 speakers in `prereg_set.jsonl`, audio
present 1,500/1,500 MEASURED). FLEURS rows (250 items, 1 speaker, audio
absent 250/250 on dgx MEASURED) are **excluded from every cluster claim** —
a speaker-cluster bootstrap over one speaker is degenerate; the exploratory
token file is likewise excluded. `VALID_POS` for all four tasked pairs is
`["*"]` (pooled positions, `ar_probe_score.py` read today), so no position
filtering applies to the primary cells; per-position cells are diagnostics.

## 2. P4 method: thresholds, gates, bootstrap

- **Primary threshold = 0.0**, the Kabyle LDA decision boundary
  (`score = ((v−mu)/sd)·w + b > 0`; `mu/sd/w/b` fitted by `kab_probe.lda`
  on Kabyle train speakers only). This is the pre-registered U6 operating
  point (`PREREG_U6_label_accuracy.md`, read today: "judged marked = LDA
  score > 0… No probe is refitted on Arabic. No threshold is tuned.") and
  the exact rule that produced the saved `judged_marked` flags.
- **Sensitivity threshold = STIT-registry pooled Youden**, fitted-device on
  Kabyle held-out tokens only (`contrast.validate` cell `*`):
  q|k −4.37375, ħ|h −0.40829, ʕ|ħ −4.40540, sˤ|s −0.72838. Frozen before
  Arabic scoring; never fitted on Arabic.
- **Diagnostic only:** Arabic speaker-hash-half Youden transfer
  (`sha256("identity-calib:"+speaker)%2`, `identity_calib.half`) both ways,
  reported in `results.json` but **never** used for a verdict.
- **Gates (pre-existing, applied uniformly):** `identity_calib.py:32`
  (AUC ≥ 0.90, BA ≥ 0.85, ≥20 tokens/class/half) and U6 prereg
  (hit/recall ≥ 0.80, twin FA ≤ 0.15, ≥20 tokens, ≥5 speakers/class).
  Verdict rule implemented in-script: **QUOTABLE (Real→Real)** iff all
  point gates pass **and** every cluster-CI bound passes (AUC-lo ≥ 0.90,
  BA-lo ≥ 0.85, recall-lo ≥ 0.80, FA-hi ≤ 0.15) **and** BA@0 ≥ 0.85 in both
  speaker halves; **PROVISIONAL** iff point gates pass but a CI bound or a
  half fails; **REJECTED** iff any point gate fails at thr=0.
- **CIs:** speaker-cluster bootstrap, B=2,000, seed 12345/pair, resampling
  the pair's speaker union with replacement (pt-nasal precedent form,
  `reviews/20261217_ptnasal/bootstrap_ci.py`); percentile 2.5/97.5 with that
  script's index convention. `auc`/`best_threshold`/`pct_ci` are verbatim
  ports (unit selftest PASS locally and on dgx). Runtime MEASURED: **12 s**
  wall via `cpu.sh` for all four pairs incl. the permutation null.
- **Confound check:** within-position label-permutation null (STIT
  `shuffled` form, B=500, seed 2): null means 0.503–0.524, p99 ≤ 0.561 for
  all pairs vs observed AUCs 0.912–0.998 — no context-confounded pooled AUC
  (all pass the STIT `max_null_mean ≤ 0.55` reading).

## 3. P4 results (MEASURED, CV17 held-out, thr=0 primary)

| pair | n marked/plain (speakers) | AUC [95% CI] | BA@0 [CI] | recall [CI] | twin FA [CI] | verdict |
|---|---|---|---|---|---|---|
| q\|k | 872/996 (162/160) | 0.9910 [0.9817, 0.9974] | 0.9514 [0.9248, 0.9731] | 0.9128 [0.8595, 0.9556] | 0.0100 [0.0044, 0.0170] | **QUOTABLE (Real→Real)** |
| ħ\|h | 682/1071 (157/157) | 0.9904 [0.9861, 0.9938] | 0.9320 [0.9169, 0.9455] | 0.9853 [0.9746, 0.9941] | 0.1214 [0.0962, 0.1483] | **PROVISIONAL** |
| ʕ\|ħ | 1162/682 (175/157) | 0.9983 [0.9970, 0.9993] | 0.9825 [0.9764, 0.9882] | 0.9768 [0.9673, 0.9855] | 0.0117 [0.0043, 0.0208] | **QUOTABLE (Real→Real)** |
| sˤ\|s | 327/747 (117/163) | 0.9118 [0.8869, 0.9336] | 0.8357 [0.8026, 0.8666] | 0.7370 [0.6756, 0.7913] | 0.0656 [0.0488, 0.0846] | **REJECTED** |

**Per-pair reading.**

- **q|k — QUOTABLE (Real→Real).** Every bound clears its gate with margin;
  halves BA@0 0.959/0.945 (AUC 0.995/0.987); registry-thr sensitivity
  *improves* BA to 0.9599 (recall 0.9438, FA 0.0241); Arabic-half transfer
  diagnostic 0.942/0.971. Marked misses are mostly recognised `k` (60/76)
  — ordinary confusions, no dialect-pattern stratum. Seed sensitivity
  (777, 20261219) leaves all bounds on the same side of their gates.
- **ʕ|ħ — QUOTABLE (Real→Real).** Strongest cell (AUC CI-lo 0.9970); halves
  BA@0 0.978/0.987; registry thr BA 0.9863. No fragility found.
- **ħ|h — PROVISIONAL.** Point gates pass (script's `suggested_verdict`
  field reads QUOTABLE at the primary seed) but the FA CI upper bound
  **grazes 0.15 within Monte-Carlo error**: B=2000 FA-hi = 0.1483
  (seed 12345), 0.1494 (seed 777), **0.1505 (seed 20261219)**; B=10,000
  refined hi = **0.1490** (all MEASURED, `seed*_summary.csv`,
  `b10000_summary.csv`). Additionally the pooled claim hides a stratum
  failure: word-**initial** plain `h` FA = **0.243** (57/235; medial 0.061,
  final 0.141; in-stratum BA 0.869 still >0.85, AUC 0.979), and FA tokens
  are recognised `h` in 105/130 cases (probe, not recogniser, drives the
  error). Downgrade rationale, stated openly: a verdict that flips with
  bootstrap seed at the stated B is not quotable without qualification.
  Usable form: pooled ħ|h recall/FA as a **diagnostic with position
  stratification** (or initial-`h` excluded); an Arabic-fitted threshold
  diagnostic (pooled Youden +4.04) would cut FA to 0.035–0.064 in transfer
  halves, but that is an Arabic-fitted operating point — a different claim
  (§2.6-style refit), not this transfer verdict.
- **sˤ|s — REJECTED (at frozen thr=0; the U6 INCONCLUSIVE stands, now with
  STIT-grade numbers).** AUC point 0.9118 clears 0.90 but its CI-lo 0.8869
  does not; BA@0 0.8357 < 0.85 and recall 0.7370 < 0.80 fail outright.
  Sensitivity does not rescue it: Kabyle-registry thr BA 0.8481 / recall
  0.7859 still fail; Arabic-half transfer is inconsistent (BA 0.827,
  FA 0.072 one way; BA 0.850, **FA 0.188** the other; half-1 AUC 0.896) —
  a threshold move alone is not the fix. Marked misses are recognised `s`
  in 80/86 cases (recogniser has no `sˤ` token; Kabyle probe trained on
  only 129 marked tokens, held-out AUC 0.928 DOCUMENTED
  `calibration.json`). Word-final marked recall is 0.417 (10/24, small-n
  diagnostic). Every ˤ-marking claim via this probe stays unquotable until
  an Arabic-fitted probe passes (§3.4).

### 3.1 Codec tier: NOT DONE — exact cost to produce

No codec-roundtripped Arabic posteriors exist: searched dgx
`regression/ar_donor/**` and the donor tree for `*codec*`/`*roundtrip*`/
`roundtripped.jsonl` — **empty** (MEASURED). Cost from measured precedents
(DOCUMENTED rates, linear extrapolation labelled HYPOTHESIS):

- Mimi roundtrip, CPU: PT precedent 100 files / 3m27s = 2.07 s/file on dgx2
  (`reviews/20261218_ptnasal/REPORT.md` §2.4, `codec_ceiling.py` step 1,
  `--device cpu`, foundation `english24l`). For the 1,500 CV files:
  **≈52 min**.
- Rescore roundtripped wavs with unchanged `ar_probe_score.py`: measured
  prereg wall 1,750 items ≈ 30.6 min (file timestamps, arprep §4.2) →
  1,500 items **≈26 min**.
- Recompute (this script): MEASURED 12 s. **Total ≈78 min CPU (≈1.3 h),
  0 GPU-h — HYPOTHESIS by linear scaling.** Gate form (PT precedent):
  Real→Codec at frozen thr=0, PASS iff AUC drop ≤ 0.05 (stated tolerance)
  and point gates (BA ≥ 0.85, recall ≥ 0.80, FA ≤ 0.15) still met.
  Tooling verified present on dgx today: `codec_ceiling.py` sha256
  `68597509…` **== repo copy**; foundation `english24l` present; pocket /
  phoneme roots present. **Pitfall:** the tool's `--device` default is
  `cuda` — CPU-only execution must pass `--device cpu` explicitly.

```bash
# dgx, via cpu.sh, /tmp scratch only (coordinator/ephemeral; NOT run here):
# 1) CV-only manifest (FLEURS audio is absent on dgx; primary is CV anyway):
python3 -c "import json; rows=[json.loads(l) for l in open('/home/gabriele/fable-upb-staging/regression/ar_donor/u6/prereg_set.jsonl')]; open('/tmp/arprobe_codec/cv1500.jsonl','w').write('\n'.join(json.dumps(r,ensure_ascii=False) for r in rows if r['source']=='cv17-test'))"  # 1500 rows
# 2) Mimi roundtrip (CPU):
~/fable-upb-staging/cpu.sh ~/upb/experiments/prosody/codec_ceiling.py \
  --manifest /tmp/arprobe_codec/cv1500.jsonl --out-dir /tmp/arprobe_codec/roundtrip \
  --model-dir ~/upb-runtime/foundation/english24l \
  --pocket-root ~/upb-remote-evacuation-20261129/upb-pocket-tts \
  --phoneme-root ~/upb-remote-evacuation-20261129/upb-remote --device cpu --limit 0
# 3) Re-score with the unchanged Kabyle probes (schema compatibility of
#    roundtripped.jsonl with ar_probe_score.py inputs is NOT VERIFIED -
#    read the first output files, per one-entry-first rule):
~/fable-upb-staging/cpu.sh ~/fable-upb-staging/regression/ar_donor/ar_probe_score.py \
  /tmp/arprobe_codec/roundtrip/roundtripped.jsonl /tmp/arprobe_codec/scored --threads 5
# 4) Recompute on codec tokens (point arprobe_recompute.py paths at step-3
#    tokens; compare AUC vs the Real table above, drop tolerance 0.05).
```

### 3.2 Arabic-fitted `sˤ|s` probe — spec only (data MEASURED today)

Refit, not re-read. Independent recount (`arprobe_scounts.py`, stit
`expected_phones` segmentation, `manifests_g2p_v2`, sha-recorded in
`scounts.json`) — all s/sˤ label tokens carry OK flags (eligible == label):

| manifest | rows / speakers | eligible sˤ / s | rows with eligible | speakers (marked/plain) |
|---|---|---|---|---|
| `ar_train_full` | 45,693 / 657 | 8,901 / 26,060 | 24,167 | 462 / 590 |
| `ar_train_k1match` | 8,421 / 657 | 1,519 / 4,350 | 4,192 | 460 / 590 |
| `ar_heldout_all` (report pool) | 2,900 / 200 | 511 / 1,474 | 1,446 | 147 / 189 |

Speaker disjointness **MEASURED 0 overlap** train_full/k1match vs
`ar_heldout_all` and vs prereg-set speakers. Protocol: neutral CTC timing
(sˤ aligned as `s`), L12 centre±1 features, `kab_probe.lda` (λ=1.0) fitted
on a speaker-disjoint **train subset** (e.g. hashed ≤3,000-utt cap over
k1match eligible rows, kab_probe precedent); Youden threshold locked on a
**second, disjoint train-speaker set**; read once on the held-out 200
speakers with this report's gates + speaker-cluster CIs; codec tier (§3.1)
only after a Real→Real pass. **CPU cost (HYPOTHESIS from the measured
1,750-items/30.6-min rate):** extraction 3,000 utts ≈52 min (all-k1match
eligible 4,192 rows ≈73 min) + held-out rescore 1,500 ≈26 min +
fit/recompute minutes ≈ **1.3–1.7 h CPU, 0 GPU-h**. Caveat carried: labels
are orthographic G2P; the probe would certify acoustic separability of
ص-labelled vs س-labelled tokens in CV17-ar voices, not MSA correctness
under dialect realisation (the original U6 ambiguity, §3 `sˤ|s` misses).

---

## 4. P1 licence capture (network metadata only, from dgx, today)

Fresh bounded captures (curl `-m 20`, size caps; JSON/text/HTML only).
Hashes below are sha256 of the files saved in this directory; the two HF
API captures are **byte-identical to arprep's** (same shas), confirming
stability since arprep §1.3.

| capture | bytes | sha256 (prefix) | licence evidence |
|---|---|---|---|
| `hf_fixie_api_20261219.json` (mirror API) | 424,162 | `555c02ac…` | **none** — cardData `[configs, dataset_info]`; 0×`licen`, 0×`cc0` |
| `fixie_README_34f78a4.md` (raw @ build rev) | 61,682 | `7582d102…` | **none** — auto-generated dataset_info YAML only, no prose |
| `hf_moz_api_20261219.json` (Mozilla API) | 751 | `af8d931f…` | **none** — cardData `[task_categories]` |
| `moz_README_11dc883.md` (raw @ stub rev) | 414 | `aa0a0725…` | **none** — Data-Collective stub; raw/main identical (same sha) |
| `moz_commits.json` (commits API) | 547 | `df1c2193…` | Mozilla HF repo has **only two Oct-2025 commits** — no earlier licence-bearing revision exists there |
| `mdc_faq.html` (Mozilla Data Collective FAQ) | 40,715 | `b0bbdbed…` | **one generic Mozilla sentence** (below); body: CV exclusively on MDC under "new terms" |
| `mdc_datasets.html` (MDC listing) | 413,643 | `371a1447…` | **no `17.0` anywhere** (0 hits); current CV listings are Scripted Speech 28.0 |
| `cv_faq_shell.html` (commonvoice.mozilla.org/en/faq) | 10,336 | `7415d81e…` | **none** — JS app shell (byte-identical for /en/datasets) |
| `hf_search_cv17.json` (HF search API) | 63,648 | `d64d59d2…` | corroborating only (below) |

**The one Mozilla licence statement captured (verbatim, MDC FAQ page
footer/about text):**

> "We have dual roots in two Mozilla projects - Common Voice, a CC0 public
> dataset to help tech speak your language - and the Data Futures Lab…"

Scope limit, stated plainly: this attests **Common Voice (generic)** as CC0
in Mozilla's own words. It is **not** CV17.0-version-specific licence text,
and the same page says current availability is MDC-exclusively under new
terms. Third-party HF mirrors tagging `license:cc0-1.0` (11 of 105 search
results: fsicoli, Moosieus, argmaxinc ×3, malaysia-ai, grandhigh, mikelalda,
Snagy22000, 0x3, quinnlue — MEASURED tags in `hf_search_cv17.json`) are
**non-authoritative for this donor**: fixie-ai and mozilla-foundation both
carry no licence tag, and borrowing a stranger's tag would be provenance
laundering. Web-search tool failed again this session (cancelled, as in
arprep) — recorded, no substitute claim. A Zenodo API search attempt
returned unrelated records (documented in session log; not pursued).

**Receipt:** `LICENCE_RECEIPT.json` (sha256 `291709ef…`) pins mirror rev
`34f78a43893414e7b6e271ba94c1d5e05f18b239` (= build rev = HEAD rev today,
gated=false; ar splits 28,369/10,470/10,480), stub rev
`11dc88355e899d1bf2df74f01b904a8544a17b33`, every capture's bytes+sha256,
capture date 2026-12-19, and `licence_text_sha256: NOT CAPTURED`.

### 4.1 P1 verdict: OPEN

Revision/counts pinned MEASURED; **CV17-specific licence text outstanding**.
Same consequence as arprep/Neon #11: no authoritative upgrade on mirror
provenance alone. Improved vs arprep only in that a Mozilla-authored
generic CC0 statement is now captured with hash, and the Mozilla HF
history avenue is definitively closed (stub-only).

### 4.2 Exact owner commands to close (egress was NOT blocked; the text is not on the public pages fetched)

```bash
# 1) Re-confirm mirror revision + capture hashes (dgx, metadata only):
ssh dgx 'curl -s -m 20 https://huggingface.co/api/datasets/fixie-ai/common_voice_17_0 \
  | python3 -c "import json,sys,hashlib; b=sys.stdin.buffer.read(); d=json.loads(b); print(d[\"sha\"], d[\"gated\"], list(d.get(\"cardData\",{})), hashlib.sha256(b).hexdigest())"'
# expect: 34f78a43893414e7b6e271ba94c1d5e05f18b239 False ['configs','dataset_info'] 555c02ac…

# 2) Browser (owner account): Mozilla Data Collective -> Common Voice 17.0 (Arabic)
#    -> record verbatim: dataset URL, version label, licence name + terms URL/text,
#    download date; save the terms page (PDF/HTML + sha256) into the dataset receipt.
#    If MDC offers only a newer version (28.0 listings seen today), record that
#    fact and capture the version/date the CV17 terms were issued from Mozilla's
#    release record instead - do not substitute the v28 terms for CV17.
#    This is the ONLY step that can close the licence leg.

# 3) Text-only clip cross-check (owner downloads ONLY the CV17-ar TSV metadata
#    archives - no audio - then on dgx compare TSV clip filenames against the
#    donor pool filenames; expected: pool ⊇ TSV validated clips minus the
#    documented G2P rejects, arprep §1.2).
```

Fallback unchanged (Neon #11 via arprep §1.4): label any ar run
`DIAGNOSTIC_NON_AUTHORITATIVE`, or re-source from FLEURS `ar_eg` (CC-BY-4.0)
with its dialect caveats.

---

## 5. NOT verified (explicit)

- **Codec tier for all four pairs** (no roundtripped posteriors exist;
  §3.1 spec unexecuted; roundtripped-manifest schema compatibility with
  `ar_probe_score.py` assumed, to be read on first execution).
- **CV17-specific licence text** (§4): generic Mozilla CC0 sentence
  captured; version-specific terms, MDC-as-of-download terms, and TSV-level
  clip cross-check outstanding. Donor authoritative status NOT established.
- **ħ|h pooled verdict robustness** beyond the executed seed/B sensitivity
  (primary B=2,000 seed 12345; refined B=10,000 same seed). Per-position
  cells are diagnostics, not separately gated verdicts.
- **Alignment coverage from saved tokens:** tokens file is post-abstention;
  upstream abstention counters are absent from `summary.json` stats
  (only items/tokens keys present — consistent with zero abstentions but
  not a coverage denominator). Expected-phone denominator NOT recomputed.
- **Duplicate-token audit** beyond exact-row duplicates (no token index in
  schema, §1).
- **FLEURS cells:** excluded (1 speaker, audio absent on dgx); no FLEURS
  claim is made or denied here.
- **STIT worker-pin equivalence:** threshold/registry semantics read from
  the dgx-deployed copies (`stit-integration` + `stit_06ba2d8` evidence
  copy); no byte-identity claim vs the coordinator's STIT pin revision.
- **Arabic-fitted `sˤ` outcome** (spec only, §3.2; costs are extrapolations
  from measured rates, labelled HYPOTHESIS).
- No listening; no audio downloaded or played (scores/manifests/metadata
  only; parquet `path` column was arprep's, not re-read here).

## Appendix — files in this directory + commands used

| file | what |
|---|---|
| `REPORT.md` | this report |
| `LICENCE_RECEIPT.json` | P1 receipt (rev shas, capture hashes, status OPEN) |
| `arprobe_recompute.py` → `results.json`, `summary.csv`, `halves.csv`, `positions.csv` | P4 recompute (dgx via `cpu.sh`, 12 s) |
| `seed777_summary.csv`, `seed20261219_summary.csv`, `b10000_summary.csv` | bootstrap seed/B sensitivity runs (ħ\|h FA-hi) |
| `arprobe_scounts.py` → `scounts.json` | sˤ/s eligible-token + speaker-disjointness recount |
| `hf_fixie_api_20261219.json`, `hf_moz_api_20261219.json`, `fixie_README_34f78a4.md`, `moz_README_11dc883.md`, `moz_commits.json`, `mdc_faq.html`, `mdc_home.html`, `mdc_datasets.html`, `cv_faq_shell.html`, `hf_search_cv17.json`, `capture_date.txt` | P1 captures from dgx (hashes in §4 table / receipt) |

Commands: dgx read-only inventories (`ls/sha256sum/cat/head/find/grep`);
`cpu.sh` runs of `--selftest` (PASS), `arprobe_recompute.py` (×4:
primary + 2 seeds + B=10000), `arprobe_scounts.py`; bounded curls (§4 URLs,
`-m 20` + `--max-filesize`); `scp` of scripts/outputs to/from `/tmp`.
Local reads: arprep REPORT §1/§4 + `u6schema.json` + HF JSONs;
`identity_calib.py`; `reviews/20261217_ptnasal/{bootstrap_ci,REPORT}.py/md`;
`reviews/20261218_ptnasal/REPORT.md` §2.4 + appendix;
`reviews/20261217_contrasts/REPORT.md` §1.4; dgx `ar_probe_score.py`,
`ar_u6_cells.py`, `PREREG_U6_label_accuracy.md`, `kab_probe.py` (lda),
STIT `contrast.py` (evidence copy). Worker writes after cleanup: **none**
(`ls /tmp/arprobe*` empty). Nothing committed; no edits outside this
directory. New measurement code (`arprobe_recompute.py`,
`arprobe_scounts.py`) is this subagent's — **PROVISIONAL** pending the
independent review the policy requires; its pure cores are selftested and
its headline rates reproduce the U6 records exactly (regression gate, §1).
