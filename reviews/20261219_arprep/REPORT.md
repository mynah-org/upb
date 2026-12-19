# Arabic (ar) step-4 CPU preconditions P1–P4 — closure pass (0 GPU-h) — 2026-12-19 (CPU-only subagent report)

**Question.** Close, on CPU only, the Arabic step-4 preconditions left open by
`reviews/20261218_fourthprep/REPORT.md` (P1–P4, its §6 skeleton) and
strengthened by `reviews/20261218_arflr2/REPORT.md` (floor PASS on the full
written pool) and Neon #11 Q1 (`reviews/20261218_neon11/`, HOLD all step-4
Arabic GPU runs, even diagnostic): (1) CV17-ar provenance pinning, (2) dgx2
symmetry-gap minimal subset, (3) `ar_g2p_v2` verification + vowel-policy
decision point, (4) Kabyle-U6 probe STIT re-validation path, (5) updated
P0–P4 checklist + revised screen cost. **This is prep only: no GPU, no
training, no queueing. Step-4 GPU remains HELD.**

**Method and evidence classes.** **MEASURED** = computed/read this session
(2026-12-19 ~02:58 UTC both workers, `date -u` read on each) read-only on
dgx/dgx2 via ssh; every worker Python job ran through
`~/fable-upb-staging/cpu.sh` (the `$STAGE` root; CUDA hidden, nice, memory
capped) over scripts in `/tmp` scratch, **removed and verified removed on
both workers after use**. **DOCUMENTED** = cited repo/worker record.
**HYPOTHESIS** = labelled estimate. **NOT VERIFIED** = §6. Licence claims
carry their source; the only downloads this session were HF metadata JSON
(424,162 B + 751 B, §1.3) and two Mozilla web pages (§1.4) — no audio, no
corpus, no listening.

**Verdict (read this first).**

> **P1 licence PARTIAL** — revision, example counts and clip-id mapping are
> pinned MEASURED (§1: live mirror sha == build rev; 99.91 % present-shard
> clip mapping, deficits reconciled to the G2P-reject counts); the CC0
> licence *text* is still outstanding (neither HF card carries a licence
> field today, MEASURED) — owner capture commands in §1.4. **P2 DONE in
> gate form** (arflr2 primary PASS incl. speaker-cluster CIs), Neon
> strengthenings (preregistered speaker-capped panel, consonant-skeleton
> diagnostic) OPEN but now costed, with post-hoc capped descriptives all
> ≤0.30 (§5). **P3 OPEN** — minimal symmetric set quantified exactly
> (missing 11,019 files / 3,488 MB for K∪F198 + v2 manifests, §2; the
> written-pool donor option needs 14,288 further files). **P4 OPEN** —
> re-validation is cheap: per-token scores+speakers are saved (§4), so
> AUC/BA + cluster CIs recompute without a recogniser re-run; codec tier
> and the Arabic-fitted `sˤ|s` probe remain to build. **P0 OPEN** — no
> both-seeds-clean step-3 parent exists (§5); Neon #11 HOLD stands.

---

## 1. Provenance pinning (CV17-ar donor is mirror-only provenance)

### 1.1 Local chain (MEASURED today on dgx)

Donor tree `~/disk/ft-audio/ar_donor_20261204/` (15 GB, 49,297 wavs under
`wav/cv17/`; `pool_cv_before.jsonl` 49,297 rows). Build provenance:

- `~/fable-upb-staging/regression/ar_donor/fetch_cv.sh` (sha256
  `7a5c9d47…3955`): downloads test shards 1–7 + validation 0–7 (+ MASC
  metadata) from `fixie-ai/common_voice_17_0` at revision
  `R=34f78a43893414e7b6e271ba94c1d5e05f18b239`, no token; `fetch_cv.log`
  records every shard size + `FETCH_DONE`.
- `ar_build.py` lines 4, 33–41, 62, 80, 87, 92 (read today): consumes the
  mirror parquets (train from `~/ft/data/ar_a0/cv_ar_train_*.parquet`,
  test shard 0 from `~/ft/data/ar_a1/`, test 1–7 + validation 0–7 from
  `raw/cv17_ar/`), reads columns
  `[client_id, path, audio, sentence, gender, accent, age]`, decodes mp3
  bytes at native rate to mono PCM16 `wav/cv17/<stem>.wav`, sets
  `filename = Path(path).stem`, `speaker = "ar-" + sha1(client_id)[:12]`,
  `audio_sha1 = sha1(mp3 bytes)`. **Raw `client_id` is never stored** in
  pool/manifests (hashed speaker only) — consistent with Mozilla's
  "do not try to identify speakers" gate (DOCUMENTED `arabic_donor.md` §1).
- `build_stats.json` seen-counts reconcile *exactly* with the mirror
  card's ar example counts (recomputed this session): train
  3547 + 3546×7 = **28,369**, validation 1309×6 + 1308×2 = **10,470**,
  test 1310×8 = **10,480**. Kept/rejected per shard in the same file.
- **Gap (MEASURED absence):** the train parquets (8) and test-shard-0
  parquet the build consumed are **no longer on dgx** — `~/ft/data/ar_a0`
  and `~/ft/data/ar_a1` do not exist (`~/ft/` now holds
  `final_es/final_it_v2/final_pl/sejm26_pl` only), and `find ~/disk
  -name "cv_ar_train*.parquet"` is empty. `raw/cv17_ar/` retains test
  1–7 + validation 0–7 (523 MB) + `README_fixie.md`. A from-scratch
  rebuild therefore needs a re-fetch of train+test0 from the pinned
  mirror revision (egress MEASURED OK, §1.3; exact URLs are in
  `fetch_cv.sh`'s pattern — **not executed this session**, no corpora
  downloaded per tasking). The durable artifacts are the decoded wavs +
  pool/manifests, which are complete (0 missing audio paths, §3 recount).

### 1.2 Clip IDs map to public CV17 releases (MEASURED for present shards)

Local `filename` values are `common_voice_ar_<digits>` (recount: 0 rows
outside the pattern, 0 duplicate filenames over all 8 manifests, §3).
Direct check this session (`arprep_parquet.py`, reads only the parquet
`path` column — no audio bytes, no `client_id` values printed): the 15
present shards carry 19,640 distinct path stems
(`…/common_voice_ar_<id>.mp3`), of which **19,623 (99.91 %) appear in the
local pool**; the 17 absent stems reconcile shard-by-shard with
`build_stats.json` G2P-reject counts (test deficits 1,2,1,3,1,2,5 =
15; validation deficits 1+1 = 2). Parquet schema (validation shard):
`[client_id, path, audio, sentence, up_votes, down_votes, age, gender,
accent, locale, segment, variant, continuation]` — the same feature list
as the mirror card (§1.3). **Answer to the tasked question: yes — local
clip filenames are the public CV17 clip filenames (stem-for-stem) for the
15 directly-checked shards (19,623/19,640, remainder = documented G2P
rejects).** For train + test-shard-0 the mapping is DOCUMENTED-inferred
(same builder code path, `ar_build.py:80`; seen-counts exact, §1.1) but
**not directly re-read** (parquets absent) — NOT VERIFIED by direct read.

### 1.3 Network egress + HF metadata (MEASURED today from dgx)

Exactly **one** bounded HEAD test, then two bounded metadata GETs
(`curl -m 20 --max-filesize 5000000`, JSON only, parsed locally):

```
curl -sI -m 10 https://huggingface.co/datasets/fixie-ai/common_voice_17_0
→ HTTP/2 200 (content-length 1,624,714 is the page size; HEAD downloads no body)
GET /api/datasets/fixie-ai/common_voice_17_0            → 200, 424,162 B
GET /api/datasets/mozilla-foundation/common_voice_17_0  → 200, 751 B
```

| repo | sha (HEAD rev) | gated | card licence | ar content |
|---|---|---|---|---|
| `fixie-ai/common_voice_17_0` | `34f78a43893414e7b6e271ba94c1d5e05f18b239` | false | **none** (cardData = dataset_info only; local `README_fixie.md` grep `licen` = empty) | 24 parquets; ar splits train 28,369 / validation 10,470 / test 10,480 |
| `mozilla-foundation/common_voice_17_0` | `11dc88355e899d1bf2df74f01b904a8544a17b33` | false | **none** (cardData = task_categories only) | 2 siblings (stub); description: *"Effective October 2025, Mozilla Common Voice datasets are now exclusively available through Mozilla Data Collective"* (full JSONs saved: `hf_fixie_api.json`, `hf_moz_api.json`) |

The mirror HEAD sha **equals the build revision** in `fetch_cv.sh` /
`ar_build.py` — the exact source parquets remain publicly addressable
today. (A dev-machine fetch of the current Mozilla HF `README.md` raw
returns the same Data-Collective stub text; quoted in §1.4.)

### 1.4 Licence status: CC0 claim still DOCUMENTED-ONLY (owner capture owed)

- **CC0-1.0 (DOCUMENTED-ONLY, source: `overnight/arabic_donor.md` §1 —
  "Mozilla Common Voice releases are CC0; HF copies tagged cc0-1.0; the
  mirror card states no licence field").** Today's MEASURED state (§1.3)
  confirms the last clause and extends it: the *Mozilla* HF card today
  also carries no licence field and no data files. Mozilla's
  Data Collective FAQ (fetched this session,
  `community.mozilladatacollective.com/faq-can-i-get-…`) states CV is
  exclusively on MDC for consent-governance reasons and contains **no
  licence text**; `commonvoice.mozilla.org/en/faq` fetched as a JS shell
  with no static licence text. The web-search tool failed twice this
  session (cancelled) — recorded honestly, no substitute claim made.
- **Consequence (Neon #11 P1.3):** until the licence text is captured
  from Mozilla's original CV17 release terms, the donor must not be
  upgraded to authoritative on mirror provenance alone. Receipt draft:

| receipt field | value today | status |
|---|---|---|
| name | Common Voice 17.0, Arabic (`ar`) | pinned (mirror card config) |
| URL | `https://huggingface.co/datasets/fixie-ai/common_voice_17_0` (mirror); Mozilla original now MDC-only | pinned mirror; Mozilla URL is the MDC dataset page (owner to record exact URL at capture) |
| revision | `34f78a43893414e7b6e271ba94c1d5e05f18b239` (== build rev == HEAD rev today) | **pinned MEASURED** |
| licence | CC0-1.0 **claimed** | **OPEN** — capture below |
| splits | train 28,369 / validation 10,470 / test 10,480 (card == build seen, §1.1) | pinned MEASURED |
| selection | `ar_split.py` + `split_stats.json` (speaker-disjoint held-out 200; k1match ≤80/spk, 10.0 h) | DOCUMENTED on disk |
| transforms | mp3 → native-rate PCM16 wav; `ar_g2p` v1 labels → `manifests/`; `ar_g2p_v2` relabel → `manifests_g2p_v2/` (§3) | pinned MEASURED (code hashes §3) |

**Exact owner-side pinning commands (not run by this subagent):**

```bash
# 1) Re-confirm mirror revision (from dgx; metadata only, <1 MB):
ssh dgx 'curl -s -m 20 https://huggingface.co/api/datasets/fixie-ai/common_voice_17_0 \
  | python3 -c "import json,sys; d=json.load(sys.stdin); print(d[\"sha\"], d[\"gated\"], list(d.get(\"cardData\",{})))"'
# expect: 34f78a43893414e7b6e271ba94c1d5e05f18b239 False ['dataset_info', ...]  (no licence key)

# 2) Browser (owner account): Mozilla Data Collective → Common Voice 17.0 (ar)
#    → record verbatim: dataset URL, version label, licence name + terms URL/text,
#    download date; save terms page (PDF/HTML + sha256) into the dataset receipt.
#    This is the ONLY step that can close the licence leg.

# 3) Text-only clip cross-check (owner downloads ONLY the CV17-ar TSV metadata
#    archives from MDC — train/validation/test TSVs, no audio — then on dgx):
#    compare TSV clip filenames against manifests/pool_cv_before.jsonl `filename`
#    (pattern in arprep_parquet.py) and archive counts + sha256 in the receipt.
#    Expected: pool filenames ⊇ TSV validated clips minus documented G2P rejects (§1.2).
```

Fallback if the licence cannot be pinned (Neon #11): label any ar run
`DIAGNOSTIC_NON_AUTHORITATIVE` and exclude it from the promotable lineage,
or re-source the donor from FLEURS `ar_eg` (CC-BY-4.0, evidence (R)+(V) per
fourthprep §1.1) with its dialect-label caveats (fourthprep §2.2).

---

## 2. dgx2 symmetry gap — minimal subset (listed, NOT copied)

**Present state (MEASURED today).** dgx: donor 15 GB / 49,297 wavs, v1+v2
manifests, raw parquets, pool files. dgx2: `ar_donor_20261204/` = 718 MB /
**2,035 wavs**, v1 `manifests/` only — byte-identical to dgx v1
(sha256 equal today: `split_stats.json` `6793a546…`, `ar_train_k1match.jsonl`
`d08624e4…`), **no `manifests_g2p_v2/`**, no raw/pool/build files. Disk free:
dgx 658 GB, dgx2 713 GB — either sync option fits.

**Method.** On dgx (`arprep_symmetry.py` + `arprep_writtenpool.py` via
`cpu.sh`), file sets = distinct `audio` ∪ `prompt_audio` paths of each
manifest scope (v2 labels), bytes = on-disk sizes (0 missing on dgx);
dgx2 presence = basename list (2,035). Full per-file lists saved:
`needed_files.tsv` (12,550 rows), `written_files.tsv` (25,102 rows),
`dgx2_missing_union.tsv` (the §2 recommendation's missing list).

| scope | rows (spk) | distinct files | bytes on dgx | on dgx2 (files / MB) | **missing on dgx2 (files / MB)** |
|---|---:|---:|---:|---:|---:|
| K = `ar_train_k1match` v2 | 8,421 (657) | 10,814 | 3,411.6 | 77 / 20.6 | **10,737 / 3,391.0** |
| F193 = heldout primary | 193 (34) | 315 | 108.8 | 42 / 15.2 | **273 / 93.6** |
| F198 = heldout expanded | 198 (36) | 324 | 111.8 | 42 / 15.2 | **282 / 96.6** |
| E1227 = `ar_eval` v2 (ref) | 1,227 (200) | 1,570 | 525.5 | 450 / 156.7 | **1,120 / 368.8** |
| **UNION K ∪ F198 (recommendation)** | — | **11,138** | **3,523.4** | 119 | **11,019 / 3,487.6** |
| W = train_full v2 primary | 10,074 (159) | 16,462 | 4,642.5 | 1,532* | **14,930 / 4,243.5** |
| W-or-K union (ref) | — | 25,102 | 7,383.2 | 1,534* | **23,568 / 6,983.8** |

*W/K dgx2-have counts derived from `written_files.tsv` diff (present-list
intersection); W∩K overlap is only 2,174 files / 670.9 MB. Manifests:
whole `manifests_g2p_v2/` = 240,559,347 B (8 files); minimal screen needs
`ar_train_k1match.jsonl` (13,548,834 B) + `ar_eval.jsonl` (1,938,727 B) +
`ar_heldout_all.jsonl` (4,608,169 B) + `RELABEL_V2_REPORT.json` (9,040 B).

**Recommendation (coordinator executes; nothing copied this session).**
Minimal symmetric-screen copy ≈ **11,019 wav files / 3,488 MB + minimal
v2 manifests 20.1 MB (3,507.7 MB total; whole v2 dir 240.6 MB ⇒ 3,728.2 MB)**
under dgx2's idle-queue rules. **Caveat that
gates the choice:** this set is valid only for a *frozen* donor subset +
*frozen* eval panel. Under vowel-policy option (a) (§3) the donor draws
from W, of which **14,288 files / 3,971.6 MB lie outside K** — the K-only
set would then be insufficient (W-or-K missing = 23,568 files / 6,983.8 MB
+ F198 overlap ≈ already inside W∪K? F198 files are held-out test wavs,
disjoint from train scopes except prompt sharing — recompute the union
at copy time from the TSVs). Neon #11 prescribes the **full sync**
(47,262 missing files, ~14.3 GB by rounded `du` arithmetic — HYPOTHESIS
precision) which covers every vowel-policy branch and any re-subsampling
on dgx2. Decide vowel policy (§3) first, then sync once.

```bash
# Coordinator-only (dgx idle, no RUNNING entry from that tree); hash-verify after:
# minimal: rsync the dgx2_missing_union.tsv basenames from
#   dgx:~/disk/ft-audio/ar_donor_20261204/wav/cv17/ → dgx2 same path, plus
#   dgx:~/disk/ft-audio/ar_donor_20261204/manifests_g2p_v2/{ar_train_k1match,ar_eval,ar_heldout_all}.jsonl
# full (Neon #11 form): rsync -a dgx:~/disk/ft-audio/ar_donor_20261204/ dgx2:~/disk/ft-audio/ar_donor_20261204/
# then sha256sum spot-checks + recount (arprep_recount.py) on dgx2 must match §3.
```

Byte-identity of the 2,035 overlapping wavs was **not** hash-checked
(basename presence only) — NOT VERIFIED (§6).

---

## 3. `ar_g2p_v2` verification + vowel-policy decision point

### 3.1 Builder, relabel, review claim (MEASURED today)

- **Builder:** `~/fable-upb-staging/regression/ar_donor/ar_g2p_v2.py` on dgx,
  sha256 `73854420095a7202c3b300b6425b1341218fde98c4875b53930991d362bf1d17`
  — **byte-identical to the repo copy**
  `reviews/20261204_g2p_tables/kabar_v2/ar_g2p_v2.py` (same sha256,
  verified both sides today). Header (read today): "VERSION 2 …
  (2026-12-04, independent G2P review)", connected/pausal modes, dagger
  alif, tanween handling, article analysis; flag semantics at lines
  333–336 (`guessed` counts `vowel_guess`+`mater_guess`; `article_guess`
  excluded from `vowels=="written"`). **Executed today:**
  `cpu.sh ar_g2p_v2.py --selftest` → `SELFTEST PASS`, exit 0 (all
  connected/pausal/reject/article checks ok).
- **Relabel:** writer is the repo script
  `reviews/20261204_g2p_tables/kabar_v2/relabel_kabar_v2.py` (sha256
  `ef204fa1…077d`; read today: copies non-ar rows unchanged, rejects
  counted, per-manifest agreement + usable-target counts). No writer of
  `RELABEL_V2_REPORT.json` exists in dgx `ar_donor/*.py` (grep empty) —
  the relabel ran from the repo copy against staging modules. Output
  identity: dgx `manifests_g2p_v2/RELABEL_V2_REPORT.json` sha256
  `3a4ed4ab…10aa` **== repo `ar_RELABEL_V2_REPORT.json`** (9,040 B both).
  `manifests_g2p_v2_superseded_r1/` is a prior iteration (report sha
  `f887c41c…52f5`, differs) — **do not use**. Relabel facts (report):
  train_full 45,693 kept / 2 rejected, word agreement 0.7812;
  **usable target counts (q ħ ʕ sˤ dˤ tˤ ðˤ) identical v1↔v2 in every
  manifest** — consonant labels unchanged, only article/vowel handling.
- **Review artifact: NOT FOUND.** No `*review*` file in dgx `ar_donor/`;
  the only hits for "independent G2P review" are the v2 header itself.
  Status: header claim + selftest execution MEASURED; independent-review
  artifact **NOT VERIFIED** (Neon #11 P1 leg stays open). Two-build
  byte-equality of the relabel was not re-run (read-only session; spec:
  re-run `relabel_kabar_v2.py ar <newdir> manifests/ar_*.jsonl` on dgx via
  `cpu.sh` into `/tmp`, sha256-compare against `manifests_g2p_v2/` —
  deterministic pure-Python, minutes CPU HYPOTHESIS).

### 3.2 Independent recount (MEASURED today, `arprep_recount.py` via `cpu.sh`)

Tier definitions exactly as arflr/arflr2. All manifests: criteria
mismatches **0**, duplicate filenames **0**, off-pattern filenames **0**,
missing audio files **0**.

| manifest | rows / spk / h | primary (written) | strict | expanded |
|---|---|---|---|---|
| v1 `ar_eval` | 1,227 / 200 / 1.503 | **62** (31 spk) | 62 | 63 |
| **v2 `ar_eval`** | 1,227 / 200 / 1.503 | **60** (30 spk, 0.097 h) | 51 | 62 |
| v1 `ar_heldout_all` | 2,900 / 200 / 3.498 | 197 (36 spk) | 197 | 201 |
| **v2 `ar_heldout_all`** | 2,900 / 200 / 3.498 | **193** (34 spk, 0.300 h) | 160 | 198 |
| v1 `ar_train_full` | 45,695 / 657 / 53.503 | 10,356 (159 spk, 13.179 h) | 10,356 | 10,454 |
| **v2 `ar_train_full`** | 45,693 / 657 / 53.502 | **10,074** (159 spk, 12.858 h) | 8,855 | 10,361 |
| v1 `ar_train_k1match` | 8,421 / 657 / 10.005 | 778 (149 spk, 1.116 h) | 778 | 792 |
| **v2 `ar_train_k1match`** | 8,421 / 657 / 10.005 | **769** (148 spk, 1.105 h) | 670 | 790 |

Clarification of the tasked "193/1227": **193 is the heldout-pool primary
count (193/2,900); the eval-pool primary count is 60/1,227** (v2). Both
independently confirmed. v1→v2 primary losses (eval −2, heldout −4,
train_full −282 rows) are the stricter v2 `mater_guess` flagging
(arflr §1 names the two eval rows) — no vowels invented or repaired.

### 3.3 Vowel-policy decision point for the step-4 prereg (owner call)

Current labels guess unwritten short vowels (default `a`, flagged
`vowel_guess`; §3.1 header). Options, with MEASURED sizes:

- **(a) Written-subset donor.** From train_full: 10,074 rows / 12.858 h /
  159 speakers (v2 primary; top-speaker share within written rows 7.5 %,
  recount). DOCUMENTED skew (arabic_donor §7.1: mostly the 23 CV-train
  speakers, poetry/religious register) — primary-by-source split not
  re-derived this session. From k1match alone only 769 rows / 1.105 h —
  enough hours for a ~1 h R1-form donor but a *different* (small) pool;
  its target-token inventory was **not** computed (next command §5).
  Files on dgx2: W-or-K missing 23,568 / 6,983.8 MB (§2).
- **(b) Accept guessed vowels (current manifests, 77–95 % of rows).**
  Teaches default-`a` vowel labels; the arflr2 floor (§5) is explicitly
  *not* transferable to guessed-vowel panels. Neon #11 rejects this as a
  silent default. Admissible only as a declared diagnostic with vowel
  tokens masked from loss — a trainer change (new loss ⇒ Track S matched
  baseline first).
- **(c) Diacritiser pass.** **No diacritiser code exists** (grep
  `diacrit` over `ar_donor/*.py` + `kab_acq/*.py`: only the internal
  `diacritised_words` counter of *source* tashkeel, `ar_g2p_v2.py:147,313`).
  Cost from builder code: the rule-G2P relabel itself is deterministic
  pure Python (`sentence()` per row; 49k rows — wall time unrecorded,
  HYPOTHESIS minutes CPU; selftest instant MEASURED). Option (c)'s cost
  is therefore *not* compute: external-model licence audit + integration
  + accuracy evaluation against the 10,074-row written ground truth —
  HYPOTHESIS days-to-weeks human time, 0 GPU-h class, no measured
  precedent in-repo. **Recommendation (Neon #11 P1/P2): decide (a) vs (c)
  and record it BEFORE any donor build or dgx2 sync scope is fixed.**
  Dialect caveat carried: labels encode MSA; Egyptian-realisation
  mismatches (ظ/ذ→z) are DOCUMENTED (U6, §4) — CV17-ar mixed-dialect
  readers are the safer donor than FLEURS ar_eg.

---

## 4. Probe re-validation path (Kabyle U6 → STIT-grade)

### 4.1 Artifacts present and identity-checked (MEASURED today on dgx)

- **Weights:** `~/fable-upb-staging/regression/kab_acq/probe_L12_neutral/`
  — 9 LDA probes (`probe_{q_k,ħ_h,ħ_χ,ʕ_ħ,ʕ_ʁ,ðˤ_ð,sˤ_s,zˤ_z,tˤ_t}_L12.npz`)
  + `features.npz`, calibration/token sidecars, `validate/` dir. Today’s
  sha256 for all 9 probes **match the `u6/prereg/summary.json` probe shas
  exactly** (e.g. `q|k` `0b0b8bff…`, `ħ|h` `8e019833…`, `sˤ|s` `5b2a3cbe…`;
  full list in session log, Appendix). Summary flags: `tˤ|t`
  `usable_on_kabyle=false`, other 8 `true`.
- **Predictions:** `u6/prereg/{tokens.jsonl,summary.json}` +
  `u6/{prereg,exploratory}_cells.json` + logs. Schema (`arprep_u6schema.py`
  via `cpu.sh`): prereg tokens = **17,265 token×probe rows** over 1,750
  items (summary stats: 13,329 labelled tokens), keys
  `{pair, phone, member, position, speaker, source, item, score,
  judged_marked, recognised, geminate}` — **per-token probe `score` and
  `speaker` are saved**. Exploratory: 12,532 rows. Scorer
  (`ar_probe_score.py`, read today): CPU, frozen Kabyle LDA, neutral CTC
  Viterbi timing, L12 centre±1 mean, `score>0` = judged marked, threads=5
  default. Prereg wall time from file timestamps (MEASURED):
  `prereg_set.jsonl` 11:52:57 → `tokens.jsonl` 12:23:35 on 2026-12-04
  ≈ **30.6 min / 1,750 items**.
- **Existing CIs:** `ar_u6_cells.py` (read today) already speaker-bootstraps
  hit/FA *rates* (B=1,000, seed 0) into `prereg_cells.json`
  (`ci_speaker`). The U6 verdict rule is the lab rule (hit ≥0.80,
  FA ≤0.15), **not** STIT AUC/BA — the gap §4.2 closes.

### 4.2 What STIT-grade re-validation needs, and its cost

Gate forms on record: STIT `contrast.validate` (evidence copy
`stit_06ba2d8/src/stit/contrast.py:7–20,128` read today: word-bootstrap
AUC interval, `wrong_label` permutation null, word-split threshold
transfer; defaults `min_auc_low=0.75`, `min_bacc=0.7`) vs the stricter
UPB preregistered form used by `identity_calib.py` / Neon #11
(**AUC ≥0.90, BA ≥0.85, ≥20 tokens/class/half**, speaker-hash halves,
threshold fit on one half read on the other). For a *transfer* claim the
Kabyle-frozen threshold (`score>0`) must stay frozen; AUC is
threshold-free. Specification:

1. **Recompute from saved scores (no recogniser re-run).** Map
   `cls=member` (`marked`/`plain`), `value=score`; per pair (+position
   cells for `ʕ|ʁ`, `ðˤ|ð` per `VALID_POS`): AUC + BA@0 (frozen) and
   BA@Youden-transfer both ways over speaker-hash halves; speaker-cluster
   bootstrap CIs for hit/FA/AUC/BA; `wrong_label` null (permute within
   context). Input exists (17,265 rows) → **minutes of pure-Python CPU**
   (HYPOTHESIS timing; trivially bounded, not re-run this session).
   Pairs: `q|k, ħ|h, ħ|χ, ʕ|ħ, ʕ|ʁ, ðˤ|ð` (expectation from U6:
   five PASS-form, `ħ|h` FA .121 near any ceiling — **AUC/BA values
   themselves NOT VERIFIED until recomputed**).
2. **Full-panel tokens (optional strengthening).** Prereg panel = 1,500 CV
   utts (195 spk) + 250 FLEURS dev ⊂ `ar_heldout_all` (2,900 / 200 spk).
   Re-scoring the full held-out pool with the unchanged
   `ar_probe_score.py` (v1/v2 consonant targets identical per RELABEL,
   §3.1, so labels are compatible): ≈30.6 min × 2900/1750 ≈ **51 min CPU**
   (HYPOTHESIS extrapolation from MEASURED timestamps).
3. **Codec tier (new audio required).** Round-trip held-out wavs through
   the codec, re-score with the same probes, apply the codec gate form
   (cf. ç precedent: codec-calibrated threshold, recall/FA + ΔFA).
   **Not derivable from saved tokens.** Cost: codec encode/decode +
   ≈51 min scoring class (HYPOTHESIS; codec wall time unmeasured here).
4. **Caveats carried:** recogniser fine-tuned on Common Voice (CV
   alignment may flatter); `ħ|h` FA .121 (U6) close to bound.

### 4.3 `sˤ|s` INCONCLUSIVE — what an Arabic-fitted probe needs

U6 (DOCUMENTED §5.1): hit .737 / FA .066 on CV held-out — INCONCLUSIVE
(recogniser has no `sˤ` token; 92 % of marked tokens read `s`; Kabyle
`sˤ` probe trained on 129 tokens, AUC .928). A refit (not a re-read) is
required: tokens from **train speakers only** (disjoint from the 200
held-out), ص (`sˤ`) vs س (`s`) located by neutral CTC Viterbi over the
`s`-collapsed alignment (G2P label distinguishes; machinery =
`ar_probe_score.py` + `kab_acq` LDA fit), panel size ample at label level
(train_full `sˤ` 8,901 / `s` 26,060 label tokens, DOCUMENTED arabic_donor
§4.4, unchanged v1↔v2 per RELABEL; held-out `sˤ` 511 / `s` 1,474 for the
report half). Fit + `contrast.validate`/UPB gates + codec tier as in
§4.2; until it passes, every ˤ-marking claim stays INCONCLUSIVE. Same
path (or permanent INCONCLUSIVE) for `tˤ|t` (Kabyle probe unusable) and
`dˤ` (no Kabyle probe exists).

---

## 5. Precondition checklist P0–P4 + revised step-4 screen cost

| # | precondition | status | evidence / exact next step |
|---|---|---|---|
| **P0** | Step-3 parent stable (caps ≤3 both seeds + ES absolute understood) | **OPEN — literal STEP3TRIM2 form FAILS** | STEP3TRIM2: s11 DE gated FAIL (+0.0328, CI-up +0.1020, 1 loop) + caps at bound 3; s23 caps **4 FAIL** + ES absolute FAIL (Neon #11; TRIM25P readout §C table). Successor TRIM25P: s23 all-legs PASS, s11 ES-absolute FAIL both forms (pooled over by 0.0005) → still no both-seeds-clean parent. **Next:** caps-cause work per Neon #11 Q2 (prompt-trail audits) — outside this CPU-prep scope; parent checkpoint files not read this session. |
| **P1** | Licence pinned + vowel policy decided + G2P review artifact | **PARTIAL / OPEN** | Revision+counts+clips DONE (§1); licence text OPEN (§1.4 commands); vowel decision OPEN (§3.3: (a)/(c) owner call before build/sync); review artifact OPEN (§3.1). Two-build relabel equality: spec in §3.1 (minutes, unrun). |
| **P2** | Floor ≤0.30 (written tier, CI reported) | **DONE (gate form); strengthenings OPEN** | arflr2 primary: pooled **0.252** cluster [0.229,0.287], mean **0.261** cluster [0.235,0.295] — PASS both forms incl. clustered (strict/expanded mean cluster upper 0.301 straddle = sensitivity caveat). Post-hoc speaker-capped descriptives from existing items (`arprep_capped.py` → `capped_panel.json`): cap4 (96 rows/34 spk) pooled 0.2567 / mean 0.2628; cap3 0.2631/0.2657; speaker-equal mean 0.2832 — all ≤0.30 point-wise, **no CIs computed (descriptive, not a gate re-read)**. OPEN: preregister capped panel (Neon: ≥100 rows capped) + consonant-skeleton PER — exact recipe: score all 1,227 `ar_eval` rows with the arflr path (103 s/198 rows MEASURED ⇒ ≈10–11 min CPU HYPOTHESIS for 1,227), reduce ref+hyp to consonant skeletons under a *declared* definition, report written-vs-all gap as bias diagnostic (**do not reuse 0.30 on skeleton PER**). |
| **P3** | Donor build receipted + symmetric deployment verified | **OPEN (quantified)** | Step-4 R1-form donor subset **not built** (awaits P1 vowel decision; written-subset token inventory also uncomputed — next: count `sˤ/tˤ/…` usable targets over v2-primary rows via relabel `targets()` logic). Sync quantified §2 (minimal missing 11,019 files/3,487.6 MB + manifests; vowel-(a) needs W-or-K 23,568/6,983.8 MB; Neon full = 47,262 files). Copy + hash verification = coordinator (§2 commands). |
| **P4** | Contrast claims gated (STIT cells; `sˤ` INCONCLUSIVE unless Arabic-fit passes) | **OPEN (cheap path priced §4)** | Saved scores ⇒ AUC/BA+cluster recompute minutes CPU; full-heldout re-score ≈51 min CPU HYPOTHESIS; codec tier new audio; `sˤ|s`/`tˤ|t`/`dˤ` Arabic-fit spec §4.3. No contrast claim quotable until landed. |

**Zero-shot readiness reminder (binding for any future screen entry):**
the pinned evaluator defaults `--unknown-language error` and fails closed
with CONTRACT_VIOLATION *before* generation for an out-of-mapping `ar`
panel (arflr §5, re-verified arflr2 §5). Any step-4 zero-shot/control entry
must pass **`--unknown-language null`** (or `--lang-mode null`) explicitly
and report `true_mode_null_fallback_rows` — a declared null-language
control, never an "ar mode" generation (checkpoint `languages` list itself
NOT VERIFIED this session).

**Revised screen cost (floor already done at 0 GPU-h).** arflr2 MEASURED
wall: 103 s official + 114 s auxiliary CPU for 198 rows. Remaining screen
(zero-shot gen100+score; FS0-analog train+gen; donor train+gen):

| basis | zero-shot | FS0-analog | donor arm | screen total |
|---|---:|---:|---:|---:|
| realised GPU-h (fourthprep §5.3) | ≈0.05 | ≈0.08 | ≈0.08 | **≈0.2** |
| charged GPU-h precedent (0.3/gen, 1.3/train) | 0.3 | 1.6 | 1.6 | **3.5 itemised** (nextlang-quoted ≈1.9 — discrepancy UNRESOLVED; coordinator declares per entry from the guard) |

Full §31-form arm (2 seeds × 500 steps + FS0 + evals): ≈1.1 realised /
≈8.5 charged (DOCUMENTED precedent). CPU prep remaining (§§1–4 next steps):
≈0 GPU-h (skeleton ≈11 min + rescore ≈51 min + sync transfer, all CPU /
disk). **Order:** P0 parent stability (Neon Q2 work) and P1 licence+vowel
decisions gate everything; P4 recompute can run in parallel on CPU;
P3 build+sync follow the vowel decision. Nothing here queues GPU work.

---

## 6. NOT verified (explicit)

- **Licence text** for CV17-ar (CC0 primary capture outstanding; HF cards
  carry no licence field today; web-search failed ×2 this session; FAQ
  pages fetched contain no licence text). Donor authoritative status
  therefore NOT established by this report.
- **Train + test-shard-0 clip mapping** by direct parquet read (shards
  absent on dgx; inferred via builder code + exact counts only).
- **`ar_g2p_v2` independent-review artifact** (header claim + selftest
  PASS only); two-build relabel byte-equality not re-run.
- **Written-subset target-token inventory** and primary-by-source speaker
  skew (row/speaker/hour counts MEASURED; token counts not computed).
- **AUC/BA values** for U6 pairs (schema + recompute path verified;
  numbers not recomputed); STIT worker-pin vs `06ba2d8` evidence-copy
  equivalence (contrast semantics read from the evidence copy);
  codec-tier behaviour for ar pairs; `sˤ` Arabic-fit outcome.
- **P0 parent identity** (checkpoint files/hashes not read; verdicts from
  Neon #11 + TRIM25P readout DOCUMENTED records).
- **dgx2 overlapping-wav byte identity** (basename presence only, no
  hash compare); live queue/budget state (disk+date read; guard not
  re-read — required before any queueing).
- No listening performed; no audio downloaded or played this session
  (parquet `path` column only; HF metadata JSON + 2 web pages only).

## Appendix — files in this directory + commands used

| file | what |
|---|---|
| `REPORT.md` | this report |
| `arprep_recount.py` → `recount.json` | independent tier/clip/speaker recount, v1+v2 × 4 manifests (dgx via `cpu.sh`) |
| `arprep_symmetry.py` → `symmetry_summary.json`, `needed_files.tsv` | K/F193/F198/E1227 file+byte scopes on dgx |
| `arprep_writtenpool.py` → `writtenpool_summary.json`, `written_files.tsv` | train_full written-pool (W) scopes |
| `dgx2_present.txt`, `dgx2_missing_union.tsv` | dgx2 basename list (2,035) + minimal missing list (11,019) |
| `arprep_parquet.py` → `parquet_check.json` | present-shard `path`-stem ↔ pool mapping (19,623/19,640) |
| `arprep_u6schema.py` → `u6schema.json` | U6 token schema/counts (score+speaker saved) |
| `arprep_capped.py` → `capped_panel.json` | post-hoc speaker-capped descriptives on arflr2 items (local) |
| `hf_fixie_api.json`, `hf_moz_api.json` | HF dataset API metadata fetched from dgx (424,162 B / 751 B) |

Commands (dgx/dgx2, read-only except `/tmp` scratch, removed+verified):
`ls/du/find/wc/sha256sum` inventories; `cat build_stats.json split_stats.json
RELABEL_V2_REPORT.json fetch_cv.sh README_fixie.md`; `cpu.sh` runs of the
four `arprep_*.py` scripts + `ar_g2p_v2.py --selftest` (PASS); `scp` of
scripts/outputs to/from `/tmp`; one `curl -sI -m 10` HEAD (fixie-ai page,
HTTP/2 200) + two `curl -s -m 20 --max-filesize 5000000` API GETs (200s);
local `python3` diffs (symmetry/capped) over fetched TSVs/items.
Local reads: fourthprep + arflr + arflr2 REPORTs; Neon #11 raw (Q1);
`overnight/arabic_donor.md`; TRIM25P readout §C (P0 table context);
repo `kabar_v2/{ar_g2p_v2.py,relabel_kabar_v2.py,ar_RELABEL_V2_REPORT.json}`;
STIT evidence-copy `contrast.py`; webfetches: HF Mozilla raw README stub +
MDC FAQ page (no licence text); `commonvoice.mozilla.org/en/faq` (JS shell).
Worker writes after cleanup: **none** (`ls /tmp/arprep*` empty both workers).
Nothing committed; no edits outside this directory.


