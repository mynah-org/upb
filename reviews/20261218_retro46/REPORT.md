# Retrospective sweep: arms affected by SEQ46-01 / SEQ46-02 (2026-12-18)

CPU-only, read-only audit sweep. Coordinator tasking: establish, for every trained arm
on both workers, the SEQ46-01 signature (replay-manifest languages never sampled) and
SEQ46-02 exposure (dgx2 `run_train.sh` ignoring `UPB_REPLAY_MANIFEST`), the affected
date window for the stale-hash (`b0567aea`) era, and the impact on recorded conclusions.

**Headline (all MEASURED unless labelled):**

1. **SEQ46-01 signature: 10 trained arms** (5 intended-DE §37-family + 3 by-design
   PV-only §47 clean arms + 2 six-step smokes), every one excluding exactly the `de`
   slice (724 of 2824 rows) of `seqrep_replay/replay_mixed.jsonl`. All other 112 trained
   arms: no excluded language.
2. **SEQ46-02 trained mismatches: 4 arms, all dgx2, all 2026-12-17** (configs 18:12–21:37 UTC):
   **TRIM-S23 (new — not in the ledger's §47 scope)**, SEQDIST-S23, SEQZ1-S11 (both already
   recorded), and the 6-step smoke R8SMOKE2. One further custom-intent entry in window
   (SEQDISTZ-S11) FAILED before training.
3. **New consequence:** `STATE.md:292` "TRIM caps 1/7 seed-variable" is **confounded** —
   seed and replay treatment co-vary perfectly (s11 fully trimmed caps-valid 1; s23
   donor-only-trimmed caps-valid 7, verified from recognition artifacts here). The
   seed-variability reading is INVALID; §44's two-seed TRIM test as designed is
   INCONCLUSIVE (only s11 was fully treated).
4. **SEQ46-02 window (established):** mechanism entered the repo 2026-12-17 06:56 UTC
   (commit `be40ebb3`); dgx deployed it 07:30:14 UTC (file mtime); dgx2 fix deployed
   22:17:14 UTC (file mtime). dgx: **zero** mismatches among 59 trained arms. dgx2:
   custom-intent trainings in 18:12–21:37 UTC are the affected set.
5. **B1/B2/B3/PTACQ/DEACQ/FRNAS on dgx2: all intended the default r9pool7s replay**
   (queue-join verified) and got it — UNAFFECTED. TRIM-S11 on dgx: honoured. TRIM-S23
   on dgx2: SEQ46-02 (above).

Full per-arm table (125 rows: 122 trained direct arms + 2 failed entries + 1 stray
checkpoint row): `retro46_per_arm.csv`.

## 1. Method (executed; read-only; Python only via `$STAGE/cpu.sh` on workers)

- **Config scan** (`scan_configs.py`, run on each worker via `~/fable-upb-staging/cpu.sh`,
  output to `/tmp`, copied out, scratch removed): every `~/upb-runtime/exp/nc1/*/train/config.json`
  — **59 on dgx, 63 on dgx2** (122 total). Extracted `replay_manifest`, `replay_languages`,
  `replay_rows_by_language`, `replay_rows`, `max_replay_rows`, `donor_language`, `donor_rows`,
  `donor_manifest`, `steps`, `seed`, config mtime (UTC). For each distinct manifest path,
  counted rows by `language` in the JSONL (cached per path) and SHA-256'd the file once.
  Only 4 distinct replay manifests exist across all 122 arms (below); **every manifest
  still exists on the worker that used it and every file's current SHA-256 equals the
  `manifests_sha256` recorded in the arm's config (122/122)** — so training-time language
  counts are exactly the counts measured here. No arm is unclassifiable for a
  deleted/moved manifest.
- **Queue-intent scan** (`scan_queue.py` via `cpu.sh`): parsed each worker's current
  `~/upb-runtime/queues/standalone.json` (1.47 MB dgx / 1.63 MB dgx2), 76 `run.sh train`
  entries per worker, extracting per arm the entry id, status, arm token,
  `UPB_REPLAY_MANIFEST=` value (or `<absent-default>`) and `--replay-languages` flag.
  Joined to configs on (worker, arm): 121/122 config arms matched (exception:
  `K0Xc.interrupted_20261213T145053Z`, dgx, 2026-12-13, no queue train entry — intent
  taken from config actual alone, flagged in §7). Duplicate entries per arm are
  FAILED-then-PASS retries, all `<absent-default>` except the SEQ/TRIM custom entries.
- **Signature definitions.** SEQ46-01: `manifest_languages − replay_rows_by_language.keys()`
  non-empty (task definition; a language present but under-sampled — e.g. cap `max_replay_rows=3000`
  drawing 2997 of 11412, or the `de 724→484` admission reduction in DE-inclusive arms — is
  **not** an exclusion and none is counted). SEQ46-02: queue-intended
  `UPB_REPLAY_MANIFEST ≠` config-actual `replay_manifest` (actual = r9pool7s default).
- **TRIM caps recount** (`count_caps.py` via `cpu.sh`): `hit_max_frames` items in
  `TRIM-S11PV500-EMA_preserve/recognition.json` (dgx) and `TRIM-S23PV500-EMA_preserve/recognition.json`
  (dgx2), restricted to `valid_languages`.
- **Deploy records:** local `git log/show` for `standalone/run_train.sh`; worker file
  `stat` mtimes + SHA-256 of `~/upb/standalone/run_train.sh` (both workers now `84dcd9bf…`);
  `docs/SUPERVISED_TRACK.md` §46/§47 addenda; ledger SEQ46-01/02 (`AUDIT_LEDGER.md:473-474`);
  `reviews/20261217_rule0/REPORT.md`; `reviews/20261217_seqz_t3sh/REPORT.md` caveat 1;
  `reviews/20261217_cleanarms/REPORT.md`.
- Out-of-glob supplementary check (`check_extra.py`): `_smoke/*/train/config.json`
  (11 dgx + 12 dgx2) and `FROM-PEER/A` (dgx2) — §6.

Manifests measured (identical counts/sha on both workers where present):

| manifest | rows | languages |
|---|---|---|
| `…/fable-upb-staging/data/r9pool7s/train.jsonl` | 11412 | cs 1991, en 1816, hi 1518, it 2000, sw 2000, xh 348, yo 1739 |
| `…/exp/s1/seqrep_replay/replay_mixed.jsonl` | 2824 | cs 340, **de 724**, en 327, hi 284, it 374, sw 360, xh 70, yo 345 |
| `…/exp/s1/pooltrim/replay_trim.jsonl` | 3000 | cs 664, en 605, hi 506, it 667, sw 558 (no xh/yo/de — by construction, §44 declared deviation) |
| `…/upb-runtime/staging-step3/replay_dees.jsonl` | 3065 | replay_mixed + es 241 |

## 2. SEQ46-02 affected window: deploy records

MEASURED timeline (UTC):

| instant | event | evidence |
|---|---|---|
| 2026-12-17 06:56:11 | `UPB_REPLAY_MANIFEST` override added to repo `standalone/run_train.sh` (was hard-coded `REPLAY=$UPB_STAGE/data/r9pool7s/train.jsonl`); commit `be40ebb3` "Allow replay manifest override in canonical trainer launcher" | local `git show be40ebb3` (07:56:11 +0100) |
| 2026-12-17 07:30:14 | dgx deployed the override file (now sha `84dcd9bf…`) | dgx `stat` mtime `2026-12-17 08:30:14 +0100` on `~/upb/standalone/run_train.sh` |
| 2026-12-17 07:41:26 | first dgx custom-intent training starts: SEQREP-S11 config written, actual = `replay_mixed.jsonl` ✓ honoured | config scan + queue join |
| 2026-12-17 18:12:10 – 21:37:45 | dgx2 custom-intent trainings with actual = r9pool7s (4 arms, §4) | config scan + queue join |
| 2026-12-17 22:17:14 | dgx2 fix deployed (now sha `84dcd9bf…`, identical to dgx/repo) | dgx2 `stat` mtime `2026-12-17 23:17:14 +0100` |
| 2026-12-17 22:19:24 | first honoured dgx2 custom training after fix: SEQZ2-S11 config, actual = `replay_mixed.jsonl` ✓ | config scan + queue join |

Window statement:

- **Before 2026-12-17 06:56 UTC** the env-var mechanism did not exist in the repo, so no
  entry could intend a custom replay through `run_train.sh`. Every pre-12-17 training on
  both workers queue-joins to `<absent-default>` = intended r9pool7s = actual r9pool7s.
  (The dgx2 deployed file of that era, sha `b0567aea…`, is the pre-override hard-coded
  form per ledger SEQ46-02; its exact bytes are **not** among the 12 distinct historical
  blobs of the file in local git history — checked `git rev-list --all` — i.e. the deployed
  copy carried uncommitted local state. dgx2's `~/upb` still shows `M standalone/run_train.sh`
  against its old HEAD `ef1cb71` (2026-12-13). NOT verified: exact `b0567aea` bytes.)
- **dgx exposure interval 06:56–07:30 UTC contained no custom-intent training** — the
  first custom dgx arm (SEQREP-S11) started after deployment and was honoured. Result:
  **zero SEQ46-02 mismatches on dgx** among all 59 trained arms (queue×config join).
- **dgx2 affected trainings:** those started 18:12–21:37 UTC on 2026-12-17 whose queue
  entries set `UPB_REPLAY_MANIFEST` to a non-default path — exactly the 4 trained arms in
  §4, plus 1 FAILED-before-training entry (SEQDISTZ-S11, 21:07 UTC). All dgx2 custom
  trainings from 22:19 UTC on honoured the env var (SEQZ2-S11, SEQDIST-S23C,
  SEQQDEREPLAY-S23, SEQSTEP3-S23, SEQREPLAYC-S11 — verified in the join).
- Config mtime is the train-config write time (≈ training start, after data admission;
  e.g. SEQZ1-S11 config 21:37:45 vs its queue PASS recorded 21:47:20). The 22:17:14 UTC
  deploy mtime sits inside the (21:37, 22:19) bracket implied by configs alone, and no
  custom-intent dgx2 training started in between.

## 3. SEQ46-01 signature arms (10 trained)

All 10: actual manifest `seqrep_replay/replay_mixed.jsonl` (2824 rows, sha match ✓),
sampled keys = the 7 PV languages only, `replay_rows=2099`, excluded = `de` (724 rows),
`max_replay_rows=3000` (cap not binding: 2099 < 3000 — the language filter, not the cap,
is the cause; MEASURED).

| worker | arm | config (UTC) | class | preregistered intent (evidence) |
|---|---|---|---|---|
| dgx | SEQREP-S11 | 2026-12-17 07:41 | **SEQ46-01 intended-DE** | §37: mixed manifest "70% PV + 30% DE capability pool"; entry sets `UPB_REPLAY_MANIFEST` but no `--replay-languages` (queue) |
| dgx | SEQANCH-S11 | 2026-12-17 09:53 | **SEQ46-01 intended-DE** | §41 "exact SEQREP arm (mixed capability replay) + eos anchor" |
| dgx | SEQDIST-S11 (λ1) | 2026-12-17 19:50 | **SEQ46-01 intended-DE** | §45 "exact SEQDIST recipe" = §37 manifest/recipe |
| dgx | SEQDIST2-S11 (λ2) | 2026-12-17 20:26 | **SEQ46-01 intended-DE** | §45 single-variable dose escalation of SEQDIST |
| dgx | SEQDISTNULL-S11 | 2026-12-17 21:08 | **SEQ46-01 intended-DE** | §45 rank-1 "exact SEQDIST recipe + null 0.5" |
| dgx2 | SEQZ2-S11 | 2026-12-17 22:19 | SEQ46-01-by-design | §47: "DE excluded from replay_languages to match the λ1 effective config" — PV-only intended |
| dgx2 | SEQDIST-S23C | 2026-12-17 22:48 | SEQ46-01-by-design | §47 clean s23 replication; queue entry carries explicit `--replay-languages en,it,hi,xh,yo,sw,cs` |
| dgx | SEQREP-S23R | 2026-12-17 22:40 | SEQ46-01-by-design | §47 SEQREP-S23-clean matched control; explicit PV-only flag in entry (queue) |
| dgx | R8SMOKE | 2026-12-17 19:26 | SEQ46-01-smoke (6 steps) | r8 smoke; no conclusion cites training outcome |
| dgx | R8NULLSMOKE | 2026-12-17 21:01 | SEQ46-01-smoke (6 steps) | §45 smoke purpose = null-branch mechanics ("fork anchor_vel exactly 0.0, null fraction ≈0.5") |

No other arm shows the signature: in particular the 3 arms on `replay_dees.jsonl`
(SEQSTEP3-S23 dgx2, SEQSTEP3-S11 + SEQSTEP3L2-S11 dgx) sampled all 9 manifest languages
(`--replay-languages …,de,es`, 2824 rows), the DE-inclusive `replay_mixed` arms
(SEQDEREPLAY-S11, SEQQDEREPLAY2-S11, SEQQDEREPLAY-S23, SEQREPLAYC-S11) sampled `de`
(2583 rows; `de 724→484` is a within-language admission reduction, not an exclusion),
TRIM-S11 sampled every language in `replay_trim.jsonl`, and all 104 r9pool7s arms
sampled all 7 manifest languages (keys present in every `replay_rows_by_language`).

## 4. SEQ46-02 arms (4 trained + 1 failed entry), all dgx2

Queue-intended ≠ config-actual; actual in every case r9pool7s (`replay_rows=2997`,
all 7 PV languages — so no SEQ46-01 signature *against the actual manifest*; for
SEQDIST-S23/SEQZ1 the *intended* form was also PV-only-effective, §5):

| arm | config (UTC) | intended (queue entry) | actual (config) | donor |
|---|---|---|---|---|
| **TRIM-S23** | 2026-12-17 18:12 | `…/exp/s1/pooltrim/replay_trim.jsonl` (`SA-E1-DGX2-TRIM23-TRAIN` PASS) | r9pool7s | **trimmed donor honoured**: `frtrim_dose/train.jsonl`, 722 rows — only the replay env was ignored |
| R8SMOKE2 (6 steps) | 2026-12-17 19:34 | `…/seqrep_replay/replay_mixed.jsonl` (`SA-E1-DGX2-R8SMOKE22-TRAIN` PASS) | r9pool7s | `es_dose/R1.jsonl` 241 |
| SEQDIST-S23 | 2026-12-17 20:27 | `…/seqrep_replay/replay_mixed.jsonl` (`SA-E1-DGX2-SEQDIST23-TRAIN` PASS) | r9pool7s | `es_dose/R1.jsonl` 241 |
| SEQZ1-S11 | 2026-12-17 21:37 | `…/seqrep_replay/replay_mixed.jsonl` (`SA-E1-DGX2-SEQDISTZ23R1-TRAIN` PASS) | r9pool7s | `es_dose/R1.jsonl` 241 |

Failed in-window entry, never trained (no `train/config.json`, no arm dir on dgx2):
**SEQDISTZ-S11** (`SA-E1-DGX2-SEQDISTZ23-TRAIN` FAILED 21:07:48Z, intended
`replay_mixed.jsonl`) — superseded 40 min later by the SEQZ1-S11 R1 entry. Failure
cause NOT verified (queue record carries no error field in the extracted keys).
Symmetric dgx case outside the SEQ46-02 mechanism: **SEQREP-S23C**
(`SA-E1-DGX-SEQREP23C-TRAIN` FAILED 22:24Z on dgx, intended `replay_mixed.jsonl` +
explicit PV-only flag) — no config/dir; superseded by SEQREP-S23R PASS 22:47Z.

On dgx the same join finds **zero** mismatches: every custom-intent dgx training
(SEQREP/SEQANCH/SEQDIST/SEQDIST2/SEQDISTNULL/SEQDEREPLAY/SEQQDEREPLAY2/TRIM/SEQSTEP3
families) has actual = intended.

## 5. Impact assessment (signature present ≠ conclusion affected)

Evidence classes per UPB rules. "INVALID" = the recorded interpretation cannot stand;
the as-run numbers themselves are MEASURED and remain in the record.

### 5.1 §37-family (SEQ46-01, intended-DE) — hypothesis untested; matched contrasts stand

- **SEQREP-S11, SEQANCH-S11** (dgx): §37/§41 preregisters intended a 30%-DE capability
  replay (§37 design, `SUPERVISED_TRACK.md:1989-1991`; §41 `SEQANCHOR` = "exact SEQREP
  arm (mixed capability replay)", `:2045-2047`). DE share actually trained: 0%.
  → The recorded §37 falsification ("plain-LSD capability replay insufficient") is
  **INVALID** — the hypothesis was never tested (already superseded by the §46 addendum,
  `:2190-2207`, and `FINDINGS.md:434-439`). Narrowed reading of `FINDINGS.md:393-394`
  ("phonetic-capability replay Δ+0.037", "capability replay + EOS anchor Δ+0.036"): the
  Δs are MEASURED as-run on PV-only replay; the "capability replay" label is wrong.
  The arms' role as matched controls (SEQDIST−SEQREP −0.0226, SEQDIST−SEQANCH −0.0217,
  `reviews/20261217_seqdist/REPORT.md`, §45) remains **VALID** — all compared arms share
  the same effective PV-only replay.
- **SEQDIST-S11 (λ1), SEQDIST2-S11 (λ2), SEQDISTNULL-S11** (dgx): §45 as-run verdicts
  stand verbatim (λ1 FAIL vs §37 gates overall with ç/ES clauses PASS; λ2 STALLS;
  NULL STALLS — `reviews/20261217_seqdist2/REPORT.md`). What changes: any statement of
  the form "velocity distillation on capability replay …" is **narrowed to PV-replay
  rows only** (MEASURED: anchors applied on drawn replay rows = 7 PV languages, zero DE;
  `reviews/20261217_rule0/REPORT.md:20-27` first detected exactly this). The λ1→λ2 dose
  comparison is unaffected (both arms identically PV-only-effective). EOSPIPE's
  diagnose/fit/validate-FAIL on SEQDIST-S11 (`FINDINGS.md:465-468`) operates on the
  checkpoint as trained — unaffected.
- Corrected test already exists: SEQDEREPLAY/SEQQDEREPLAY (DE-inclusive, §3 clean list)
  eliminated the DE residual (s11 −0.0005, s23 −0.0012; `FINDINGS.md:450-454`) — the
  capability-replay question is answered by those arms, not by reinterpreting these.

### 5.2 SEQ46-02 substantive arms

- **SEQDIST-S23** (dgx2): §45's "exact SEQDIST recipe … seed replication" claim is
  **WITHDRAWN** (already §47, `SUPERVISED_TRACK.md:2215-2219`; ledger SEQ46-02).
  Narrowed standing: the as-run vs-parent DE Δ (+0.0139 [+0.0057,+0.0223],
  `reviews/20261217_seqdist2/REPORT.md` §6) is MEASURED for an r9pool7s-replay arm;
  the §45-readout PV-caps FAIL (valid-only 9, `:2148-2150`) attaches to that as-run
  form only. The clean replication is SEQDIST-S23C (§5.3), which also measured the
  pool swap itself: clean-vs-as-run DE Δ −0.0024 [−0.0110,+0.0052], ns
  (`reviews/20261217_cleanarms/REPORT.md:189-206`) — so the s23 replication conclusion
  survives via S23C, not via the as-run arm.
- **SEQZ1-S11** (dgx2): §37 clauses PASS **as run** (`reviews/20261217_seqz_t3sh/REPORT.md`
  verdict table) — that pass stands, but attaches to the *combined* change
  (anchor_z 0.5 + r9pool7s replay population 2997 rows vs λ1's mixed-manifest 2099).
  Anchor_z attribution **INCONCLUSIVE** (already recorded, §47; resolved by SEQZ2 as
  STALLS). Additional nuance found by this sweep: SEQZ1's entry also lacked
  `--replay-languages`, so even the *intended* form would have excluded DE
  (SEQ46-01 applies to the intended form too) — the §45 design intent ("exact SEQDIST
  recipe + anchor_z") was DE-inclusive at design level but PV-only at entry level.
  Both defects must be cited for this arm; neither changes the as-run gate arithmetic.
- **TRIM-S23** (dgx2) — **new impact, not in ledger SEQ46-01/02 scope:**
  §44 (`SUPERVISED_TRACK.md:2093-2095`) prescribes donor **and** replay trimmed;
  gate "PV caps ≤4 both seeds (B3 10/13)". Actual: donor trimmed ✓ (`frtrim_dose/train.jsonl`),
  replay = untrimmed r9pool7s ✗. Recounted from recognition artifacts (MEASURED):
  TRIM-S11 PV caps valid-only **1** (dgx, fully treated), TRIM-S23 valid-only **7**
  (dgx2, donor-only trim). `STATE.md:292` records "TRIM caps 1/7 seed-variable" —
  **that interpretation is INVALID**: seed (11 vs 23, different workers/parents crossed
  in the same direction) and replay treatment (trimmed vs untrimmed) are perfectly
  confounded, so no seed-variability claim is identifiable. Narrowed standing:
  full-trim at s11 gives caps 1 (PASS-form vs the ≤4 gate, single seed, vs B3-s11 10);
  donor-only-trim at s23 gives caps 7 (FAIL-form for that different treatment);
  §44's falsifier (caps ≥8 ⇒ trailing-silence content not the driver) fires on
  **neither** arm. The two-seed TRIM test as designed is **INCONCLUSIVE**; a clean
  s23 full-trim arm would be needed to complete it. No other downstream document cites
  TRIM-S23 numbers (grep over docs/FINDINGS/STATE/reviews REPORTs: only STATE:292;
  `reviews/20261218_trimprep/REPORT.md` cites TRIM-S11's config as precedent and is
  itself about the separate blocked SEQTRIM screen — unaffected).
- **R8SMOKE2** (dgx2, 6 steps): signature present, **conclusion unaffected** — no
  readout cites it (grep: storage listings + queue only); smoke purpose (r8 launch
  mechanics on dgx2) was exercised on r9pool7s draws, which suffices for a smoke.

### 5.3 Signature present, preregistration intended it — UNAFFECTED

- **SEQZ2-S11, SEQDIST-S23C** (dgx2), **SEQREP-S23R** (dgx): §47 explicitly designs
  PV-only replay for these three ("DE excluded from `replay_languages` to match the λ1
  effective config", `SUPERVISED_TRACK.md:2221-2228`); S23C and S23R entries carry the
  explicit PV-only flag (queue MEASURED). Their verdicts stand as designed:
  anchor_z add-on STALLS (`reviews/20261217_cleanarms/REPORT.md` §1; `FINDINGS.md:448`),
  s23 distillation gain −0.0184 (`FINDINGS.md:445`). These arms are the comparison basis
  that *rescues* the §5.1/§5.2 narrowed conclusions; they are not defect victims.
- **R8SMOKE, R8NULLSMOKE** (dgx, 6 steps): R8NULLSMOKE's §45 smoke statement
  ("anchor_vel exactly 0.0, null fraction ≈0.5 active") verifies null-branch mechanics
  on PV-row draws — the DE exclusion does not touch that purpose. Unaffected.

### 5.4 Named families explicitly verified (task minimum) — dgx2 intent = default

Queue×config join for every trained arm of these families (intended
`UPB_REPLAY_MANIFEST` absent ⇒ r9pool7s intended; actual r9pool7s in all cases;
all 7 PV languages sampled; no signature):

| family | dgx2 trained arms checked | verdict |
|---|---|---|
| B1 | B1BAL-11 (2026-12-15) | intended default ✓ unaffected (B1CTRL-11 is on dgx, also ✓) |
| B2 | — (no dgx2 B2 train config in scan; B2B-SCHED-11 trained on dgx ✓) | unaffected |
| B3 | B3DONOR25-S23 (2026-12-16) | intended default ✓ unaffected (B3DONOR25-11 on dgx ✓) |
| PTACQ | PTACQ-S11, PTACQ-S23 (2026-12-17), PTFS0-S11, PTA-FR | intended default ✓ (§39 "B3-like recipe") unaffected |
| DEACQ | none trained on dgx2 — DEACQ-S11/S23 trained on **dgx** ✓; dgx2 counterparts ESACQ-S11/S23 ✓ | intended default, unaffected |
| FRNAS | FRNAS-S11, FRNAS-S23 (2026-12-17) | intended default ✓ (§41 "B3 recipe otherwise") unaffected — incl. the caps 7/7 reading at `FINDINGS.md:405` |
| TRIM | TRIM-S23 (§5.2, SEQ46-02) vs TRIM-S11 on dgx (honoured, actual = `replay_trim.jsonl` ✓) | **only TRIM-S23 affected** |

Also verified clean-default with explicit prereg intent: SEQENC-S11 (§40 "default PV
replay", dgx), SEQDEESR-S11 (§34 control, dgx), all NC1 cycle arms (A/B/AB/K0*/FR*…, 12-12→13),
ANCHOR*/FRWARM*/LRBB03 (12-16), T3* controls, DE3H/FR72/DEAR2 (12-17 early) — 100 arms in
the `clean-default` class of the CSV. Clean-custom-honoured (8): TRIM-S11,
SEQDEREPLAY-S11, SEQQDEREPLAY2-S11 (dgx); SEQQDEREPLAY-S23, SEQREPLAYC-S11,
SEQSTEP3-S23 (dgx2); SEQSTEP3-S11, SEQSTEP3L2-S11 (dgx) — intended = actual, no excluded
language; their §46/§47/§49 conclusions are unaffected by either defect.

## 6. Supplementary (outside the `*/train/config.json` glob)

- `_smoke/<arm>.<ts>/train/config.json`: 11 on dgx, 12 on dgx2 (6-step spec smokes,
  2026-12-12→16). All actual = r9pool7s, `replay_languages` = PV default, steps=6.
  No custom intent is possible in that era/mechanism and no conclusion cites a smoke's
  replay draws. (In the 67-row smoke subsamples `xh` is often absent from sampled keys —
  a small-subsample artifact of the smoke cap, not a language filter; not classified
  SEQ46-01, and immaterial.) Not in the CSV's 122; listed here for completeness.
- `FROM-PEER/A` (dgx2): peer copy of dgx arm A; r9pool7s, 2997 rows, all 7 sampled — clean.
- dgx2 `SEQDIST-S11/train/checkpoint_000500.pt` (mtime 2026-12-17 20:59:44 UTC, 5.0 GB)
  with **no config/results**: UNCLASSIFIABLE (no train config exists to scan). Not used
  by any readout (`reviews/20261217_seqz_t3sh/REPORT.md` §7 noticed it and excluded it).
  Hypothesis (INFERENCE, not verified): a staging copy of dgx SEQDIST-S11 for the §45
  EOSPIPE dumps on dgx2. Provenance NOT verified.

## 7. Counts and NOT verified

Counts (122 trained direct arms): clean-default 100 · clean-custom-honoured 8 ·
SEQ46-01 intended-DE 5 · SEQ46-01-by-design 3 · SEQ46-01-smoke 2 · SEQ46-02 3 ·
SEQ46-02-smoke 1. (SEQDIST-S23 and SEQZ1-S11 belong to the SEQ46-02 three and would
additionally show the SEQ46-01 signature against their *intended* manifest.)

Explicitly NOT verified:

- Exact bytes of the stale dgx2 launcher (sha `b0567aea…`): overwritten by the fix;
  not present among local git blobs (`git rev-list --all`, 12 distinct). The window in
  §2 rests on deploy mtimes + config/queue joins, not on the old file's content.
- Why SEQDISTZ-S11 and SEQREP-S23C entries FAILED (extracted queue keys carry no
  error/rc field for them).
- Provenance of the stray dgx2 `SEQDIST-S11` checkpoint (§6).
- Queue backups (`standalone.json.bak-*`) were not parsed. The current queue retains
  76 train entries/worker covering 121/122 config arms; the one exception
  (`K0Xc.interrupted_20261213T145053Z`, dgx) is classified from its config (r9pool7s,
  no excluded language, 2026-12-13 default era) without queue-verified intent.
- `_smoke/*` intents were not queue-joined (configs only); smokes carry no conclusions.
- Downstream-citation column is from a bounded grep (SUPERVISED_TRACK, FINDINGS, STATE,
  PLAN + `reviews/*/REPORT.md` for the named arms); entry-JSON drafts and storage
  listings were treated as non-conclusion documents and not cited as downstream docs.
- TRIM caps recount uses `hit_max_frames` + the recognition file's own
  `valid_languages` (MEASURED procedure, `count_caps.py`); assignment of STATE:292's
  "1/7" to s11/s23 follows worker/arm identity of the counted files.
- Whether a clean s23 full-trim arm or a TRIM-S23 rerun is wanted is a coordinator
  decision; this sweep establishes the confound, it does not queue anything.

## 8. Files and commands

In this directory: `REPORT.md` (this file) · `retro46_per_arm.csv` (125 rows; SHA-stable
join of config scan × queue intent × downstream/impact annotations) ·
`raw_dgx.csv` / `raw_dgx2.csv` (unannotated config scans) · `queue_dgx.tsv` /
`queue_dgx2.tsv` (per-entry intent extraction) · `scan_configs.py`, `scan_queue.py`,
`check_extra.py`, `probe_caps.py`, `count_caps.py`, `build_final_csv.py` (the executed
scripts). Worker `/tmp` scratch copies were removed after readout; no other worker
file was written; no GPU job; nothing queued.

```
scp scan_configs.py <w>:/tmp/retro46_scan.py
ssh <w>: ~/fable-upb-staging/cpu.sh /tmp/retro46_scan.py <w> > /tmp/retro46_<w>.csv   (59 dgx / 63 dgx2 rows)
scp scan_queue.py <w>:/tmp/retro46_q.py
ssh <w>: ~/fable-upb-staging/cpu.sh /tmp/retro46_q.py <w> ~/upb-runtime/queues/standalone.json
ssh <w>: ~/fable-upb-staging/cpu.sh /tmp/retro46_extra.py <w>    (smoke/FROM-PEER/failed-entry/stray-dir checks)
ssh <w>: ~/fable-upb-staging/cpu.sh /tmp/retro46_caps.py <TRIM PV recognition.json…>
local: git log/show standalone/run_train.sh (deploy window); python3 build_final_csv.py (join + annotations)
```
