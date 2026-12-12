# Independent Adversarial Review of the Muse Ember 1.1 Free Review (UPB & mynah-s2s)

**Review type:** Read-only independent adversarial audit (ML research, speech synthesis engineering, software correctness)  
**Target document:** `mynah-s2s/.work/muse-review-upb-12-dec.md` (Muse Ember 1.1 Free, 4 incremental passes, cold start)  
**Handover target:** Active Fable coordinator (for reconciliation; zero repository edits made)  
**Verification boundary:** All code, git history, documentation, and pure-Python / CPU-PyTorch probes were verified locally against the three repositories. GPU execution, live worker queue state, and audio/listening quality were **NOT VERIFIED**.

---

## 0. Repository Revisions & Temporal Separation

Because `upb` is actively changing under the coordinator while this audit ran, historical facts at the time of Muse's review are strictly separated from current repository state:

| Repository | Snapshot observed by Muse | Current state inspected in this review | Notes |
|---|---|---|---|
| `upb` | Referenced `52ed102` and moving `36f05c2` (pre-`K0L` readout, pre-`build_dose` receipt, pre-`keeper` rewrite, pre-`fetch.sh` 4th review) | Inspected across `ac2effa` → `b8ecccc` → `6df6d24` → `d5fd518` → **`3b4a6ee`** (`main`, plus untracked `tools/release/prepublish_check.py`) | Rapidly advancing; several Muse findings were fixed or already audited between Muse's snapshot and `3b4a6ee`. |
| `mynah-s2s` | Same tree (cited `45d84dc`, `8ffef6a`, `673a73a`, untracked `scripts/runtime_collector.py`) | **`3a49097`** (`main`, plus untracked `scripts/runtime_collector.py`) | Essentially unchanged since Muse's review; almost all `mynah-s2s` findings remain live on `HEAD`. |
| `mynah-stit` | Indirect via `upb` references (`66eb14b` / `04d042e`) | Checked out `research/phonetic-backends` @ **`dbc3e51`**; inspected `main` @ **`66eb14b`**, `fix/third-review-select-identity` @ **`868c3cd`**, `feature/dataset-receipt` @ **`4a28e9c`** (`838c823`) | `upb` `ac2effa`/`6df6d24` now imports `stit.receipt` from unmerged `feature/dataset-receipt`. |

---

## 1. Executive Verdict

1. **Muse's strategic ML verdict is largely sound, but its code-audit novelty is heavily split across the two repositories.**
   - **On `upb`**, the majority of Muse's headline findings were **already documented, already in the audit ledger, or already fixed** in commits landed before or immediately after Muse's snapshot (e.g., EMA restart `D12-20`, R5 twin repulsion `D12-16`, R6 $d'$ criterion shift & stage-2 gate loophole `NIGHT_READOUT.md` §30.4, `verdicts.py` threshold validation `D13-01`, `prepublish_check.py` bypasses `reviews/20261213_prepublish/NEON.md`, `build_dose.py` receipt & `--hours` validation `6df6d24`, `keeper.py` progress tracking `9469913`/`ad6e490`, `.pyc` pin `D13-03`, worker spec/evaluator portability `D13-10`/`D13-11`/`D13-12`).
   - **However, Muse DID uncover genuine, unpatched `upb` bugs** that survived four rounds of prior reviews:
     1. **`upbn/acquire3.py` resume contract omits manifest paths & never verifies `manifests_sha256` on `--resume`** (High integrity gap; Muse's companion claim about `tokenizer.json` is cosmetic/no-op for UPB).
     2. **`experiments/nc1/verdicts.py` joint verdicts ignore twin false alarms and alignment coverage** (High scientific readout risk before reading `AB6`/`AB6n` or future cycles).
     3. **`standalone/run_train.sh` default Kabyle path skips `upb_guard_donor` while copying a schema-incompatible `DONOR_RECEIPT.json`** that lacks `manifest_sha256` entirely (Medium provenance gap).
     4. **`experiments/nc1/fetch.sh:28` accepts any pre-existing non-empty `$dst/results.json` without verifying `.fetch_manifest.sha256`** (Low–Medium operationally because `D13-04` retroactively SHA-256 verified all 56 existing worker directories).
     5. **`upbn/acquire3.py` `--exclude-donor-segments` strips `ː` from utterance tokens but not from `excl`** — proven via CPU probe to silently fail to exclude any long segment like `aː` (Low historically, Medium for future quantity holdouts).
     6. **`upbn/acquire3.py` NaN CLI validation gaps** (`--twin-keep-weight nan`, `--ema-decay nan`, `--twin-weight nan`, `--history-noise nan`) and **`standalone/run_train.sh` argparse abbreviation blind spot** (`--save` silently overridden by appended `--save-every`; `--resu` rejected fail-closed).
     7. **`standalone/guards.sh` source pin checks `upbn/` only, leaving `$UPB_CPE_ROOT` (`train_cpe_distill.py`, `neon_cpe/*.py`) unverified by the gate** (Medium provenance gap).
   - **On `mynah-s2s`**, Muse delivered **much higher net-new value** because `mynah-s2s` lacked UPB's multi-round adversarial review cadence. Almost every concrete `mynah-s2s` contract bug Muse flagged is **CONFIRMED NEW** at `3a49097` — notably fail-open manifest parsing + silent empty `check_manifest`, unpinned `v2` table hashes & incomplete freeze contract (`D2`/`D3`), `recipe.py` unkeyed output skip + `ipa_words.py` verbatim vs `v2` split parity bug, `v2` word splitting leaking into `espeak` languages contrary to docs (`D4`), broken `rule_g2p.backend_for_map(..., rewrites_json=...)` crash (`TypeError` on `keep_stress`), `recipe.py`/`smoke_config.py` mixed-G2P sample bug, `eval_samples.py` min-WER matching, LoRA `v8` drift / `HELD_LANGS` flow inclusion (`D6`), missing `labs/**` CI triggers, and untracked `scripts/runtime_collector.py` stale-data/hardcoded-path hazards.
   - **Important calibration on `mynah-s2s` D5 (numbers/alphanumerics):** Muse explicitly flagged as unverified whether the engine normalizer expands digits before the talker. Our live CPU probe confirms **`hybrid.text.normalize` covers 86 languages including ALL 12 tested EU/African languages** (`sw, am, zu, yo, ha, lg, rw, xh, sn, it, en, fr`), expanding both `"watu 42"` and `"abc123def"` into words before TTS in the main engine chunker (`hybrid/text/chunker.py`). Thus D5 is **Medium (tooling/direct-API/MLS-training)**, not a live full-engine serving outage.

2. **Recent `K0L` / `K0b` results (`6193993`, corrected in `d5fd518` §31.4) refine — but do NOT supersede — the core engineering verdict.**
   - `K0L` (2,000 steps plain supervision, seed `20261209`) reached `joint zˤ = 108/150`, `q = 0.527` (`0/16` plain `k` judged `q`), plain twins preserved (`h 21/31`, `z 23/24`), and `0/304` caps on Kabyle panels — while `K0s` collapsed (`joint zˤ = 40`, `q = 0.055`).
   - This **strengthens** Muse's recommendation to keep plain supervision as Track S default (pending `K0Lb` second seed, `K0L`'s 73-token full `q` panel, and pending preservation panels) and **supersedes** any assumption that the `K0s` bundle is a ready stabilization fix.
   - Per §31.4 (`d5fd518`), `K0L` does **NOT** prove "exposure alone" explains the gap to the twin-term arm, does **NOT** clear stopping (preservation panels remain pending and raw vs EMA is still unmeasured), and does **NOT** supersede ANY code/contract defect or the need for a matched UPB-encoder vs legacy-tokenizer benchmark.

3. **Do NOT run blanket reruns.** Existing `upb` readouts remain **limited but useful evidence** within their documented caveats (raw weights, single/two seeds, uncalibrated `hi/xh/yo`, failed `ħ` evaluator, defective historical shuffled control `NDR-01`). **Zero-training diagnostic readouts on existing artifacts** (EMA weight generation of `K0`/`K0b`/`K0L`/`parent`, `B6d`/`B6` telemetry, common non-capped utterances) should precede any new training spend.

4. **Six important issues Muse MISSED** were identified in this audit — including a **structural LayerNorm base-attenuation mechanism in `UPBEncoder.front_norm`** (CPU-probed: adding a single modifier bit at init already crushes base-consonant cosine/projection from `1.000 → 0.348`, directly explaining the empirical marking-vs-base trade-off and seed-2 overshoot), **unweighted 50:1–186:1 EOS BCE class imbalance & long-utterance prior shift** in `_eos_loss`, an **unmerged STIT branch dependency** (`from stit import receipt`) now broken on `upb/main` against pinned STIT `main`, **left-endpoint threshold bias** in `identity_calib.best_threshold`, and **`manifest_keep_stress` crashing (`AttributeError`) on JSON-list manifests** (where Muse inaccurately claimed it returned `False`).

---

## 2. Finding-by-Finding Disposition Table

**Allowed dispositions:** `CONFIRMED NEW` · `CONFIRMED KNOWN` · `ALREADY FIXED` · `PARTIALLY CORRECT` · `DESIGN TRADE-OFF` · `INCORRECT` · `INCONCLUSIVE`

### 2A. UPB Findings (`upb` @ `3b4a6ee` vs Muse snapshot `~52ed102`/`36f05c2`)

| ID | Finding (Muse summary) | Exact Code / Doc Location & Revision | Disposition | Severity (Demonstrated) | Scope Affected | Verification |
|---|---|---|---|---|---|---|
| **U-01** | EMA restarts at every fork (`(1+step)/(10+step)` → `2/11` at step 1); checkpoint curves confound progress with EMA window; raw readouts ≠ EMA export; stage-2 forks raw from stage-1 while stage-1 forked EMA from parent. | `upbn/train.py:122-124,246-255`; `upbn/acquire3.py:459,606,791`; `specs/spec_w2_r6s2.json:27-28`; `AUDIT_LEDGER.md` (`D12-20`); `reviews/20261213_eos/NEON.md`; `NIGHT_READOUT.md` §31.4 (`3b4a6ee`) | **CONFIRMED KNOWN** | **High** (for promotion/EMA comparisons; Low for raw-only historical NC1 deltas) | Historical EMA readouts, active raw-vs-EMA gap, future Track S generations (`G2`) | VERIFIED (CPU probe + code) |
| **U-02** | Rev.5 twin term damages plain twins (`h` 0/31, `k→ɡ` 26/73) via repulsive gradient on `e(twin)`. | `upbn/objective3.py:206-318`; `AUDIT_LEDGER.md` (`D12-16`); `FINDINGS.md` (`3b4a6ee`) | **CONFIRMED KNOWN** | **High** (scientific) | Historical rev.3–5 arms (already documented & scoped in `FINDINGS.md`) | VERIFIED (code + docs) |
| **U-03** | R6 stage-2 (`AB6n`/`AB6`) launched through a gate loophole ("rules 1 and 3" omitted rules 2 & 4); `B6d` fails plain-`k` preservation/FA; `A-only` already at `q=0.273`; `B6d`/`B6` have identical $d'$ (`0.85` vs `0.83`, criterion shift); stage-1 telemetry unread. | `docs/OBJECTIVE_R6.md:126-135`; `NIGHT_READOUT.md` §30.4 (`6b35c7e`, `3b4a6ee`); `reviews/20261213_r6_tradeoff/NEON.md` | **CONFIRMED KNOWN** | **High** (already scoped down in §30.4: stage 2 is a retention-term stress test, NOT a candidate recipe) | Active stage-2 (`AB6n`/`AB6`) interpretation | VERIFIED (docs + code) |
| **U-04** | R6 anchors (`L_keep`, `L_ret`) are blind to `flow_net` and `out_eos`. | `upbn/objective3.py:197-203,300,365`; `docs/OBJECTIVE_R6.md:136-137,153` (`3b4a6ee`) | **CONFIRMED KNOWN** | **Medium** (mechanism limitation, pre-registered swap test exists) | Active/future Track R (`AB6`) | VERIFIED (code + docs) |
| **U-05** | R6 `L_keep` anchors twin under NULL language (`lang_id=0`), leaving donor channel `w[kab]` unanchored; `frame_selection` is student-biased. | `upbn/objective3.py:183-194,288`; `docs/OBJECTIVE_R6.md:62-63,145-146,152` (`3b4a6ee`) | **DESIGN TRADE-OFF** (already documented in `OBJECTIVE_R6.md` §6) | **Medium** (inherent trade-off: anchoring under `kab` froze `w[kab]`) | Active/future R6 arms | VERIFIED (code + docs) |
| **U-06** | `verdicts.py:125-132` joint verdicts ignore twin false alarm and alignment coverage (an arm marking 100% of twins still passes `ACQUIRED`/`RETAINED`). | `experiments/nc1/verdicts.py:125-132` (`3b4a6ee`) | **CONFIRMED NEW** | **High** (fail-open readout verdict gate) | Future readouts (`AB6`/`AB6n`, `K0Lb`); historical NC1 checked manually with twins & coverage alongside | VERIFIED (CPU probe) |
| **U-07** | `verdicts.py:69-72` plan thresholds unvalidated (`absent_max: 2.0` → `SUPPORTED`, `acquired_min: True` passes `>0`, `spread: None` → `TypeError`). | `experiments/nc1/verdicts.py:69-72`; `AUDIT_LEDGER.md` (`D13-01` OPEN); `RECONCILIATION_THIRD.md` #5 (`3b4a6ee`) | **CONFIRMED KNOWN** (still unpatched on `HEAD`) | **Medium** (plan JSON is checked; `plan_nc1.json` has valid finite numbers) | Future verdict plans | VERIFIED (CPU probe) |
| **U-08** | `acquire3.py` resume does not lock manifest paths (`RESUME_LOCKED:53-59`), never checks `manifests_sha256` (`:661`), and computes `tok_sha` (`:456-458`) without checking it. | `upbn/acquire3.py:53-59,440-458,661` (`3b4a6ee`) | **PARTIALLY CORRECT** (**CONFIRMED NEW** for manifests; **INCORRECT/NO-OP** for tokenizer) | **High** (manifest swap on resume); **Info** (`tok_sha` unused by UPB encoder) | Future resumed runs (historical resumes used fixed queue paths; not known triggered) | VERIFIED (code) |
| **U-09** | Stopping regresses in every continuation; EOS refit prepared not run; `-3` threshold exploratory. | `FINDINGS.md:166-169`; `NIGHT_READOUT.md` §29.4, §31.4; `reviews/20261213_eos/NEON.md` (`3b4a6ee`) | **CONFIRMED KNOWN** (with nuance: §31.4 & EOS review show non-`yo` regression is unproven in several arms and parent baseline `0/188` vs `10/188` is unaligned) | **High** (promotion blocker) | Historical, active, future Track S | VERIFIED (docs) |
| **U-10** | Hostile default acquisition recipe: constant LR (`--lr-min-ratio 1.0`), encoder `20×` backbone LR, separate per-group clipping. | `upbn/acquire3.py:119-121,784-785`; `AUDIT_LEDGER.md` (`D12-21`); `docs/SUPERVISED_TRACK.md` §10.2 (`3b4a6ee`) | **CONFIRMED KNOWN** | **Medium** (deliberately matched in `K0`/`K0L`; `K0s` showed aggressive reduction kills acquisition) | Historical & active runs | VERIFIED (code + docs) |
| **U-11** | Interaction dropout lacks `1/(1-p)` rescale (`encoder.py:304-306`). | `upbn/encoder.py:304-306` (`3b4a6ee`) | **DESIGN TRADE-OFF** (Muse self-downgraded in Pass 2; ~1% measured impact; residual `inter_out` is zero-init) | **Low** | Historical/active/future (negligible measured impact) | VERIFIED (code + CPU probe) |
| **U-12** | Shuffled control defective by construction (`shuffle_map.get(base, base)` leaves unseen Kabyle segments true). | `upbn/encoder.py:278-279`; `FINDINGS.md:161-163` (`NDR-01`) (`3b4a6ee`) | **CONFIRMED KNOWN** | **Medium** (already scoped out of single-factor claims in `FINDINGS.md`) | Historical `hybrid−shuffled` comparisons only | VERIFIED (code + docs) |
| **U-13** | Canonical evaluator & probe scorer live on workers (not repo); probe scorer differed between workers (`OWN-41`); queued arm specs live only on workers. | `docs/evaluation.md:3-5,35-36`; `AUDIT_LEDGER.md` (`D12-08`, `D13-11`, `D13-12`); `reviews/20261212_nc1/specs/*` (`b8ecccc`, `3b4a6ee`) | **PARTIALLY CORRECT** (evaluator/scorer portability **CONFIRMED KNOWN**; recovery specs **ALREADY FIXED** in `b8ecccc`) | **Medium** | Reproducibility from repo alone | VERIFIED (docs + git tree) |
| **U-14** | Holdout `zˤ` twin panel underpowered vs UPB's own `holdouts.py` gate (24 plain `z` vs `min_twin_tokens=100`, `min_twin_speakers=20`). | `experiments/r9/next/holdouts.py:32,153-156`; `FINDINGS.md:57-58` (`3b4a6ee`) | **CONFIRMED KNOWN** (small-twin power explicitly stated in `FINDINGS.md:57-58`, though `≥20/24` bar in `SUPERVISED_TRACK.md` §9/§13.1 stays low-power) | **Medium** | Historical & active `zˤ` twin-preservation verdicts | VERIFIED (code + docs) |
| **U-15** | Twin term exposure confound: extra `contrast_batch=4` draws exclusively from marked rows (~2× gradient exposure on marked rows vs plain). | `upbn/acquire3.py:571-577,759-767`; `NIGHT_READOUT.md` §31.4 item 1c (`d5fd518`, `3b4a6ee`) | **CONFIRMED KNOWN** (explicitly documented in `d5fd518` §31.4 & `reviews/20261213_r6_tradeoff/NEON.md` H4) | **Medium** (scientific confound in `K0` vs seen-arm comparisons) | Historical & active comparisons | VERIFIED (code + docs) |
| **U-16** | Promotion gate §6 formal holes: (a) `UNCALIBRATED` languages (`hi/xh/yo`) can degrade silently; (b) `"else UNSUPPORTED, stated"` / `"or the gap is stated on its card"` allows promoting `G2` on PER alone without identity. | `docs/SUPERVISED_TRACK.md:100-108` (`3b4a6ee`); `reviews/20261213_eos/NEON.md` §4 | **CONFIRMED KNOWN** (overlap with EOS review §4, still unpatched in `SUPERVISED_TRACK.md`) | **High** (before any `G2` promotion) | Future `G2` promotion gate | VERIFIED (docs) |
| **U-17** | `--twin-pairs` uses naive `dict(x.split(":"))` (silent duplicates / self-pairs) whereas `--retain-pairs` uses strict `parse_pairs`. | `upbn/acquire3.py:559` vs `:339-351,580` (`3b4a6ee`) | **CONFIRMED NEW** | **Low** | Future malformed CLI calls (Note: `acquire3.py:408` DOES validate `--twin-pairs` via `parse_pairs`, but ONLY when `retain_weight > 0`!) | VERIFIED (code) |
| **U-18** | `--exclude-donor-segments` strips `ː` from utterance tokens (`:470`) but NOT from `excl` (`:467`); excluding `"aː"` silently fails to exclude rows with `aː`. | `upbn/acquire3.py:467,470` (`3b4a6ee`) | **CONFIRMED NEW** | **Low** (historical: no Kabyle holdout used `ː`) / **Medium** (future length holdouts) | Future quantity/geminate holdout experiments | VERIFIED (CPU probe) |
| **U-19** | `schema_v3.py:216-224` drops middle consonant when `≥3` non-tied consonants appear in one segment; mixed cons+vowel merges events. | `upbn/schema_v3.py:208-225` (`3b4a6ee`) | **DESIGN TRADE-OFF** (two-phase onset/release representation `e1`/`e2`; rare/malformed segments only) | **Low** | Edge-case IPA segments only | VERIFIED (CPU probe) |
| **U-20** | NaN CLI validation gaps: `--twin-keep-weight nan` trains silently as rev.5; `--ema-decay nan` silently disables EMA (`acquire3.py:397-405,606`). | `upbn/acquire3.py:380,394-406,590,606` (`3b4a6ee`) | **CONFIRMED NEW** (wider than Muse noted: `--twin-weight nan`, `--history-noise nan`, `--anchor-*-weight nan` also silently disable!) | **Low** | Future misconfigured runs | VERIFIED (CPU probe) |
| **U-21** | `tools/release/prepublish_check.py` (untracked): self-weakening working-tree allowlist (`:162`), `--diff-filter=AM` skips renames (`:175`), untracked `+++` injection drops lines & shifts line numbers (`:92,:183`). | `tools/release/prepublish_check.py:92,162,175,183`; `reviews/20261213_prepublish/NEON.md` (`b8ecccc`, `3b4a6ee`) | **CONFIRMED KNOWN** (tool is uncommitted & advisory-only; `reviews/20261213_prepublish/NEON.md` already rejected it as a blocking gate and found worse commit-history escapes) | **High** (if promoted to blocking gate; **Low** while uncommitted/advisory) | Future release/push workflow | VERIFIED (CPU probe + review doc) |
| **U-22** | `experiments/nc1/fetch.sh:28` accepts pre-existing non-empty `$dst/results.json` without verifying `.fetch_manifest.sha256` (still present after 4th review `64944b8`). | `experiments/nc1/fetch.sh:28`; `tests/test_nc1_fetch.py:73-74` (`64944b8`, `3b4a6ee`) | **CONFIRMED NEW** (nuance: `test_nc1_fetch.py:73` tests a post-fetch dir that *has* a manifest, not a manifest-less partial dir) | **Low–Medium** (historical 56 dirs verified by SHA-256 in `D13-04`; active risk only on interrupted legacy dir or local corruption) | Active/future peer fetches | VERIFIED (CPU probe) |
| **U-23** | Default Kabyle donor receipt copied (`run_train.sh:49`) without ever calling `upb_guard_donor` (`:27-29`). | `standalone/run_train.sh:27-29,40,49`; `experiments/r9/v3/DONOR_RECEIPT.json` (`3b4a6ee`) | **CONFIRMED NEW** (and sharper: default `DONOR_RECEIPT.json` uses a legacy schema lacking `manifest_sha256`, `dev_manifest_sha256`, `language`, and `licence_status`!) | **Medium** (provenance illusion on the primary Kabyle path) | Historical, active, and future default-Kabyle runs | VERIFIED (code + JSON) |
| **U-24** | Ledger gate source pin misses sourceless `.pyc`, `$UPB_CPE_ROOT` (`train_cpe_distill.py`/`neon_cpe/*`), and gate→hash→exec TOCTOU. | `standalone/guards.sh:49-60`; `standalone/run_train.sh:45`; `AUDIT_LEDGER.md` (`D13-03`) (`3b4a6ee`) | **PARTIALLY CORRECT** (`.pyc` = **CONFIRMED KNOWN** `D13-03`; `$UPB_CPE_ROOT` unpinned by gate = **CONFIRMED NEW**; TOCTOU = **DESIGN TRADE-OFF** given declared non-access-control threat model in `guards.sh:117-120`) | **Medium** (`CPE_ROOT` data-prep code unpinned); **Low** (`.pyc`/TOCTOU) | Active/future gated trainings | VERIFIED (code) |
| **U-25** | Launcher misses `argparse` abbreviations `--save` / `--resu` (`run_train.sh:19,21`, `guards.sh:105-115`). | `standalone/run_train.sh:19,21,36`; `standalone/guards.sh:105-115` (`3b4a6ee`) | **CONFIRMED NEW** (nuance: `--save 7` is silently overridden by appended `--save-every $STEPS`; `--resu` fails closed at line 24 if `results.json` exists, or skips `RESUME=1` log-handling nuance) | **Low** | Future manual/abbreviated invocations | VERIFIED (CPU probe) |
| **U-26** | `build_dose.py` REPORT omits `SUBSTRING`, `--hours`, STIT digest, existing audio set; `--hours -1` slices `order[:-24]` and emits `COMPLETE`. | `experiments/s1/build_dose.py` @ `ac2effa` → **`6df6d24`** (`3b4a6ee`) | **ALREADY FIXED** (in `ac2effa` + `6df6d24`: `RECEIPT.json` now records `path_substring`, `hours`, `toolkit.implementation` STIT `.py` digest, `missing_ids`, and line 55 rejects `h <= 0`, non-increasing `hours`, or `n_readers < 1`) | **Low** (historical French `R1`/`P1` non-reproducibility already logged in `D13-06`) | Historical French build only (already locked by SHA-256) | VERIFIED (git diff + code) |
| **U-27** | `standalone/keeper.py` budget fingerprint loses progress when completed entries are pruned (`52ed102`). | `standalone/keeper.py:116-120,218-222` @ `9469913` / `634d92f` / `ad6e490` (`3b4a6ee`) | **ALREADY FIXED** (`state["seen"]` is now a persistent monotonically growing set of `(id, run_id)` digests; Muse noted concurrent rewrite) | **Info** (fixed before deployment) | None (keeper not yet deployed) | VERIFIED (code) |
| **U-28** | Key missing experiment: matched UPB encoder vs legacy Unigram tokenizer (`Mixed23` lineage) in Track S. | `docs/SUPERVISED_TRACK.md` §10 (`:197-199`) (`3b4a6ee`) | **CONFIRMED KNOWN** (explicitly deferred in §10 due to budget; scientifically essential before claiming UPB-encoder value in Track S — see §7 below) | **High** (scientific attribution) | Future Track S roadmap | VERIFIED (docs) |

---

### 2B. `mynah-s2s` Findings (`mynah-s2s` @ `3a49097`)

| ID | Finding (Muse summary) | Exact Code / Doc Location | Disposition | Severity (Demonstrated) | Scope Affected | Verification |
|---|---|---|---|---|---|---|
| **M-01** | `freeze.py:48-51,75-77` takes `--g2p-tables`/`--keep-stress` as manual CLI flags unchecked against training stage/config; `server.py:83-102` silently falls back to `v1` / `False` on corrupt/list manifest; `check_manifest(["xx"], [])` passes silently; manifest pins `"v2"` string, not table hashes. | `labs/phoneme_tts/freeze.py:48-51,75-77`; `hybrid/tts/phonemes/server.py:74-103`; `labs/phoneme_tts/g2p/README.md:12-14` (`3a49097`) | **PARTIALLY CORRECT** (all parts **CONFIRMED NEW** EXCEPT `manifest_keep_stress` on JSON list `[1,2,3]` raises unhandled `AttributeError` rather than returning `False`) | **High** (silent pronunciation corruption on bad freeze/corrupt manifest or post-freeze `v2` edits) | Production serving & future freezes (`v2` models) | VERIFIED (CPU probe) |
| **M-02** | `D3`: Manifest is not a complete frontend contract — omits per-language G2P backend, `espeak` version, and lexicon hash/version; `profiles/africa.json` sets `"g2p_tables":"v2"` while training `sw`/`am` on `espeak`. | `labs/phoneme_tts/freeze.py:31-36,74-78`; `hybrid/tts/phonemes/frontend.py:36-37`; `hybrid/tts/phonemes/inproc_build.py:47-65`; `labs/phoneme_tts/profiles/africa.json:3,13-24` (`3a49097`) | **CONFIRMED NEW** | **High** (serving/training backend mismatch for `v2` African models with `sw`/`am` rules) | Future `v2` freezes & serving | VERIFIED (code + JSON) |
| **M-03** | `recipe.py:242-250` skips existing `*_ipa.jsonl` / `*_aligned.jsonl` without hashing G2P tables, flags, or `espeak` version. | `labs/phoneme_tts/recipe.py:211-221,247-250` (`3a49097`) | **CONFIRMED NEW** | **High** (silent stale-label reuse across table/flag edits) | Future `mynah-s2s` training runs | VERIFIED (code) |
| **M-04** | Training/serving G2P parity bug in `recipe.py` / `ipa_words.py main()`: `main()` phonemizes aligner words verbatim (`sera/mkataba` → `seramkataba`), whereas `v2` serving & `label_words.analyse` split to `sera m̩kataba`. | `labs/phoneme_tts/ipa_words.py:270`; `labs/phoneme_tts/label_words.py:48`; `hybrid/tts/phonemes/frontend.py:399` (`3a49097`) | **CONFIRMED NEW** | **High** (guaranteed train/serve mismatch for any `v2` profile run via `recipe.py`, incl. `africa.json`) | Future `v2` training runs via `recipe.py` (historical `v1` unaffected; `v2` micro-run used `label_words`) | VERIFIED (CPU probe) |
| **M-05** | `D4`: `v2` word splitting (`split_token_v2`) applies to `espeak` languages too, contradicting `g2p/README.md:20` ("espeak-ng languages are not affected by the version"). | `labs/phoneme_tts/ipa_words.py:232-233`; `labs/phoneme_tts/g2p/README.md:20` (`3a49097`) | **CONFIRMED NEW** | **Medium** (affects mixed `v2` models with `espeak` languages like `sw`/`am` or future EU+AFR `v2`) | Future `v2` models with `espeak` languages | VERIFIED (CPU probe) |
| **M-06** | `D5`: Opposite number policies (`rules v2` drops digits via `drop_symbols`, `ipa("watu 42","sw")=="watu"`; `LexiconG2P` reads numbers; `build_lexicon --numbers` under `rules v2` yields empty skipped entries) + alphanumeric `abc123def` → `abkdef`. | `labs/phoneme_tts/ipa_words.py:152-158,174-175,199-201`; `labs/phoneme_tts/build_lexicon.py:52-53,93-97`; `hybrid/tts/phonemes/frontend.py:179-185`; `hybrid/text/normalize.py:49-55`; `hybrid/text/chunker.py:11-12` (`3a49097`) | **CONFIRMED NEW** (with crucial downgrade from our probe: `hybrid.text.normalize` covers **86 languages including all 12 EU/AFR languages**, expanding both `watu 42` and `abc123def` in engine-served sessions!) | **Medium** (`build_lexicon --numbers`, direct `PhonemeFrontend`/`server.py` callers without normalizer, MLS training data with digits) — **Low** in full engine serving | Direct talker callers, lexicon builder, future MLS `v2` training | VERIFIED (CPU probe) |
| **M-07** | Mixed-G2P sample sentences use one `--g2p` (first added language) for all sample languages (`recipe.py:116`, `smoke_config.py:88`); `eval_samples.py:57` matches min-WER ref (hides language confusion); `SAMPLES` covers 9/14 EU languages. | `labs/phoneme_tts/recipe.py:116`; `labs/phoneme_tts/smoke_config.py:21-49,88`; `labs/phoneme_tts/eval_samples.py:57` (`3a49097`) | **CONFIRMED NEW** | **Medium** (distorts trainer sanity-check WER; does not corrupt training loss) | Training diagnostics only | VERIFIED (code) |
| **M-08** | `rule_g2p.backend_for_map` with `rewrites_json` crashes with `TypeError: phonemize() got an unexpected keyword argument 'keep_stress'`. | `labs/phoneme_tts/rule_g2p.py:108-113`; `labs/phoneme_tts/ipa_words.py:173` (`3a49097`) | **CONFIRMED NEW** | **Medium** (documented CLI path `compare --rewrites` is broken) | Offline G2P comparison tooling | VERIFIED (CPU probe) |
| **M-09** | `swahili_penultimate_stress` with no nuclei returns raw input (stress marks intact); Amharic override runs through handler + rewrites (non-terminal, currently harmless). | `labs/phoneme_tts/ipa_words.py:84-85,135-148`; `labs/phoneme_tts/g2p/v2/am.post.json` (`3a49097`) | **CONFIRMED NEW** | **Low** | Edge-case vowel-less tokens / future Amharic overrides | VERIFIED (CPU probe) |
| **M-10** | `words_of(..., "v99")` silently falls back to `v1`, while `RuleG2P(version="v99")` raises. | `labs/phoneme_tts/ipa_words.py:232` vs `:34-35` (`3a49097`) | **CONFIRMED NEW** | **Low** | Direct lab API callers (serving validates via `g2p_tables_of`) | VERIFIED (CPU probe) |
| **M-11** | `backends_for("v1")` returns global `BACKENDS` dict directly (mutable aliasing); `LexiconG2P` mutates `hits`/`oov`/`oov_words` without a lock. | `hybrid/tts/phonemes/frontend.py:174,229-233,318-319` (`3a49097`) | **CONFIRMED NEW** | **Low** (counter race only; IPA output unaffected) | Multi-threaded serving telemetry / dynamic registration | VERIFIED (CPU probe) |
| **M-12** | Tool-LoRA (`scripts/train_africa_tools_lora.py`): unseeded torch LoRA init, per-example AdamW/no schedule/no eval/blind merge, prefix-tokenization loss mask assumption, v4 legacy price mismatch (self-corrected by Muse to v4 only), lab-only v7/v8 data, **D6**: `--data v8` now includes v9 `city` domain and `flows.cases` includes `HELD_LANGS` if present in `--flows-texts`. | `scripts/train_africa_tools_lora.py:137-140,196-215,228-231,238,243,273-292`; `hybrid/lab/african/flows.py:251`; `hybrid/lab/african/generic_tools.py:45` (`3a49097`) | **CONFIRMED NEW** (note minor inaccuracy: Muse called it "SGD per-esempio" when `:231` uses `AdamW` with batch size 1) | **Medium** (`D6` v8 drift & `HELD_LANGS` leakage risk in v10; unseeded/unvalidated merge; v4 mismatch is legacy-only) | Reproducibility & future LoRA training runs | VERIFIED (CPU probe + code) |
| **M-13** | Evaluation methodology biases in `mynah-s2s`: checkpoint selection on FLEURS test set, stress validated "by ear", Omni CTC circularity (aligner = scorer), silent utterance dropping in aligner/`ipa_words`, e2e caller pre-filter (`ratio >= 0.6`), small `n=30` / unseeded `temp=0.3` / clustered `37/40`, LoRA restaurant template transfer & winner's curse, Context-G2P held-out accuracy measures training-G2P fidelity. | `labs/phoneme_tts/README.md:24-34,45-46`; `labs/phoneme_tts/fleurs_eval.py:31-42,61-69`; `labs/phoneme_tts/ipa_words.py:271-273` (`3a49097`) | **CONFIRMED KNOWN** (several limits — e.g. stress by ear, single voice, v2 maturity — are already disclosed in `README.md` and `g2p/v2/README.md`; methodological critique of Omni circularity, adaptive test selection, and clustered `37/40` is **CONFIRMED NEW** as an explicit audit) | **Medium** (scientific/evidential strength, not broken code) | Historical & future `mynah-s2s` evaluation claims | VERIFIED (code + docs) |
| **M-14** | Untracked `scripts/runtime_collector.py`: `rsync` with `check=False` and discarded output, heartbeat advances over stale peer data, non-atomic writes, hardcoded literal home path to an evacuation directory. | `scripts/runtime_collector.py:13,27,47-49` (untracked in `mynah-s2s`) | **CONFIRMED NEW** | **High** (if committed: violates public-repo home-path rule; operationally: false-green monitoring) | Local ops script (untracked; MUST NOT be committed as-is) | VERIFIED (code) |
| **M-15** | CI workflow `.github/workflows/hybrid-tests.yml` does not trigger on `labs/**` changes despite G2P tables and `ipa_words.py` living in `labs/phoneme_tts/`. | `.github/workflows/hybrid-tests.yml:5-10` (`3a49097`) | **CONFIRMED NEW** | **Medium** (table/G2P commits bypass CI completely) | Future `labs/phoneme_tts/**` PRs/pushes | VERIFIED (YAML) |

---

## 3. Exact Evidence & Reproducible CPU Probes

All probes below were executed read-only on CPU (Python 3, PyTorch `2.7.1`, zero repository writes, zero GPU calls).

### 3.1 UPB Probes (`upb` @ `3b4a6ee`)

1. **EMA fork reset (`upbn/train.py:122-123`)**
   - `ema_decay_at(step, 0.999) = min(0.999, (1 + step) / (10 + step))`
   - Observed values:
     - `step=1`: `d=0.181818`, `τ=1.2` steps — **81.8% of parent EMA is overwritten on step 1**
     - `step=10`: cumulative parent EMA weight $\prod_{s=1}^{10} d_s = \mathbf{0.000060}$ (**0.006%** left)
     - `step=250`: `d=0.965385` (`τ=28.9`); `step=500`: `d=0.982353` (`τ=56.7`); `step=1000`: `d=0.991089` (`τ=112.2`); `step=2000`: `d=0.995522` (`τ=223.3`).
   - Confirmed in `reviews/20261212_nc1/specs/spec_w2_r6s2.json:27-28,59-60,98-99,135-136`: stage-2 (`AB6n`, `AB6`) passes `--parent-weights raw` from stage-1 (`A/train/checkpoint_001000.pt`), whereas stage-1 forked from `--parent-weights ema` of `W2-HYBRID` and promotion exports EMA (`SUPERVISED_TRACK.md` §6).

2. **`experiments/nc1/verdicts.py` fail-open joint verdicts & unvalidated plan thresholds**
   - Synthetic arm `A` and `AB` with **100% twin false alarms** (`twin_marked=24/24`, `twin_decoded_twin=0/24`) and **66.7% alignment coverage** (`target_scored=100/150`, `marked_and_identity=100`):
     - `V.judge(plan_j, {"zx": table_j})["arms"]` → `{'A': {'A': {'value': 100, 'marked': 100, 'verdict': 'ACQUIRED'}}, 'AB': {'A': {'value': 100, 'marked': 100, 'verdict': 'RETAINED'}}}`.
   - Unvalidated plan thresholds:
     - `absent_max=2.0, acquired_min=3.0` on a control with margin `1.0` → `{'status': 'SUPPORTED', 'control_arm': 'A', 'control_margin': 1.0}` (vacuous control).
     - `acquired_min=True, spread=0` → accepted without `ValueError` (Python `bool` is subclass of `int`).
     - `spread=None` → unhandled `TypeError: '>=' not supported between instances of 'NoneType' and 'int'`.

3. **`upbn/acquire3.py` segment exclusion asymmetry (`:467` vs `:470`)**
   - Input `--exclude-donor-segments "aː"` on utterance `"baːba"`:
     - `excl = {v2.base_segment_key(v2.normalize_ipa("aː", seg_cfg))}` → `{'aː'}` (`base_segment_key` preserves `ː`).
     - Utterance check: `[v2.base_segment_key(t.text).replace("ː", "") for t in v2.segment_utterance("baːba", seg_cfg)]` → `['b', 'a', 'b', 'a']`.
     - `any(k in excl for k in keys_stripped)` → **`False`**. Every row containing `aː` silently passes!

4. **`upbn/acquire3.py` CLI NaN checks & `argparse` abbreviations**
   - `A3.parse(base + ["--save", "7", "--resu", "c.pt"])` → `save_every='7'`, `resume=PosixPath('c.pt')`.
   - `A3.parse(base + ["--save", "7", "--save-every", "1000"])` → `save_every='1000'` (last-wins silently discards `--save 7` because `run_train.sh:19` only checks exact `--save-every`).
   - `A3.parse(base + ["--twin-keep-weight", "nan", "--ema-decay", "nan", "--twin-weight", "nan", "--history-noise", "nan"])`:
     - `twin_keep_weight < 0` → `False`; `twin_keep_weight > 0` → `False` (bypasses validation, disables `keep`).
     - `ema_decay > 0` → `False` (silently sets `ema = None`).
     - `twin_weight > 0` → `False` (silently disables contrast pass).
     - `history_noise < 0` → `False` and `history_noise > 0` → `False` (silently disables history noise).
     - Meanwhile `not (0.0 <= nan <= 1.0)` → `True` (caught only for `*_frame_frac`).

5. **`tools/release/prepublish_check.py` (untracked) diff-parser escapes**
   - Added line `++hf_ABCDEFGHIJKLMNOPQRSTUVWXYZ123456` → `added_lines()` drops it completely and misnumbers the next line as `2` instead of `3`; `check()` returns `[]`.
   - Added line `++ /dev/null` followed by `+hf_ABCDEFGHIJKLMNOPQRSTUVWXYZ123456` → `added_lines()` sets `path = None` and stops scanning the rest of the file; `check()` returns `[]`.

6. **`experiments/nc1/fetch.sh:28` unverified pre-existing `results.json`**
   - Directory `$X/A/g` containing ONLY `results.json` (`{"status":"INCOMPLETE"}`), zero `.wav` files, zero `.fetch_manifest.sha256`, with `UPB_PEER_SSH=nonexistent_host`:
     - `upb_fetch A g` → **`RC=0`** (silently treats corrupt/incomplete directory as peer-verified).

7. **`upbn/schema_v3.py:216-224` rare multi-base segments**
   - `segment_feature_vector("ptk", False, False)` → `e1_place_bilabial`, `e2_place_velar` (alveolar `t` dropped).
   - `segment_feature_vector("pa", False, False)` → merges `is_consonant`, `is_vowel`, `e1_place_bilabial`, `e1_voiced`, `e1_back_front`.

### 3.2 `mynah-s2s` Probes (`mynah-s2s` @ `3a49097`)

1. **Manifest fail-open & `check_manifest` (`hybrid/tts/phonemes/server.py`)**
   - Corrupt JSON `"{corrupt json"` → `manifest_g2p_tables` returns `"v1"`, `manifest_keep_stress` returns `False`.
   - JSON list `"[1, 2, 3]"` → `manifest_g2p_tables` returns `"v1"`, **`manifest_keep_stress` raises `AttributeError: 'list' object has no attribute 'get'`** (correction to Muse!).
   - Unknown version `{"g2p_tables": "v99"}` → raises `ValueError` (works as documented).
   - `check_manifest(["xx", "zz"], [])` → **returns `None` silently** (`if trained else []`).

2. **`v2` word splitting on `espeak` languages & `words_of` version fallback (`labs/phoneme_tts/ipa_words.py`)**
   - `words_of("l'amico a/b c,d", "it", "v1")` → `["l'amico", 'a/b', 'c,d']`
   - `words_of("l'amico a/b c,d", "it", "v2")` → `["l'amico", 'a', 'b', 'c', 'd']` (contradicts `g2p/README.md:20`).
   - `words_of("a/b", "sw", "v99")` → `['a/b']` (silent `v1` fallback), whereas `RuleG2P("sw", version="v99")` raises `ValueError`.

3. **Training/serving parity on compound tokens (`ipa_words.py` vs `label_words.py` vs `PhonemeFrontend`)**
   - `ipa_words.phonemize_words(RuleG2P("sw", version="v2"), ["sera/mkataba"])` → `['seramkataba']` (what `recipe.py` → `ipa_words.py main()` writes).
   - `label_words.analyse("sera/mkataba", "sw", be_sw_v2)` → `[('split', 'sera m̩kataba', ['sera', 'mkataba'])]`.
   - `PhonemeFrontend({"sw": "rules"}, g2p_tables="v2").ipa("sera/mkataba", "sw")` → `'sera m̩kataba'`.

4. **Numbers, alphanumerics, `build_lexicon --numbers`, and engine normalizer coverage**
   - `PhonemeFrontend({"sw": "rules"}, g2p_tables="v2").ipa("watu 42", "sw")` → `'watu'` (digits silently dropped).
   - `PhonemeFrontend({"sw": "rules"}, g2p_tables="v2").ipa("abc123def", "sw")` → `'abkdef'`.
   - `ipa_words.phonemize_words(RuleG2P("sw", version="v2"), ["0", "1", "42"])` → `['', '', '']` (`build_lexicon --numbers` produces 0 numeric entries under `rules v2`).
   - **Engine normalizer check (`hybrid/text/normalize.py`):** `len(LANGS) == 86`; ALL 12 tested languages (`it, en, fr, sw, am, zu, yo, ha, lg, rw, xh, sn`) are in `LANGS`, e.g.:
     - `normalize("watu 42", "sw")` → `'watu arobaini na mbili'`
     - `normalize("abc123def", "sw")` → `'abc moja mbili tatu def'`
     - `normalize("watu 42", "zu")` → `'watu amashumi amane nambili'`
     - `normalize("watu 42", "yo")` → `'watu ogójì ó lé èjì'`

5. **Postprocessors, `rule_g2p.backend_for_map`, aliasing, and Tool-LoRA**
   - `swahili_penultimate_stress("ˈstr")` → `'ˈstr'` (preserves input stress mark instead of stripped form).
   - `RuleG2P("am", version="v2")` override runs through `amharic_sixth_order` and `rewrites`: hypothetical override `"abɨ"` becomes `"ab"` (currently harmless on `"አስተማሪ": "ʔastəmari"`).
   - `rule_g2p.backend_for_map("labs/phoneme_tts/g2p/v2/zu.csv", rewrites_json=rw)` → `ours_of(["abantu"], be)` raises **`TypeError: backend_for_map.<locals>.phonemize() got an unexpected keyword argument 'keep_stress'`**.
   - `PF.backends_for("v1") is PF.BACKENDS` → `True`; `PF.backends_for("v2") is PF.BACKENDS` → `False`.
   - `train_africa_tools_lora.examples(False)` (v4 legacy) has **6 price mismatches** (`320` in `product_result` vs `180`/`95` in target).
   - `"city" in flows.DOMAINS` → `True` (`--data v8` drifted); `flows.cases` with `"ny"` (in `generic_tools.HELD_LANGS`) produces training cases for `['en', 'ny']`.

---

## 4. Historical Impact Assessment (Invalid vs. Limited-but-Useful Evidence)

Do **NOT** recommend blanket reruns. Distinguish cleanly:

| Evidence / Artifact | Status | What is affected vs. what still stands |
|---|---|---|
| **Held-out `zˤ` marking (3 seeds, 2 parents) + causal interventions** (`FINDINGS.md`) | **VALID (within scope)** | Stands as measured for **modifier marking** (not consonant identity). Unaffected by `D12-20` (raw weights evaluated consistently across arms) or `verdicts.py` (scored directly with twin FA & coverage reported). |
| **Held-out `zˤ` joint identity & core-lane `q` negative** (`FINDINGS.md`, `NIGHT_READOUT.md` §24–27) | **VALID (within scope)** | One-vs-rest calibrated identity (`D12-15` fixed) and spectral audit stand. Seed-2 non-replication (`30/150` vs flat `31/150`) and `q` core-lane negative (`0.05`) are real, not artifacts of Muse's code bugs. |
| **Historical `hybrid − shuffled` comparisons** | **INVALID as single-factor control** | Already classified in `FINDINGS.md` (`NDR-01`): 28/67 Kabyle segments kept true vectors. Remains descriptive only; no rerun needed unless a Track C paper requires it. |
| **Rev.3–5 acquisition arms (`seen`, `A-only`, `B-only`, `A→B`, `B→A`)** | **LIMITED BUT USEFUL (do not rerun)** | Confounded by rev.5 twin repulsion (`D12-16`: destroys plain `h`/`k`), constant LR, raw-weight evaluation, and `contrast_batch` oversampling (`U-15`). Still valid for establishing (a) `A→B` partial retention & replicated order effect (`27`/`26` tokens), (b) rehearsal retains `A` (`121`), (c) diagnostic merge failure, and (d) why rev.5 repulsion must be retired. |
| **Rev.6 stage-1 (`B6d`, `B6`) & active stage-2 (`AB6n`, `AB6`)** | **LIMITED BUT USEFUL (do not cancel/rerun)** | Stage 1 cleanly falsified both `B6d` (k→q leak, `d'=0.85`) and `B6` (criterion shift, `d'=0.83`). Active stage-2 (`AB6n`/`AB6`) is **invalid as a consolidation candidate**, but **still scientifically informative** as a 1-factor stress test of `L_ret` under high drift (per §30.4 item 7). Must be read WITH `plain k judged q`, coverage, and `d'` (not via unpatched `verdicts.py`). |
| **Plain supervised Kabyle (`K0`, `K0b`, `K0L`, active `K0Lb`) & `K0s`** | **LIMITED BUT USEFUL (awaiting pending readouts)** | `K0`/`K0b`/`K0L` counts stand for raw weights. **Cannot yet support promotion or "exposure explains gap" claims** (§31.4): pending `K0Lb`, `K0L`'s 73-token full `q` panel, parent preservation panels (`K0b`/`K0L`/`K0s`), common non-capped utterance reanalysis, and **EMA weight readouts** on existing checkpoints. |
| **French Round 1 (`FS0`, `FR1`, `FP1`, `FP1b`)** | **VALID as trained (non-rebuildable historical subsets locked by SHA-256)** | `P1` used STIT selector v1 (`D13-08`), shown 223/235 identical to v2 with identical coverage (`SUPERVISED_TRACK.md` §11.3). Historical build cannot be recreated from its `REPORT.json` (`D13-06`), so keep locked manifest hashes; no rerun needed. |
| **Published `mynah-s2s` `v1` models (`eu14-s9-15000`, `africa-a6-11000`, `Mixed23`)** | **UNAFFECTED by `v2` bugs; LIMITED by eval methodology** | `v1` tables are frozen with SHA-256 tests (`g2p/v1/SHA256SUMS`); `v2` parity bugs (`M-04`, `M-05`) do not affect released `v1` models. Their FLEURS/LoRA quality claims are limited by Omni circularity, `n=30`, adaptive checkpoint selection, and unseeded runs (`M-13`), not broken serving code. |

---

## 5. New Findings NOT Identified by Muse

Six substantive issues across training architecture, optimization, evaluation, and tooling were discovered during this independent audit and were missed by Muse:

### N-1. Architectural Root Cause of Base-vs-Modifier Trade-off: `UPBEncoder.front_norm` Base Attenuation (`upb/upbn/encoder.py:130-139, 299-316`) — **High (Scientific / Track C)**
- **Mechanism:** In `hybrid_v3`, `self.additive = nn.Linear(105, 256, bias=False)` uses default Kaiming-uniform init (`std ≈ 0.056`), yielding `||core(z)|| = 3.547`, whereas `self.modifier = nn.Parameter(randn * 0.5)` with `mod_gate.bias = 2.0` (`σ(2.0) = 0.881`) yields `||mod(ˤ)|| = 7.033` — **2.0× larger than the entire base consonant at initialization**.
- Immediately afterwards, `self.front_norm = nn.LayerNorm(256)` normalizes `core + s * mod` to fixed norm `16.0` (followed by a second hyperspherical normalization `out / out.norm * out_gain` at line 316).
- **CPU probe on `UPBEncoder(EncoderConfig(arm="hybrid_v3"))` (`probe_front_norm.py`):**
  - `strength = 0.00`: `cos(front_norm(zˤ), front_norm(z)) = 1.000`, projection onto base = `1.000`
  - `strength = 0.50`: `0.661`
  - `strength = 0.75`: `0.476`
  - `strength = 1.00`: **`0.348`** (base consonant amplitude is crushed by **65%** before entering `ctx_blocks`!)
  - `strength = 1.25`: `0.260` · `strength = 1.50`: `0.198` · `strength = 2.00`: `0.116`.
- **Scientific impact:** Directly explains why `FINDINGS.md` observes a sharp marking-vs-base trade-off above `s = 0.75` (`decoded z`: `0.87 → 0.85 → 0.75 → 0.47 → 0.20`), why lowering modifier strength `1.0 → 0.8` in seed 2 immediately restores `decoded z` (`41 → 108`, `NIGHT_READOUT.md` §28.5), and why the swap diagnostic (§28.4) localized seed-2 base loss to the post-`front_norm` encoder layers.
- **Minimal fix (next encoder revision):** Apply `front_norm` to `core` *before* adding a norm-bounded/residual modifier (`h = front_norm(core) + mod_scale * (gate @ modifier)` with controlled init `std ≈ 0.1–0.2`), so modifier amplitude cannot algebraically compress the base consonant.

### N-2. Unweighted 50:1–186:1 EOS BCE Class Imbalance & Long-Utterance Prior Shift (`upb/upbn/objective3.py:93-99`, `upbn/train.py:194-199`) — **High (Optimization / Stopping)**
- **Mechanism:** `_eos_loss` averages binary cross-entropy across all `shifted` frames in the batch (`~50` non-EOS frames : `1` EOS frame for 4 s parent rows; **`~186 : 1`** for 14.9 s MLS French rows!) with `pos_weight = 1.0` and `eos_weight = 0.1`, while `L_flow`, `L_twin`, `L_keep`, `L_ret`, and `anchor_terms.a_z` **all exclude the terminal EOS slot `n_i`** (`mask[:, n_i] == False`).
- **Consequence:** (1) Mixing 50% MLS French (~14.9 s) with 50% parent (~4 s) shifts the effective EOS positive frame prior from `~2.0%` to `~0.85%` (a `~−0.85` logit bias shift solely from utterance length!), pushing `out_eos.bias` downward; (2) per-step gradient on the single positive EOS frame is scaled by `~0.1 / 500 = 2e-4`, easily swamped by backbone drift; (3) total `eos_loss` telemetry is 99% non-EOS frames, hiding positive-EOS logit collapse until utterances hit the frame cap.
- **Minimal fix:** Log positive-frame and negative-frame EOS loss/mean-logit separately (zero training change, immediate visibility), and in the next trainer revision normalize EOS loss **per utterance** (or balance positive/negative EOS frames via fixed `pos_weight` matched to parent median length) and extend `anchor_terms.a_z` to `shifted` so the terminal EOS hidden state `z[:, n_i]` is anchored too.

### N-3. Broken Unmerged STIT Branch Dependency on `upb/main` (`experiments/s1/build_dose.py:33`, `ac2effa` / `6df6d24`) — **High (Tooling / Reproducibility)**
- Commit `ac2effa` on `upb/main` added `from stit import receipt as RCP`, and `tests/test_build_dose_rebuild.py` tests against it.
- However, `src/stit/receipt.py` exists **only** on unmerged local branch `mynah-stit:feature/dataset-receipt` (`4a28e9c`), **not** on `mynah-stit:main` (`66eb14b`) or on the workers' installed pin (`~/upb-runtime/stit/current`). Running `build_dose.py` from `upb/main` against the documented canonical STIT pin crashes with `ImportError`.
- **Minimal fix:** Review and merge `feature/dataset-receipt` into `mynah-stit:main` and update the worker STIT pin (or guard/version-pin `config/pins.json`).

### N-4. Left-Endpoint Threshold Bias in `experiments/r9/next/identity_calib.py:82-88` — **Medium (Evaluation Methodology)**
- `best_threshold(pos, neg)` scans `sorted(set(pos + neg))` ascending and updates only on **strict `s > best[0]`**, using `v >= t` for positives.
- On well-separated real speech (`AUC 0.98–0.998`) or any flat Youden-$J$ plateau, this systematically selects the **lowest (most permissive) threshold** rather than the midpoint of the optimal plateau — contributing to negative calibrated thresholds (`t = −2.57` for `q`) that inflate false alarms on ambiguous/lenited synthesized stops (`B6d` plain `k`: only `5/73` greedy `q`, yet `29/73` judged `q`).
- **Minimal fix:** When moving identity scoring to `stit.identity`, select the midpoint of the optimal Youden plateau (and report speaker-weighted balanced accuracy + continuous threshold-free ROC-AUC / $d'$ alongside operating-point counts).

### N-5. Wider NaN Silent-Disable Surface in `upbn/acquire3.py` (`:380, 394-406, 590`) — **Low (Code Hygiene)**
- Beyond Muse's `--twin-keep-weight nan` and `--ema-decay nan`, `--twin-weight nan`, `--history-noise nan`, and `--anchor-z-weight / --anchor-eos-weight nan` all pass validation and silently disable their respective terms (while `--lr-* nan` / `--clip nan` explode on step 1). Replace scattered `< 0` checks with a single `math.isfinite` validator over all float CLI flags.

### N-6. `manifest_keep_stress` Unhandled Crash on Non-Dict JSON (`mynah-s2s/hybrid/tts/phonemes/server.py:87`) — **Low (Correction to Muse)**
- Muse claimed `manifest_keep_stress` silently returns `False` on list JSON (`[1, 2, 3]`) just like `manifest_g2p_tables`. In reality, line 87 executes `json.loads(m.read_text()).get("keep_stress", False)` without an `isinstance(..., dict)` check, raising unhandled `AttributeError` (ironically crashing on lists while failing open on corrupt JSON!). Fixing both functions to parse once and fail closed on any unreadable/malformed/non-dict manifest closes both bugs cleanly.

---

## 6. Independent Assessment of UPB's Scientific Direction

1. **The Track S / Track C split is the right strategic pivot.**
   - Track C has produced honest, rigorous, falsified science: `hybrid_v3` demonstrably composes **modifier marking** for held-out emphatic sibilants (`zˤ`, 3 seeds, 2 parents, causal necessity/sufficiency), while **failing** core-lane composition (`q` → `k`) and failing seed replication on full realized phoneme identity (seed 2 loses frication, likely amplified by `front_norm` attenuation **N-1**).
   - Track S correctly recognizes that practical multilingual TTS expansion in this ecosystem (`EU14 → Mixed23`, now `G1 → French / Kabyle`) is driven by **plain supervised training + replay**, not zero-shot composition or bespoke repulsive contrast losses.
2. **The biggest scientific risk is NOT a missing custom loss — it is unvalidated foundations & confounded baselines.**
   - Right now, **every** Track S / Track R acquisition arm is evaluated on **raw weights at constant peak LR**, while promotion requires **EMA weights** (whose EMA is reset at step 1 by `D12-20`). Until existing `K0`/`K0b`/`K0L`/`parent` checkpoints are evaluated on **matched EMA weights** and on **Omni WER + speaker similarity + Tier-A stopping (M1–M3, M5)**, the team does not actually know whether Track S has a stopping problem on EMA weights, nor whether `G1` is a sound base for `G2`.
3. **Incremental model consolidation remains unsolved — and `G2` (joint French + Kabyle from `G1`) is pragmatic engineering, not continual consolidation.**
   - Sequential `A→B` loses `A` partially (`110 → 89`, `111 → 85`) in two seeds; weight merging fails (`NIGHT_READOUT.md` §29.3); `A→J` (rehearsal) retains `A` (`121`). Joint multi-language expansion from `G1` with replay is the right practical path to build `G2`, provided its claims are scoped accurately as **staged joint expansion with replay**, not rehearsal-free continual learning.

---

## 7. Prioritized Minimal Fixes (Ordered by Risk-Reduction per Line Changed)

### Priority 1 — Immediate (Zero GPU, before reading `AB6`/`AB6n`/`K0Lb` or freezing any `v2` model)
1. **`upb/experiments/nc1/verdicts.py` (`U-06`, `U-07`):**
   - Validate all plan thresholds (reject `bool`, non-finite, `None`, margin thresholds outside `[-1, 1]`, `spread < 0`, `acquired_min <= 0`).
   - Add mandatory twin false-alarm ceiling (`twin_marked / twin_scored <= fa_max` or `twin_decoded_twin >= twin_min`) and alignment-coverage floor (`target_scored / target_read >= cov_min`) to `kind == "joint"` verdicts, failing closed to `INCONCLUSIVE`/`FAILED_TWIN` when violated.
2. **`mynah-s2s/hybrid/tts/phonemes/server.py` & `labs/phoneme_tts/freeze.py` (`M-01`, `M-02`, `N-6`):**
   - Make `manifest_g2p_tables` and `manifest_keep_stress` fail-closed on unreadable, corrupt, or non-dict `manifest.json` (absent file only → legacy `v1`/`False` if explicitly allowed for legacy folders, or require `manifest.json` present).
   - Fix `check_manifest`: empty `trained` must raise `ValueError` (never silently allow all languages).
   - In `freeze.py`: derive `g2p_tables`, `keep_stress`, per-language `g2p` map, and `espeak` version from the stage/run config (refuse mismatch); record SHA-256 hashes of `g2p/<version>/*.{csv,json}` and any bundled `lexicon/*.tsv` in `manifest.json` (verified at server start).
3. **`mynah-s2s/labs/phoneme_tts/recipe.py` & `ipa_words.py` (`M-03`, `M-04`, `M-05`, `M-15`):**
   - Route `v2` labeling in `recipe.py` through `label_words` (or apply `split_token_v2` in `ipa_words.py` with word-timestamp preservation) so training labels match `v2` serving (`sera m̩kataba`, never `seramkataba`).
   - Write a `.meta.json` sidecar (input SHA-256, `g2p`, `g2p_tables`, table-dir SHA-256, `keep_stress`, `espeak` version) beside `*_ipa.jsonl` and only skip when the sidecar matches.
   - Restrict `split_token_v2` to `rules` backends (or update `g2p/README.md` + tests explicitly if `espeak` splitting under `v2` is intentional).
   - Add `labs/phoneme_tts/**` to `.github/workflows/hybrid-tests.yml` `push`/`pull_request` `paths`.
4. **`upb` + `mynah-stit` sync (`N-3`):**
   - Merge `mynah-stit:feature/dataset-receipt` (and `fix/third-review-select-identity`) into `mynah-stit:main` after review, and align worker STIT pins so `build_dose.py` on `upb/main` does not crash on import.

### Priority 2 — Before Starting Any New Trainer Revision or `G2` Run
5. **`upb/upbn/acquire3.py` & `train.py` (Trainer rev.7 — `U-01`, `U-08`, `U-17`, `U-18`, `U-20`, `N-2`, `N-5`):**
   - **EMA continuation:** When forking from `--parent-weights ema`, initialize EMA with steady decay (e.g., `ema_step_offset` / fixed `--ema-decay` or warm-continue from parent EMA) instead of resetting `step=1 → 2/11`; decouple checkpoint step from EMA window.
   - **Resume integrity:** Add `donor_manifest`, `donor_dev_manifest`, `replay_manifest`, `replay_dev_manifest` (or strictly verify `ck["config"]["manifests_sha256"]`) on `--resume`.
   - **CLI hygiene:** Validate `math.isfinite` on all float flags; parse `--twin-pairs` with `parse_pairs`; strip `ː` symmetrically in `excl` (`:467`) or remove `.replace("ː", "")` consistently; log positive vs negative EOS loss separately and address EOS length/class weighting (`N-2`).
6. **`upb/standalone/run_train.sh`, `guards.sh`, `experiments/nc1/fetch.sh` (`U-22`, `U-23`, `U-24`, `U-25`):**
   - Update default `experiments/r9/v3/DONOR_RECEIPT.json` to the full schema (`manifest_sha256`, `dev_manifest_sha256`, `language`, `licence_status`) and run `upb_guard_donor` unconditionally on the default Kabyle path too.
   - Block `--save*` and `--resu*` abbreviations in `upb_guard_args` (or migrate launcher arg parsing into Python, per `reviews/20261213_architecture/NEON.md` §5).
   - Pin `$UPB_CPE_ROOT/{bin/train_cpe_distill.py,neon_cpe/*.py}` hashes in the stage source list checked by `upb_guard_gate`.
   - In `fetch.sh:28`, require `$X/$arm/$name.fetch_manifest.sha256` to exist (or verify local checksums) before returning `0` on a pre-existing directory.
7. **`upb/docs/SUPERVISED_TRACK.md` §6 (`U-16`):**
   - Remove the escape hatch `"or the gap is stated on its card"` / `"else UNSUPPORTED, stated"` as a passing gate; adopt Tier-A language-agnostic stopping/duration/trailing-silence gates on ALL supported languages (calibrated and uncalibrated) evaluated strictly on exported EMA weights.
8. **`mynah-s2s` tooling hygiene (`M-07`, `M-08`, `M-09`, `M-10`, `M-12`, `M-14`):**
   - Fix `rule_g2p.py:108` wrapper signature (`keep_stress=False`); fix `swahili_penultimate_stress` no-nuclei return to return stripped string; make `words_of` validate `g2p_tables`; fix `recipe.py:116` per-language `--g2p` for samples; seed torch + filter `HELD_LANGS` from `flows` + separate `v8`/`v9` domains in `train_africa_tools_lora.py`; fix or delete untracked `scripts/runtime_collector.py` (never commit hardcoded home path).

---

## 8. Recommended Scientific Experiments

### 8.1 Zero-Training Diagnostics First (~0.1–0.2 GPU-h, Run Before Any New Training)
1. **EMA vs Raw Parity Audit on Existing Checkpoints:** Generate preservation (`/188`) and Kabyle (`/304` + full `q` `/73`) panels from the **already-saved EMA weights** of `K0`, `K0b`, `K0L`, `K0s`, and `W2-HYBRID` through the exact same evaluation step, plus common non-capped utterance reanalysis (`§31.4` item 5). Immediately resolves whether raw-iterate constant-LR noise drives the `K0` (`52/304`) vs `K0L` (`0/304`) swing and establishes the true `W2-HYBRID` baseline (`0/188` vs `10/188`).
2. **Stage-1 R6 Telemetry & `front_norm` Inspection:** Read already-logged `B6d`/`B6` `train_telemetry.jsonl` (`§30.4` item 8) and measure trained `||core(z)||` vs `||mod(ˤ)||` inside `W2-HYBRID` and seed-1/2/3 holdout checkpoints to verify **N-1** (`front_norm` base attenuation) on trained weights.

### 8.2 Track C Targeted Architecture Test (~0.5–0.8 GPU-h, Only If Track C Resumes)
- Test **Pre-Norm Residual Modifier** (`h = front_norm(core) + mod_scale * (gate @ modifier)` with scaled init `0.15`, **N-1**) on the `{zˤ, sˤ}` joint holdout across 3 seeds against `hybrid_v3`. **Falsifiable prediction:** eliminates the seed-2 base-loss collapse and removes the sharp drop in `decoded z` at modifier strengths `1.0–1.5`.

### 8.3 Matched UPB Encoder vs. Legacy Unigram Tokenizer Experiment (Scientifically Necessary for Track S?)
- **Verdict: YES — scientifically necessary before claiming UPB-encoder advantages in Track S or locking `mynah-s2s` runtime to a UPB-native encoder for supervised multilingual generations.**
  - *Why:* On seen languages, all UPB encoder arms already tie (`PER 0.250–0.254`, `FINDINGS.md`), and Track S does not require zero-shot composition. Comparing `G1` (`22.3 h`, phone recognizer) against `Mixed23` (`269 h`, Omni WER) is hopelessly confounded. Without a matched benchmark, Track S validates only "supervised replay works" (already proven by `EU14`/`Mixed23`).
- **How to design it fairly (eliminating 5 classic confounds):**
  1. **Identical foundation & parent data:** Start both arms from the exact same `kyutai/pocket-tts` English 24-layer `model.safetensors` and train matched 7-language parents on `r9pool7s` (`22.3 h`) with the **same fixed-logvar trainer (rev.7 with fixed EMA + cooldown)**, same batch size, same `fbm`, same prompt assignment, same seeds.
  2. **Three-arm factorial control (separates *tokenization granularity* from *articulatory features*):**
     - **Arm U (`hybrid_v3`)**: segment-level articulatory features + 2 `ctx_blocks` + `lang_film` (~0.86M params).
     - **Arm A (`atomic_fixed`)**: segment-level discrete lookup + identical `ctx_blocks` + `lang_film` (isolates featural structure from segment granularity and `lang_film`).
     - **Arm T (`unigram_ipa`)**: legacy `ipa_sp4000` SentencePiece Unigram tokenizer (with byte fallback) + embedding table (optionally matched-rank `4000×256→1024` + `lang_film` or vanilla `4000×1024` matching `Mixed23`).
  3. **Fair front-end LR calibration:** Sparse lookup tables (`Arm T`, `Arm A`) receive far fewer gradient updates per row than dense feature projections (`Arm U`). Run a cheap 2-point LR sanity check (`lr_front ∈ {2e-4, 1e-3}`) on 500-step dev loss per arm before locking the comparison so neither arm is handicapped by a `hybrid_v3`-tuned LR.
  4. **Two matched supervised-expansion probes (from each arm's own EMA parent, plain supervision, 2 seeds):**
     - *Close language, low-dose curve:* MLS French `1 h` (`R1`) and `3 h` (`R3`), read at `250 / 500 / 1,000` steps (equal compute AND equal passes).
     - *Distant / novel-phoneme language:* Kabyle `3 h`, `2,000` steps (`K0L` recipe), testing rare/novel segments (`zˤ`, `sˤ`, `q` + plain twins `z, s, k, h`).
  5. **Symmetric evaluation (strictly EMA weights) & pre-registered decision rule:**
     - Evaluate with BOTH the phone recognizer (PER + calibrated identity rules) AND Omni CTC (WER on all 7 parent languages including `hi/xh/yo` + French), speaker similarity, Tier-A stopping (M1–M3, M5), and inference latency/VRAM.
     - **Decision rule:** `hybrid_v3` justifies its Track S runtime/architecture overhead only if it beats `unigram_ipa` (and `atomic_fixed`) across 2 seeds by a meaningful paired-bootstrap margin (e.g., `≥ 0.03` French WER/PER at `1 h`, OR `≥ +10 pp` on novel Kabyle contrast identity at equal steps, OR `≥ 2×` step/data efficiency, OR strictly better parent retention/stopping) without regressing latency or speaker similarity.
  - **Budget timing:** Do **not** run immediately; execute only **after** (1) `G1`'s zero-training EMA/Omni/stopping audit and (2) `rev.7` EMA+EOS fix are verified, so the matched parents are trained once on a clean trainer (~6–9 GPU-h total for 3 parents × 1 seed + French/Kabyle expansions; expand to seed 2 only on the leading pair).

---

## 9. Assessment of Muse Ember 1.1 Free as an Independent Reviewer

| Dimension | Assessment | Quantitative Breakdown (43 substantive points audited: 28 UPB + 15 `mynah-s2s`) |
|---|---|---|
| **Technical Accuracy** | **High (~88% accurate, ~12% partial/minor inaccuracy, 0% hallucinated files)** | **1** minor factual error (`manifest_keep_stress` on list JSON raises `AttributeError`, doesn't return `False`), **2** partial over-generalizations (`tok_sha` is cosmetic/unused in UPB; `train_africa_tools_lora` uses `AdamW`, not SGD; `D5` numbers are mitigated in full engine serving by `hybrid.text.normalize` across 86 languages — which Muse honestly flagged as unverified!). Zero fabricated symbols or fake line numbers. |
| **Novelty on `upb`** | **Moderate–Low (29% genuinely new; 71% known/fixed/trade-off)** | Of 28 UPB findings: **8** `CONFIRMED NEW` (including 2 high-value catches: `verdicts.py` FA/coverage & `acquire3.py` resume manifests, plus `DONOR_RECEIPT`, `fetch.sh`, `excl` `ː` asymmetry, NaN CLI, `--save`/`--resu`, `CPE_ROOT`), **13** `CONFIRMED KNOWN`, **2** `ALREADY FIXED` (moved between Muse's snapshot and `3b4a6ee`), **3** `PARTIALLY CORRECT` (mixed known/new), **2** `DESIGN TRADE-OFF`. |
| **Novelty on `mynah-s2s`** | **Very High (~93% genuinely new)** | Of 15 `mynah-s2s` findings: **13** `CONFIRMED NEW`, **1** `PARTIALLY CORRECT` (all parts new except `manifest_keep_stress` list behavior), **1** `CONFIRMED KNOWN` (partial overlap with disclosed README limits). |
| **False Positive Rate** | **Very Low (~2–5%)** | Muse self-corrected twice across passes (downgrading `interaction_dropout` to by-design and scoping LoRA price mismatch to legacy `v4`). Its only true over-claims were flagging unused `tok_sha` as High alongside manifest hashes, overstating `D5` before checking the engine normalizer, and missing that `build_dose.py`/`keeper.py` were actively being rewritten. |
| **Blind Spots (What Muse Missed)** | **Deep ML / numerical mechanics & cross-repo branch hygiene** | Missed `UPBEncoder.front_norm` algebraic base attenuation (**N-1**), `_eos_loss` 50:1–186:1 class imbalance & length prior shift (**N-2**), `upb/main` depending on unmerged `mynah-stit:feature/dataset-receipt` (**N-3**), and `identity_calib.best_threshold` left-endpoint plateau bias (**N-4**). |
| **Overall Reliability Verdict** | **Strong cold-start software & contract auditor; weaker on fast-moving history and deep numerical/architectural root causes.** | Highly effective as a **first-pass cold-start bug hunter** (especially on less-audited repos like `mynah-s2s`, where its probe-backed findings were consistently real and actionable). Should **never** be acted on blindly for an actively moving repo without reconciling against the live commit log, audit ledger, and deeper ML/numerical verification. |
