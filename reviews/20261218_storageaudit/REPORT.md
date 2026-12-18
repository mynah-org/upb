# Residual storage audit — both DGX workers, 2026-12-18 (READ-ONLY; nothing deleted or moved)

Scope: tasks 1–5 commissioned after tranche A (`reviews/20261217_storage/RECEIPT_NIGHT6C.md`:
dgx 406G→717G free, dgx2 428G→766G free). This audit made **no worker writes, no deletions, no moves** —
ssh read-only commands only (`du`, `find -printf`, `ls`, `grep`, `cat` of small docs/scripts,
`nice -n 19 ionice -c3 sha256sum` on listed samples, `mount`). Local scratch (queue JSON copies)
was deleted after parsing; full raw outputs are under `raw/` in this directory.
Prior inventories honoured: `reviews/20261217_storage2/REPORT.md` §3/§5 and
`reviews/20261217_storage/REPORT.md` (Dec-17 morning).

Evidence classes: **MEASURED** = taken today by the stated command · **PRIOR** = Dec-12/Dec-17
receipt, not re-taken · **ESTIMATE** = rounded du/extrapolation. Exact bytes are `du -sb` unless
stated `du -h` (worker's `du -h` G units, rounded). GiB = bytes/2³⁰.

## 0. Headline (MEASURED `df -h ~`, 2026-12-18 17:08 UTC)

| worker | free | used / size | audit conclusion in one line |
|---|---:|---|---|
| dgx (`spark-950f`) | **712G** | 3005G / 3755G | foreign trees ≈848 GiB + `disk/` 149.7 GiB (§1–2); largest single UPB-adjacent lever is the peer mirror (§3) |
| dgx2 (`edgexpert-944a`) | **766G** | 2950G / 3754G | foreign trees ≈1,010 GiB + `disk/` 185.6 GiB; frankenstein-lab alone 716 GiB |

Both workers are already ≥450G with margin. **Nothing below is urgent for space**; this report
exists so any further cleanup is authorised per-class, not per-tree guesswork.

Live queues at audit (MEASURED, full-field scan of `~/upb-runtime/queues/standalone.json`):
dgx 860 entries, **PENDING 4** (2 GEN + 2 SCORE, all `experiments/nc1/run.sh` into
`upb-runtime/exp/nc1`); dgx2 941 entries, **HELD 1** (`SA-R0R5-SCORE-SMOKE-FX3B`), no RUNNING.
No live entry references `disk/`, `frankenstein-lab`, `omni*`, `qwen-ft`, `keyra*`,
`transplant-lab`, `acestep*` or `itsnap` (string scan, all fields — same caveat as prior audits).

**Critical dependency found (MEASURED):** the live UPB Python path is already separated —
`UPB_PY=$HOME/upb-env/bin/python` in each worker's `~/upb/config/local.env` (standalone env,
6,247,862,473 B dgx / 6,252,732,426 B dgx2) — **except** two couplings that keep foreign trees load-bearing:

1. `~/fable-upb-staging/cpu.sh` (both workers) execs `/home/gabriele/mynah-s2s/.venv-v2/bin/python`.
   `preserve_score.sh` (the PENDING SCORE entries' script) requires this wrapper. → `mynah-s2s/.venv-v2` is **live**.
2. On **dgx2 only**, that venv's `pyvenv.cfg` home **and** `upb-env`'s `bin/python3.12` both resolve
   through `~/omni-pub/uvpython/cpython-3.12-linux-aarch64-gnu -> /usr` (205-byte stopgap symlink +
   `README_STOPGAP.txt`, 2026-12-09: "the uv-managed CPython 3.12.16 that lived here was removed
   with omni-pub by mistake"). → `omni-pub` (205 B) is **live** on dgx2; deleting it breaks both venvs.
   On dgx both venvs point cleanly at `/usr/bin/python3.12`; `~/omni-pub` does not exist there.

## 1. Task 1 — `disk/mix` and `disk/ft-audio` (MEASURED)

Exact totals: dgx `mix` 134,673,227,744 B (125.4 GiB), `ft-audio` 26,101,264,769 B (24.3 GiB);
dgx2 `mix` 103,774,165,528 B (96.6 GiB), `ft-audio` 95,535,214,915 B (89.0 GiB). No symlinks in
either tree on either worker (MEASURED `find -type l` empty). Content is ~99.8% wav by bytes.

### 1a. `disk/mix` — prepare_mix audio pools (xm project, Oct–Nov 2026)

Pools by language/source (`vp`=VoxPopuli/Europarl plenary filenames, `cv`=Common Voice,
`fleurs`, `mlsroot`=MLS, `yg`=YODAS YouTube segments — filenames embed 11-char video ids,
e.g. `pl000_00000016_dxq4qPeqIdQ_260_08_4_38.wav`, speakers `nl100_*`/`pl000_*`):

| subpool | dgx | dgx2 |
|---|---:|---:|
| `es` (cv+vp+fleurs) | 9.5G | 9.5G |
| `es_d2` (mlsroot 11G + cv 8.8G + vp 8.7G + vpfroot) | 28G | 28G |
| `nl` / `nl_cvpool` / `nl_yg` / `nl_yg2` / `nl_oodyg` | 3.2 / 4.8 / **29** / — / — | 2.8 / 1.8 / 4.4 / **49** / 3.2 |
| `pl` / `pl_cvpool` / `pl_cva1` / `pl-yg` | 5.2 / 5.3 / 0.34 / **43** | — / — / — / — |

Wav counts/bytes (MEASURED `find -printf`): dgx 708,129 wav / 134,460,162,830 B (mtimes
Oct-2026 438,100 files + Nov-2026 270,053); dgx2 623,229 wav / 103,561,100,614 B (all Oct-2026).
The only manifests inside the tree are `es_d2/mlsroot/{plan_es.json, manifests/train_{5,20,40,80}h_es.json,
eval_*.json, meta/mls_es_train.jsonl (83,654,955 B), text/es_pool.txt}` + `hours_es.json`
("seconds summed from the written 16 kHz wav files…"), identical byte sizes on both workers —
`es`/`es_d2` are **size-identical cross-worker pools (hashes not taken; do not assume identical)**.

Provenance/regenerability (MEASURED scripts on workers): pools were built by
`xm-wt/finetune/eou/prepare_mix.py` from public mirrors (YODAS rev `969944574ea3…` recorded in
build logs). dgx `~/xm_rebuild.sh` rebuilds `nl_yg`+`nl_cvpool` from the mirrors and asserts the
rebuilt manifests are byte-identical to the archived ACC1 ones — i.e. this class is **regenerable
by design** (rebuild not re-run here). dgx2 `~/data2_build.sh` (`nl_yg2`, 165 extra YODAS shards)
and `~/oodyg_build.sh` (`nl_oodyg`, nl000 spread) reference the dgx2-only pools. Builders for
`es*`/`pl*` pools were **not located** (home `*.sh` grep = 0; xm-wt internals not searched — see §6).

UPB dependency: **none found.** Zero hits for `disk/` in both standalone queues (all fields),
in `~/fable-upb-staging/data` (grep), and in r9 panels. `disk/mix` is xm/mynah-asr-ft project
data, not UPB training pools (UPB pools live in staging `data/mls23clean` etc.).

### 1b. `disk/ft-audio` — Arabic extracts + donor build + MLS/FLEURS wavs

| subpool | dgx | dgx2 |
|---|---:|---:|
| `ar_a0` (CV wav files) | 4.7M | 4.7M |
| `ar_a1` (cv 3.6G + fleurs 589M) | 4.2G | 4.2G |
| `ar_a2/masc` (MASC shards, mtimes preserved 2023-05/06) | — | **75G** |
| `ar_donor_20261204` (raw parquet + wav + manifests) | **15G** | 718M (manifests+wav subset only) |
| `mls_es` / `mls_nl` / `fleurs_es` / `fleurs_nl` | 5.4 / 5.7G, 342M, 108M | 5.4 / 4.5G, 342M, 59M |

Wav (MEASURED): dgx 105,824 wav / 30,765,018,232 B (+15 parquet, 24 jsonl);
dgx2 402,643 wav / 95,354,545,074 B (mtimes 2023: 348,334 files/79.5 GB-preserved-from-tar +
Oct-2026 54,155 + Dec-2026 2,043).

Provenance (MEASURED `overnight/arabic_donor.md` + on-disk files): `ar_a0/ar_a1` are the Oct
CV17-Arabic (`fixie-ai/common_voice_17_0`) + FLEURS ar_eg 16 kHz extracts reused by the
2026-12-04 Arabic-donor research (U6/U7); `ar_donor_20261204/` is that build (Worker A = dgx:
`raw/cv17_ar/*.parquet`, `raw/masc_meta/*.csv`, decoded `wav/`, `pool_*.jsonl`,
`manifests/`, `manifests_g2p_v2/`, `manifests_g2p_v2_superseded_r1/` + `RELABEL_V2_REPORT.json`,
`build_stats.json`). The doc's scope was explicitly "no training, no queue entries" — so **no
UPB queue depends on it**, but the g2p-v2 manifests (~600M B of jsonl) are the durable research
asset; the wav pool is re-decodable from the on-disk raw parquet + the public CV17 mirror.

Note the path drift: `arabic_donor.md` §2 cites `~/ft/audio/ar_a2/{masc,eval}`; today that data
sits at `~/disk/ft-audio/ar_a2/` on **dgx2 only** (`~/ft` today is only 1.3G/824M of finals).
The renaming is inferred, not documented on-disk.

## 2. Task 2 — foreign trees: sizes + UPB dependency map

Exact `du -sb` (MEASURED): dgx — `frankenstein-lab` 566,592,064,281 (527.7 GiB), `mynah-s2s`
252,977,371,129 (235.6), `mynah-s2s-ml-m4` 9,965,131,820, `mynah-asr-ft` 2,861,868,421,
`qwen-ft` 15,966,776,655 (14.9), `omni-cache` 16,228,968,173 (15.1), `omni-venv` 5,991,403,660,
`keyra` 2,081,087,600, `keyra-rsync-backup-2026-08-03` 2,284,088,939, `itsnap` 35,527,543,621 (33.1).
dgx2 — `frankenstein-lab` 768,919,100,968 (716.1), `mynah-s2s` 181,516,057,081 (169.0),
`mynah-s2s-ml-m4` 21,193,495,761, `mynah-s2s-ml-archive` 26,311,413,467, `mynah-asr-ft`
3,326,304,869, `omni` 12,506,865,994, `omni-cache` 12,326,012,105, `omni-venv` 6,019,433,526,
`omni-pub` **205 B**, `transplant-lab` 11,447,331,773 (10.7), `acestep-oracle` 5,399,608,840,
`acestepcpp-oracle` 208,512,685, `itsnap` 35,527,543,621 (byte-identical total).

Top subdirs (`du -h --max-depth=1`, MEASURED; full lists in `raw/foreign_*.txt`):
- **frankenstein-lab/dgx (530G):** `phon/` 394G (§2.1), `envs/` 18G, `asr-bench-cache/` 15G,
  8× `afrique_tools_lora*` 7.9G ea, `tyger_audit/` 7.8G, `omni_v2/` 7.6G, `omni3b/` 5.9G,
  `omni_torch/` 5.6G, `runs/` 6.1G, then ~100 `code-*` dirs ≤24M ea.
- **frankenstein-lab/dgx2 (719G):** `phon/` 453G, `moved_aside/` 36G, `omni_v2/` 27G,
  `hf-upload/` 23G, `cache/` 22G, `asr-bench-cache/` 22G, `pocket-tts-deltas/` 16G,
  `f3-setup-test5` 12G, `runs-v2` 11G, 7× `afrique_tools_lora*_ins` 7.9G, `envs/` 7.5G, `runs/` 7.5G.
- **mynah-s2s/dgx (237G):** `hf-cache/` 112G (blobs 22G + Nemotron-Nano-9B 17G, Qwen2.5-7B 15G,
  Moshi variants 42G…), `hf-v3/` 61G, `ml/` 25G, `cache/` 9.8G, `artifacts/` 9.6G, six `.venv*` ≈18G total.
- **mynah-s2s/dgx2 (170G):** `hf-cache/` 56G (52G blobs), `hf-v3/` 54G, `models/nsc` 22G,
  `caramel/` 7G, `data/` 6.3G, `.venv-v2` 5.6G, `.venv-minicpm` 5.5G.
- **qwen-ft (dgx only, 16G):** emotion corpora `esd` 6.0G, `nonverbal`, `cremad`, `cafe`, `emovo`…
- **omni family:** `omni-cache` holds content-hash dirs with `omniASR-CTC-{3B,1B}-v2.pt` copies
  (12,325,920,624 B + 3,902,956,068 B, same sizes as frank `omni_v2/*.pt`); dgx2 `omni/models/`
  holds another 12G `omniASR-CTC-3B-v2.pt`. `omni-venv` (6G ea) is a `/usr/bin`-based venv.
- **transplant-lab (dgx2, 11G):** `envs/` 5.3G + `cache/` 5.3G + `src/` 266M + `runs/` 24M.
- **acestep-oracle (dgx2, 5.2G):** `venv/` 5.1G of the total; `acestepcpp-oracle` 210M (build tree).
- **itsnap (33.1 GiB ea):** `dev/shm` 28G + `root/ft/{audio,manifests,mix}` 5.8G; **not a mount**
  today (`mount | grep itsnap` empty). Identical byte total on both workers.
- **keyra family (dgx only):** `keyra/` 2.1G (no `.git` — `out/` 1.1G, `.venv-ref` 962M),
  `keyra-rsync-backup-2026-08-03/` 2.2G (`out/` 2.2G), `keyra-{bisect,head,tmp-src}` ~22M total.

### 2.1 `frankenstein-lab/phon/` (dgx 394G / dgx2 453G, MEASURED depth-1)

dgx: `v3_060` 164G, `recipe_eu` 60G, `hf` 39G, `recipe_africa` 23G, `fleurs_cache` 21G,
`frozen` 20G, `langemb_exp` 16G, `hf_enc` 7.1G, `ext_models_w` 5.5G, pilots/smokes ~15G,
`mls_dev` 1.2G, `mls_{itv,esv,frv,it,es25,it25}` ~7G, many `fleurs_eu14_*` 0.5–1.4G ea.
dgx2: `v3_060` 124G, `pilot_xhsn` 77G, `langemb_exp` 63G, `recipe_africa` 51G, `recipe_eu` 22G,
`fleurs_cache` 22G, `stit_rt` 21G, `hf` 17G, `frozen` 16G, `versa_proto` 13G, `mls_dev` 1.2G.
These are post-Dec-12 remnants (finals/exports/milestones per prior audit); per-family keep
decisions there still stand. Hardlink caveat from prior audits applies (`frozen/`+`candidates_20261126`
share inodes — deleting one name can free 0).

### 2.2 UPB dependency map (what UPB actually reads today)

| foreign path | UPB use today | evidence |
|---|---|---|
| `mynah-s2s/.venv-v2/bin/python` | **LIVE** — `fable-upb-staging/cpu.sh` interpreter (preserve scoring + validation CPU preflight); legacy r9 scripts (`experiments/r9/next/run_eos_dump.sh` sets `PY=` to it and `HF_HOME=$HOME/mynah-s2s/hf-v3`) | cpu.sh cat; run_eos_dump.sh; ~48 repo shell scripts grep-hit `venv-v2` |
| `omni-pub/uvpython/cpython-… -> /usr` (dgx2) | **LIVE transitive** — resolves both dgx2 `upb-env` and `.venv-v2` interpreters | pyvenv.cfg + symlinks measured |
| `frankenstein-lab/phon/mls_dev/audio/*.flac` | **LIVE at re-score time** — DE `recognition_input.json` references point straight at these flacs (100 distinct paths counted on dgx2); other languages' references point at staging `mls23clean` copies (already vendored) | grep of `upb-runtime/exp/nc1/**/recognition_input.json` |
| `frankenstein-lab/phon/hf/hub/models--facebook--wav2vec2-xlsr-53-espeak-cv-ft` | Legacy r9 eval/train scripts (`run_eval.sh`, `run_train_repa.sh`, `run_secondary.sh`) — snapshot exists **dgx only** (7,852 B of symlinks into 39G `hf/blobs`); **absent on dgx2**, so those scripts already fail there. Live `preserve_score.sh` instead uses the CTC snapshot under evacuation `upb-remote/hf_models` | worker ls/du; script heads |
| `frankenstein-lab/phon/recipe_eu/data/<lang>.cv/audio/…` | Provenance only on current evidence: panel `split.source_audio` field; the runtime `audio` field points at staging copies. **Not verified** that no tool reads `source_audio` | `panel_test8.jsonl` head both workers |
| `mynah-s2s/hf-v3` | Legacy only (`HF_HOME` in eos_dump / older scripts). Live standalone uses `UPB_HF_HOME=~/upb-runtime/hf` | local.env; run_eos_dump.sh |
| `mynah-s2s/third_party/xproj/pocket-tts` | Historical (Nov persistent queues). Live pin is evacuation `upb-pocket-tts` via `UPB_POCKET_ROOT` | local.env `UPB_POCKET_ROOT` |
| everything else (`disk/*`, `qwen-ft`, `keyra*`, `transplant-lab`, `acestep*`, `itsnap`, `omni{,-cache,-venv,-src}`, frank `envs/cache/asr-bench-cache/hf-upload/moved_aside/pocket-tts-deltas/omni_v2`, mynah `hf-cache/ml/artifacts/models`) | **No UPB reference found** in standalone queues (all fields), staging data grep, or repo `upbn/`+`tools/` grep. Campaign-queue files in the evacuation tree still contain Nov-era hits (`persistent_dgx1.json`: frankenstein-lab ×24 occurrences; `persistent_dgx2.json`: omni-pub ×4, frankenstein ×4, venv ×4 — `grep -o` counts, historical entries) | queue scans §0/§2; `docs/boundaries.md` already lists venv-v2 + hf-v3 as the known couplings |

Note the `.venv-v2` size trap (MEASURED): 56,743 files have >1 hardlink (uv package farm shared
with other venvs). Its depth-1 `du` is 208M on dgx but 5.6G on dgx2 purely by attribution order
in one traversal — **deleting the name frees little on dgx**; the interpreter must be *switched*,
not deleted (see §7 design).

### 2.3 Proposed clean separation (design only — no duplication of bulk data)

1. **Finish the venv separation (one-line class, ~0 GB):** point `cpu.sh` at `$HOME/upb-env/bin/python`
   (already the standalone `UPB_PY`), after a parity run of one preserve-score + verify_env hash check.
   On dgx2, relink `upb-env/bin/python3.12` (and `.venv-v2` while it survives) directly to
   `/usr/bin/python3.12` — the dgx pattern — and retire the `omni-pub` stopgap symlink. Then
   `mynah-s2s/.venv-v2` and `omni-pub` carry **zero** UPB dependency.
2. **Vendor the 100 `mls_dev` reference flacs** (the only frank audio UPB reads at score time;
   whole `mls_dev` is only 1.2G/worker) into staging refs with a receipt, and make
   `prepare_recognition_input.py` emit the staged paths. Cost: ≤1.2G/worker worst case, ~0.1G expected.
3. **Pin or retire the legacy CTC path:** either copy the dgx `wav2vec2-xlsr-53-espeak-cv-ft`
   snapshot+blobs it actually loads into the evacuation CTC tree the live scripts already pin,
   or retire the legacy r9 scripts that reference frank `phon/hf`. (Decide per-script; do not
   keep 39G of `phon/hf` alive for one snapshot.)
4. **Everything else stays foreign, indexed, un-duplicated:** one `~/foreign/`-style index
   (path, owning project, size, last-referenced date, UPB-refs=none as of this audit) instead of
   copying anything. UPB's pins (`UPB_POCKET_ROOT`, `UPB_PHONEME_ROOT`, `UPB_STAGE`,
   `UPB_FOUNDATION`, `UPB_HF_HOME`) already point at UPB-owned/pinned trees — keep that rule and
   add a queue-grep gate (this audit's §0 scan) before any foreign tree is touched. The mynah
   trees remain mynah's to thin (`hf-cache`/`hf-v3` duplication is mynah-internal).

## 3. Task 3 — peer-mirror re-compare (dgx mirror vs dgx2 originals, MEASURED today)

Scope: `dgx:~/upb-remote-evacuation-20261129/worker-runtime/shared/peer-runtime/runs` vs
`dgx2:~/upb-remote-evacuation-20261129/worker-runtime/dgx2/runs`. Method: full `find -printf`
listings (relpath, size, mtime) both sides → local compare; `sha256sum` (nice/ionice) on a
stratified sample + all Dec-12 divergent files. Full data: `mirror_compare.csv`, `raw/mirror_*`.

| class | files | bytes (mirror=dgx) | basis |
|---|---:|---:|---|
| same path + same size | 188,687 | 354,328,782,251 | listing today (191 files mtime differs ~0.01 s — transfer artefacts) |
| └─ of which hash-equal **sampled** | 17 | 10,100,696,480 | sha256 both sides today: **17/17 EQUAL** (2×3.77G `.pt`, 2×1.27G safetensors, 5 mtime-diff wavs, json/npz/txt) |
| divergent (same size, content differs) | **13** | 4,201,532 | sha256 today **13/13 DIFFER** — exactly the Dec-12 `differing_13.txt` WAVs (list in `raw/mirror_diff13_list.txt`); Dec-12 Op6 (PRIOR): only 5 WAV-header length bytes differ, samples identical |
| mirror-only tmp partials | 8 | 8,000,640,416 | listing; **all 8 have their final sibling present** in the mirror (verified from listing) |
| mirror-only root `queue.json.tmp` | 1 | 478,638 | root ls both sides (outside `runs/` scope) |
| original-only / size-divergent | 0 / 0 | 0 | listing today |

Totals check: 354,324,580,719 (exact-dup estimate excl. the 13) + 4,201,532 + 8,000,640,416 =
362,329,422,667 = mirror `runs/` listing bytes. Counts match Dec-12 exactly (mirror 188,695 files,
original 188,687; PRIOR full-hash: 188,682 equal). **Classification:** the mirror is a duplicate
of the dgx2 canonical tree **except** 13 header-divergent WAVs (4.2 MB) and 8 interrupted-transfer
tmp partials (7.45 GiB) whose finals exist. It still is **not** a verified copy under
`docs/storage.md` (strict COMPLETE fails on those 21 files) and it sits in the protected
evacuation archive — removal needs an explicit owner exception (§7, step 4). If granted after
repairing/excluding the 21 files and a fresh full compare: **337.5 GiB recoverable on dgx**
(362.3 GB of runs bytes; 354.3 GB of it duplicate-common).

## 4. Task 4 — frankenstein-lab caches: pure cache vs data (MEASURED)

| tree (worker) | size | verdict | evidence |
|---|---|---|---|
| `asr-bench-cache` (both) | 15G dgx / 22G dgx2 | **Pure cache** | HF `datasets--google--fleurs` layout (`blobs/`+`fleurs/`+`CACHEDIR.TAG`); identical blob names/sizes both workers. Re-downloadable FLEURS. No script refs found (grep of frank `code-*/labs`, mynah `labs`/`scripts` = 0 in searched paths) |
| `cache/hf` (dgx2 only) | 19G | **Pure HF cache** | `models--nvidia--NVIDIA-Nemotron-Nano-9B-v2` 17G + `nemotron-3.5-asr-streaming-0.6b` 2.3G hub layout. Re-downloadable |
| `cache/lab/ckpt/asr-ml` (dgx2) | 2.4G | **Data (model ckpt)** | single `model_weights.ckpt` 2,552,386,187 B + tokenizer/config — not a cache by content; provenance unknown → owner |
| `envs/` (both) | 18G dgx / 7.5G dgx2 | **Rebuildable venvs** | `pyvenv.cfg` home=`/usr/bin` (clean); dgx2 has `f2.freeze.txt`. No UPB refs. Rebuild cost = install time only |
| `hf-upload` (dgx2 only) | 23G | **Published duplicates, not cache** | `upload*.log` MEASURED: `gabrione/afriqueqwen3.5-4b-50langs-instruct-tools` UPLOADED+tagged v5, `gabrione/omniasr-ctc-v2-safetensors` UPLOADED (+int8 retry OK). Caveat: `tools/model.safetensors` inode 41814831 nlink=2 — also linked as `afrique_tools_lora5_ins/model.safetensors`; omni files nlink=2 into `omni_v2`. Deleting one name may free 0 for those files |
| `moved_aside/chat_vector_f3c_001` (dgx2) | 36G | **Data/models, protected by name** | 4 AfriqueQwen merges (`cpt/ins_a{05,10}`, 8.4–10.4G safetensors ea). hf-v3 hub caches AfriqueQwen-Instruct v1/v2 repos on both workers — possibly regenerable from HF, **not hash-verified** → treat as data until verified |
| `pocket-tts-deltas` (dgx2) | 16G | **Published-format working copy** | HF repo layout (README w/ per-language delta table); `gabrione/pocket-tts-deltas` also in both workers' `hf-v3/hub`. mynah Frankenstein-v2 engine uses it (README), UPB does not. Push-identity **not verified** |
| `omni_v2` (dgx 7.6G / dgx2 27G in-tree) | — | **Duplicates of public models** | bf16/int4/int8 safetensors exports of public OmniASR-CTC v2 + `.pt` originals (also in `omni-cache`, `omni/models`); dgx2 `bad_meta_f2c076/` 11G = superseded copies 32–40 B smaller (bad-metadata variants). Re-downloadable from `gabrione/omniasr-ctc-v2-safetensors` (per hf-upload log) |
| `afrique_tools_lora*` (8 dirs dgx, 7 dgx2) | 7.9G ea | **Data (distinct merges)** | Sample sha256 dgx: `afrique_tools_lora` ≠ `afrique_tools_lora2` (MEASURED differ) — same size, different LoRA merges. **Not duplicates** |

## 5. Task 5 — backups (MEASURED listings; access limits stated)

Both `~/backup` trees are fully readable over ssh (all files listed; no permission denials).
What could **not** be established: git identity of the bare repo (see below) and any off-worker
verification — **no backup here is verified** in the `docs/storage.md` sense; treat as copies
whose completeness is unproven.

- **dgx `~/backup` (3,683,175,445 B):** only `from-dgx2/ftfr/` — Nov ASR-ft (French) results:
  2 trainer states (`state-57028.pt`, `state-38019.pt`, 1.38G ea), 2 `.nemo` exports (460M ea),
  stage scripts/logs/jsonl. Counterpart `~/ftfr`/`~/ft/ftfr` on dgx2: **absent today** (MEASURED
  ls) → may be the only copy (consistent with Dec-10 PRIOR "only copy of the Nov ASR-ft results").
  **No UPB content identified.** Recommendation: KEEP (other project's only-copy candidate).
- **dgx2 `~/backup` (8,768,770,475 B):** `from-dgx1/ft/` (4.8G: Polish ASR-ft runs, 3×1.38G states
  + 2×460M nemo) + `from-dgx1/ftit/` (3.5G: Italian v2 runs, 2×1.38G states + 2×460M nemo +
  `IT_V2_DATA.sha256`) + `mynah-s2s-private.git/` (14M bare repo). Counterparts on dgx
  (`~/ft` today = finals only, 1.3G): `ft`/`ftit` run trees **absent**. The bare repo's
  remote/HEAD were **not verified** — `git -C ~/mynah-s2s log/remote` returned empty on both
  workers today (likely safe.directory/config, not investigated read-only), so whether the bare
  copy duplicates the mynah remote or holds unique refs is **unknown**. No UPB content identified.
- **`keyra-rsync-backup*`:** actual name is `~/keyra-rsync-backup-2026-08-03` on **dgx only**
  (no such tree on dgx2 — tasking name without date suffix does not exist). 2,284,088,939 B,
  of which `out/` 2.2G (66 subdirs of bench outputs); `src/`+`tests/`+docs ~0.7M. `~/keyra`
  itself has **no `.git`** (MEASURED), so this rsync snapshot may be the only copy of the
  Aug-03 source state — **do not treat as verified backup, and do not delete as "just a backup"
  without the keyra owner's call.** No UPB relevance found.

## 6. Explicitly NOT verified

1. Mirror: full-tree hash **today** (sample 17/17 + all 13 known-divergent only; non-sampled
   equality rests on Dec-12 full hash PRIOR + today's unchanged listing sizes/mtimes/counts).
   Whether the 13 WAVs differ *today* only in the same 5 header bytes (Op6 was Dec-12 PRIOR;
   today only sha256 differ + same sizes are MEASURED).
2. `disk/mix` es/pl pool builders not located; cross-worker `es`/`es_d2` pools are
   size-identical but **not hashed**; prepare_mix rebuild not re-run (read-only audit).
3. `afrique_tools_lora*` distinctness rests on 1 hash pair (dgx lora vs lora2); other pairs unhashed.
4. `moved_aside/chat_vector` and `pocket-tts-deltas` identity vs their HF/hf-v3 counterparts not hashed.
5. `cache/lab/ckpt/asr-ml` provenance and any script that loads it: unknown.
6. `itsnap` content vs current `~/ft`: not content-compared (sizes/dates only); purpose of the
   `dev/shm` 28G snapshot undocumented on-disk.
7. `mynah-s2s-private.git` vs the mynah-s2s working repo remote: not established (git commands silent).
8. `panel_test8` `split.source_audio` (frank recipe_eu): not proven unread by every tool.
9. Queue scans are string matches on standalone.json (not a dependency-graph proof); campaign
   queues were occurrence-counted (`grep -o`), not entry-parsed.
10. `keyra` source: no `.git` found; whether a source copy exists off-worker is unknown.
11. Disk `du -h` subpool figures are rounded; exact bytes exist only for tree totals + extension totals in `raw/`.

## 7. Recommended decision order (owner authorisation required at every step; this audit deletes nothing)

0. **Vendor fixes first (~0 GB, removes live coupling):** `cpu.sh` → `upb-env` (parity-tested);
   dgx2 relink off the `omni-pub` stopgap; vendor the ≤100 `mls_dev` reference flacs; decide
   pin-vs-retire for the legacy xlsr-53 frank pointer. After this, UPB reads **nothing** foreign.
1. **Pure caches (Class A, ≈50 GiB dgx / ≈70 GiB dgx2 incl. owner-confirmed venvs):** frank
   `asr-bench-cache` (15G/22G), frank `cache/hf` dgx2 (19G, excl. lab ckpt), `omni-cache`
   (16G/12G — duplicates of public omniASR also held in frank `omni_v2`/`omni/models`),
   rebuildable venvs (`envs/`, dgx2 `transplant-lab/envs+cache`, `acestep-oracle/venv`,
   `omni-venv`) when their owners confirm rebuildability. Re-check queues idle first.
2. **Published duplicates (Class B):** `hf-upload` dgx2 (verify HF repo file lists first; mind
   hardlinks — free space only when both names go), `omni_v2` int4/int8 + `bad_meta_f2c076`,
   `pocket-tts-deltas` after a hash spot-check vs HF. ≈40–55 GiB on dgx2.
3. **Peer mirror (Class D, dgx only, 337.5 GiB):** needs explicit owner exception to the protected
   archive + disposition of the 13 header WAVs and 8 tmp partials + fresh full compare → COMPLETE.
   Largest single lever; do it as its own authorised operation, not bundled with (1)–(2).
4. **disk pools (Class C):** owner/other-project call per pool. `mix` is regenerable via
   prepare_mix from public mirrors (keep `es_d2/mlsroot` manifests if Spanish pool wanted);
   `ft-audio`: keep `ar_donor` manifests (+ raw parquet dgx), the wav pools are re-decodable.
   Cross-worker duplicates (`es`, `mls_*`, `fleurs_*`, `ar_a0/a1`) should be pruned to one
   canonical copy per pool *after* a hash pass — not assumed today.
5. **Remaining foreign trees (owner-per-project):** `qwen-ft`, `keyra*` (mind the no-.git source
   snapshot), `itsnap` (confirm stale first), `transplant-lab` src/runs, `acestep*` src,
   mynah `hf-cache` thinning (mynah-internal), frank `phon` family thinnings under the Dec-12
   group rules. UPB needs none of these after step 0.

Recoverable-GiB summary (estimates, owner-gated): step 1 ≈50 GiB (dgx) / ≈70 GiB (dgx2); step 2 ≈40–55 GiB
(dgx2), ~0 (dgx); step 3 = 337.5 GiB (dgx); step 4 = up to 153G/188G (disk totals, minus kept
manifests/canonical copies); step 5 = remainder by owner decision. Full per-class table:
`inventory.csv` (37 rows) + `mirror_compare.csv`.

## 8. Raw evidence + commands

`raw/` (this directory): `home_{dgx,dgx2}.txt`, `disk(_detail|_prov|_scripts)*.txt`,
`foreign_{dgx,dgx2}.txt`, `frank_caches_{dgx,dgx2}.txt`, `misc_*.txt`, `backup_*.txt`,
`deps_*.txt`, `queue_live.txt`, `mirror_listing_{dgx,dgx2}.txt` (188,695/188,687 lines),
`mirror_compare_summary.txt`, `mirror_hash{,13}_{dgx,dgx2}.txt`, `mirror_hash_compare.txt`,
`mirror_{diff13,only_mirror,only_orig,diffsize}_list.txt`.
Machine-readable: `inventory.csv`, `mirror_compare.csv`.

Commands (all read-only, workers): `df -h ~`; `du -sb/-h --max-depth=1|2` (nice -n 15);
`find -printf` ext/mtime/symlink/sample listings; `ls/cat/head` of READMEs, build scripts,
`cpu.sh`, `local.env` path vars, queue-adjacent scripts; `grep` over standalone queues
(parsed locally from a streamed copy, scratch deleted), repo `experiments/standalone/upbn/tools`,
worker staging panels and recognition inputs; `find -printf '%P\t%s\t%TY-…'` full mirror listings;
`nice -n 19 ionice -c3 sha256sum` on the 17-file mirror sample + 13 divergent WAVs (both sides)
and 3 afrique/omni spot files. No `rm`, no `mv`, no worker-side file creation, no checkpoint loads.
One correction to prior receipts for the record: the dgx2 `omni-pub` tree is **205 bytes of
symlinks**, not ~25G — the ~25G "omni*+venvs" of RECEIPT_NIGHT6C is `omni-cache`+`omni-venv`+`omni`.
