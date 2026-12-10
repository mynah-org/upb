# Storage audit of the two DGX machines — 2026-12-10

Read-only audit. Nothing was deleted, moved, renamed or modified on either machine. The only writes were small
text files under `/tmp/storage_audit_20261210/` on each machine and this directory on the Mac.

Units: GiB = 2^30 bytes, physical (allocated blocks) unless stated. "M1" = machine 1, "M2" = machine 2.
`~` is the login user's home on each machine.

## Headline

| | M1 | M2 |
|---|---|---|
| Filesystem (single ext4 on one NVMe, no other data mounts) | 3755 GiB | 3754 GiB |
| Used (`df`, 21:08 UTC) | 3165.8 GiB | 3296.4 GiB |
| Available to the user | 398 GiB | 267 GiB |
| Free blocks on disk, including the root reserve | 590.8 GiB | 457.6 GiB |
| ext4 root-reserved blocks (5 %) | 190.8 GiB | 190.7 GiB |
| Home directory | 3047.0 GiB | 3200.1 GiB |
| Written in the last 40 days (mtime Nov + Dec 2026) | 2873 GiB (94 %) | 2922 GiB (91 %) |

Three findings matter most:

1. **Almost everything is less than 6 weeks old, and it is checkpoints.** `.pt` files are 1597 GiB on M1 and
   1726 GiB on M2 (over half of each disk). Three campaigns account for it: phoneme TTS (20–28 Nov), the UPB
   campaign before the R9 restart (30 Nov–6 Dec) and the current R9/R10 campaign (9–10 Dec, about 730 GiB on M1
   and 880 GiB on M2 in two days). Nothing older than October is large. There is no slow historical build-up to
   clean; the disks fill at the rate the current campaign writes (4.7 GiB per checkpoint, 3–8 per run).
2. **M1 holds a full mirror of M2's pre-R9 run tree: 337.9 GiB.** `~/upb-remote-evacuation-20261129/worker-runtime/
   shared/peer-runtime/runs` on M1 matches `.../worker-runtime/dgx2/runs` on M2 for all 226 large files
   (278.8 GiB, same relative path and size; 4 sampled files confirmed by FULL HASH). No queue entry, ledger
   evidence path or run config references the mirror. It sits inside the protected evacuation archive, so it is
   listed as class 5 (owner decision), not as a cleanup candidate.
3. **About 455 GiB of smoke-test checkpoint payloads from 9 Dec are still on disk outside the tree that was pruned
   tonight.** M1: `worker-runtime/dgx1r9t/runs` 215.3 GiB (6 `R9-V2-SMOKE*` runs, at most step 6). M2:
   `upb_native_r9/smokes_20261209_returned` 175.6 GiB and `worker-runtime/dgx2r9t/runs` 63.2 GiB. Tonight's
   manifest (`summaries/cleanup_20261210/prune_manifest_w1.json`, 187.1 GB removed) covered only
   `upb_native_r9/runs` on M1.

Also: each machine loses 191 GiB to the default ext4 5 % root reserve, and M1 has a 54.5 GiB model store of a
local LLM server under `/usr/share` that is invisible to an unprivileged `du`.

## 1. Method and limits

Time of measurement (`date -u` on each machine): first scan 20:38–20:40 UTC, second pass 20:49–20:50 UTC,
hashing finished 20:56 UTC, final `df` and privileged totals 21:08 UTC, all on 2026-12-10. GPU jobs were running
on both machines throughout; free space fell by about 3 GiB (M1) and 5 GiB (M2) during these 30 minutes, so
figures taken at different times differ by a few GiB.

What was run, all with `nice -n 19 ionice -c3`, one scan at a time per machine:

- `df -hT`, `df -i`, `lsblk`, `tune2fs -l` (read), `swapon --show`.
- One `du -x -B1 --max-depth=5 ~` per machine (physical; a single invocation, so each hardlinked inode is counted
  once) and one `du -x --apparent-size --max-depth=2 ~`.
- Two `find ~ -xdev -type f -printf` passes aggregated in `awk` (inode-deduplicated): bytes by modification month,
  by extension, by directory and file class, files ≥ 100 MB, hardlinked files ≥ 1 GiB, partial/incomplete names.
- A stat-only walk of every run directory (count, size and kind of weight files, last step, mtime range, last line
  of `progress.jsonl`). Its per-run sizes count a hardlinked file in each run that links it; family totals in this
  report come from `du`.
- Reference sources read as small JSON/text: the queue files, `AUDIT_LEDGER.json`, the prune manifest, run
  `config.json` / `DONOR_RECEIPT.json` (parent, resume and manifest fields), `pyvenv.cfg` `home =` lines, symlink
  targets, `/proc/*/cwd` and open files of live processes.
- Passwordless `sudo` works on both machines and was used only for reads: `du` of `/` and system directories,
  `lsof +L1`, `ls`/`find` (names and sizes) of one root-only directory.
- Hashing: 23 files on M1 and 33 on M2 (limit was 40). FULL HASH = `sha256sum` of the whole file (files ≤ 5.8 GiB).
  PARTIAL HASH = sha256 of the first and last 64 MiB plus exact size (files of 7.8–11.5 GiB); it can prove a
  difference but only suggests equality.

Limits and NOT MEASURED:

- No dataset, audio, weight, credential or token content was opened. Dataset duplication is judged from byte and
  file counts per directory only ("size+count only").
- Whether an intermediate checkpoint is scientifically needed was not judged; that is what class 3 means.
- Run state for the phoneme TTS trees is inferred from `progress.jsonl` and marker files, there is no queue for
  them. "Completed" there means "last event is a checkpoint at the last step and report files exist", not that
  the run reached a planned final step (NOT VERIFIED against a plan).
- `du --apparent-size` was taken at depth 2 only. Sparse or compressed files are not a factor: apparent and
  physical home totals differ by 0.2 % (M1 3039.7 vs 3047.0 GiB; M2 3193.1 vs 3200.1 GiB).
- Small content-addressed blobs (< 100 MB) were not compared across caches.
- Directory names whose ownership I could not tie to the owner's own projects are withheld in this report and in
  the raw listings ("other home directories", `proj-masked`). They total 6.4 GiB on M1 and less on M2.
- Queue files list checkpoints that do not exist yet (outputs of pending arms) and checkpoints that live on the
  other machine; "missing" in section 5 does not mean lost.

Raw listings beside this file (sizes, counts, directory names only): `raw_machine{1,2}_du_depth3.tsv` (every
directory ≥ 1 GiB to depth 3, sorted), `raw_machine{1,2}_largest_files.tsv` (200 largest files),
`raw_machine{1,2}_run_inventory.tsv` (every run directory), `raw_hashes.tsv`.

## 2. Per-machine storage breakdown

### 2.1 Filesystem

Both machines: one 3.7 T NVMe, `/` on ext4, a small EFI partition, a 16 GiB `/swap.img`. `/raid` and `/mnt` exist
and are empty; there is no `/data*` or `/scratch*`. Inode use is 2 % on both. No deleted-but-open file larger than
100 MB exists for any user (`sudo lsof +L1`).

| Outside the home directory | M1 | M2 |
|---|---|---|
| `/usr` | 78.0 (54.5 of it is `/usr/share/ollama`, service active) | 18.3 |
| `/var` | 8.3 | 33.7 (Docker 25.9) |
| `/tmp` | 0.03 (620 entries, all Dec) | 18.6 (2697 entries, Nov + Dec) |
| `/swap.img` | 16.0 | 16.0 |
| `/opt` | 4.3 | 4.4 |

### 2.2 Home directory, top level

| M1 | GiB | M2 | GiB |
|---|---|---|---|
| `~/frankenstein-lab` | 909.1 | `~/frankenstein-lab` | 1141.1 |
| `~/upb-remote-evacuation-20261129` | 807.5 | `~/fable-upb-staging` | 1126.0 |
| `~/fable-upb-staging` | 806.0 | `~/upb-remote-evacuation-20261129` | 412.3 |
| `~/mynah-s2s` | 222.0 | `~/disk` | 187.7 |
| `~/disk` | 152.1 | `~/mynah-s2s` | 168.1 |
| `~/itsnap` | 33.3 | `~/itsnap` | 33.3 |
| `~/.cache` | 25.7 | `~/mynah-s2s-ml-archive` | 24.6 |
| `~/qwen-ft` | 15.2 | `~/fv21dry` | 15.2 |
| `~/omni-cache` | 15.1 | `~/mynah-s2s-ml-m4` | 15.1 |
| `~/mynah-s2s-ml-m4` | 9.4 | `~/omni` | 11.7 |
| `~/nemo-venv` | 8.8 | `~/omni-cache` | 11.5 |
| `~/omni-venv` | 5.7 | `~/transplant-lab` | 10.8 |
| everything else (about 240 entries) | 37 | everything else (about 170 entries) | 43 |

The 39 git worktrees and source checkouts at the top of each home (`*-wt`, `srv-*` and similar, Oct–Nov) total
2.8 GiB on M1 and 2.5 GiB on M2. They are clutter, not space.

By content class (home, inode-deduplicated):

| Class | M1 | M2 |
|---|---|---|
| Weight / checkpoint files ≥ 100 MB | 2174 | 2323 |
| Audio (`wav`, `flac`, …) | 427 (1.82 M files) | 456 (1.80 M files) |
| Small tensors < 100 MB (latents, deltas) | 27 | 34 |
| Archives and tabular data | 47 | 79 |
| Everything else (environments, code, logs) | 366 | 303 |

### 2.3 Second level of the large roots

| Path | M1 | M2 |
|---|---|---|
| `~/fable-upb-staging/regression/upb_native_r9/runs` | 706.4 | 700.5 |
| `.../upb_native_r9/smokes_20261209_returned` | – | 175.6 |
| `.../upb_native_r9/relocated_from_dgx2` | 25.7 | – |
| `~/fable-upb-staging/regression/g2p_microtrain` | – | 112.0 |
| `~/fable-upb-staging/regression` (other) | 29.7 | 73.1 |
| `~/fable-upb-staging/{data,checkpoints,run,weekend}` | 29.1 / 13.4 / 0.6 / – | 16.2 / 0.1 / 25.8 / 16.7 |
| `~/upb-remote-evacuation-20261129/worker-runtime/shared/peer-runtime` | 337.9 | – |
| `.../worker-runtime/dgx1/runs` and `dgx1b/runs` | 212.4 + 28.0 | – |
| `.../worker-runtime/dgx2/runs` | – | 330.4 |
| `.../worker-runtime/dgx1r9t/runs`, `dgx2r9t/runs` | 215.3 | 63.2 |
| `~/upb-remote-evacuation-20261129` outside `worker-runtime` | 12.3 | 14.8 |
| `~/frankenstein-lab/phon` | 778.3 | 843.3 |
| `~/frankenstein-lab` outside `phon` | 130.8 | 297.8 |
| `~/mynah-s2s/hf-cache` + `hf-v3` | 111.1 + 60.8 | 55.1 + 53.9 |

`~/frankenstein-lab/phon` in detail:

| Subtree | M1 | M2 |
|---|---|---|
| `v3_060` | 289.5 | 236.9 |
| `recipe_eu` | 194.2 (21.9 data) | 24.1 (20.2 data) |
| `recipe_africa` | 22.3 (data only) | 173.3 (22.5 data) |
| `langemb_exp` | 43.8 | 168.7 |
| `pilot_xhsn` | 0.5 | 114.5 |
| `pilot_it_004`, `pilot_itv_006`, `pilot_ites_007`, `pilot_4l_008` | 95.8 | – |
| `frozen` | 21.7 | 15.7 |
| `hf` + `hf_enc` | 46.1 | 16.9 |
| `fleurs_cache` | 20.6 | 21.2 |
| `smoke_it_003` | 12.0 | – |
| `stit_rt`, `versa_proto`, `diag_t123` | – | 20.0 / 12.1 / 11.9 |

### 2.4 Caches

| Cache | M1 | M2 | Note |
|---|---|---|---|
| `~/mynah-s2s/hf-cache` | 111.1 | 55.1 | model cache of the engine; Apr–Nov |
| `~/mynah-s2s/hf-v3` | 60.8 | 53.9 | 19–20 Nov, one blob on M2 from 5 Dec |
| `~/.cache/huggingface` | 24.0 | 0.1 | M1: about 30 unrelated model and dataset repos, May–Dec |
| `~/frankenstein-lab/phon/hf` (+ `hf_enc`) | 46.1 | 16.9 | 20–26 Nov |
| `~/frankenstein-lab/phon/fleurs_cache` | 20.6 | 21.2 | 8.5 GiB of its blobs also in `asr-bench-cache` |
| `~/frankenstein-lab/asr-bench-cache` | 14.8 | 21.7 | 20–27 Nov |
| `~/frankenstein-lab/cache` | – | 21.2 | a model file in it is open by a live process |
| setup-test caches (`f2-setup-test/hf`, `fresh_w001/hf`, `f3-setup-test5/hub`, `f3-setup-test`) | removed 9 Dec | 42.9 | M2 counterparts of what was removed on M1 |
| `~/omni-cache` | 15.1 | 11.5 | M1: 11.5 hardlinked into `~/mynah-s2s/ml/ckpt` |
| `~/transplant-lab/cache` | – | 5.3 | 17 Nov |
| `~/.cache/pip` | 0.42 | 0.38 | |
| `~/.cache/torch`, `~/.cache/uv`, NeMo cache | 0 | 0 | not present or empty |
| `~/.local` | 0.7 | 0.03 | |
| `~/.nv`, `~/.triton` | 1.0 / 0.2 | 1.0 / 0.01 | |
| `/usr/share/ollama` (system) | 54.5 | – | 3 blobs from April (24.0, 18.0, 13.8 GB) and one from 19 Nov |

Content-addressed blobs ≥ 100 MB stored more than once on the same machine: 17.7 GiB on M1 and 23.9 GiB on M2.

### 2.5 Environments

31 virtual environments on M1 (58.3 GiB) and 32 on M2 (66.3 GiB); no conda. Largest: `~/nemo-venv` 8.8 (both),
`~/omni-venv` 5.7 (both), `~/frankenstein-lab/envs` 17.6 (M1) / 7.4 (M2), `~/mynah-s2s/.venv*` 14.5 (M1) /
15.8 (M2), one nested environment inside `~/mynah-s2s` 5.8 (M2), `~/frankenstein-lab/f3-setup-test/f3-venv` 5.9 (M2),
`~/transplant-lab/envs/flash` 5.2 (M2), `~/mynah-s2s-ml-m4/qwen-20261116/venv` 5.0 (M1), one more 5.1 GiB
environment in a withheld directory (M2).

Interpreter bases (`pyvenv.cfg home =`): `/usr/bin` for most. On M2 five environments, including
`~/mynah-s2s/.venv-v2` and `~/upb-remote-evacuation-20261129/evaluator-runtime/venv`, point at
`~/omni-pub/uvpython/cpython-3.12-linux-aarch64-gnu`, which is a symlink to `/usr`: `~/omni-pub` is REQUIRED.
`~/frankenstein-lab/phon/versa_proto/venv` on M2 depends on `versa_proto/pythons/`. Five environments were copied
from a Mac (their `home =` is a macOS path) and cannot run on these machines; they are tiny.

### 2.6 Containers

| | M1 | M2 |
|---|---|---|
| `/var/lib/docker` | 0.84 | 25.9 |
| Images | 3 (0.79 GB) | 5 (26.95 GB) |
| Containers | 3, all exited 5 months ago | 3 running monitoring exporters, 1 exited |
| containerd | empty | empty |

On M2 one image is 26.1 GB (`vllm/vllm-omni`, a nightly build pulled 4 Nov) and no container, running or stopped,
uses it.

### 2.7 Largest files and directories

The 200 largest files and all directories ≥ 1 GiB are in the raw listings. The picture is uniform:

- M1: 5 model files above 10 GiB (16.7, 14.4, 14.3, 11.5, 11.3; all in `~/mynah-s2s/hf-cache`, `hf-v3`,
  `~/omni-cache`), 8 merged LoRA models of 7.83 GiB (`~/frankenstein-lab/afrique_tools_lora*`), then 170 files of
  exactly 4.68 GiB (current-campaign checkpoints).
- M2: one 16.6 GiB GGUF (`~/mynah-s2s/models`), four copies of an 11.48 GiB ASR model, four 7.8–9.6 GiB merged
  models under `~/frankenstein-lab/moved_aside`, 8 LoRA merges of 7.83 GiB, then 251 files of 4.68 GiB.

Largest leaf directories are the per-run rows of section 3 and the offenders of section 6.

### 2.8 Age histogram (home, physical GiB by last-modified month)

| Month | M1 | M2 |
|---|---|---|
| 2026-12 (10 days) | 1591.6 | 1497.6 |
| 2026-11 | 1281.4 | 1424.2 |
| 2026-10 | 135.6 | 160.0 |
| 2026-09 | 0.3 | 0.0 |
| 2026-08 | 3.1 | 0.1 |
| 2026-07 | 4.7 | 1.8 |
| 2026-06 | 12.4 | 0.1 |
| older | 17.2 | 115.6 |

M2 "older" is not old work: 74.6 GiB is a public speech corpus extracted on 24 Oct 2026 that kept its 2023 file
dates (`~/disk/ft-audio/ar_a2`), and 27.8 GiB are model files dated 2025-12-10 (`~/omni`,
`~/frankenstein-lab/omni_v2`). So the 90-day window contains practically everything.

## 3. Historical experiment inventory

State inference: for queue-managed runs the state is the queue status of the entry whose `run_id` equals the
directory name (or of every entry naming the run in its command). PASS = completed; FAIL / FAILED = failed;
INCONCLUSIVE = completed without a verdict; HELD / PENDING / RUNNING / BLOCKED = live. For the phoneme TTS trees
see the limit in section 1. "Idle" = no file modified since the date shown.

### 3.1 M1

| Root | Family | Period (mtime) | Runs (with weights) | Weight files, GiB | State |
|---|---|---|---|---|---|
| `~/fable-upb-staging/regression/upb_native_r9/runs` | current R9/R10 campaign | 9–10 Dec | 116 (47) | 207, 692.7 | live: 1 RUNNING, 31 PENDING, 92 HELD, 26 BLOCKED entries; most producing entries PASS; 47 smoke / CPU-validation runs already pruned to metadata tonight |
| `.../upb_native_r9/relocated_from_dgx2` | W1-R9 moved from M2 | 9 Dec | 1 (1) | 6, 25.7 | completed; two of its checkpoints are named by pending M2 queue entries |
| `~/upb-remote-evacuation-20261129/worker-runtime/dgx1/runs` | UPB before R9 (LoRA deltas, native C) | 30 Nov–6 Dec | 270 (31) | 249, 174.0 | PASS 73 (160.3 GiB), INCONCLUSIVE 143 (49.0), FAILED 29 (2.7), FAIL 3, not in a queue 21; idle since 6 Dec |
| `.../worker-runtime/dgx1b/runs` | UPB side worker | 3–4 Dec | 37 (3) | 29, 20.1 | PASS 36, FAIL 1; idle |
| `.../worker-runtime/dgx1r9t/runs` | R9 V2 smoke tests | 9 Dec | 28 (6) | 54, 215.2 | the 6 runs with weights are smokes at step ≤ 6: 4 FAIL (135.8 GiB), 2 PASS (79.6) |
| `.../worker-runtime/shared/peer-runtime/runs` | mirror of M2's `dgx2/runs` | 30 Nov–6 Dec | 306 (58) | 447, 292.7 | copy; includes 6 `*.pt.tmp` partial files (5.2 GiB) from 5–6 Dec |
| `~/fable-upb-staging/regression/{upb_native,voice_inv,weekend_dgx1,u7_redundancy}` | UPB probes | 3–6 Dec | 4 (4) | 34, 28.5 | completed (result files present); idle |
| `~/fable-upb-staging/checkpoints` | merged models and deltas | 29 Nov–5 Dec | 9 (7) | 12, 13.3 | three paths named by live queue entries |
| `~/frankenstein-lab/phon/v3_060` | phoneme TTS V3 | 21–28 Nov | 80 (18) | 162 names, 289.5 on disk | 9 trained arms ending at steps 10000–16000, each with 2–12 intermediate checkpoints and 2–8 optimizer states; idle since 28 Nov |
| `~/frankenstein-lab/phon/recipe_eu` | EU recipe stages s4–s10, euA/euB | 20–24 Nov | 17 (9) | 77, 161.5 | 9 stage runs, each last event a checkpoint; idle since 24 Nov |
| `~/frankenstein-lab/phon/langemb_exp` | language-embedding arms | 28 Nov | 3 (3) | 25, 43.8 on disk | 1 arm to step 14250, 2 short arms without a final event (aborted or partial); idle |
| `~/frankenstein-lab/phon/pilot_*`, `smoke_it_003`, `v3_060/smoke` | pilots and smokes | 20–24 Nov | 6 | 62, 128.0 on disk | completed pilots (steps 3000–8000) and smokes (step ≤ 400); idle |
| `~/frankenstein-lab/afrique_tools_lora*` | LLM tool LoRA merges | 19–22 Nov | 8 | 8, 62.6 | one 7.83 GiB merged model each; idle |
| `~/mynah-s2s/ml`, `~/mynah-s2s-ml-m4` | speech-to-speech lab | Mar–Nov | – | 49, 20.6 | idle since 15–17 Nov |
| `~/disk` | ASR fine-tuning audio | 23 Oct–4 Nov (one set 4 Dec) | – | 0 | datasets only; the ASR fine-tune run trees were removed on 9 Dec |
| `~/qwen-ft`, other small dirs | TTS / ASR / end-of-utterance work | Jun–Oct | – | < 5 | idle; 6.4 GiB in withheld directories |

### 3.2 M2

| Root | Family | Period (mtime) | Runs (with weights) | Weight files, GiB | State |
|---|---|---|---|---|---|
| `~/fable-upb-staging/regression/upb_native_r9/runs` | current R9/R10 campaign | 9–10 Dec | 91 (66) | 233, 691.2 | live: 1 RUNNING, 58 PENDING, 69 HELD entries; 29 smoke / CPU-validation / power-cut runs still hold payloads (108.3 GiB) |
| `.../upb_native_r9/smokes_20261209_returned` | R9 V2 smoke tests | 9 Dec | 5 (5) | 44, 175.5 | 4 FAIL, 1 PASS, all at step ≤ 6 |
| `~/upb-remote-evacuation-20261129/worker-runtime/dgx2/runs` | UPB before R9 | 30 Nov–6 Dec | 306 (58) | 441, 287.5 | PASS 75 (202.2 GiB), INCONCLUSIVE 170 (123.7), FAILED 38 (4.4), FAIL 6, not in a queue 17; three checkpoints named by live queue entries |
| `.../worker-runtime/dgx2r9t/runs` | R9 V2 smoke tests | 9–10 Dec | 31 (2) | 16, 63.2 | 1 PASS, 1 not in the queue; step ≤ 6 |
| `~/fable-upb-staging/regression/g2p_microtrain` | G2P micro-training, 4 arms | 4–5 Dec | 4 (4) | 68, 104.3 on disk | completed (report files, last step 17250 / 18250); one script named by a live queue entry |
| `~/fable-upb-staging/regression` (12 other trees), `run`, `weekend` | UPB probes | 29 Nov–6 Dec | 30 | about 120, 95 | completed or dry runs; `weekend2_dgx2` has 20 paths named by live queue entries |
| `~/frankenstein-lab/phon/v3_060` | phoneme TTS V3 | 24–28 Nov | 65 (12) | 130 names, 236.9 on disk | 8 trained arms ending at steps 1000–15000; idle since 28 Nov |
| `~/frankenstein-lab/phon/recipe_africa` | Africa recipe a1–a6, afrA/afrB | 20–24 Nov | 18 (9) | 71, 147.3 | 9 stage runs, last event a checkpoint; idle since 24 Nov |
| `~/frankenstein-lab/phon/langemb_exp` | language-embedding arms | 26–28 Nov | 14 (14) | 83, 168.7 on disk | 3 arms to steps 13200–14250; 11 smoke / CPU-injection / timeout arms, one named `..._failed1_...`; `ALL_DONE` marker present |
| `~/frankenstein-lab/phon/pilot_xhsn` | 3-arm pilot | 27–28 Nov | 3 (3) | 53, 114.5 on disk | completed to step 14250 |
| `~/frankenstein-lab/afrique_tools_lora*` | LLM tool LoRA merges | 19–22 Nov | 8 | 8, 62.6 | idle |
| `~/frankenstein-lab/{hf-upload,pocket-tts-deltas,pocket-voices,pocket-pkgs,runs-v2,omni_v2,omni_torch}` | Pocket TTS, omni ASR, upload staging | 18–21 Nov | – | about 380, 104 | idle |
| `~/mynah-s2s-ml-archive`, `~/mynah-s2s-ml-m4` | speech-to-speech lab archive | Mar–Nov | – | 43, 21 | archive; symlinked from `ml-m4` |
| `~/disk` | ASR fine-tuning audio | 23–29 Oct (one set 4 Dec) | – | 0 | datasets only |

Checkpoint shape per run, which is what drives the totals:

- Current campaign: each checkpoint is 4.68 GiB (a few 1.2–3.9). A normal arm keeps 3–4 (steps 250 / 500 / 1000),
  W1 / W3R runs 7, W2 runs 8, plus a `rolling_checkpoint.pt` in two runs. Size per arm: 10–37 GiB.
- Phoneme TTS: `checkpoint_N.pt` 2.35 GiB + `optim_N.pt` 2.35 GiB + two `best*` files (1.8 GiB each) + one
  1.3 GiB weights file. A long arm keeps 7–20 checkpoints and 3–10 optimizer states. `run/` and `milestones/`
  share inodes (hardlinks save 134 GiB on M1 and 214 GiB on M2), so deleting one of the two names frees nothing.
- UPB before R9: LoRA deltas of 1.1 GiB, 8–13 per training run, plus small optimizer files.

## 4. Duplicates

| # | What | Where | GiB | Evidence |
|---|---|---|---|---|
| 1 | M2's pre-R9 run tree | M1 `~/upb-remote-evacuation-20261129/worker-runtime/shared/peer-runtime/runs` = M2 `.../worker-runtime/dgx2/runs` | 278.8 in 226 large files; the M1 tree is 337.9 with audio and small files | relative path + size for all 226; FULL HASH on 4 (0.11, 1.14, 1.14, 3.51 GiB), all equal |
| 2 | W2-FLAT parent checkpoint (step 8000) | M1 `runs/W2-FLAT`, M1 `runs/PEER-W2-FLAT`, M2 `runs/W2-FLAT` | 4.68 × 3 | FULL HASH, all three equal |
| 3 | 11.48 GiB ASR model | M2: `~/omni/models`, `~/frankenstein-lab/omni_v2`, `~/omni-cache/...`, `~/mynah-s2s-ml-archive/dgx1/ml/ckpt/omniasr` (four separate inodes); M1: `~/omni-cache/...` (hardlinked to `~/mynah-s2s/ml/ckpt/omniasr`) | 11.48 × 5 | PARTIAL HASH + size + name, all five equal |
| 4 | 2.38 GiB ASR checkpoint | M1 `~/mynah-s2s/ml/ckpt/asr-ml`, M2 `~/mynah-s2s-ml-archive/dgx1/ml/ckpt/asr-ml`, M2 `~/frankenstein-lab/cache/lab/ckpt/asr-ml` | 2.38 × 3 | FULL HASH, equal |
| 5 | Speech-to-speech lab tree | M1 `~/mynah-s2s/ml` vs M2 `~/mynah-s2s-ml-archive/dgx1/ml` | 8.4 in 12 files | relative path + size; 1 file FULL HASH (row 4) |
| 6 | 5 tool-LoRA merges (`lora4`, `6_ins`, `7_ins`, `8_ins`, `10_ins`) | same path on both machines | 7.83 × 5 per machine | PARTIAL HASH + size, each pair equal. The 8 merges on one machine all differ from each other |
| 7 | Phoneme TTS frozen checkpoints and candidates | `~/frankenstein-lab/phon/frozen` (7 files, 12.1) and `v3_060/candidates_20261126` (6 files, 14.1), same path on both machines | 26.2 | relative path + size; 3 files FULL HASH, equal |
| 8 | Other phoneme TTS files at the same relative path on both machines | `~/frankenstein-lab/phon` | 51.1 in 55 files (includes row 7) | size + name only |
| 9 | Omni ASR converted model | M1 `~/frankenstein-lab/omni_v2/omni3b_v2.safetensors` = M2 `hf-upload/omni/...` (hardlinked to M2 `omni_v2/...`) | 5.74 | FULL HASH equal. M2 `omni_v2/bad_meta_f2c076/omni3b_v2.safetensors` has the same size and a different hash |
| 10 | Engine model caches | `~/mynah-s2s/hf-v3` (9 files, 35.9) and `hf-cache` (5 files, 7.8) on both machines | 43.7 | size + content-addressed name |
| 11 | Evacuation artifacts | `~/upb-remote-evacuation-20261129/upb-remote` on both machines | 6.0 in 5 files | relative path + size; 1 file FULL HASH equal |
| 12 | ASR streaming model | `~/mynah-asr-ft/models/...` on both machines | 2.38 | FULL HASH equal |
| 13 | Training-audio snapshot | `~/itsnap` on both machines | 32.8 audio, 120 367 files each | size + count only |
| 14 | ASR fine-tuning audio | `~/disk/mix/es` (9.5), `~/disk/mix/es_d2/{cv,vp}` (17.4), `~/disk/ft-audio/{mls_es,ar_a1}` (9.5) on both machines | 36.4 | size + count only |
| 15 | UPB campaign data | `~/fable-upb-staging/data/{kab_raw,r9pool7,mls23clean}` on both machines | 9.0 | size + count only; needed on both workers |
| 16 | Dataset blobs | `asr-bench-cache` vs `phon/fleurs_cache`, on each machine | 8.5 per machine | size + content-addressed name |
| 17 | Setup-test model caches vs each other and `hf-v3` (M2) | `~/frankenstein-lab/{f2-setup-test,fresh_w001,f3-setup-test5}` | 6.2 | size + content-addressed name. Most of their 36.8 GiB of large blobs exist nowhere else on M2 |
| 18 | Model blobs in two caches (M1) | `phon/hf` vs `mynah-s2s/hf-cache` (5.1), `~/.cache/huggingface` vs `hf-v3` (1.2), inside `hf-cache` (1.4) | 7.7 | size + content-addressed name |

Checked and found NOT duplicate:

- `REPA-SMOKE2/aligned/train/checkpoint_000040.pt` exists at the same path and size on both machines with
  different FULL hashes. Same name and size is weak evidence for checkpoints: 170 (M1) and 251 (M2) campaign files
  share one exact size.
- M1 `worker-runtime/dgx1r9t/runs` and M2 `smokes_20261209_returned` contain different runs (no common path).
- The four merged models in M2 `~/frankenstein-lab/moved_aside/chat_vector_f3c_001` differ from each other and
  from the same-size cache blobs (PARTIAL HASH).
- `~/backup/from-dgx2` (M1, 3.4) and `~/backup/from-dgx1` (M2, 8.2) no longer have a source: the `~/ft*` trees
  they were copied from were removed on 9 Dec. They are now the only copies.
- No `run/` vs `milestones/` pair in the phoneme TTS trees is a real duplicate; all are hardlinks.

## 5. Cleanup proposal

Nothing here was executed. Classes 1–2 are recoverable now, class 3 needs a scientific decision, class 4 stays,
class 5 needs an ownership or dependency answer first.

References checked for every row unless a row says otherwise: (a) live queue entries (PENDING / HELD / RUNNING /
BLOCKED) in all queue files on both machines, 297 and 299 distinct paths; (b) the 84 evidence paths of
`AUDIT_LEDGER.json`, which point at run metadata (`config.json`, `smoke.json`, `cpu_resume.json`, …), never at
checkpoint payloads; (c) parent / resume fields of 172 (M1) and 123 (M2) run configs; (d) `pyvenv.cfg` bases and
symlink targets; (e) working directories and open files of live processes.

### Totals

| Class | M1 GiB | M2 GiB |
|---|---|---|
| 1 Safe regenerable artifacts | 131.3 | 373.8 |
| 2 Verified redundant copies | 7.7 | 29.2 |
| 3 Historical checkpoints needing scientific review | 1216.4 | 1438.5 |
| 4 Essential research assets | 282.0 | 428.6 |
| 5 Unknown or ambiguous | 1528.4 | 1026.3 |
| Total used | 3165.8 | 3296.4 |

Class 5 is "used minus classes 1–4", so it also holds the operating system and everything not itemised.
Recoverable without a scientific decision: 139 GiB on M1 and 403 GiB on M2. Class 3 is a ceiling, not an offer:
547.0 GiB (M1) and 418.7 GiB (M2) of it is the current campaign, retained by owner decision. Thinning the
phoneme TTS runs to last + best + frozen would free roughly 365 GiB on M1 and 520 GiB on M2 (ESTIMATE: 6 GiB kept
per run, 31 and 40 runs).

### Class 1 — safe regenerable artifacts

For run directories "payload only" means the checkpoint files; config, telemetry, progress, results, logs,
hashes and verdict files stay, as in tonight's manifest.

| Machine | Path | GiB | Last modified | Why class 1 | References checked | What would be lost |
|---|---|---|---|---|---|---|
| M2 | `~/fable-upb-staging/regression/upb_native_r9/smokes_20261209_returned/` (5 runs, 44 files, payload only) | 175.6 | 9 Dec | completed smoke tests at step ≤ 6 (4 FAIL, 1 PASS in the queue); same category A the owner authorised on M1 | a–e: none | step-0 / 3 / 6 states of smoke runs; reproducible from config in minutes |
| M2 | `.../upb_native_r9/runs/ACQ3-SMOKE-*` (14 of 15 runs, payload only) | 53.2 | 10 Dec | completed smoke tests, category A | ledger: metadata only; configs: four are resume parents of sibling smokes that are also finished; queue: none | as above |
| M2 | `.../runs/ACQ3-CPURESUME-*` (5 of 6 runs, payload only) | 17.3 | 10 Dec | completed CPU resume validation, category B | same | as above |
| M2 | `.../runs/ACQ3-QPOWERCUT-*` (8 runs, payload only) | 31.0 | 10 Dec | completed power-cut validation, category B | same; queue: none | as above |
| M1 + M2 | `.../runs/REPA-SMOKE` (M1), `REPA-SMOKE2` (both), `ROLLING-SMOKE` (both), payload only | 63.3 + 49.2 | 9 Dec | completed smoke tests (queue PASS), step ≤ 40 | a–e: none | smoke states |
| M1 | `~/frankenstein-lab/phon/v3_060/smoke`, `~/frankenstein-lab/phon/smoke_it_003` | 20.2 + 12.0 | 24 Nov, 20 Nov | smoke runs of an idle campaign (last step ≤ 400) | a–e: none | smoke checkpoints |
| M1 + M2 | `~/frankenstein-lab/asr-bench-cache`, `~/frankenstein-lab/phon/fleurs_cache` | 35.4 + 42.9 | 20–28 Nov | download caches of a public benchmark corpus | a–e: none | download and preparation time. If `fleurs_cache` holds derived files the preparation must be rerun (NOT VERIFIED, content not opened) |
| M2 | `/tmp/ta2_dry`, `/tmp/ta3_dry`, `/tmp/tmp8b2fjj50` | 4.2 | 3 Dec, 16 Nov | dry-run outputs and a temp directory in `/tmp` | no open files | nothing durable; `/tmp` is cleared at reboot anyway |
| M1 + M2 | `~/.cache/pip` | 0.4 + 0.4 | – | package download cache | – | nothing |

### Class 2 — verified redundant copies

| Machine | Path | GiB | Last modified | Why class 2 | References checked | What would be lost |
|---|---|---|---|---|---|---|
| M2 | `~/omni/models/omniASR-CTC-3B-v2.pt`, `~/frankenstein-lab/omni_v2/omniASR-CTC-3B-v2.pt` | 23.0 | file date 2025-12-10 | two of four separate copies on M2 of one model (PARTIAL HASH + size + name); the `~/omni-cache` copy and the archive copy would remain, plus one on M1 | a–e: none | nothing if a full hash confirms; run it before acting |
| M2 | blobs shared between `f2-setup-test/hf`, `fresh_w001/hf`, `f3-setup-test5/hub` and `~/mynah-s2s/hf-v3` | 6.2 | 20–21 Nov | same content-addressed name and size in another cache | a–e: none | nothing; the cache snapshot that loses the blob stops resolving |
| M1 | blobs present in two caches: `phon/hf` vs `~/mynah-s2s/hf-cache`, `~/.cache/huggingface` vs `hf-v3`, inside `hf-cache` | 7.7 | Nov | same content-addressed name and size | a–e: none | as above |

The large verified duplicate (section 4 row 1) is not here because it is inside a protected archive; see class 5.

### Class 3 — historical checkpoints requiring scientific review

| Machine | Path | GiB | Last modified | Why class 3 | References checked | What would be lost |
|---|---|---|---|---|---|---|
| M1 | `runs/ACQ-*` (19 runs) and `ACQ-SMOKE-*` (3) | 194.2 | 9–10 Dec | current campaign, RETAINED by owner decision; 5 runs named by HELD entries | queue live for A0, A0K, A2, A2K, A3 | acquisition-curve intermediates |
| M1 | `runs/R10-*` (11 runs) | 121.7 | 10 Dec | RETAINED; R10-FLAT-A4K is a parent of 3 runs and of a PENDING entry | queue live for 4 runs | R10 arms |
| M1 | `runs/W1-DROPFBM`, `W1-REPRO` | 61.6 | 9 Dec | 7 checkpoints each; evaluation entries BLOCKED in the queue | queue live | W1 curve |
| M1 | `runs/W2T-FLAT`, `W3R-REPA`, `INTERP-FLAT-A4K`, `ACCESS-SMOKE-Y`, `E2TEST` | 76.4 | 9–10 Dec | current campaign; W2T-FLAT step 8000 is named by M2's queue | queue live for W2T, W3R, ACCESS | – |
| M1 | `runs/RNG-AUDIT-HYBRID-V3`, `-V3-Y` | 93.1 | 9 Dec | RNG audit runs with 12 and 18 checkpoints at step ≤ 6; each is a resume parent of one run | configs | audit reproducibility evidence |
| M2 | `runs/ACQ-*` (15), `ACQ-SMOKE-*` (2), `ACQ3-CPURESUME-FLAT2A`, `ACQ3-SMOKE-F3A` | 179.1 | 9–10 Dec | RETAINED; the two ACQ3 runs are named by a live queue entry | queue live | – |
| M2 | `runs/R10-*` (7), `RNG-AUDIT-FLAT-V2`, `-V2-Y`, `W3R-*` (5), `W2B-FLAT`, `INTERP-FLAT-A4K` | 239.6 | 9–10 Dec | RETAINED / audit; RNG-AUDIT-FLAT-V2-Y is named by HELD and PENDING entries | queue live | – |
| M1 | `~/frankenstein-lab/phon/v3_060` without `smoke`, `moved_aside`, `candidates_20261126` | 239.3 | 28 Nov | 9 arms with 2–12 intermediate checkpoints and 2–8 optimizer states each | a–e: none | ability to resume or re-evaluate intermediate steps |
| M1 | `~/frankenstein-lab/phon/recipe_eu` without `data` | 172.3 | 24 Nov | 9 stage runs; each stage is presumably the parent of the next (lineage NOT VERIFIED, no parent field found) | a–e: none | stage lineage of the EU model |
| M1 | `~/frankenstein-lab/phon/langemb_exp`, `pilot_it_004`, `pilot_itv_006`, `pilot_ites_007`, `pilot_4l_008` | 139.6 | 20–28 Nov | pilots and arms, completed or partial | a–e: none | pilot checkpoints |
| M2 | `~/frankenstein-lab/phon/v3_060` without `moved_aside`, `candidates_20261126` | 217.1 | 28 Nov | 8 arms, same shape | a–e: none | as M1 |
| M2 | `~/frankenstein-lab/phon/recipe_africa` without `data`; `recipe_eu` without `data` | 154.7 | 24 Nov | 9 stage runs | a–e: none | stage lineage of the Africa model |
| M2 | `~/frankenstein-lab/phon/langemb_exp` | 168.7 | 28 Nov | 3 real arms and 11 smoke / CPU-injection arms. It contains `moved_aside_*` subdirectories, which are protected and must be excluded from any thinning | a–e: none | – |
| M2 | `~/frankenstein-lab/phon/pilot_xhsn`, `diag_t123` | 126.4 | 28 Nov | 3-arm pilot, diagnostics | a–e: none | – |
| M2 | `~/fable-upb-staging/regression/g2p_microtrain` | 112.0 | 5 Dec | 4 arms, 13 + 13 + 7 + 7 checkpoints | one live queue entry names its job script | intermediates of a finished experiment |
| M1 / M2 | `~/fable-upb-staging/regression/` other probe trees; M2 `run`, `weekend` | 28.7 / 95.0 | 3–6 Dec | finished UPB probes with deltas | M1 `weekend_dgx1` and M2 `run/ta3`, `weekend/shared/dev.json` named by live entries | – |
| M1 + M2 | `~/frankenstein-lab/afrique_tools_lora*` (8 per machine) | 63.2 + 63.2 | 19–22 Nov | merged models; 5 exist on both machines (PARTIAL HASH) | a–e: none | a merge is reproducible from adapter + base only if the adapters are kept (NOT VERIFIED) |
| M2 | `~/frankenstein-lab/{hf-upload,pocket-tts-deltas,pocket-voices,pocket-pkgs,runs-v2,omni_torch}` and the rest of `omni_v2` | 82.7 | 18–21 Nov | upload staging and per-language deltas of published or candidate models | a–e: none | local copies of published artifacts; whether all were published is NOT VERIFIED |
| M1 | `~/mynah-s2s/ml`, `~/frankenstein-lab/{omni_v2,omni3b,omni_torch}` | 26.3 | Mar–Nov | older lab checkpoints; 17.3 GiB of this is hardlinked elsewhere and would free nothing | a–e: none | – |

### Class 4 — essential research assets

| Machine | Path | GiB | Why essential |
|---|---|---|---|
| M1 | `runs/W2-HYBRID`, `W2-ATOMIC`, `W2-FLAT`, `PEER-W2-FLAT` | 82.5 | model parents: step 8000 is named as parent by 44, 5 and 27 run configs and by PENDING / HELD entries |
| M2 | `runs/W2-FLAT`, `W2-SHUF`, `W1-DROP`, `REUSE`, `RECOVER` | 107.4 | W2-FLAT step 8000 is the parent of 52 runs; all named by PENDING entries |
| M1 | `.../upb_native_r9/relocated_from_dgx2` (W1-R9) | 25.7 | the only copy of W1-R9; M2's queue names its step 1000 and 2000 checkpoints at the M2 path, where they do not exist |
| M2 | `worker-runtime/dgx2/runs/UPB-NATIVE-B-*` | 66.0 | three checkpoints named by live queue entries |
| M1 + M2 | `~/upb-remote-evacuation-20261129` outside `worker-runtime` (coordinator, queues, evaluator runtime, `upb-remote`) | 12.3 + 14.8 | provenance archive, live coordinator (21 and 14 processes run from it) |
| M1 + M2 | `~/fable-upb-staging/data`; M1 `checkpoints`; M2 `regression/weekend2_dgx2`, `campaign-audit` | 42.5 + 39.1 | manifests and data named by run configs (`run/kab1b/*.jsonl` in every config) and live entries |
| M1 + M2 | all run metadata under `upb_native_r9` (`audit`, `summaries`, `v2`–`v5`, `peer`, configs, indexes, verdicts) | small, not in the class total | ledger evidence |
| M1 + M2 | `~/frankenstein-lab/phon/{frozen,v3_060/candidates_20261126,release_v2}`, `recipe_*/data`; M2 `stit_rt` | 81.7 + 96.5 | frozen parents and release candidates (a frozen checkpoint was open by a process on M1 during the audit), original training data, evaluator baseline |
| M1 + M2 | `~/mynah-s2s` without its two model caches and `ml` | 36.9 + 59.1 | the engine, its environments, published artifacts, the job queue (running on M2) |
| M2 | `~/frankenstein-lab/cache`, `~/mynah-s2s-ml-archive`, `~/omni-pub` | 45.8 | open by a live process; archive that `~/mynah-s2s-ml-m4` symlinks into; interpreter base of five environments |
| M1 + M2 | `~/research-provenance-20261206` (0.4 on M1), `~/stit-*` | small | provenance, pinned measurement tooling |

### Class 5 — unknown or ambiguous

| Machine | Path | GiB | Last modified | Why class 5 | What is known |
|---|---|---|---|---|---|
| M1 | `~/upb-remote-evacuation-20261129/worker-runtime/shared/peer-runtime` | 337.9 | 6 Dec (logs 9 Dec) | protected archive | verified mirror of M2's `dgx2/runs` (section 4 row 1); no reference from a–e. Its 6 `*.pt.tmp` files (5.2 GiB) are interrupted transfers. If M2's copy is the canonical one this is the largest single recoverable item on either machine |
| M1 | `.../worker-runtime/dgx1r9t/runs` | 215.3 | 9 Dec | protected archive | 6 smoke runs at step ≤ 6 (4 FAIL, 2 PASS); no reference from a–e; same category as tonight's prune |
| M2 | `.../worker-runtime/dgx2r9t/runs` | 63.2 | 9–10 Dec | protected archive | 2 smoke runs at step ≤ 6 |
| M1 | `.../worker-runtime/dgx1/runs`, `dgx1b/runs` | 240.4 | 6 Dec | protected archive | about 120 deltas of 1.1 GiB and 46 checkpoints; 143 runs INCONCLUSIVE. One run named by a live entry |
| M2 | `.../worker-runtime/dgx2/runs` without `UPB-NATIVE-B-*` | 264.4 | 6 Dec | protected archive | the original of the M1 mirror |
| M1 + M2 | `moved_aside` directories: `runs/_moved_aside`, `phon/v3_060/moved_aside`, M2 `~/frankenstein-lab/moved_aside` | 27.8 + 68.2 | 20 Nov–10 Dec | protected by name | measured only. M2 `langemb_exp` holds further `moved_aside_*` subdirectories not sized separately |
| M1 + M2 | `~/mynah-s2s/hf-cache`, `hf-v3` | 171.9 + 109.0 | Apr–Dec | model caches of the serving engine | regenerable in principle, but which models the engine still loads was not determined; M1's `hf-cache` is twice M2's |
| M1 | `~/.cache/huggingface` | 24.0 | May–Dec | about 30 model and dataset repos unrelated to the current campaigns | no reference from a–e; needs the owner's per-repo answer |
| M1 + M2 | `~/frankenstein-lab/phon/hf`, `hf_enc`, `~/omni-cache`; M2 `phon/whisper_v3`, `transplant-lab` | 61.2 + 42.1 | Nov | model caches and a lab of idle campaigns | M1 `~/omni-cache` frees only 3.6 GiB (the rest is hardlinked) |
| M2 | setup-test caches not covered by class 2 | 36.7 | 20–21 Nov | M2 counterparts of the caches the owner removed on M1 on 9 Dec, but most of their large blobs exist nowhere else on M2 | an owner-published model revision may no longer be downloadable |
| M1 + M2 | `~/disk` | 152.1 + 187.7 | Oct–Nov, one set 4 Dec | ASR fine-tuning audio; the fine-tune run trees were removed on 9 Dec, so no consumer is visible | 36.4 GiB is on both machines by size + count; M2 `ar_a2` (74.8) is an extracted public corpus |
| M1 + M2 | `~/itsnap` | 33.3 + 33.3 | 30 Oct | snapshot of a RAM-disk training mix; identical on both machines by size + count only | – |
| M2 | `~/fv21dry` | 15.2 | 2 Nov | dry-run staging holding a copy of training audio | not equal by count to `~/disk/mix/es` (45 264 vs 45 353 files) |
| M1 + M2 | `~/backup` | 3.4 + 8.2 | 5–7 Nov | now the only copies of the ASR fine-tuning results removed on 9 Dec | keep until the owner confirms |
| M1 | `/usr/share/ollama` | 54.5 | Apr; one blob 19 Nov | local LLM server, service active | three April model blobs (24.0, 18.0, 13.8 GB) |
| M2 | Docker image `vllm/vllm-omni` nightly | 26.1 GB | pulled 4 Nov | no container uses it; a nightly tag may not be pullable again | – |
| M2 | `/tmp/upb_takeover_cpu_20261128` | 11.9 | 28 Nov | looks like takeover evidence (reference checkpoint, logs) stored in `/tmp`; a reboot deletes it | no open files. If it matters it should not live in `/tmp` |
| M1 + M2 | environments outside the engine | 44 + 51 | Jun–Dec | rebuildable, but which are still needed is not knowable from disk; no live process runs from any of them | 5 Mac-copied environments are dead |
| M1 + M2 | `~/qwen-ft` (M1, 15.2), `~/mynah-s2s-ml-m4`, M2 `~/omni` remainder, `versa_proto`, worktrees, withheld directories, operating system | remainder | – | not itemised | – |

## 6. Largest historical offenders

| # | M1 | GiB | M2 | GiB |
|---|---|---|---|---|
| 1 | `upb_native_r9/runs` (current campaign, 2 days) | 706.4 | `upb_native_r9/runs` (current campaign, 2 days) | 700.5 |
| 2 | `worker-runtime/shared/peer-runtime` (mirror of M2) | 337.9 | `worker-runtime/dgx2/runs` | 330.4 |
| 3 | `phon/v3_060` | 289.5 | `phon/v3_060` | 236.9 |
| 4 | `worker-runtime/dgx1r9t/runs` (6 smoke runs) | 215.3 | `smokes_20261209_returned` (5 smoke runs) | 175.6 |
| 5 | `worker-runtime/dgx1/runs` | 212.4 | `phon/recipe_africa` | 173.3 |
| 6 | `phon/recipe_eu` | 194.2 | `phon/langemb_exp` | 168.7 |
| 7 | ext4 root reserve | 190.8 | ext4 root reserve | 190.7 |
| 8 | `~/mynah-s2s/hf-cache` + `hf-v3` | 171.9 | `phon/pilot_xhsn` | 114.5 |
| 9 | `~/disk` (ASR audio) | 152.1 | `regression/g2p_microtrain` | 112.0 |
| 10 | `phon` pilots (4) | 95.8 | `~/mynah-s2s/hf-cache` + `hf-v3` | 109.0 |
| 11 | `afrique_tools_lora*` (8 merges) | 63.2 | `~/disk/mix` | 97.9 |
| 12 | `/usr/share/ollama` | 54.5 | `~/disk/ft-audio` | 89.8 |
| 13 | `phon/hf` + `hf_enc` | 46.1 | `moved_aside` directories | 68.2 |
| 14 | `phon/langemb_exp` | 43.8 | `afrique_tools_lora*` (8 merges) | 63.2 |
| 15 | `~/itsnap` | 33.3 | `worker-runtime/dgx2r9t/runs` (smokes) | 63.2 |

Single runs worth naming: `RNG-AUDIT-HYBRID-V3-Y` 53.5 GiB for an audit at step ≤ 6 (M1); `v3B2_b70` 55.6 GiB
with 20 checkpoints and 10 optimizer states (M2); each `R9-V2-SMOKE2/3` run 39.8 GiB for 9 checkpoints at step ≤ 6.

## 7. Storage lifecycle policy proposal

Retention by artifact type:

| Artifact | Keep | Until |
|---|---|---|
| Smoke, dry-run, CPU-validation, power-cut and resume-test runs | metadata, logs, checkpoint index with sha256 | payload removed when the verdict is written, at most 24 h later |
| Failed or aborted runs | metadata and logs; the last checkpoint only if a post-mortem is open | 7 days |
| Completed arms of the active campaign | all checkpoints named in the queue, the ledger or a config | until the campaign's close-out review |
| Completed arms after close-out | last, best and any checkpoint named as a parent; raw weights only | indefinitely, one canonical copy |
| Optimizer / EMA / rolling state | only for the last checkpoint of a run that may be resumed | 14 days after the run's last write |
| Parents, frozen checkpoints, release candidates | everything, with sha256 | indefinitely |
| Original manifests and raw datasets | one canonical copy | indefinitely |
| Derived datasets, latents, download caches | – | 30 days without access |

Checkpoint thinning: at run end keep steps on a doubling grid (250, 500, 1000, 2000, …) plus last and best; a
run that keeps more than 4 checkpoints or more than 40 GiB must say why in its config. A smoke run writes its
checkpoints to a scratch directory that the job removes itself on PASS.

One canonical copy across the two machines: a parent or dataset lives on the machine that produced it, and the
peer gets a copy only while a queued job there needs it, recorded in a `CANONICAL.tsv` (path, machine, sha256,
bytes, borrower). Mirrors such as `peer-runtime` carry an expiry date in that file. Moving a run to the other
machine updates the queue paths in the same change (W1-R9 today is named at a path where it does not exist).

Caches: one Hugging Face cache per machine (`HF_HOME` set once) instead of seven or eight; 150 GiB quota; no
per-experiment or per-setup-test cache directories. pip / uv caches capped at 5 GiB. Docker images unused for
30 days are listed in the weekly report. Nothing that must survive is written to `/tmp`.

Weekly report (cron, read-only, niced; the scripts of this audit do it in about 3 minutes per machine with a warm
cache): `df`, top 30 directories, bytes written in the last 7 days by root, checkpoint count and bytes per run,
runs over the thinning limit, payloads of finished smoke runs still present, caches over quota, files older than
their retention. Thresholds on available space: 600 GiB warn, 400 GiB no new multi-arm batch without a thinning
pass, 250 GiB workers stop accepting training jobs. Both machines are already under the second threshold (M1 398 GiB,
M2 267 GiB).

Manifest before delete: every removal goes through a dry-run manifest in the format already used tonight
(`upb-prune-manifest/1`: path, bytes, sha256, reason, authorisation), checked against live queue entries, ledger
evidence, parent fields and protected names, then applied, then stored under `summaries/`. No `rm` outside a
manifest, including for trees outside `upb_native_r9`.

Separate from retention: the 5 % ext4 root reserve holds 191 GiB per machine. Lowering it to 1 % would return
about 153 GiB of usable space on each machine without deleting anything. It is a filesystem setting that needs
root and the owner's decision.
