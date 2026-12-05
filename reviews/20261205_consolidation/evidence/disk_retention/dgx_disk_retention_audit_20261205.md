# DGX disk-retention audit — 2026-12-05

## Scope and safety

This is a read-only audit of `dgx` (DGX1) and `dgx2`, with DGX2 inspected first. It covers the whole `/home/gabriele` tree, not only UPB: HF caches and models, UPB/S2S/Pocket-TTS artifacts, checkpoints, staging, source snapshots, worktree-like directories, datasets, runtimes and unrelated large model stores.

**No deletion, move, queue edit, remote repository/code edit, process stop or remote modification was performed.** The only local repository change is this requested new report file. All candidates below require explicit approval and a second use/provenance check.

Audit time: 2026-12-05, Europe/Rome. The SSH aliases resolve to `dgx` = `spark-950f` / `192.168.1.94` and `dgx2` = `edgexpert-944a` / `192.168.1.95`.

## Filesystem headroom

| Node | Hostname | Filesystem | Used | Free | Use% |
|---|---|---:|---:|---:|---:|
| DGX1 (`dgx`) | `spark-950f` | `/dev/nvme0n1p2`, 3.7T | 3.0T | 589G | 84% |
| DGX2 (`dgx2`) | `edgexpert-944a` | `/dev/nvme0n1p2`, 3.7T | 3.3T | 216G | 94% |

DGX2 is the retention priority: it has only about 216 GB free. The next priority is not a blind cleanup but resolving duplicate HF/runtime copies and old staging after checking their consumers.

## Largest top-level owners

The following are disjoint top-level `/home/gabriele` directories; sizes are `du -x -h` measurements from the audit.

### DGX2

| Absolute path | Size | mtime | Main content / assessment |
|---|---:|---|---|
| `/home/gabriele/frankenstein-lab` | 1.5T | 2026-12-04 23:10 | Historical phonetic/G2P research, datasets, model runs, moved-aside/trash and old source snapshots. Preserve evidence; audit subtrees before any retention action. |
| `/home/gabriele/mynah-s2s` | 348G | 2026-11-20 16:50 | S2S source, HF caches (122G), HF v3 cache (88G), models (22G), `oss-test` (79G), data/results and virtual environments. Source and unique artifacts are preserved. |
| `/home/gabriele/upb-remote-evacuation-20261129` | 278G | 2026-11-30 06:38 | UPB coordinator, source archive, evidence and worker runtime. Its `worker-runtime` is 263G and is live for queue workers/collector. |
| `/home/gabriele/tyger-lab` | 220G | 2026-11-18 18:08 | Tyger/Pocket-TTS experiments; `cache/hf` alone is 186G. No Tyger process was visible in the process sample. |
| `/home/gabriele/disk` | 188G | 2026-10-28 09:54 | Audio/data mixtures (`ft-audio` 90G, `mix` 98G). Treat as unique dataset/evidence until manifests prove otherwise. |
| `/home/gabriele/fable-upb-staging` | 187G | 2026-12-05 13:07 | Active/recent UPB staging: regression 128G, run 26G, data 11G, G2P microtrain 64G. Queue packages and current evidence refer to it. |
| `/home/gabriele/.cache` | 41G | 2026-11-20 23:59 | Mostly regenerable `uv` 34G and pip 5.6G; HF cache here is only 144M. |
| `/home/gabriele/mynah-s2s-ml-m4` | 73G | 2026-11-16 | Historical S2S/TTS archive, including duplicated research runs and checkpoints. Preserve until lineage is explicitly closed. |
| `/home/gabriele/omni-cache` | 12G | 2026-11-17 | Cached OmniASR model files; regenerable in principle, but retain until model provenance/use is checked. |

Important DGX2 nested owners:

- `/home/gabriele/frankenstein-lab/phon`: 844G; `v3_060` 237G, `recipe_africa` 174G, `langemb_exp` 169G, `pilot_xhsn` 115G, `fleurs_cache` 22G and `stit_rt` 21G.
- `/home/gabriele/upb-remote-evacuation-20261129/worker-runtime`: 263G; `dgx2` 261G and `dgx2b` 2.4G. The worker processes use these paths.
- `/home/gabriele/fable-upb-staging`: `regression/g2p_microtrain` 64G, `regression/weekend2_dgx2` 19G, `weekend/shared` 17G, and `checkpoints` 94M. The G2P and recent weekend artifacts are evidence, not disposable caches.
- `/home/gabriele/tyger-lab/cache/hf`: 186G, mostly November 18 model downloads; this is the largest clearly cache-like DGX2 subtree.

### DGX1

| Absolute path | Size | mtime | Main content / assessment |
|---|---:|---|---|
| `/home/gabriele/frankenstein-lab` | 1.0T | 2026-11-28 18:52 | Historical phonetic/G2P work; `phon` 779G. DGX1 still has live historical G2P listening servers, so some old-looking source trees are in use. |
| `/home/gabriele/mynah-s2s` | 465G | 2026-11-19 13:16 | S2S source and caches; `hf-cache` 339G and `hf-v3` 61G. |
| `/home/gabriele/upb-remote-evacuation-20261129` | 435G | 2026-11-30 06:38 | Worker runtime 422G, including a 263G `shared/peer-runtime` mirror of DGX2. Active collector/worker paths. |
| `/home/gabriele/keyra-models` | 248G | 2026-08-05 14:31 | Unrelated video/model store: LTX 23, H3, Krea2. No matching active process was visible; separate owner/provenance decision needed. |
| `/home/gabriele/disk` | 153G | 2026-10-28 09:54 | Audio/data mixtures. Preserve until dataset retention is approved. |
| `/home/gabriele/mynah-s2s-ml-m4` | 123G | 2026-11-17 10:10 | Historical S2S/TTS archive and repeated training states. Preserve evidence first. |
| `/home/gabriele/.cache` | 87G | 2026-11-24 01:57 | HF 39G, `uv` 36G and pip about 11G; mostly cache-like but not automatically safe while jobs may be resumed. |
| `/home/gabriele/fable-upb-staging` | 51G | 2026-12-05 13:07 | Current UPB staging and checkpoints; preserve. |
| `/home/gabriele/omni-cache` | 16G | 2026-11-11 15:13 | OmniASR cached models. |

## HF caches and heavy model files

### DGX2

| Path | Size | Representative contents | mtime |
|---|---:|---|---|
| `/home/gabriele/tyger-lab/cache/hf` | 186G | Qwen3.6/Qwen3.5 variants, Gemma 4, Pocket-TTS, Tyger and other Tyger experiments | 2026-11-18 |
| `/home/gabriele/mynah-s2s/hf-cache` | 122G | NemotronLabs VoiceChat 11B 44.4G; MiniCPM-o 4.5 19G; Nemotron GGUF 6.1G; Qwen3-TTS 2.4G | 2026-11-24 |
| `/home/gabriele/mynah-s2s/hf-v3/hub` | 88G | AfriqueQwen 9B 34G; AfriqueQwen 4B 9.7G; Qwen3.5 4B 8.8G; Qwen3.5 4B 50L 9.7G; Pocket-TTS/Tyger | 2026-11-19 |
| `/home/gabriele/frankenstein-lab/cache/hf` | 19G | Nemotron Nano 9B 17G and ASR cache | 2026-11-17 |
| `/home/gabriele/frankenstein-lab/phon/hf/hub` | 17G | Wav2Vec2 eSpeak 4.8G plus blobs/datasets | 2026-11-26 |
| `/home/gabriele/upb-remote-evacuation-20261129/hf_cache/hub` | 2.4G | Wav2Vec2 eSpeak evaluator model | 2026-11-29 |

Large individual DGX2 files include Nemotron VoiceChat 11B (44,382,749,892 bytes), AfriqueQwen 9B model.safetensors (17,907,663,008 bytes), Gemma 4 E4B (15,992,595,884 bytes), Qwen3.6 35B quantized shards around 10G each, and MiniCPM-o shards around 5.3G each.

### DGX1

| Path | Size | Representative contents | mtime |
|---|---:|---|---|
| `/home/gabriele/mynah-s2s/hf-cache` | 339G | Qwen3 Omni 30B 66G; Kimi Audio 40G; Kame 30G; Nemotron VoiceChat 11B 42G; several 15–19G speech/LLM models | 2026-11-24 |
| `/home/gabriele/.cache/huggingface/hub` | 39G | Personaplex 7B 16G plus 22G shared blobs | 2026-11-19 |
| `/home/gabriele/mynah-s2s/hf-v3/hub` | 61G | Qwen3.5 4B 8.8G; AfriqueQwen 4B 9.7G; OmniASR 3B 5.9G; Pocket-TTS/Tyger | 2026-11-19 |
| `/home/gabriele/keyra-models` | 248G | LTX 23 131G, H3 71G, Krea2 46G; largest individual file is 46.1G | 2026-08-05 |
| `/home/gabriele/mynah-s2s-ml-m4` | 123G | Historical EARTTS runs; repeated `train_state.pt` files around 884M | 2026-11-17 |

Large individual DGX1 files include LTX 2.3 22B (46,149,345,334 bytes), Nemotron VoiceChat 11B (44,382,749,892 bytes), Kame (31,275,273,448 bytes), Kimi Audio (19,008,505,142 bytes), and OmniASR CTC 3B (12,325,937,624 bytes).

HF caches are regenerable only in the narrow sense that Hugging Face can download them again. They are not automatically disposable: some models are not mirrored elsewhere locally, some checkpoints/configurations may be tied to a run, and licensing/provenance still needs checking.

### Largest individual files sampled

| Node | Size | mtime | Absolute path |
|---|---:|---|---|
| DGX1 | 46,149,345,334 | 2026-07-21 16:49 | `/home/gabriele/keyra-models/ltx23/distilled/ltx-2.3-22b-distilled-1.1.safetensors` |
| DGX1 | 44,382,749,892 | 2026-11-10 16:44 | `/home/gabriele/mynah-s2s/hf-cache/models--nvidia--NVIDIA-NemotronLabs-VoiceChat-11B/blobs/d553750c29434a6bb524377e17634c6cafdbf621892e643a77f406e51570354b` |
| DGX1 | 31,275,273,448 | 2026-11-10 11:41 | `/home/gabriele/mynah-s2s/hf-cache/models--SakanaAI--kame/blobs/29ff0aefb06307100183d60da7667d27f7fd6f039fc23115dca37675bcd0fc7a` |
| DGX1 | 19,008,505,142 | 2026-11-10 08:23 | `/home/gabriele/mynah-s2s/hf-cache/models--moonshotai--Kimi-Audio-7B-Instruct/blobs/cdeeec41e629565439cd8ef807c8a014ad6ce052cce0c259c7bfe3fe6ada3f51` |
| DGX2 | 44,382,749,892 | 2026-11-10 16:44 | `/home/gabriele/mynah-s2s/hf-cache/models--nvidia--NVIDIA-NemotronLabs-VoiceChat-11B/blobs/d553750c29434a6bb524377e17634c6cafdbf621892e643a77f406e51570354b` |
| DGX2 | 17,907,663,008 | 2026-11-20 03:22 | `/home/gabriele/mynah-s2s/hf-v3/hub/models--McGill-NLP--AfriqueQwen3.5-9B-50Langs-Instruct-v1/snapshots/693f12e444a30971ca53889128d7bade9491ecb3/model.safetensors` |
| DGX2 | 15,992,595,884 | 2026-11-18 13:01 | `/home/gabriele/tyger-lab/cache/hf/hub/models--google--gemma-4-E4B-it/blobs/cfbd3d2f1cd71bd471c37fe2bf8546d5028d41e5736f64e1ca6c6b8893125503` |

## Exact duplicate evidence

### Confirmed on DGX2 with `cmp -s`

The following pairs have equal size and byte-for-byte identical content. The filename is also the HF content-address identifier.

| Size | Content ID | Copy A | Copy B |
|---:|---|---|---|
| 5,329,398,688 | `26a93f066e1916adb13453dae5a0c707c0fbc71299ed98779571a907b8e74c61` | `/home/gabriele/mynah-s2s/hf-v3/hub/models--Qwen--Qwen3.5-4B/blobs/26a93f066e1916adb13453dae5a0c707c0fbc71299ed98779571a907b8e74c61` | `/home/gabriele/tyger-lab/cache/hf/hub/models--Qwen--Qwen3.5-4B/blobs/26a93f066e1916adb13453dae5a0c707c0fbc71299ed98779571a907b8e74c61` |
| 3,990,429,408 | `cb544bd9bfae93dc59b0f22b292f5933573854a7f9b97835c67060d7d910e188` | `/home/gabriele/mynah-s2s/hf-v3/hub/models--Qwen--Qwen3.5-4B/blobs/cb544bd9bfae93dc59b0f22b292f5933573854a7f9b97835c67060d7d910e188` | `/home/gabriele/tyger-lab/cache/hf/hub/models--Qwen--Qwen3.5-4B/blobs/cb544bd9bfae93dc59b0f22b292f5933573854a7f9b97835c67060d7d910e188` |
| 2,608,038,632 | `4acb6661c64817e2efba64778db6c2688296bf770f69a61258db7f93e9335b21` | `/home/gabriele/mynah-s2s/hf-v3/hub/models--nineninesix--tyger/blobs/4acb6661c64817e2efba64778db6c2688296bf770f69a61258db7f93e9335b21` | `/home/gabriele/tyger-lab/cache/hf/hub/models--nineninesix--tyger/blobs/4acb6661c64817e2efba64778db6c2688296bf770f69a61258db7f93e9335b21` |
| 1,304,206,614 | `778b53dbb241068107362d9fc73e53751f5f1176ac4b690a7f96b4ad7d8b9f9a` | `/home/gabriele/mynah-s2s/hf-v3/hub/models--kyutai--pocket-tts/blobs/778b53dbb241068107362d9fc73e53751f5f1176ac4b690a7f96b4ad7d8b9f9a` | `/home/gabriele/tyger-lab/cache/hf/hub/models--kyutai--pocket-tts/blobs/778b53dbb241068107362d9fc73e53751f5f1176ac4b690a7f96b4ad7d8b9f9a` |
| 1,263,535,127 | `3173bde9e9ce490fa0f989e413c42f25bc1820c020adc1e6b9b87025b3cfcc5e` | `/home/gabriele/frankenstein-lab/phon/hf/hub/models--facebook--wav2vec2-lv-60-espeak-cv-ft/blobs/3173bde9e9ce490fa0f989e413c42f25bc1820c020adc1e6b9b87025b3cfcc5e` | `/home/gabriele/upb-remote-evacuation-20261129/hf_cache/hub/models--facebook--wav2vec2-lv-60-espeak-cv-ft/blobs/3173bde9e9ce490fa0f989e413c42f25bc1820c020adc1e6b9b87025b3cfcc5e` |

The full paths and the commands used are recorded in the command/evidence section below; abbreviated paths in this table are unambiguous by their content ID.

### Content-addressed duplicates observed on DGX1

The same HF blob ID and byte size occur in more than one local cache, which is an exact duplicate under the HF cache layout. A full `cmp` was not repeated for every 1–17G pair.

- `db1290db583cdaa6cb4de444ed279e0b586ca2a372b41434b07a7461c8c0e2f4` (16,742,874,000 bytes): `/home/gabriele/mynah-s2s/hf-cache/models--nvidia--personaplex-7b-v1/blobs/db1290db583cdaa6cb4de444ed279e0b586ca2a372b41434b07a7461c8c0e2f4` and `/home/gabriele/.cache/huggingface/hub/models--nvidia--personaplex-7b-v1/blobs/db1290db583cdaa6cb4de444ed279e0b586ca2a372b41434b07a7461c8c0e2f4`.
- `b58420e6f13c28568cd96dbe690e01e8f4e2ea9c00aa799a4c5502706775d55c` (1,702,754,550 bytes): `/home/gabriele/mynah-s2s/hf-cache/blobs/b5/b58420e6f13c28568cd96dbe690e01e8f4e2ea9c00aa799a4c5502706775d55c` and `/home/gabriele/frankenstein-lab/phon/hf/hub/blobs/b5/b58420e6f13c28568cd96dbe690e01e8f4e2ea9c00aa799a4c5502706775d55c`.
- `62801d2874749b257961440c2663856c2ba907c37dd38a8242a29d949c3d6d6d` (1,263,535,127 bytes) and `aaf38ba2c545514050f5a8aef13c6e59c20cacc6502a296cbf8378ad23e54954` (1,263,414,648 bytes): Wav2Vec2-related blobs in `/home/gabriele/mynah-s2s/hf-cache` and `/home/gabriele/frankenstein-lab/phon/hf/hub`.
- `e8f173c31f8a5bfbdb05d2bab4d89aad2f45a066d299e2c7d2e76b0aa4e462d4` (1,262,114,199 bytes): shared blob in `/home/gabriele/mynah-s2s/hf-cache` and `/home/gabriele/frankenstein-lab/phon/hf`.
- `836b7b357f5ea43e889936a3709af68dfe3751881acefe4ecf0dbd30ba571258` (682,293,092 bytes): identical tokenizer/model blob repeated between Qwen3-TTS Base and CustomVoice cache entries under `/home/gabriele/mynah-s2s/hf-cache`.

### Cross-DGX runtime mirror

`/home/gabriele/upb-remote-evacuation-20261129/worker-runtime/shared/peer-runtime` on DGX1 is 263G and mirrors DGX2's `worker-runtime/dgx2` (261G). Two representative files were hashed on both machines:

- `/home/gabriele/upb-remote-evacuation-20261129/worker-runtime/shared/peer-runtime/runs/PX-rebind-ta-20261204T105602Z/train/delta_tae_004000.safetensors` on DGX1 and `/home/gabriele/upb-remote-evacuation-20261129/worker-runtime/dgx2/runs/PX-rebind-ta-20261204T105602Z/train/delta_tae_004000.safetensors` on DGX2, 1,224,387,836 bytes, SHA-256 `30be2344bae965e69d42eb3ed1ddc980f0d3904e7544caba47f2ff6d7abcdcb7` on both nodes.
- `/home/gabriele/upb-remote-evacuation-20261129/worker-runtime/shared/peer-runtime/runs/WKD2-B30US-s2-20261205T064508Z/export/b30us2600/delta_b30us2600.safetensors` on DGX1 and `/home/gabriele/upb-remote-evacuation-20261129/worker-runtime/dgx2/runs/WKD2-B30US-s2-20261205T064508Z/export/b30us2600/delta_b30us2600.safetensors` on DGX2, 1,224,383,568 bytes, SHA-256 `5f4703a65a954e1779dbfa1b14c3eea2e61940e6a102c45ff2123a0369cafd7e` on both nodes.

Both pairs also have the same mtime. This is a real space opportunity eventually, but it is **not a deletion candidate now**: DGX1's `runtime_collector.py` actively maintains the peer mirror, and the queue workers use the runtime trees.

## Active processes, queues and source-use signals

- DGX2 has two live queue workers: `persistent_dgx2.json` and `persistent_dgx2b.json`, both running `scripts/queue_worker.py` with commit `91fa20f`, source root `/home/gabriele/upb-remote-evacuation-20261129/upb-remote`, runtime under `worker-runtime`, and Python `/home/gabriele/mynah-s2s/.venv-v2/bin/python`.
- DGX1 has a live `persistent_dgx1.json` worker plus `runtime_collector.py`, which mirrors DGX2 into `shared/peer-runtime`.
- Queue status snapshot: DGX1 has 12 entries (`6 COMPLETE_HISTORY`, `6 PENDING`); DGX2 has 346 entries (`60 HELD`, `58 PASS`, `168 INCONCLUSIVE`, `35 FAILED`, `11 SKIPPED`, `8 COMPLETE_HISTORY`, `6 FAIL`); DGX2B has 32 entries (`22 PASS`, `5 INCONCLUSIVE`, `4 FAIL`, `1 HELD`). No queue file was modified.
- `nvidia-smi` showed 0% GPU utilization and no compute application on both nodes during the audit. This only describes the instant sampled; it does not make the worker/runtime evidence disposable.
- DGX1 still has two historical G2P listening servers using `/home/gabriele/frankenstein-lab/code-phon-060-m2/...` and `code-phon-060/...`. Those trees must not be deleted based only on age.

## Staging and old-source candidates

### Preserve / do not classify as disposable

- `/home/gabriele/fable-upb-staging/source-baselines` is 55M and contains four source snapshots: `mynah-s2s-5b915d5`, `mynah-s2s-ab4495a`, `mynah-s2s-547ae67`, `mynah-s2s-8ad6138`. These are provenance anchors and should remain until the final release identity is closed.
- DGX2 `/home/gabriele/fable-upb-staging/regression/g2p_microtrain` is 64G; DGX1 has the current G2P evidence in the shared/runtime mirror. Preserve historical results and manifests, including the distinction between historical non-commercial dependencies and the current commercial runtime.
- `/home/gabriele/disk`, UPB `data`, `fable-upb-staging` data, and phonetic audio/evaluator artifacts may be unique. Do not remove on size/mtime alone.
- Active runtime/checkpoint trees under `worker-runtime/dgx1`, `dgx2`, `dgx1b`, `dgx2b` and `shared/peer-runtime` are live or peer-maintained.

### Candidates for a later approval pass

These are not approved deletions; they are the highest-value places for a subsequent manifest-and-consumer review.

1. **DGX2 Tyger HF cache:** `/home/gabriele/tyger-lab/cache/hf` (186G, mostly 2026-11-18). No Tyger process appeared in the sampled process list. First verify whether any approved Tyger/Pocket-TTS experiment still needs the exact revisions; then retain one canonical copy of every needed model and remove only unreferenced duplicate blobs.
2. **DGX2 S2S HF cache:** `/home/gabriele/mynah-s2s/hf-cache` (122G) and `/home/gabriele/mynah-s2s/hf-v3` (88G). These contain unique large models as well as confirmed duplicates with Tyger; map environment variables/symlinks and active manifests before pruning.
3. **DGX1 S2S HF cache:** `/home/gabriele/mynah-s2s/hf-cache` (339G), especially old unrelated experiments. Keep the models required by current S2S/Pocket-TTS work; separately approve cache eviction for unreferenced models.
4. **Regenerable package/driver caches:** DGX2 `~/.cache/uv` 34G, `~/.cache/pip` 5.6G and `~/.nv` 1.0G; DGX1 `~/.cache/uv` 36G, pip about 11G and `~/.nv` 1.0G. These are technically regenerable, but only after checking no active/resumable job depends on a local wheel or driver cache.
5. **DGX1 unrelated Keyra model store:** `/home/gabriele/keyra-models` (248G, July/August). No active consumer was observed; retain or remove only after confirming it is outside the current speech research and not needed for another project.
6. **Historical S2S/TTS archive:** `/home/gabriele/mynah-s2s-ml-m4` (123G DGX1, 73G DGX2). Many repeated training states have identical sizes, but hashes were not computed for all checkpoints. Preserve unique evidence and select canonical checkpoints before pruning repetitions.
7. **Frankenstein moved-aside/trash:** DGX2 has a 36G `moved_aside` subtree and multiple `trash-f2c*` directories reported at about 36G each; DGX1 has corresponding historical material. These are high-value only if manifests show they are obsolete. They include phonetic/G2P evidence and non-commercial historical material, so they are not safe to delete by directory name.
8. **Worktree-like source copies:** both nodes have many old top-level `*-wt`/audit directories from October–November. Individual trees are generally tens of MB, not the main disk issue, but they contribute source confusion. Remove only after checking Git worktree metadata, branch ownership and uncommitted changes.

## African G2P / Africa-TTS retention boundary

Historical copies containing `africa_g2p`, `africa_tts`, `AfriSpeech/africa-tts`, `pocket-tts-phonemes-africa`, `recipe_africa` or old `africatts` paths are present on both DGXs. Examples include DGX2 `frankenstein-lab/phon/recipe_africa` (174G), `phon/ext_models_w` (1.7G), and DGX1 `phon/recipe_africa` (23G), plus old HF/source snapshots.

These must never be treated as part of the commercial G2P release or current runtime. They are historical research/provenance material and may contain non-commercial dependencies. Keep them quarantined from the release baseline until explicit approval decides whether to preserve, archive elsewhere, or remove after evidence hashes/manifests are secured. A directory name such as `africatts` inside a clean source snapshot is not by itself proof that the current code imports the non-commercial package; use the verified source identity and dependency checks for that decision.

## Recommended approval sequence

1. Approve regenerable caches first only after a final process/environment check (`uv`, pip, `.nv`, unreferenced HF cache entries).
2. Choose canonical HF cache locations and record model revision/content IDs; then remove exact duplicate copies, one model family at a time.
3. Freeze and manifest the active UPB runtime/checkpoint trees before any worker-runtime retention change; do not remove the DGX1 peer mirror while `runtime_collector.py` is active.
4. Review historical `frankenstein-lab` and `mynah-s2s-ml-m4` by experiment/evidence lineage, not by mtime. Keep unique checkpoints, datasets, evaluator calibrations and source snapshots.
5. Handle Africa G2P/Africa-TTS material as a separate non-commercial historical decision, never as part of the commercial release cleanup.

## Commands and evidence

Read-only commands used included:

```bash
ssh dgx2 'df -hT /; du -x -h --max-depth=1 /home/gabriele | sort -h'
ssh dgx  'df -hT /; du -x -h --max-depth=1 /home/gabriele | sort -h'
ssh dgx2 'du -x -h --max-depth=2 <selected-root> | sort -h'
ssh dgx2 'find <selected-root> -xdev -type f -size +500M -printf ...'
ssh dgx2 'ps ...; nvidia-smi ...; pgrep -af ...'
ssh dgx2 'python3 -c/read-only JSON queue status inspection'
ssh dgx2 'cmp -s <candidate-a> <candidate-b>'
ssh dgx2/dgx 'sha256sum <representative-runtime-checkpoint>'
```

The exact duplicate probes and runtime hashes are recorded above. No `rm`, `mv`, queue write, Git write, process termination or public push was executed.
