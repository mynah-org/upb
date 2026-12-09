# Kabyle encoder realignment on the Kabyle-adapted backbone (night 2026-12-04, worker A main lane)

Status at hand-off (host time ≈03:40): six jobs queued on worker A's main lane (`persistent_dgx1.json`). KR1 was checked
running: preflight OK, generation at about 25 items per 72 s, GPU at 86 % while shared with lane 2. **No results are in yet.**
Evidence will come from calibrated probes and the recogniser only. Nothing has been listened to.

## 1. Copies host-to-host (worker B → worker A, new dirs, `rsync --ignore-existing`, no `--delete`, nothing on the Mac)
Script and log: `~/fable-upb-staging/regression/kab_realign/copy_from_b.sh`, `copy.log`.
- Delta: `checkpoints/kab1b_deltas/lora/delta_004000.safetensors` (+ json, progress, results, provenance; source run in
  `SOURCE_RUN.txt` = worker B `K1-kab1b-lora-20261204T002450Z`). sha256 `04f0a68d…`.
- Plan and manifests: `run/kab1b/` (without dry_lora / superseded_v1). Also `run/kab1/`, because `kab_train.jsonl` and
  `kab_eval.jsonl` in kab1b are symlinks into kab1.
- Probes and scorer: `regression/kab_acq/` (probe_L12_neutral, calibration summaries, kab_probe*.py, stit; the old probe_L12
  and alt_plans were not copied). Worker B's K1-eval-1 probe and gate JSONs are in `regression/kab_realign/from_b/`.
- Audio: only the 14,001 referenced files (prompt and target), 4.2 GB, at the same absolute paths. The new dirs are
  `data/kab_raw/wav` and `data/mls23split`. A few frankenstein-lab files already existed and
  were kept.
- Checked: every `audio` / `prompt_audio` path in `run/kab1b/{train,eval,kab_train,kab_eval}.jsonl` and in
  `data/eval_clean/clean/test.jsonl` resolves on A (0 missing, 0 tiny). Three sampled files have identical md5 on both hosts.

## 2. Merged research backbone `checkpoints/kab1b_merged/hf_v3_kab_lora4000`
Built by `regression/kab_realign/mk_kab_merged.py`, as the Tamil `mk_realign.py` was built. Mixed23 was only read, and its hash
was asserted before and recorded.
- Mixed23 sha256 `08d0698a…840d7e`, which is also the base hash written in the delta's metadata. Delta `04f0a68d…`. Merged
  model `b7244523…af9da7`. 97 tensors changed; 1,364 table rows changed.
- Forward equivalence on CPU (serving generation, seed 11, 12 frames): 3 Kabyle evaluation rows and 1 replay row, merged model
  vs Mixed23 + delta applied in memory. The maximum absolute difference is **0.0** on every row, with the same length. The
  merged model differs from Mixed23 (Kabyle rows 0.5–0.9; the Amharic row 0.003). Status PASS, recorded in `MERGED_FROM.json`.

## 3. Feature inventory: what the released encoder receives (CPU, `regression/kab_realign/feat_inventory.{py,json}`)
- **The encoder path is not lossy.** `neon_cpe.phonetics` keeps ˤ as the `pharyngealized` flag. The only lossy step is the
  scoring segmenter (`upb_iface.ipa.phone_string` / `edits.base_phone`, ðˤ→ð), and the Kabyle probe scorer avoids it by using
  `stit.ctc_tail.expected_phones`. **No targeted Kabyle pair has identical 69-D vectors.**
- **But the columns that tell the pairs apart were never active in UPB-23 training.** The training inventory is the bundle's
  `atomic_vocab`: no ˤ, ħ or ʕ. As a result:
  - ðˤ|ð, sˤ|s, zˤ|z, tˤ|t, rˤ|r differ only in `pharyngealized`.
  - ħ|h differs in `place_pharyngeal` vs `place_glottal`; ħ|χ in `place_pharyngeal` vs `place_uvular`.
  - ʕ|ħ differs in `voiced` (trained).
  - q|k, χ|x, ʁ|ɣ differ in uvular vs velar (trained; q, χ, ʁ are in the 23-language inventory).
- The trainer uses AdamW with weight_decay 0, so a never-active input column stays at its random init. First-layer column
  norms: `pharyngealized` 0.998 and `place_pharyngeal` 1.001, against an expected init norm of 0.99. Trained columns are
  1.07–1.7.
- Encoder output distance at the consonant (relative, null language):
  - Emphatic vs plain: .18–.23, below every trained contrast (s|z .39, t|d .37, k|ɡ .45).
  - ħ|h .54, ʕ|ħ .42, q|k .94.
- Reading: the emphatics and ħ/ʕ are **not structurally unreachable**. In the released encoder, though, they map through an
  untrained random direction, so it can only reach them by chance. Realignment with Kabyle rows sends gradient into exactly
  these columns, so the realignment can in principle separate all of them. The replay-only control never activates these
  columns, so for these phones it is a clean test of whether exposure to the new phones is needed.
- Minimal feature change, described only (the feature set was not changed tonight): let ˤ also switch on a trained
  co-articulation feature. Options are `velarized` (trained through ɫ), or, with a new version flag, a shared
  "back secondary articulation" column. ħ/ʕ would also set `place_uvular` as a near neighbour. A released encoder could then
  compose emphatics zero-shot.
- Side defect found: `ç` is `unknown_symbol` under feature_version 1, because NFD splits ç into c + cedilla. It occurs 2,665
  times in the Kabyle training rows. feature_version 2 fixes it, but the released encoder is v1, so the realignment keeps v1
  as the Tamil recipe did.

## 4. Realignment data `data/kab_realign/` (`mk_kab_realign_data.py`, `build_audit.json`)
- Train: 2,296 Kabyle rows plus 2,300 replay rows.
  - The Kabyle rows are a deterministic hash sample of the 6,194 rows fed to the adapter, from 139 speakers, each prompted by
    an independent same-speaker recording.
  - The replay rows are the 1,407 corrected kab1b replay rows plus 893 clean continuation rows from `data/mls23clean/train`.
  - The sample keeps the Tamil B5b balance of about 50/50 (2.2 k + 2.3 k).
- Replay-only control: the same 2,300 replay rows.
- Dev: 60 Kabyle evaluation rows (held-out speakers, 2 per speaker) plus 464 `mls23clean/dev` rows. The trainer only reports
  dev loss and saves the final step.
- Asserted: speakers disjoint between train and dev; no prompt equal to its target; no KR4 readout row in train.
- Two earlier builds were moved aside, not deleted: `data/kab_realign_superseded_v0` and `_v1` had too few Kabyle dev rows.
- Preflight subsets: `data/kab_realign_preflight/`.

## 5. Queued jobs (main lane; every job has an in-job preflight with timeout that writes `{"status":"PREFLIGHT_FAILED"}` and exits 0)
Scripts: `jobs/kr_{access,realign,preserve,summary}.sh` and `regression/kab_realign/*.py`, all new. `RUNS` is pinned to
`worker-runtime/dgx1/runs` in each job script. Entries: `regression/kab_realign/queue_entries.json`. Each job accepts any
status of its dependency.

| id | depends | what | est. GPU |
|---|---|---|---|
| KR1-kab-upb23-on-adapted | — | table + released UPB-23 × {Mixed23, adapted}; 300 Kabyle items (100 seen / 100 novel / 100 twin), seed 11; detached probe scoring → `night/KR1_probes.*` | ~30 min (measured rate with lane 2 sharing the GPU) |
| KR2-kab-realign800 | KR1 | `train_cpe_distill --init-from UPB-23-seed1`, teacher = merged Kabyle backbone, 800 steps, lr 3e-4, same recipe as B5b | ~15–20 min |
| KR3-kab-realign-replayonly800 | KR2 | the same with replay rows only | ~15–20 min |
| KR4-kab-realign-eval | KR3 | both realigned encoders × {Mixed23, adapted}, same items / seed; detached chain: probes → after KR1 probes, `kab_access_an.py` → `night/KR4_kab_realign.{txt,json}` | ~30 min |
| KR5-kab-realign-preserve23 | KR4 | clean conditioning `data/eval_clean/clean`; all calibrated rows (cs de en es fr it) + 12 per other language; pairings Mixed23+table, Mixed23+UPB-23, Mixed23+realigned, adapted+realigned, adapted+table; PER, first-phone, empty, cap, voice_cos → `night/KR5_preserve.{txt,json}` | ~50–60 min |
| KR9-kab-realign-summary | KR5 | CPU only; waits up to 150 min for KR4's chain → `night/KR_summary.{txt,json}` | 0 |

Total about 2.3–2.7 GPU-h, within the 3.5 h budget. Every results.json records job_start / job_end / gpu_wall_s, and the
trainer's elapsed_s for KR2 / KR3. The summary adds them up.

**Fixed rules (written before any result):**
- **Access** (`kab_access_an.py`): for each pair, use the first validated calibration cell among * / medial / final /
  initial; cells with fewer than 20 tokens are INCONCLUSIVE. gain = (adapted + realigned) − (adapted + UPB-23), on the hit
  rate of the marked member.
  - ACCESS_RESTORED: gain > +.30 for ħ|h and for at least one of ʕ|ħ, ʕ|ʁ, q|k, ðˤ|ð, sˤ|s, zˤ|z, and the replay-only
    control does not meet the same criterion.
  - PARTIAL: some validated contrast gains more than +.30.
  - NOT_RESTORED: none does.
  - INCONCLUSIVE: ħ|h is not measurable.
  - False alarms (plain member judged marked) and the novel-word subset are reported next to the verdict.
  - tˤ|t has no validated cell, so it is always INCONCLUSIVE.
- **Preservation**: pooled calibrated paired PER of adapted + realigned vs Mixed23 + UPB-23.
  - Upper 95 % bound ≤ +.03 → PRESERVED.
  - Lower bound > 0 and mean > +.03 → DEGRADED.
  - Otherwise INCONCLUSIVE.
  - The same rule is reported as secondary for Mixed23 + realigned vs released (the Tamil-free check that the encoder still
    matches on Mixed23) and for adapted + table vs Mixed23 + table.

**CPU smokes of exactly these scripts** (`regression/kab_realign/smoke/`):
- KR1, KR2 (2 trainer steps), KR4 (with the smoke encoder) and KR5: each passed its preflight and produced results.json.
- The detached probe scoring and the KR4 access readout completed (KAB_PROBE_SCORE_DONE, KR4_CHAIN_DONE).
- KR9 wrote a summary.
- One rule fix from the smoke: with every cell unmeasurable, the access readout now returns INCONCLUSIVE instead of
  NOT_RESTORED.

## 6. NOT VERIFIED / caveats
- The GPU path beyond KR1's preflight: KR2–KR5 were smoked on CPU only, and each has its own GPU preflight.
- Run times are estimates. The GPU is shared with lane 2 (E3 / E4 chain).
- KR9 holds the main lane while it waits (CPU only, at most 150 min).
- Only one seed per encoder.
- Probes only for Kabyle (recogniser PER is invalid there), and recogniser only for the 23 languages; no listening.
- Kabyle realignment rows are a 2,296-row sample, not all 6,194.
- The ç defect (feature v1) also affects the realignment.
- Morning: read `regression/night/KR_summary.txt`, then `KR4_kab_realign.txt` and `KR5_preserve.txt`; check KR1 / KR4 for
  "SKIPPED".
