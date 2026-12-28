# Fresh upstream audit — Kyutai Pocket-TTS vs UPB EOS implementation

**Date:** 2026-12-29 (Mac-only: web primary sources + this checkout; no SSH, no GPU).
**Ownership:** this file and `divergences.json` in `reviews/20261229_night/upstream/` only.
No code changed, no commits.

**Revisions pinned in this audit**

- UPB checkout HEAD `499618b40699b5ad1ed2314e0c43c95588a4d3f1` ("Recover EOS round…").
  Local SHA-256: `upbn/train.py 08e8bc07…`, `upbn/acquire3.py 9dc709db…`,
  `upbn/objective3.py 2750ad38…`, `scripts/eval_upb_native.py d84d9ea3…`,
  `inference/upb_tts.py 52715225…`, `runtime/cpe/bin/train_cpe_distill.py 0766ec88…`
  (full hashes in Appendix A).
- UPB-vendored Pocket-TTS (column 1): worker tree
  `~/upb-remote-evacuation-20261129/upb-pocket-tts` at git
  `9c26eb08dcdc4b2bcec88036f0e97f55db676610`, `pyproject.toml` version 4.0.1,
  reached via `UPB_POCKET_ROOT` (`config/standalone.env.example:7`,
  `standalone/env.sh`). **UNVERIFIED-locally:** this Mac has no `pocket_tts`
  package (`ModuleNotFoundError`); column-1 facts below are (a) re-fetched raw
  files at that commit from GitHub in this pass where stated, or (b) inherited
  from the 2026-12-17 worker audit / `docs/history/NEXT_LOG.md` and labelled.
  Exact worker re-check commands are in §8.
- Upstream current (column 2): `main` fetched 2026-12-28/29, latest release
  **v4.0.2** (`5d508edee5daec438dbbed2c5714b55aaa49f751`, 28 Dec) — one release
  past the 2026-12-17 audit's v4.0.1 horizon. Line numbers for upstream are
  `main` raw-file lines as fetched in this pass unless a commit is named.

**Evidence classes.** `MEASURED` = read in primary source/code in this pass or
recorded measured receipt in this repo. `HYPOTHESIS` = mechanism inference.
`UNVERIFIED` = not read this pass; named check owed. Upstream PR-body numbers
are reported as stated, never recomputed (`MEASURED (upstream-reported)`).

## 0. Head findings

1. **All eight requested numbers exist and are merged PRs, not issues**
   (#244/#309/#311/#319/#334/#353/#394/#397) — `MEASURED` this pass (§2).
   The prior audit's timeline, titles and mechanisms survive re-verification
   with seven corrections (§1.2), the largest being: `#311`'s
   `final_punct_dropout` removes **only a final period**, never `?!`
   (prior matrix row was wrong); and `#394/#397` are not "unit-test only" —
   with issue #393 and retrain PR #398 they carry the 18/36 → 35/36
   number-reading result.
2. **The single largest UPB-vs-upstream EOS divergence is not in the EOS
   loss at all.** UPB-native training targets are whole files
   (`runtime/cpe/bin/train_cpe_distill.py:170-176`); upstream targets end at
   last-spoken-word end + 0.2 s (`training/dataloader/loader.py:109,190-198`,
   `TRAIL_SEC`). UPB's own Dec-18 prevention arm (energy-trimmed pools,
   SEQTRIM) then cured PV caps 5 → 0 on three seeds at step 2 with DE
   retention intact (`docs/SUPERVISED_TRACK.md:2329-2336`, `FINDINGS.md:492`)
   — `MEASURED`. But the Dec-22 training-fix form (speech-bounds-trimmed
   replay only, donor verbatim) is **INCONCLUSIVE** on its locked rule
   (`reviews/20261228_eos/EOS_EVIDENCE_MAP.md` row 11). Target-end truth is
   therefore a **measured contributor at prevention dose, not a closed
   sole cause** — the Dec-17 flag stands, narrowed (§6).
3. **UPB serving decides EOS on a CFG-extrapolated state that training never
   supervises, at threshold −1.0 with the firing frame excluded; upstream
   public serving decides on the single conditioned pass at threshold −4.0
   and keeps 1–3 frames after EOS.** Upstream's *trainer* `generate()` does
   use the CFG-combined logit like UPB (threshold −1.0, countdown 1) —
   `MEASURED` in `training/modules/model.py:294-310` — so UPB serving matches
   upstream *evaluation* code, not upstream *product* code. Either way the
   guided EOS logit is off-manifold for the head: UPB's own cfg=1-vs-cfg=2
   decomposition (54/100 caps vs 1; guided crossing +0.91 where cond-only
   sits at −6.14) localises caps to backbone-state distribution, not the
   stop rule (`STATE.md` 2026-12-15 CFG entry). Plausibility for the
   19.8% excess-silence / 2.26% caps8 pair: **high as modulator, already
   partly measured** (§4, D3).
4. **Two upstream guards UPB lacks cannot explain UPB's current failures.**
   The 6-frame minimum (#319, public path only — absent from upstream's own
   trainer `generate()`) only delays stopping; UPB has ~0 premature
   headroom (suppression oracles recover 0/18 PT, 0/30 AR content;
   `EOS_EVIDENCE_MAP.md` row 16 — `MEASURED`). Adopting it would move the
   19.8% late tail the wrong way. `end_on_pause` (#334) remains genuinely
   absent in every UPB serving path and is the cheapest untested serving
   divergence (§4, D5).
5. **Other fine-tuners do report exactly this failure family, and what
   resolved it upstream is data-end truth plus checkpoint selection — never
   threshold moves.** Kyutai's own #347/#353 (end-repeats from HiFi-TTS-2
   distillation ends; fixed by re-aligned Dora student), #393/#394/#398
   (final numbers cut from targets; fixed in loader + retrain), and the
   independent Farsi fine-tune (25/300 runaways → 7–8/300 shipped, best
   checkpoint 0/300; §5). Threshold lowering was tested to −10 in #347 and
   failed while cutting 32/180 healthy sentences — the strongest external
   corroboration of UPB's own §60 bias-shift falsification.

## 1. Prior-audit recovery (Step 1)

### 1.1 What exists

The substantive prior audit is `reviews/20261217_upstream/REPORT.md`
("Upstream audit — Kyutai Pocket-TTS EOS/termination fixes mapped onto UPB
by hash", 2026-12-17, 508 lines), preserved in this checkout at
`reviews/20261221_trackc_review/export/reviews/20261217_upstream/REPORT.md`.
It already established: the #244→#394→#397→#353 target-end lineage, the
worker foundation tree identity (`9c26eb08…`, v4.0.1, per-file SHA-256 on
both DGXs), Mixed-era vendored-trainer doses from `run_args.yaml`
(`prompt_trim_max_sec 0.5`, `final_punct_dropout 0.3`, `num_bucket_batches 2`,
`eos_loss_weight 0.1`), the E4 +1-slot hook, and UPB-native absences
(whole-file targets, no bucketing, no min-frames, raw 5 s prompts).
`docs/history/NEXT_LOG.md:920-960` independently records a verified
upstream-vs-serving comparison at clone `9c26eb0` (end_on_pause absent
ours, prompt length 30 s vs 5 s, threshold −4.0/min-6/frames-after-EOS vs
−1.0/countdown/no-minimum, no-CFG upstream path vs guidance-2 ours, loader
byte-identical in Mixed training, and the `xpath.py` refutation that prompt
echo is a serving omission — it is a fine-tuned-weights property).
`docs/SUPERVISED_TRACK.md:2090-2110` (§44 TRIM preregistration) and
`STATE.md:1089` are the only other places citing the issue numbers; both
derive from the Dec-17 audit. **This pass extends that audit; §2–§4 below
replace its per-item sections where they conflict. Nothing here repeats
its §6 historical comparisons except where Dec-18/22 evidence changed
the verdict (§6).**

### 1.2 Corrections to prior claims (evidence in §2)

| # | Prior claim (2026-12-17) | Correction | Severity |
|---|---|---|---|
| C1 | #311 `final_punct_dropout` strips `[.!?;:, …]` (§2, matrix) | Only a **final period** is dropped: `re.sub(r"\.\s*$", "", text)`; code comment: "`?` and `!` change how the sentence is said" (`loader.py:121-127` on main; same regex in #311 patch). | Wrong mechanism scope |
| C2 | #394/#397 evidence = "unit test only" (matrix) | Issue #393 (numbers dropped) + retrain #398 (`english_2026-10`): number test set **18/36 → 35/36** (maintainer, #393). Manifest rates: Dora 1.15% rows (#394 body), French 1.5%, YODAS 8% (#397 body). | Understated evidence |
| C3 | #347 things that "did not fix it": threshold, EMA, LR cooldown, extra stop loss | Thread supports **eos_threshold and LR cooldown only** (manu-lm, 2026-10-11). EMA/stop-loss are not named there; treat as UNVERIFIED, removed. | Unsupported addition |
| C4 | #353 repeats "22/90 → 0/90" as the headline | Two protocols: reporter's 90-run protocol (22/90→0/90 punctuated, 26/90→5/90 bare) **and** stress set worst-checkpoint (22/26/74 → 2/7/1 per 540/450/120 clips, #353 body). Later commenter still reports repeats on `english_2026-09_2` (5/10, trailing comma) — large reduction, not elimination. | Conflation |
| C5 | #318 "refuses manifests without alignments instead of falling back" | Refusal fires only when `words` is **absent** (`_choose_cut` raises `UnalignedEntry`, `loader.py:150-155`). Aligned-but-too-short rows still take the random-window fallback (`_sample`, `loader.py:211-224`, retained on main). | Overbroad |
| C6 | #319 motivation without threshold context | Public default threshold is **−4.0** and the leading-pause logit "sits around −3" (#319 body; `default_parameters.py`, fetched at `9c26eb0`). UPB serves at −1.0, three units stricter — the guard's population in UPB cannot be read off upstream's French-24L number. | Missing calibration |
| C7 | Timeline ends at v4.0.1; #334 pause "0.2 s in patch 1, 80 ms in patch 3" | v4.0.2 (28 Dec) adds #401 (teacher-forced chunk continuation; forced-frame EOS discarded), #402 (teacher-cache distillation), #409 (decimal-safe chunking). #332/#333/#335 chunk fade-ins sit between #334 patches and v4.0.0. | Stale horizon |

Prior claims re-verified **correct** this pass: #244 trail-trim design and
missing +1 in the audio collate (still true on main: `encode_batch` pads to
batch-max `T`, no +1 — §3); #309 efficiency-only with identical losses;
#319 public-path-only scope (trainer `generate()` on main still has no
step term, `model.py:294`); #334 mechanics (20 ms frames, 35 dB floor,
20 ms fade, final 80 ms); worker tree hashes (inherited, §8 re-check owed);
UPB-native file facts at the then-HEAD (re-read at `499618b4` in §3).

## 2. Primary-source verification (Step 2)

All eight numbers resolve on `github.com/kyutai-labs/pocket-tts` as **merged
pull requests**. Titles/states/SHAs/dates below were read from the PR pages
and `.patch` files fetched 2026-12-28/29 (`MEASURED`). "Touches EOS?" judges
the merged diff, not the title.

| # | Exact title · state · dates · key SHAs | What changed (files / functions) | Touches EOS / stop / duration / silence / padding / prompt? |
|---|---|---|---|
| **#244** | "Add the training code" · **merged** 25 Aug 2026 · PR commit `3ee8b94c89de455f51084a9f4502ca9fc468e32f`, merge `0140f9ce419bfe2b2beb524c3117158a45a28794`; in v3.0.0 (`27f828ddaa39ae3d5a844f03663ee908040d8b43`) · [PR](https://github.com/kyutai-labs/pocket-tts/pull/244) | 52 files: all of `training/` (then `training/dataloader.py`, `training/modules/model.py`, align/prepare scripts, LSD loop + self-distillation, LibriSpeech eval) + inference refactors. Merged-code mechanisms (read at v3.0.0 lineage, still on main §3): word-boundary self-split prompts, last-word + `TRAIL_SEC=0.2` target trim, EOS loss on shifted mask **without** +1 slot in audio collate. | **Yes — foundational.** Defines target-end truth, prompt construction, EOS target for everything after. Patch itself is the trainer debut; EOS-relevant lines are in the added loader/model. |
| **#309** | "Length-bucketed batches by default" · **merged** 14 Sep 2026 · 10 commits, head series incl. `e7f46400ac1f7dec0ad8fdd8e81a18456107e5a2`, `9191046e5aa74359aea8c93dc70c190d4d6b891e`; in v3.2.0 (`30df3cc307ad58336e83900ad34ad487bfed24b6`, 23 Sep) · [PR](https://github.com/kyutai-labs/pocket-tts/pull/309) | `training/dataloader/loader.py` (`_batches`, collation factored to `_collate`), `training/args.py` (`bucket_batches` default 20 in patch; **5 on current main** `args.py` `num_bucket_batches`), `subproc.py`, `train.py` (peak-memory log), README. Pool N batches → sort by row length (prompt + tokens + target frames) → batch neighbours → shuffle batch order. | **Padding only.** Body: padding ~40% → ~1%, 5.05 → 6.2 steps/s (1×H100, batch 64), "loss curves identical at every logged step". No quality/EOS claim. Side effect: longest-row EOS-positive rate per batch changes (see D7). |
| **#311** | "english_2026-09: robustness fine-tune (mid-word prompt cuts, unpunctuated text) as the default English model" · **merged** 17 Sep 2026 · 7 commits incl. `109ac2e18833c954b93d70c2c2d6416b61a90de7` (augmentations), `2d5db3237b922f44c5612bec83a5aa0d08d9c665` (defaults on); in v3.2.0 · [PR](https://github.com/kyutai-labs/pocket-tts/pull/311) | `training/args.py` (`prompt_trim_max_sec`, `final_punct_dropout`, `freeze_head`), `training/dataloader/loader.py` (`_cap_prompt` tail-drop ≥1 s kept; `_tokens` final-period dropout), `subproc.py`, `eval/librispeech.py` (`--strip-final-punct`), configs `robustness_finetune.yaml` / `robustness_redistill.yaml`, new default weights `english_2026-09` (+`_24l` teacher). Patch defaults 0.0 → released-recipe values **trim 0.5 s / dropout 0.3, on by default in current `args.py`**. | **Prompt + text conditioning.** Teacher cut-prompt WER 1.25%→0.99%, unpunctuated 1.19%→1.00%, intact 1.03%→0.97% (upstream-reported); student midcut 1.17%→0.89%, human pref. 207–193 tie. No direct EOS-threshold change; `freeze_head` freezes the sampler (flow) head, per args comment — EOS head handling under distillation is via frozen-heads distillation path (§3). |
| **#319** | "Ignore EOS on the first 6 generated frames" · **merged** 23 Sep 2026 · `34f0fd953d8756817bb72aed12ae91de6f2f0b84` + `7a399343cf7ed7f701f136fc76bdcce046167077`, merge `d51cfd84fb1d36f1480bcfa5dad98da6153dfb56`; in v3.2.0 · [PR](https://github.com/kyutai-labs/pocket-tts/pull/319) | One file: `pocket_tts/models/tts_model.py` — `_MIN_FRAMES_BEFORE_EOS = 6`; `eos_step` may be set only when `generation_step >= 6` in `_autoregressive_generation`. **Public `TTSModel` path only** (verified absent from trainer `generate()` on main, `model.py:294`). | **Yes — stop timing (premature side only).** Single-word exact-match (40 words × 2 seeds × 8 voices, whisper-large-v3): english 90.8%→92.3%, french_24l 33.8%→46.2% (commit message); sentence WER unchanged. 10 frames hurts (85.5%). Default threshold −4.0, pause logit ≈ −3 (body). No unit test. |
| **#334** | "End voice prompts on a short pause" · **merged** 27 Sep 2026 · `432f2e97…` (0.2 s pause) → `7ebe25ce…` (80 ms), merge `bdac1569117085c8f6eb6952c9144bff13ba1dd2`; in v4.0.0 (`9a1b48922deb44cd4a805fde279eb33b71c1a473`, 20 Oct) · [PR](https://github.com/kyutai-labs/pocket-tts/pull/334) | `pocket_tts/data/audio_utils.py` `end_on_pause` (20 ms frames >35 dB below loudest cut, 20 ms fade-out, pause appended — **80 ms final**); applied in `TTSModel.get_state_for_audio_prompt` before Mimi encoding (main `tts_model.py:1151`); predefined voice states re-pinned for 18 models / 27 voices each. New `tests/test_end_on_pause.py`. | **Prompt handling → onset.** Motivation: training prompts end in inter-word pauses; speech-stopped prompts cause continuation bursts / wrong first word. Evals (320 gens): bursts 17/400→0/400 (english_2026-04), WER 2.05%→1.66%; english_2026-09 bursts already 0, WER 1.89%→1.77% (upstream-reported). Decoding/EOS rule untouched. |
| **#353** | "Add english_2026-09_2 (re-aligned Dora data) and make it the default" · **merged** 11 Oct 2026 · `d311c2942f6a665b53d4e9bf16eb3bb815198dd7`, merge `b94db177bc0f77517d9b124843e25605d6f9aed8`; in v4.0.0 · [PR](https://github.com/kyutai-labs/pocket-tts/pull/353) | **Weights/configs only** (9 files: docs, `pocket_tts/config/english.yaml`, new `english_2026-09_2.yaml`, `main.py`, `tts_model.py` pin, utils). Same recipe as #311 student, distilled on **re-aligned Dora** instead of HiFi-TTS-2; released weights are **EMA**. Hub `kyutai/pocket-tts@7f364c05…`. No loader/code change in diff. | **Indirect — training-data ends.** Fixes #347 end-repeats (cause stated: HiFi-TTS-2 student "only weakly learns when to stop at the end of the text"; Dora students clean at every checkpoint). Numbers in §1.2 C4. Alignment procedure itself not in repo — **UNVERIFIED beyond PR text**. |
| **#394** | "Training loader: keep the file end when the last word is unaligned" · **merged** 21 Oct 2026 · `610fecd68244b382c76f1f9d51580ca222d09a8d`, merge `edbd17c8d9e55865849212a6fa604dbb27dc88f7`; in v4.0.1 (`a922b912dfa366975294afb568d815b305acde5d`) · [PR](https://github.com/kyutai-labs/pocket-tts/pull/394) | `training/dataloader/loader.py` `DataLoader._last_word_end`: last word `end=None` ⇒ return `None` (keep file end) instead of trimming at previous word. `training/tests/test_dataloader.py` `test_unaligned_last_word_keeps_the_end_of_the_file`. | **Yes — target-end truth (premature side).** Unaligned-final-number rows: 1.15% of realigned Dora manifest, 94% number-final (body). With #397 + retrain #398 (`english_2026-10`): number set 18/36→35/36 (#393). |
| **#397** | "Training loader: skip punctuation-only trailing words when trimming" · **merged** 21 Oct 2026 · `a3a6d84c761c6fda22a70915118e9c5254a8545a`, merge `3396b66bf364f525df6a4641f66fe601ff5a265a`; in v4.0.1 · [PR](https://github.com/kyutai-labs/pocket-tts/pull/397) | Same function: spoken words = any alphanumeric; trailing punct-only words skipped so #394 does not disable trimming. Tests extended. | **Yes — terminal silence (late side).** Affected: 1.5% French manifest, 8% YODAS rows kept trailing silence under #394 alone (body). |

**Related items verified this pass (context, not requested vintages):**
#296 terminal-punctuation enforcement (`text_chunking.py
_ensure_terminal_punctuation`, in v3.2.0) — serving text prep;
#318 `UnalignedEntry` refusal (with C5 nuance above);
#344 YODAS/full-prompt retrains (weights; merged diff config pins only);
#351 limit tests (detectors for repeats/bursts/pacing);
#398 `english_2026-10` retrain with #394 fix (in v4.0.1);
#401 teacher-forced chunk continuation (v4.0.2, §3 row 12);
#402 teacher-cache distillation (v4.0.2). Issues: **#347** end-repeats
(open; fix #353, residual reports remain), **#393** dropped numbers
(closed by #394/#397/#398), **#323** pacing/questions (answered by #353).
No requested number is missing, renumbered, or an issue: all eight are the
PRs the prior audit described.

## 3. Five-column implementation comparison (Step 3)

Columns: **(1)** vendored Pocket-TTS at `9c26eb08…` (worker tree; † = inherited
from Dec-17 worker audit / NEXT_LOG, not re-fetched this pass; ‡ = re-fetched
raw at that commit this pass). **(2)** upstream `main` post-v4.0.2, fetched
this pass. **(3)** historical Mixed (Mixed21 B2/R2@13000, Mixed23; vendored
Kyutai trainer + phoneme wrapper, worker trees). **(4)** UPB training at
`499618b4` (`upbn/train.py`, `upbn/acquire3.py`, `upbn/objective3.py`,
`runtime/cpe/bin/train_cpe_distill.py`). **(5)** UPB inference
(`scripts/eval_upb_native.py` pinned-evaluator lineage, `inference/upb_tts.py`,
`runtime/cpe/neon_cpe/serving_bridge.py`).

| Row | (1) Vendored 9c26eb08 | (2) Upstream main (v4.0.2+) | (3) Mixed historical | (4) UPB training | (5) UPB inference |
|---|---|---|---|---|---|
| 1. EOS target construction | `~mask` first-invalid = positive, shifted-mask mean (`model.py`) † (main ‡) | Identical formula `model.py:124-131` | Same vendored trainer; + E4 hook adds slot (row 2) † | Byte-equivalent formula `train.py:248-253`, `objective3.py:96-101` | n/a (decision only, row 10) |
| 2. Frame indexing / terminal slot | Audio collate pads to batch-max T, **no +1**; longest row gets no EOS positive (`encode.py` main ‡, vendored †) | Unchanged (audio path); teacher-cache path pads longest+1 † | **E4 `eos_pad1` default-on 2026-11-26** adds +1 frame, training batches only † | **Unconditional +1**: `t_max = max+1` (`train.py:183`); every row always has its positive | n/a |
| 3. Padding / masking | Right-pad latents; voice frames counted (`num_voice_prompt_frames`) ‡ | Same; latent path masks by `num_audio_frames` (`encode.py`) ‡ | Same trainer masking † | Zero-pad latents/voice/text; `seg_mask`, `voice_frames` lengths (`train.py:187-201`) | Prefix left-pad via state `pad` for CFG rows (eval `:350-359`) |
| 4. Terminal silence in targets | Trimmed: last-word end + 0.2 s (`loader.py:109,197-198`) ‡ | Same rule, both audio + latent paths (`:239-246`) ‡ | Same vendored loader (byte-identical claim, NEXT_LOG) † | **Whole file** (env trim refused for receipt recipe, `train.py:344-346`); TRIM manifests only when pool pre-built (§6) | n/a |
| 5. Trimming / segmentation | Self-split at word boundary, ≥1 s each side (`_choose_cut:145-180`) ‡; rows >30 s cropped | Same; `UnalignedEntry` if no words; short-row fallback retained ‡ | Same loader; phoneme wrapper gates rows stricter † | Independent-mate prompts; rows >`max_s` **dropped**, not cropped (`train_cpe_distill.py:166-168`) | Panels ≤14 s eval-side; generation cap row 10 |
| 6. Loss weighting / reduction | `flow + eos_loss_weight·eos`, mean over shifted mask; default weight 0.1 (`args.py:177`) ‡ | Same defaults; text/voice dropout 0.2/0.2 (`args.py:178-179`) ‡ | `eos_loss_weight 0.1` in run_args † | Identical: `eos_weight 0.1` (`train.py:84`, `acquire3.py:148`); flow mean over valid frames; FBM 4 (train) / 1 (acquire) | n/a |
| 7. Teacher forcing vs free-running | Fully teacher-forced; distillation regresses on teacher z (guided if `distill_cfg_coef>0`, heads frozen) ‡ | Same + #402 cache; RL/GRPO rollout path exists (heads frozen per search §5) ‡ | Teacher-forced vendored trainer † | Teacher-forced `native_loss3`; `history_noise` option default 0 (`acquire3.py` parse) — the only on-manifold mitigation, normally off | Free-running autoregressive, own latents fed back |
| 8. Voice prompt construction / truncation | Train: utterance-start to word cut, cap 5 s default ‡. Serve: whole prompt (30 s trunc optional) + `end_on_pause` † | Same; `end_on_pause` 80 ms at `tts_model.py:1151` ‡ | Train as (1). Serve (Nov evals): `fleurs_eval` pause-ending **opt-in, default off** † | First `prompt_s`=5.0 s of independent mate, cut at exact sample (`train_cpe_distill.py:173`); no pause-ending, no random trim | First 5.0 s raw encode (`upb_tts.py:85-93`; bridge latents same contract); **no `end_on_pause`** |
| 9. Minimum generation length | Public: **≥6 frames before EOS counts** (#319) †. Trainer `generate()`: none ‡ | Same split (§2 #319) ‡ | None on serving path (trainer `generate()`) † | n/a (training) | **None**: EOS checked from frame 0 (eval `:377`, `upb_tts.py:172`) |
| 10. EOS countdown / stop semantics | Public: threshold −4.0 default, then `frames_after_eos` 1–3 **kept** (`tts_model.py:998-1005`) †. Trainer: thr −1.0, countdown 1, firing frame **excluded** (`model.py:294-310`) ‡ | Same split on main ‡ | Trainer semantics (thr −1, countdown 1) via `model.generate()` † | n/a | Thr **−1.0**, countdown **1**, firing frame excluded, `max_frames` **240** (eval `:77-79`, `upb_tts.py:29`) |
| 11. CFG cond/uncond EOS handling | Public: **no CFG** — single conditioned pass, EOS on that z †. Trainer eval: EOS on CFG-combined z ‡ | Same ‡ | Serving: EOS on CFG-combined (cfg 2) z † | Dropout passes trained separately; anchor EOS conditioned-only (`objective3.py:271-284`); vel-null anchors uncond velocity only (`acquire3.py:704-712`) | EOS on **guided** `z = z_null + cfg·(z_cond−z_null)`, cfg 2.0 default (eval `:372,375`) |
| 12. Flow sampling | LSD 1-step default; temp 0.3 config; noise clamp optional (`flow_lm.py:166-186`) ‡ | Same; drifting/pointwise/OT heads optional ‡ | LSD 1-step † | LSD loss via `model.flow.loss`; FBM noise draws (row 6) | LSD 1-step, temp 0.3, batch decode after collection (eval) / sync decode (serving) |
| 13. KV cache / streaming | StreamingTransformer stateful KV; chunked text 50 tok/chunk, each chunk fresh from voice state by default † | + #401 continuation: prev chunk latents teacher-forced, **their EOS discarded**, decoder warmup 12 frames (`tts_model.py:780-814`) ‡ | Batched trainer `generate()` (right-aligned rows) † | Full-sequence causal (no KV) `model_state=None` | Stateful KV, single-pass whole utterance; CFG = 2 right-aligned rows in one batch (eval `:348-359`); no chunk restart |
| 14. Length bucketing / batching | Pool-sort bucketing default **5** (`args.py` ‡; patch was 20) | Same ‡ | **Pool 2** active in Mixed21 runs (`run_args.yaml`) † | `random.shuffle` sequential chunks (`train.py:607-614`); per-pool draws donor/replay (`acquire3.py:720-729`) — **no bucketing** | Batch 1 item × CFG rows |
| 15. EMA / continuation / resume | EMA 0.999 (`args.py:207` ‡); released distill weights = EMA (#353); teacher/init prefer EMA shadow (`args.py:225-235`) ‡ | Same ‡ | Mixed checkpoints via vendored trainer † | EMA 0.999 with ramp `min(d,(1+s)/(10+s))` (`train.py:176-177`); parent default **EMA** (`acquire3.py:77`); exact resume restores RNG/optimizer/sampler (`train.py:420-440`) | Eval `--weights raw` default (`eval:82`); serving loads exported weights |
| 16. Replay temporal exposure | iid corpus epochs (from-scratch/distill); no donor/replay split | Same | Joint multilingual training (no sequential donor stages) † | Sequential: donor share 0.25–0.5 of batch 8–16 for 500–1000 steps vs replay pools; terminal-frame distribution set by pool mix (§6) | Evaluated per checkpoint; no exposure at serve |

Reading notes for the table. Row 1–2: with the shifted mask, position *t* is
scored iff *t*=0 or frame *t−1* is valid — i.e. last-valid plus first-invalid.
Upstream therefore trains one EOS positive per row **except the batch-longest
row**, which rotates batch to batch; UPB's unconditional +1 trains it for
every row every batch (D7). Row 4 is the load-bearing training divergence
(D1). Row 11 is the load-bearing serving divergence (D3): upstream ships two
different EOS decisions (public single-pass −4.0 vs trainer guided −1.0) and
UPB inherits the trainer one while serving product traffic with it.
Rows 9–10 quantify the tail difference: public serving appends 1–3 frames
(80–240 ms at 12.5 fps) *after* the firing frame and thresholds at −4.0;
UPB excludes the firing frame and thresholds at −1.0 — UPB's stop is
systematically earlier/shorter-tailed, yet UPB still exhibits excess
terminal silence, which already falsifies "threshold/tail-padding" as the
explanation (§4, D2).

## 4. Divergences — mechanism, evidence, causal test, plausibility

UPB failure modes to judge against (all `MEASURED` in-repo): **excess
terminal silence 19.8%** of the 96-row diagnostic pack (77.1% natural,
~0 premature/omission under stated rules; `STATE.md` 2026-12-28 EOS window,
`reviews/20261228_eos2/neon/NEON_ANSWER.md:32`); **caps8 2.26%** on D3A3000
8-seed (>2.0% gate; `STATE.md:711,741`); **~0 premature headroom**
(suppression oracles 0/18 PT + 0/30 AR recoverable content,
`EOS_EVIDENCE_MAP.md` row 16). Plausibility = expected share of those three
if the divergence were removed alone (`HYPOTHESIS` unless marked measured).

### D1 — Target-end truth (terminal silence inside training targets)
- **Sources.** Upstream `training/dataloader/loader.py:109` (`TRAIL_SEC =
  0.2`), `:130-143` (`_last_word_end`, post-#394/#397), `:190-198` (audio
  path) and `:239-246` (latent path): target ends at last spoken word
  + 0.2 s; unaligned-last-spoken-word ⇒ keep file end. UPB-native default:
  whole recording (`train_cpe_distill.py:170,175`); `UPB_TRIM_SILENCE`
  energy trim exists (`:141-159`) but `upbn/train.py:344-346` refuses it
  for the receipt-backed recipe.
- **Intentional?** UPB-native by design (no word alignments; independent-mate
  prompt contract replaces upstream self-split), so the *absence* of
  alignment-based ends is intentional; carrying whole-file trails is an
  inherited unchecked consequence (`HYPOTHESIS` on intent, `MEASURED` code).
- **Consequence.** The frame before the EOS positive is trailing silence of
  pool-dependent length; the head learns "silence of unknown duration, then
  stop". At 12.5 fps the measured tails are not subtle: replay pool trail
  median 0.18 s but p90 1.03 s, 24.7% >0.5 s, 10.0% >1 s (n=299, STIT
  `speech_bounds`, `reviews/20261222_neon_h1/H1_PREP.md:45-48` — `MEASURED`);
  donor AR median 0.13 s / p90 0.19 s (pool built trimmed at
  speech-end+0.15 s). Median sits at upstream's 0.2 s allowance; the p90 tail
  (5× allowance) is the exposure.
- **UPB evidence.** Prevention form **SUPPORTED**: SEQTRIM (energy-end
  +0.15 s pools, `experiments/r9/build_trim_manifests.py` rule:
  trim iff trail−pad > 0.10 s) PV caps 0 vs 5 untrimmed, replicated seeds
  11/23/47, DE intact (`SUPERVISED_TRACK.md:2329-2336,2361-2364`; triage:
  caps Type-A silent-tail 53/53, manifest trails >0.25 s in 69–97% rows).
  Cure form **INCONCLUSIVE**: §67 sb-trimmed replay (donor verbatim,
  pad 0.24 s) vs D3a@1000 — PV-late Δ 0.000 CI includes 0, PT-premature
  adverse point (`EOS_EVIDENCE_MAP.md` row 11). Step-3 cure halves but does
  not hold when PT donor untrimmed (caps 6 vs 12). Nov experiment-X negative
  bounds light-touch doses.
- **Smallest causal test.** Already the cleanest available: matched
  continuation, identical parent/seed/panel, pools differing **only** in
  target ends (energy-end+0.15 vs verbatim, prompt_audio untouched), read
  caps + wasted-trail + PER (SEQTRIM design). Remaining discriminator:
  upstream-strength rule (every row cut, incl. ≤0.25 s trails) vs precedent
  threshold rule — separates "tail mass" from "any trail at all".
- **Plausibility.** **HIGH for excess silence; MEDIUM-HIGH for caps8 tail;
  nil for premature** (removing it cannot create headroom). This is the
  only divergence with a measured UPB prevention effect.

### D2 — Stop threshold and tail frames (−1.0/exclude vs −4.0/keep 1–3)
- **Sources.** Public: `default_parameters.py` `DEFAULT_EOS_THRESHOLD =
  -4.0` (fetched at `9c26eb0` ‡), `text_chunking.py` guess 3 frames ≤4 words
  else 1 (+2 in `tts_model.py:801`), kept frames `_autoregressive_generation`
  (`tts_model.py:998-1010`: frames appended until `eos_step +
  frames_after_eos`). Trainer/UPB: `model.py:294-310`; eval `:377-384`;
  `upb_tts.py:171-178`.
- **Intentional?** UPB inherited trainer-eval constants deliberately
  (evaluator pinned; bridge docstring claims parity with the Mixed serving
  loop). Accidental only in that product-serving semantics were never
  re-decided after adopting trainer constants (`HYPOTHESIS`).
- **Consequence.** UPB stops ~1–3 frames earlier in the tail and needs a
  logit 3 units higher to fire at all. Both effects *reduce* silence —
  so residual 19.8% silence occurs **despite** the stricter rule.
- **UPB evidence.** Global bias shifts Δb∈[−4,+4] falsified as cure
  (§60/61: no shift cures PV-late; item-persistent). Upstream #347:
  threshold −10 still repeats 4/30 and cuts 32/180 healthy. Convergent.
- **Causal test.** None needed for direction (already falsified); a
  frames-after-EOS A/B would only quantify tail-frame accounting.
- **Plausibility.** **LOW (ruled out as cause; ruled in as non-fix).**

### D3 — CFG-guided EOS logit (trained nowhere, served everywhere)
- **Sources.** Serving: eval `:372` `z = z_null + cfg·(z_cond − z_null)`,
  EOS on guided z `:375`; same `upb_tts.py:166-171`, bridge `:124-129`.
  Training: UPB dropout passes supervise cond and null separately
  (`train.py:238-240`); §28 anchor matches EOS on conditioned pass only —
  stated limit in code (`objective3.py:128-130`, `acquire3.py:704-706`);
  r8 vel-null anchors uncond *velocity*, not EOS. Upstream public path has
  no CFG at all; upstream distillation *does* supervise guided z
  (`model.py:111-122,172-175`, `distill_cfg_coef`) with EOS head frozen —
  i.e. upstream trains the backbone so the **guided** state is in-distribution
  for frozen heads. UPB trains no guided pass in any objective.
- **Intentional?** Accidental gap, now documented in-code as a limitation
  (anchor section) but not closed. Evidence: limitation text added with
  §28 (2026-12-15 era), vel-null added later for velocity only.
- **Consequence.** `out_eos` is affine (`flow_lm.py:127` on main): guided
  logit = null_logit + cfg·(cond−null)_projected — an extrapolation whose
  crossing time need not match either trained pass. Free-run states drift
  further (TF→free transfer AUC 1.000→0.639, S74-08 `MEASURED`), compounding.
- **UPB evidence.** cfg=1: PER 0.168 but 54/100 caps; cfg=2: PER 0.104,
  1 cap; guided crosses (+0.91) where cond-only caps at −6.14 (`STATE.md`
  2026-12-15; `CFG1_VS_CFG2_DECOMP` cited there). §60/61 bias-at-cfg1 ≈ −2.8
  coincidentally equals D1's refit bias — noted in STATE, not causal proof.
- **Smallest causal test.** Per-frame decomposition on existing captures:
  cond / null / guided crossing times on capped vs completed items (CPU,
  traces already recorded). Training discriminator: guided-EOS anchor or
  guided-pass EOS loss at small weight vs matched control (the §64d owed
  form; factorised P1 in `reviews/20261228_eos2/` is the current design).
- **Plausibility.** **MEDIUM-HIGH for caps8; MEDIUM for excess silence**
  (guided firing late = silence accumulates while cond state already
  "done" but below −1). Cannot explain premature (none exists).

### D4 — Minimum-frames guard absence
- **Sources.** #319 (§2). UPB loops check EOS from step 0
  (eval `:361-377` trace starts frame 0; `upb_tts.py:155-172`).
- **Intentional?** Absence inherited with trainer semantics; never preregistered
  as a UPB serving decision (`HYPOTHESIS`).
- **Consequence / evidence.** Guard only suppresses frames 0–5 firings.
  UPB premature population ≈ 0 by oracle (row 16 above); Tamil-LoRA
  1–3-frame empties are a different (adapter-spike) regime
  (`EOS_PLAYBOOK.md` §7). EOF-traces replay (prior E-C) can count
  <6-frame crossings at zero GPU cost — still the right closure check.
- **Plausibility.** **~NIL for 19.8%/2.26%; slightly negative if adopted**
  (delays every stop by up to 5 frames on short items). **Do not adopt as
  a caps/silence remedy.**

### D5 — Voice-prompt ending (`end_on_pause` absent; fixed 5 s cut)
- **Sources.** Upstream serving `tts_model.py:1151` + `audio_utils.py`
  `end_on_pause` (‡ at `9c26eb0`: pause 0.08 s default in fetched file).
  UPB training prompt = first 5.0 s samples exactly
  (`train_cpe_distill.py:173`); serving `upb_tts.py:85` same cut, raw Mimi
  encode `:93`. Grep this pass: no `end_on_pause` anywhere in
  `upbn/ inference/ scripts/eval_upb_native.py runtime/cpe/neon_cpe/`
  (`MEASURED`).
- **Intentional?** Train/serve matching within UPB-native is deliberate
  (5 s both sides); divergence is against the **foundation's** pretraining
  distribution (pause-ended prompts, word-boundary cuts + #311 trim
  augmentation). Accidental inheritance, not a stated UPB design claim.
- **Consequence.** Prompts ending mid-speech/mid-word are OOD for the
  foundation backbone UPB fine-tunes; upstream measures bursts/wrong-first-
  word from exactly this. UPB-native training re-teaches the regime
  (every UPB prompt ends at 5.0 s arbitrary point), partially closing it
  for full-UPB checkpoints but not for foundation-adjacent behaviour
  (short continuations, 100–500 steps).
- **UPB evidence.** NEXT_LOG `xpath.py`: upstream pause-ending applied to
  Mixed23 fixed the failing-prompt echo 4→0/10 at cfg2 — but same-code
  control showed echo is a weights property, not serving omission
  (mitigation, not cause). No UPB-native E-B A/B run yet.
- **Smallest causal test.** Prior E-B unchanged: one checkpoint, matched
  seeds/panel, raw vs pause-ended prompts; read caps/empty/burst/first-word.
  Upstream predicts burst/first-word move, caps unchanged — any caps move
  puts prompt-start state in the causal path.
- **Plausibility.** **MEDIUM for onset/burst defects; LOW-MEDIUM for
  caps8/silence** (`HYPOTHESIS` until E-B).

### D6 — Prompt-length regime (5 s vs full-length)
- Upstream #344: 6-layer students trained on 5 s prompts "end early on long
  prompts" (>12 s prompt WER 21–31% → 2–10% full-prefix; upstream-reported,
  prior audit §2). UPB trains **and** serves at 5.0 s, so the regime never
  occurs. **Plausibility NIL** unless a serving path passes >5 s prompts
  (none found this pass). Closed with regime-match argument; prior audit
  correct.

### D7 — Terminal slot (+1) and bucketing interaction
- **Sources.** Upstream audio collate no +1 (`encode.py` ‡, still main);
  UPB `train.py:183` unconditional +1 (≈ Mixed E4, beyond upstream).
  Bucketing: upstream default 5 (patch 20), Mixed pool 2, UPB none
  (§3 rows 2/14).
- **Intentional?** UPB +1 is a deliberate correctness fix (E4 lineage,
  default-on since 2026-11-26 in Mixed; unconditional in UPB-native).
- **Consequence.** Upstream: exactly one row per batch (the longest) lacks
  an EOS positive; with bucketing, long-only batches concentrate that
  missing positive on long utterances. UPB: every row always carries its
  positive — strictly more EOS supervision, EOS-neutral under bucketing
  adoption. EOS gradient share identical formula/weight (0.1) everywhere.
- **UPB evidence.** E4 measured modest cap reduction in Mixed era
  (prior audit §6a: AFR .10→.07 at +1000, inherited). No UPB-native
  ±slot ablation (slot is unconditional, cannot ablate without code change).
- **Plausibility.** **LOW.** Already on the favourable side of upstream;
  bucketing adoption is a throughput decision only (batches 8–16, padding
  cost small; +1 makes it exactly EOS-neutral re positives).

### D8 — Teacher forcing without free-run correction (shared, but UPB leans harder)
- All trainers teacher-force (§3 row 7). Upstream mitigations UPB lacks:
  guided-z distillation (D3), RL rollouts with frozen EOS head (Dec:
  Gaussian-Z GRPO per §5 search — secondary source), #402 teacher cache
  (efficiency). UPB mitigation `history_noise` default 0; §28/r8 anchors
  conditioned-only (vel-null excepted).
- **UPB evidence (MEASURED).** TF head = content-plan × acoustic-end
  detector (§71b); free-run firing offset −13.9 frames vs TF median 0 (PT),
  paired r=0.16; stop-time compression law (`EOS_EVIDENCE_MAP.md` §0.4).
  Frozen monitors closed (rows 1–9); induced-representation route open.
- **Plausibility.** **HIGH as amplifier** of D1+D3 (drifted states meet
  silence-trained ends under guided extrapolation), but it is a *shared*
  upstream property — fixing it means going beyond upstream, which is
  exactly UPB's Level-II programme (`INDUCTION_PREREG`), not a transfer.

### D9 — Chunking, continuation, and max-length accounting
- **Sources.** Public: text chunked ≤50 tokens (25 with continuation),
  each chunk fresh from voice state by default; #401 continuation discards
  forced-frame EOS and teacher-forces prev latents (`tts_model.py:780-814`
  ‡-patch + main). Max gen length estimated from tokens (3 tok/s + 2 s
  padding constants, `tts_model.py:84-85` †). UPB: single-pass to fixed
  `max_frames=240` ≈ 19.2 s (eval `:79`), no restarts, no continuation mode.
- **Consequence.** Long UPB items never get a chunk-boundary reset (which
  in upstream default mode also re-anchors EOS per chunk); caps8 items are
  precisely long-tail failures. Conversely UPB avoids upstream default-mode
  chunk-boundary discontinuities entirely.
- **Plausibility.** **MEDIUM for long-item caps; LOW for typical-sentence
  silence.** Test: caps rate vs reference-duration strata on existing
  gens (CPU join) — if caps8 concentrates >12 s, D9 rises.

### D10 — EMA dose at UPB continuation lengths; replay temporal exposure
- **Sources.** EMA 0.999 both sides; UPB ramp `min(0.999,(1+s)/(10+s))`
  (`train.py:176-177`) ⇒ effective decay at step 500 ≈ 0.982, horizon
  ≈ 55 steps — EMA is still meaningfully lagged at UPB's 100–500-step
  acquisition doses, and acquire forks from EMA by default
  (`acquire3.py:77`) while eval defaults to raw (`eval:82`).
  Replay exposure: donor share 0.25–0.5, batch 8, 500–1000 steps
  (`acquire3.py` parse defaults) — replay terminal distributions are
  re-seen ~10² times less than in upstream epoch training.
- **Intentional?** Deliberate UPB design (short continuations per
  acquisition playbook); EMA convention inherited.
- **UPB evidence.** No paired raw-vs-EMA caps8 readout found this pass
  (`UNVERIFIED` — checkpoint pairs exist on workers). FRNAS/T3/TRIM results
  (§6) show caps respond to *which terminal distributions* the short run
  sees — exposure is the knob those experiments turned.
- **Plausibility.** **LOW-MEDIUM alone; HIGH as the delivery mechanism for
  D1** (short runs + untimmed replay tails = silence-heavy terminal
  gradients late in training). Test: paired raw/EMA caps on same checkpoint
  (zero training cost) before any EMA-policy change.

### Non-divergences (verified identical — do not re-litigate)
EOS loss formula and weight 0.1; text/voice dropout 0.2; LSD 1-step flow;
`out_eos` affine head on backbone z; countdown-1/exclude-firing-frame
trainer semantics; 12.5 fps frame clock. Mixed training additionally
matched upstream on bucketing (pool 2), prompt trim 0.5 s and punct
dropout 0.3 at released doses (`run_args.yaml`, prior audit §3.2a) — the
Mixed→UPB-native transition *removed* protections (trim/augmentations/
bucketing) while adding +1 slot and independent prompts. That sentence is
the honest one-line genealogy of D1/D5/D7.

## 5. Do other fine-tuners report EOS degradation? What actually resolved it?

**Yes — repeatedly, in all three UPB failure directions.** Sources read
this pass (web; upstream-reported numbers marked):

1. **Kyutai's own student fine-tune (#347 → #353).** `english_2026-09`
   (6L student distilled from robustness teacher, #311 recipe) repeats
   sentence endings ("an hour an hour", 22/30 in reporter's protocol;
   22–26/90 maintainer protocol; stress worst-checkpoint 22/26/74 per
   540/450/120). Teacher (24L), 2026-04 and drifting models: 0/30.
   **Cause (maintainer diagnosis, teacher/data swap):** student's
   distillation data (HiFi-TTS-2) — "only weakly learns when to stop at
   the end of the text"; repeat rate swings checkpoint-to-checkpoint.
   **Failed remedies:** `eos_threshold` (to −10: still 4/30, cuts 32/180
   healthy), LR cooldown. **Resolved by:** same recipe distilled on
   re-aligned Dora (#353): 0/90 punctuated, 5/90 bare; stress 2/7/1;
   LibriSpeech WER improves on all three prompt regimes. Residual:
   one reporter still 5/10 on a trailing-comma text (#347, open).
   *Wingman AI (Shackless, #347 thread)* hit the same repeats in
   production ("two hundred and eighty-eighty-eighty"), traced to
   `english_2026-09`, worked around by pinning `english_2026-04`/
   drifting — independent fine-tuner/deployment confirmation.
2. **Kyutai loader bug (#393 → #394/#397/#398).** Newest models dropped
   sentence-final numbers/years ("in 1943" → "in nineteen…"). Cause:
   unaligned final words trimmed from target audio while transcript kept
   them — target shorter than text teaches early stop. Fix: loader guards
   (#394/#397) + full retrain (`english_2026-10`, #398): number set
   **18/36 → 35/36** (maintainer #393). French digits remain weak
   (data coverage, separate cause, openly stated).
3. **Independent Farsi fine-tune (mallahyari/pocket-tts, v1→v2,
   `training/farsi/v2/RESULTS.md` + MODEL_CARD, fetched this pass).**
   v1 shipped student: **25/300 runaways** (WER>1 items: runs past text
   end, repeats, drifts into prompt words; mean WER 2.048 vs median
   0.333 — runaways dominate means, single-seed mean swings 0.586).
   v2 (973 h / 2,978 speakers, phoneme frontend, onset/timing corpus
   repairs): teacher best 6–13/300 by checkpoint; student shipped
   checkpoints **7–8/300**, best (142.5k) **0/300**. Interventions were
   bundled (data scale/diversity, frontend, corpus defect repairs,
   checkpoint selection by median-WER + runaway count over 3 seeds,
   eval at `--cfg 2.0 --eos-threshold -2`). Authors explicitly retract
   two earlier causal theories (onset-trim fix; unlike-comparison) —
   a useful warning against single-cause stories. Also reports the
   opposite pole: script input → unknown tokens → **immediate EOS
   (silence)**, i.e. premature-by-conditioning-collapse.
4. **Serving-port reports (weaker, snippet-level — `UNVERIFIED` beyond
   search snippets).** sherpa-onnx PocketTTS port (#4292): without
   upstream capitalize+terminal-period prep, "model often repeats or
   garbles the last word, sometimes drops the first" — fixed by copying
   upstream text prep (the #296 mechanism). HF model cards found via
   search note a Czech ONNX model that "stops after the first sentence"
   (feed one sentence at a time) and GGUF voices with 2026-09-24 models
   giving "repeated syllables, wrong lengths" — consistent family,
   but cards were not fetched in full this pass; do not cite beyond
   "reported".
5. **Negative control — Khmer fine-tune (Cheam blog, fetched this
   pass).** From `english_2026-04_24l`, upstream defaults (EOS weight
   0.1, punct dropout 30%, text/voice dropout 0.2, FBM 4, AdamW 2e-4):
   no stopping failure reported across 100 h → 854.5 h runs. Degradation
   found instead was late-checkpoint CER overfitting (11.49%→12.06%,
   cooldown rejected) and unseen-voice similarity loss with longer
   training — checkpoint selection, not EOS, was the operative remedy.
   Absence of runaway measurement is noted: CER medians would hide a
   Farsi-style tail.
6. **Upstream RL fine-tune (Dec, secondary sources only).** Search
   results report `english_2026-10_wer_rl` (Gaussian-Z GRPO, PR #459)
   freezing the EOS head and sampler head while updating the backbone —
   i.e. upstream's current fine-tuning stance treats EOS head as fixed
   infrastructure and fixes behaviour in backbone state space. Marked
   `UNVERIFIED` (no primary page fetched this pass; §8 owed check).

**Synthesis (`HYPOTHESIS` over `MEASURED` cases).** Every resolved case
was resolved by **fixing what the terminal frames contain** (retrain on
re-aligned ends #353; stop cutting final words #394+#398; corpus repair
+ scale + selection Farsi) or by **checkpoint selection against runaway
counts**. No case was resolved by threshold, countdown, min-frames, or
head-only moves — and #347 tested threshold to −10 explicitly. This is
the same ranking UPB's own evidence produces (TRIM prevention supported;
bias shifts falsified; D1 universal falsified; §6), now with external
replication. Fine-tuners using the upstream loader wholesale inherit its
end-truth protections; UPB-native's whole-file targets are the exposed
position, and the Farsi/Khmer contrast (upstream loader vs measured
runaways) is consistent with D1 being the largest single transferable
factor — still not proof of sole cause (§6 bounds).

## 6. Status of the Dec-17 §7 experiments (what happened since)

| Prior ID | Experiment | Status at 2026-12-29 |
|---|---|---|
| E-A | Census trailing-silence mass per pool | **DONE** (two estimators): replay med 0.18 s / p90 1.03 s; donor med 0.13 s / p90 0.19 s (`H1_PREP.md:45-48`); SEQTRIM pools trails >0.25 s in 69–97% rows (energy estimator). Flag **not falsified**: medians ≈ upstream allowance, tails 5× it. |
| E-C | Replay `eos_traces`: <6-frame crossings, wasted trail | **Superseded** by stronger oracles: suppression tests prove ~0 premature headroom (row 16). <6-crossing count itself still unreported — cheap closure still open, now low-value. |
| E-F | Port #351 detectors (repeat/burst/pacing) | **PARTIAL**: 96-pack taxonomy (19.8% excess silence) + forensics taxonomy exist (`reviews/20261228_forensics/`, `eos2/forensics/`); end-repeat share in UPB PER still not separately quantified. |
| E-B | `end_on_pause` serving A/B | **NOT RUN** in UPB-native (Mixed-era xpath mitigation only). Remains cheapest open serving test (D5). |
| E-D1 | D1 head-refit screen on UPB-native | **RUN, universal form FALSIFIED** (`EOS_EVIDENCE_MAP.md` row 17): harms healthy DEACQ (+0.04 PER); tool-gated narrow form survives as Experimental (`eos_repair.py`). Prior "caps→~0 if calibration" expectation **refuted for UPB-native regime**. |
| E-D | Matched trim continuation (500 steps) | **RUN in prevention form**: SEQTRIM PASS (caps 5→0, 3 seeds; §4 D1). **Training-cure form INCONCLUSIVE** (§67). Upstream-strength full-cut variant untested. |

Net update to the Dec-17 flag: target-end truth moved from hypothesis
(with Nov exp-X bound) to **supported prevention contributor with an
inconclusive cure dose**. The remaining caps8 2.26% on D3A3000 (a
TRIM-lineage checkpoint) shows prevention at step 2 does not permanently
close the tail across sequential stages — consistent with D3/D8/D10
modulation. No upstream mechanism remains unexamined in §3; the open
items are UPB-side discriminators (E-B, guided-EOS, raw/EMA caps pair),
not missing upstream facts.

## 7. Bottom line for UPB (ranked, evidence-tagged)

1. **Keep target-end trimming at pool build; do not expect continuation
   training alone to cure established caps.** Prevention SUPPORTED
   (MEASURED, 3 seeds); cure INCONCLUSIVE on locked rule. Next
   discriminator is dose-form (full upstream-strength cut vs threshold
   rule), not another trim-vs-not repeat.
2. **Close the guided-EOS gap or bound it.** CPU decomposition first
   (existing traces); training form is P1/guided-anchor designs already
   in `reviews/20261228_eos2/`. Upstream distillation proves guided
   states *can* be supervised with frozen heads — UPB currently
   supervises neither guided z nor guided EOS.
3. **Run E-B (`end_on_pause` A/B) before any prompt-policy change.**
   Cheapest open serving divergence; upstream predicts onset-only effects.
4. **Do not adopt** min-6 guard, threshold moves, bucketing (EOS-neutral
   here), or upstream weights/configs wholesale. Each is either wrong-
   direction (D4), falsified (D2), throughput-only (D7), or a different
   language/data regime (#344/#353).
5. **Measure runaways like Farsi does:** median + runaway count over
   ≥3 seeds for checkpoint selection; single-seed means are unrankable
   (their 0.586 swing on identical weights). UPB's caps8 pooled-seed
   discipline already points this way; extend it to raw-vs-EMA pairs (D10).

## 8. NOT VERIFIED / worker checks owed (exact)

No SSH was performed (scope). Each item names the exact check:

1. **Vendored tree identity (column 1).** On each DGX:
   `git -C ~/upb-remote-evacuation-20261129/upb-pocket-tts rev-parse HEAD`
   (expect `9c26eb08…`); `sha256sum` of `pocket_tts/models/tts_model.py`,
   `training/dataloader/loader.py`, `training/modules/model.py`,
   `training/dataloader/encode.py` vs Dec-17 table (prior REPORT §3.1);
   `grep -n teacher_force_previous_chunk pocket_tts/models/tts_model.py`
   (decides #401 presence at vendored rev); `grep -n _MIN_FRAMES_BEFORE_EOS
   pocket_tts/models/tts_model.py training/modules/model.py`.
2. **Foundation weights.** `sha256sum ~/upb-runtime/foundation/english24l/model.safetensors`
   vs registry `778b53db…9f9a` (`docs/MODEL_REGISTRY.md:10`,
   `kyutai/pocket-tts@db04f0e…` `english_2026-09_24l`); confirm
   `model.yaml` `default_eos_threshold` / `model_recommended_frames_after_eos`
   values actually shipped in the foundation dir (config fetched here is
   the GitHub `english_2026-09_24l.yaml`, which sets neither — defaults
   then come from code: −4.0 / guess rule).
3. **Mixed-era snapshot.** `~/frankenstein-lab/africa_tts_langemb/` hashes
   + Nov `run_args.yaml` doses (prior §3.2a) not re-read this pass (Mac-only);
   `eos_pad1` default-on date inherited.
4. **Which `train_cpe_distill.py` served current runs** (local `0766ec88…`
   read here vs worker shared copy `6970e05f…` per prior audit) and the
   pinned evaluator's prompt-encode internals beyond `generate()`
   (eval `voice_latents` source is the pinned bridge wrapper, worker-side).
5. **Panel/train IPA terminal-punctuation census** (#296 applicability):
   count UPB panel + pool IPA strings lacking a final punctuation segment.
6. **Upstream merge SHAs** for #309/#311 (head commits verified; squash/
   merge commits not extracted from noisy pages) and **#459 Gaussian-Z RL**
   primary page (frozen-EOS claim currently secondary/search-level).
7. **HF discussion threads** on `kyutai/pocket-tts`: search-level only
   this pass (Czech/GGUF card snippets, §5.4). Full discussion read owed
   if cited further.
8. `docs/PINS.md` pocket-tts line: the pin table records version 4.0.1
   samples (`worker_env_packages.txt`) but no pocket-tree revision row —
   recommend (not done here, ownership) adding §8.1's verified rev.

## Appendix A — Hashes and fetch provenance

Local UPB @ `499618b40699b5ad1ed2314e0c43c95588a4d3f1`:
`upbn/train.py 08e8bc070ef963556e09b31c20aee82d6bf2bdc90e9a021fd378006947efd821`;
`upbn/acquire3.py 9dc709db3732d4798f70115b9b0d30b01ff0b71cec63c8a6d87133a721f76fa9`;
`upbn/objective3.py 2750ad38fa3eece1759906c23eb64f93a72509e8dac66837d444a2633a29819d`;
`scripts/eval_upb_native.py d84d9ea3e6efbc49f59de7418b8dbdf6dace74f6fa923fecf14defa8e931e133`;
`inference/upb_tts.py 5271522502f41f3a35c14a293f1c650496abbcbce6cf9e015c5ee45c2585e882`;
`runtime/cpe/bin/train_cpe_distill.py 0766ec88ba9b4714326cc44ce2d1b3799f9579ed26ac951152a51170b7dd3def`.

Upstream primary fetches this pass: PR pages + `.patch` for
#244/#309/#311/#319/#334/#353/#394/#397/#401; issues #347/#393; releases
index + v4.0.0 tag page (v3.0.0 `27f828d…`, v3.2.0 `30df3cc…`, v3.3.0
`3dbee45…`, v4.0.0 `9a1b489…`, v4.0.1 `a922b91…`, v4.0.2 `5d508ed…`);
raw `main`: `tts_model.py`, `flow_lm.py`, `loader.py`, `model.py`,
`args.py`, `encode.py`, `english_2026-09_24l.yaml`; raw at `9c26eb08…`:
`args.py`, `audio_utils.py`, `default_parameters.py`, `text_chunking.py`.
External: Farsi v2 MODEL_CARD + RESULTS (mallahyari/pocket-tts
`3807c204…`), Khmer fine-tuning blog (richardcheam.github.io).
Machine-readable companion: `divergences.json` (same D1–D10 + §2 table).


