# Upstream audit — Kyutai Pocket-TTS EOS/termination fixes mapped onto UPB by hash

**Date:** 2026-12-17 · **Scope:** CPU/web audit only. No GPU, no weights downloaded,
no code outside `reviews/20261217_upstream/` touched. Upstream evidence is from
`github.com/kyutai-labs/pocket-tts` releases page, PR `.patch` URLs and PR/issue
pages fetched 2026-12-17, plus raw files at tag `v3.0.0`. Worker evidence is
read-only `ssh` (`grep`/`sed`/`sha256sum` of code/text files only) on `dgx`
(spark-950f) and `dgx2` (edgexpert-944a). Local UPB evidence is file:line at
HEAD `10e0438a` unless a pinned revision is named.

**Standing conclusion up front: do NOT wholesale-upgrade to upstream.** The
mapping below is selective-mechanism transfer only, preserving UPB's phonetic
design (IPA encoder, independent-mate prompts, +1 terminal slot, D1/E4
machinery). Two of the upstream mechanisms are already superseded in UPB
(E4's unconditional +1 slot is *beyond* upstream, whose audio-path collate
still lacks it at v4.0.1+; UPB's independent-mate prompts are stronger than
upstream's word-boundary self-split prompts against prompt-copying). One
upstream lineage — **target-end truth** (#244 trail trim → #394 → #397 → #353
lesson) — is absent in UPB-native whole-file targets and is the flagged
candidate in §7, gated behind zero-GPU checks first.

## Failure taxonomy used in this audit (do not conflate)

Our measured failures are not one thing. Every matrix row is judged against:

| class | definition | where measured in UPB |
|---|---|---|
| **premature EOS** | stop before the text is spoken (0–3 frame empties, truncations) | Tamil LoRA spike frames 1–2 (`eosrepair` §6.2); D1 final 2/1008 truncations; short-text no-audio .106/.111 in Nov gates |
| **missing EOS (cap)** | never crosses threshold, runs to `max_frames` (240 in native evaluator) | PV500 caps B3 10/13 (s11/s23); cfg=1 54/100 caps vs cfg=2 1 cap (STATE 2026-12-15) |
| **late-stop** | EOS fires, but seconds after speech end ("wasted trail") | Nov R2: 2.5–3.5 s/item wasted → .01–.02 s after D1 |
| **end-repeat** | final phrase read again ("an hour an hour") before stopping | upstream #347; **not separately quantified in UPB-native today** (folded into PER insertions) |
| **silent tail (data)** | training target contains trailing silence after last word, teaching silence-then-EOS | Nov: >1 s trail in 26–43% zu/yo/ko rows; UPB-native: unmeasured (whole-file targets, §3) |

## 1. Upstream timeline (releases page, fetched 2026-12-17)

| release | date | items in this audit |
|---|---|---|
| v3.0.0 (`27f828d`) | 2026-08-25 | **#244** training code added |
| v3.2.0 (`30df3cc`) | 2026-09-23 | **#296, #309, #311, #318, #319** |
| v3.3.0 (`3dbee45`) | 2026-09-24 | (retrains #326, not in scope) |
| v4.0.0 (`9a1b489`) | 2026-10-20 | **#334, #344, #351, #353**; issues #347/#348 filed against v3.3.0-era models |
| v4.0.1 (`a922b91`) | 2026-10-21 | **#394, #397** |

Dates are upstream merge/release facts only; presence in *our* trees is by
code feature and hash (§3), never by date.

## 2. Per-item upstream mechanism, motivation, tests

### #244 — trainer original (2026-08-25, commit `3ee8b94`)
Adds all of `training/`: align/prepare scripts, LSD loop + self-distillation,
LibriSpeech eval. EOS-relevant mechanisms in the original code (read at
`v3.0.0` raw `training/dataloader.py` + `training/modules/model.py`):
- **Word-boundary self-split**: utterance cut between aligned words; before =
  voice prompt, after = target with remaining words as text (`_sample`, cuts
  at `(prev.end+cur.start)/2`, ≥1 s each side, prompt window 5 s).
- **Target-end trim**: target ends at last-word-end + `TRAIL_SEC = 0.2` s
  ("12% of utterances carry >1s of trailing silence, and training on it
  teaches the model to emit silence instead of EOS"). `_last_word_end` = max
  aligned end.
- **No +1 slot in the audio collate**: `encode_batch` pads to batch-max `T`;
  model EOS loss is `~mask` over right-shifted mask (`model.py`), so the
  batch-longest row gets no EOS positive. (The teacher-cache collate *does*
  pad `T = longest + 1` — upstream only on that path; still true at
  v4.0.1+, verified on worker `training/dataloader/encode.py` vs
  `teacher_cache.py:35`.)
- Fallbacks: no alignment → random-window prompt from same file; unreadable
  rows skipped silently. No length bucketing (shuffled chunks fill batches).
- Generation (`TrainableTTS.generate`): batched right-aligned rows, EOS
  threshold −1, countdown semantics identical to ours (frame on which
  countdown expires is not appended), **no minimum-frames guard**.
Tests added: `test_dataloader`, `test_prepare_data`, `test_smoke`, etc.

### #296 — always end prompt with sentence-final punctuation (2026-09-05)
`pocket_tts/models/text_chunking.py`: new `_ensure_terminal_punctuation`.
Before: period appended only if text ended alphanumeric. Now: weak trailing
`,;:–—` replaced by `.`; terminal `.!?…` (optionally + closers `"'”’)]»`)
left alone; anything else gets `.` appended. Motivation stated in code:
model trained on sentence-final punctuation; without it "the last word is
often mispronounced or repeated." Tests: 13-case parametrized
`test_terminal_punctuation_is_added_when_missing` (quotes/brackets/percent).

### #309 — length-bucketed batches by default (2026-09-14)
`training/dataloader/loader.py`: pool `num_bucket_batches` (default 20)
batches, sort by row length (prompt + text tokens + target frames), batch
neighbours, shuffle batch order; collation factored into `_collate`.
Motivation is purely efficiency: random ~10 s batches waste ~40% compute on
padding → ~1% bucketed; 1×H100 teacher 5.05→6.2 steps/s, **identical loss
curves**; peak memory rises (long-only batches). No quality claim. No new
test (timing tables in README).

### #311 — robustness fine-tuning (2026-09-17)
`training/dataloader/loader.py` + `args.py`: two augmentations, default off
in the patch (`prompt_trim_max_sec=0.0`, `final_punct_dropout=0.0`; the
released recipes set 0.5 s / 0.3):
- `prompt_trim_max_sec`: drop uniform 0..N s tail from every voice prompt
  (audio or latent frames), keep ≥1 s → prompts cut mid-word at inference
  stay in distribution.
- `final_punct_dropout`: strip target text's final `[.!?;:, …]` with prob p
  → unpunctuated text in distribution. Applied in `_tokens` on both aligned
  and fallback paths. Eval gains `--strip-final-punct`; `freeze_head` keeps
  sampler head fixed during fine-tune.
Upstream numbers (recipe comments): teacher mid-word-cut WER 1.25%→0.99%
(intact unchanged); re-distilled student 1.17%→0.89%, human preference tied
207–193. New configs `robustness_finetune.yaml` (30k steps released setting,
"5k already close most of the gap") and `robustness_redistill.yaml`; new
default English `english_2026-09`. **Caveat from #347 thread (§2.13): the
2026-09 student later showed end-repeats; attributed to its distillation
data, not to these augmentations (24L teacher clean).**

### #318 — refuse manifests without word alignments (2026-09-22)
`training/dataloader/loader.py`: `_choose_cut` raises `UnalignedEntry`
instead of falling back to a window-of-target prompt; `_sample_or_none`
re-raises it; prefetch thread forwards exceptions (no hang). Motivation:
fallback trains a prompt-copier — "fluent speech in the right voice with
98% WER, and nothing in the loss curve says so." Test:
`test_unaligned_manifest_is_refused` replaces the old fallback test.

### #319 — ignore EOS on first 6 generated frames (2026-09-23)
`pocket_tts/models/tts_model.py`: `_MIN_FRAMES_BEFORE_EOS = 6`; EOS may set
`eos_step` only when `generation_step >= 6`. Motivation: before speech
starts, EOS logit of some voices/models crosses threshold; short texts end
before the word is spoken. **Numbers (commit message): single-word texts
(40 words × 2 seeds, whisper-large-v3): english exact-word 90.8%→92.3%
(8 voices), french_24l 33.8%→46.2%; sentence outputs unchanged.** No unit
test added (eval numbers only). Note scope: patched the public `TTSModel`
generation path only (`_autoregressive_generation`), not trainer
`generate()` (verified absent there at v3.0.0 and in current vendored copy).

### #334 — end voice prompts on a short pause (2026-09-27)
`pocket_tts/data/audio_utils.py`: `end_on_pause` — cut trailing silence
(20 ms frames >35 dB below loudest), fade last 20 ms, append pause
**(0.2 s in patch 1, final merged value 80 ms in patch 3)**; applied in
`get_state_for_audio_prompt` before encoding; predefined voice states
re-pinned twice. Motivation: "training prompts end inside the pause between
two words. A prompt that stops on speech makes the model continue that
utterance: a burst at the start of every chunk, or a wrong first word on
very short texts." Tests: `tests/test_end_on_pause.py` (trim/fade/pad shape;
silent input passthrough). Downstream (#351 table): bursts at clip starts
145/2010 (pre-#334 2026-04 voices) vs 14/2010 (2026-09) — indirect evidence.

### #344 — European retraining + YODAS v3 polish + full-length prompts (2026-10-01)
Merged diff is only config pins (8 languages → `kyutai/pocket-tts@3e82814a`)
+ README Dutch line. PR body (read): 24L teachers for FR/IT/NL/DE polished
on YODAS v3 (single-speaker/quality/caption-agreement filtered), 6L
students distilled from them; **6L students for IT/NL/DE/ES/PT retrained on
full-prefix prompts** (`max_voice_prompt_sec: 0.0`) because 5 s-trained
students "end early on long prompts": previous 6L WER on >12 s prompts
21–31% → 2–10% new; full-prompt table e.g. Spanish 9.48%→2.27%, German
11.31%→3.54%, Italian 15.21%→6.69% (150 items, cfg 1.0); 5 s-prompt quality
level. **The `depth_distill.yaml` change was added then dropped in patch 4**
(review thread resolved) — the full-prefix recipe lives in the training
runs, not in merged code; do not look for it in the repo. Data polish
details beyond the PR body (filter thresholds, hours) are **not in the
diff** — weights-only release.

### #351 — robustness/limit tests (2026-10-10)
`training/eval/release_checks.py` (new, public-API, 3 voices × 10 seeds,
no-LM CTC ASR so repeats transcribe literally) + `--prompt-midcut` /
`--strip-final-punct` flags in `librispeech.py`. Checks: end-repeats
(endings `.`/none/`!`/`...`), stutters, extra digit, short-text exact +
duration, onset bursts, pacing, prompt-length WER. Motivated by #347 +
#323 (pauses halved) which LibriSpeech WER missed. **Reference numbers
(PR body, merged; the README table was removed in patch 2):** end-repeats
per 120 clips — 2026-04: 0/5/0/0, **2026-09: 24/26/22/24**, drifting:
0/0/0/0; stutters/480: 5 / 14 / 0; bursts/2010: 145 / 14 / 59; pacing pause
share 25.8% / 11.4% / 18.7%; LibriSpeech WER intact/midcut/nodot:
2026-04 .86/1.16/.97%, 2026-09 .97/.97/.96% (cfg 1.0, eos −1; drifting eos
−3, its bias shifted −2). Tests: `test_release_checks.py` detector unit
tests + eval-naming tests. Inference unchanged.

### #353 — re-aligned Dora data (2026-10-11)
Weights/configs only: `english_2026-09_2` = #311/2026-09 recipe distilled
on re-aligned Dora data instead of HiFi-TTS-2 (EMA), becomes default
`english`. No code/data-pipeline diff in repo (alignment procedure itself
not shown — NOT VERIFIED beyond PR/issue text). Numbers in §2.13.

### #394 — keep file end when last word unaligned (2026-10-20)
`training/dataloader/loader.py::_last_word_end`: if the **last** word has
`end=None`, return `None` (keep file end) instead of trimming at the
previous word — aligners leave e.g. "1943" untimed; old code cut a
sentence-final number out of the audio while the transcript kept it (target
shorter than text → teaches early stop / dropped final word). Test:
`test_unaligned_last_word_keeps_the_end_of_the_file`.

### #397 — skip punctuation-only trailing words when trimming (2026-10-21)
Same function: spoken words = those with any alphanumeric; unaligned
punctuation-only trailing words (`»`, `?`) no longer force "keep file end"
(the #394 rule would otherwise disable trimming whenever a final `»` is
untimed, re-admitting >1 s trailing silence). Test added alongside #394's.

### Issue #348 — fragility fine-tuning with unpunctuated data (2026-10-05)
Opened against v3.3.0-era models; **no maintainer answer, no linked fix in
the issue thread** (read in full). Substantively answered upstream by the
pair #311 training-side (`final_punct_dropout`) + #296 serving-side
(terminal-punctuation append) — but upstream does not claim #348 closed.
Its lesson for transfer: fine-tuning *exclusively* on unpunctuated text
removes the sentence-final cue the EOS state keys on; mixed dropout (0.3),
not replacement, is the upstream dose.

### Issue #347 — final-word repetition (2026-10-04, still open)
Reporter: "...dollars an hour an hour" in most generations (11/15 across
3 voices × 5 seeds), also mid-paragraph; `eos_threshold=-3`/temp 0.1 did
not help. Contributor analysis: regression in `english_2026-09` only
(2026-04/24L/drifting 0/30 on "an hour."; lowered threshold −10 still
4/30 repeats and cuts 32/180 normal sentences short → **threshold is not
the mechanism**). Maintainer diagnosis (2026-10-11): "the regression comes
from the data the `english_2026-09` student was distilled on (HiFi-TTS-2).
On that data the model only weakly learns when to stop at the end of the
text." Things that did **not** fix it: `eos_threshold`, EMA, LR cooldown,
extra stop loss. Fix = #353 (re-aligned Dora): repeats "an hour." 22/90 →
0/90, unpunctuated 26/90 → 5/90; LibriSpeech WER intact .97→.93%,
midcut .97→.90%, nodot .96→.87%. One later commenter still reports repeats
on a trailing-comma text with 2026-09_2 (5/10) — issue left open; the
fix is a large reduction, not elimination.

## 3. Our revisions by hash (not dates)

### 3.1 Foundation pocket-tts tree on workers
`~/upb-remote-evacuation-20261129/upb-pocket-tts` on **both** workers:
git `9c26eb08dcdc4b2bcec88036f0e97f55db676610` ("Close the WAV writer…
(#451)"), `pyproject.toml` version `4.0.1`, clean `git status` (dgx
checked). This is a **current** tree (post-v4.0.1 tag `a922b91`), *not* a
November-2026 snapshot — the directory name must not be read as its
revision. Identical SHA-256 on dgx and dgx2 for all files below (verified
2026-12-17):

| file | sha256 (both workers) |
|---|---|
| `pocket_tts/models/tts_model.py` | `701f94011de8cbe69fd0f0a0b44ea3e271d502351caf8bcd502856e82371162e` |
| `pocket_tts/models/flow_lm.py` | `7c24c518d02a05d81512728791a3499aaf296796f57c9239c6d439847cd33acc` |
| `pocket_tts/models/text_chunking.py` | `f8a919b1a333d7b51a116a4126e065bf3b63024806b662ad845f5969a312d72a` |
| `pocket_tts/data/audio_utils.py` | `ec7cae7f42475112c0c539ba42a2eca6afa15c5dc29c23682ef9d5999b1702af` |
| `training/dataloader/loader.py` | `cc2d84d3b6bfb8ebb29ce67a7ed4181b20c863a3e937890a2776c799a6bf1876` |
| `training/args.py` | `501fdfa3cc3bdbb77347fb0dbc6c11b633b1ca328d45401da042014b9b68fcaa` |
| `training/modules/model.py` | `a3557468347a46573011c6d408375308e4544372ca86f5dc023e3d34cc119e69` |
| `pyproject.toml` | `67ca45abff5bc923e6c713c080c6658f6b240367d362139629bb72e42be5ee5e` |

Feature presence in this tree (grep-verified): `_MIN_FRAMES_BEFORE_EOS = 6`
(`tts_model.py:89`, applied `:995`), `end_on_pause` (`audio_utils.py:34`,
applied `tts_model.py:1141`), `_ensure_terminal_punctuation`
(`text_chunking.py:49,68`), `UnalignedEntry` (`loader.py:57,153`),
`num_bucket_batches` default **20 in patch, 5 in current `args.py:41`**,
`prompt_trim_max_sec: 0.5` / `final_punct_dropout: 0.3` as current
`args.py:31-32` defaults (loader/subproc defaults remain 0.0 — site of the
value is the args config, verified `train.py:212-214` wiring).
`UPB_POCKET_ROOT` points here (`config/local.env:7` on workers);
`UPB_FOUNDATION=~/upb-runtime/foundation/english24l` (weights:
`model.safetensors`, `tokenizer.json`, `model.yaml` present).

### 3.2 Historical Mixed trainers (Mixed21 B2/R2@13000, Mixed23 arm N)
Two distinct codebases, established separately:

**(a) Vendored Kyutai trainer (africa-tts line).** Deployed copy examined:
`~/frankenstein-lab/africa_tts_langemb/` (no `.git`; hashes:
`training/modules/model.py 93f4e24c…`, `training/dataloader/loader.py
fe053c63…`, `training/args.py cd4d00cf…`). It carries the #309/#311/#318/
#394/#397 loader lineage (incl. spoken-word filter in `_last_word_end`,
`UnalignedEntry` at `loader.py:146ff`) with a phoneme adaptation
(`final_punct_dropout` strips only trailing `.`). **Its snapshot date is
not recorded — feature presence here proves the deployed tree, not the
November run.** The November-run proof is the serialized run config:
`~/frankenstein-lab/phon/v3_060/candidates_20261126/{R2_13000,B2_10000}/run_args.yaml`
both contain `prompt_trim_max_sec: 0.5`, `final_punct_dropout: 0.3`,
`num_bucket_batches: 2`, `max_voice_prompt_sec: 5.0`,
`max_duration_sec: 30.0`, `eos_loss_weight: 0.1` — i.e. **#309 mechanism
(pool 2) and both #311 augmentations at exactly upstream released doses
were active for the actual Mixed21 training**, regardless of when the
tree snapshot was taken. (Input `smoke.yaml` lacks the trim keys; the
resolved `run_args.yaml` carries them.)

**(b) Phoneme-line wrapper** (`~/frankenstein-lab/code-84ea639/labs/
phoneme_tts/`, hashes: `data_gate.py d33f56e5…`, `eos_pad1.py a8ce3abb…`,
`fleurs_eval.py c1d32194…`, `smoke_config.py c1384c89…`;
`eos_head_refit.py` md5 `60dc17704eea5ee25bb078a593de6cfe` = local
`tools/eos/` copy). Facts by code:
- **E4/`eos_pad1`**: default-on since 2026-11-26 via `data_gate.py run`
  (`PHON_EOS_PAD1=1`; `data_gate.py:41-44,205-219`), hook adds the +1
  all-padding frame to training batches only, with completeness fallback.
  Docstring states the defect is "still present upstream" in the pinned
  trainer's audio path — confirmed §3.1 (`encode.py` has no +1).
- **Generation path** for all November measurements was
  `fleurs_eval.py say` → trainer `model.generate()` (batched, countdown,
  EOS on CFG-combined logit, threshold −1) — **not** upstream `TTSModel`.
  `model.generate()` has **no min-frames guard** (vendored copy
  `model.py:302` `fired = … & (countdown < 0)`, no step term) → #319
  absent on the path that produced every Mixed number, even though the
  vendored pocket_tts package had it post-2026-09-23.
- **#334**: `fleurs_eval.py:323-325` implements prompt pause-ending behind
  `--prompt-end-on-pause` (`store_true`, `:525`, default **off**) → absent
  by default in November evals.
- **Alignment**: manifests carried word alignments (`data_gate check`
  runs every row through the loader's `_sample` incl. the cut, fails on
  any unreadable row — stricter than upstream skip); whether the November
  snapshot *refused* unaligned rows (#318) or fell back is **not verified**
  (current vendored tree refuses).

### 3.3 Current UPB-native (HEAD `10e0438a`)
SHA-256 (local): `upbn/train.py 08e8bc070ef96355…`,
`upbn/objective3.py 615d5e46fdf5dce5…` (= §28-deployed hash in STATE),
`upbn/acquire3.py 232add332ae6b789…`, `inference/upb_tts.py
5271522502f41f3a…`, `standalone/run_generate.sh b3ecc70371bb8021…`,
`runtime/cpe/bin/train_cpe_distill.py 0766ec88…` (note: worker shared copy
`…/exp2_contextual_factorized_encoder/bin/train_cpe_distill.py` hashes
`6970e05f…` — **which copy served current runs is NOT VERIFIED**; the
local `runtime/cpe/bin` copy is the one read here).

Pinned evaluator facts (`standalone/run_generate.sh:12,16`): default
encoder rev `e58f996`, evaluator rev `0e369e6` (expected SHA
`e110835478202977f46a3df0de145ed0c021c6de0fe2dcd6cd17cccdbb4ed52f`).
At `e58f996`, `upbn/train.py` collate already has `t_max = max(…) + 1`
(line 129). At `16ceef2` there is **no `upbn/train.py`** (encoder-only pin:
`encoder.py`, `phonetics_v2.py`, `schema_v3.py`) — the +1 slot cannot be
attributed via that pin. Evaluator `generate()` (`0e369e6:
scripts/eval_upb_native.py:251-271`): countdown loop identical in shape to
upstream, **no min-frames term**; `eos_traces.jsonl` *is* recorded
(`:266`) and `cap_rate`/`empty_rate` are reported (`:165-166`) — partial
#351 instrumentation already exists.

UPB-native data path (the load-bearing facts):
- `runtime/cpe/bin/train_cpe_distill.py:162-179` `cache_audio_rows`:
  target = **whole recording** (only `trim_edges` if env
  `UPB_TRIM_SILENCE=lead,trail` set; `upbn/train.py:344-346` *refuses* that
  env for the prosody receipt-backed recipe); prompt = first
  `prompt_s` (default 5.0, `train.py:94`) of an independent speaker-mate
  (or self-split) recording, cut at exactly that sample count
  (`:173`) — **no word alignment, no last-word-end trim, no random prompt
  trim, no final-punct dropout anywhere** (grep: no `prompt_trim` /
  `final_punct` / `end_on_pause` / `MIN_FRAMES` in `upbn/`, `inference/`).
- Batching: `random.shuffle(order)` sequential chunks
  (`train.py:608-614`; `acquire3.py:689` same) — **no length bucketing**.
- Collate: `train.py:180-183` unconditional +1 terminal slot; EOS loss
  `train.py:248-253` ≡ `objective3.py:93-99` (`eos_weight=0.1` default,
  `acquire3.py:134`).
- Anchor: `objective3.py:111-119,155-190` matches parent EOS logits on
  the **conditioned pass only** — serving CFG combination explicitly not
  anchored (stated LIMIT in code).
- Inference: `inference/upb_tts.py:29` defaults cfg 2.0 / thr −1.0 /
  countdown 1 / max_frames 240 / voice 5 s; loop `:171-178` checks EOS
  from frame 0 (no min-frames); `voice()` `:78-93` encodes raw first-5 s
  directly via Mimi — **bypasses** pocket-tts 4.0.1's `end_on_pause` even
  though the package is a dependency (`:4`). Text input is IPA; encoder
  keeps punctuation segments when present (`phonetics_v2.py:179,258`;
  `encoder.py:101`) but **no terminal-punctuation enforcement exists**
  (grep `terminal` in `upbn/` + `inference/`: only the EOS-slot comments).

## 4. Master matrix

Codes: **PRESENT** / **ABSENT** / **PARTIAL** / **N-A** (not applicable by
design) / **NV** (not verified — see §8). File:line = current UPB unless a
revision is given.

| UPSTREAM FIX | MECHANISM | IN MIXED (rev+evidence) | IN UPB TODAY (file:line) | APPLICABILITY to our failures | EVIDENCE (upstream) | TEST NEEDED (cheapest discriminator) |
|---|---|---|---|---|---|---|
| **#244** trainer baseline: word-cut prompts, last-word+0.2 s target trim, EOS loss | self-split at word boundary; target ends last-word+`TRAIL_SEC`; no +1 in audio collate | **PRESENT+** vendored trainer (run_args §3.2a) **plus E4 +1 hook beyond upstream** (eos_pad1 default 2026-11-26) | **PARTIAL**: +1 slot PRESENT unconditional (`train.py:183`); trail trim **ABSENT-analogue** (whole-file targets, `train_cpe_distill.py:170`; env trim refused `train.py:344-346`); word-cut N-A (independent-mate prompts) | silent-tail (data) **high candidate**; late-stop indirect; missing-EOS indirect via terminal-state distribution (bounded by Nov exp-X negative, §6a) | upstream design statement (12% >1 s trail); no ablation numbers in PR | **E-A** (§7): CPU census of trailing-silence mass in current pools per language vs cap rates |
| **#296** sentence-final punctuation always | `_ensure_terminal_punctuation` in serving text prep | PARTIAL: IPA input, frontend emits final `.` segment when present; no enforcement in phoneme line (NV per-language) | **PARTIAL**: keep_punctuation=True (`phonetics_v2.py:179`) but no terminal enforcement (grep §3.3) | end-repeat / last-word mispronounce only; not caps | code motivation only; no numbers in PR | CPU: count panel/train IPA strings lacking final punctuation segment; if ≈0, closed |
| **#309** length-bucketed batches | pool-sort-shuffle batches, default 20 (now 5) | **PRESENT** pool=2 (`run_args.yaml:10` both B2/R2) | **ABSENT** (`train.py:608-614` shuffle-chunks; `acquire3.py:689`) | none for quality (identical losses upstream); efficiency only. With +1 slot, EOS-neutral | 5.05→6.2 steps/s 1 GPU; padding 40%→1% | none needed scientifically; skip unless throughput-bound |
| **#311** prompt_trim 0.5 s + final_punct_dropout 0.3 | training augmentations | **PRESENT** exact doses (`run_args.yaml:6-7`) | **ABSENT as augmentation; PARTIAL by construction**: prompts always cut at fixed 5 s (`train_cpe_distill.py:173`) so mid-word cuts are in-distribution train+serve; IPA always punctuated both sides | low for caps; would matter only if serving prompts/texts leave the trained regime (they don't today) | midcut WER 1.25→0.99% teacher; 1.17→0.89% student; intact unchanged | E-B prompt-regime A/B (§7) bounds any residual effect |
| **#318** refuse unaligned manifests | `UnalignedEntry` fail-closed | NV for Nov snapshot (current vendored tree refuses; `data_gate check` already stricter on unreadable rows) | **N-A/ABSENT**: no word alignments used; independent-mate prompt contract instead (`train_cpe_distill.py:120-138`, evaluator prompt contract) — copy-prompt failure excluded by construction | none (different data contract) | 98% WER prompt-copier anecdote (motivating failure) | none |
| **#319** ignore EOS first 6 frames | serving guard `_MIN_FRAMES_BEFORE_EOS=6` | **ABSENT on serving path** (`model.generate()` no step term, vendored `model.py:302`; fleurs_eval used it) | **ABSENT** (`eval_upb_native.py:265-271` @0e369e6; `inference/upb_tts.py:171-178`) | **premature EOS only** (empty/short). Wrong direction for caps — cannot explain PV500 caps; relevant to Tamil-style 1–3-frame empties & short-text no-audio | single-word exact: en 90.8→92.3%, fr24l 33.8→46.2%; sentences unchanged | **E-C** (§7): replay saved `eos_traces.jsonl` — count first-crossing <frame 6. Zero GPU |
| **#334** end_on_pause (80 ms) | trim+fade+pad prompt before encoding | PARTIAL-opt-in, **ABSENT by default** (`fleurs_eval.py:323-325,525`) | **ABSENT** (raw first-5 s encode, `inference/upb_tts.py:78-93`; evaluator prompt prep NV beyond own loop) | onset burst / wrong first word / delayed onset; caps only indirectly if bad prompt start pushes trajectory off-manifold (hypothesis) | test only in PR; #351 bursts 145→14/2010 across pre/post voices (confounded by model change) | **E-B** (§7): inference A/B raw vs pause-ended prompts, same seeds: caps/empty/burst/first-word |
| **#344** YODAS polish + full-length prompts | data polish (weights); train students on full-prefix prompts | N-A (different languages/data; full-prefix change dropped from merged code) | **N-A by regime match**: prompts 5 s train (`train.py:94`) and serve (`upb_tts.py:29`, evaluator `--voice-sec` 5.0) — the >12 s prompt regime never occurs | upstream failure was **premature end** on long prompts — opposite class to our caps; included to prevent mis-mapping | >12 s prompt WER 21–31%→2–10%; ES 9.48→2.27% full-prompt | none, unless a serving path ever passes >5 s prompts (then E-B variant) |
| **#351** limit tests | release_checks suite + midcut/nodot eval flags | ABSENT (Nov harness measured caps/wasted/repeats gates instead — different but real) | **PARTIAL**: cap_rate/empty_rate + eos_traces exist (`eval_upb_native.py:165,266`); no end-repeat/stutter/burst/pacing/prompt-length detectors | measurement gap, not a model defect: end-repeat share of UPB PER is currently unquantified | §2 #351 table (2026-09 end-repeats 24/26/22/24 per 120) | **E-F** (§7): port detectors (pure functions) onto existing transcripts/wavs, CPU |
| **#353** re-aligned Dora (fixes #347) | same recipe, re-aligned target ends | N-A direct (no Dora); analogue = target-end alignment quality | **ABSENT-analogue**: no alignment-based target-end definition (§3.3) | end-repeat **direct** (upstream cause stated as weak stop-at-end learning from poorly aligned ends); late-stop plausible | repeats 22/90→0/90 (punctuated), 26/90→5/90 (bare); threshold/EMA/LR/stop-loss all failed | E-A + E-F first; training discriminator only after (§7 E-D) |
| **#394** keep file end if last word unaligned | `_last_word_end` conservative None | NV Nov snapshot; PRESENT in current vendored tree | ABSENT-analogue (no last-word trim to guard) | data-side premature-EOS teaching (target shorter than transcript) — only if a trim is ever introduced, the guard must come with it | unit test only | none now; required companion if E-D adopted |
| **#397** skip punct-only trailing words | spoken-word filter in `_last_word_end` | NV Nov; PRESENT current vendored | ABSENT-analogue (same as #394) | silent-tail (data): prevents #394 from disabling trim when final `»` untimed | unit test only | none now; companion to #394 |
| **Iss. #348** unpunctuated fine-tune fragility | (no upstream fix; answered by #311+#296 doses) | PRESENT-dose protection via #311 (above) | low exposure: IPA pools always carry frontend punctuation; a future punctuation-stripped pool would be exposed | premature/end-repeat fragility under regime shift only | issue text only; no numbers | none unless pool practice changes |
| **Iss. #347** final-word repetition | root-caused to distillation data ends (#353); detectors #351 | Nov D1 gates measured repeats ≤.006 on R2h — different checkpoint/regime | **unquantified** (see #351 row) | end-repeat class only; reporter + maintainer both show threshold moves do **not** fix it (−10 still 4/30, cuts 32/180) | 2026-09 22–26/90 vs 2026-04/drifting 0/30–90 | E-F quantifies UPB share before any remedy |

## 5. What the matrix rules in / out, by failure class

- **Missing EOS / caps (our headline failure):** no upstream fix targets it
  directly except through training-data end truth (#244/#353 lineage) and
  prompt regime (#334/#344, both premature-direction upstream). Upstream's
  own end-repeat investigation is the cautionary tale: their caps-adjacent
  symptom was *not* threshold-fixable and was data-caused. Our cfg=1-caps
  finding (guided logit crosses, cond-only at −6.14) similarly localizes to
  backbone state distribution, not the stop rule.
- **Premature EOS:** #319 is the only guard; UPB lacks it in both serving
  loops. Whether UPB has a premature population outside the Tamil/LoRA
  regime is answerable from existing traces (E-C) at zero GPU cost.
- **Late-stop:** November's wasted-trail measure is the UPB analogue;
  upstream trail-trim (#244) is prevention, D1 is cure. UPB today measures
  caps but the *wasted-trail distribution on non-capped items* is not in
  the standard readout — E-A/E-F should report it.
- **End-repeat:** unquantified in UPB-native (E-F). Upstream evidence says
  do not reach for threshold/stop-loss first.
- **Silent tail (data):** UPB-native targets are whole files; trailing
  silence mass per language is unmeasured (E-A). November's per-language
  trail↔cap Spearman .89 is the prior, and experiment X is the bound (§6a).

## 6. Comparisons requested

### (a) vs historical D1 EOS-head refit + E4 (`reviews/20261217_eosrepair/REPORT.md`)
- **E4 = our +1 slot, already beyond upstream.** Upstream's audio-path
  collate still lacks +1 at v4.0.1+ (§3.1); UPB-native collate has it
  unconditionally (`train.py:183`). Nothing to transfer; if anything,
  upstream would need ours. Mixed-era: E4 hook default since 2026-11-26,
  measured modest cap reduction (raw AFR .10→.07 at +1000) — a correctness
  fix, not the recovery.
- **D1 has no upstream counterpart.** Upstream never refits the head;
  their whole post-#244 EOS programme is prevention (data ends, prompt
  guards, min-frames). D1 (refit `out_eos` only on free-running CFG states,
  bias −2.8: caps .15–.20→0, wasted 2.5–3.5 s→.01–.02 s, 2/1008 truncations,
  acoustics bit-identical pre-stop) remains the strongest measured
  late-stop cure we own, and its UPB-native port
  (`experiments/r9/next/eos_dump.py` etc.) is still **NOT YET RUN**.
- **Experiment X bounds the data-only story:** correcting EOS targets on
  12% of lines (≥0.2 s shift) at +1000 steps did *not* move free-running
  caps (control .193/.090 vs corrected .242/.116 AFR raw). So even if E-A
  finds large trailing mass, X says a light-touch trim may not rescue
  caps — it does not test upstream's full-strength rule (every target cut
  to last-word+0.2 s from aligned manifests UPB doesn't have).
- ANCHOR-EOS (§28) is prevention aimed at D1's locus but anchors the
  conditioned pass only (`objective3.py:114-117`), while D1 fit the
  CFG-combined state and serving decides on the guided logit — the regime
  mismatch the December Tamil refit (TAE2) already punished once.

### (b) vs T3 / T3-C1 / T3-C2 (`reviews/20261217_night3/RECEIPT.md` §4)
T3 (fragment donor: caps 3/2 vs B3 10/13, at +0.040 PER) → C1 (full rows at
matched ⅓ seconds: caps 11) → C2 (fragments ×3 seconds: caps 5/6, PER
+0.011/+0.024). Fragment structure, not seconds, prevents caps. Mapped to
upstream mechanisms, fragments differ from full rows in exactly the
upstream-sensitive ways: (i) ~3× EOS positives per donor-second (E4's slot,
now unconditional); (ii) targets end at speech troughs — i.e. **upstream's
#244 trail-trim analogue built into the row construction**; (iii) prompt
and target are same-utterance splits (regime like upstream self-split,
unlike UPB's independent-mate default). Upstream has no fragment
experiment; the closest is #353's lesson (end alignment quality decides
stop behaviour). T3 is therefore *consistent with* the flagged §7
candidate but does not prove it: (ii) is confounded with (i) and (iii) in
the T3 design itself. The discriminator that separates them is §7 E-A+E-D,
not more fragment tuning. Note also: D1 predicts no PER cost (acoustics
untouched); T3 pays PER — they are different trades, not substitutes.

### (c) FRNAS / nasal findings (`RECEIPT.md` §3; `FINDINGS.md:398-400`)
FRNAS (0% nasal-final donor) caps 7/7 vs B3 10/13 at PER +0.012 —
nasal-final load is a **partial** (~40%) cause of caps; PT (13.8%
nasal-final) caps 12/11 like FR; inference-side nasal-final items stop no
worse on B3 (1/24 vs 2/76) → training-distribution effect on terminal
states, not per-item difficulty. Upstream has no nasal-specific finding;
the transferable lesson is locus, not content: *what occupies the final
frames of training targets shifts free-running EOS calibration* — the same
locus as D1 (head fine, backbone states drifted; Nov final-phone analysis
found a calibration offset, not a phone effect), as #353 (end alignment),
and as FRNAS (end-phone distribution). Three independent pointers to the
terminal-state distribution; none says nasal content per se is an upstream
fix candidate. Do not import any upstream "fix" for nasals — none exists.

## 7. Flagged candidate + cheapest discriminating experiments

**Flag:** the single missing upstream mechanism that could explain a large
share of our silent-tail/late-stop (and indirectly some caps) is
**target-end truth — the #244→#394→#397→#353 lineage: targets cut at
last-spoken-word end + ~0.2 s from aligned ends**. UPB-native instead
trains on whole files (`train_cpe_distill.py:170`), so the terminal slot's
predecessor frames are trailing silence of unknown mass per language —
precisely the distribution upstream's loader was built to remove, and
precisely the distribution FRNAS/T3 experiments keep perturbing.
**This is a hypothesis with a measured negative bound (exp-X), not a
conclusion.** Ordered cheapest-first; stop at the first decisive result:

| id | experiment | cost | decision rule |
|---|---|---|---|
| E-C | Replay existing `eos_traces.jsonl` (evaluator already records them): count first-over-threshold frame <6, empty outputs, and wasted-trail proxy (frames after last AUDIBLE frame needs audio+trace join) on B3 PV500 gens | CPU only | if <6-crossings ≈0 → #319 closed for caps questions (keep as premature guard candidate only). If wasted trail on non-caps is large → late-stop share quantified |
| E-A | Census trailing-silence mass in current training pools: per language, energy-end vs file-end (STIT `speech_bounds`) on worker CPU; correlate with per-language cap rates (FR/PT vs DE/ES pattern is the prior) | CPU only (worker `cpu.sh`) | if median trail ≤0.2–0.3 s everywhere → flag falsified cheaply, stop. If FR/PT pools carry ≫ DE/ES trail → proceed |
| E-F | Port #351 detectors (pure functions: end-repeat, stutter, burst, pacing) onto existing UPB transcripts/wavs | CPU only | quantifies end-repeat/onset-burst shares currently folded into PER; if end-repeat ≈0, #296/#353 applicability to UPB drops |
| E-B | Inference A/B on one checkpoint (B3@500), same panel/seeds: raw 5 s prompt vs `end_on_pause` prompt (80 ms) vs midword-trimmed prompt; caps/empty/burst/PER | small GPU (one panel × 3 arms) | isolates #334 (+#311 prompt half) at serving; upstream predicts burst/first-word changes, caps unchanged — if caps move, prompt-start state is in the causal path and §3.3's bypass matters |
| E-D1 | D1 screen on B3@500 with existing NOT-YET-RUN tools (`eos_dump`/`eos_fit_adapter`/`derive_eos_ckpt`): fit on own free-running CFG states, offline replay caps/premature, then one confirmation generation | small GPU + CPU fit | November prior: caps→~0 if locus is calibration. A clean D1 rescue would demote all data-side candidates for the *cap* share (data trim could still own silent-tail) |
| E-D | Only if E-A positive and E-D1 does not explain caps: matched 500-step continuation B3 vs B3 with targets energy-trimmed to last-audible+0.2 s (full-strength, all rows — stronger than exp-X), PV500 caps + PER + wasted trail | training spend, gated | pre-register caps+PER joint gate; exp-X negative is the alternative hypothesis to beat |

Explicitly **not** recommended: adopting upstream bucketing (efficiency
only, UPB batches are small and +1 makes it EOS-neutral), upstream
min-6 guard as a caps remedy (wrong direction; adopt only if E-C finds a
premature population, and then as a serving guard with its own gate),
upstream config/weights (different languages/data; #344/#353 are
weight releases, not code UPB can take), or upstream loader wholesale
(its self-split prompts and text-tokeniser assumptions conflict with
UPB's IPA + independent-mate contract; only the *end-trim rule* transfers).

## 8. NOT VERIFIED

- PR #244 **discussion thread** beyond the patch + v3.0.0 raw code: not
  separately fetched (patch is 52 files; mechanism claims rest on the
  merged code at v3.0.0, read directly).
- #344 YODAS v3 polish internals (filters/hours) and #353 Dora
  re-alignment procedure: not in the repos (weights-only releases);
  PR-body numbers only. The dropped-then-restored `depth_distill.yaml`
  full-prefix change: merged code does not contain it (patch 4).
- November snapshot state of the vendored africa trainer for #318/#394/
  #397 (current deployed copy has them; `run_args.yaml` proves only
  #309/#311 doses for the actual Mixed21 runs). `africa_tts_langemb` has
  no git metadata; its relationship to trainer commit `b4508ae` cited in
  `eosrepair` §9 is NV.
- Which `train_cpe_distill.py` copy served current UPB-native runs
  (local `runtime/cpe/bin` `0766ec88…` vs worker shared `6970e05f…`).
- Evaluator prompt-encoding internals beyond **`0e369e6`'s own
  `generate()` loop** (prompt latents come from a wrapper object;
  `end_on_pause` absence there is inferred, not directly read).
- Whether panel/train IPA strings always carry a final punctuation
  segment (#296 applicability) — needs E-A-style manifest count.
- Trailing-silence mass in current UPB pools (E-A not yet run) and
  end-repeat share in UPB-native PER (E-F not yet run): the §7 flag is a
  hypothesis pending exactly these.
- Upstream numbers are as stated in patches/PR bodies; none recomputed.
  #319's french_24l jump (33.8→46.2%) and #351's table are single-eval
  reports without released raw outputs.
- Worker foundation tree: `git status` cleanliness checked on dgx only;
  dgx2 verified by identical file hashes, not by status.
