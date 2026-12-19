# UPB - Neon High co-investigator consultation #7 (2026-12-17, read-only)

Independent co-investigator, NOT approver. Read-only. First line: confirm END OF INPUT + file count (4). MEASURED vs HYPOTHESIS. Verdict per question.

Context: UPB sequential acquisition W2->DE@500->ES@500 interferes (DE retention Δ+0.0372). Screens at s11 all FAIL gates: capability replay (30% replay share DE rows) Δ+0.0369; encoder freeze Δ+0.0324; replay+EOS-anchor Δ+0.0360. Regression diffuse (other subs 59%, deletions 23%, c-x subs 4%; c cell retained 0.965). Phase A gradient audit at SEQ checkpoint: backbone per-layer/subgroup cos(g_DE,g_ES) within +-0.08 everywhere (bands ~0.000-0.006), encoder_cpe -0.167, flow_net +0.122, out_eos +0.538; weight-delta cos DE-vs-ESstep +0.055. Drift path buggy (unmeasured). Owner constraints: no per-language adapters as destination; shared backbone; distinguish isolated acquisition vs consolidation; do not declare whole technique families dead from global cosines (local/norm/checkpoint dependence matters); branch-point (pre-ES) audit pending fork-extended checkpoint.
EOS prevention evidence: T3 fragment donor caps 3/2 PV, C2 matched-seconds caps 5/6 PER +0.011/+0.024, C1 full@1/3sec caps 11; upstream target-end-truth lineage absent in UPB whole-file targets; #319 min-frame guard absent in serving; D1 refit works post-hoc (see night4 receipt).

QUESTIONS
Q1 (distillation design): Compare targets for selective parent distillation in the ES step from DE parent: (a) velocity/flow matching on DE replay rows vs frozen DE parent, (b) hidden-state matching at selected layers (which? L17? L0-17 all?), (c) phonetic-content (encoder output / posterior) matching, (d) free-running rollout matching (feasible?). For each: exact loss form, rows, weight vs ES loss, expected failure mode (rigidity vs drift), cheapest screen + falsifier. Rank.
Q2 (preconditioning vs distillation order): Given backbone grad cosines ~0 at SEQ point but encoder -0.167, and encoder-freeze only -13%: does soft (I+lambda*C_DE)^-1 on L0-17 still make sense vs distillation first? What does the branch-point audit need to show to choose? Design the fork-extended branch-point audit's decision rules.
Q3 (prevention): Rank preventive arms by info/cost: (a) TRIM training targets (trailing-silence trim donor+replay), (b) #319-style serving min-frame guard, (c) prompt pause-ending (#334), (d) T3 share tuning (0.5), (e) combinations with D1. Exact arm definitions + gates (caps, premature, late, PER, retention).
Q4 (r8 scope): Minimal trainer change for the winning mechanism (exact code surface in acquire3/objective3 terms from FILE 4 context): what to implement, what to reuse (anchor machinery!), unit/smoke tests, review gates before any GPU run.
Q5 (consolidation concept): TEMPORARY isolated acquisition (e.g. LoRA/gated pack) then consolidation by merge/distill into shared backbone - is there a design here that is not per-language adapters by the back door, given locus L0-17 and merge collinearity evidence (BB-INTERP no knee)? Or is joint training + distillation strictly better?

END OF INPUT MARKER AT THE VERY END. Confirm in line 1.

===== FILE 1 night4 receipt: reviews/20261217_night4/RECEIPT.md =====
# Night-4 receipt — 2026-12-17 (EOS repair recovery + D1 screens + tool)

## Historical EOS repair (recovered verbatim)

`reviews/20261217_eosrepair/REPORT.md`. November was three interventions;
only **D1** "improved termination sensibly": refit ONLY the linear EOS
head by logistic regression on the checkpoint's own free-running
CFG-combined states (L2 1e-3 toward original head, item-balanced,
conservative audio labels, bias shift calibrated on separate split) →
Mixed21 caps .196/.149→0, wasted seconds →0.01–0.02/item, WER/CER and
contrasts unchanged. E4 (+1 EOS pad slot) was carried into UPB-native
already. D1 was never adopted beyond Mixed21 (Mixed23 trained from
unrepaired R2 raw — genealogy preserved in report).

## Upstream audit (Kyutai Pocket-TTS)

`reviews/20261217_upstream/REPORT.md`: foundation tree on workers is
current (9c26eb08, v4.0.1) but UPB serving bypasses most fixes (#319
min-6-frames guard absent in pinned evaluator + inference, #334 prompt
pause-end bypassed). Mixed21 actually shipped #309 bucketing + #311
robustness. Single missing-upstream candidate flagged: target-end-truth
lineage (#244→#394/#397→#353) absent in UPB whole-file targets.

## D1 screens on UPB-native (this session)

| checkpoint | fit regimes | PV caps | target PER Δ | verdict |
|---|---|---|---|---|
| B3@500 v1 (PV only) | PV | 10→0 | FR +0.121 ✗ | regime failure |
| B3@500 v2 (PV+FR, hard negs) | PV+FR | 10→0 | FR +0.0035 ✓ | PASS |
| PTACQ@500 | PV+PT | 12→0 | PT +0.005 ✓ / FR(unseen) +0.13 ✗ | scope failure |
| DEACQ@500 (healthy ctrl) | PV+DE | 1→0 | DE +0.042, PV +0.037 ✗ | HARM |
| T3C2@500 | PV+FR | 5→0 | FR +0.0055 ✓ | PASS |

Selection bias is severe (PV labelled share: hi/xh 5%, yo 16% vs it 89%)
and is now reported per language by the tool. Offline replay screens
agree with free-running outcomes in all five cases.

## Official tool (eos_repair.py)

`experiments/prosody/eos_repair.py` — diagnose/fit/validate/export/pipeline
with fail-closed gates (Neon #6a fixes applied; #6b review pending at
close). Diagnose-first is mandatory: the DE control proves refit harms
healthy checkpoints. Coverage contract (covered/unvalidated languages,
held-out guardrail, duration range, two-stage export label) encoded.
Deployed symmetric (sha 3470929d… both workers); status Experimental
pending Neon #6b + worker pipeline smoke on a fresh checkpoint.

## Pocket Duplex interface

Verified independently (subagent, `reviews/20261217_duplex/REPORT.md`):
sw-KE <unk> does NOT affect any UPB historical class (external ASR path;
UPB inventories 0 unknown symbols). One latent gap: evaluator does not
surface hybrid unknown_symbol counts — hardening noted for tooling.

## Also this session

SEQ preservation screen (capability replay / encoder freeze / EOS anchor
all fail gates), dose×content attribution (FRNAS caps 7/7, PT caps 11/12,
T3 structure proven), PT anchor-transfer falsified at Stage-1 @100
(−0.006 ns), PT nasal cell INCONCLUSIVE, Tamil held (floor invalid).
Details in night-3 receipt + §§33–42 of SUPERVISED_TRACK.

## Not verified

- Neon #6b verdict on tool gates/tests (running at close).
- Full pipeline (dump→export) execution via the official tool on a fresh
  checkpoint; repeat-repair accumulation across generations.
- D1 validity beyond cfg=2 serving (valid_for enforced in export).

===== FILE 2 upstream audit: reviews/20261217_upstream/REPORT.md =====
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
  `mo
===== FILE 3 Phase A subgroup summary: coordinator measurement 2026-12-17 =====
Phase A at SEQDEESR-S11 checkpoint (branch point NOT measured; fork-extended DE checkpoint pending):
Bands DE_all-ES_all cos: L0_5 +0.001, L6_11 -0.008, L12_17 +0.006, L18_23 +0.001. DE_cx-ES_all: -0.044/+0.006/+0.012/-0.009.
Subgroups |cos|>0.08: encoder_cpe -0.167 (DEcx-ESr -0.105), flow_net +0.122, other_backbone +0.202 (DEcx-ESr -0.238), out_eos +0.538. Backbone attn/mlp subgroups all within +-0.08 (55 groups, 4 exceed).
Gradient norms: DE_cx encoder norm ratio vs ES_r 2.49x; backbone ratios 1.15-1.58.
Activation drift: BUGGY (all-zero) - unmeasured.
SEQENC falsifier: encoder freeze cuts DE loss only 13% despite encoder conflict.
===== FILE 4 current trainer loss surface: upbn/objective3.py (anchor/loss excerpts) =====
"""Corrected training objective and instrumentation (recipe revision 3).

The trainers of revision 2 (`train.py`, `acquire.py`) are kept unchanged: every result recorded before 2026-12-10
was produced by them. This module holds the corrections verified on 2026-12-10
(`reviews/20261210_neon_training_review/VERIFICATION.md`); revision-3 entry points import from here.

1. Fixed loss weight. The flow objective carries a learned log-variance network (`model.flow.w_s_t`) that is zero
   in the released base model and was trained inside the backbone group: one scalar drifting linearly, lowering
   every logged loss and dominating the clipped gradient norm. `fix_flow_weight` replaces it by a constant
   REFERENCE_LOGVAR = 0.0 (weight exp(0) = 1, i.e. the objective of the base model at its released state). The
   module keeps its tensors as buffers under the same names, so checkpoints of both revisions load each other
   strictly; the stored values are inert. It has no parameters: it cannot enter an optimiser, a clipped group or
   an EMA.
2. Separate terms. `native_loss3` returns the unweighted per-dimension flow_diag and flow_distill errors and the
   EOS loss separately (flow_distill is None on the steps where the objective skips it).
3. Contrast pass. `contrast_terms3` encodes the true and the twin text under the SAME dropout draws (language,
   interaction, unknown-symbol), the same voice-dropout decision, the same noise and the same flow time, and uses
   the instantaneous flow_diag error only: no gradient of the margin goes through the self-distillation term.
   An optional frame selection restricts the margin to the frames where the two texts change the conditioning
   most (top fraction of ||z_true - z_twin|| per row, detached).
4. Function-space anchor. `anchor_terms` keeps the student's conditioning vector and EOS logit on selected rows
   close to those of a frozen copy of the parent under identical inputs and dropout draws.
5. `grad_report` gives the gradient norm per parameter group and the clipping decision, for telemetry.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

REFERENCE_LOGVAR = 0.0
RECIPE_REVISION = 3


class FixedLogVar(nn.Module):
    """Constant log-variance in place of the learned network; same state-dict keys, no parameters."""

    def __init__(self, old: nn.Module, value: float = REFERENCE_LOGVAR):
        super().__init__()
        self.value = float(value)
        for module in old.modules():                           # any depth: no parameter of the old network survives
            holder = self if module is old else module         # tensors held by the old module itself move here
            for pname in list(module._parameters):
                t = module._parameters.pop(pname)
                if t is not None:
                    holder.register_buffer(pname, t.detach().clone())
        for pname, t in list(old._buffers.items()):
            if t is not None and pname not in self._buffers:
                self.register_buffer(pname, t)
        for name, child in old.named_children():
            self.add_module(name, child)

    def forward(self, input: torch.Tensor, *rest: torch.Tensor) -> torch.Tensor:  # noqa: A002
        return input.new_full((*input.shape[:-1], 1), self.value)


def fix_flow_weight(model, value: float = REFERENCE_LOGVAR) -> dict:
    """Replace the learned loss weight of `model.flow` by a constant. Idempotent. Returns what was found."""
...
    out = fl.out_norm(fl.transformer(x, model_state=None))
    if fl.z_proj is not None:
        out = fl.z_proj(out)
    idx = prefix[:, None] + torch.arange(T_audio, device=out.device)[None, :]
    return out.gather(1, idx[:, :, None].expand(-1, -1, out.shape[-1]))


def _eos_loss(fl, z: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    shifted = torch.cat([mask[:, :1], mask[:, :-1]], dim=1)
    is_eos = ~mask
    is_eos[:, 0] = False
    logits = fl.out_eos(z).squeeze(-1)
    loss = ((is_eos * F.softplus(-logits) + (~is_eos) * F.softplus(logits)) * shifted).sum() / shifted.sum().clamp_min(1)
    return loss, logits


def native_loss3(model, enc, batch, *, assemble, text_dropout=0.0, voice_dropout=0.0, fbm=1, eos_weight=0.1,
                 force_null=False, history_noise=0.0, anchor=None, voice_dropout_rows=None):
    """The revision-2 objective with a fixed loss weight expected on the model, its terms reported separately,
    optional noise on the teacher-forced audio history (inputs only, targets clean) and an optional function-space
    anchor: anchor = {"model": frozen, "enc": frozen, "rows": bool (B,), "z_weight": w, "eos_weight": w}.
    `voice_dropout_rows` (B,) gives each row its own voice-dropout probability (donor rows against replay rows); it
    consumes the same random draw as the scalar whenever the scalar would draw, and one draw when only the per-row
    probabilities are non-zero.

    The anchor (docs/SUPERVISED_TRACK.md section 28, ANCHOR-EOS) runs the frozen parent on the SAME inputs and the
    SAME dropout draws (the teacher pass restores both RNG snapshots, so it never shifts the student's stream) and
    adds z_weight * anchor_z + eos_weight * anchor_eos on the selected rows only; either weight may be 0 (EOS-only
    anchoring leaves the z term computed but unweighted). LIMIT: there is no separate unconditional/CFG pass in this
    trainer -- `force_null` exists here but no training caller uses it, and the serving-time guided combination
    (cfg in experiments/nc1/run.sh generation) is NOT anchored; only the single conditioned pass, with its per-row
    random text/voice dropouts shared with the teacher, is matched. With the anchor active the metrics carry
    `anchor_eos_ratio` = anchor_eos / (eos_weight * eos), the section-28 lambda-calibration audit ratio (0 when the
    denominator is 0); with no anchor the returned dict and total are exactly as before."""
    from functools import partial

    fl = model.flow_lm
    normalized = (batch["latents"] - fl.emb_mean) / fl.emb_std
    B, T, _ = normalized.shape
    enc_rng = rng_snapshot(normalized.device)
    text_emb = enc(batch["pack"])
    if force_null:
        keep_text = keep_voice = torch.zeros(B, dtype=torch.bool)
    else:
        keep_text = torch.rand(B) >= text_dropout if text_dropout > 0 else torch.ones(B, dtype=torch.bool)
        if voice_dropout_rows is not None and (voice_dropout > 0 or bool((voice_dropout_rows > 0).any())):
            keep_voice = torch.rand(B) >= voice_dropout_rows.to(torch.float32).cpu()
        else:
            keep_voice = torch.rand(B) >= voice_dropout if voice_dropout > 0 else torch.ones(B, dtype=torch.bool)
    history = normalized
    if history_noise > 0 and model.training:
        history = normalized + history_noise * torch.randn_like(normalized) * batch["mask"].unsqueeze(-1)
    lens, voice, vframes = batch["pack"]["lengths"], batch["voice"], batch["voice_frames"]
    body_rng = rng_snapshot(normalized.device)                 # for the anchor teacher: same draws in the backbone too
    x, prefix = assemble(fl, history, text_emb, lens, voice, vframes, keep_text, keep_voice)
    z = _backbone_z(fl, x, prefix, T)
    mask = batch["mask"]
    eos_loss, eos_logits = _eos_loss(fl, z, mask)
    sel_z, target = z[mask].float(), normalized[mask].float()
    if fbm > 1:
        sel_z, target = sel_z.repeat(fbm, 1), target.repeat(fbm, 1)
    vec, metrics, _ = model.flow.loss(partial(fl.flow_net, sel_z), torch.randn_like(target), target)
    flow_loss = vec.mean()
    total = flow_loss + eos_weight * eos_loss
    dim = target.shape[-1]
    out = {"flow": float(flow_loss.detach()), "eos": float(eos_loss.detach()),
           "flow_diag": float(metrics["flow_diag"].detach()) / dim,
           "flow_distill": float(metrics["flow_distill"].detach()) / dim if "flow_distill" in metrics else None,
           "dropped_text": int((~keep_text).sum()), "dropped_voice": int((~keep_voice).sum())}
    if anchor is not None and bool(anchor["rows"].any()):
        after = rng_snapshot(normalized.device)
        with torch.no_grad():
            rng_restore(enc_rng)                               # the frozen encoder sees the same dropout draws
            t_emb = anchor["enc"](batch["pack"])
            rng_restore(body_rng)                              # and the same draws in the backbone, if it has any
            tx, tprefix = assemble(anchor["model"].flow_lm, history, t_emb, lens, voice, vframes, keep_text, keep_voice)
            tz = _backbone_z(anchor["model"].flow_lm, tx, tprefix, T)
            t_logits = anchor["model"].flow_lm.out_eos(tz).squeeze(-1)
        rng_restore(after)
        a_z, a_eos = anchor_terms(z, tz, eos_logits, t_logits, mask, anchor["rows"].to(mask.device))
        total = total + anchor["eos_weight"] * a_eos
        if anchor["z_weight"] > 0:                              # never attach 0.0 * a_z to the graph (section-28 EOS-only mode)
            total = total + anchor["z_weight"] * a_z
        denom = eos_weight * float(eos_loss.detach())          # section 28: ratios of the anchor EOS term to the weighted native EOS BCE
        out.update({"anchor_z": float(a_z.detach()), "anchor_eos": float(a_eos.detach()),
                    "anchor_eos_ratio": float(a_eos.detach()) / denom if denom > 0 else 0.0,
                    "anchor_eos_weighted_ratio": anchor["eos_weight"] * float(a_eos.detach()) / denom if denom > 0 else 0.0})
    out["total"] = float(total.detach())
    return total, out


def anchor_terms(z, tz, eos_logits, t_logits, mask, rows):
    """Mean squared distance to the frozen parent on the valid audio frames of the selected rows: conditioning
    vector (per dimension, relative to the parent's mean square so the weight is scale-free) and EOS logit
    (every slot that carries an EOS target, i.e. the valid frames and the terminal slot). The two terms are
    independent: with z_weight = 0 (section 28 EOS-only anchoring) the EOS term above is unchanged by any z
    distance, and slots outside the selected rows or outside the shifted EOS mask contribute nothing."""
    m = (mask & rows[:, None]).unsqueeze(-1).float()
    n = m.sum().clamp_min(1)
    scale = (tz.float().square().mean(-1, keepdim=True) * m).sum() / n
    a_z = ((z.float() - tz.float()).square().mean(-1, keepdim=True) * m).sum() / n / scale.clamp_min(1e-8)
    shifted = torch.cat([mask[:, :1], mask[:, :-1]], dim=1)
    e = (shifted & rows[:, None]).float()
    a_eos = ((eos_logits.float() - t_logits.float()).square() * e).sum() / e.sum().clamp_min(1)
    return a_z, a_eos


def flow_diag_frames(model, z_sel: torch.Tensor, target: torch.Tensor, noise: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """Instantaneous flow-matching error per frame (mean over latent dimensions), at given noise and time."""
    x_t = t * target + (1 - t) * noise
    pred = model.flow_lm.flow_net(z_sel, t, t, x_t)
    return (pred - (target - noise)).square().mean(-1)


def frame_selection(z_true: torch.Tensor, z_twin: torch.Tensor, mask: torch.Tensor, frac: float) -> torch.Tensor:

END OF INPUT
