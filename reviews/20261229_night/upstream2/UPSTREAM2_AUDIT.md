# Upstream extension 2 — timestamped fork, issue #66, newest trainer vs UPB

**Date:** 2026-12-29 (Mac-only: GitHub primary sources + clones + this checkout; no SSH, no GPU, no model run).
**Ownership:** only `reviews/20261229_night/upstream2/`. Companion code-level file: `fork_mechanism.md`.
**Relation to prior audit:** extends `../upstream/UPSTREAM_AUDIT.md` (2026-12-29,
UPB @ `499618b4`, upstream v4.0.2) — read first, **not repeated**. This file
adds only: (a) the timestamped fork, (b) issue #66/PR #280 + a fresh
EOS/silence/timestamp scan, (c) trainer changes/confirmations since that audit
including two items it marked UNVERIFIED, (d) the NeuTTS summary. Where this
file and the prior audit disagree, §1 says so explicitly.

**Revisions pinned**

- UPB checkout HEAD `4d04dd17478153069687bf4460d108cf124ba0c8`. Local SHA-256:
  `upbn/train.py 08e8bc07…` (unchanged from prior audit),
  `upbn/objective3.py f4cd6b28…` and `upbn/acquire3.py 0a3aaee0…`
  (**changed** since `499618b4` — guided-EOS, §3.2).
- Fork: `dpm63/pocket-tts-timestamped` @ `dd0beb98de56fc56f516113a23279a6be937a85c`
  (v1.5.0, 2026-12-22 read from commit; pushed 2026-12-28), shallow clone
  `/tmp/upb_ts_fork/repo`.
- Upstream: `kyutai-labs/pocket-tts` `main` @ `cf3c1807c2d78b9776cb99c77f4186665a07041f`
  (2026-12-28). Latest release still **v4.0.2** (`5d508ed…`, 2026-12-28);
  post-v4.0.2 commits touch only `training/modules/muon.py`, the local align
  script (#491), tests, and Rust version (compare API, `MEASURED`). Trainer
  facts below are therefore also v4.0.2 facts.

**UPB failure baseline for plausibility judgements** (coordinator-provided
this pass, not re-measured here): terminal-trail p90 ≈ 6–7 s, cap rate
≈ 5–7%, Yoruba (`yo`) catastrophic. These are worse than the prior audit's
96-pack numbers (19.8% excess silence, caps8 2.26%) — presumably a different /
newer battery. Rankings below use the provided baseline; magnitudes from the
prior audit are not carried over.

## 0. Head findings

1. **The timestamped fork is a causal, read-only attention readout — not an
   aligner and not a fix for anything.** Per generated frame it softmaxes
   2–5 searched heads' queries over text keys only, maps tokens→word units,
   and runs a monotonic FSM gated by decoded-audio voicing. No new parameters,
   <0.1% FLOPs, ~0.05 ms/frame capture-only on this Mac (synthetic probe).
   It cannot influence EOS/latents/audio. **For UPB its value is diagnostic**,
   not therapeutic: a causal per-word clock during generation — including,
   potentially, an online wasted-trail measure (last-word close frame vs
   stop frame). It does **not** port as-is: UPB serves CFG=2 with IPA-segment
   conditioning, the fork serves single-pass SentencePiece text; both the
   capture site (cond row only) and the token→unit mapping (encoder segments,
   not tokenizer offsets) and the head search itself must be redone for UPB
   checkpoints (§2.3). License of the fork code is MIT, byte-identical to
   upstream's `LICENSE` (`MEASURED`).
2. **Issue #66 ("Word-level timestamps") was closed 2026-09-03 as done-via-fork,
   with no upstream merge.** The implementing PR #280 (dpm63, 2026-09-01) was
   closed unmerged 2026-09-02; maintainer gabrieldemarmiesse closed #66 pointing
   at the standalone fork. Upstream `main` today has **no timestamp code**
   (`MEASURED`, normalized diff). So "upstream timestamps" = adopt the fork's
   mechanism (MIT), not wait for upstream.
3. **Newest upstream trainer = prior audit's trainer, plus primary-source
   confirmation of the RL stage it had only secondarily.** EOS loss, shifted
   mask, target-end trim (`TRAIL_SEC=0.2`), audio/latent paths, bucketing
   default 5, distill-with-frozen-heads — all byte-for-byte the mechanisms
   already tabled (`MEASURED` on `cf3c180`). Newly verified from source:
   Gaussian-Z GRPO (#453/#456) and ReFL (`training/rl/refl.py`) **both freeze
   `flow_net` and `out_eos`** in the distillation setup they require, and
   roll out free-running generations (no-EOS rows get no reward / are dropped).
   Upstream's current fine-tuning stance really is "never move the EOS head;
   move backbone state (guided distillation, RL anchor) or fix data ends."
4. **One UPB-side change since the prior audit matters:** `objective3.py` now
   contains guided-EOS supervision (default **off**, `guided_weight=0.0`) —
   BCE on exactly the serving logit `out_eos(z_null + cfg·(z_cond−z_null))`.
   The prior audit's D3 ("UPB trains no guided pass in any objective") is now
   **stale as a code statement**; it remains true for any run that didn't turn
   the flag on. This is the upstream-distillation idea implemented UPB-side in
   EOS-head space rather than backbone-z space (§3.2, D3 update).
5. **Nothing in the newest upstream trainer explains the provided baseline
   (trail p90 6–7 s, caps 5–7%, yo catastrophic) better than the prior audit's
   ranking.** D1 (target-end truth) still first, D3 (CFG-guided EOS) second
   and now actionable in-code, D11-new (no free-running reward/rollout term
   UPB-side) is the only genuinely new divergence row — plausibility as an
   *amplifier-remover*, untested form in UPB. The fork contributes measurement,
   not a mechanism fix (§3.3).
6. **Issue scan found no new upstream EOS/silence fix beyond the prior audit's
   list.** Relevant open items remain #113 (max-length-without-EOS, stale-voice
   cause suggested), #6/#242 (in-text pauses, PR open/draft), #347 (end repeats,
   already known). New since prior audit: #490/#491 local forced-alignment
   duration (aligner tooling, not serving), #369 (config EOS threshold default,
   already in main).

## 1. Corrections/updates to the prior audit

| # | Prior audit statement | Update (evidence) |
|---|---|---|
| U1 | §8.6: "#459 Gaussian-Z RL primary page (frozen-EOS claim currently secondary)". | **Resolved primary-source.** `training/rl/gaussian_z_rl.py`, `training/args.py:111-139,299-304`, `training/modules/builders.py:118-119` on `cf3c180`: RL requires a distillation setup (`distill_cfg_coef>0`); `attach_distillation` does `disable_grad(flow_lm.flow_net)` and `disable_grad(flow_lm.out_eos)`. Claim confirmed from code, not search snippets. |
| U2 | D3: "UPB trains no guided pass in any objective" (@499618b4). | **Stale.** `upbn/objective3.py:135-203` (guided-EOS, 2026-12-28) + `upbn/acquire3.py:151-156,420-423` flags, default `guided_eos_weight=0.0`. Anchor z/EOS still conditioned-only (`objective3.py:128-130` limit text unchanged). |
| U3 | §2 context/#280 absent (fork known only as README link). | **Added.** #66 closed-via-fork; PR #280 closed unmerged; fork mechanism audited (§2, companion file). Upstream main has no timestamps. |
| U4 | "Upstream main post-v4.0.2" horizon open-ended. | **Pinned:** main `cf3c180` differs from v4.0.2 only in muon/align-script/Rust-version. No trainer drift to re-audit. |
| U5 | §5.6 RL described from secondary sources ("Gaussian-Z GRPO, PR #459"). | **Superseded by §3.2 D11** with primary file:line. (PR numbers #453/#456 per search API; the #459 numbering in the prior audit was not re-verified — cite code, not the PR number.) |

Everything else in the prior audit (D1–D10, §2 PR table, corrections C1–C7)
was spot-re-verified against `cf3c180` where this pass re-read the files
(loader, model, args, encode) and stands.

## 2. Timestamped fork + issue #66

Full code detail: `fork_mechanism.md`. Summary verdicts here.

### 2.1 Issue #66 record (`MEASURED` via `gh`, 2026-12-29)

- **#66 "Word-level timestamps"** — opened 2026-01-19 by vvolhejn (contributor),
  label `enhancement`, **closed 2026-09-03**. Body: track interest in
  word-level timestamps "when was each word of the input said?"; Pocket has
  none natively; would integrate an extraction pipeline if interest is
  significant. References Kyutai TTS 1.6B timestamps and issue #37 (visemes).
- **Community demand comments:** alexboone29 (2026-02-20, needs it, rejects
  post-processing overhead on-device), gabrielcsapo (Whisper post-hoc sync
  works, memory juggling), damageboy, leonaaardob (2026-06-20, voice cloning
  needs timestamps).
- **Maintainer/contributor position:** vvolhejn (2026-06-22): unlikely to be
  prioritized; would welcome a PR but warns it is "definitely a research
  project", suggesting whisper-timestamped-style attention inspection adapted
  to a decoder-only model. gabrieldemarmiesse (collaborator, 2026-09-03,
  closing): fork added to README, "We can consider this issue done then."
- **Linked PR:** cross-reference timeline shows **PR #280 "Implement word-level
  timestamps"** by dpm63 (created 2026-09-01, **closed 2026-09-02, not merged**).
  Its body is the design record: searched heads attend to current/next word;
  RMS −60 dB silence gate disambiguates; alternatives (argmax jump, any-future
  dominates) rejected; per-head MAE vs CrisperWhisper 2.0 small **as reported
  in the PR** (e.g. English 2026-04 L3H8: 44.5 ms, 552 samples); stated
  limitation that streaming==non-streaming algorithm leaves DTW accuracy on
  the table; overhead claim +0.8 ms first frame / +0.2 ms subsequent on
  i5-12400F (author-reported).
- **No upstream fix exists to port.** Upstream `main` `cf3c180` contains no
  timestamp module, config field, or API (`MEASURED`, normalized diff + grep).

### 2.2 Fork mechanism verdict (one line each; detail in companion file)

| Question | Verdict |
|---|---|
| How extracted? | Searched backbone attention heads, read out per frame — no separate model, no forced alignment, no ASR. Softmax over text keys only, tokens→units overlap mapping, head-averaged. |
| Causal during generation? | **Yes, with decoder lag.** Scores use query *t* vs keys ≤*t*; monotonic FSM, ≤1 word advance/frame, never revised. Events emit from the decoder thread per decoded 80 ms frame, so wall-clock lags generation by queue/batch, not by lookahead. Non-streaming API uses the identical causal algorithm. |
| Realized speech or expected alignment? | **Hybrid, attention-led.** Times are frame indices on the realized decoded audio and opening requires a voiced frame; word *identity* is the attention pointer. Skipped/mispronounced words with normal attention movement are timed by the plan, not the sound; never-opened words are absent. Fork's own Rust README: "not proof that every word was pronounced". |
| Word/char? | Words (plus punctuation units internally). **No character timestamps.** |
| KV-cache/streaming? | Compatible by construction: re-reads existing KV keys post-SDPA, prefill ignored, per-chunk alignments with time re-basing, teacher-forced continuation handled (prev chunk = untimed context). |
| CFG interaction? | **Fork has no CFG serving at all** (single conditioned pass; grep `MEASURED`). Capture returns batch row 0 and slices one text span for all rows — incompatible as-is with UPB's 2-row CFG batch (§2.3). |
| Cost? | 0 params. ≈7.6k MACs/frame (<0.1% of backbone) at chunk cap. Capture-only probe 0.05 ms/frame (2 heads, Mac). PR-reported end-to-end +0.2 ms/frame unverified here. |
| Accuracy? | Fork-reported vs CrisperWhisper-2.0-medium: MAE 38–72 ms, skip 0–0.16% across 28 checkpoints (1,500/500-sample protocols). **Not reproduced** (no weights run). |
| License? | Code: **MIT**, `LICENSE` byte-identical to upstream (`MEASURED`). Weights/voices: separate upstream/HF terms, not audited here. |

### 2.3 What porting to UPB would actually require (gaps, `HYPOTHESIS` effort)

1. **Conditioning mismatch (the big one).** Fork mapping assumes conditioner
   tokens at known KV offsets (`tts_model.py:1153-1162` + tokenizer offset
   mapping, `text.py:185-265`). UPB serving conditions on encoder embeddings
   of IPA segments (`factorial_branch_gen.py:176-181`: `cpe.encode_texts([ipa])`
   → `t_emb` rows), right-aligned with the null row (`:183-194`). A UPB port
   needs segment→word mapping from the encoder pack (`features/seg_ids`
   small ints UPB-side) instead of SentencePiece offsets — doable, but it is
   new code, and "word" for UPB diagnostics is arguably the IPA segment group.
2. **CFG batch.** `finish_frame` returns row 0 (`alignment.py:114`) and the
   text slice is row-independent. In UPB's batch row 0 *is* cond, but its text
   starts at `width − n_seg` offset due to right alignment, and the null row
   would be sliced at meaningless positions (wasted compute, garbage scores,
   fortunately discarded). Port = capture cond row only, per-row `text_start`
   from the pad lengths (`factorial_branch_gen.py:191-194` already computes them).
3. **Head search per checkpoint/language.** Fork heads are per-checkpoint YAML
   constants found against CrisperWhisper references (`scripts/timestamp_eval/`).
   UPB's backbone is fine-tuned multilingual IPA — aligning heads may differ
   or not exist for some languages (yo included). Search cost = one
   instrumented generation sweep per checkpoint with a reference aligner;
   UPB already records per-layer mean-head attention (`factorial_branch_gen.py:111-132,224`)
   but **averaged over heads** — head identity, the thing the fork needs, is
   exactly what that recording discards.
4. **Training-time teachers-stats path:** `capture_attention` no-ops for
   seq>1 queries (`alignment.py:67-68`), so there is no teacher-forced
   timestamp readout without new code. UPB's stateless training transformer
   (`model_state=None`) would need its own capture path if labelled timings
   from reference audio were wanted.

**Diagnostic value if ported:** online last-word-close vs stop-frame gap =
wasted terminal trail measured during generation, per item, without ASR —
directly relevant to the provided baseline (trail p90 6–7 s). Caveat from
§2.2: with attention-led timing, a *silent tail after the last word* is
precisely the case where heads likely sit on the last word/next-word
boundary ambiguously; the final-word silence-close rule
(`alignment.py:179`) or `finish(audio_end)` (`:201`) may just echo the EOS
decision. Whether the fork clock detects UPB tails or merely restates them
is an empirical question — `HYPOTHESIS`, cheapest test = head-search +
capture on existing capped generations (CPU replay of recorded traces is
impossible: traces store mean-head masses, not per-head scores; needs one
new instrumented generation pass on a worker).

### 2.4 Fresh issue/PR scan (EOS / silence / termination / timestamps / duration)

`MEASURED` via `gh api search/issues` (repo-wide, 25/page) + `gh issue/pr view`
for the items below, 2026-12-29. Only items not already disposed of in the
prior audit are listed in full; known items (#347, #393, #319, #334, #394,
#397, #353) are not repeated.

| # | Title · state | Relevance |
|---|---|---|
| #113 | "Generation stops mid-sentence with 'Maximum generation length reached without EOS'" · **open** | Reporter: specific inputs hit max-length warning, final word skipped. Maintainer asks for real-world trigger; follow-up commenter traces his case to a **stale 1.x voice safetensors on 2.0** (recreated export fixes it). No maintainer fix/code change. Consistent with prior audit's "weights/state, not stop rule" pattern; no new mechanism. |
| #6 / PR #242 | "Adding silence in the text input to generate pauses" (issue, open) / "Add pause support via [pause] and SSML `<break>`" (PR #242, **open draft**) | Draft PR implements in-text silence tokens (0.25–10 s clamped) closing #6. Not merged; serving-text feature, no EOS interaction claimed. Fork README still lists #6 as unsupported. |
| #369 | "Config default for the EOS threshold (default_eos_threshold)" · closed PR | Already reflected in main (`utils/config.py:161-163` default −4.0). No change since prior audit. |
| #453 / #456 | Gaussian-Z RL PRs · closed | Primary-sourced in §3.2/D11. (Prior audit's "#459" number unverified; code is the cite.) |
| #490 / #491 | "Local forced alignment reads the entire chapter…" (issue, closed) / "Respect the first utterance's duration during local forced alignment" (PR, merged post-v4.0.2) | Aligner tooling (`training/scripts/align_data.py`) duration handling. Training-data preparation only; no serving/EOS effect. Noted because it is the only post-v4.0.2 training-tree change besides muon. |
| #280 | "Implement word-level timestamps" · closed unmerged | §2.1. The fork's upstream PR; superseded by standalone fork. |
| #37 | "Is it possible to get viseme outputs?" · open | Cross-referenced from #66; untouched. |

No issue or PR found in this scan proposing timestamp-based stopping,
attention-based termination, or a terminal-silence remedy beyond the prior
audit's set. (Search terms: EOS, silence, termination, timestamp, duration,
trailing, pause; the final `"without EOS"` query was terminated mid-run after
#113 was already captured via the EOS query — recorded as incomplete, low risk.)

## 3. Newest upstream trainer vs UPB trainer + serving

Files re-read this pass at the pins above: upstream `training/modules/model.py`
(310 lines), `training/dataloader/loader.py`, `training/dataloader/encode.py`,
`training/args.py`, `training/modules/builders.py`, `training/rl/*.py`,
`training/reward/whisper_wer.py`; UPB `upbn/train.py`, `upbn/objective3.py`,
`upbn/acquire3.py`, `reviews/20261229_night/stage0/factorial_branch_gen.py`
(recording loop mirrors serving; EOS on guided z at `:209,216,225-231`,
threshold/countdown/max_frames from the evaluator contract).

### 3.1 Confirmations (unchanged from prior audit, re-read on `cf3c180`)

- EOS loss identical formula/weight: upstream `model.py:124-131,151`
  (`eos_loss_weight` default 0.1, `args.py:177`) = UPB `train.py:249-259` =
  `objective3.py:96-102,176-184`.
- Target-end trim: upstream `loader.py:109,190-198,211-214,239-246`
  (last-word + 0.2 s, both audio and latent paths; unaligned-last-word keeps
  file end, `:130-143`) vs UPB whole-file targets (prior audit D1; UPB code
  unchanged in this respect).
- Padding/terminal slot: upstream `encode.py` pads to batch-max `T`, no +1
  (longest row lacks a positive) vs UPB unconditional +1 (`train.py:183`).
- Flow: LSD/flow-matching on valid frames only, `flow_batch_multiplier=1`
  default upstream now (`args.py:176`; prior audit noted FBM 4 in some UPB
  arms — UPB `train.py:73` default 4, `objective3.py` fbm param). No EOS
  consequence identified.
- Trainer `generate()`: CFG-combined z, EOS threshold −1.0, countdown 1,
  firing frame excluded (`model.py:220-221,278,294-310`) — UPB serving loop
  matches (`factorial_branch_gen.py:209,225-232`). Public serving differs
  (−4.0, kept tail frames, 6-frame minimum) as prior audit D2/D4.
- Distillation: student regresses teacher's **guidance-combined** z
  (`model.py:111-122,166-175`, `distill_cfg_coef`, `args.py:215`), heads
  frozen (`builders.py:118-119`), teacher-cache variant (#402) drops the live
  teacher after seeding. UPB has no equivalent backbone-z distillation target.

### 3.2 Updates since prior audit

**Guided-EOS now exists UPB-side (default off).** `objective3.py:135-146,188-203`:
with `guided_weight>0`, a null pass (text+voice dropped) runs on the same
teacher-forced history under restored RNG, and BCE is applied to
`out_eos(z_null + guided_cfg·(z_cond − z_null))` on fully-conditioned rows —
docs verified against the serving loop. Flags: `acquire3.py:151-156`
(`--guided-eos-weight` default 0.0, `--guided-cfg` default 2.0), resume-locked
(`:71-72`). Differences vs upstream's approach: upstream supervises the
*guided backbone state* (z-space MSE, EOS head frozen, `model.py:172-175`);
UPB's new term supervises the *guided EOS logit* directly (head + both
branches get gradients). Neither was run at scale in evidence available here;
which form moves caps is `UNVERIFIED` — the prior audit's P1/guided-anchor
designs in `reviews/20261228_eos2/` remain the discriminator.

**Reward/RL stage, primary-source (new row D11).** Two distinct mechanisms:

- *Gaussian-Z GRPO* (`training/rl/gaussian_z_rl.py:1-22,111-206`): roll out
  `group=64` free-running generations per text/voice feeding `z + σ·ε` to the
  **frozen** sampler head; reward = −Whisper WER (`reward/whisper_wer.py:1-44`,
  English-only normalizer, empty transcript = full error); group-standardized
  advantages; one teacher-forced pass with gradients gives the score-function
  surrogate `-A·(ε·z)/σ`; plus an anchor MSE to the frozen teacher's
  guidance-combined z on every rolled row. Rollouts hitting `max_sec=20` s
  without EOS are counted (`rl_no_eos`) and — because their frames still enter
  `lens`/`keep` if ≥ MIN_FRAMES — can enter the anchor term but rewardless
  rows get no policy gradient beyond group standardization. Requires
  distillation setup (`args.py:299-304`): live teacher, `distill_cfg_coef>0`,
  heads frozen. Optional weight-noise exploration (#454) perturbs backbone
  Linears per rollout instead of z.
- *ReFL/DRaFT* (`training/rl/refl.py:1-97`): rollout without gradients, then
  teacher-forced backbone + re-applied sampler on the rollout's own noise →
  frozen Mimi → differentiable UTMOS and wav2vec2-CTC rewards
  (`reward/utmos_ctc.py`); rows emitting no EOS in time are excluded
  (`ok`, `:58,66-70`), length ratio logged. Also mutually exclusive with
  Gaussian-Z RL (`args.py:299-302`).

Neither touches `out_eos` gradients (frozen in distill setup; ReFL's backbone
pass is conditioned, `cfg_dropout=False`, and its loss has no EOS term).
UPB-side equivalents: **none** — UPB training is purely teacher-forced
(`native_loss3`, `objective3.py:105ff`) with optional `history_noise`
(default 0, `acquire3.py` parse) as the only off-manifold mitigation, plus the
new guided-EOS term above. Twin/anchor terms are retention devices, not
free-running reward rollouts.

### 3.3 Updated divergence table (D1–D10 carried, D11 new; judged vs provided baseline)

Plausibility = expected share of trail-p90 6–7 s / caps 5–7% / yo-catastrophic
if removed alone. Baseline numbers are coordinator-provided (§header), prior
audit's measured evidence is cited, not re-derived.

| ID | Divergence (upstream → UPB) | Can it explain the baseline? |
|---|---|---|
| D1 | Target-end truth: upstream cuts at last-word+0.2 s (`loader.py:109,190-198`) → UPB whole-file targets. | **Still #1 candidate.** Prior audit: prevention SUPPORTED (SEQTRIM caps 5→0 ×3 seeds), cure INCONCLUSIVE. A 6–7 s trail p90 is far outside upstream's 0.2 s allowance by construction. Unchanged this pass. |
| D2 | Stop rule: public −4.0/keep 1–3 vs trainer/UPB −1.0/exclude (`model.py:294-310`; `factorial_branch_gen.py:225-232`). | **No (wrong direction).** UPB stop is stricter/shorter-tailed yet trails persist; prior audit falsified threshold moves (#347 −10, UPB bias shifts). Unchanged. |
| D3 | CFG-guided EOS: upstream public = single pass; upstream distill supervises guided z, heads frozen (`model.py:172-175`, `builders.py:118-119`) → UPB serves guided logit; **now has guided-EOS BCE option, default off** (`objective3.py:188-203`). | **#2 candidate, now testable in-code.** Guided logit remains off-manifold for any run with the flag off. Prior measured decomposition (cfg1 54/100 caps vs cfg2 1) stands. yo-catastrophic is consistent with a per-language guided-crossing failure, but that is `HYPOTHESIS` — no per-language guided/cond crossing join was run this pass. |
| D4 | Min-6-frames guard public-only upstream → absent UPB. | **No.** Delays stops; UPB has ~0 premature headroom (prior audit). Adopting worsens trails. |
| D5 | `end_on_pause` upstream serving → absent UPB (raw 5 s cut both sides). | **Low for tails** (onset bursts upstream-measured). E-B A/B still unrun UPB-side. Unchanged. |
| D6 | Prompt-length regime: matched 5 s train/serve UPB-side. | **Nil.** Unchanged. |
| D7 | +1 terminal slot UPB (beyond upstream) + no bucketing UPB vs default 5 upstream (`args.py:41`). | **Low.** UPB already favourable on the slot; bucketing is throughput. Unchanged. |
| D8 | Teacher-forced everywhere; upstream mitigations = guided-z distill + RL rollouts (D11) → UPB `history_noise` default 0, anchors conditioned-only. | **High as amplifier** (prior audit). D11 is the concrete form of this row. |
| D9 | Chunking/continuation: upstream ≤50-token chunks, #401 continuation → UPB single-pass `max_frames` cap. | **Medium for long items only.** Unchanged; no duration-stratified join run. |
| D10 | EMA 0.999 both; UPB short continuations + fork-from-EMA vs eval-raw conventions. | **Low-medium alone; delivery mechanism for D1.** Unchanged; paired raw/EMA caps still owed. |
| **D11 (new)** | **Free-running reward stage upstream** (Gaussian-Z GRPO + ReFL, frozen `out_eos`/`flow_net`, anchor to guided teacher z; no-EOS rollouts unrewarded/excluded) → **absent UPB** (TF-only + optional history noise + optional guided-EOS). | **Plausible amplifier-remover, unproven for tails.** This is the only upstream mechanism that optimizes *realized* generations (including their endings) rather than teacher-forced frames. But note its rewards never penalize EOS timing directly (WER/UTMOS/CTC; no-EOS ⇒ no reward/drop is an indirect signal), and heads are frozen by design — upstream treats EOS failures as backbone-state/data problems even here. Transfer cost is high (ASR reward per language; yo/Whisper coverage is exactly the weak spot). `HYPOTHESIS` until a UPB-side rollout experiment exists. |

**Bottom line vs baseline:** nothing new in upstream explains a 6–7 s trail
p90 except via D1+D3(+D8/D11 amplification) — the same ranking as the prior
audit, with D3 now having an in-code UPB implementation to test and D11 as
the expensive beyond-upstream option. The timestamp fork (§2) is a measurement
instrument for this, not a remedy: it could localize *where* tails occur
(last-word close vs EOS) cheaply **if** heads exist for UPB checkpoints —
existence is the open empirical question.

## 4. NeuTTS Mini — what this repo already established (summary only)

No new NeuTTS audit was done. Existing record:
`reviews/20261223_mac_research/NEUTTS_AUDIT.md` (primary, Q1–Q7) +
`NEUTTS_DEEPENING.md`, summarized in `STATE.md`/`FINDINGS.md` and reused in
`reviews/20261228_eos2/` designs. Established points relevant here:

- **Mechanism is the opposite pole from the fork:** Mini 1 generates symbolic
  timing events (`START/DUR/END`, 20 ms grid) interleaved with acoustic frames
  by the same backbone, under a hard grammar FSM (`done == n_units` before
  EOS is even allowed) — timings are causal *intentions* emitted before the
  word's audio finishes, never acoustically verified at inference.
- **Termination is structural there:** skip/repeat/early-EOS are
  unrepresentable in the normal path; overrun hits a labelled frame cap
  (`cut_short`). This is precisely the guarantee Pocket/UPB lacks — and the
  repo's Q7 already maps the transfer (phoneme-unit FSM for UPB) as
  ideas-only.
- **License blocks adoption:** NeuTTS Open License 1.1 (commercial use only
  below $1M revenue, extends to outputs; HF-gated weights; no Mini training
  code public). Repo verdict: ideas-only transfer in UPB's own code/data;
  no weights/code copying.
- **Contrast for §2:** fork = attention readout over realized frames (no
  control authority); NeuTTS = generated plan with control authority (no
  acoustic verification). UPB's open problem (tails despite a stricter stop
  rule) sits between them: neither mechanism, as-is, would have prevented a
  6 s silent tail — NeuTTS's FSM would (EOS unrepresentable before plan
  completion, tail bounded by stated `DUR`), the fork's would not (passive).

## 5. NOT VERIFIED / owed checks

1. **Fork runtime**: no generation run, no accuracy/overhead reproduction,
   no listening; clone-only + synthetic capture probe. Fork test suite not run.
2. **UPB baseline numbers** (trail p90 6–7 s, caps 5–7%, yo catastrophic):
   coordinator-provided; battery identity, n, and per-language split not
   re-read this pass. Plausibility calls inherit that uncertainty.
3. **Guided-EOS effect**: code read (`objective3.py:188-203`), no run results
   reviewed; whether any baseline-battery checkpoint was trained with
   `guided_eos_weight>0` is **UNVERIFIED** here.
4. **D11 transfer**: Gaussian-Z/ReFL code read on `cf3c180`; upstream's
   reported RL outcomes (WER-RL checkpoints) not re-measured; no UPB-side
   rollout experiment exists to cite.
5. **Search completeness**: one API query (`"without EOS"`) terminated
   incomplete (§2.4); HF discussions not scanned (prior audit §8.7 still owed);
   fork Rust port audited by README only.
6. **Worker-side facts** (vendored tree hashes, foundation sha, Mixed doses):
   unchanged from prior audit §8 — still owed, not re-checked (Mac-only scope).
7. **NeuTTS**: summary of prior repo audits only; Mini 1 GGUF internals remain
   NOT-VERIFIED per that audit's list.

## Appendix — fetch provenance

Clones: `/tmp/upb_ts_fork/repo` @ `dd0beb98…`; `/tmp/upb_upstream_main/repo`
@ `cf3c1807…` (both shallow, 2026-12-29). `gh` 2.96.0: issue #66 (body +
6 comments + timeline), PR #280 (body), issues #113/#6, PR #242, PR #369,
search API (EOS/silence/termination/timestamp/duration/trailing/pause),
releases list, compare v4.0.2...main, fork repo metadata. UPB files read at
HEAD `4d04dd17`: `upbn/train.py`, `upbn/objective3.py`, `upbn/acquire3.py`,
`reviews/20261229_night/stage0/factorial_branch_gen.py`; prior audit
`reviews/20261229_night/upstream/UPSTREAM_AUDIT.md` + `divergences.json` read
in full first. No files outside `upstream2/` were written; no commit made.
