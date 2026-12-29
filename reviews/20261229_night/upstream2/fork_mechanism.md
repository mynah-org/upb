# Fork mechanism detail — dpm63/pocket-tts-timestamped

**Clone:** shallow `git clone --depth 1 https://github.com/dpm63/pocket-tts-timestamped`
to `/tmp/upb_ts_fork/repo` on the Mac, 2026-12-29.
**Fork HEAD:** `dd0beb98de56fc56f516113a23279a6be937a85c` ("Bump version to 1.5.0",
2026-12-22; `pyproject.toml` version 1.5.0, package `pocket_tts_timestamped`).
GitHub agrees it is a fork of `kyutai-labs/pocket-tts` (pushed 2026-12-28).
**Upstream comparator:** shallow clone of `kyutai-labs/pocket-tts` `main` =
`cf3c1807c2d78b9776cb99c77f4186665a07041f` (2026-12-28, post-v4.0.2; the only
post-v4.0.2 upstream changes are `training/modules/muon.py`, the align script,
Rust version — verified via the compare API).

All `file:line` below without qualification are this fork clone. Paths inside
the package are relative to `pocket_tts_timestamped/`. Evidence labels:
`MEASURED` = read in this pass; the one timing probe is labelled synthetic.

## 1. What the fork adds (rename-normalized diff vs upstream main `cf3c180`)

Every upstream file also differs by the package rename
(`pocket_tts` → `pocket_tts_timestamped`); after normalizing that string away,
the substantive diff is:

| File | Change |
|---|---|
| `timestamps/__init__.py`, `timestamps/alignment.py` (202 lines), `timestamps/records.py` (44), `timestamps/text.py` (443) | **New.** The whole timestamp subsystem. |
| `models/tracked_text.py` (133) | **New.** Char-origin tracking through text preparation. |
| `models/tts_model.py` | +591/−171. Timestamped generate/stream APIs, tracked-text chunk preparation, timestamp decoder worker, generation-thread split. |
| `models/text_chunking.py` | +136/−30. `prepare_tracked_text_prompt`: the ordinary preparation pipeline re-run on `TrackedText` so edits carry origins. |
| `modules/attention.py` | +91/−1. Capture hook **plus** a windowed KV-cache backend (see §6). |
| `modules/transformer.py` | +45/−8. Thread `attention_capture`/`layer_index` through blocks. |
| `models/flow_lm.py` | +13/−2. Thread `attention_capture` into `_sample_next_latent` paths. |
| `utils/config.py` | +28/−3. `TimestampHeadConfig`, `Config.timestamp_heads`, validation. |
| `config/*.yaml` (28 files) | Each gains a `timestamp_heads:` list (2 heads typical; up to 5, e.g. Portuguese). |
| `__init__.py`, `main.py`, `data/audio.py`, `model_state.py` | Small additions (exports, `--timestamps-path` CLI). |

`training/` in the fork differs from upstream main only by the same rename
plus upstream drift since the fork branched (muon/align) — **no fork training
change** (`MEASURED`, normalized diff listing). The fork does **not** train
timestamp heads; heads are searched, not learned (§5).

## 2. Mechanism in one paragraph

No separate model, no forced alignment, no post-processing pass. During
ordinary autoregressive generation, 2–5 hand-searched attention heads of the
FlowLM backbone are read out per generated frame: their attention from the
newest query position onto the text-token keys, softmaxed **over the text keys
only**, reduced through a token→word-unit mapping, averaged over heads. A
monotonic finite-state tracker (`WordAlignment`) converts that per-frame
unit-score vector plus a voicing gate on the decoded audio frame into
`WordStart`/`WordEnd` events, emitted online in the Mimi decoder thread. The
capture is read-only: it runs after SDPA and cannot influence the latent,
EOS, or the audio (fork tests assert timestamped audio equals ordinary audio,
e.g. `tests/test_timestamps.py:1005,1116`).

## 3. Capture: exactly what is read

`timestamps/alignment.py:23-114` (`SelectedAttentionCapture`):

- Constructed per text chunk with `(layer, head)` pairs from config,
  `text_start`/`text_end` = the KV positions of this chunk's text tokens,
  and `token_to_unit` matrix `[n_tokens, n_units]`
  (`tts_model.py:1153-1162`; `text_start` from `_flow_lm_current_end`,
  `tts_model.py:589-596`, i.e. the state offset before text prefill).
- Hook site: `modules/attention.py:311-312` — after `F.scaled_dot_product_attention`
  and `out_proj`, `capture_attention(layer_index, q, k_attn)` is called with
  the projected Q and the **full KV-cache keys** (`k_attn` from
  `append_and_get`, `attention.py:284`). Threaded down unchanged:
  `transformer.py` block loop passes `layer_index=enumerate` position;
  `flow_lm.py:143,168,202,212,230,251` forwards the optional capture.
- `capture_attention` (`alignment.py:65-90`): returns immediately unless
  `query.shape[2] == 1` (single newest frame; prefill batches are ignored),
  slices `keys[:, :, text_start:text_end]`, recomputes `Q·K/√d` for the
  selected heads only (single-head `mv`/`bmm` fast path `:78-81`,
  multi-head `einsum` `:86`), softmax over text keys (`:89`).
- `record` (`:92-109`): `reduced = (attention @ token_to_unit).sum(dim=1)`
  — per-head unit scores summed over heads.
- `finish_frame` (`:111-114`): raises if any configured head was not captured
  this frame; returns `unit_score_sum[0] / n_heads` — **batch row 0 only**,
  equal weight per head. Averaging after per-head softmax means each head
  contributes a proper distribution over units.

Note what this is *not*: the softmax denominator is text keys only, so scores
are "which text unit does this head look at", normalized away from voice/audio
keys. The SDPA output itself is untouched.

## 4. From scores to words: the tracker

`timestamps/alignment.py:117-202` (`WordAlignment`), fed once per decoded
audio frame from the decoder worker (`tts_model.py:715-734`) with
`(unit_scores, voiced, frame_start)`:

- **Voicing gate:** `is_voiced` (`alignment.py:14-20`) — RMS of the decoded
  24 kHz frame (1920 samples at 12.5 fps) `> 1e-3` (−60 dBFS RMS,
  `:10`). This is the only acoustic evidence used; there is no phonetic or
  ASR check of *which* word is being said.
- **Open:** on the first voiced frame with no open word, open the next word
  (`:183-187`). Silence never opens a word.
- **Advance (voiced):** close current + open next at the same `frame_start`
  when `_future_word_dominates` (`:148-156,192-195`): next word's unit score
  exceeds the current word's, **or** the current score is below
  `_NON_NEXT_ATTENTION_THRESHOLD = 0.001` (`:11`) and any later word scores
  higher (anti-stuck rule for skipped short words). At most one word advance
  per frame.
- **Close on silence:** if unvoiced and a word is open, close at `frame_start`
  only if some future unit scores above the current unit's (`:167-181`), or
  the open word is the final word with no later (non-synthetic) punctuation.
  Punctuated final words therefore stay open through trailing silence until
  `finish`.
- **Finish:** `finish(audio_end)` (`:197-202`) force-closes any open word at
  the audio end. Words never opened get **no interval at all** (they are the
  "skip rate" in the fork's accuracy table).

Units are words **and punctuation runs** (`timestamps/text.py:348-391`):
each input word (alnum spans with combining marks and inner
hyphen/apostrophe, `:82-111`) is a unit; punctuation runs are units too,
marked `synthetic` when text preparation inserted them (e.g. an appended
final period). Punctuation units participate in scores and in the
silence-close rule but are never emitted as words.

`token_to_unit` (`text.py:282-301`): each tokenizer token's character span is
overlapped with unit spans; the row is the overlap proportions (rows with no
overlap stay zero). Token spans come from the real tokenizer offsets
(SentencePiece byte offsets or HF `tokenizers` offsets, `:185-265`), so the
mapping is exact for the configured conditioner. **There is no character-level
timestamp API** — records are only `WordStart`/`WordEnd`/`WordTimestamp`
(`timestamps/records.py:15-41`); characters exist only inside the mapping.

Text preparation parity: ordinary generation prepares text (strip, replace,
capitalize, terminal punctuation, chunking ≤50 tokens). For timestamped
generation the same pipeline runs on `TrackedText` (`models/tracked_text.py`,
every op carries per-char origin indices), chunks are built once
(`_prepare_text_chunks`, `tts_model.py:940`), and `_chunk_words`
(`text.py:304-345`) assigns each chunk its slice of the source words (a word
split across chunks is timed as one word per chunk, with a warning if a word
vanishes entirely under `replace_characters`). A runtime check asserts
`token_to_unit.shape[0] == len(conditioner tokens)` (`tts_model.py:1141-1144`).

## 5. Heads: searched per checkpoint, shipped as config constants

- `config/english.yaml:16-20`: `timestamp_heads: [{layer: 3, head: 8}, {layer: 2, head: 0}]`
  against `weights_path ...@db04f0e653473e5c7333c69686ac92b7460b0c1d` — the
  same HF revision UPB's foundation registry cites. 24-layer configs use
  heads in the teens; Portuguese uses 5 heads (`config/portuguese.yaml`).
- Validation (`utils/config.py:135-184`): non-empty, in-range layer/head,
  no duplicates; `timestamp_heads=None` ⇒ timestamp APIs raise `ValueError`
  before generating (`tts_model.py:1055-1060`).
- Selection tooling ships in the fork: `scripts/timestamp_eval/` (candidate
  scoring/ranking, `tests/test_timestamp_evaluation.py`) scoring candidate
  head sets by skip rate + start/end MAE against **CrisperWhisper 2.0**
  reference timestamps. The README table (fork-reported, 1,500 samples for
  skip rate, 500 for MAE): English 2026-10 (L3H8+L2H0) skip 0.097%, MAE
  41.05 ms; range across 28 checkpoints 38–72 ms MAE, 0–0.16% skip. **Not
  reproduced here** — no model was run.
- Design rationale (upstream PR #280 body, `MEASURED` via `gh`): the chosen
  heads "attend to the word that's currently being spoken, or, if no word is
  currently being spoken, they attend to the next word" — the silence gate
  disambiguates those two states. Two alternative transition rules (jump to
  argmax word; advance when any future word dominates) were tried and
  rejected as noise-prone on long sentences. Stated limitation, still true in
  code: the same causal algorithm serves streaming and non-streaming; no
  DTW/future-information refinement offline.

## 6. KV cache, streaming, threading

- **KV cache:** capture re-reads `k_attn` already in cache; no extra cache,
  no recompute of the backbone. Prefill frames contribute nothing (seq>1
  guard). `text_start` is an absolute cache offset; this is safe for the
  FlowLM because its transformer config has **no `context` field**
  (`utils/config.py:31-44`) → linear, unbounded cache, text keys never evicted.
- **Windowed cache (fork-only, unrelated to timestamps but in the same diff):**
  `modules/attention.py` adds `_WindowedKVCacheBackend` for finite-`context`
  modules (the Mimi decoder, `context: 250` in configs), capping stored keys
  at `context + 64` with absolute positions preserved. Claimed output-identical
  (`test_windowed_kv_cache.py`); **not verified here**. If a future FlowLM
  config ever set a finite context, evicted text keys would silently corrupt
  the `text_start:text_end` slice — latent, config-guarded only.
- **Streaming:** generation thread → `latents_queue` → decoder thread →
  `result_queue` (`tts_model.py:1165-1215`). The timestamped decoder splits
  each decoded batch back into per-frame audio (`:715-716`,
  `audio_batch[0,0].split(mimi.frame_size)`) so events are per-80 ms-frame.
  `AudioChunk` and word events interleave in frame order; within a frame,
  word events are queued **before** that frame's `AudioChunk` (`:724-733`).
  Batching (`_iter_latent_batches`, `tts_model.py:108`) drains available frames
  without waiting, so event
  latency is decoder-batch lag, not algorithmic
  lookahead. Chunked long text: each ≤50-token chunk is generated from the
  voice state with **its own** `WordAlignment`, times re-based by a running
  `time_offset` (`tts_model.py:1097-1124`); with `teacher_force_previous_chunk`
  the previous chunk's text is context-only (one synthetic unit, never timed,
  `text.py:416-443`) and only the new chunk's words are emitted.
- **EOS interaction:** none. EOS decision, `frames_after_eos`, and the
  6-frame minimum are the upstream public-path rules, untouched
  (`tts_model.py:1419-1426`); capture neither reads nor feeds the EOS logit.
  Timestamps therefore cannot stop a runaway or a silent tail — they only
  report where words were believed to be (§7 consequence for UPB).

## 7. Causal? Realizes speech or expected alignment?

**Verdict (mechanism, `MEASURED` from code): causal online readout, anchored
to realized frames, word identity from the model's own attention plan.**

- *Causal:* the score for frame *t* uses query *t* against keys ≤ *t*
  (text prefix + past frames). The tracker is a one-pass monotonic FSM: decisions
  at frame *t* use only scores/voicing up to *t*, are never revised, and
  advance at most one word per frame. No future frames, no whole-utterance
  pass, in both streaming and non-streaming APIs. (Wall-clock emission lags
  generation by the decoder queue, §6.)
- *Realized vs intended:* boundary **times** are frame indices on the actual
  generated/decoded audio timeline, and opening a word requires an actually
  voiced decoded frame. Boundary **word identity** is the attention pointer:
  if the acoustics skip/repeat/mispronounce a word while attention advances
  normally, the timestamp follows attention, not the sound. A word the
  pointer never opens is absent, not mis-timed. The Rust README states this
  honestly: "Word boundaries are estimates on the generated audio's timeline,
  not proof that every word was pronounced" (`rust/README.md:81-83`).
- Resolution floor is one frame: 80 ms (12.5 fps). Fork-reported MAE
  38–72 ms vs CrisperWhisper is sub-frame on average, which is possible only
  because errors average across boundaries, not because resolution is finer.

Contrast with NeuTTS Mini (repo audit, §4 of companion file): Mini's timings
are purely symbolic intentions emitted *before* the audio exists; the fork's
are post-hoc-by-one-frame readouts of attention over audio that has actually
been decoded and voicing-checked. Neither acoustically verifies word identity.

## 8. Cost

- **Parameters:** zero added. Heads are existing weights; config adds ≤5
  `(layer, head)` constants per checkpoint.
- **FLOPs/frame:** per selected head, `T_text × d_head` MACs for QK plus
  `T_text × n_units` for the mapping matvec, plus a `T_text`-softmax.
  With `T_text ≤ 50` (chunk cap), `d_head = 64` (1024/16), 2 heads,
  ~12 units/chunk: ≈ 2·(50·64 + 50·12) ≈ 7.6k MACs/frame against a backbone
  of order 10⁷–10⁸ MACs/frame — below 0.1%. (`MEASURED` arithmetic from config
  dims; not a profiler run.)
- **Wall clock:** upstream PR #280 reports "+0.8 ms first frame, +0.2 ms
  subsequent" on an i5-12400F (fork-author-reported, `UNVERIFIED` here). My
  own synthetic probe of `SelectedAttentionCapture` alone (Mac, torch 2.7.1,
  random Q/K, 200 reps) measured **0.05 ms/frame** at T=30–50/U=10–18/H=2,
  0.08 ms at H=4, 0.14 ms at T=120/U=40/H=4 — capture-only, excluding threading,
  voicing, and Mimi decode (`MEASURED` synthetic probe; fork end-to-end
  runtime **not** tested, no weights downloaded).
- **Memory:** one `[n_tokens, n_units]` float matrix per chunk + one
  `[n_units]` score vector per frame in flight. Negligible.

## 9. License (exact)

The fork's `LICENSE` file is the standard MIT license text (permission to
use/copy/modify/merge/publish/distribute/sublicense/sell, notice preservation,
"AS IS" without warranty) — **byte-identical to upstream main's `LICENSE`**
(`diff` empty, `MEASURED`). `pyproject.toml`: `license = "MIT"`,
`license-files = ["LICENSE"]`. GitHub API: `license.spdx_id = MIT`.
Scope note: this covers the fork's code. The checkpoint weights it loads are
Kyutai HF artifacts under their own terms, and voice presets have per-voice
licences (README links `kyutai/tts-voices`); neither was audited here.

## 10. Rust port (noted, not audited line-by-line)

`rust/` is a from-scratch port on gradium `xn-ptts` with the same
`timestamp_heads` configs and the same alignment algorithm re-implemented
(`rust/README.md:38-110`); PCM is delivered one frame at a time when timing
is on. CPU-only, no training checkpoints, audio not bit-identical to Python.
No evidence found that its semantics differ; **UNVERIFIED** beyond its README.

## 11. NOT VERIFIED in this pass

1. Fork runtime behavior end-to-end: no weights, no generation, no listening.
   All accuracy/overhead numbers are fork/PR-reported.
2. Timestamped==ordinary audio claim (fork tests assert it; tests not run —
   Mac has no `pocket_tts_timestamped` install beyond the clone's sources for
   the synthetic probe).
3. Windowed-KV-cache output-equivalence claim.
4. Whether the fork's diff base is exactly some upstream commit (shallow clone
   gives only `dd0beb9`); normalized diff vs current main may include small
   upstream-drift hunks in `tts_model.py` beyond the timestamp work.
5. Head-selection quality on any UPB checkpoint (no UPB heads exist yet).
