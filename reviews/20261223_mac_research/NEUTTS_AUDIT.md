# NeuTTS Mini 1 — source audit (public sources only)

- **Subject:** `neuphonic/neutts-mini-1` (NeuTTS Mini 1), **not** NeuTTS-Air, NeuTTS-Nano or NeuTTS-2E.
- **Audited revision:** `neuphonic/neutts` @ `main` = `4041ce56190932e061ba9103e3175ddc9f29e868` (2026-12-22, "NeuTTS Open License v1.1 (#139)"), fetched 2026-12-23.
- **Method:** HF model-card page + individual raw source files fetched over HTTP (`raw.githubusercontent.com`, HF raw was access-gated) and read in full where load-bearing. No weights, no dataset, no clone of the large runtime tree, no local execution of NeuTTS code.
- **Labels:** `MEASURED-from-code` = read directly in the cited file at the audited revision. `INFERENCE` = conclusion drawn from measured code/docs, not directly stated. `NOT-VERIFIED` = listed in the closing list (mostly values inside the gated GGUF files).

## Sources actually read

| Source | URL / path in repo |
|---|---|
| HF model card | https://huggingface.co/neuphonic/neutts-mini-1 |
| Repo README, licence text, third-party notices | https://github.com/neuphonic/neutts/blob/main/README.md · `LICENSE` · `THIRD_PARTY_NOTICES.md` · `runtime/THIRD_PARTY_NOTICES.md` |
| Training doc (Air only, see Q6) | `TRAINING.md`, `examples/finetune.py` |
| Python Mini wrapper | `neutts/neutts_mini.py`, `neutts/__init__.py`, `tests/test_neutts_mini.py` (grep) |
| Python Air/Nano/2E wrapper (contrast only) | `neutts/neutts.py`, `neutts/phonemizers.py` |
| C API | `runtime/include/neutts.h`, `runtime/src/neutts.cpp` (normalise + synthesise entry points) |
| Engine glue | `runtime/src/engine/neutts_mini.{h,cpp}` (`make_request`, `word_texts`, `fill_result`, `Streamer`, `split_sentences`, `lead_cut`) |
| Backbone + flow head + event grammar | `runtime/src/runtime/models/minitts/minitts.{h,cpp}` (`Model`, `FlowHead`, `Grammar`, `parse_stream`, `Generator::run`, `Generator::text_attention`, `make_prompt`, `text_ids`) |
| Audio decoder | `runtime/src/runtime/models/minitts/minidec.{h,cpp}` (`Decoder`, `latent_in`, `transformer`, `seanet`) |
| Voice encoder + voice creation / alignment | `runtime/src/runtime/models/minitts/voice_encoder.cpp`, `voice_make.cpp` (`attention_spans`, `word_path`, `timing_stream`, `make_voice`) |
| Text front-ends (ja/zh) | `runtime/src/runtime/text/src/frontend/ja_frontend.cpp`, `zh_frontend.cpp`, `zh_g2p.cpp`; normaliser registry in `runtime/src/neutts.cpp:95-108` (`make_normaliser`) |

No paper or technical blog for Mini 1 was linked from the HF card or README that documents the architecture; the card links only the demo, the GitHub repo and PyPI. **NOT-VERIFIED:** any paper-level description (training data, losses, ablation) — none was found in the linked public sources.

---

## Q1. Architecture of Mini 1 specifically

**MEASURED-from-code / card:**

- **Separate product, separate runtime.** The public Python class is `NeuTTSMini` (`neutts/neutts_mini.py`), a thin `ctypes` wrapper over a custom C++ ggml runtime; it needs no PyTorch and no GPU. The older `NeuTTS` class in `neutts/neutts.py` (Air/Nano/2E) explicitly refuses Mini repos ("runs on its own runtime: use NeuTTSMini instead", `neutts.py:139-140`) and uses PyTorch/llama.cpp + NeuCodec + eSpeak phonemizer — none of that is Mini 1. `THIRD_PARTY_NOTICES.md` states the same split: "NeuTTS Mini 1 doesn't use it [eSpeak NG]".
- **Two GGUF files, custom architectures.** `general.architecture == "minitts"` (backbone, `minitts.cpp:Model::Model`) and `== "minidec"` (decoder, `minidec.cpp:Decoder::Decoder`); HF card lists `neutts-backbone-q8_0.gguf` (54.1 MB) + `neutts-decoder-q8_0.gguf` (24.5 MB), plus `neutts-voice-encoder-q8_0.gguf` (49.2 MB, cloning only) and optional CoreML `.mlmodelc` bundles. HF tag: `Architecture: minitts`.
- **Parameter count (card):** speech model "about 37M parameters", audio decoder "about 10.7M parameters"; HF sidebar "37M params". README table: Mini 1 "~37M" with the footnote "Parameters are for the speech model, without the part that turns its output into sound", and the performance note "Measured with an earlier 16M audio decoder; the released 10M decoder is smaller". **NOT-VERIFIED:** exact per-module counts — the GGUF `config.json`/headers are behind the HF gate (raw fetch returned "Access to model … is restricted"), so layer counts, widths and settings read from the GGUF at load time (`hp.*` / `settings.*` in `minitts.cpp:140-170`) could not be read here. Header defaults in `minitts.h` (`tok_vocab=4000, xdim=96, d=512, layers=9, heads=8, z_dim=128, max_frames_cap=375, steps=8, temp=0.4, text=1.0, voice=0.5`) are overwritten from the GGUF when present and must **not** be quoted as the released Mini 1 values.
- **Backbone:** a causal transformer operates over a mixed sequence (`Branch::append`, `Generator::run`): token embeddings (`emb.weight`, table size `table_size`) for text/event/language ids, a continuous projection `inp.weight` for frame vectors (`xdim`-dim), a learned `bos` vector, RoPE positions, and an output projection `zproj.weight` to a `z_dim` latent handed to the head. Blocks are executed via a *schedule* that may loop a slice of layers (`loop.a/b/n/use/mode/gate`, `minitts.cpp:190-215`) — whether the released GGUF enables looping is **NOT-VERIFIED** (loader supports both).
- **Two heads on the backbone state `z` (`FlowHead`, `minitts.cpp:1182-1300`):**
  1. *Event head:* one linear map `ev.weight` produces logits over the whole event vocabulary (`NE` classes, see Q3) for both the guided state `zg` and the conditional state `zc`.
  2. *Frame head (flow):* an MLP stack (`head_depth` blocks, AdaLN-style scale/shift from `cond(zg)+time_emb`) integrates a noise vector `eps * sqrt(temp)` over `settings.steps` Euler steps (`x += v/steps`) to produce one continuous frame vector per step. `time_emb` is a per-flow-step embedding built from `head.times.*` frequencies/MLP.
- **Guidance branches:** generation keeps up to three KV-cache branches — conditional `c_`, voice `v_`, text-only `t_` — whose latents are linearly combined in `guide()`: `zg = zt + text*(zc-zt) + voice*(zc-zv)` (scales from GGUF `settings.text/voice`). Branches are optional (`use_t = text != 1.0`, `use_v = voice != 0.0`). What each branch's prompt contains is in `Generator::run` (`head_c/head_v/head_t` construction); the exact branch semantics beyond "conditional / voice-conditioned / text-free" are **INFERENCE** from that construction.
- **Prompt / conditioning (MEASURED):** `make_prompt` (`minitts.cpp:452-485`) builds `prefix = {lang0+lang_index, timestamps}` (a language token + a timestamps token, both from the GGUF id layout), then text ids for **voice-transcript units followed by target units**, then a BOS element; the voice's own frame/event stream is appended in prefill (`stream_elems`). So conditioning = language id + "timestamps on" + (reference transcript text + its timed frame stream) + target text. Built-in voices ship as `.mtv` files (transcripts in `neutts/voices/voices.json`); cloned voices are created with the separate voice encoder (below).
- **Frame space:** backbone frames are continuous vectors of dim `xdim` (96 in the header default, GGUF value NOT-VERIFIED), related to a 512-dim latent `y` by learned linear maps `frames.down_t/up_t` (+ mean/scale, `Generator::x_of_y/y_of_x`, `output_y` applies an optional `post` rescale `post_a/post_b`). One frame = 0.08 s (`F = 0.08` in `minitts.h`), i.e. 12.5 fps.
- **Audio decoder (`Decoder`, `minidec.{h,cpp}`):** `latent_in` maps each 512-dim `y` through two linear projections (`latent.winv`, `latent.w_rvq`) + norm stats to the decoder input; a transformer stack (`tf.*` layers, windowed attention `minidec.window`, RoPE) runs over frames, then a SEANET-style convolutional upsampler (transposed-conv stages `st*.up` with Snake activations and dilated residual convs, `conv0/out.conv`) synthesises the waveform. `samples_per_frame`/`sample_rate` come from the GGUF (header defaults 1920 @ 24000 = exactly the 0.08 s frame). Streaming decode is chunked with cached conv/attention state (`Decoder::State`). **INFERENCE:** since no codebook lookup exists on this path, the released decoder consumes *continuous* latents, not discrete RVQ tokens — consistent with `THIRD_PARTY_NOTICES.md`: the decoder file "holds the two quantiser output projections of Qwen3-TTS's 12 Hz speech tokenizer, unchanged, and an inverse computed from them" (Apache-2.0 parts, see Q6).
- **Voice encoder (cloning only):** `voice_encoder.cpp` is a SEANET-style conv encoder + transformer (`voiceenc.*` GGUF) producing 512-dim frames `y` from PCM; per `THIRD_PARTY_NOTICES.md` it *is* Qwen3-TTS-Tokenizer-12Hz's encoder, quantised to 8-bit, wholly Apache-2.0. Voice creation then aligns the transcript to those frames (Q4) and stores `y` + the event stream in the `.mtv` file.
- **Output:** mono 24 kHz float PCM (HF card + `NeuTTSMini.sample_rate = 24000`).

**INFERENCE (summary):** Mini 1 = ~37M causal-transformer backbone emitting, frame-by-frame, (a) a continuous latent frame via a small flow head and (b) symbolic timing events via a linear event head, decoded by a ~10.7M continuous-latent vocoder derived from Qwen3-TTS's 12 Hz tokenizer decoder. It is a different design point from Air/Nano (discrete NeuCodec tokens + LLM), despite sharing the family name and the 24 kHz output.

---

## Q2. Phonetic representation fed to the model

**MEASURED-from-code:**

- **Input is plain orthographic text, not IPA/phonemes.** Public APIs take UTF-8 text + ISO language (`runtime/include/neutts.h`; `NeuTTSMini.infer(text, speaker, language)`). The C layer rejects SSML-style pronunciation markup outright: `normalise()` in `runtime/src/neutts.cpp:160-164` fails on `"<phoneme"` substrings with "typed pronunciations (<phoneme:...>) aren't supported: write the word as it sounds". eSpeak/IPA phonemization exists in this repo only in `phonemizers.py` for the Air/Nano PyTorch path.
- **Stage 1 — text normalisation (per language).** `make_normaliser` (`neutts.cpp:95-115`) selects a compiled normaliser for en (en-GB/en-US), fr, de, es, pt, ko, zh, ja, and a "light" registry normaliser for it. These write numbers, dates, times, prices and symbols out in words (HF card "Plain text in"); `neutts_normalise()` exposes the result for checking.
- **Stage 2 — word units.** `whitespace_units()` (`minitts.cpp:355-375`) splits the normalised text on Unicode whitespace; `quote_map()` first folds curly quotes to ASCII. Units are the atoms for word timings (Q3) and for the `text_unit` marker below. A unit with no letter/number codepoint is *nonspeech* (`is_nonspeech`, `minitts.cpp:377-383`).
- **Stage 3 — subword tokenisation.** `text_ids()` (`minitts.cpp:413-423`) encodes each unit with a SentencePiece **Unigram** tokenizer (`m.spm`, `neurun::UnigramTokenizer`, adapted from SentencePiece per `runtime/THIRD_PARTY_NOTICES.md`), offset by +1, and inserts the special `text_unit` id at each *word-group head* (`group_heads`: first unit, and first speech unit after leading nonspeech). Nonspeech units are thereby glued to the preceding speech word — this is both the model's word-boundary signal in the prompt and the grouping used to return word texts (`word_texts` in `engine.cpp:209-225`). Korean Hangul may be decomposed to Private-Use triples (`hangul_to_pua`) if the GGUF flag `hangul_pua` is set — **NOT-VERIFIED** for the released file.
- **Per-language reading conversion before tokenisation (the only "phonetic" layers):**
  - **Japanese:** OpenJTalk/MeCab frontend (`runtime/src/runtime/text/src/frontend/ja_frontend.cpp`): `njd_set_pronunciation` gives the reading, katakana is folded to hiragana (`Kata2Hira`), devoicing markers stripped; `JaFrontend::Units()` returns one kana unit per word — these units (not kanji orthography) are what the engine times and returns as word text. Open JTalk dictionary ships separately (107 MB, BSD-3).
  - **Chinese:** `zh::G2p` (`zh_frontend.cpp` → `zh_g2p.cpp`, a port of jieba segmentation + pypinyin) converts Han text to pinyin with tone numbers; docs state word text comes back as e.g. `wo3`.
  - **All other languages (en/fr/de/es/pt/it/ko):** after normalisation the model reads **spelled-out orthographic words** tokenised by the Unigram model. No G2P/IPA conversion exists in the Mini path for them.
- **The `n_ipa` curiosity (MEASURED, important not to over-read):** the GGUF loader reads an optional `ids.n_ipa` and checks the embedding-table layout `ev0 + NE + n_ipa == table` (`minitts.cpp:153-157`). In all inference code read, `n_ipa` is never used again — no IPA ids are ever constructed or fed. Whether the released backbone's table reserves rows for IPA symbols (e.g. an auxiliary training input) is **NOT-VERIFIED**; from public inference code, **IPA is not an input to Mini 1 at inference**.

**Verdict for Q2:** fed representation = normalised orthographic text (word-group-marked Unigram subwords), except zh→pinyin-with-tones and ja→hiragana readings. Word boundaries = whitespace units after normalisation, regrouped so punctuation-only units attach to the preceding word.

---

## Q3. Word timings: exactly how they are produced

**MEASURED-from-code.** This is the centre of the design: word timings are **model-generated symbolic events interleaved with the acoustic frames during generation** — not a post-hoc forced aligner over the output waveform, and not a separate duration-predictor network.

### The event stream

Compile-time constants (`runtime/src/runtime/models/minitts/minitts.h:26-27`):

```
FRAME = 0, EOS = 1, START0 = 2, END0 = 6, DUR0 = 10, STEPS = 4, DUR_MAX = 100, NE = DUR0+DUR_MAX+1 (=111)
F = 0.08 s (frame), RES = 0.02 s (sub-frame resolution)
```

- Event ids are classes of the linear event head, embedded at offset `hp.ev0` in the backbone table. In the stored stream, a frame is the sentinel `-1`; event tokens are `>= 0`.
- A word unit on the time axis = `time(frames, o) = frames*F + o*RES`, with sub-frame offset `o ∈ 0..3` (`START0+o` / `END0+o`) — so boundaries are quantised to a **20 ms grid**, 4× finer than the 80 ms frame.
- Per word the generated sequence is (order enforced, see Q4): `START(o)` → `DUR(d)` ("this word lasts d·20 ms", `d ≤ 100` → ≤ 2 s) → `FRAME`* until the stated end slot → `END(o')` at exactly `start + d*RES` → `DUR(g)` ("pause of g·20 ms before the next word"). After the last word: trailing `DUR(g)` → `EOS`.

### Who computes what, in code order

1. **Generation loop** — `Generator::run` (`minitts.cpp:2801-2895`): at each step, backbone state → event logits (`FlowHead::logits`) → `Grammar::allowed(nfr, al)` mask → `draw()` samples one allowed event (softmax over allowed classes; `draw()` in `minitts.cpp:1380-1402` uses an exponential proposal `q` from `NativeDraws::q`, `q = -log(1-U)`, and picks `argmax p/q` — a Gumbel-style sampler; **INFERENCE:** equivalent in intent to sampling from the masked softmax). If the drawn/forced class is `FRAME`, the flow head generates the frame vector (`FlowHead::flow`, seeded with `eps*sqrt(temp)`), which is appended to `res.x` and fed back into the backbone KV cache as `FRAME_IN`; event classes are fed back as their embeddings (`hp.ev0 + c`). The loop is strictly causal/autoregressive over this interleaved stream. A `Listener::step(res)` hook fires after every step.
2. **Decoding the timings from the stream** — `parse_stream(stream, units, violations)` (`minitts.cpp:1405-1450`): a pure function over the *symbolic* stream (no audio involved). It tracks `START→DUR→…→END→(gap DUR)` and reconstructs `units[i] = (start_s, end_s)`, then *validates* its own arithmetic: `viol` entries for "START without DUR", "DUR outside a START", "stated DUR differs from END", "START differs from stated pause", "trailing silence differs from stated pause", "unit left open". `Generator::run` ends with `parse_stream(res.stream, …)` and adds "unit count" if `units.size() != n_units`.
3. **Mapping units → words** — `fill_result` (`engine.cpp:226-243`): `word_texts(q.units)` (normalised-form texts, punctuation glued to the preceding word) zipped index-wise with `r.units`, shifted by the leading-silence cut (below). Stats expose `words_placed`, `words`, `violations`, `ended`.
4. **Streaming emission** — `Streamer::words/say` (`engine.cpp:364-382`), invoked from `Streamer::step` on every generation step: it re-parses the stream-so-far **only when a new `END` token has appeared**, and fires the word callback once per newly completed unit, in order, with times offset by previously emitted sentences. The C header documents the consequence: each word is reported "as soon as its timings are final … usually before the audio of the word's end" (`runtime/include/neutts.h`, `neutts_word_callback`) — the decoder lags the event stream by design. Python surfaces this as `infer_stream_with_words` yielding `(chunk, words-whose-times-became-known)` (`neutts/neutts_mini.py:_chunks/_Stream.run/on_word`).
5. **Leading-silence trim** — `lead_cut(trim, first_start, …)` (`engine.cpp:195-198`): if trim is on (engine default; `keep_leading_silence` option off), samples before the first unit's start are removed from the delivered audio and all returned times are shifted by `-cut_s` (Python additionally clamps starts at 0). `first_unit_start()` allows the streamer to compute this cut as soon as the first `START+DUR` pair exists, before the word has finished.

### Causal or offline?

- **Generation and timing emission: causal & streaming** (MEASURED): timings are emitted during synthesis, at the moment the `END` event is generated, potentially before that word's audio has been decoded. There is no lookahead over the whole utterance in the inference path (sentence-by-sentence mode in the engine is a separate runtime option, Q5).
- **`parse_stream` itself is a whole-stream pure decoder** — applied incrementally in streaming (re-run on the prefix) and once at the end in batch mode. It verifies symbolic self-consistency only.
- **Not a forced aligner on generated audio:** no code in the inference path aligns the *output waveform/frames* to the text to recover timings. The times are the model's stated intentions. Whether the audio actually realises those boundaries is **not checked anywhere in the code read** (no re-alignment of `res.x`/audio against text at inference). This distinction matters for Q7.
- **Separate offline aligner exists, but only for voice creation** (cloning/stock-voice authoring): `attention_spans()` + `word_probs()` + `word_path()` + `timing_stream()` in `voice_make.cpp` — see Q4. It aligns a *reference recording* to its transcript; it does not produce the timings returned for synthesised text.

**Precision:** 20 ms (RES) grid; word durations and gaps are integer counts of 20 ms implemented as a single `DUR` token each (max 100 → 2 s per word/gap token).

---

## Q4. Alignment / progress state, phoneme advancement, duration supervision

### Inference-time progress state — explicit, hard (MEASURED)

`struct Grammar` (`minitts.cpp:1304-1380`) is a finite-state machine carried through the whole generation:

```
enum Phase { FREE, STRESS, OPEN, GAP, PAUSE, TRAIL };
int n_units, done = 0;
```

- Transitions (`advance`): `START→STRESS` (record start time); in `STRESS` a `DUR` sets `end = start + d*RES` → `OPEN`; in `OPEN`, `END` (only allowed at/after the stated end; **forced** when the current frame slot exactly equals the stated end) closes the unit, `++done`, → `GAP`; in `GAP` a `DUR` sets `until = last_end + g*RES` → `PAUSE` (or `TRAIL` after the last unit); in `PAUSE`/`TRAIL`, `FRAME`s are emitted until the slot equals `until`, then `START`/`EOS` is **forced**.
- `allowed(frames, al)` returns either a *forced* event (`>= 0`, sampled classes bypassed) or a mask over the 111 event classes. Consequences, all runtime-enforced rather than hoped-for from training:
  - each speech unit gets exactly one `START/DUR/END`, in order; skips and repeats are impossible;
  - `EOS` is allowed only when `done == n_units` (in `FREE` after completion, or at the `TRAIL` slot) — the model cannot terminate early and cannot run past the last unit except by emitting the trailing gap;
  - `START` cannot precede the previous unit's end (or its stated gap end);
  - duration is *committed* at `DUR` time in `STRESS` and the subsequent `END` is pinned to it.
- `done` is therefore an explicit **unit-progress counter** (units = speech word-groups, Q2), and `n_units` is known exactly from the normalised text (`make_prompt` counts `!is_nonspeech` units). Post-hoc, `parse_stream` + stats (`words_placed vs words`, `violations`) verify the promise was kept.
- Optional runtime floor: if GGUF `settings.dur_floor` is set and we are in `STRESS` for unit 0, `DUR` classes `< dur_floor` are masked out (`Generator::run:2828`) — i.e. a minimum stated duration for the first word, enforced in code.

### Phoneme advancement?

**No.** There is no phoneme pointer anywhere in the Mini inference path. Advancement is over whitespace word units (`done` counts units). Subword tokens exist only in the prompt (prefill); during generation the backbone attends to the whole prompt via KV cache — there is no monotonic attention constraint tying individual frames to individual subwords at inference. The only monotonic-alignment machinery (attention + Viterbi) runs offline at voice-creation time over the *reference* recording (below). **INFERENCE:** Mini 1's "progress verification" is word-level and symbolic; phoneme-level verification is absent by construction.

### Duration supervision in training?

**NOT-VERIFIED** — there is no Mini 1 training code in the public repo (Q6), so no loss, label-construction or duration-supervision code could be read. What can be stated from inference-side code (**INFERENCE**, labelled as such):

- The target stream format (`START/DUR/END/GAP` on a 20 ms grid, `DUR ≤ 100`) must have been constructed for training recordings by *some* aligner, and the shipped voice-creation aligner (`voice_make.cpp`) is primed to produce exactly that format from (audio, transcript): `attention_spans()` extracts the backbone's own cross-attention (`Generator::text_attention(prefix={lang}, text=unit_ids(words), x=reference frames, heads={(3,4),(5,2)})` — attention-matrix rows for frame positions over text-token columns, averaged over the two heads), `word_probs()` sums attention per word and renormalises, `word_path()` runs a monotonic Viterbi (stay/move, with silence states at log-prob `log 0.02`) to get first/last frames per word, offsets `ATTN_START=0.122 / ATTN_END=0.099` convert frames to seconds, and `timing_stream()` quantises spans to the 20 ms grid and serialises them as `START/DUR/END/gap-DUR` events — refusing (fail-closed) if a word or pause exceeds 2 s (`> DUR_MAX`). It is *plausible* the same machinery labelled training data, but that is not documented in public sources.
- The `ids.n_ipa` table reservation (Q2) hints the training-time input may have included IPA ids that inference never uses; purpose **NOT-VERIFIED**.

### Reference-gap handling (voice prompt → first target word)

**MEASURED:** if GGUF `settings.ref_gap` is on and the voice stream is timed, prefill truncates the voice stream just after its first `END` event (`e`), the model *samples* a gap `DUR(g)` (`draw_gap`, `gap_plan`), and `g` gap frames (the constant `pause_stand_in` frame repeated, or generated frames) are inserted before the first target `START` (`Grammar` seeded in `PAUSE` with `until` from the plan). I.e. the pause between the end of the reference transcript and the first target word is model-chosen, in the same event currency as inter-word gaps — the reference's absolute timing does not leak into the target onset except through this sampled gap. (CoreML prefill pre-computes candidates for `g = 14..100`; this is an optimisation of the same mechanism, not a different semantic.)

---

## Q5. Silence/pause handling; termination (learned vs runtime)

### Learned / model-sampled (within grammar bounds)

- **Inter-word pauses:** the gap `DUR(g)` token sampled in `GAP` phase (1..100 × 20 ms per gap). The pause is realised as generated `FRAME`s (flow-head frames; in the ref-gap prefill case, the constant `pause_stand_in` frame) until the `PAUSE` slot forces the next `START`. Pause *length choice* is the model's; punctuation-driven prosody has no explicit rule in the inference code read — any effect of commas/periods is whatever the model learned from the text prompt (INFERENCE).
- **Leading silence:** before the first `START`, `FREE` phase allows `FRAME`s (and offset `START`s at `>= last_end`), so onset delay is model-chosen; with a timed voice under `ref_gap`, it is the sampled ref gap (Q4). Delivered audio then *trims* it by default (runtime, below).
- **Trailing silence:** `DUR(g)` after the last `END` (→ `TRAIL`), then `EOS` forced at the stated slot. The `parse_stream` check "trailing silence differs from stated pause" confirms trailing frames are part of the stated plan.
- **In-word silence** (stop closures etc.): frames inside `START..END` are ordinary generated frames; no special silence event exists.

### Runtime guards in code (not learned)

| Guard | Where | Effect |
|---|---|---|
| Grammar mask + forced slots (`Grammar::allowed/advance`) | `minitts.cpp:1319-1379` | Legal event order, `END` pinned to stated `DUR`, `START` pinned to stated gap end, `EOS` only after `done == n_units`. The model *chooses* DUR values and frame contents; it cannot choose an illegal sequence. |
| `dur_floor` mask (optional, GGUF) | `minitts.cpp:2828` | First word's stated duration has a runtime minimum. |
| Per-request frame cap `max_frames` | `minitts.cpp:438-450` (`frame_limit`: `min(ceil(3 * r50[lang] * qwen_tokens) + 50, max_frames_cap)`; `r50` = per-language typical frames/token from GGUF) | Hard stop: generation sets `alive=false` when `nfr >= mf` or `stream.size() > 4*mf` (`minitts.cpp:2849,2858`); `res.eos` stays false → surfaced as **cut_short** (`neutts_audio_cut_short`, `runtime/src/neutts.cpp:494-497`; Python `_CUT_SHORT` warning "stopped at the 30 s limit"). |
| Pre-refusal of over-long text | `engine.cpp:make_request:185-192` | If `typical_frames > 1.5 * cap`, the call throws "text is too long … split it" *before* generating. Docs summarise both guards as "one call speaks at most 30 s" (HF card, `runtime/README.md:106`, tests assert `<= 30 s` audio + warning, `tests/test_neutts_mini.py:345-347`). The 30 s figure is consistent with header-default `max_frames_cap=375 × 0.08 s`, but the GGUF value is **NOT-VERIFIED**. |
| Leading-silence trim (`lead_cut`) | `engine.cpp:195-198` | Default-on in the engine (`keep_leading_silence=0` default, `engine.cpp:811,839`); not exposed in the Python `neutts_options`. Word times are shifted accordingly. |
| Sentence splitting (engine option) | `engine.cpp:619-650` (`split_sentences` on `. ! ? … 。！？` + closers), `stream_sentences` concatenates per-sentence audio/times with offsets | Only when stream option `sentences > 0`; each sentence is a separate `Grammar` run (its own `EOS`), times re-based by accumulated duration. |
| Callback stop | audio callback returning 0 (`neutts.h`) | Caller-driven early stop; `cut_short` explicitly returns 0 in that case. |

### Termination verdict

**MEASURED:** termination is a *model-sampled `EOS` event token (id 1) inside a grammar that only permits it after every unit is complete* — neither pure learned behaviour (a free-running model could emit EOS any time; here the mask forbids it) nor a pure runtime length cut (the normal path ends because the model, having placed all words and the trailing gap, samples/forces `EOS` at the `TRAIL` slot; the frame cap is a backstop that fires only on pathological overrun and is *labelled* as such via `ended=0`/`cut_short`). Attention-based termination plays no role. Practically: **runaway/repetition past the text end is structurally impossible in the normal path; truncation mid-text is possible only via the frame cap, and is detectable by the caller** (`stats.ended`, `words_placed < words`, `violations`).

---

## Q6. Training code, supervision, licence; implications vs Pocket-TTS (Apache-2.0)

### Training code availability (MEASURED)

- The repo's `TRAINING.md` and `examples/finetune.py` are **for NeuTTS-Air only**: LLaSA-style finetuning of a Qwen2.5-0.5B backbone on NeuCodec-encoded Emilia-YODAS with eSpeak phonemizer (`phonemizer`/`EspeakBackend`, `finetune.py` imports + `preprocess_sample` phonemization). Air's `TRAINING.md` even ships the speech-token tag list (`<|SPEECH_GENERATION_START|>`, `<|speech_idx|>`, …). **None of this describes Mini 1**, whose GGUF architectures (`minitts`/`minidec`/`voiceenc`) appear nowhere in the training/finetune scripts.
- A tree search over the audited revision found no other training, dataset-preparation or loss code for Mini 1 (only `TRAINING.md`, `examples/finetune.py`, `examples/finetune_config.yaml`). Mini 1 ships: complete *inference* runtime (C++ ggml + Python/Swift/Android/C wrappers + tests), gated weights, and the voice-creation aligner.
- **Supervision signals for Mini 1: NOT-VERIFIED** (no training code to read). From inference formats only (INFERENCE): continuous 512-dim Qwen-tokenizer latents (down-projected to frame space), event streams derived by attention alignment (Q4), and (reference audio, transcript) pairs for voice prompts. Data, mixture, optimisation and any duration/IPA auxiliary losses are not in the public sources read.

### Licence (MEASURED from texts)

- **Repo `LICENSE` = NeuTTS Open License v1.1** (last updated 22 Dec 2026; audited commit is precisely the licence-change commit); the same text is `runtime/LICENSE`. README licence section: "The code, NeuTTS Mini 1 and NeuTTS-Nano are under the NeuTTS Open License 1.1. NeuTTS-Air and NeuTTS-2E are under Apache 2.0."
- Key terms (read in full): free research use; **commercial use is licensed only while the using entity's annual revenue is below the $1,000,000 "Threshold"** (§5; qualified non-profits exempt for non-commercial/research use) — and §5(a) extends that condition to "the Work, Derivative Works, or **Outputs**". Attribution/notice-preservation and changed-file marking on redistribution (§4); patent licence terminates if you sue over the Work (§3); no trademark rights (§7); AS-IS (§8); automatic termination + deletion duty on breach (§11).
- **Weights are HF-gated** (`neuphonic/neutts-mini-1`: "You need to agree to share your Hugging Face information to access this model"; raw `config.json` fetch returned an access-restricted message). Model-card licence summary: NeuTTS Open License 1.1 for the model; **voice encoder wholly Apache-2.0**; **Japanese dictionary BSD-3-Clause** (Open JTalk/NAIST/UniDic).
- **Component licences inside the model files** (`THIRD_PARTY_NOTICES.md`, HF card): parts of Qwen3-TTS (Apache-2.0) — voice encoder = Qwen3-TTS-Tokenizer-12Hz encoder; decoder = its two quantiser output projections + a computed inverse; backbone = Qwen3-TTS text tokenizer (vocab/merges) retained *only to count tokens for the length limit*. Stock voices: FLEURS (CC-BY-4.0, 20 voices) + Mozilla Common Voice (CC0-1.0, `amelia`/`oscar`). Runtime third-party code: ggml/llamafile/llama.cpp-unicode/BPE (MIT), SentencePiece-derived unigram (Apache-2.0), ICU (Unicode License v3), jieba/pypinyin ports (MIT), Open JTalk/MeCab (BSD-3) — `runtime/THIRD_PARTY_NOTICES.md`. (This is a summary of texts read, not legal advice.)

### Compatibility vs an Apache-2.0 ecosystem (INFERENCE, not a legal opinion)

- Pocket-TTS/UPB's stated ecosystem assumption (per task brief: Apache-2.0) permits unrestricted commercial use and redistribution under Apache terms. NeuTTS Open License 1.1 is **not** Apache-2.0: above the $1M-revenue threshold there is simply no licence for commercial use of the Work, derivatives, or outputs; and even below it, §4 notice duties and the HF gate travel with the artefacts.
- Consequences of adoption, by route:
  - **Adopting weights or copying runtime code** into a Pocket-TTS-lineage model/release would import NeuTTS-1.1 conditions into that artefact (and, per §5(a), taint commercial *outputs* above the threshold) — incompatible with a clean Apache-2.0 redistribution and with UPB's reproducibility/freedom-to-redistribute posture; the gated download also blocks byte-identical public reconstruction. The Apache-2.0 *components* (Qwen encoder etc.) do not relicense the whole.
  - **Ideas-only transfer** — reimplementing a *mechanism* (event-stream timings, grammar-constrained decoding, attention aligner) in UPB's own code, trained on UPB's own data — does not copy the licensed Work (code text, tables, weights). That is the route Q7 assumes. Boundary caution (INFERENCE): wholesale copying of code, constant tables (`pause_stand_in` frame, `ATTN_*` offsets tuned to this backbone) or the aligner's tuned heads crosses from idea into derivative code and should be treated as adoption, with the licence consequences above; get a licence review before any code-level reuse.

---

## Q7. Transferable ideas for UPB / Pocket-TTS (explicit phonetic progress verification)

All items below are mechanism transfers (own code, own weights, own data), independent of adopting NeuTTS artefacts. Evidence = the code paths cited in Q3–Q5. Per UPB's evidence rules these are *design inputs*, MEASURED-from-code as descriptions of Mini 1, INFERENCE as claims about Pocket-TTS benefit until measured there.

1. **Interleave symbolic progress events with acoustic frames, generated by the same backbone.** Mini 1's event head emits `START/DUR/END/GAP` tokens in the same autoregressive stream as frames (Q3). For Pocket-TTS's flow-matching backbone the analogue is cheap: one linear head on the backbone state predicting an event class per frame step (and a flow head for the frame itself) — exactly Mini 1's `FlowHead::logits` + `FlowHead::flow` split. Timings then exist *by construction*, causally, with no separate duration model and no post-hoc aligner.
2. **Duration-as-token on a sub-frame grid.** `DUR(d)` commits a word's duration (20 ms units, ≤2 s) *before* its frames are generated; `START/END` offsets (`STEPS=4`) give 20 ms boundary resolution inside 80 ms frames. Transfer: UPB word timings at 4× frame resolution without extra frames; the committed `DUR` also gives an immediate sanity signal (stated duration vs realised frames) at generation time.
3. **Grammar-constrained decoding as a progress verifier (the core transferable idea).** `Grammar::allowed/advance` with an explicit `done` counter over known `n_units` makes skip/repeat/early-EOS *unrepresentable*, and `parse_stream` + stats (`words_placed/words`, `violations`, `ended`, `cut_short`) turn "did it say everything, in order?" into a checkable runtime invariant instead of a post-hoc ASR judgement. For UPB this maps directly onto explicit phonetic progress verification: replace word units with IPA/phoneme-group units (UPB's representation), keep the same FSM shape (per-unit `START/DUR/END`, gap `DUR`, terminal `EOS` only at `done == n_units`), and gate promotion/readouts on the emitted violation stats. Note Mini 1's pointer is word-level only (Q4) — UPB's phoneme-level pointer would be strictly stronger, and the FSM design accommodates it unchanged.
4. **Streaming progress emission before acoustic completion.** `Streamer::step/say` fires a word's timing the moment its `END` event exists, ahead of the decoder. UPB duplex/caption paths can surface phonetic progress causally during generation rather than after utterance end — and, importantly, a *missing* expected `END` within the stated `DUR` is detectable online (the FSM forces `END` at the stated slot, so realisation failure shows up as frame content, not timing drift — see caveat 8).
5. **Self-alignment from the model's own attention for labels and enrolment.** `voice_make.cpp` builds training/enrolment timings with `text_attention` (specific heads), per-word attention pooling, monotonic Viterbi with silence states, and fail-closed refusals (word/pause > 2 s, too many words) plus graded warnings (`VOICE_TIMING` etc.). UPB can produce Pocket-TTS duration/event labels from Pocket's own cross-attention the same way — no external forced aligner dependency, and alignment quality is measurable (spans that hit refusals/warnings are excluded or flagged rather than silently labelled).
6. **Reference-gap normalisation.** Truncating the enrolment stream at its first `END` and *sampling* the gap to the first target unit (Q4) prevents enrolment timing from leaking into target onset. Relevant if UPB enrolment prompts ever condition generation onset.
7. **Honest length governance.** Frame cap derived from text length (`r50` median frames/token ×3 + margin, capped), pre-refusal at 1.5×cap, and a caller-visible `cut_short`/`ended=0` flag instead of silent truncation (Q5). UPB analogue: derive caps from measured frames-per-unit on its own panels, refuse hopeless requests early, and never let a truncated render masquerade as a complete one in readouts.
8. **Caveat / required UPB addition (MEASURED gap in Mini 1):** Mini 1 never verifies that the generated *audio* realises the stated timings — `parse_stream` checks symbolic arithmetic only (Q3). Its word times are intentions, and the FSM pins `END/START` events to the plan regardless of what the frames contain. For UPB, closing the loop means acoustically verifying progress (e.g. re-running the item-5 attention extraction over generated frames, or STIT/ASR checks) against the event plan — that verification layer is UPB's contribution, not something to copy from Mini 1.

**Non-transferable / do-not-copy list:** gated weights and GGUF tables; the Qwen3-TTS-derived decoder/encoder artefacts; `pause_stand_in`/tuned aligner constants as literal code; orthographic-word units as UPB's progress currency (UPB needs phonetic units); Air/Nano eSpeak-NeuCodec machinery (different model family, GPL-adjacent eSpeak path noted in `THIRD_PARTY_NOTICES.md`).

---

## NOT-VERIFIED list

1. Exact GGUF hyperparameters of the released Mini 1 (layers, widths, vocab/table sizes, `settings.steps/temp/text/voice/dur_floor/event_temp/ref_gap/r50/max_frames_cap`, `hangul_pua`, `ids.n_ipa`, loop schedule on/off, `samples_per_frame`): files are HF-gated; header defaults exist but are explicitly overwritten at load. Only architecture *shape* and compile-time constants are verified.
2. Whether `ids.n_ipa > 0` in the released backbone, and what role IPA ids (if any) played in training.
3. Mini 1 training code, data, losses, and duration/event supervision construction; whether `voice_make.cpp`'s aligner is the same one used to label training data.
4. Exact branch semantics of the `c_/v_/t_` guidance branches beyond the `guide()` combination formula.
5. Whether the stated word timings match the realised audio boundaries (no acoustic verification exists in code; no listening/measurement was performed — and none was permitted by the task constraints).
6. Any paper/blog specification of Mini 1 (none linked from card/README).
7. Legal compatibility conclusions in Q6 (summaries of licence texts read; INFERENCE, not legal advice).
8. HF leaderboard/performance claims on the card (quoted as card statements, not reproduced).

## Method note

Files were fetched read-only from `raw.githubusercontent.com/neuphonic/neutts/main` (pinned above) and the HF card page; `config.json` and HF raw README were access-gated and are recorded as NOT-VERIFIED rather than guessed. No model/dataset download, no repo clone, no execution. This audit file is the only file written.


