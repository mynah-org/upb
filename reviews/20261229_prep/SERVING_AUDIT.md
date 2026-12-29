# UPB serving-loop audit for the opt-in M-R2 integration (2026-12-29, Mac-only)

Scope: audit the actual production-relevant serving loop and prepare the
complete opt-in M-R2 integration in that path
(`runtime/cpe/neon_cpe/serving_mr2.py`), with OFF mode bit-exact.
No SSH/GPU work; real `pocket_tts` execution is LAN work (see NOT-verified).

Sources read in full:

- `runtime/cpe/neon_cpe/serving_bridge.py` — `generate_with_cpe`, the loop the
  wrapper copies (mirrors `PhonemeBatchTTS.stream` prefix/CFG/EOS/Mimi layout).
- `reviews/20261229_night/stage0/controller_gen.py` — eval harness fork with
  the Track-A controller hooks and the OFF-parity precedent.
- `reviews/20261229_c3/controller.py` — `StreamingController`, presets R/M2,
  `FrameSignals` verifier fields and serving contract.
- `reviews/20261229_mr2/MR2_PROTOCOL.md` — Tier-1/Tier-2 success matrix,
  continuous-verifier rule, verified Mimi temporal facts.
- Upstream reference `/private/tmp/upb_upstream_main/repo/pocket_tts`
  (`TTSModel.generate_audio_stream/_generate/_decode_audio_worker`,
  `FlowLMModel`, `MimiModel.decode_from_latent`, streaming conv/state).

Note on naming: `PhonemeBatchTTS.stream` does not exist in the upstream
checkout; the upstream production path is `TTSModel.generate_audio_stream`
(threaded latent generation + Mimi decode worker). The bridge mirrors the
UPB-internal `PhonemeBatchTTS` variant (historical copies under `reviews/`).
The audit therefore covers both: the bridge loop (what the wrapper copies)
and the upstream threaded path (where true streaming production differs).

## The production-relevant loop today (bridge, lines 36-163)

Per utterance: seed (`manual_seed` + CUDA, 66-68) → CPE prefix (`encode_texts`,
73-79) → voice projection + right-aligned CFG prefix rows (cond, null; 84-101)
→ fresh `init_states(flow_lm, R, width+max_frames+2)` with per-row pads
(97-101) → per frame (110-134): `input_linear`, prefix cat on frame 0,
`transformer(inp, state)`, `out_norm`, optional `z_proj`, `increment_steps`,
`z_all = out[:, -1].float()` (120), guided
`z = z_null + cfg*(z_cond - z_null)` (121), ONE
`(temp**0.5)*torch.randn(1, ldim)` draw (122),
`decode(partial(flow_net, z), noise, n_steps)` (123),
`eos_val = out_eos(z)` (124), countdown arm/decrement, break WITHOUT keeping
the latent when countdown hits 0 (125-131), else keep latent (normalized CPU
copy) and feed it back expanded to both CFG rows (132-134). At exit: denorm
all kept latents and ONE single-shot
`mimi.decode_from_latent(lat_raw[None], fresh mstate)` (137-153). No
controller, no per-frame decode, no cancellation point, no receipt beyond
`{latents_raw, waveform, frames, hit_max_frames, segment_length,
cpe_prefill_ms, decode_ms}`.

Upstream threaded production differs materially (see divergences below):
generation thread → unbounded `latents_queue` → decode thread →
`result_queue` → generator yields; `stop` event cancellation with joins in
`finally` (`tts_model.py:841-894`).

## Findings per audit item

### 1. Mimi streaming decode + flush (chunk >= 2 latents; trailing audio)

- Bridge: single-shot decode of the whole utterance at the end (one call,
  fresh state). Nothing is streamed; EOS/max exit cannot lose audio beyond
  what the single call returns.
- Harness (`controller_gen.py:221-224, 267-289`): when CTRL on, latents are
  buffered and Mimi-decoded streaming in chunks of >= 2 frames
  (`decode_from_latent` + `increment_steps(ratio*K)`) purely to sense RMS;
  the returned waveform still comes from the final single-shot decode
  (314-320), so sensing chunks never reach the output.
- Upstream worker (`tts_model.py:540-587`): decodes every queued frame in
  one call, "the first frame never waits" (544-545); a 5 ms fade-in is
  applied to the first chunk only (526-529); chunks are the output.
- Flush mechanics (source-verified): `StreamingConvTranspose1d.forward`
  (`modules/conv.py`) emits each call's output minus a `K-S` sample tail
  held in `partial` state for the next call. Composed over the decoder
  upsampling stack, the final call's tail (order one latent frame of
  waveform) stays in `mimi_state` and is dropped at teardown in BOTH the
  single-shot and streaming paths — no path flushes it, and the wrapper
  must not invent dummy latents to force it out. Per-call output length is
  otherwise exactly `K * 1920` samples (stride-exact upsampling;
  stream convs preserve length), which is what makes harness-style
  per-frame RMS slicing (`_pcm[f*spf:(f+1)*spf]`, 274-276) well-defined.
- The >= 2 chunk rule is a MEASURED serving quantization from Track A
  (12f->13f trails, MR2_PROTOCOL.md Mimi facts), not a mechanical minimum:
  1-latent decode calls are length-valid through the decoder. The wrapper
  keeps `chunk_latents=2` default for calibration parity with the harness
  and flush-decodes a trailing 1-latent remainder at normal termination
  (native EOS / bounded / controller), trimming chunk audio to the
  inclusive stop frame. On cancellation the pending partial chunk
  (<= 1 frame at default) is deliberately discarded undecoded.
- Wrapper waveform modes: `streaming_waveform=True` (default) concatenates
  streaming chunks incl. flush (single decode cost; chunk-boundary
  numerics may differ bitwise from single-shot on real Mimi — LAN-verify);
  `False` mirrors the harness (sensing chunks discarded, waveform from
  final single-shot decode, double decode cost, waveform identical to
  bridge given identical kept latents).
- Divergence: neither bridge nor harness applies upstream's 5 ms fade-in;
  frame-0 RMS is therefore sensed on unfaded audio in harness-calibrated
  thresholds. Wrapper mirrors harness (no fade) deliberately.

### 2. CFG cond/uncond branches (which z feeds the heads)

- Bridge computes `z_all` rows [cond, null] (CFG on) then guided `z` (120-121).
  The sampling decode and `out_eos` both read guided `z` — the EOS logit is
  on `z_guided`, never on a branch row.
- Controller contract (`controller.py:139-148`): learned heads MUST read
  post-sigmoid output on `z_cond.float()` (progress) / raw logit on same
  (ending); `eos_logit` under CFG is `out_eos(z_guided)` — the wrapper feeds
  exactly the bridge's `eos_val`. `z_cond` = row 0 (`z_all[0:1]`), or the
  sole row when CFG off. Raw-logit wiring fails closed in the controller
  (out-of-range -> `FAILED_NUMERICAL`, 672-679); the wrapper passes callback
  outputs through unclamped so that guard stays authoritative.
- Branch EOS diags (`eos_cond`/`eos_null`) cost two extra `out_eos` calls
  per frame (harness always pays this, `controller_gen.py:248-252`). The
  wrapper makes them opt-in (`collect_branch_eos=False` default): they draw
  no RNG, so ON sampling is unaffected either way, but OFF parity never
  pays them (OFF delegates, below).

### 3. Causal frame indexing (pre-sample heads vs post-decode RMS/verifier)

- Heads for frame t read `z_t` BEFORE latent t is sampled (bridge order:
  transformer → z → noise → flow decode). RMS/verifier for frame t exist
  only AFTER latent t is Mimi-decoded. `StepResult.frame` is the inclusive
  index just consumed; the loop breaks after emitting that frame
  (`controller.py:149-153, 178-183`).
- Consequence of the 2-latent decode chunk: the step for frame t runs after
  frame t+1 has already been sampled (and its RNG/transformer compute
  spent). On a stop verdict the wrapper truncates kept latents, trail, and
  chunk audio to `result.frame` inclusive — at most `chunk_latents-1`
  sampled frames are wasted per stop, never emitted. Every EMITTED frame
  is stepped exactly once (loop steps + exit drain steps); the single
  exception is the numerical path (next item).
- Native EOS check precedes keep/step per frame (bridge order): the
  EOS-break latent is neither kept nor stepped. If native EOS fires while
  a 1-frame chunk is pending, the drain flush-decodes and steps the pending
  kept frames, so the trail still covers every emitted frame and
  `native_eos_frame` records the break frame separately. Precedence when
  several ends coincide — numerical > controller > native > bounded — is
  recorded via `termination_source`; in presets R/M2 a native-EOS end is
  explicitly NOT a Tier-1/2 success (`completeness=native_eos_unverified`,
  harness vocabulary at `controller_gen.py:305-313`).
- Controller hard bound fires at `t >= max_frames-1` (`controller.py:791-792`).
  The wrapper fail-closes misconfiguration before seeding: controller
  `max_frames` must be <= generation `max_frames` (equal is the intended
  deployment), and RMS/verifier presets require `mimi is not None`.

### 4. Per-request state isolation

Fresh per call in the wrapper (all locals): flow `state` (KV/pads),
streaming `mstate_stream`, kept/pending/chunk buffers, trail, and the
caller-supplied controller + verifier instances (one per request by
contract; wrapper calls `verifier.reset()` at start when present for safe
sequential reuse, never concurrent reuse). No module-level mutable state
(the controller module cache is read-only after load). Interleaved
streaming generators over separate model stubs are test-verified isolated.
Upstream contract is the same shape: `TTSModel` generation is NOT
thread-safe, separate instances for concurrency (`tts_model.py:612-613,
690-693`); one in-flight request per model instance remains the LAN rule —
the wrapper adds no locking and must not be called concurrently on one
model instance.

### 5. Batched requests with different lengths

The mirrored loop is batch-shaped ONLY in the CFG sense (R ∈ {1,2} rows,
right-aligned prefix pads, shared `x_lat` broadcast, joint countdown on
guided z). There is no multi-utterance batching anywhere in the
production-relevant path: bridge is one utterance per call; upstream is
batch-size-1 with model_state per text chunk (`copy_state` deepcopy,
`tts_model.py:827-828`). Different utterance lengths therefore never
interact today. `generate_batch_with_cpe_mr2` is a documented sequential
per-row loop (`mr2_for_row(i)` must mint a fresh controller/verifier per
row); each row re-seeds and rebuilds all state. True padded batching with
per-row EOS retirement, per-row Mimi chunking, and per-row controller
steps is NOT implemented (LAN item): it contradicts the sequential
verdict/truncation semantics above and would need masking in every
stateful module, not just prefix pads.

### 6. Cancellation / interruption

- Bridge (sync): no cancellation point — runs to EOS or max_frames.
- Upstream streaming: consumer close sets the shared `stop` event and
  joins both threads in `finally` (`tts_model.py:886-894`); a normal chunk
  completion must NOT set it (multi-chunk texts reuse the event, 889-890).
  The generation loop polls `stop.is_set()` per frame (992) and the decoder
  drains queued latents before exiting — audio already sampled at cancel
  time is still decoded/emitted by the worker until the None sentinel.
- Wrapper streaming (`stream_with_cpe_mr2`): pull-based generator;
  `gen.close()` raises `GeneratorExit` at the yield point. Cleanup runs
  exactly once (drop state refs, `on_cleanup(receipt)` hook, verifier
  `close()` when present, publish receipt into `receipt_out` — the
  generator return value is lost on `close()`, hence `receipt_out`).
  Pending partial chunk audio (<= chunk_latents-1 frames, not yet decoded)
  is discarded; already-yielded chunks stand. Receipt reason `CANCELLED`.
  Sync `generate_with_cpe_mr2` has no mid-call cancellation (bridge parity);
  its cleanup path is identical minus the cancel reason.

### 7. Recovery / bounded failure surfacing

- Every ON exit carries an explicit reason (`FAILED_BOUNDED`,
  `FAILED_NUMERICAL`, `FAILED_STALLED`, `FAILED_BABBLE`, `FAILED_OMISSION`,
  `FAILED_REPETITION`, `FAILED_UNCERTAIN_END`, Tier-1/2 completes, native
  EOS, cancelled, execution error) — never a silent success (protocol
  matrix, MR2_PROTOCOL.md:20-41; controller fail-closed rules,
  `controller.py` module docstring).
- Non-finite latent/EOS: wrapper checks after the native-EOS break (harness
  order, `controller_gen.py:263-265`): the frame is not kept/stepped,
  termination is `FAILED_NUMERICAL`/`wrapper_numerical_check`, pending
  kept frames are flush-decoded for waveform completeness but intentionally
  NOT stepped (`unstepped_frames` in receipt — the one trail exception).
  Non-finite head/RMS/verifier signals instead step into the controller,
  whose finite checks latch `FAILED_NUMERICAL` at that frame
  (`controller.py:656-661`) with the frame emitted inclusively.
- Bounded recovery windows, babble guard, stall detection are controller
  internals (pause_budget/recovery_attempts in presets R/M2); the wrapper's
  job is only to keep stepping every emitted frame so those paths can fire,
  and to validate the hard-bound alignment up front (item 3).
- Exceptions propagate after cleanup (receipt gets `FAILED_EXECUTION`);
  `on_cleanup`/verifier-`close` hook failures are recorded
  (`cleanup_error`/`verifier_close_error`), never masking the outcome.

### 8. Memory release

State lives in plain dicts of tensors (`init_states`:
`modules/stateful_module.py:11-26`): flow KV sized
`width+max_frames+2` positions per row, Mimi streaming state sized
`(max_frames+2)*ratio`. There is no explicit free API in pocket_tts;
release = dropping the dict references (wrapper `finally`: state =
mstate_stream = None, buffers cleared, `resources_released=True` in
receipt, then the optional `on_cleanup` hook where LAN can assert/record
allocator state, e.g. CUDA memory stats). Controller memory is O(1) plus
the bounded RMS ring (`rms_window`, default 512). Wrapper buffers are
O(frames) small tensors (kept latents <= max_frames x ldim) plus, in sync
streaming-waveform mode, the concatenated waveform — same order as the
bridge's own latents+waveform returns. CUDA caching-allocator retention
after ref-drop is a LAN measurement (NOT-verified below).

### 9. Backpressure (yield cadence vs step cost)

- Wrapper stream: one yield per decoded chunk (default 2 latents = 160 ms
  of audio at 12.5 fps), pull-based — generation pauses while the consumer
  does not pull, at most one chunk in flight, nothing unbounded.
  Upstream instead runs two threads with unbounded queues
  (`queue.Queue()`, `tts_model.py:842-843`): a stalled consumer lets
  latent/audio queues grow without bound (each item small, count unbounded).
- Per-frame added cost when ON (measured into `receipt["overhead_ms"]`):
  heads (two linear probes on z_cond in deployment; Stage-3 verifier
  emission net dominates per MR2_PROTOCOL cost structure — continuous from
  frame 0, never gated), streaming Mimi decode (only when
  `streaming_waveform=True` is this not double-decoding; sensing-only mode
  pays decode twice), controller step (pure Python; dominated by sorting
  up to `rms_window`=512 floats for the winsorized p90 — trivial vs a
  transformer step, but see CUDA-graph risk below). The Tier-2 DP itself is
  O(L) tiny state (~11 KB, protocol doc); the wrapper only calls
  `observe_audio` per chunk and `frame_signals` per frame.
- CUDA-graph risk (flagged, NOT-verified): the bridge docstring notes the
  decode loop runs after/inside a CUDA-graph regime in the hybrid
  `PhonemeBatchTTS` serving variant. Per-frame Python head/controller calls
  between transformer steps are compatible only with a per-step graph
  (i.e. graph captures one step: inputs in → z/latent out, Python control
  outside). A whole-loop capture would break. LAN must confirm which
  regime production uses before enabling ON in that path; the wrapper as
  written is eager-mode correct.

### 10. OFF-mode bit-exact parity (zero added RNG/tensor ops)

By construction, strongest form: `mr2=None` delegates to
`serving_bridge.generate_with_cpe` itself — the wrapper adds literally no
ops in OFF mode (receipt derived from the bridge return dict; trail/eos
trace empty by design since recording them would be added work).
Precedent: the harness OFF path runs "no decode in the loop" and is
bit-identical to its fork base (`controller_gen.py:1-16`), with its parity
probe exempting the 60-frame probe row from controller stops (220) — a
controller stop during the probe otherwise (correctly, fail-closed)
breaks parity loudly. ON mode preserves the bridge op order exactly
(same seeding, same single `torch.randn` per frame before flow decode,
same decode/EOS/countdown order); head/controller/verifier callbacks are
contractually forbidden from drawing global RNG (private Generator rule,
module docstring), and branch-EOS diags (default off) draw none.
On-mode latents up to any stop are therefore the bridge latents for the
same seed/inputs — test-verified including post-call RNG state equality.

### 11. Termination receipts

Every call (OFF sync, ON sync, ON stream incl. cancel/error after
validation) fills a receipt dict. ON keys:
`termination_reason`, `termination_source`
(controller|native_eos|wrapper_numerical_check|max_frames|cancelled|
exception|legacy_bridge), `completeness`
(complete|failed|native_eos_unverified|failed_bounded|cancelled),
`controller_state`, `controller_frame` (inclusive StepResult.frame or
None), `stop_frame` (last emitted index, -1 if none), `frames`,
`hit_max_frames` (loop exhausted max_frames iterations — prefer
`termination_reason` when they disagree), `native_eos_frame`,
`unstepped_frames` (numerical path only), `trail` (one entry per stepped
emitted frame: frame, eos_logit, r_cap, r_frac, ending_logit, rms_db,
controller_state, should_stop, optional eos_cond/eos_null, optional
verifier fields), `eos_trace` (includes the non-kept EOS-break frame),
`overhead_ms` {heads, rms_decode, controller_step[, final_decode]},
`preset`, `mr2_enabled`, `resources_released`, `cancelled`, and the legacy
bridge keys `latents_raw`, `waveform` (sync only; None in stream receipts),
`segment_length`, `cpe_prefill_ms`, `decode_ms`. OFF receipts carry the
same key set with controller/trail fields empty (above).

## Bridge vs upstream divergences the integrator must know

1. EOS gating: upstream ignores EOS for the first 6 frames and stops at
   `eos_step + frames_after_eos` (`tts_model.py:998-1005`); the bridge arms
   countdown from frame 0 (default threshold -1.0, countdown 1). The
   wrapper inherits BRIDGE semantics (harness-probed path). If LAN wires
   the wrapper into the upstream threaded path instead, EOS semantics
   change — decide explicitly, do not mix silently.
2. Decode threading/chunking: upstream decodes queued frames in the worker
   (first frame never waits) with 5 ms fade-in; bridge decodes single-shot
   at the end without fade. Wrapper sensing decode mirrors the harness
   (2-frame chunks, no fade) for threshold calibration parity.
3. Noise clamp: upstream `FlowLMModel.forward` supports trunc-normal
   clamping (`flow_lm.py:170-175`); bridge always draws plain normal.
   Wrapper inherits bridge (one draw, plain).
4. Text chunking/teacher forcing (upstream long-text splitting, warmup
   latents) has no bridge counterpart; the wrapper is single-chunk like
   the bridge. Multi-chunk production texts would run one wrapper request
   per chunk with a fresh controller each — Tier-2 DP prefix continuity
   across chunks is then a LAN design question (protocol requires
   continuous DP from frame 0 of the UTTERANCE).

## Wrapper decisions (summary for the integrator)

- API: `generate_with_cpe_mr2(...) -> (waveform, receipt)` (sync, bridge-
  shaped args + `mr2=None|Mr2Config` + injectable `helpers` seam);
  `stream_with_cpe_mr2(...)` generator (+ `receipt_out`); 
  `generate_batch_with_cpe_mr2` sequential per-row loop. Controller types
  load from `UPB_MR2_CONTROLLER_PATH`, else sibling `controller.py` (LAN
  promotion target), else `reviews/20261229_c3/controller.py`.
- Protocols: `ProgressHeads.r_cap/r_frac(z_cond)`, `EndingHead(z_cond)`,
  `Verifier.observe_audio(pcm, first_frame)` /
  `VerifierFrame frame_signals(frame_index)` (+ optional reset/close).
  LAN Stage-3 trained nets implement these without wrapper changes.
- Strict precedence and inclusive-stop truncation as in items 3/7.

## Tests (stubbed fakes, Mac CPU)

`tests/test_serving_mr2.py` — fakes mirror bridge ops exactly (see test
docstring). Covers: OFF parity vs direct bridge (latents + waveform +
post-call RNG state), ON controller stop + receipt/trail/overhead fields,
ON-never-complete == OFF latents/RNG, flush emits trailing 1-frame chunk
(Mimi calls [2,1]), stream cancellation cleanup (receipt_out CANCELLED,
hook exactly once, refs released), interleaved-generator isolation,
fail-closed validation, numerical-frame semantics, per-row batch factory.

Exact run output (2026-12-29, this Mac):

```
$ python3 -m pytest -q tests/test_serving_mr2.py
.........                                                                [100%]
9 passed in 0.73s
$ python3 -m pytest -q tests/test_c3_controller.py
................................................                         [100%]
48 passed in 0.16s
```

## NOT verified (LAN items)

- Real `pocket_tts` execution of either path (bridge or wrapper) — no
  pocket_tts/weights/GPU on this Mac; stubs only.
- Real Mimi chunked-streaming vs single-shot numeric equivalence, actual
  flush tail length in samples, and the >=2 served quantization on the
  production weights.
- `PhonemeBatchTTS.stream` call-site wiring in the hybrid serving variant
  and its CUDA-graph regime (per-step vs whole-loop) — wrapper is
  eager-correct; graph compatibility unconfirmed.
- Head/verifier callback costs at serving rate (Stage-3 nets do not exist
  yet); overhead_ms accounting is implemented but uncalibrated.
- Memory release under CUDA (allocator retention after ref-drop) and
  multi-request concurrency on one model instance (assumed forbidden,
  upstream contract).
- True padded multi-utterance batching (by design not implemented).
- Controller promotion into the deployed tree (`controller.py` next to
  `serving_mr2.py`) or `UPB_MR2_CONTROLLER_PATH` on workers, with SHA-256
  deployment records per repo rule 10.

