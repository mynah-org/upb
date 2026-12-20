# Prefill architecture verification (2026-12-21T00:05Z)

Question (Neon #17 unverified item 3): does decoding prefill
prompt+text once (no discrete per-step consumed text token), which
would make Track C route C (per-step token logging) ill-defined and
route A (prefix-position patching) the natural intervention site?

Source read on dgx:
`~/upb-remote-evacuation-20261129/upb-pocket-tts/pocket_tts/models/tts_model.py`
- `_generate`: text tokens (`prepared`) are run once through
  `_run_flow_lm_and_increment_step(text_tokens=prepared)` ("Prompting
  text"), filling the flow-LM KV cache (`_expand_kv_cache`,
  `_LinearKVCacheBackend` in `modules/attention.py`).
- `_autoregressive_generation`: each AR step inputs only the
  previous latent (NaN BOS for step 0) and attends to the cached
  prefix. There is no per-step text-token consumption.

Conclusion (MEASURED from source): prefill architecture confirmed.
Route A patches prefix positions during the single prefill; donor
activations at layer L, position S enter the KV cache of layers
>= L and condition every AR step. Route C as originally framed
(per-step consumed-token logging) does not correspond to anything
in this architecture; a Stage-2 variant would need AR-step state
capture + attention-to-S readout instead. This closes Neon #17
unverified item 3.
