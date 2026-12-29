# Track B — tiny acoustic verifier candidates: Mac feasibility benchmark

Computational feasibility ONLY. All modules are untrained (seed 0 random init), timing inputs are synthetic random tensors, and no recognition accuracy is claimed or measured. Zero SSH/GPU, no training, no torchaudio; the DP consumer contract is `reviews/20261229_arch/g50_dp.py` (logp rows [blank, phones...] plus a VAD flag per 50 Hz subframe).

## Machine and method

- Platform: macOS-26.5.2-arm64-arm-64bit; torch 2.7.1; CPU threads (torch default): 4; MPS available: True.
- Input: log-mel [B, T, 64] at 50 Hz (24 kHz, STFT 25 ms window / 20 ms hop, n_fft = window = 600, center=False, in-code HTK mel filterbank). Output: CTC log-probs [B, T, 65] (index 0 = blank) + VAD logit [B, T], shared heads for every candidate.
- Latency: streaming `step(state, chunk)` with chunk = 1 frame; 25 warmup steps, then median of 300 steps (B=1) / 200 steps (B=8, B=32), `time.perf_counter` per step, eval + no_grad. MPS (when present) synchronises per step.
- MACs: analytic manual count per output frame per batch element (Linear in*out; conv Cout*Cin*k; GRU 3*(in*h+h*h); heads included; biases/norms/activations/elementwise gates/log-softmax excluded), scaled by 50 frames/s. This is a FLOP-side estimate, not a profiler measurement.
- Budget tested: < 2.0 ms per subframe, CPU, single stream (B=1).
- Algorithmic latency: 0 lookahead frames for every candidate (strictly causal; future-perturbation invariance is unit-tested). The framing itself needs the 25 ms analysis window to close before frame t exists, then one frame per 20 ms hop.

## Feature extraction (STFT + mel, whole file, batch framing)

- No readable wav under ``; synthetic noise used (4.80 s at 24000 Hz).
- Median of 50 runs: 0.361 ms/file = 0.075 ms per second of audio (0.0015 ms per 20 ms frame equivalent).
- Batch framing only (`center=False`); a streaming framing wrapper (buffer last window-1 samples) is future work, not measured here.

## Candidates

| Candidate | Params | MACs/s audio | CPU ms/subframe B=1 | CPU B=8 | CPU B=32 | MPS ms/subframe B=1 | State B/stream | Context |
|---|---|---|---|---|---|---|---|---|
| mlp | 33,346 | 1.65M | 0.032 | 0.060 | 0.071 | 0.600 | 0 | 1 fr (20 ms of hops) |
| conv | 54,210 | 2.67M | 0.301 | 1.606 | 6.206 | 2.061 | 7,680 | 31 fr (620 ms of hops) |
| gru64 | 29,250 | 1.44M | 0.048 | 0.071 | 0.087 | 0.924 | 256 | unbounded (GRU state) |
| gru128 | 83,010 | 4.11M | 0.043 | 0.082 | 0.121 | 0.909 | 512 | unbounded (GRU state) |
| hybrid | 54,210 | 2.67M | 0.163 | 0.652 | 2.549 | 1.751 | 1,792 | unbounded (GRU state); conv FE 7 fr |

## Verdict

- Cheapest candidate under budget (any context): **gru64** — 1.44M MACs/s, 0.048 ms/subframe CPU (B=1), context: unbounded (GRU state), state 256 B/stream, 29,250 params.
- Cheapest contextual candidate under budget (context > 1 frame): **gru64** — 1.44M MACs/s, 0.048 ms/subframe CPU (B=1), context: unbounded (GRU state), state 256 B/stream, 29,250 params.
- Context cost honesty: the MLP's 1-frame context is almost certainly too little for phone recognition in practice; that is an accuracy question this benchmark deliberately does not answer. Among contextual candidates the cheapest by MACs is the verdict above; its context is carried state (GRU) or a fixed 620 ms receptive field (conv — see table), at the stated state bytes.
- All candidates are far below the ~1.3M-param emission-net target in the M-R2 protocol, so parameter count is not the binding constraint at this scale; per-step overhead (kernel launch / op count) dominates the measured latency.

## Limits

- Untrained weights; synthetic Gaussian features. Real log-mel distributions change numerics (denormals, saturation) only marginally, but no accuracy/recall/false-alarm claim follows.
- Single machine, single run; medians over >=200 steps after warmup, but absolute ms will vary with load/thermals/threads.
- MPS numbers are per-step synchronised wall times on tiny tensors and mostly measure launch overhead, not compute.
- MACs exclude elementwise/norm/bias/log-softmax work. The conv streaming step additionally copies (buffer+chunk) tensors to build each layer's extended input; that copy/launch overhead is included in the measured latency, not in the MAC count.

## Reproduce

```bash
python3 reviews/20261229_prep/bench_b.py
python3 -m pytest -q tests/test_verifier_candidates.py
```
