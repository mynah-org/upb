# From-First-Principles Architectures for Finite, Structurally Controlled UPB Generation

> [!IMPORTANT]
> **Independent design challenge — NO GO granted.** This document analyzes the termination and controllability problem from first principles without anchoring on C3/M1. It proposes architectures ranging from zero-backbone-change governance to fully EOS-free generation. No training run, deployment, or contract change is authorized here.

> [!NOTE]
> **Input & Evidence Provenance**
> - **Prompt bundle verified:** `END OF INPUT` marker received; **10 `FILE:` sections** (9 unique files; `upbn/objective3.py` appears in two overlapping slices: lines 88–363 and 357–441).
> - **Supplementary read-only checkout reads (Mac, no GPU/weights/data):** `reviews/20261229_c3/UPSTREAM_SYNTHESIS.md` (lines 221–454, truncated in bundle), `reviews/20261229_night/stage0/controller_gen.py`, `upbn/progress_labels.py`, `upbn/train.py` (lines 1–250), `upbn/encoder.py` (lines 1–310), `upbn/acquire3.py` (lines 680–730), plus targeted greps in `upbn/` and `docs/`.
> - **Epistemic labels used throughout:** `[MEASURED]` = read directly in code/receipts; `[REPORTED]` = upstream/author claim not reproduced here; `[INFERRED]` = logical consequence of measured code/math; `[HYPOTHESIS]` = testable prediction without UPB evidence yet; `[UNVERIFIED]` = missing inspection/measurement.

---

## 1. First-Principles Diagnosis: Why Emergent EOS Fails Structurally

In Pocket TTS + UPB, a single scalar logit `out_eos(z_guided)` is asked to solve four distinct problems at once: linguistic tracking, realization verification, pause discrimination, and termination authority. That conflation produces six coupled failure modes:

1. **No explicit consumption state `[MEASURED: train.py:223-242, controller_gen.py:194-206]`.**
   The static prefix `[bos_before_voice, v_emb, t_emb]` is never mutated, popped, or masked as speech progresses. The 24-layer transformer must implicitly integrate "which IPA segments have already been acoustically realized in $y_{<t}$?" inside its residual stream $z_t \in \mathbb{R}^{1024}$.
2. **Absorbing silence attractor & TF→FR distribution shift `[MEASURED: TRACKA_RECEIPT.md, C2_READOUT_RECEIPT.md, UPSTREAM_SYNTHESIS.md §3.1]`.**
   Once the generator emits a few silence frames, autoregressive conditioning pushes it into an out-of-distribution post-speech silence basin rarely seen during teacher forcing (upstream keeps only `TRAIL_SEC = 0.2 s` = 2.5 frames). There, `out_eos(z_t)` can stay $< -4$ or $< -8$ for 5–25 s. Teacher-forced progress/ending heads fit almost perfectly (`MSE 0.0995 -> 0.00255`, `BCE 0.691 -> 0.0136`), and guided-EOS/M0/D3/C2 teacher-forced losses do not move free-running stopping.
3. **Extreme frame-level class imbalance & asymmetric cost `[MEASURED: objective3.py:96-102, train.py:181]`.**
   A 6 s utterance (75 frames) carries 1 positive EOS slot vs 74 negatives under `eos_weight = 0.1` alongside `flow_loss`. Premature EOS permanently truncates speech; delayed EOS barely perturbs teacher-forced loss. Note also upstream `#347` `[MEASURED: UPSTREAM_SYNTHESIS.md §2.3]`: maintainer reports threshold tuning, EMA, LR cooldown, and an extra stop loss all failed to cure data-driven end-repeats; only cleaner aligned data (`Dora` + CTC re-alignment) fixed it.
4. **CFG branch extrapolation poisons the stopping logit `[MEASURED: controller_gen.py:238, 241]`.**
   Serving evaluates $z_{\text{guided}} = z_{\text{null}} + \gamma(z_{\text{cond}} - z_{\text{null}})$ with $\gamma = 2$, where $z_{\text{null}}$ sees **no text and no voice** (`[bos_before_voice, bos, y_{<t}]`). Thus $z_{\text{guided}} = 2 z_{\text{cond}} - z_{\text{null}}$ extrapolates away from a textless audio-continuation LM whose silence prior says "keep continuing silence." By contrast, the C2 progress head read **`z_cond`** (post-sigmoid) and achieved free-running **MAE `0.039` vs clock `0.144`** (`CI95 [-0.115, -0.085]`) `[MEASURED: C2_READOUT_RECEIPT.md]`.
5. **Information-theoretic Bayes-error wall on decoded RMS `[MEASURED: TRACKA_RECEIPT.md]`.**
   Energy $E_t$ is not a sufficient statistic for remaining linguistic content: quiet final words (`it12428`, `pt10250`) and genuine internal pauses $> 0.96\text{ s}$ (`it10446`, internal pause p99 = `0.8 s`) have low $E_t$ with $R_t > 0$; babble (`yo__2150`) has high $E_t$ with $R_t = 0$. Result on torture battery v1 (`n=616`): `trail>2s = 0/616` PASS, but `p95 = 1.04 s` FAIL (structural 12f = 0.96 s floor) and adjudicated content cuts `11/616 = 1.79%` FAIL. No RMS threshold tuning can cross that Pareto wall.
6. **Ramped-EMA drift across 500-step acquisition forks `[MEASURED: EMA_KERNELS.md]`.**
   With UPB's ramped decay `min(0.999, (1+s)/(10+s))` and step reset on `--init-from`, a 500-step fork retains parent weight **`1.669e-18`** (mean age `50.1` steps, 86.5% mass in last 100 steps, ESS `106.2`). Even if a parent checkpoint has well-calibrated emergent EOS, a 500-step acquisition fork can erase it completely because the parent is effectively gone from the delivered EMA.
7. **The 12.5 Hz Mimi latent deletion wall `[MEASURED: UPB_TRANSFER.md Wave 18]`.**
   At `80 ms/frame`, short stops/taps/unstressed phones are **$< 1$ frame**. Open-vocabulary sequence heads on 12.5 Hz Mimi latents hit CTC PER `0.51` (deletion share `0.65`) and RNN-T PER `0.50` (deletion share `0.42`). Any architecture assuming 1-phone-per-frame advancement or open-vocab 12.5 Hz phonetic recognition will fail on fast speech and short consonants.

### The Core Separation Principle

Finite, reliable generation decomposes stopping into **four orthogonal responsibilities**:

| Responsibility | Question | Where it belongs |
|---|---|---|
| **1. Content cursor $u_t$** | Which units of the known target IPA $S=(s_1,\dots,s_L)$ have been spoken? | Explicit monotone state (never guessed implicitly from an unmutated prefix) |
| **2. Acoustic realization / integrity $v_t$** | Did $y_{\le t}$ actually sound like $S_{1:u_t}$ (no skip, repeat, stall, babble)? | Post-sample causal verifier or closed-loop observation (not pre-acoustic plan) |
| **3. Timing & pause mode $m_t$** | Is frame $t$ active speech, budgeted internal pause, or terminal decay? | Separate pause/tail budget state machine (GAP ≠ TRAIL ≠ SPEECH) |
| **4. Termination authority** | Continue, recover (bounded), stop `COMPLETE_*`, or fail `FAILED_*`? | Deterministic fail-closed code (never a raw logit) |

```mermaid
flowchart LR
    subgraph Current["Current Pocket/UPB (Conflated)"]
        T0["Static IPA prefix"] --> BB0["24L Causal Transformer"]
        BB0 --> ZG0["z_guided = 2*z_cond - z_null"]
        ZG0 --> FL0["flow_net -> y_t"]
        ZG0 --> EOS0["out_eos logit (unbounded)"]
    end

    subgraph Target["Decoupled Finite Control"]
        T1["Known IPA S = (s_1..s_L)"] --> CUR["Cursor / Plan / Queue u_t"]
        CUR --> BB1["Backbone (z_cond, z_null)"]
        BB1 --> FL1["flow_net(z_guided) -> y_t"]
        FL1 --> DEC["Mimi Decoder (50 Hz tap + PCM)"]
        DEC --> VER["Post-sample Verifier / RMS v_t"]
        BB1 -. "z_cond only (not z_guided)" .-> CTL["Temporal / Mode State"]
        VER --> FSM["Deterministic Fail-Closed FSM"]
        CTL --> FSM
        FSM -->|"CONTINUE / PAUSE / TAIL / STOP / FAIL"| CUR
        FSM --> OUT["Audio + Explicit Reason"]
    end
```

---

## 2. Shared Cross-Cutting Contracts

Every candidate below inherits these exact facts and contracts so comparisons are apples-to-apples.

### 2.1 Measured UPB / Pocket TTS Basis

| Quantity | Value | Status |
|---|---|---|
| Latent frame rate / duration | `12.5 Hz` (`F = 0.08 s = 80 ms/frame`) | `[MEASURED: controller.py:86, FINDINGS_LOG:123]` |
| Audio sample rate / samples per frame | `24 kHz`, `1920 samples/frame` | `[MEASURED: controller_gen.py:263, FINDINGS_LOG:123]` |
| Latent dim (`ldim`) | `32` (normalized by `(lat - emb_mean) / emb_std`) | `[MEASURED: objective3.py:173, FINDINGS_LOG:123]` |
| Backbone depth / model dim (`d_model`) | `24` transformer layers, `1024` dim | `[MEASURED: encoder.py:88, FINDINGS_LOG:88, RESEARCH_TOOLS:1587]` |
| `z_proj` | `None` on staged preview; code checks `if fl.z_proj is not None` | `[MEASURED: UPB_TRANSFER Wave 3, objective3.py:90]` |
| Encoder dim (`d_enc`) / target norm | `256` -> `out_proj: Linear(256, 1024)` * `out_gain` (~32.0 default; `0.418` noted in duplex `cpe_config`) | `[MEASURED: encoder.py:89-90,201-202]` / `[UNVERIFIED on active UPB ckpt]` |
| CFG serving batch | `R=2`: row 0 `cond=[bos, v_emb, t_emb]`, row 1 `null=[bos]`, right-aligned left-padded | `[MEASURED: controller_gen.py:198-206]` |
| KV cache pad hazard | NaN-pre-filled; explicit `q@k` needs NaN masking / `nan_to_num` and row-0 valid-span slice | `[MEASURED: TRACKA_RECEIPT.md S0, UPSTREAM_SYNTHESIS.md §1.3]` |
| Attention head count / `d_ff` / `flow_net` width | **Not inspected** (PR #280 mentions `L3H8`, so `n_heads >= 9`; assume `16` only for illustrative FLOPs) | `[UNVERIFIED — inspect checkpoint on DGX]` |
| Mimi decoder intermediate layers | **Not inspected** (upsampling `12.5 Hz -> 24 kHz`, factor `1920`; illustrative tap `50 Hz = 4x`) | `[UNVERIFIED — inspect mimi.decoder on DGX]` |
| Existing C2 linear heads | `Linear(1024, 1)` each (`progress`, `ending`) = `2,050` params total; stored outside `model.state_dict()` | `[MEASURED: acquire3.py:692-697,815-816]` |

### 2.2 Frame-Ordering & Fail-Closed Reason Contract

At every step $t \in \{0, 1, \dots, T_{\max}-1\}$:
- **Pre-sample signals** (from `z_cond[t]` before `y_t` exists): frame-start progress $r_t$, predicted velocity/duration, mode logit, ending logit.
- **Post-sample signals** (after `flow_net` samples `y_t` and optional Mimi decode): latent `y_t`, decoded PCM RMS `rms_db[t]`, Mimi intermediate tap $h^{\text{tap}}_t$, verifier posterior $p(u_t \mid y_{\le t}, S)$.
- **Never emit success on unverified/incomplete termination.** Distinct terminal reasons:
  - `COMPLETE_VERIFIED` — content cursor reached $L$ **and** post-sample verifier confirmed realization (within LLR/coverage thresholds) + bounded tail done.
  - `COMPLETE_PLAN_UNVERIFIED` — plan/cursor reached $L$ (no acoustic verifier confirmation; caller MUST know completion is structural, not acoustically verified).
  - `COMPLETE_PROGRESS_RMS` — learned progress complete + RMS/ending confirmation (acoustic integrity unverified for omissions/substitutions).
  - `COMPLETE_NATIVE_EOS` / `COMPLETE_RMS` — legacy unverified stops.
  - `FAILED_BOUNDED` — hit $T_{\max}$ before completion.
  - `FAILED_STALLED` — never entered speech within start budget.
  - `FAILED_OMISSION` — verifier detected skipped target span beyond tolerance or cursor exhausted with low alignment LLR.
  - `FAILED_BABBLE` — garbage sink dominated or sustained speech past completion.
  - `FAILED_UNCERTAIN_END` — missing/regressing signal or pause/recovery budget exhausted.
  - `FAILED_NUMERICAL` — any NaN/Inf or out-of-contract signal (e.g., raw logit passed where $[0,1]$ expected).
- **Streaming flush contract:** emit frame $y_t$ only inside the frame loop; on break, decode/flush any remaining buffered latent chunks (e.g., Mimi 2-frame chunk buffer) **and** drain codec tail state cleanly; return `(audio, reason, stop_frame, diagnostics)` with zero silent trimming.

### 2.3 Universal Evaluation & Statistics Contract

Inherited from `[MEASURED: HELIUM_RECONCILIATION.md]`:
- **Co-primary tail metrics:** paired `trail>2s` (exact McNemar discordants + item bootstrap 95% CI) **and** continuous `Δlog(1+trail)`; equivalence strictly by TOST (`[-2, +2]` pp), never "CI includes 0".
- **Mandatory stratification:** overall, `yo`, `non-yo`; report `p50/p90/p95/p99/max` trail, cap rate, `FAILED_*` breakdown.
- **Safety / completeness:** adjudicated post-stop content cuts (CTC + human spot-check on cut candidates; `dur_ratio<0.6` alone misses 100–300 ms final consonants!) **plus** omission/repetition error rate (PER/CER delta on full audio, paired vs baseline, dual-tier real+codec where applicable).
- **Hygiene:** ≥2 seeds for promotion decisions; EMA age disclosure (`EMA_KERNELS.md`); alignment labels must state aligner identity, revision, and `#394/#397` fail-long handling (note Wave 6 `[MEASURED: UPB_TRANSFER.md]`: CTC-960h `0.030 s` vs RNN-T `0.061 s`, XLSR/Nemotron cross-aligner disagreement `0.34 s` median — do not treat silver aligners as gold!).
- **Data/acquisition rule:** any pool/manifest used must satisfy UPB Dataset Reproducibility Contract and candidate-MIT IPA provenance (no silent eSpeak fallback).

---

## 3. Architectural Candidates (A–G + Own Alternatives H, I)

---

### Candidate (A) — Deterministic Inference Governance (Zero-Training Protocol)

*Question: Are existing UPB signals (`z_cond` progress, `z_cond` ending, `z_guided` EOS, decoded RMS, optional fork attention cursor) sufficient with zero backbone retraining?*

1. **Exact architectural change:** None to model weights (`flow_lm`, `cpe`, `mimi` untouched). Wrap generation in a pure deterministic finite-state machine (`STARTING → SPEAKING → INTERNAL_PAUSE → CONTENT_COMPLETE → FINALIZING → RECOVERY → FINISHED/FAILED`) consuming per-frame signals, plus upstream-style prompt normalization (`end_on_pause`, #334) and `min_frames` (#319). Optionally read existing C2 linear heads (`progress_heads` saved outside model state) on **`z_cond`** — NOT `z_guided` — and/or MIT fork-style attention cursor on row 0 (cond only).
2. **Math formulation:** Maintain causal ring-buffered RMS activity $a_t \in \{0,1\}$ (with absolute floor $F_{\text{dB}}$ to prevent p90 median collapse on long silence), progress estimate $r_t = \sigma(w_p^\top z_{\text{cond}, t} + b_p) \in [0,1]$, ending logit $e_t = w_e^\top z_{\text{cond}, t} + b_e$, native EOS $\ell_t = w_{\text{eos}}^\top z_{\text{guided}, t} + b_{\text{eos}}$, and optional monotonic attention cursor $c_t \in \{0, \dots, L-1\}$.
   - Stop rule (example progress-gated mode): `complete = (sum_{j=0}^{s-1} [r_{t-j} <= ε] == s) ∧ ¬uncertain`; stop iff `complete ∧ (silence_run >= H_post ∨ ending_run >= s_e)` with $H_{\text{post}}$ much smaller than RMS-only hangover (e.g., 3–5 frames = `0.24–0.40 s` instead of `12f = 0.96 s`!).
   - Veto rule: RMS hangover alone cannot stop while $r_t > \epsilon_{\text{veto}}$.
   - Repetition guard: latch `uncertain` if $r_t > \min_{\tau \in [w_0, t)} r_\tau + \delta_{\text{jump}}$ for $s_j$ consecutive frames.
   - Bound: $t \ge T_{\max} - 1 \Rightarrow$ `FAILED_BOUNDED`.
   - Prompt-side hard sanity bound (no learned head): optional `T_max = min(T_abs, ceil(α · L_phones + β))`? **Caution:** uncalibrated across languages/speaking rates/pauses — use only as a generous `FAILED_BOUNDED` safety ceiling (e.g. `max(200, 4*L)` frames), never as a success stop.
3. **Tensor shapes / state:** `z_cond`: `[1, 1024]`, `z_guided`: `[1, 1024]`, `y_t`: `[1, 32]`, `pcm_chunk`: `[1, K*1920]` (`K=1` or `2` streaming Mimi decode). Controller state: `deque(maxlen=512)` floats + ~12 scalar counters ($O(1)$ memory, `< 8 KB`/utterance).
4. **Training targets + label construction:** Zero new training. If using existing C2 heads: trained on CTC `remaining_fraction` (`upbn/progress_labels.py`, frame-start semantics) and `t >= speech_end` `[MEASURED: C2_ARMS_RECEIPT.md]`.
5. **Losses + gradient paths:** None at inference. For any future checkpoint carrying C2 heads, **detach `z_cond`** during probe training (or explicitly compare detached vs attached; note C2 attached with weight 1.0 gave +1.04% flow loss `[MEASURED: C2_READOUT_RECEIPT.md]`).
6. **Causal inference pseudocode:**
```python
ctrl = FSM(cfg)
for t in range(T_max):
    z_cond, z_null = backbone_step(inp, kv_state)        # [1, 1024] each
    z_guided = z_null + cfg_scale * (z_cond - z_null)
    r_t = sigmoid(head_prog(z_cond.float())) if has_prog else None   # frame-START
    e_t = head_end(z_cond.float()) if has_end else None
    eos_t = flow_lm.out_eos(z_guided).item()
    y_t = flow_decode(z_guided, noise_t, n_steps)        # [1, 32]
    if not finite(y_t, eos_t, r_t, e_t): return abort("FAILED_NUMERICAL")
    pcm_t = mimi_stream_decode_1frame(y_t, mstate)       # 1920 samples, 0 chunk lag
    rms_db_t = finite_dbfs(pcm_t)
    res = ctrl.step(r_t, e_t, eos_t, rms_db_t, t)
    emit(pcm_t)                                          # emit before break on stop
    if res.should_stop: return finish(res.reason, t)
    inp = flow_lm.input_linear(y_t.expand(R, 1, -1))
return finish("FAILED_BOUNDED", T_max - 1)
```
   *(Note: switching Mimi decode from 2-frame chunking to 1-frame streaming eliminates 80 ms chunk buffer lag; verify codec parity first per Wave 6 E2-E1 `[MEASURED: UPB_TRANSFER.md]`.)*
7. **CFG + KV-cache interaction:** Reads `z_cond` (row 0) for progress/ending and row-0 valid span `[pad0+n_b+n_v : pad0+n_b+n_v+n_seg]` if fork attention capture is enabled (must exclude NaN left-pads!). `z_guided` continues to drive `flow_net` unchanged. No feedback into backbone → KV cache and prefix audio are bit-identical up to stop frame (verified `<= 9.2e-5` decode numerics `[MEASURED: TRACKA_RECEIPT.md]`).
8. **Streaming / batching:** Zero extra GPU latency beyond optional streaming Mimi decode (already needed for streaming audio serving!). Batchable with per-item independent FSM instances; completed batch items can either be masked out or compact-evicted from KV cache.
9. **Complexity + added params:** **0** new backbone params; **`2,050`** params if C2 linear heads attached; ~0.01 ms CPU/frame for FSM (+ optional post-SDPA `Q@K` readout on text slice: `[REPORTED]` `+0.2 ms/frame` CPU).
10. **Migration path:** Immediate drop-in wrapper around existing checkpoints. **Critical caveat:** checkpoints *without* `progress_heads` (like D3A3000-EMA, unless heads are trained as a frozen-backbone probe — zero backbone change!) can only run RMS+EOS, which **already failed torture v1**. Training frozen-backbone C2 linear heads takes minutes on existing cached latents and leaves `flow_lm` weights bit-identical.
11. **Acquisition compatibility:** **Fragile if C2 heads are not re-probed** across forks: under ramped EMA (`parent W0 = 1.67e-18`), backbone residual-stream rotation after a 500-step acquisition fork can misalign a frozen `Linear(1024, 1)` probe `[HYPOTHESIS]`. Always run a free-running progress-calibration audit after every acquisition fork; re-fit the 2K-param linear probe on frozen backbone if drifted (trivial cost!).
12. **Failure modes / counterexamples:**
    - *Zero-train RMS+EOS:* **Already falsified** (`torture v1`: `p95=1.04s`, `1.79%` content cuts).
    - *Progress head systematically biased on OOD language (e.g. `yo`) or unseen speaker rate:* finishes with `r_t <= 0.05` while 2 words remain → **silent truncation** labeled `COMPLETE_PROGRESS_RMS` (no content verifier!).
    - *Babble after real completion:* `r_t` hits `0`, `ending_head` may stay low if acoustics still loud, RMS stays high → rides `pause_budget` / `T_max` or waits for `ending_head` (recall `ending_head` was never validated on babble!).
    - *Progress plateau at `0.15` during silence after quiet final syllable:* hits `pause_budget`, enters `RECOVERY`, ends `FAILED_UNCERTAIN_END` (safe fail-closed, bad UX if frequent).
    - *Fork attention cursor:* final-word close is retroactive (`finish(audio_end)` `[MEASURED: UPSTREAM_SYNTHESIS.md §1.2.4]`), heads unverified on UPB/yo.
    - *Key verdict for (A):* **Insufficient alone as a permanent completion guarantee** — cannot detect omitted/substituted words or babble when `r_t` lies. **Viable only as a minimal-change interim bound** *if* C2-progress-gated + short hangover (`3–5f`) beats RMS-only on torture v1 (`p95 < 0.8s`, `cuts <= 0.5%`), OR as the outer FSM shell wrapped around stronger signals (G/H/I).
13. **Mac-CPU-testable prototype:** Extend pure-stdlib state-machine unit/fuzz suite with synthetic trajectories matching measured failure shapes: (i) `it10446` 1.2 s pause with `r_t=0.4`, (ii) `it12428` quiet final consonant with `r_t` dropping slowly, (iii) `yo__2150` babble with `r_t=0` and high RMS, (iv) NaN injection, (v) stuck `frame_index`, (vi) raw logit passed as `progress_remaining`, (vii) repetition spike, (viii) **false-zero progress** (documenting explicitly that A *cannot* catch it — mutation test!).
14. **Smallest decisive GPU experiment:** **Live torture-battery v1 replay** (`308 items x 2 seeds = 616 gens`, ~0.5–1.0 GPU-h `[HYPOTHESIS: est.]`) comparing on the *same* `C2-A1` checkpoint (and separately frozen-backbone-probed `D3A3000-EMA`): (a) native EOS, (b) RMS-only v1 (baseline), (c) `progress_head + short hangover (4f) + ending`, (d) **matched `ClockTracker` control** (with oracle vs char/phone-rate duration estimate — **mandatory** to prove learned progress beats elapsed time!). Check whether `progress_head` actually fires cleanly on `yo__2150` babble and protects `it10446`/`it12428`.
15. **Falsification + release criteria:** Kill (A) as standalone permanent fix if on torture v1: `trail>2s > 0.5%`, OR `trail p95 >= 0.8 s`, OR adjudicated content cuts `> 0.5%` (upper CI bound noted), OR `progress+ending` fails to beat matched `ClockTracker` on paired `Δlog(1+trail)` and cut rate, OR `yo`/unseen-language calibration error (`MAE > 0.08` free-running). Note: even if (A) passes torture v1, it may only be released with **unverified-completeness** labeling until paired with (G).

---

### Candidate (B) — Explicit Temporal Plan (Duration & Boundary Planner + Frame Budgets)

*Question: Predict per-phoneme/syllable/word durations and pause budgets up front from `(IPA, voice_prompt)`, then drive generation with explicit frame budgets + online residual correction.*

1. **Exact architectural change:** Add a lightweight **non-AR Duration & Pause Planner** $P_\theta$ sitting alongside `UPBEncoder`:
   - Input: `UPBEncoder` hidden states `h_enc: [B, L, 256]` (pre-`out_proj`, **already has** `word_initial`, `word_final`, `stress`, `lang_film`, `ctx_blocks`, and typed boundary lane in A1 `[MEASURED: encoder.py:161-200]`) + pooled voice-rate embedding `v_pool: [B, 1024]`.
   - Output per phonetic unit $i \in \{1..L\}$: discrete or log-normal distribution over unit duration $d_i$ (e.g. `20 ms` resolution or continuous log-seconds $\mu_i, \sigma_i$) and inter-word gap $g_w$ (for word-final units, including terminal tail $g_{\text{end}}$ fixed at `0.2–0.3 s` or predicted), plus pause probability $\pi_w \in (0,1)$ at phrase boundaries.
   - **Important distinction from naive clock:** feed the planned cumulative schedule $S_{\text{plan}}(t) \in [0, L]$ and per-frame expected-phone/remaining-frames into the backbone (or use it strictly as budget/control with a learned online rate correction factor $\hat{\rho}_t$).
2. **Math formulation:**
   - Plan generation (once before frame 0, $O(L)$):
     $$(\mu_i, \log\sigma_i) = P_\theta(h_{\text{enc}}, v_{\text{pool}}, \text{lang})_i, \qquad \hat{d}_i = \text{clip}(\exp(\mu_i), d_{\min}, d_{\max}).$$
   - Total utterance frame budget (at `F=0.08 s`):
     $$T_{\text{plan}} = \left\lceil \frac{1}{F}\left(\sum_{i=1}^L \hat{d}_i + \sum_{w=1}^{W-1} \hat{g}_w + g_{\text{tail}}\right) \right\rceil, \qquad \Sigma_{\text{plan}} = \sqrt{\sum_i \text{Var}(d_i) + \sum_w \text{Var}(g_w)}.$$
   - Hard frame window: $[T_{\min}, T_{\max}^{\text{utt}}] = [\max(t_{\text{floor}}, \lfloor T_{\text{plan}} - k_-\Sigma_{\text{plan}}\rfloor),\; \lceil T_{\text{plan}} + k_+\Sigma_{\text{plan}} + B_{\text{pause}}\rceil]$.
   - Online residual correction (if paired with cursor $u_t$ from D/G): $\hat{\rho}_t = \text{clip}(t / \hat{T}_{\text{plan}}(u_t), 0.7, 1.4)$ updates remaining budget dynamically: $T_{\text{rem}, t} = \hat{\rho}_t \cdot (\hat{T}_{\text{plan}} - \hat{T}_{\text{plan}}(u_t))$.
3. **Tensor shapes / state:** `h_enc`: `[B, L, 256]`, `v_pool`: `[B, 1024]`, predicted `d_hat`: `[B, L]` float32 (seconds), `g_hat`: `[B, W]` float32, cumulative boundaries `b_hat`: `[B, L+1]` (frames). Serving state: 2 scalars `(T_plan, Σ_plan)` + array `b_hat[0..L]` (~`1 KB`).
4. **Training targets + label construction:** Forced-aligned phone/word durations from CTC-960h/MFA-grade aligners (NOT raw Nemotron RNN-T due to 0.061 s blank lag `[MEASURED: UPB_TRANSFER.md Wave 6]`), plus silence-gap spans between words (capped at e.g. `1.5 s` to avoid training multi-second dead pauses). Unknown/unaligned rows masked per unit (fail-closed; apply `#394/#397` fail-long rule on trailing ends). Keep `log(d_i + ε)` targets; verify `sum(d_i + g_i) ≈ real_duration` within tolerance.
5. **Losses + gradient paths:**
   - **Detached planner training (recommended first):** $\mathcal{L}_{\text{dur}} = \text{NLL}_{\text{LogNorm}}(d_i; \mu_i, \sigma_i) + \lambda_g \text{NLL}(g_w) + \lambda_{\text{tot}} \text{Huber}(\sum \hat{d}_i + \sum \hat{g}_w, T_{\text{real}})$. Stop gradient into `UPBEncoder` when training standalone (preserves acoustic encoder!).
   - If conditioning the backbone on the plan (duration-conditioned Pocket): pass sinusoidal embeddings of `(plan_phone_id_at_t, frames_left_in_utt)` with **zero-init** projection into `d_model=1024` and teacher-forced real durations (+ random duration jitter `±15%` to teach elasticity!).
6. **Causal inference pseudocode:**
```python
h_enc = cpe.encode_hidden(ipa, lang)          # [1, L, 256]
d_hat, g_hat, sig_hat = planner(h_enc, v_pool)
T_plan, T_lo, T_hi = compute_budget(d_hat, g_hat, sig_hat)
# Mode B0 (budget-only): wrap generator in T_hi hard bound + RMS inside [T_lo, T_hi]
# Mode B1 (plan-conditioned): inject remaining_plan_frames(t) into cond row
for t in range(T_hi):
    cond_extra = plan_embed(t, b_hat, T_plan) if mode == "B1" else 0
    z_cond, z_null = backbone_step(inp, kv_state, cond_extra_row0=cond_extra)
    y_t = flow_decode(z_null + cfg*(z_cond - z_null), noise_t, n_steps)
    emit(y_t)
    if mode == "B1" and t >= T_plan + H_tail: return finish("COMPLETE_PLAN_UNVERIFIED", t)
    if t >= T_lo and rms_hangover_ok(y_t): return finish("COMPLETE_PLAN_UNVERIFIED", t)
    inp = flow_lm.input_linear(y_t.expand(R, 1, -1))
return finish("FAILED_BOUNDED", T_hi - 1)
```
7. **CFG + KV-cache interaction:** In **B0 (budget-only)**: zero interaction — bit-exact prefix/CFG/KV cache. In **B1 (plan-conditioned)**: `cond_extra` is injected **on row 0 (`cond`) only** (zero on `null` row when `keep_text=False`) so the unconditional branch stays truly unconditional and CFG velocity contrast is preserved!
8. **Streaming / batching:** Planner runs **once** before frame 0 (`< 1 ms` GPU, `~1–3 ms` CPU for `L <= 200`). Fully streamable and batchable (each batch row simply tracks its own `T_plan[b]` and `T_hi[b]`).
9. **Complexity + added params:**
   - 2 ConvNeXt blocks (`d=256, k=5, exp=2`): `530,432` params.
   - Low-rank voice-rate FiLM (`1024 -> 64 -> 512`): `98,880` params.
   - Duration/gap/variance heads (`256 -> 64` + `256 -> 2`×2): `~34K` params (or pure log-normal `~2K`).
   - Optional zero-init feedback `Linear(16, 1024, bias=False)`: `16,384` params.
   - **Total: `~0.66M – 0.68M` params** (`< 1%` overhead).
10. **Migration path:** **B0** is drop-in onto any existing checkpoint (zero backbone change). **B1** forks cleanly via zero-init `plan_embed` (step-0 forward pass bit-identical to parent!).
11. **Acquisition compatibility:** **High for B0/frozen planner** if duration features live on `hybrid_v3` compositional vectors (unseen phones inherit manner/place/length duration priors! e.g. long vowel / geminate length markers `[MEASURED: encoder.py:296]`). **Risk:** prosodic tempo/pausing differs by language (e.g., syllable-timed vs stress-timed, tone languages) — low-rank `lang_film` handles it when trained on new language, else planner variance $\Sigma_{\text{plan}}$ must widen fail-closed for unseen languages.
12. **Failure modes / counterexamples:**
    - **The fatal flaw: allocated duration ≠ realized pronunciation.** If the AR flow backbone speaks 15% slower than $\hat{d}$, `T_plan` fires mid-word (**cut!**). If it speaks 20% faster, `T_plan` leaves 20% trailing silence/babble (**tail!**). Expressive pauses (`it10446`) are multimodal, not Gaussian — a unimodal planner cannot predict where a speaker chooses a dramatic 1.1 s pause!
    - **B0 with wide $[T_{\text{lo}}, T_{\text{hi}}]$** collapses back to the RMS Pareto wall inside a tighter cap; **B1** without acoustic feedback forces speech into rigid FastSpeech-like timing and still cannot prove every phoneme was pronounced.
    - **Unknown/rare syllable structures** or numbers/punctuation (`#397`) skew `T_plan`.
    - **Voice-prompt speaking-rate leak:** a voice prompt containing 2 s of silence lowers naive pooled rate estimates (requires `end_on_pause` + VAD-pooled voice embedding!).
13. **Mac-CPU-testable prototype:** Synthetic planner training + residual calibration script in PyTorch/NumPy on toy phone-class durations (vowel/stop/fricative/pause + bimodal expressive pause mixture); measure empirical coverage of $[T_{\text{lo}}, T_{\text{hi}}]$ vs rate mismatch $\rho \in [0.7, 1.4]$, proving that open-loop `T_plan` fails under rate shift and demonstrating how online $\hat{\rho}_t$ rescues it (only when given a real cursor $u_t$!).
14. **Smallest decisive GPU experiment:** Fit standalone detached `P_θ` on existing aligned D1-clean multilingual pools (tiny compute, minutes on 1 GPU) and measure per-language **out-of-speaker / held-out-item duration calibration** (`MAE`, `p95 |T_real - T_plan|`, and `yo` coverage) + replay `B0` budget bounds on torture v1 OFF waveforms against `ClockTracker` and `RMS-v1`.
15. **Falsification + release criteria:** Kill **B0** as primary stopper if `p95 |T_real - T_plan| > 0.8 s` (cannot beat `p95<0.8s` without cuts `> 0.5%`). Kill **B1** if zero-shot tempo variance breaks natural pauses (blind human/prosody preference worse than parent) OR adjudicated cuts/omissions `> 0.5%`. Retain `P_θ` strictly as a **prior/upper-bound/duration-control input** inside (F)/(H)/(I), not a standalone stopper.

---

### Candidate (C) — Event-Grammar Control Head (Clean-Room NeuTTS-Inspired Independent Head)

> [!WARNING]
> **License constraint `[MEASURED: UPSTREAM_SYNTHESIS.md §5]`.** `neuphonic/neutts` uses **NeuTTS Open License v1.1**, which extends revenue-threshold commercial restrictions to **Outputs and Derivative Works**. Do **NOT** copy code, runtime, prompts, or weights. Everything below is a clean-room conceptual design.

*Question: Can a tiny **independent** head (not retraining the backbone's vocab) emit a finite-state event grammar `START / DUR / END / GAP / COMPLETE` governing Pocket's continuous frames?*

1. **Exact architectural change:** Keep Pocket's continuous `flow_lm` intact; attach a tiny **independent causal Event Head** $G_\psi$ running alongside the decoder at `20 ms` sub-frame slots (`STEPS=4` per `80 ms` latent frame, clean-room 20 ms grid):
   - Alphabet: `FRAME`, `START(o∈0..3)`, `END(o∈0..3)`, `DUR(g∈1..100)` (`20 ms – 2 s`), `GAP(g∈1..100)`, `COMPLETE`. (Cleaner than NeuTTS's overloaded `DUR` token: separate `DUR` vs `GAP` eliminates phase ambiguity.)
   - FSM tracks unit index $k \in \{0..L\}$ (or word index $w \in \{0..W\}$ — **word-level strongly preferred** at `80 ms` frames!), current phase `{FREE, OPEN, GAP, TRAIL, DONE}`, and committed slot boundary `end_slot`.
   - At each `80 ms` latent frame $t$, $G_\psi$ runs its FSM micro-steps for slots `[4t .. 4t+3]`, emitting `START/DUR/END/GAP` as needed and optionally feeding back a tiny zero-init event embedding into the backbone on the next frame.
2. **Math formulation:**
   - State $s_\tau = \text{GRU}(s_{\tau-1}, [W_z z_{\text{cond}, \lfloor\tau/4\rfloor},\; W_y y_{\lfloor\tau/4\rfloor-1},\; W_u e_{k_\tau},\; E_{\text{ev}}(c_{\tau-1}),\; \phi_{\text{slot}}(\tau)])$.
   - Grammar mask $M(s_\tau, \text{FSM}) \in \{0, -\infty\}^{|\mathcal{V}_{\text{ev}}|}$:
     - `COMPLETE` **masked to $-\infty$** until `k == n_units` and phase == `TRAIL` and `slot >= trail_end` and `slot % 4 == 0`.
     - `END(o)` forced when `slot // 4 == end_slot // 4` and `o == end_slot % 4`.
     - `START(o)` transitions `k -> k+1` (`FREE -> OPEN`), `DUR(g)` sets `end_slot = start_slot + g`.
   - Logits: $p(c_\tau \mid \cdot) = \text{softmax}((W_o s_\tau + M) / T_{\text{ev}})$.
   - **Pre-acoustic vs post-acoustic variant:** In **C-pre**, $G_\psi$ reads `z_cond[t]` only (pre-committed intent, like NeuTTS). In **C-post** (strictly better!), `END` and `DUR` also read the **sampled latent `y_t`** (still cannot verify phonemes without G, but sees emitted acoustic energy/silence!).
3. **Tensor shapes / state:** `z_cond`: `[B, T, 1024]`, `y_{t-1}`: `[B, T, 32]`, `e_k`: `[B, 256]` (current unit encoder state), `ev_emb`: `[B, 128]`, GRU hidden: `[B, 256]` (`2` layers), `logits`: `[B, N_ev, ~210]`. FSM state: `{phase, k, end_slot, pause_count}` (4 ints!).
4. **Training targets + label construction:** Convert CTC/MFA forced alignments `(start_s, end_s)` for each unit into deterministic event token sequences `(START, DUR, FRAME..., END, GAP, ..., COMPLETE)` on the `20 ms` grid (`#394/#397` fail-long on trailing ends; skip rows with unaligned/non-monotone segments!). **Note:** NeuTTS Mini's actual training supervision is `[UNVERIFIED]` (no public training code). Units should be **words** (mean ~4–8 frames/word, avoids sub-80 ms `START+DUR+END` congestion inside 1 frame!).
5. **Losses + gradient paths:**
   - Cross-entropy $\mathcal{L}_{\text{ev}} = -\sum_{\tau} \log p(c_\tau^* \mid \text{valid FSM mask})$ over teacher-forced event sequences, **restricted to valid grammar transitions** and `keep_text=True` rows.
   - **Stage 1:** Backbone frozen (`z_cond.detach()`) — zero interference with acoustic flow!
   - **Stage 2 (optional):** Unfreeze backbone with zero-init feedback `ev_emb -> d_model` and low-weight $\lambda_{\text{ev}}$ + `vel_weight` anchor (preventing acoustic drift).
6. **Causal inference pseudocode:**
```python
fsm = EventFSM(n_units=W, max_frames=T_max)
for t in range(T_max):
    z_cond, z_null = backbone_step(inp, kv_state, ev_fb_row0=fb)
    y_t = flow_decode(z_null + cfg*(z_cond - z_null), noise_t, n_steps)
    # Execute up to K_max micro-events for frame t (bounded: <= 4 transitions/frame)
    for _ in range(K_max):
        logits = ev_head.step(z_cond, y_t, e_unit[fsm.k], last_ev, fsm.slot(t))
        c = argmax_or_sample(logits + fsm.mask(t))
        fsm.apply(c, t)
        if c == FRAME or c == COMPLETE: break
    emit(y_t)
    if fsm.done: return finish("COMPLETE_PLAN_UNVERIFIED", t)
    fb = ev_fb_proj(ev_emb(last_ev))      # row 0 ONLY if backbone coupled
    inp = flow_lm.input_linear(y_t.expand(R, 1, -1))
return finish("FAILED_BOUNDED", T_max - 1)
```
   *(Important: if `c` is a `START+DUR` pair committed at `slot`, `FRAME` breaks the micro-loop cleanly so each frame runs `O(1)` micro-steps; hard-cap `K_max=8` prevents infinite event loops!)*
7. **CFG + KV-cache interaction:** Event head reads **`z_cond` only** (zero CFG extrapolation corruption!). If feedback `fb` is enabled: inject into **row 0 (`cond`) only**, zero on `null` row (and drop `fb` whenever `keep_text=False` in training!). Historical KV entries remain valid and immutable.
8. **Streaming / batching:** Micro-event head runs ~1–4 GRU steps per `80 ms` frame (`< 0.1 ms` CPU/GPU). Streaming-native! Batching requires ragged per-row FSM states and per-row micro-step loop masking (minor engineering overhead vs uniform tensor ops, cleanly handled in Python serving).
9. **Complexity + added params:** Event embedding (`210 x 128 = 26.9K`) + input proj (`(1024+32+256+128+16)->256 = 373K`) + 2-layer GRU(256, 256) (`790K`) + logit head (`256->210 = 54K`) + optional zero-init feedback (`128->1024 = 131K`) ≈ **`1.24M – 1.37M` params**.
10. **Migration path:** Clean two-stage fork: Stage 1 attaches `G_\psi` onto a frozen UPB checkpoint (`0` change to audio!). Stage 2 adds optional zero-init feedback (`ev_fb_proj = 0` → bit-exact parent at step 0!). **No NeuTTS weights or code touched.**
11. **Acquisition compatibility:** **Moderate-high if frozen after universal training**, because the event grammar encodes *when* words start/stop/pause, not language-specific phoneme IDs! **Risk:** if trained on 10 languages with read-speech pause stats, a new conversational language with longer pauses could violate `GAP` calibration; if retrained per 500-step fork, ramped EMA risks drifting `DUR` calibration. Keep `G_\psi` **language-agnostic** or adapt only `G_\psi`'s tiny duration layer on aligned target data with `T_max` fail-safe intact.
12. **Failure modes / counterexamples:**
    - **Pre-acoustic commitment (`[INFERRED: UPSTREAM_SYNTHESIS.md §4.3]`):** `START+DUR` commits `end_slot` *before* the audio frames exist. If the flow backbone drops a syllable or speaks slowly, the FSM **happily closes `END` and emits `COMPLETE` anyway** — *representationally finite, acoustically blind!*
    - **Teacher-forced event exposure bias:** just like EOS/progress, `G_\psi` trained on teacher-forced `z_cond` can mis-predict `DUR` on free-running trajectories (`TF -> FR` shift!). In fact, `DUR` is strictly open-loop once committed inside an `OPEN` phase unless `END` can override early/late!
    - **Sub-frame event loops:** without `K_max`, degenerate zero-duration `START/END` spam could hang decoding (prevented by `DUR >= 1` + `K_max`).
    - **Over-long `GAP` hallucination:** if `GAP` draws `g = 100` (`2 s`) repeatedly at phrase breaks, trail explodes (mitigate with explicit `TRAIL_MAX = 6` slots = `0.12 s` or `0.32 s`, separate from internal `GAP`!).
13. **Mac-CPU-testable prototype:** Build the clean-room `EventFSM` (word-level, separated `DUR`/`GAP`/`TRAIL`/`COMPLETE`, `K_max` bounded) + fuzz-test invariant: `COMPLETE` is **unreachable** while `k < n_units`; `TRAIL` capped at `<= TRAIL_MAX`; event-stream parser round-trips alignments with 0 violations. Train a tiny synthetic GRU event head on toy `(z, dur, pause)` trajectories with 20% tempo noise to expose pre-acoustic truncation explicitly.
14. **Smallest decisive GPU experiment:** Stage-1 **frozen-backbone** `C-post` (word-level) trained on aligned D1-clean pools (no backbone mutation, zero acoustic regression possible!). Measure on torture v1: (1) free-running `COMPLETE` trail `p95/max`, (2) **stated-vs-realized `END` drift** (CTC post-hoc vs FSM `END`, in ms!), (3) adjudicated content cuts vs `(A)` and `(B)`.
15. **Falsification + release criteria:** Kill **C** as primary stopper if stated-vs-realized `END` error `p95 > 0.35 s` free-running OR adjudicated content cuts `> 0.5%` OR **it fails to beat (E)/(H)** (which avoid pre-committing rigid `DUR` before acoustics exist!). Note: **C's grammar invariants (`GAP != TRAIL`, `COMPLETE` unrepresentable before `k == n_units`) are worth stealing into (D)/(H)/(I) even if pre-committed `DUR` tokens are rejected.**

---

### Candidate (D) — Target-Conditioned Monotonic Generation (Acoustic-Causal Pointer / Transducer)

*Question: Can cursor advancement be causally conditioned on the **actual generated acoustic frame** $y_t$ (not elapsed time), and fed back to expose the unspoken target window?*

**Critical 80 ms physics finding:** At `12.5 Hz`, fast speech exceeds `12.5 phones/s` (stops/flaps `< 1 frame`). So naive binary `STAY / ADVANCE-1` per phone **cannot represent normal speech**. Two viable variants:
- **D1 (Phone-level multi-advance):** discrete $\Delta_t \in \{0, 1, 2, 3, 4\}$ phones consumed during frame $t$, plus mode `m_t ∈ {SPEECH, PAUSE, TAIL}` (`Δ_t = 0` allowed without advancing only in `PAUSE`).
- **D2 (Word/prosodic-unit monotonic cursor — PREFERRED!):** cursor $w_t \in \{0, \dots, W\}$ with binary/small advance $\Delta_t \in \{0, 1, 2\}$ words/frame (almost all words are `>= 1` frame, average `3–8` frames!) plus intra-word progress $\phi_t \in [0, 1]$ and `PAUSE/TAIL` flags. *(Phone-level identity stays intact inside `UPBEncoder`; only the *cursor clock* ticks in words or syllables!)*

1. **Exact architectural change:**
   - Maintain explicit integer cursor $k_t \in \{0, \dots, U\}$ (where $U = L$ for D1, $U = W$ for D2).
   - **Unit representations:** extract word-pooled embeddings $E_w = \text{AttnPool}(\{e_i : \text{word}(i) = w\}) \in \mathbb{R}^{1024}$ (or `h_enc` pooled in `d_enc=256`, cheaper!) plus **unspoken-remainder summary** $R_k = \text{mean/attn}(E_{k:U})$ (computed in $O(1)$ via suffix sums!) and local window `[E_{k-1}, E_k, E_{k+1}]`.
   - **Causal Advance Head $A_\phi$** (runs **AFTER** $y_t$ is sampled!):
     $$p(\Delta_t \mid z_{\text{cond}, t},\; y_t,\; [E_{k_t-1}, E_{k_t}, E_{k_t+1}, R_{k_t}]) = \text{softmax}(A_\phi(\cdot)).$$
     Updates $k_{t+1} = \min(U, k_t + \Delta_t)$.
   - **Zero-init Window Feedback into Backbone** (next frame $t+1$):
     $$x^{\text{in}}_{t+1} = \text{input\_linear}(y_t) + \alpha \cdot W_{\text{fb}} \cdot \text{Concat}([E_{k_{t+1}}, E_{k_{t+1}+1}, R_{k_{t+1}}, \psi_{\text{rem}}(U - k_{t+1})])$$
     where $W_{\text{fb}}$ is zero-initialized (bit-exact parent at step 0!), injected on **row 0 (`cond`) only**.
   - **Termination:** Once $k_{t+1} == U$, enter `TAIL` phase: force remaining-cursor input to `END_TOK`, run learned `tail_stop` (from $y_t$) hard-bounded by `H_tail` (e.g. `<= 6` frames = `0.48 s`), then **STOP with no EOS logit!**
2. **Math formulation:** Monotonic Markov transducer over `(frame t, unit cursor k_t)`:
   - Joint probability factorizes causally without lookahead:
     $$p(y_{0:T}, \Delta_{0:T} \mid S, v) = \prod_{t=0}^{T} p(y_t \mid y_{<t}, k_t, S, v) \cdot p(\Delta_t \mid z_{\text{cond}, t}, y_t, k_t, S).$$
   - Key property: **strictly monotone state** $0 = k_0 \le k_1 \le \dots \le k_T \le U$, bounded step $\Delta_t \le \Delta_{\max}$, and **hard termination once $k_t = U$ + $H_{\text{tail}}$**.
   - **Crucial causal contrast vs C:** $y_t$ is sampled *first*; $A_\phi$ inspects the *realized* latent $y_t$ (and optionally Mimi decoded RMS / 50 Hz tap!) before deciding whether unit $k_t$ finished!
3. **Tensor shapes / state:**
   - Precomputed before frame 0: unit table `E_unit: [1, U+2, 256]` (with BOS/END pad slots), suffix sums `S_rem: [1, U+2, 256]`, `L_rem: [U+2]` scalar remaining count/fraction.
   - Per frame: `z_cond: [1, 1024]`, `y_t: [1, 32]`, window feat: `[1, 256*3 + 256 + 16]` -> `1040` dims, advance logits: `[1, 3]` (D2) or `[1, 5]` (D1) + mode logits `[1, 3]`.
   - Cursor state: 1 integer `k_t` + `pause_run` int + `tail_run` int!
4. **Training targets + label construction:** Directly from `upbn/progress_labels.py`! (`consumed_counts` already computes exact through-frame consumed phone count per 12.5 Hz frame `[MEASURED: progress_labels.py:19-48]`; derive $\Delta_t^* = c_t - c_{t-1}$ — word-level version uses word-completed count where a word advances when its *last* phone ends or next word begins!).
   - **Watch the `Δ > Δ_max` edge case:** assert/clip-flag utterances with any frame having $\Delta_t^* > \Delta_{\max}$ (for D2 word-level with $\Delta_{\max}=2$, virtually 0% of natural speech exceeds 2 words in 80 ms!).
   - **Exposure-bias killer (scheduled/noisy cursor training!):** during training, perturb teacher-forced cursor $k_t$ with random `±1` step / delayed-advance augmentation (`p=0.15`) and label $\Delta_t^*$ as the **corrective jump toward ground-truth $c_t^*$**! That explicitly trains recovery from slight cursor lag/lead during free-running! *(Also optionally feed `history_noise` — already supported in `objective3.py:185`!)*
5. **Losses + gradient paths:**
   - $\mathcal{L} = \mathcal{L}_{\text{flow}} + \lambda_{\Delta} \text{CE}(\Delta_t, \Delta_t^*) + \lambda_{\text{mode}} \text{CE}(m_t, m_t^*) + \lambda_{\text{aux}} \mathcal{L}_{\text{rem}}(k_t/U)$ (plus optional `eos_weight=0` once validated, or retained as parallel diagnostic!).
   - **Two gradient options:**
     - **D-detached (safe migration):** `z_cond.detach()` into $A_\phi$, feedback trained only after $A_\phi$ reaches high accuracy on free-running rollouts.
     - **D-joint:** gradients from $A_\phi$ flow into `z_cond` (encouraging backbone to make acoustic unit transitions linearly decodable!). Anchor replay rows with `vel_weight` (`objective3.py:296`) to protect acoustics!
6. **Causal inference pseudocode:**
```python
E_unit, S_rem = build_unit_table(h_enc, word_ids)     # [U+2, 256], suffix sums
k, pause_run, tail_run = 0, 0, 0
fb = zeros(1, 1024)
for t in range(T_max):
    z_cond, z_null = backbone_step(inp, kv_state, fb_row0=fb)
    y_t = flow_decode(z_null + cfg*(z_cond - z_null), noise_t, n_steps)
    emit(y_t)
    if k < U:
        d_logits, m_logits = adv_head(z_cond, y_t, E_unit[k], E_unit[k+1], S_rem[k], U-k)
        delta, mode = decide_advance(d_logits, m_logits, pause_run, B_pause)
        # Note: PAUSE budget prevents infinite delta=0 stalling!
        k = min(U, k + delta)
        pause_run = pause_run + 1 if (delta == 0 and mode == PAUSE) else 0
        if pause_run > B_pause: return finish("FAILED_STALLED_OR_PAUSE", t)
    else:
        tail_run += 1
        if tail_stop(z_cond, y_t) or tail_run >= H_tail:
            return finish("COMPLETE_PLAN_UNVERIFIED", t)   # or VERIFIED if G confirms
    fb = fb_proj(E_unit[k], E_unit[min(k+1, U+1)], S_rem[k], rem_embed(U - k))
    inp = flow_lm.input_linear(y_t.expand(R, 1, -1))
return finish("FAILED_BOUNDED", T_max - 1)
```
7. **CFG + KV-cache interaction:**
   - **Critical rule:** `fb` enters **`row 0 (cond)` only** (`row 1 (null)` gets `0`, matching `keep_text=False` dropout during training!). **Never** feed cursor `k` to `null` or `null` learns text-length timing and destroys CFG contrast!
   - **KV-cache immutability:** The static prefix `[bos, v_emb, t_emb]` stays untouched inside the KV cache; `fb` is added strictly to the *new* frame token `inp[:, -1]` before calling `transformer`. No historical KV invalidation ever occurs!
   - Advance head reads `(z_cond, y_t)` — **never `z_guided`**.
8. **Streaming / batching:** Strictly frame-causal, `0` extra frame lookahead, `< 0.1 ms` per frame. Batching is clean: gather `E_unit[b, k[b]]` via integer tensor indexing; padded batch items finished early mask out further emissions.
9. **Complexity + added params:**
   - `z_cond` proj (`1024->256` = `262K`) + `y_t` proj (`32->64` = `2K`) + unit-window/rem MLP (`(256*3 + 256 + 16 + 64) -> 256 -> 3+3` = `283K`) + zero-init feedback `fb_proj` (`(256*3+16)->1024` = `803K`, or bottlenecked `784->128->1024` = `232K`).
   - **Total: `~0.78M – 1.35M` params.**
10. **Migration path:** Zero-init `fb_proj = 0` means the forked checkpoint is **bit-exact identical to its parent at step 0**! Train Stage 1 (`A_\phi` only, backbone frozen, fast), validate free-running cursor accuracy vs CTC offline, *then* Stage 2 (unfreeze `fb_proj` + backbone with `vel_weight` anchor).
11. **Acquisition compatibility:** **Strong!** Because `E_unit` comes from the shared `hybrid_v3` compositional encoder (and D2 operates on word-level units rather than language-specific phoneme counts), adding a new language leaves the advance mechanics intact. **Caveat:** if a 500-step acquisition fork trains with `A_\phi` unfrozen under ramped EMA, drift in `A_\phi` on an unseen prosody/language could mis-time `Δ_t` → **keep `A_\phi` frozen or lightly anchored** during single-language acquisitions, and audit free-running cursor error!
12. **Failure modes / counterexamples:**
    - **The "phantom advance" trap (most dangerous failure!):** Without acoustic verification (G), $A_\phi$ conditioned on `z_cond` can learn to tick `Δ_t = 1` every ~5 frames *even if `flow_net` emitted silence or babble*! In other words, `y_t` is only 32-D at 12.5 Hz — if $A_\phi$ ignores `y_t` and trusts `z_cond`, it degenerates into a fancy learned clock! *(Mitigation: input-dropout on `z_cond` during `A_\phi` training so it MUST read `y_t`, OR pair with G!)*
    - **Deadlock / cursor freeze:** `Δ_t = 0` forever on an unusual/unknown word (`<unk>`) → bounded by `pause_run > B_pause` (`FAILED_STALLED_OR_PAUSE`, never silent hang!).
    - **Premature jump on homophonic/repeated words** ("the the", reduplication in `yo`/other languages): mitigated by conditioning on `E_unit[k]` + `k` position, NOT content-only matching!
    - **Single-word utterances:** `U=1`, `k=0 -> 1` in 1 frame if `Δ` misfires — guard with min acoustic voicing inside unit or `y_t` acoustic-energy check!
    - **D1 vs D2:** D1 fails if a frame packs 5 short phones (`Δ_max = 4` clips); D2 avoids this but gives coarser intra-word timing (add `φ_t ∈ [0,1]` regression head inside D2 for intra-word resolution!).
13. **Mac-CPU-testable prototype:** Synthetic monotonic-transducer testbench on toy `(unit_seq, acoustic_proxy_seq)` where proxy acoustic frames carry variable durations (including 0.5-frame short phones & 1.5 s pauses) and forced omissions/repeats: verify (a) D1 drops phones above `Δ_max`, D2 handles arbitrary phone rates, (b) `z_cond`-dropout ablation forces `A_\phi` to actually depend on `y_t`, (c) `fb_row0` isolation leaves `null` row output bit-identical across arbitrary cursor values `k`!
14. **Smallest decisive GPU experiment:** **Stage 1 (frozen backbone, ~1–2 GPU-h `[HYPOTHESIS: est.]`):** train **D2** (`A_\phi` only, comparing `z_cond`-only vs `(z_cond, y_t)` vs `y_t`-only + `z_cond`-dropout) on D1-clean CTC-aligned pools. Evaluate free-running on torture v1 (`616` gens) against **offline CTC word-alignment ground truth**: measure cursor-vs-CTC word-boundary MAE, **forced-omission sensitivity** (splice silence/babble into `y_t` — does `y_t`-conditioned `A_\phi` *stop advancing*?!), and end-of-utterance trail/cut frontier!
15. **Falsification + release criteria:** Kill **D (unverified)** if in the causal-ablation test (replacing `y_t` with silence/wrong-word latent at frame $t$), `A_\phi` still advances `> 20%` as fast (proves phantom-clock behavior!). Kill Stage 2 if unfreezing `fb_proj` regresses retention battery or flow loss `> 2%` or fails to reduce `trail>2s` to `<= 0.5%` / `p95 < 0.8 s` / `cuts <= 0.5%`. *(Only release as `COMPLETE_VERIFIED` if backed by G; otherwise `COMPLETE_PLAN_UNVERIFIED`.)*

---

### Candidate (E) — Joint Acoustic + Temporal Control Head with Backbone Feedback

*Question: Can a single lightweight recurrent temporal head predict `[progress, remaining_dur, boundary, pause, completion, uncertainty]` and feed it back into the backbone so the backbone itself becomes position-aware?*

1. **Exact architectural change:** Attach a compact recurrent **Temporal State Head** $T_\omega$ running on `(z_cond[t], y_{t-1}, c_{t-1})` producing a 6-part structured control vector:
   $$c_t = [\underbrace{r_t}_{\text{rem frac } [0,1]},\; \underbrace{\tilde{d}_t}_{\text{log rem frames}},\; \underbrace{b_t^{\text{word}}, b_t^{\text{phr}}}_{\text{boundary probs}},\; \underbrace{p_t^{\text{pause}}}_{\text{in-pause prob}},\; \underbrace{q_t^{\text{done}}}_{\text{acoustic-done}},\; \underbrace{\sigma_t}_{\text{log uncertainty}}] \in \mathbb{R}^{7}$$
   (plus 1 scalar `Δr_t` or `pause_elapsed / B_pause`), fed back via a **zero-init** residual projection $W_{\text{fb}} c_t \in \mathbb{R}^{1024}$ into frame $t+1$'s `cond`-row input. Notice **E has NO explicit integer cursor $k_t$ and NO unit-indexed embedding $E_k$** — it is a continuous summary control loop (the natural generalization of C2 from passive probe to closed-loop temporal state!).
2. **Math formulation:**
   - $h_t = \text{GRU}(h_{t-1}, [W_z z_{\text{cond}, t}, W_y y_{t-1}, W_s \text{stats}(t, L), W_c c_{t-1}])$, where `stats(t, L)` supplies length $L$ (total target phones/words) and elapsed frames $t$ (optional; test WITH vs WITHOUT $t$ to prevent clock shortcut!).
   - Heads: linear projections of $h_t$ (`sigmoid` for probabilities, `softplus` for $\tilde{d}_t$, heteroscedastic $\log \sigma_t$ trained with Gaussian NLL on $r_t$!).
   - Feedback: $x^{\text{in}}_{t+1,\text{cond}} = \text{input\_linear}(y_t) + W_{\text{fb}} \text{stop\_grad\_or\_not}(c_t)$ (with `row 1 (null)` strictly receiving `0`).
   - Stop authority: deterministic FSM reading `(r_t, \tilde{d}_t, p_t^{\text{pause}}, q_t^{\text{done}}, \sigma_t, \text{rms}_t)` — **uncertainty $\sigma_t > \sigma_{\max}$ latches `uncertain` and suppresses fake success!**
3. **Tensor shapes / state:** `z_cond: [B, T, 1024]`, `y_{t-1}: [B, T, 32]`, `h_t: [B, 256]`, `c_t: [B, 7]` (or `16` with projected embeddings), `W_fb: Linear(7, 1024, bias=False)` (or `Linear(16, 1024)`). Serving state: `h_t` (256 floats) + `c_t` (7 floats).
4. **Training targets + label construction:**
   - $r_t^*$: `progress_labels.remaining_fraction` (CTC frame-start, `[0,1]`).
   - $\tilde{d}_t^*$: $\log(1 + \max(0, T_{\text{speech\_end}} - t))$.
   - $b_t^{\text{word}*}, b_t^{\text{phr}*}$: binary indicator if a word/phrase boundary occurs inside frame $t$ (requires typed boundaries/alignment).
   - $p_t^{\text{pause}*}$: `1` on internal silence spans between aligned words (not leading/trailing!).
   - $q_t^{\text{done}*}$: `1` for $t \ge T_{\text{speech\_end}}$.
   - $\sigma_t^*$: learned implicitly via heteroscedastic NLL: $\frac{(r_t - r_t^*)^2}{2 \sigma_t^2} + \log \sigma_t$!
   - **Critical shortcut guard:** drop `t` (elapsed time) from `stats` or apply heavy rate-shift augmentation; otherwise $T_\omega$ learns `clip(1 - t/T_L)` and ignores acoustics! Also apply `UPB_TRANSFER.md` Wave 5 Q4 **position-confound control**: report position-residualized AUC for $b_t$ and $q_t$!
5. **Losses + gradient paths:**
   $$\mathcal{L} = \mathcal{L}_{\text{flow}} + \lambda_r \mathcal{L}_{\text{NLL}}(r, \sigma) + \lambda_d \text{Huber}(\tilde{d}, \tilde{d}^*) + \lambda_b \text{BCE}(b) + \lambda_p \text{BCE}(p^{\text{pause}}) + \lambda_q \text{BCE}(q^{\text{done}}).$$
   Masked to `keep_text & valid_frame & label_present`. **Scheduled feedback (essential!):** during training, blend teacher-forced vs predicted $c_{t-1}$ (or add noise to $c_t$) so feedback loop is stable free-running; `detach` feedback initially (or full BPTT with low `lr` + `vel_weight` anchor).
6. **Causal inference pseudocode:**
```python
h, c_prev, fb = zeros(1, 256), init_c0(), zeros(1, 1024)
for t in range(T_max):
    z_cond, z_null = backbone_step(inp, kv_state, fb_row0=fb)
    y_t = flow_decode(z_null + cfg*(z_cond - z_null), noise_t, n_steps)
    h, c_t = temporal_head(h, z_cond, y_t, c_prev, L_units)   # post-sample y_t!
    emit(y_t)
    # Deterministic fail-closed FSM on c_t = (r, d_rem, b, pause, done, sigma)
    res = fsm.step(c_t, rms_db(y_t), t)
    if res.should_stop: return finish(res.reason, t)
    c_prev = c_t
    fb = W_fb(c_t)                       # row 0 ONLY
    inp = flow_lm.input_linear(y_t.expand(R, 1, -1))
return finish("FAILED_BOUNDED", T_max - 1)
```
7. **CFG + KV-cache interaction:** `T_\omega` reads `(z_cond, y_t)` (never `z_guided`). `W_fb(c_t)` injected on **row 0 (`cond`) only**, zero on `null` (matching `keep_text=False`). Wait: **subtle conditioning-magnitude hazard `[MEASURED: UPB_TRANSFER.md Wave 3]`**: trained FiLM/feedback norms can destabilize Pocket (`norm 7.16 -> 5/8 caps; clipped 0.5 -> 0/8`)! **Clamp/gate `||W_fb(c_t)|| <= η · target_norm` (e.g., `η = 0.1`)**!
8. **Streaming / batching:** Strictly frame-causal, 0 extra frame lookahead. Trivial batched tensor ops (`[B, 256]` GRU step).
9. **Complexity + added params:** `W_z (1024->256 = 262K)` + `W_y (32->64 = 2K)` + `W_c (7->32 = 0.2K)` + `GRU(322, 256) (~446K)` + linear heads (`256->7 = 1.8K`) + `W_fb (7->1024 = 7.2K)` ≈ **`0.72M` params** (`< 1%` backbone). *(Ultra-lean no-GRU linear variant: `~15K` params.)*
10. **Migration path:** Zero-init `W_fb = 0` → bit-exact parent at step 0! Can run Stage 1 detached (no feedback, direct C2 upgrade testing `remaining_dur + pause + uncertainty`!) and Stage 2 closed-loop feedback.
11. **Acquisition compatibility:** **Moderate — better than `out_eos`, weaker than `(G)` or `(I)`.** Continuous `[r, d_rem, pause, done]` generalizes smoothly across languages without per-language vocab, **but** pause and boundary statistics shift across languages and ramped EMA (`W0 = 1.67e-18`) can perturb a coupled feedback loop unless `W_fb` and `T_\omega` are frozen/anchored on replay!
12. **Failure modes / counterexamples:**
    - **Positive feedback instability (runaway clock):** if backbone relies on $c_t$ to decide when to stop, and $c_t$ reads `z_cond` which reflects $c_{t-1}$, a slight error compounds into runaway early-done (`r_t: 0.3 -> 0.1 -> 0.0`) or stalled `r_t: 0.2 -> 0.2 -> 0.2`!
    - **No per-unit identity:** like C2, $r_t = 0.0$ cannot tell *which* word was skipped if one word in the middle vanished and the last word sounded normal!
    - **Position confound (`UPB_TRANSFER.md` Wave 5 Q4):** boundary/done AUCs inflate to `0.98–1.00` from utterance position alone in read speech; dialogue speech drops to `0.61–0.68`!
    - **Heteroscedastic $\sigma_t$ miscalibration OOD:** uncertainty heads famously become overconfident on OOD inputs (e.g., `yo` babble), defeating the fail-closed uncertainty gate!
13. **Mac-CPU-testable prototype:** Synthetic closed-loop feedback stability test: couple a toy scalar `z <-> c` dynamical system with noise + step bias + perturbation; measure Lyapunov stability / runaway rate under detached vs scheduled-sampling vs norm-clamped feedback!
14. **Smallest decisive GPU experiment:** Stage 1 **no-feedback** `T_\omega` on frozen `D3A3000-EMA` vs C2 linear progress head on torture v1 (`~1 GPU-h`): test whether adding `(y_t, GRU, remaining_dur, pause, σ)` improves **babble rejection, `it10446` pause veto, and `it12428` quiet-final protection** over the C2 linear head (measured by **position-residualized AUC** and paired `trail>2s` / `p95` / `cuts`)! Only run Stage 2 (feedback) if Stage 1 measurably beats C2 *and* shows causal sensitivity to `y_t`.
15. **Falsification + release criteria:** Kill Stage 2 feedback if `W_fb` shows runaway oscillation under `±10%` perturbation or degrades `flow_loss > 2%`. Kill `(E)` as primary stopper if `σ_t` fails to flag OOD/babble (`AUROC < 0.75` position-residualized on babble/omission vs clean ends) OR fails to beat C2 linear head on torture v1.

---

### Candidate (F) — Finite Generation by Construction (EOS-Free Block-AR & Parallel Span Flow)

*Question: Can we eliminate the unbounded AR horizon and `out_eos` altogether by generating bounded prosodic/word blocks of predetermined finite length — while preserving coarticulation, prosody, and streaming?*

Two fundamentally distinct sub-architectures:
- **F1 — EOS-Free Block-AR Pocket TTS (HIGH migration plausibility!):** Keep Pocket TTS's pretrained 24-layer causal KV-cached transformer + `flow_net`! Split the IPA sequence into **prosodic phrase / breath-group blocks** $B_1, \dots, B_M$ (typically `1–4` words each at punctuation/phrase breaks, or chunks of ~`4–10` phones). Planner `(B)` predicts each block's duration $T_m \in [T_{\min}, T_{\text{blk\_max}}]$ (and inter-block pause $P_m \in [0, P_{\max}]$, clamped!). Run Pocket's **causal KV-cached AR loop for exactly $T_m$ frames** (or elastic `[T_m, T_m + δ_m]` with `δ_m <= 4`!), passing block-progress embeddings `[τ/T_m, (T_m-τ)/T_m, is_last_block, active_block_mask]` into `cond` row, **with continuous KV cache carried across blocks** (preserving cross-block coarticulation, speaker timbre, and intonation!), followed by explicit `P_m` silence frames (generated conditioned on `PAUSE` or spliced low-level room tone — caution: verify Mimi boundary continuity!). **Zero `out_eos`!**
- **F2 — Parallel Non-AR Span Flow (Matcha / F5 / Voicebox-style):** Replace frame-AR decoding with **bidirectional OT/Flow-Matching** inside each prosodic block $B_m$ of length $T_m$, conditioned on voice prompt + tail frames of $B_{m-1}$ (acoustic prompt overlap for cross-block coarticulation!) + upsampled duration-aligned phoneme sequence. **Mathematically guaranteed exact output length $\sum_m (T_m + P_m)$**, zero EOS, $K$-step (`8–16` ODE steps) parallel generation per block!

1. **Exact architectural change:**
   - **F1:** Remove `out_eos` (or ignore it); add duration planner `P_θ` (~0.7M, from B) + zero-init block-countdown projection `Linear(6, 1024, bias=False)` + explicit `block_id` / current-block embedding mask. **Reuses 100% of Pocket's causal transformer and `flow_net`!**
   - **F2:** Replace Pocket's causal 24L AR transformer with a **bidirectional DiT / ConvNeXt-Transformer Flow backbone** predicting velocity $v_\theta(x_t, t \mid \text{aligned\_IPA}, \text{voice}, y_{\text{prev\_tail}})$ on `[B, T_m, 32]` simultaneously (OR un-mask Pocket's 24L causal attention into bidirectional — requires heavy retraining because attention masks invert!).
2. **Math formulation:**
   - **F1 (Block-AR, zero EOS):** For blocks $m = 1, \dots, M$ (explicit terminal block $m = M$ gets `g_tail = 3` frames = `0.24 s`):
     $$y_{m, \tau} \sim \text{Flow}(\text{Transformer}([\text{KV}_{<m},\; y_{m, <\tau}],\; \phi(\tau, T_m, m, M))), \quad \tau = 0, \dots, T_m - 1.$$
     Hard output length: $T_{\text{total}} = \sum_{m=1}^M T_m + \sum_{m=1}^{M-1} P_m \le M \cdot T_{\text{blk\_max}} + (M-1) P_{\max}$ — **strictly finite by loop bound!**
   - **F2 (Parallel Block Flow):** For each block $m$, allocate `[y_ctx (overlap C frames), x_0 ~ N(0, I) of shape (T_m, 32)]`, integrate $dx/ds = v_\theta(x, s \mid \text{align}(B_m, \hat{d}), v, y_{\text{ctx}})$ from $s = 0 \to 1$ in $K$ Euler/Heun steps; cross-fade `C` overlap frames with block $m-1$ (or condition cleanly with masked inpainting, Voicebox/F5 style).
3. **Tensor shapes / state:**
   - **F1:** Same KV cache as Pocket (`R=2`, `width + T_total + 2`), plus `phi: [1, 6]` -> `Linear(6, 1024)` and block schedule list `[(start_unit, end_unit, T_m, P_m)]`.
   - **F2:** Per block: `x_s: [R, C + T_m, 32]`, `cond_align: [R, C + T_m, 1024]` (frame-expanded from `h_enc` via predicted durations `d_hat`!). No growing KV cache — bounded per-block memory!
4. **Training targets + label construction:**
   - Both require forced-aligned **phone durations** (F2 strictly!) or **block/phrase durations** (F1 only needs *phrase/word start & end*, way more tolerant of short-phone alignment jitter!).
   - **F1 training trick (crucial!):** sample random sub-spans / phrase chunks of real utterances with their true duration $T_m$ as the countdown target, plus **random duration jitter ±10–15%** (wait — actually align `T_m` to true speech end of block $m$ so countdown `0` always lands cleanly on block finish; during F1 training the model sees `remaining_frames = 3, 2, 1, 0` cleanly!). **Note:** in F1 you do NOT even need exact internal phone boundaries — only phrase/word boundaries!
   - **F2 training:** masked flow-matching over full utterance (mask random span $[a, b]$ given surrounding clean audio as acoustic context, Voicebox/E2-TTS paradigm) — wait: **F5-TTS/E2-TTS doesn't even need forced alignments for training** (it pads text with filler tokens to match audio length), **only a total-duration predictor at inference** — BUT total-duration-only F5-TTS suffers *severe* length-mismatch hallucinations/cuts on short or hard multilingual phrases (just like B!), whereas **duration-aligned Matcha-style F2** eliminates internal drift at the cost of needing forced alignments!
5. **Losses + gradient paths:**
   - **F1:** $\mathcal{L}_{\text{flow}}$ (on block frames, **zero `eos_weight`!**) + $\mathcal{L}_{\text{dur}}$ (detached planner `P_θ`). Wait: optional block-end acoustic-decay loss on last 2 frames of terminal block ensures crisp endings!
   - **F2:** Flow-matching MSE on masked block frames + $\mathcal{L}_{\text{dur}}$ (detached). Zero EOS loss anywhere!
6. **Causal inference pseudocode (F1 — EOS-free Block-AR Pocket):**
```python
blocks = split_prosodic_blocks(ipa, max_words=4)      # M blocks, M >= 1
T_blks, P_blks = planner.predict_blocks(h_enc, blocks, v_pool)
T_blks = [clamp(T_m, T_min, T_blk_max) for T_m in T_blks]
P_blks = [clamp(P_m, 0, P_max) for P_m in P_blks[:-1]] + [0]
T_blks[-1] += H_tail                                  # explicit terminal decay
kv_state = init_kv_with_prefix(v_emb, full_t_emb)     # continuous voice + global text
for m, (blk, T_m, P_m) in enumerate(zip(blocks, T_blks, P_blks)):
    for tau in range(T_m):
        phi = block_phi(tau, T_m, m, M, blk_mask(blk))
        z_cond, z_null = backbone_step(inp, kv_state, fb_row0=W_phi(phi))
        y_t = flow_decode(z_null + cfg*(z_cond - z_null), noise_t, n_steps)
        emit(y_t)                                     # EXACTLY T_m frames
        inp = flow_lm.input_linear(y_t.expand(R, 1, -1))
    # Explicit bounded inter-block pause (optional: silence-conditioned frames)
    for p in range(P_m):
        phi = pause_phi(p, P_m, m, M)
        z_cond, z_null = backbone_step(inp, kv_state, fb_row0=W_phi(phi))
        y_t = flow_decode(z_null + cfg*(z_cond - z_null), noise_t, n_steps)
        emit(y_t)
        inp = flow_lm.input_linear(y_t.expand(R, 1, -1))
return finish("COMPLETE_PLAN_UNVERIFIED", total_frames)  # finite by loop!
```
7. **CFG + KV-cache interaction:**
   - **F1:** `W_phi(phi)` enters **row 0 (`cond`) only**, keeping `null` unconditional. KV cache carries seamlessly across all blocks (continuous voice, prosodic declination, coarticulation at word seams!). **Bonus:** since `t_emb` in the prefix is still the full utterance text (plus `blk_mask` saying "you are currently on block $m$"), lookahead prosody (e.g. rising intonation before a comma/question!) works natively!
   - **F2:** Standard CFG velocity $v = v_{\text{null}} + \gamma(v_{\text{cond}} - v_{\text{null}})$ on each parallel block; **no KV cache at all** (eliminates NaN-pad KV hazards entirely!).
8. **Streaming / batching:**
   - **F1:** **True 80 ms frame-by-frame streaming!** First-frame latency identical to Pocket TTS (`< 1` frame + `< 1 ms` planner!). Full batching works (note: slightly different block boundaries per row require per-row `phi[b]` — trivial tensor indexing!).
   - **F2:** **Block-latency streaming:** must wait to finish block $m$ (say `0.6–1.2 s` audio) before emitting block $m$'s first sample (time-to-first-audio = planner + $K$-step DiT forward on block 1, typically `50–150 ms` GPU, **slower on CPU**!). Very fast batch throughput!
9. **Complexity + added params:**
   - **F1:** Planner `(B)` (`~0.66M`) + `W_phi: Linear(6, 1024)` (`6K`) + optional block-pointer embedding (`~262K`) ≈ **`0.7M – 1.0M` params**. Removes `out_eos` (`-1,025` params).
   - **F2:** **New bidirectional DiT/Flow backbone** (12–16 layers, `d=768–1024` ≈ `80M – 150M` params trained from scratch, OR un-causalized Pocket 24L = `0` new backbone params + heavy full retrain!). Plus planner `~0.7M`.
10. **Migration path:**
    - **F1:** Zero-init `W_phi = 0` from existing Pocket/UPB checkpoint! **Crucial risk:** Pocket was never trained to *finish* block $m$ cleanly at `countdown == 0`! Needs fine-tuning (probably 2,000–5,000+ steps with block-aligned spans, **NOT** a 500-step fork!).
    - **F2:** **Abandonment / greenfield rewrite** of the Pocket AR backbone — incompatible with current checkpoints and `acquire3.py`!
11. **Acquisition compatibility:**
    - **F1:** **Very strong once backbone learns countdown semantics!** Because termination is a *loop counter* + learned pacing toward `tau = T_m`, a 500-step new-language acquisition **cannot introduce 20 s terminal silences or frame caps**, even under UPB's ramped EMA (`W0 = 1.67e-18`)! Worst case: pacing slightly compresses/stretches inside `T_m` (noticeable as rate/cut drift only if `P_θ` is grossly miscalibrated for the new language — keep `P_θ` adaptable with tiny language FiLM!).
    - **F2:** Also immune to infinite silence across acquisitions; needs per-language duration adaptation (`d_hat`) and retains full compositional IPA encoder (`hybrid_v3`).
12. **Failure modes / counterexamples:**
    - **F1 pacing failure:** if `T_m` is 30% too short for block $m$, the model must either rush speech unnaturally (chipmunk/slurred!) or get truncated at `tau == T_m`! If `T_m` is 30% too long, the model emits dead silence or babble padding to fill the remaining frames!
    - **F1 cross-block boundary artifact:** splitting mid-intonation phrase can flatten pitch resets unless `blocks` follow real prosodic punctuation/syntax groups (and even then, comma vs period prosody differs!). **Coarticulation risk** if blocks split inside consonant clusters (never split mid-word!).
    - **F1 loss of expressive freedom:** exact-length generation fights natural variability unless `T_m` is treated as a *soft elastic target* (or sampled stochastically from `P_θ`!).
    - **F2 high CPU/streaming cost:** parallel DiT with $K=8$–$16$ Euler steps per block hurts CPU real-time serving and first-audio latency (plus duplex barge-in granularity drops from 80 ms frame to whole block!).
    - **Neither F1 nor F2 verifies acoustic completeness** — a block allocated `T_m = 12` frames can still silently omit a word inside those 12 frames!
13. **Mac-CPU-testable prototype:**
    - **F1:** Build `BlockScheduler` + `block_phi` + unit tests verifying hard finite bound `sum(T_m + P_m)`, zero mid-word splits, terminal `H_tail`, and zero-init parity with unconditioned input; simulate rate mismatch (`0.8x` / `1.25x`) in a synthetic toy 1-D AR decoder to inspect stretch/cut trade-off.
    - **F2:** Not needed until F1 falsified (high compute rewrite).
14. **Smallest decisive GPU experiment:**
    - **F1:** Fork from current best UPB checkpoint (zero-init `W_phi`, detached `P_θ` trained on D1-clean word/phrase spans). Train matched 2-arm comparison (e.g., `2000` steps — **note** `500` steps with ramped EMA tests pacing poorly, disclose EMA schedule!): **F1 (EOS-free countdown blocks)** vs **plain baseline (native EOS)**, same data/seed/steps. Evaluate on torture v1 (`616` gens): trail, caps, **AND PER/CER + naturalness/prosody** (specifically checking for rushing/truncation when `P_θ` errs by `> 20%`!).
15. **Falsification + release criteria:** Kill **F1** if under real `P_θ` predictions (not oracle `T_m`!), PER/CER degrades `> +1.5 pp` vs baseline OR adjudicated cuts `> 0.5%` OR **trail>2s > 0.5%** (e.g., model pads trailing silence inside `T_m`!) OR blind prosody/naturalness regresses materially. *(Note: testing **oracle `T_m`** vs **predicted `T_m`** is mandatory to separate "can Pocket obey countdown?" from "is `P_θ` accurate enough?")*

---

### Candidate (G) — Tiny Causal Content Verifier (Known-Text Forced-Alignment + Garbage Sink)

*Question: Can a tiny causal verifier distilled/trained from offline multilingual ASR/CTC detect **omission, repetition, stall, and babble** from emitted audio **without** running a large ASR at inference?*

**First-principles insight — why this beats `UPB_TRANSFER.md` Wave 18's wall:**
Wave 18 `[MEASURED]` found **open-vocabulary** CTC on 12.5 Hz Mimi latents hits `PER = 0.51` (deletion share `0.65`). **Known-text forced alignment/verification** is a strictly easier statistical task than open-vocabulary decoding:
1. You already know $S = (s_1, \dots, s_L)$ — the Viterbi/Forward DP only chooses *when* each $s_i$ happened (or fell into `SILENCE`/`GARBAGE`), NOT which of ~229 phonemes occurred blindly!
2. Even better: **tap Mimi's decoder intermediate features at ~50 Hz (`4x` latent rate, `20 ms/frame`)** inside the existing streaming Mimi decoder (`[UNVERIFIED]` exact layer/channel — inspect `mimi.decoder` on worker!). That completely eliminates the `80 ms` sub-frame closure/tap deletion wall at nearly zero extra codec compute!

1. **Exact architectural change:** Separate, read-only, **zero-backbone-modification** module $V_\chi$ running post-sample:
   - **Input (two variants):**
     - **G-12.5Hz (simplest, fastest):** Mimi latent `y_t: [1, 32]` (no decode needed for verification! 12.5 Hz → subject to Wave 18 deletion wall; suitable for *coarse* word/syllable/babble/silence verification, NOT individual short stops!).
     - **G-50Hz (recommended!):** Causal intermediate activation map `h_mimi[4t : 4t+4]: [1, 4, C_tap]` from Mimi's causal decoder (already computed while generating PCM!) — **or** lightweight causal log-mel frontend (80 bins, 20 ms hop, `< 0.1 ms` CPU) on decoded PCM `pcm_t`! *(Log-mel is **codec-independent** and verifiable on real speech + Mimi round-trip!)*
   - **Acoustic Emission Network:** 2-layer causal depthwise-separable ConvNet / GRU (`d=256`) emitting **per-20ms-frame log-probabilities** over:
     $$\mathcal{A} = \underbrace{\mathcal{P}_{\text{univ}}}_{\sim 230\text{–}300\text{ phones}} \;\cup\; \{\texttt{BLANK},\; \texttt{SIL},\; \texttt{GARBAGE}\}$$
     *(Test **atomic universal IPA logits** vs **factorized schema-v3 feature log-likelihoods** `[HYPOTHESIS]`: note Wave 33 T32-1 `[MEASURED: UPB_TRANSFER.md]` killed articulatory-aux BCE for open-vocab frame-head accuracy, so do NOT assume factorized wins without an ablation!)*
   - **Exact Causal Known-Text Monotonic Forward/Viterbi DP** over expanded CTC sequence $\tilde{S} = (\texttt{b}, s_1, \texttt{b}, s_2, \dots, s_L, \texttt{b})$ (length $2L + 1$) **in parallel with an unconstrained `GARBAGE` / `SIL` background model** (competitive log-likelihood ratio $\text{LLR}_t$!).
2. **Math formulation:**
   - **Exact CTC Forward recurrence (causal, $O(L)$ per 20 ms step, trivial for $L \le 300$!):**
     $$\alpha_t(j) = \text{logsumexp}_{j' \in \text{pred}(j)} \alpha_{t-1}(j') + \log p(a_j \mid h_{\le t}),$$
     where $\text{pred}(j)$ allows stay (`j`), step-1 (`j-1`), and blank-skip (`j-2` when $a_j \neq \texttt{BLANK} \land a_j \neq a_{j-2}$).
   - **Expected alignment cursor & remaining content (causally from actual audio!):**
     $$\pi_t(j) = \text{softmax}_j(\alpha_t(j)), \qquad u_t = \sum_{j=0}^{2L} \pi_t(j) \cdot \left\lceil \frac{j}{2} \right\rceil, \qquad P_{\text{complete}}(t) = \pi_t(2L-1) + \pi_t(2L).$$
   - **Babble / omission / hallucination detector (competing background HMM):**
     Maintain unconstrained log-likelihood $\beta_t = \text{logsumexp}_a (\beta_{t-1} + \log p(a \mid h_{\le t}))$ (or max-per-frame unconstrained path, i.e., **unconstrained CTC / best-phone path** minus a mild prior penalty $\kappa$ to avoid matching noise), and track **windowed log-likelihood ratio**:
     $$\Delta\text{LLR}_t = \frac{1}{W_v}\sum_{\tau=t-W_v+1}^{t} \big(\Delta \max_j \alpha_\tau(j) - \Delta \beta_\tau\big).$$
     - If $P_{\text{complete}}(t) > 1 - \epsilon_c$ **and** trailing silence $\ge H_{\text{short}}$ (e.g. `2–4` frames = `0.16–0.32 s`) **and** **global alignment score passes** ($\text{LLR}_{\text{utt}} > \theta_{\text{ok}}$) **and** every required **syllable/word peak** registered non-trivial posterior mass → **`COMPLETE_VERIFIED`**!
     - If speech continues loudly **after** $P_{\text{complete}} \approx 1$ while `SIL` log-prob is low and `GARBAGE`/phone-mismatch mass is high → **`FAILED_BABBLE`** (stops immediately in `~0.24–0.40 s`, **does NOT wait 25 s!** — solving `yo__2150`!).
     - If `ΔLLR_t` collapses mid-utterance (skipped word, repeated word, hallucinated phrase) → **latch `FAILED_OMISSION` / `uncertain`** (never fake `COMPLETE_VERIFIED`!).
   - **Optional Repetition Detector:** augment the DP graph with a tiny penalty back-edge from end-of-word $w$ to start-of-word $w$ (or to start of any recent word $w-1..w$): if the Viterbi path takes the back-edge, **repetition is caught explicitly!**
3. **Tensor shapes / state:**
   - Per `80 ms` latent frame (`4` sub-frames at `50 Hz`): `x_sub: [1, 4, 80]` (log-mel) or `[1, 4, C_tap]` (Mimi tap), Conv/GRU hidden `[1, 256]`, emissions `log_p: [4, ~300]`.
   - DP state: `α: [2L+1]` float32 (`L <= 300` → `601` floats = `2.4 KB`!), optional back-edge state, `β: scalar`, sliding `LLR` ring buffer (`25` floats).
4. **Training targets + label construction:**
   - **CTC loss on real speech + Mimi round-trip audio** (dual-tier! per `UPB_TRANSFER.md` T5), supervised directly against target IPA sequences `S` (no forced alignments needed for training CTC!).
   - **Distillation (even stronger!):** offline teacher (e.g. `xlsr53` / `lv60-espeak-cv-ft` / multilingual wav2vec2-CTC — *license audit required per artifact before use!*) generates frame-level soft posteriors at `50 Hz`, giving **dense frame-level supervision** instead of sparse CTC spikes, plus explicit `SIL`/`GARBAGE` labels!
   - **Negative/adversarial calibration set (mandatory!):** construct synthetic corrupted audio **on worker**: (a) drop middle/final word, (b) duplicate a word, (c) splice post-speech babble/noise, (d) truncate final `100–300 ms` consonant (`it12428` style!), (e) insert `1.0–1.5 s` internal pause (`it10446` style!). Tune/validate `θ_ok` and `H_short` strictly on held-out calibration folds (never torture test set!).
5. **Losses + gradient paths:** Completely decoupled from TTS backbone (`0` gradient into `flow_lm` or `cpe`!).
   $$\mathcal{L}_V = \mathcal{L}_{\text{CTC}}(S, \log p) + \lambda_{\text{kd}} \text{KL}(p_{\text{teacher}} \,\|\, p) + \lambda_{\text{sil}} \text{BCE}(p_{\text{SIL}}, y_{\text{sil}}).$$
   *(Teacher runs offline once; online student is 1–2M params!)*
6. **Causal inference pseudocode:**
```python
dp = KnownTextCTCDP(target_phones=S, allow_repeat_edges=True)  # 2L+1 + back-edges
for t in range(T_max):
    z_cond, z_null = backbone_step(inp, kv_state)
    y_t = flow_decode(z_null + cfg*(z_cond - z_null), noise_t, n_steps)
    pcm_t, h_tap_t = mimi_stream_decode_with_tap(y_t, mstate)   # 4 sub-frames @ 50Hz
    emit(pcm_t)
    log_p = verifier_step(h_tap_t or log_mel(pcm_t), v_state)   # [4, V]
    for sub in range(4):
        st = dp.step(log_p[sub])   # returns p_complete, u_t, llr_win, repeat_flag, sil_p
    if st.repeat_flag: return finish("FAILED_REPETITION", t)
    if st.llr_collapsed: return finish("FAILED_OMISSION", t)
    if st.p_complete >= 0.95:
        tail_ok = (st.sil_run >= H_short_sub) or (st.post_complete_babble_sub >= H_bab)
        if tail_ok:
            if st.post_complete_babble_sub >= H_bab: return finish("FAILED_BABBLE", t)
            if st.utt_coverage_ok and st.utt_llr >= theta_ok:
                return finish("COMPLETE_VERIFIED", t)
            return finish("FAILED_OMISSION", t)
    if st.sil_run >= pause_budget_sub and st.p_complete < 0.95:
        return finish("FAILED_STALLED" if t < min_active else "FAILED_UNCERTAIN_END", t)
    inp = flow_lm.input_linear(y_t.expand(R, 1, -1))
return finish("FAILED_BOUNDED", T_max - 1)
```
   *(Subtle critical detail: **causal CTC blank-runner lag!** Standard causal CTC emits a phoneme peak ~1–3 sub-frames (`20–60 ms`) after acoustic onset; verify `H_short_sub` (`e.g. 8–16 sub-frames = 0.16–0.32 s`) comfortably clears final-consonant emission lag so `it12428` is NEVER cut!)*
7. **CFG + KV-cache interaction:** **100% decoupled!** Zero interaction with CFG, `z_guided`, `z_null`, KV cache, or NaN left-pads! Works identically at CFG=1, CFG=2, any sampler (`lsd`, `ot`, `n_steps`), and **even on external/non-Pocket models!**
8. **Streaming / batching:** Strictly causal (`20 ms` sub-frame resolution, `<= 1` frame decoder lag = `80 ms` if decoded per frame). **Tiny runtime cost:** `1–2M` param Conv/GRU + `O(L)` logsumexp over `600` floats takes **`~0.1–0.5 ms/frame` CPU** (orders of magnitude faster than running Whisper/XLSR!). Batching: pad `S` to `L_max` and run vectorized `[B, 2L_max+1]` logsumexp (pure tensor op!).
9. **Complexity + added params:**
   - **G-12.5Hz:** `32 -> 256` + 2 causal GRU/Conv layers (`~0.85M`) + `256 -> 300` (`77K`) ≈ **`0.95M` params**.
   - **G-50Hz (log-mel 80-bin, recommended):** `80 -> 256` (`21K`) + 3-layer causal ConvNeXt/Bi-free Conformer-block (`k=5`, dilated `[1,2,4]`, `~0.8M`) + 1 GRU(`256`) (`395K`) + `256 -> 300` (`77K`) ≈ **`1.3M` params** (zero teacher at inference!).
   - *(Note: Mimi-tap vs log-mel: log-mel has **zero dependency on Mimi internal layer layouts** and transfers to real-audio validation seamlessly!)*
10. **Migration path:** **Instant plug-in** onto EVERY existing UPB checkpoint (G1, D3A3000-EMA, C2-A1, future generations) with zero retrain of the TTS backbone and bit-identical prefix audio!
11. **Acquisition compatibility:** **BEST of all 9 architectures!** Because `V_χ` operates on universal IPA + audio (`log-mel`), **no 500-step TTS acquisition fork can ever corrupt or drift `V_χ`!** Only when adding genuinely **unseen phonetic segments** absent from `V_χ`'s training inventory does `V_χ` need an incremental universal-IPA update (or **factorized schema-v3 feature log-likelihood** fallback so unseen combinations of known features work zero-shot — test empirically vs atomic!).
12. **Failure modes / counterexamples:**
    - **12.5 Hz deletion wall (if G-12.5Hz used):** misses short stops/taps → false `FAILED_OMISSION` or missed cuts. **Avoid G-12.5Hz for final-consonant verification; use G-50Hz!**
    - **Unseen/zero-shot phoneme or language shift (e.g. `yo` tones, clicks, `ř`):** acoustic mismatch depresses `LLR` on *valid* speech → elevated false `FAILED_OMISSION` (fails **closed**, safe against fake success, annoying UX unless `V_χ` is trained multilingually + `GARBAGE` threshold calibrated per-phone-seenness!).
    - **Voice-cloning timbre shift / noisy reference:** if `V_χ` overfits clean speakers, hoarse/expressive voices degrade `LLR` (train with heavy speaker diversity + Codec round-trip!).
    - **Homophone / subtle vowel-substitution blindness:** if `V_χ` is tiny (`1.3M`), subtle phonetic contrasts (e.g. `i` vs `ɪ`, voiced vs voiceless stop in noise) have weak margin — **be honest: `V_χ` reliably detects omissions, repetitions, stalls, babble, and gross mispronunciations; it is NOT a human ear for subtle accent/allophone fidelity!**
    - **Non-causal CTC peaking bias on quiet trailing fricative:** `/s, f, θ/` at `-45 dBFS` can blend into `SIL`; mitigate by training `V_χ` on real un-trimmed soft tails + `log-mel` dynamic range compression (no linear RMS floor!).
    - **Teacher license audit:** offline distillation teacher weights (`xlsr53` / `wav2vec2` / `Whisper`) need component-level license review `[MEASURED: UPSTREAM_SYNTHESIS.md §5]` before commercial training data generation! Training pure CTC directly on public licence-clean speech avoids teacher-weight terms entirely (tradeoff: slower convergence / slightly weaker frame calibration).
13. **Mac-CPU-testable prototype:** Build pure-Python/PyTorch `KnownTextCTCDP` (exact Forward logsumexp + `SIL`/`GARBAGE` background + repetition back-edges) and unit-test on **synthetic posterior matrices** simulating: (i) clean speech, (ii) 1-word omission, (iii) 1-word repetition, (iv) `1.5 s` internal pause (`it10446`), (v) quiet final fricative (`it12428`), (vi) post-speech babble (`yo__2150`), (vii) blank-runner lag of 3 sub-frames, (viii) NaN input! Verify 0 false `COMPLETE_VERIFIED` on (ii), (iii), (vi) and 0 premature cuts on (iv), (v)!
14. **Smallest decisive GPU experiment:** Train **`G-50Hz` log-mel causal CTC verifier (`~1.3M` params)** on existing UPB multilingual D1-clean training audio (real + Mimi round-trip, NO TTS backbone run!). Evaluate **offline first** on: (a) synthetic corrupted real speech (omission/repeat/truncate-150ms/babble/pause-1.5s), (b) **all 616 torture-battery v1 OFF waveforms + CTC-adjudicated labels** (exact paired comparison vs RMS-v1 and vs `C2` progress head!). Budget: ~1–2 GPU-h training + minutes replay `[HYPOTHESIS: est.]`.
15. **Falsification + release criteria:** Kill `G-50Hz` (at `1.3M` scale) if on held-out corrupted-speech validation: omission-detection AUROC `< 0.90` OR babble-detection AUROC `< 0.90` OR on torture v1 (`616` gens) **false-cut rate `> 0.5%`** OR **`trail>2s > 0.5%`** OR **`trail p95 >= 0.8 s`** OR false-`FAILED_OMISSION` rate on clean human+Mimi reference clips `> 3%` (too noisy for UX!). *Also directly test G-12.5Hz vs G-50Hz matched — expects G-50Hz to beat G-12.5Hz cleanly on final-consonant truncation.*

---

### Candidate (H) — *[Own Alternative 1]* Content-Velocity ODE + Post-Sample Verifier (Closed-Loop EOS-Free)

*Core insight: Combine the **best measured signal** UPB already proved (`z_cond` progress MAE `0.039`) in **length-invariant differential form** ($\dot{u}_t$, local content velocity!) with **post-sample causal acoustic verification (G-50Hz)** and **zero `out_eos` dependence** — eliminating CFG poisoning, absorbing silence basins, and open-loop phantom clocks simultaneously, **without** rewriting Pocket's transformer architecture!*

1. **Exact architectural change:**
   - **No change to `flow_net` or `out_eos` serving math** (`out_eos` simply ignored/deprecated; `flow_net` stays 100% intact on `z_guided`!).
   - Two tiny decoupled modules:
     1. **Differential Content-Velocity & Mode Head $D_\eta$** reading `(z_cond[t], y_t)` (NOT `z_guided`!): emits mode distribution $m_t \in \{\texttt{SPEECH}, \texttt{PAUSE}, \texttt{TAIL}\}$ and instantaneous content velocity $\dot{u}_t = \Delta u_t \ge 0$ (phones/frame, mean $\mu_t$ & log-var $\log\sigma_t^2$, plus soft boundary indicator).
     2. **Post-Sample Acoustic Verifier $V_\chi$** (`G-50Hz` log-mel DP over known target $S$ with `GARBAGE`/`SIL` sink and repetition back-edges).
   - **Closed-loop state fusion (Kalman-style monotone filter):**
     The verifier's audio-grounded expected cursor $u_t^{\text{aud}}$ corrects the backbone's predicted integral $u_t^{\text{pred}}$ — **and divergence $|u_t^{\text{pred}} - u_t^{\text{aud}}| > \delta_{\text{div}}$ IS ITSELF the omission/hallucination/stall alarm!**
2. **Math formulation:**
   - Continuous monotone content coordinate $s_t \in [0, L]$ (starts $s_0 = 0$):
     - Predict: $s_t^- = \text{clip}(s_{t-1} + \mathbb{I}[m_t = \texttt{SPEECH}] \cdot \dot{u}_t,\; 0,\; L)$.
     - Observe (from `G-50Hz` posterior mean + variance $(u_t^{\text{aud}}, v_t^{\text{aud}})$):
       $$K_t = \frac{\sigma_t^2}{\sigma_t^2 + v_t^{\text{aud}}}, \qquad s_t = \text{clip}\big((1 - K_t) s_t^- + K_t u_t^{\text{aud}},\; s_{t-1},\; L\big).$$
     - **Innovation / disagreement residual:** $e_t = s_t^- - u_t^{\text{aud}}$!
       - $e_t \gg 0$ sustained (`pred` rushing ahead of `audio`!) $\Rightarrow$ **model omitted speech or stalled while thinking it moved!**
       - $e_t \ll 0$ sustained (`audio` ahead of `pred`) $\Rightarrow$ rate surprise (adjust `s_t` upward cautiously if `LLR` high!).
       - $m_t = \texttt{PAUSE}$ bounded by `pause_budget` (`1.5 s` default; `FAILED_STALLED` if never spoke).
       - **Hard `TAIL` transition:** once `s_t >= L - ε` **and** `P_complete(G-50Hz) >= 0.90`, enter `TAIL` (≤ `H_tail = 5` frames = `0.40 s`), stop cleanly on first `SIL` sustain (`2–3f` = `0.16–0.24 s`!) → **`COMPLETE_VERIFIED`**!
       - If `s_t >= L - ε` while `G-50Hz` disagrees (`P_complete < 0.90` or `LLR` low) → **bounded grace window (`<= 8f`), then `FAILED_OMISSION` / `FAILED_UNCERTAIN_END`** — NEVER fake success!
   - **Why $\dot{u}_t$ beats `progress_remaining` $r_t$:**
     - **Length-invariant O(1) target:** on a 20 s utterance (`L=200` phones), $r_t$ shrinks by `0.004/frame` (vanishing step signal, hard threshold `ε=0.05` = `10` phones = **`~1 full word` truncated if miscalibrated!**). By contrast, $\dot{u}_t$ is always `~0.5–2.0 phones/frame` regardless of whether the utterance is `1` word or `30` seconds!
     - **Monotone integration** eliminates progress-regression spikes by construction; `e_t` catches acoustic disagreement directly!
3. **Tensor shapes / state:** `z_cond: [1, 1024]`, `y_t: [1, 32]`, `h_t` (G-50Hz): `[4, 80] -> [4, ~300]`, DP `α: [2L+1]`. Filter state: 4 scalars `(s_t, P_t, pause_run, tail_run)` + DP buffer (`~3 KB`).
4. **Training targets + label construction:**
   - For $D_\eta$: $\dot{u}_t^* = c_t - c_{t-1} \in [0, 4+]$ directly from `progress_labels.consumed_counts` (`[MEASURED: progress_labels.py]`), `m_t^*` = `SPEECH` if $\dot{u}_t^* > 0$ or inside active phone span, `PAUSE` if blank between phones `0 < c_t < L`, `TAIL` if $c_t = L$!
   - For $V_\chi$: exact CTC (+ optional offline distillation) targets on real + Mimi round-trip audio, same as `(G)`.
   - **Zero backbone retraining required for H-v0** (both `D_\eta` and `V_\chi` attach read-only to existing checkpoints!).
5. **Losses + gradient paths:**
   - $D_\eta$: $\text{GaussianNLL}(\dot{u}_t^*, \mu_t, \sigma_t) + \text{CE}(m_t^*, m_t)$ with **heavy `z_cond` dropout (`p=0.5`)** so $D_\eta$ genuinely reads `y_t`! Detached from backbone in H-v0 (zero risk to audio!).
   - $V_\chi$: $\mathcal{L}_{\text{CTC}} + \lambda_{\text{kd}}\mathcal{L}_{\text{KD}} + \lambda_{\text{sil}}\mathcal{L}_{\text{sil}}$, completely independent.
   - *(Optional H-v1: once H-v0 verified, feed remaining coordinate $(L - s_t, m_t, e_t)$ back into backbone row 0 with zero-init `Linear(4, 1024)` for active pacing!)*
6. **Causal inference pseudocode:**
```python
s, pause_run, tail_run, div_run = 0.0, 0, 0, 0
dp = KnownTextCTCDP(target_phones=S, allow_repeat_edges=True)
for t in range(T_max):
    z_cond, z_null = backbone_step(inp, kv_state)
    y_t = flow_decode(z_null + cfg*(z_cond - z_null), noise_t, n_steps)
    pcm_t = mimi_stream_decode_1frame(y_t, mstate)
    emit(pcm_t)
    # 1. Predict velocity from (z_cond, y_t)
    u_dot, u_var, mode = vel_head(z_cond, y_t)
    s_pred = min(L, s + (u_dot if mode == SPEECH else 0.0))
    # 2. Observe acoustic posterior via G-50Hz DP
    for sub in range(4):
        st = dp.step(verifier_step(log_mel_sub(pcm_t, sub), v_state))
    # 3. Monotone Kalman fusion + innovation check
    K = u_var / max(u_var + st.u_var, 1e-6)
    s = min(L, max(s, (1 - K) * s_pred + K * st.u_mean))
    if abs(s_pred - st.u_mean) > div_thresh_phones: div_run += 1
    else: div_run = 0
    if st.repeat_flag: return finish("FAILED_REPETITION", t)
    if div_run >= div_sustain and st.llr_collapsed: return finish("FAILED_OMISSION", t)
    # 4. Explicit EOS-free termination
    if s >= L - eps_u and st.p_complete >= 0.90:
        tail_run += 1
        if st.sil_run >= 8 or tail_run >= H_tail:       # 0.16s silence OR 0.40s cap!
            reason = "COMPLETE_VERIFIED" if st.utt_llr >= theta_ok else "FAILED_OMISSION"
            return finish(reason, t)
        if st.post_complete_babble_sub >= 12:            # 0.24s babble after done!
            return finish("FAILED_BABBLE", t)
    elif st.sil_run >= pause_budget_sub:
        return finish("FAILED_STALLED" if s < 1.0 else "FAILED_UNCERTAIN_END", t)
    inp = flow_lm.input_linear(y_t.expand(R, 1, -1))
return finish("FAILED_BOUNDED", T_max - 1)
```
   **Look at those trail numbers:** once content ends, `sil_run >= 8 sub-frames (0.16 s)` or `H_tail = 5 frames (0.40 s)` — **NOT `12f = 0.96 s`!** It breaks the RMS Pareto wall *by construction*, because `s >= L - eps_u ∧ p_complete >= 0.90` guarantees we only apply the tight `0.16–0.40 s` hangover *after* the last phoneme has actually been acoustically confirmed!
7. **CFG + KV-cache interaction:** Zero corruption! H-v0 changes **nothing** in `z_guided`, `flow_net`, or KV caches; `out_eos` is completely removed from the stop path! Even better: H-v0 **isolates and measures CFG drift directly** (when `z_guided` diverges from `z_cond`, `e_t = s_pred - u_aud` spikes!).
8. **Streaming / batching:** Strictly frame-causal, 0 extra frame lookahead (`80 ms` single-frame Mimi decode). `< 0.5 ms` CPU overhead/frame. Fully batchable!
9. **Complexity + added params:** `D_\eta` (`1024->256` + `32->64` + heads ≈ `290K`) + `V_\chi` (`G-50Hz` ≈ `1.3M`) ≈ **`1.6M` params total** (`~1%` of backbone, zero inference teacher!).
10. **Migration path:** **Instant drop-in** on every existing UPB checkpoint (zero audio change, zero parent overwrite!). Optional H-v1 adds zero-init feedback once H-v0 passes.
11. **Acquisition compatibility:** **Very high!** `V_\chi` is frozen and language-universal across 500-step forks; `D_\eta` is tiny, read-only, and anchored/re-probeable in minutes on the fork's frozen backbone — a 500-step acquisition fork under ramped EMA **cannot** destroy the verifier or re-introduce 20 s silences!
12. **Failure modes / counterexamples:**
    - **Unseen phoneme missing from `V_\chi`:** `u_aud` stalls on the unseen segment while `s_pred` advances → `div_run` fires `FAILED_OMISSION` (safe fail-closed, but UX friction until `V_\chi` sees that phone or uses feature-based fallback!).
    - **Extreme speaking rate (e.g. `> 2x` fast):** if `D_\eta` variance $\sigma_t$ under-covers, Kalman gain $K_t$ could be too low — enforce a minimum floor on $K_t$ (or reset `s_pred` to `st.u_mean` whenever `st.llr_win` is high, i.e., trust verified audio over prediction!).
    - **H-v0 does NOT *prevent* the backbone from hallucinating babble or skipping a word** — it *detects and terminates/fails* it cleanly (optional bounded retry with a different seed or lower `temp` recovers at serving time!). Active prevention of skips/babble belongs to `(I)`.
    - **20 s utterance `u_var` drift:** over 250 frames, small unbiased velocity noise accumulates variance $\sim \sqrt{T}$ — handled cleanly because `V_\chi` resets variance every voiced frame via Kalman observation!
13. **Mac-CPU-testable prototype:** Extend `(G)`'s synthetic DP testbench with the monotone Kalman filter `(s, u_dot, u_var, u_aud, v_aud)`: test (a) 20 s utterance with biased `u_dot` (`+15%` / `-15%`) rescued by `u_aud`, (b) forced omission (audio skips word 5 of 10 → `e_t` triggers `FAILED_OMISSION`), (c) quiet final fricative (`it12428` → tight `0.16 s` post-complete hangover waits for fricative emission!), (d) `1.5 s` internal pause (`it10446` → `s < L`, zero cut!), (e) post-speech babble (`yo__2150` → stopped in `0.24 s` as `FAILED_BABBLE`!).
14. **Smallest decisive GPU experiment:** Fuse with `(G)`'s `G-50Hz` training (`+15 min` for `D_\eta` probe on frozen `D3A3000-EMA`, same aligned D1-clean pools!). Evaluate H-v0 on torture v1 (`616` gens) against `(A)` RMS-v1, `(A)` C2-progress-gated, and `(G)`-alone: measure **trail>2s, trail p95 (`<0.8s` target!), adjudicated content cuts (`<=0.5%` target!), `FAILED_BABBLE` precision, `FAILED_OMISSION` false-alarm on clean refs, AND effect on long utterances (`> 10 s`) vs short (`1–2` words)**!
15. **Falsification + release criteria:** Kill H-v0's Kalman fusion if `D_\eta + V_\chi` fails to beat `V_\chi`-alone (i.e. `D_\eta` adds zero precision/latency benefit — Occam's razor favors simpler `(G)`!). Release requires on torture v1: `trail>2s <= 0.5%`, `trail p95 < 0.8 s`, adjudicated content cuts `<= 0.5%`, `FAILED_OMISSION` false-alarm on clean reference audio `<= 3%`, and ≥2 seeds with retention battery untouched (`0` prefix diff before stop!).

---

### Candidate (I) — *[Own Alternative 2]* Consume-and-Emit Remaining-IPA-Queue Backbone with Monotonic Cross-Attention (Ambitious EOS-Free Architecture)

*Question: If we were willing to perform one deliberate architectural upgrade to build a **truly universal, compositional, EOS-free phonetic TTS backbone**, what is the cleanest possible architecture?*

**First-principles design:** Remove the root cause of all 6 pathologies at once:
1. **No static text prefix inside self-attention** (so the KV cache holds *only* `[bos_before_voice, voice_prompt, generated_audio]`, keeping voice timbre & acoustic continuity clean and removing prefix-length scaling from self-attention!).
2. **Dynamic Monotonic Cross-Attention over the IPA Queue** inserted into a subset of layers (e.g. 6 of 24: layers `{3, 7, 11, 15, 19, 23}`), reading a **sliding/monotonic soft window** centered on the explicit cursor $u_t$ over `E = [e_1, ..., e_L, e_END]` (with `e_END` explicitly representing end-of-text!).
3. **Explicit Unspoken-Remainder Input** fed every step: `q_t = [e_{k_t}, e_{k_t+1}, rem_pool(E_{k_t:L}), frac_rem]` — the backbone **literally sees what remains to be spoken** at every frame, making silence-basin confusion and accidental skips structurally hard!
4. **EOS-free termination:** `out_eos` is **deleted**. Advancement uses a **monotonic attention/advance head** (word-level cursor $w_t$ or phone-level soft monotonic alignment $\alpha_t \in \Delta^{L+1}$ trained with exact forward marginalization / CTC-like loss on acoustic frames $y_t$, optionally gated by `G-50Hz`!). Once mass reaches `e_END` (confirmed acoustically by `G-50Hz` or `tail_done`), emit `<= H_tail` (`<= 5f`) decay frames and **halt deterministically**.

```mermaid
flowchart TB
    IPA["IPA S -> UPBEncoder (hybrid_v3)"] --> Q["Phonetic Queue E = [e_1..e_L, e_END]"]
    Q --> MONO["Monotonic Window Mask M(u_t) (local + unspoken tail)"]
    VP["Voice Prompt v_emb"] --> SA["24L Causal Self-Attn (KV: voice + y_<t ONLY)"]
    YL["Prev latent y_{t-1} + rem_summary(u_t)"] --> SA
    MONO --> CA["Gated Cross-Attn (6/24 layers, bottleneck d=512)"]
    SA --> CA
    CA --> ZC["z_cond (and z_null with CA masked to 0!)"]
    ZC --> FLOW["flow_net(z_guided) -> y_t"]
    FLOW --> MIMI["Mimi streaming decode -> PCM + 50Hz features"]
    ZC --> ADV["Cursor Update (z_cond, y_t) -> u_{t+1}"]
    MIMI --> VER["G-50Hz Audit (optional closed-loop gate)"]
    VER --> ADV
    ADV -->|"u_t == END + H_tail"| HALT["STOP (No out_eos parameter!)"]
```

1. **Exact architectural change:**
   - **Self-attention KV prefix shrinks:** `[bos_before_voice, v_emb, bos, y_0, ..., y_{t-1}]` (NO `t_emb` in self-attention!).
   - **Add 6 Gated Bottleneck Cross-Attention blocks** at layers `{3, 7, 11, 15, 19, 23}` (`d_model=1024`, bottleneck `d_ca=512`, `tanh(g_l)` zero-init gate per layer!).
   - **Add Monotonic Cursor Mask** `M(u_t)` biasing/masking cross-attention keys to `[max(0, u_t - w_-), min(L, u_t + w_+)]` (e.g., `w_- = 4` phones past context for coarticulation, `w_+ = 12` phones lookahead for anticipatory assimilation & prosody!) plus **one global pooled summary token** of the remaining phrase (for utterance-level intonation declination!).
   - **Add Acoustic-Causal Cursor Head** $A_\phi(z_{\text{cond}}, y_t, E_{\text{win}}) \to \Delta w_t \in \{0, 1, 2\}$ (word-anchored) OR **soft monotonic alignment step** (inspired by monotonic multihead attention / Transducer, parameterized as stay/advance over units!).
   - **Delete `out_eos`** entirely (`-1,025` params).
2. **Math formulation:**
   - At frame $t$, given cursor $u_t \in [0, W]$ (word-anchored, with exact phone span $[p_{\text{start}}(u_t), p_{\text{end}}(u_t))$):
     - Cross-attn layer $l$:
       $$h^{(l)'} = h^{(l)} + \tanh(g_l) \cdot W_O^{(l)} \text{SDPA}\!\left(W_Q^{(l)} \text{LN}(h^{(l)}),\; W_K^{(l)} E,\; W_V^{(l)} E;\; \text{mask}=M(u_t)\right).$$
     - Null CFG branch: **cross-attention gate forced to `0`** (exact equivalence to dropping `t_emb`, and also drop `v_emb` for full `keep_text=keep_voice=False`!). Notice **`z_null` can even share the voice/audio KV structure cleanly without right-pad alignment bugs!**
     - Exact finite termination: once $u_t = W$ (pointing to `e_END`), cross-attention sees `[last_word_phones, e_END]` only; enter `TAIL`, sample `<= H_tail` frames until `sil_run >= 2–3f` or `H_tail`, then **terminate**!
     - Optional closed-loop coupling: fuse `u_t` with `G-50Hz` DP posterior (exact same Kalman/veto rule as `(H)`!) so acoustic omission cannot hide behind cursor advance.
3. **Tensor shapes / state:**
   - `E`: `[B, L+1, 1024]` (precomputed once per utterance!).
   - Self-attn KV cache: `[R, width_v + T_max, ...]` (**strictly shorter** than Pocket's prefix by `L` positions — faster self-attn on long text!).
   - Per cross-attn layer: `K, V` cached once as `[1, L+1, 512]` (zero recomputation per frame!).
   - Per-frame `Q`: `[1, 1, 512]`, masked window width $\le w_- + w_+ + 2 \approx 18$ keys (constant $O(1)$ per frame even for 500-phone paragraphs!).
   - Cursor state: `u_t` (int), `pause_run` (int), `tail_run` (int).
4. **Training targets + label construction:**
   - **Word/phone alignments** from CTC-960h/MFA (`#394/#397` fail-long; unknown rows masked). Note: **soft monotonic window** `[p_start(w) - 4, p_end(w) + 12]` tolerates ±150 ms alignment jitter effortlessly!
   - **Cursor-jitter augmentation (mandatory!):** randomly shift teacher-forced `u_t` by `±1` word (`p=0.15`) and supervise `Δw_t` to recover toward ground-truth `w_t*`!
   - **Null-text & null-voice dropout:** `keep_text=False` zeroes `tanh(g_l)` cross-attention outputs and `rem_summary`; `keep_voice=False` drops `v_emb` from self-attn prefix.
   - **Bonus:** Supports **arbitrarily long texts** (paragraphs!) without hitting static-prefix context limits — just stream `E` through the moving window!
5. **Losses + gradient paths:**
   $$\mathcal{L} = \mathcal{L}_{\text{flow}} + \lambda_{\Delta} \text{CE}(\Delta w_t, \Delta w_t^*) + \lambda_{\text{align}} \mathcal{L}_{\text{guided\_attn}}(A_{\text{CA}}, w_t^*) + \lambda_{\text{tail}} \mathcal{L}_{\text{end\_sil}}(y_{\text{TAIL}}).$$
   - `guided_attn` softly encourages cross-attention weights to concentrate on the current word inside `M(u_t)` (preventing cross-attn collapse to `e_END` or averaging!).
   - **Zero `eos_loss`!**
   - `vel_weight` anchor during transition phase (comparing old static-prefix teacher vs new cross-attn student!).
6. **Causal inference pseudocode:**
```python
E = enc_with_end(ipa, lang)                          # [1, L+1, 1024]
KV_ca = [ca.cache_kv(E) for ca in cross_attn_layers] # computed ONCE!
kv_sa = init_sa_kv_voice_only(v_emb)                 # NO text in SA cache!
u, pause_run, tail_run = 0, 0, 0
for t in range(T_max):
    rem = rem_summary(E, u)                          # [1, 1024], row 0 only
    mask = window_mask(u, w_past=4, w_ahead=12)      # sees [past, cur, ahead] + e_END iff near end
    z_cond, z_null = backbone_step_ca(inp, kv_sa, KV_ca, mask, rem_row0=rem)
    y_t = flow_decode(z_null + cfg*(z_cond - z_null), noise_t, n_steps)
    pcm_t = mimi_stream_decode_1frame(y_t, mstate)
    emit(pcm_t)
    if u < W:
        delta, mode = adv_head(z_cond, y_t, word_emb(E, u), word_emb(E, u+1))
        # Optional G-50Hz veto: block delta if G says current word still unpronounced
        if verifier and verifier.blocks_advance(pcm_t, u): delta = 0
        u = min(W, u + delta)
        pause_run = pause_run + 1 if (delta == 0 and mode == PAUSE) else 0
        if pause_run > B_pause: return finish("FAILED_STALLED_OR_PAUSE", t)
    else:
        tail_run += 1
        if sil_ok(pcm_t) or tail_run >= H_tail:
            return finish("COMPLETE_VERIFIED" if verifier_ok else "COMPLETE_PLAN_UNVERIFIED", t)
    inp = flow_lm.input_linear(y_t.expand(R, 1, -1))
return finish("FAILED_BOUNDED", T_max - 1)
```
7. **CFG + KV-cache interaction:** **Architecturally cleanest of all 9!**
   - `cond` row reads `KV_ca` (masked by `M(u_t)`) and `rem`; `null` row sets cross-attention gate = `0` and `rem = 0`.
   - **No NaN left-pads on text keys** (`KV_ca` is packed cleanly for row 0!).
   - **Wait: subtle alignment trap!** Self-attention KV positions shift if you drop `t_emb` (old checkpoint learned `voice` followed by `t_emb` followed by `bos`!). Therefore migration MUST use a **distillation warm-start phase** (below), NOT naive prefix deletion!
   - **Voice-independent `z_null`:** `keep_voice=False` stays clean; **duplex bonus:** you can *append new spoken words* to `E` mid-utterance without rebuilding the KV cache (`KV_ca` just appends new `K,V` columns — native streaming TTS from LLM tokens!).
8. **Streaming / batching:** **Best-in-class streaming!** `80 ms` frame latency, **$O(1)$ per-frame text attention** regardless of utterance length, supports **live text-append** (LLM streaming!) and **instant barge-in truncation** (`future duplex turn-taking`!). Batching: pad `E` to `L_max` + boolean `mask[b]` (pure tensor ops!).
9. **Complexity + added params:**
   - 6 bottleneck cross-attn blocks (`d_model=1024, d_ca=512`: per block `Q,K,V,O` = `4 * 1024 * 512 = 2,097,152` × 6 = `12,582,912`) + `LN` + `6` scalars `g_l` ≈ **`12.6M` params** (full `d_ca=1024`: `~25.2M`).
   - Advance head + `rem_summary` proj: **`~0.9M` params**.
   - Optional `G-50Hz` closed-loop verifier: **`~1.3M` params**.
   - Removed: `out_eos` (`-1,025` params).
   - **Total: `~13.5M – 14.8M` params** (roughly `+10–15%` if Pocket transformer is ~100–120M class `[UNVERIFIED exact total param count]`).
10. **Migration path (explicitly non-trivial — be honest!):**
    - **Phase 1 (Zero-risk bridge):** Attach the 6 zero-init cross-attn blocks while **keeping `t_emb` in the static SA prefix** (hybrid transition!). Step-0 output is bit-exact parent! Train with `t_emb` stochastic dropout (`0% -> 100%` curriculum, `distill` velocity match against frozen Pocket teacher, `[HYPOTHESIS: ~10k–30k steps on full multilingual G1 pool]` — **NOT** a 500-step fork!).
    - **Phase 2:** Once `t_emb_drop = 100%` matches or beats parent PER/UTMOS/voice-cloning, remove `t_emb` from SA prefix and `out_eos` cleanly!
    - **Important:** Do **NOT** attempt this from a single-language 500-step fork or inside ramped EMA reset (`EMA_KERNELS.md`: use constant `0.999` or full training schedule!).
11. **Acquisition compatibility:** **Architectural dream once migrated!**
    - `UPBEncoder` (`hybrid_v3`) feeds `E` unchanged → **full compositional phonetics preserved**!
    - **New-language 500-step acquisition** touches `hybrid_v3` / `lang_film` / optionally LoRA or backbone — **cannot create 20 s silences or frame caps** because `out_eos` no longer exists, `e_END` terminates inside `H_tail`, and `G-50Hz` audits every word!
    - Cross-attention separates *language/phonetics* (`E` + `CA`) from *universal acoustics/voice* (`SA` + `flow_net`), making future multilingual reuse and low-resource acquisition structurally cleaner `[HYPOTHESIS]`.
12. **Failure modes / counterexamples:**
    - **Cross-attention skip/repeat during Phase 1/2:** without `guided_attn` + `M(u_t)` hard monotonicity, CA could jump past hard words or loop on vowels. (Prevented by hard window `M(u_t)` + monotonic `u_t`!)
    - **Loss of global sentence prosody** if `w_+ = 12` is too narrow for long-range question intonation / phrase declination → mitigated by **always including** the pooled remaining-sentence summary `rem_summary` + punctuation/boundary lane in `E`!
    - **Migration cost & regression risk:** largest compute/engineering bet (`10k–30k` steps + full capability/retention/composition re-qualification!). If the pretrained Pocket backbone secretly relies on SA-prefix `t_emb` for voice-text alignment, Phase 1 `t_emb_drop=100%` may lose acoustic quality compared to `(H)` or `(D)`!
    - **Sub-frame word skips** if `adv_head` advances on `z_cond` without `G-50Hz` veto (same phantom-advance risk as `(D)`!).
    - **Code-switching / unknown-IPA token stalling** `adv_head` at `Δw=0` → bounded by `B_pause` (`FAILED_STALLED_OR_PAUSE`).
13. **Mac-CPU-testable prototype:** Tiny `2-layer, d=64` synthetic `QueueCrossAttnTransformer` testbench (no pretrained weights!): verify (a) `g_l = 0` bit-exact parity with SA-only mode, (b) `null` row invariance when `E` is completely mutated (`maxabs == 0.0`!), (c) `M(u_t)` prevents attending beyond `u_t + w_+` and forces `e_END` visibility only near `W`, (d) live text-append (`E` grown mid-stream) leaves past SA KV entries untouched and strictly finite, (e) termination invariant (`u == W` → `<= H_tail` steps, zero `out_eos`!).
14. **Smallest decisive GPU experiment:** **Do NOT launch full Phase 1 blindly!** Run a **cheap de-risking gate first**: test **`(I-mini)`** — attach **2** cross-attn layers (e.g. L11, L23, `d_ca=256`, `~2M` params) to a copy of the UPB base with `t_emb_drop = 0.5 -> 1.0` curriculum on **a 2-language subset** (e.g. `en + it` or `it + yo`, ~`2,000–3,000` steps matched against plain Pocket continuation, `[HYPOTHESIS: ~4–8 GPU-h]`). Test: (1) does `t_emb_drop=1.0` match plain Pocket flow loss + PER + voice-cloning cosine? (2) Does removing `out_eos` eliminate `trail>2s` (`<= 0.5%`) and `caps` (`0`) across `yo` and `it`? (3) Does moving `u_t` causally shift synthesized word identity (causal intervention proof!)?
15. **Falsification + release criteria:** Kill `(I)` migration if at `t_emb_drop = 1.0` on the 2-language pilot: PER/CER degrades `> +1.0 pp`, OR voice-cloning speaker sim drops `> 0.02`, OR `flow_loss` degrades `> 3%`, OR causal cursor intervention fails (changing `u_t` doesn't reliably steer emitted word!). Full-scale release requires full multilingual retention + composition (Track C!) re-qualification, `trail>2s <= 0.5%`, `p95 < 0.8 s`, `cuts <= 0.5%`, and `0` `out_eos` dependencies anywhere in serving.

---

## 4. Guaranteed-by-Code vs Empirical Capability Matrix

> **Hard boundary:** No code structure can *prove* an arbitrary continuous flow network pronounced `/ř/` accurately. What code **can** guarantee is boundedness, state reachability, flush hygiene, non-fake-success labeling, and loop termination.

| Guarantee / Capability | A (0-train) | B (Plan) | C (Event Head) | D2 (Cursor) | E (Joint FB) | F1 (Block-AR) | F2 (Span Flow) | G-50Hz (Verifier) | **H (Vel+G)** | **I (Queue-CA+G)** |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **Bounded total generation (`t <= T_max`)** | CODE | CODE | CODE | CODE | CODE | CODE | CODE | CODE | CODE | CODE |
| **No unlimited EOS wait** | CODE | CODE | CODE | CODE | CODE | CODE (no EOS) | CODE (no EOS) | CODE | CODE (no EOS) | CODE (no EOS) |
| **Bounded post-completion trail (successes)** | CODE* | CODE* | CODE* | CODE | CODE* | CODE (`H_tail`) | CODE (exact) | CODE | CODE (`<=0.4s`) | CODE (`<=0.4s`) |
| **No silent acceptance of incomplete content** | NO† | NO | NO | NO | NO | NO | NO | **PARTIAL**‡ | **PARTIAL**‡ | **PARTIAL**‡ |
| **Bounded recovery budget** | CODE | CODE | CODE | CODE | CODE | CODE | CODE | CODE | CODE | CODE |
| **Streaming flush correctness** | CODE | CODE | CODE | CODE | CODE | CODE | CODE (block) | CODE | CODE | CODE |
| **Explicit fail-closed termination reason** | CODE | CODE | CODE | CODE | CODE | CODE | CODE | CODE | CODE | CODE |
| **Immune to CFG `z_null` stop poisoning** | PARTIAL (C2) | CODE (B0) | CODE | CODE | CODE | CODE | CODE | CODE | CODE | CODE |
| **Immune to 500-step ramped-EMA stop drift** | NO (probe) | PARTIAL (B0) | PARTIAL | PARTIAL | NO | **YES** (loop) | **YES** (loop) | **YES** (frozen) | **YES** (G frozen) | **YES** (EOS-free+G) |
| **Catches omission / repetition / babble** | **EMP (weak)** | NO | NO | NO (w/o G) | NO (w/o G) | NO (w/o G) | NO (w/o G) | **EMP (strong)** | **EMP (strong)** | **EMP (strong)** |
| **Linguistic completeness (real pronunciation)** | EMP | EMP | EMP | EMP | EMP | EMP | EMP | EMP (coarse–med) | EMP (coarse–med) | EMP (coarse–med) |
| **Natural pauses & expressive timing** | EMP (RMS wall) | WEAK (rigid) | WEAK (pre-com) | EMP (good) | EMP (good) | MOD (elastic) | WEAK–MOD | EMP (preserves!) | **EMP (preserves!)** | **EMP (high)** |
| **Voice cloning preserved unmodified** | YES | YES (B0) | YES (Stg 1) | YES (Stg 1) | YES (Stg 1) | EMP (retrain) | EMP (rewrite) | **YES** | **YES (H-v0)** | EMP (retrain) |
| **Compositional phonetics (`hybrid_v3`)** | YES | YES | YES | YES | YES | YES | YES | YES (needs f/u) | YES | **YES (native)** |
| **Duplex / barge-in / live LLM-text append** | Low | Low | Mod | Mod | Low | Mod | Low (blk lag) | High (barge/mon) | High | **Highest** |

*Notes:* `*` Bounded *once* the head declares complete — head itself can stay false until `T_max`! `†` Can falsely emit `COMPLETE_PROGRESS_RMS` if progress lies. `‡` **PARTIAL** = guaranteed by code **never** to emit `COMPLETE_VERIFIED` unless verifier threshold passes, *but* verifier accuracy itself is **EMPIRICAL** (false accepts possible for subtle phoneme substitutions below `V_χ`'s discrimination floor).

---

## 5. Multi-Axis Ranking (Unbiased — C3/M1 Not Favored)

Scale: `5` = best, `1` = worst (relative to UPB's actual measured constraints: 12.5 Hz Mimi, CFG=2, 500-step ramped-EMA forks, compositional IPA, streaming, voice cloning, commercial-clean licenses).

| Rank | Candidate | Reliability (tail+cut+verify) | Plausibility (near-term) | Low Complexity | Serving Cost (low=5) | Low Migration Cost | Acquisition Robustness | Streaming / Duplex Fit | **Core Tradeoff** |
|:---:|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|---|
| **1** | **H (Content-Velocity ODE + G-50Hz)** *(EOS-free wrapper)* | **5** | **4.5** | **3.5** | **4.5** | **5** | **5** | **4.5** | **Best overall near/mid-term.** Breaks RMS Pareto wall *and* detects omission/repeat/babble *and* removes EOS authority — **0 backbone retrain**! Needs `G-50Hz` training + calibration. |
| **2** | **G-50Hz (Standalone Known-Text Verifier)** | **4.5** | **5** | **4** | **4.5** | **5** | **5** | **4** | Simpler than H (Occam baseline for H!). Immediately useful across ALL models including F1/I. Slightly less predictive tail-timing lead than H if CTC lags final consonant. |
| **3** | **I (Consume-and-Emit Remaining-IPA-Queue + Monotonic CA + G)** | **5** | **3** | **2** | **4.5** | **1.5** | **5** | **5** | **Best long-term universal EOS-free architecture.** Fixes the *generation* root cause, not just stopping; native streaming text-append & duplex. High retrain/migration cost — de-risk via `(I-mini)` first! |
| **4** | **D2 (Word-Anchored Monotonic Cursor + G/fb)** | **4** | **3.5** | **3** | **4.5** | **3** | **4** | **4.5** | Solves 80 ms phone-rate wall; adds real cursor semantics on Pocket. Without G, vulnerable to phantom-clock advance; overlaps strongly with I's Phase-1 precursor. |
| **5** | **F1 (EOS-Free Block-AR Pocket)** | **3.5** | **3.5** | **3** | **4.5** | **2.5** | **4.5** | **3.5** | Finite *by loop bound* (zero EOS, immune to 20 s silences forever). Weak on acoustic completeness & expressive pause freedom; pacing artifacts if planner errs `>20%`. |
| **6** | **A (0-Train Governance w/ C2 `z_cond` progress)** | **2.5** | **5** | **5** | **5** | **5** | **2.5** | **3.5** | Cheapest to test *this week* (hours!). RMS-only already failed torture v1; C2-progress-gated is UNTESTED live and still blind to omissions/babble. Strictly interim fail-safe, never permanent. |
| **7** | **E (Joint Acoustic+Temporal Head + FB)** | **3** | **3** | **3** | **4.5** | **3.5** | **3** | **3.5** | Natural upgrade over C2 (adds `d_rem, pause, σ`), but lacks unit identity, risks feedback runaway, and faces OOD `σ` overconfidence + Wave 5 Q4 position confound. |
| **8** | **C (Clean-Room Event Grammar Head)** | **3** | **2.5** | **2.5** | **4** | **3** | **3.5** | **3.5** | Strong grammar invariants (`GAP!=TRAIL`, unrepresentable early `COMPLETE`), **weak execution**: pre-committed `DUR` before audio exists is blind to acoustic drift, + NeuTTS License v1.1 blocks reusing anything directly. |
| **9** | **B (Explicit Temporal Plan / Budget)** | **2** | **4.5** | **4.5** | **5** | **4.5** | **3.5** | **3** | Allocated duration ≠ realized pronunciation. Good as a **generous `T_hi` ceiling** and inside F1, fails standalone against pauses & tempo shift. |
| **10** | **F2 (Parallel Non-AR Span Flow Rewrite)** | **3.5** | **2** | **1.5** | **2.5** (CPU) | **1** | **4.5** | **2** | Exact length by construction, **bad fit for UPB**: throws away pretrained Pocket AR checkpoint, hurts CPU latency & duplex barge-in, still lacks omission verification without G. |

> [!TIP]
> **Two Designated Champions**
> - **MINIMAL-CHANGE CHAMPION (zero backbone retrain):** **Candidate (H-v0)** (or **`G-50Hz` alone** if `D_\eta` velocity fusion adds no measured gain over `G-50Hz`!). Note: pure zero-training **(A)** with C2 `z_cond` progress is worth one cheap live check *only* as an interim fail-safe — **it cannot be the permanent answer** because it cannot verify linguistic content.
> - **AMBITIOUS EOS-FREE CHAMPION (structural fix to generation itself):** **Candidate (I)** (*Consume-and-Emit Remaining-IPA-Queue Backbone with Monotonic Cross-Attention + deleted `out_eos` + `G-50Hz` audit*). Its migration should be gated strictly behind `(I-mini)` — and **notice `(H-v0)` / `(G-50Hz)` is NOT throwaway work**: `G-50Hz` becomes the permanent independent verification layer inside `(I)`!

---

## 6. Recommended Staged Decision Tree (NO GO Granted)

```mermaid
flowchart TD
    S0["Stage 0 (Mac CPU, 0 GPU-h): Pure prototypes + fuzz tests<br/>1) KnownTextCTCDP (G) + Kalman Vel Filter (H)<br/>2) QueueCrossAttn parity/mask/append test (I)<br/>3) BlockScheduler + EventFSM invariants"]
    S0 --> S1["Stage 1 (Cheapest GPU check, ~0.5-1h):<br/>Live A (C2 z_cond progress + short hangover vs ClockTracker)<br/>on torture v1 (616 gens) — interim safety only"]
    S0 --> S2["Stage 2 (Minimal-change permanent track, ~1-2h):<br/>Train G-50Hz log-mel CTC verifier (real+Mimi, licence-clean)<br/>+ ablation vs G-12.5Hz + D_eta velocity head (H-v0)"]
    S2 -->|"PASS: trail>2s<=0.5%, p95<0.8s,<br/>cuts<=0.5%, clean FA<=3%"| R1["Promote H-v0 (or G-50Hz) as serving<br/>EOS-free termination & audit layer<br/>(zero backbone change!)"]
    S2 -->|"FAIL (1.3M too weak on yo/stops)"| S2B["Diagnose: G-50Hz scale (3-5M) /<br/>offline teacher KD (license audit!) /<br/>Mimi-tap vs log-mel"]
    R1 --> S3["Stage 3 (De-risk ambitious EOS-free, ~4-8h):<br/>(I-mini) 2-layer CA, t_emb_drop 0.5->1.0,<br/>2 langs (e.g. it+yo), matched vs Pocket baseline"]
    S3 -->|"PASS: PER/sim/flow parity +<br/>cursor intervention works"| S4["Design full (I) migration<br/>(separate owner GO + budget!)"]
    S3 -->|"FAIL: backbone needs static t_emb"| ALT["Pivot: F1 Block-AR Pocket (oracle vs pred T_m)<br/>OR D2 hybrid (static prefix + cursor fb) + G-50Hz"]
```

*(Note: Stage 1 and Stage 2 are **independent** and can run sequentially or on separate DGX workers under normal queue/budget rules; Stage 2's `G-50Hz` is the highest-value-per-GPU-hour investment in the entire design space because it serves every future architecture and stays invariant across 500-step acquisition forks!)*

---

## 7. Measured Facts vs Hypotheses / Unverified Items

### `[MEASURED]` (Grounded in bundle + read-only checkout)
- Native EOS fails on torture v1 (`trail>2s 9.9%`, `p95 5.86 s`, `p99 21.91 s`, `max 24.88 s`, `yo 48.3%`); parent CTRL94 `trail>2s 12.77%`.
- RMS-activity controller hits Pareto wall on torture v1 (`n=616`): `trail>2s 0/616`, `p95 1.04 s` FAIL, adjudicated content cuts `11/616 = 1.79%` FAIL (`it10446` pause, `it12428`/`pt10250` final words; `yo__2150` babble risk).
- C2 shootout: TF progress/ending heads did not move raw stopping (`trail>2s -1.06pp CI [-4.26, +1.60]`), **but** free-running progress head on `z_cond` achieved **MAE `0.039` vs clock `0.144`** (`CI95 [-0.115, -0.085]`, 83/94 items).
- Upstream `#347`: threshold/EMA/LR-cooldown/extra stop loss failed; Dora + CTC re-alignment fixed end-repeats. Upstream adopted only `#319` (min-6), `#334` (`end_on_pause`), `#369` (config), `#353/#394/#397` (data/fail-long).
- NeuTTS Open License v1.1 extends restrictions to Outputs and Derivative Works — blocks code/weights reuse.
- UPB ramped EMA fresh fork at `N=500` retains parent weight `1.669e-18` (ESS `106.2`, mean age `50.1` steps).
- Open-vocab 12.5 Hz Mimi latent CTC PER `0.51` (del-share `0.65`), RNN-T PER `0.50` (del `0.42`) `[UPB_TRANSFER.md Wave 18]`.
- CTC-960h forced aligner error `0.030 s` vs RNN-T `0.061 s`; XLSR/Nemotron cross-aligner disagreement `0.34 s` median `[Wave 6]`.
- Position-only AUC reaches `0.98–1.00` on read-speech final-vs-internal boundaries; dialogue endpoint ceiling `~0.68` `[Wave 5 Q4 / Wave 6]`.
- Conditioning norm explosion hazard: trained FiLM norm `7.16 -> 5/8 caps`, clipped `0.5 -> 0/8` `[Wave 3]`.
- Model basics: `24` layers, `d_model=1024`, `ldim=32`, `12.5 Hz` (`80 ms/frame`), `24 kHz` (`1920 samples/frame`), `R=2` CFG batch with NaN-pre-filled KV cache, `d_enc=256`.

### `[HYPOTHESIS]` & `[UNVERIFIED]` (Must verify before relying on them)
- **`G-50Hz` known-text CTC accuracy at `1.3M` params** on UPB's multilingual inventory (especially `yo` tones, `cs` `ř`, unseen phones, quiet final fricatives, and `100–300 ms` cuts) — **primary open hypothesis**.
- **Factorized schema-v3 feature scorer vs atomic universal-IPA CTC** inside `G-50Hz` (note Wave 33 T32-1 was negative for articulatory-aux BCE on Pocket EN frame head; do not assume factorized helps!).
- **Whether `D_\eta` velocity Kalman fusion (`H-v0`) outperforms `G-50Hz` alone** on trail latency or omission precision.
- **Whether live C2-progress-gated `(A)` beats RMS-v1 and `ClockTracker`** on torture v1 (never executed live; `yo__2150` babble behavior of `ending_head` unknown).
- **Exact `num_heads`, `d_ff`, `flow_net` depth/width, total param count, and `mimi.decoder` intermediate tap shapes/rates** on active DGX UPB checkpoints (not inspected in this Mac read-only pass).
- **Whether `t_emb_drop = 1.0` in `(I-mini)` preserves voice-cloning similarity and flow quality** without relying on static SA-prefix `t_emb`.
- **Whether any reward/teacher ASR weights** (Whisper, XLSR, wav2vec2) are commercially license-clean for offline `G-50Hz` distillation (not audited here).
- **Dialogue-grade speech generalization:** all current UPB torture/C2 panels are read-speech dominated; `UPB_TRANSFER.md` warns read finality does not transfer to dialogue turn-taking!
- **All GPU-hour estimates** (`0.5–1h`, `1–2h`, `4–8h`) are rough order-of-magnitude planning estimates, not worker-benchmarked measurements.
- **Fork attention-head existence** on UPB multilingual checkpoints (especially `yo`) remains unverified.

---

## 8. Final Ranked Verdict (No GO Granted)

1. **Stop trying to fix `out_eos(z_guided)` via teacher-forced losses or threshold tweaks.** Six weeks of UPB evidence plus upstream `#347` and the CFG `z_null` extrapolation mechanics point to the same conclusion: `out_eos` is the wrong abstraction in the wrong branch.
2. **Stop trying to tune RMS hangovers.** The torture v1 Pareto wall (`p95 1.04 s`, `1.79%` cuts) is an information-theoretic limit of audio energy, not a tuning problem.
3. **Top architectural verdict — Minimal-Change Path: `(H-v0)` Content-Velocity ODE + `G-50Hz` Known-Text Verifier** (with `(G-50Hz)` alone as its strict Occam ablation, and `(A)` C2-progress-gated *only* as a cheap 1-hour interim experiment if immediate boundedness is needed before `(G-50Hz)` trains). This removes EOS stop authority, eliminates CFG `z_null` contamination, breaks the RMS Pareto wall (`0.16–0.40 s` post-verified trail!), detects omission/repetition/babble, requires **zero backbone retraining**, preserves voice cloning and compositional phonetics, and is **structurally immune to 500-step ramped-EMA acquisition drift**.
4. **Top architectural verdict — Ambitious EOS-Free Path: `(I)` Consume-and-Emit Remaining-IPA-Queue Backbone with Monotonic Cross-Attention** (deleting `out_eos` entirely, retaining `G-50Hz` as the independent audio auditor). Gate it strictly behind the cheap 2-language `(I-mini)` de-risking test before committing to full multilingual migration; if `(I-mini)` fails `t_emb_drop=1.0`, pivot to **`(F1)` EOS-free Block-AR Pocket** (if deterministic pacing beats continuous flow) or **`(D2)` hybrid cursor + static prefix** — both paired with `G-50Hz`.
5. **Authorization status:** **NO GO granted** for any training job, serving change, checkpoint migration, or external teacher download. First executable step — if approved by the owner — is **Stage 0** (Mac-only pure CPU prototypes + fuzz/mutation tests for `KnownTextCTCDP`, monotone Kalman filter, and `QueueCrossAttn` invariants, 0 GPU-h).
