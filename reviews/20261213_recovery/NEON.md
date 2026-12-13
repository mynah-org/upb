### 1. Scientific status of a resumed run

**Admissibility:** Conditionally **yes** for primary quality readouts, **only if** the interruption is demonstrably *exogenous* to model behavior and the resume restores the exact optimization and data state. A resumed run must never be treated as silently interchangeable with an uninterrupted run.

**Required recorded conditions for admissibility:**
1. **Exogenous cause:** The interruption must be an external/infrastructure event (host reboot, power loss, external SIGKILL) — never a training failure (NaN/Inf, divergence, gate miss, or manual abort after inspecting interim metrics).
2. **Exact contract & environment invariants:** Before stepping, verify all patch-spec digests (manifests, tokenizer, effective pools, trainer source hashes) **plus** the execution stack fingerprint (worker ID/GPU model, kernel/driver, CUDA, cuDNN, PyTorch version). A reboot can coincide with an unattended driver/kernel update or re-dispatch onto worker 2, silently changing numerical kernels mid-run.
3. **Complete state restoration:** Every item in Section 3 **plus** any GPU-side/loop state not currently listed: AMP `GradScaler` state (if used), dataloader worker RNGs/prefetch cursors, and EMA update-cadence phase (must derive strictly from `step`, not an in-memory step counter).
4. **Hard resume cap & mechanical dispatch:** Cap resumes per run (e.g., $\le 2$) and enforce a blind, automatic policy ("always resume exogenous crash" vs. "always restart") so no human decides after seeing the pre-crash loss curve.

**Analyses where a resumed run is NOT equivalent:**
- **Wall-clock / throughput / systems benchmarks:** Invalid due to redone steps, restart overhead, cold caches, and I/O stalls. Must be excluded.
- **Tightly paired within-seed comparisons:** On GPU, resuming forks onto a new nondeterministic trajectory (same ~2% encoder drift as a same-seed rerun). While unbiased in expectation if crashes are exogenous, a resumed arm paired with an uninterrupted control can increase paired-difference variance and reduce power.
- **Step-wise learning curves & rolling statistics:** Any uncheckpointed smoothing buffer (moving-average loss, windowed grad-norm/clip telemetry) resets at `rec_<step>`, and GPU nondeterminism creates a subtle trajectory branch right after the resume step.
- **Raw-vs-EMA comparisons:** Equivalent *only if* EMA weights, EMA step count, and update phase are restored identically (otherwise raw-to-EMA lag shifts silently).
- **Exposure counts & replay passes:** Equivalent for *effective updates applied to the final model* only if every pool's permutation, cursor, and completed-pass counter are exact and no prefetched batches are dropped/duplicated; **not** equivalent if counting total cluster compute/forward passes (which include redone steps).

**How pre-registrations should state it:** Add a standard **Resumed-Run Admissibility Clause** specifying: (a) admissible to quality readouts iff exogenous cause, verified invariants + hardware/software fingerprint, and $\le 2$ resumes; (b) excluded from timing/throughput tables; (c) mandatory sensitivity check (report the primary paired test both with and without resumed pairs) whenever any arm in a block resumes; (d) blocks requiring strict trajectory coupling opt out explicitly (`allow_resume: false`).

---

### 2. Wall-time cadence (Option C) vs. fixed step interval

**Scientifically, a fixed step interval is strictly preferable to Option C (every 5 minutes of wall time).**

- **Why wall-time cadence is worse:** Wall-clock triggers depend on thermal throttling, OS scheduling, host I/O, and arm step time. Two runs of the same seed save at different steps, breaking schedule determinism even on CPU and making crash-reproduction tests depend on wall-clock timing rather than step counts.
- **How cadence itself perturbs training — and asymmetrically across arms:**
  1. **Unified-memory and allocator pressure:** Copying 5.02 GB from GPU to host on a unified-memory worker allocates a 5 GB transient buffer inside the same memory pool and forces device synchronization. That can alter caching-allocator fragmentation and, if `cudnn.benchmark` is enabled, change kernel autotuning choices.
  2. **Detached hash contention:** Running a detached SHA-256 over 5 GB concurrently with training contends for CPU cores (dataloader workers), unified memory bandwidth, and OS page cache during the 2.6 s window right after each save — perturbing prefetch timing and GPU thermal/power state.
  3. **Arm-dependent frequency:** Under Option C, a slower arm inside a paired block (e.g., extra contrast branch or longer audio sequences) hits the 300 s timer *more frequently per 1,000 steps* than its faster control arm, exposing the two arms to different rates of memory/I/O pauses and allocator pressure.

If rolling recovery is ever implemented, use a **fixed step interval configured per block** (e.g., 500 steps for ~0.6 s/step Kabyle blocks; 250 steps for ~1.2 s/step French blocks) so every arm in a paired comparison saves at identical steps.

---

### 3. Rejected variants (D: no optimizer moments; E: 16-bit tensors)

**Rejecting both D and E is scientifically right.**

- **Option D (dropping optimizer moments) — must stay rejected:** Resetting Adam/AdamW first and second moments mid-run destroys preconditioning and momentum history. Keeping `step = t` with $v_t = 0$ causes an immediate effective step-size shock; resetting `step = 0` introduces an unscheduled cold-start transient. In a 2,000–4,000 step run, that is a different optimization recipe and invalidates paired comparisons.
- **Option E (16-bit tensors) — right to reject:** Quantizing FP32 master weights and especially Adam second moments $v_t$ (which routinely sit around $10^{-12}$–$10^{-6}$) to fp16/bf16 causes underflow, precision loss below the parameter-update ULP, and systematic resume drift. Worse, Section 2 shows it saves only 1.26 GB (5.02 → 3.76 GB) and 0.8 s of write time — a negligible gain on 833–925 GB free disks in exchange for losing bit-exact CPU recovery and risking subtle bias. If checkpoint size ever becomes a real bottleneck later, only *lossless* reduction (eliminating true duplication or fast lossless compression like `zstd`) is scientifically defensible.

---

### 4. Acceptance test

**"Bit-equal on CPU, same gates as a same-seed rerun on GPU" is insufficient on the GPU side.**

- **CPU bit-equality** is necessary and catches most state-restoration bugs, **but it is blind to GPU-only bugs**: CUDA RNG restoration, GPU-resident flow-noise RNG, AMP `GradScaler`, async device-to-host copy races before `fsync`, and unified-memory contention.
- **"Same gates as a same-seed rerun"** has very low statistical power: a real bug (e.g., dropped CUDA RNG or a 1-step EMA offset) can easily still pass coarse final gates while shifting metrics enough to bias paired tests.

**Required quantitative GPU acceptance test:**
1. **Deterministic single-step GPU check:** On GPU with deterministic algorithms enabled (or by inspecting state at `rec_<step>`), verify bitwise equality of every restored tensor (`model`, `encoder`, `ema`, `opt_moments`, `cuda_rng_state`, `grad_scaler`) before step $t+1$, 100% identical batch IDs at step $t+1$, exact LR and EMA step, and single-step loss relative error $< 10^{-4}$ versus the pre-truncation run.
2. **Multi-seed distributional equivalence against the same-seed rerun baseline:** Run **$N \ge 6$ seeds** (minimum 5) on the same worker/stack to a realistic horizon (e.g., 1,000–2,000 steps), producing three runs per seed: uninterrupted $U_{s,1}$, uninterrupted rerun $U_{s,2}$, and `kill -9` + resumed $R_s$ (varying kill timing across warmup, mid-run, late-run, and mid-write).
   - **Distances:** Relative $L_2$ parameter distance $\|\theta_A - \theta_B\|_2 / \|\theta_A\|_2$ separately for `model`, `encoder`, `ema`, and optimizer moments; final/val loss difference; primary evaluation gate metrics.
   - **Thresholds:**
     - **No directional bias:** Mean signed difference $\overline{M(R) - M(U_1)}$ on val loss and primary metrics has 95% CI spanning 0 and $|\text{mean}| \le 0.5 \times \text{SD}(M(U_2) - M(U_1))$.
     - **Matched dispersion:** Across components and metrics, $\text{median}_s\, d(U_{s,1}, R_s) \le 1.25 \times \text{median}_s\, d(U_{s,1}, U_{s,2})$ and $\max_s\, d(U_{s,1}, R_s) \le 1.5 \times \max_s\, d(U_{s,1}, U_{s,2})$.
3. **No-op invariance:** Recovery enabled (no crash) vs. disabled must be bitwise identical on CPU and within the same-seed rerun envelope on GPU.

---

### 5. Missing failure modes that could silently bias results

1. **Resuming FAILED or unlucky runs (survivorship / p-hacking bias):** Section 5 states *"A FAILED or interrupted run keeps its recovery points."* This is a direct governance hazard. Because GPU resume branches onto a new nondeterministic trajectory (~2% encoder drift), resuming a run that failed a gate or diverged acts as undisclosed random search over GPU noise. Similarly, letting a human decide after a crash whether to resume (if the pre-crash curve looked good) or restart from step 0 (if it looked bad) introduces severe selection bias. **Fix:** Delete (or read-only quarantine, launcher-blocked) `recovery/` on any `FAILED` exit; allow resume *only* for exogenous interruptions via an automatic, metric-blind rule; never resume past an already-evaluated gate.
2. **Crash-inducing feedback loop on unified memory:** The Dec 13 reboot is still **unexplained** (Section 7 just added a 1-minute memory sampler to diagnose future crashes). Allocating an extra 5 GB copy buffer every 5 minutes on unified memory could *trigger* OOM/watchdog reboots preferentially on heavier arms, creating arm-correlated interruptions.
3. **Hardware / driver / worker drift across resume:** Section 5 does not pin or verify worker identity, GPU driver, CUDA, or PyTorch version across the interruption. A reboot-triggered upgrade or re-dispatch to worker 2 would silently mix environments mid-run.
4. **Detached hash helper hazards:** If the detached helper crashes, hangs, or takes longer than the cadence, "pending" 5 GB files can bypass retention and fill disk (violating the 2-checkpoint cap) unless retention explicitly sweeps stale unindexed files.
5. **Log-truncation side effects:** Keeping truncated log tails *"beside"* active logs risks double-counting or corrupting downstream parsers/glob scripts unless tails are moved to a segregated subdirectory with a distinct extension (e.g., `recovery_orphans/*.truncated`).
6. **Deterministic crash loops:** Falling back to the predecessor recovery point will loop forever if a specific step deterministically triggers OOM or a bad batch, unless resume attempts are capped and deduplicated by crash step.

---

### 6. Priority and recommendation

With 20–80 minute runs and one unexplained reboot in several weeks, the economics and scientific risk-reward are strongly negative right now. The Dec 13 incident lost **10 minutes** of training (the 26 minutes of GPU idle would still occur with recovery checkpoints). Paying 1.4–2.2% overhead on every healthy run burns **70–110 minutes of GPU time per 100 runs** — an order of magnitude more than the compute lost to rare restarts — *before* counting the engineering cost of detached hashing, a new trainer revision + stage gate review, multi-seed GPU validation, unified-memory pressure from 5 GB copies before the reboot cause is even diagnosed, and added audit/statistical complexity in pre-registered readouts. For 20–80 minute runs, **"restart from step 0" after rare crashes** (keeping every analyzed run cleanly uninterrupted) — plus landing the `TRAINER_PATCH_SPEC.md` resume invariants and diagnosing the Dec 13 reboot via the new memory sampler — is faster, cleaner, and scientifically stronger. (If an 80-minute French arm ever needs partial insurance without a new subsystem, simply adding one extra `--save-every` scientific checkpoint at midpoint costs 0.14% wall time and zero new code paths.)

---

### Verdict: **DEFER**

**Why:** At 20–80 minutes per run and ~1 reboot per several weeks, rolling recovery checkpoints have negative net GPU-time ROI (continuous 1.4–2.2% tax exceeds saved crash minutes), introduce real scientific/governance risks (selection bias, asymmetric I/O/unified-memory perturbation, environment drift across reboots), and add 5 GB unified-memory spikes while the Dec 13 reboot remains undiagnosed.

**Do now instead:**
1. Diagnose the Dec 13 reboot root cause using the new memory sampler and host logs.
2. Land the resume invariants and checkpoint-chain checks from `TRAINER_PATCH_SPEC.md` (needed regardless of rolling recovery), plus the step-1 timing instrumentation on existing scientific saves.
3. Keep runs uninterrupted-or-restarted-from-step-0 for 20–80 minute blocks.

**Revisit only when** single runs exceed ~3–4 hours or hardware preemption/reboot rates rise sharply — and when revisited, **require these changes** to the proposal:
1. Replace wall-time cadence (Option C) with a **fixed step interval** per block (and drop the detached hash helper if step intervals are ≥ 10–15 min, keeping overhead < 1% without CPU/page-cache contention).
2. Add **strict anti-selection-bias rules**: hard-block resume on any `FAILED` run (delete/quarantine `recovery/`), enforce automatic metric-blind dispatch, cap resumes at $\le 2$, and include a Pre-Registered Resumed-Run Admissibility Clause with mandatory sensitivity analysis.
3. Record and enforce **hardware/driver/CUDA/PyTorch fingerprint matching** across resume, plus any `GradScaler`/worker-RNG/EMA-phase state.
4. Upgrade the GPU acceptance test to the **multi-seed ($N \ge 6$) distributional equivalence + deterministic single-step check** specified in Section 4, and move truncated log tails out of the main run directory.
