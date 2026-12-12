END-OF-BUNDLE-MARKER-7Q4 confirmed (full bundle received without truncation).

*Scope of review*: Read-only scientific audit of the supplied bundle ([PLAN.md](PLAN.md), [docs/SUPERVISED_TRACK.md](docs/SUPERVISED_TRACK.md), [docs/OBJECTIVE_R6.md](docs/OBJECTIVE_R6.md), readout sections 28–31), cross-checked directly against the trainer and evaluator source code ([upbn/acquire3.py](upbn/acquire3.py), [upbn/objective3.py](upbn/objective3.py), [upbn/train.py](upbn/train.py), [scripts/eval_upb_native.py](scripts/eval_upb_native.py), [standalone/run_generate.sh](standalone/run_generate.sh), [experiments/nc1/run.sh](experiments/nc1/run.sh)), [docs/MODEL_CAPABILITY.md](docs/MODEL_CAPABILITY.md), and [STATE.md](STATE.md). All intervals below are 95% Wilson (proportions), Newcombe (unpaired differences, because paired per-item tables are absent from the readout), exact Clopper-Pearson (zero counts), or Gourevitch-Galanter Wald ($d'$).

---

## 1. What `K0L` establishes, what it does NOT, and the minimal comparisons to test the "exposure" claim

### 1.1 What `K0L` establishes (narrowly)
In **one acquisition seed** (`20261209`), on **one language** (Kabyle, 3,000 rows $\approx$ 3 h), evaluated on **raw (non-EMA) weights**, plain flow-matching (`--twin-weight 0`) at 2,000 steps:
1. **Can cross the pre-registered emphatic bar**: joint `zˤ` reaches **108/150 = 0.720 [0.643, 0.786]** (count CI **[96.5, 117.9]**), up from parent 31/150 = 0.207 [0.150, 0.278] and from 1,000-step `K0` 85/150 = 0.567 [0.487, 0.643] ($\Delta_{\text{K0L}-\text{K0}} = +0.153\ [+0.045, +0.257]$).
2. **Keeps the measured plain twins intact on the small panels**: plain `h` decoded `h` is **21/31 = 0.677 [0.501, 0.814]** (vs revision-5 seen arm 0/31 [0.000, 0.110]; parent 17/31 = 0.548 [0.378, 0.708]); plain `z` decoded `z` is **23/24 = 0.958 [0.798, 0.993]** (vs parent 18/24 = 0.750).
3. **Raises `q` recall substantially with more steps**: on the 110-token sub-panel, `q` judged `q` reaches **58/110 = 0.527 [0.435, 0.618]** vs `K0` 25/110 = 0.227 [0.159, 0.314] ($\Delta = +0.300\ [+0.173, +0.414]$) and vs 1,000-step `seen` seed 1 at 40/110 = 0.364 [0.280, 0.457] ($\Delta = +0.164\ [+0.032, +0.287]$).
4. **Refutes the strong impossibility hypothesis** that flow-matching without a contrast term cannot reach `joint zˤ >= 100` or `q >= 0.36` on G1.

### 1.2 What `K0L` does NOT establish
1. **Replication or margin above the bar**: `K0L`'s 95% CI on `joint zˤ` (**[96.5, 117.9]**) straddles the 100 threshold. Between-seed variance on plain Kabyle is already 13 tokens at 1,000 steps (`K0` 85 vs `K0b` 72) and 18 tokens on the twin-term arm (100, 112, 118). Until `K0Lb` is scored, crossing 100 is an un-replicated point estimate.
2. **Equivalence with the twin-term arm — they sit on DIFFERENT points of the marking-vs-base frontier**:
   | Arm | `marked zˤ` (/150) | `decoded z` (/150) | `joint zˤ` (/150) | `joint sˤ` (/57) |
   |---|---|---|---|---|
   | `seen_s1` (1k, twin) | **142** (0.947 [0.898, 0.973]) | 117 (0.780) | 112 (0.747 [0.672, 0.810]) | 29 (0.509 [0.383, 0.634]) |
   | `C_A` (2k, twin, A-rows) | **148** (0.987 [0.953, 0.996]) | — | **130** (0.867 [0.803, 0.912]) | 32 (0.561 [0.433, 0.682]) |
   | `K0L` (2k, plain) | **121** (0.807 [0.736, 0.862]) | **134** (0.893) | 108 (0.720 [0.643, 0.786]) | 23 (0.404 [0.286, 0.533]) |
   | Real speech | 139 (0.927) | 130 (0.867) | 121 (0.807 [0.736, 0.862]) | 39 (0.684 [0.555, 0.790]) |

   `K0L` is still **$-0.140\ [-0.215, -0.067]$ BELOW** `seen_s1` on `marked zˤ` (and **$-0.180\ [-0.251, -0.115]$ below** 2,000-step `C_A`), while beating `seen_s1` by **$+0.113\ [+0.030, +0.196]$ on `decoded z`**. `K0L` caught up on the *joint* metric because the twin term degrades base `z` while pushing pharyngeal marking much harder. On `joint sˤ`, `K0L` (0.404) remains $-0.105\ [-0.277, +0.076]$ below `seen_s1` and $-0.281\ [-0.439, -0.098]$ below real speech.
3. **Six-way exposure/recipe confound (code-verified in [upbn/acquire3.py](upbn/acquire3.py) & [upbn/objective3.py](upbn/objective3.py))**:
   - *Hidden double donor-row supervision in the twin-term arm*: At 1,000 steps, `acquire3.py` lines 752–767 draw 4 main donor rows/step (`text_dropout = 0.2`) **plus 4 extra rows/step exclusively from `contrast_rows`** (rows containing a target phone in `q, ħ, ðˤ, zˤ, tˤ, sˤ, rˤ`) with **0% text dropout** (`objective3.py` line 242: `keep_text = torch.ones(B)`). Thus `seen` at 1,000 steps ran **8,000 donor passes (7,200 text-conditioned, 4,000 target-only)** vs `K0`'s **4,000 uniform donor passes (3,200 text-conditioned)**. `K0` and `seen` were never exposure-matched to begin with!
   - *Optimizer steps & integrated LR*: `K0L` doubles AdamW updates (2,000 vs 1,000) and integrates **$2.05\times$** the learning rate (1,950.5 vs 950.5 LR units under `--lr-min-ratio 1.0`, warmup 100).
   - *Passes over the same rows vs unique data*: `K0L` doubles passes (1.33 $\to$ 2.67) over the same 3,000 rows out of 9,793 available Kabyle rows — unique hours, speakers, and contexts did not change.
   - *Replay exposure*: `K0L` doubles replay draws (4,000 $\to$ 8,000; 1.33 $\to$ 2.67 passes).
   - *Constant-LR raw-iterate noise vs EMA*: [scripts/eval_upb_native.py](scripts/eval_upb_native.py) line 81 defaults to `--weights raw` and [standalone/run_generate.sh](standalone/run_generate.sh) does not pass `--weights ema`. Both `K0` and `K0L` are uncooled single-step raw iterates at constant LR (`lr_encoder = 2e-4`). Meanwhile, exported checkpoints use **EMA** ([docs/MODEL_CAPABILITY.md](docs/MODEL_CAPABILITY.md)), where `ema_decay_at(step, 0.999) = min(0.999, (1+step)/(10+step))` ([upbn/train.py](upbn/train.py) line 122) resets at fork (`d = 0.182` at step 1) and doubles its averaging window from step 1,000 (`d = 0.9911`, $\approx 112$ steps) to step 2,000 (`d = 0.9955`, $\approx 223$ steps). **Neither `K0` nor `K0L` has ever been evaluated on EMA weights.**
   - *No matched twin-term arm at 2,000 steps*: The closest 2,000-step twin proxies (`C_A` 130/150 joint `zˤ`, 32/57 `sˤ`; `C_B` 64/110 `q`) are both above `K0L`, though trained on A-only/B-only row subsets.
4. **Unpowered `q` false-alarm readout and missing plain-`k` decoding**: `0/16` plain `k` judged `q` has a 95% Wilson CI of **[0.000, 0.194]** (exact Clopper-Pearson **[0.000, 0.206]**), giving sub-panel $d' = 1.96\ [0.70, 3.22]$ (lower bound below `B6d`'s 0.85!). Plain `k` decoded `k` is not even reported for `K0L` (and in `K0b` on the full panel it was 43/72 = 0.597 [0.482, 0.703], *below* Rule 2's 45/73 bar).
5. **Parent-language preservation & stopping are unmeasured**: `K0L`'s `panel_test8` preservation readout is `PENDING`. Having 0/304 caps on Kabyle panels does not predict parent-language stopping (`A-only` had 0–2/304 on Kabyle panels yet **17/188** on `panel_test8`).
6. **Evaluator validity**: `ħ` has no valid evaluator (`A-only` scored 0.70 without seeing `ħ`); alignment coverage and missing-sample bounds are omitted across sections 30–31 (and `K0` had 33/146 capped utterances on the `zˤ` panel); Kabyle overall intelligibility, speaker similarity, and listening quality are unmeasured.

### 1.3 Minimal set of comparisons to claim "the 1,000-step gap is exposure"
Already queued (treat as baseline, ~0.9 GPU-h): `K0Lb` + `K0L` full `q` panel + preservation panels. Add **~0.25 GPU-h** to score **EMA weights** of `K0`, `K0L`, `K0Lb` on `zˤ`, full `q`, and `panel_test8` so every comparison below uses the export weight contract (EMA) beside raw.

| # | Comparison / Arms | Matched Controls | Pre-Registered Decision Rule | GPU-h |
|---|---|---|---|---|
| **M1** | **Matched twin-term at 2,000 steps (`T2k`)**: identical to `seen` (`--twin-weight` on, 3k Kabyle + 3k replay, save at 1k & 2k), 1 seed first (`20261209`), 2nd seed (`20261210`) if ambiguous | `K0L` / `K0Lb` (plain, 2,000 steps, same seeds & panels: `zˤ`, `sˤ`, full `q` with 73 `k`, `panel_test8`, both EMA & raw) | Exposure closes the gap at 2k steps **iff** across both seeds: `K0L` has `joint zˤ >= 100`, paired `T2k - K0L` upper 95% CI is `< +15` tokens (`< +0.10`) on `joint zˤ` AND `< +0.10` on full-panel $J_q$, with plain twins intact in `K0L`. If `T2k` beats `K0L` by `>= +15` tokens on `joint zˤ` or `>= +0.10` on `marked zˤ` / `joint sˤ` in both seeds, an asymptotic marking gap remains. | **0.65** (1 seed) / **1.30** (2 seeds) |
| **M2** | **Targeted-exposure plain at 1,000 steps (`K0_over`)**: `--twin-weight 0`, 1,000 steps, exact same LR integral & replay draws (4/step) as `seen`, but **8 donor rows/step** (4 uniform + 4 drawn from `contrast_rows`, matching `seen`'s 8,000 donor draws and target concentration; zero contrast loss). 1 seed first, 2nd if `>= 95` | `seen` (1k, twin), `K0`/`K0b` (1k, 4 donor/step), `K0L`/`K0Lb` (2k, 4 donor/step) | Separates **targeted donor draws** from **optimizer steps** and **repulsive gradient**: if `K0_over` matches `seen` within $\pm 12$ tokens on `joint zˤ` and $\pm 0.08$ on $J_q$ while keeping plain `h`/`k`, the 1k gap was targeted donor exposure. If `K0_over` stays near `K0` ($\le 88$) while `K0L >= 100`, optimizer steps / LR integral drive the gap. | **0.45** (1 seed) / **0.90** (2 seeds) |
| **M3a** | **Step / passes dose-response (`K0_4k`)**: single plain run to **4,000 steps** on the same 3k rows (5.33 passes), reading checkpoints at 500 / 1k / 2k / 4k (or `--resume` from `K0L` if checkpoint retained), 1 seed | `K0L` (2k), `T2k` (2k), parent | Tests saturation vs convergence rate: if `K0_4k` reaches `T2k`'s marking (`>= 135/150`) and `sˤ` (`>= 29/57`) without parent PER drift `> 0.03` or cap rise `> +2`/lang, the gap is purely step-rate. If `K0_4k` gains `< +5` `joint zˤ` and `< +0.05` $J_q$ over `K0L` while trailing `T2k` by `>= 15`, plain flow-matching plateaus below the contrast arm. | **0.55–0.95** |
| **M3b** | **Unique-hours dose-response at fixed 2,000 steps (`K_9h` + `K_1h`)**: plain, 2,000 steps on **all 9,793 Kabyle rows** ($\approx 9.8$ h, 0.82 passes) and **1,000 rows** ($\approx 1$ h, 8 passes), 1 seed each | `K0L` (3k rows $\approx 3$ h, 2.67 passes), paired with French `FR1`/`FR3` | If `K_9h` beats `K0L` by `>= +12` `joint zˤ` or `>= +0.10` $J_q$ (or halves preservation cap drift), unique diversity dominates repeated passes. If `K_9h` is within $\pm 10$ of `K0L` while `K_1h` lags by `>= 15`, 3 h is near the unique-data knee and compute/steps dominate above it. | **1.00** (or **0.55** for `K_9h` alone) |

**Total new spend**: **~2.0–3.15 GPU-h** for M1+M2+M3a (strictly testing the 1,000-step gap claim), **~2.6–4.15 GPU-h** including M3b.

**Which dose-response is more informative — steps or unique hours?**
- For the **specific causal claim** *"the 1,000-step gap between `K0` and `seen` is exposure"*, **M2 (`K0_over`) + M3a (steps at fixed 3,000 rows) + M1 (`T2k`)** is decisively more informative, because `K0` and `seen` shared the *exact same 3,000 rows* — unique hours never varied between them. Only steps + targeted row draws can show whether plain supervision catches `T2k`'s asymptote or plateaus below it.
- For **Track S production strategy (building G2+)**, **M3b (unique hours at fixed steps)** — combined with French `FR1`/`FR3` evaluated at equal passes (`FR1@333` vs `FR3@1000`) — is far more informative, because over-passing 1–3 h risks speaker/context memorisation without cross-speaker generalisation, whereas testing 9.8 h at 0.82 passes tells you whether acquiring clean contrasts is data-limited or step-limited.

---

## 2. Is there still a practical or scientific case for a contrast term in Track S?

### Practical case in Track S today: **NO — suspend contrast terms in Track S immediately.**
1. **Binding policy**: Track S adds a loss only when a matched comparison against plain supervision proves it is necessary ([AGENTS.md](AGENTS.md), [docs/SUPERVISED_TRACK.md](docs/SUPERVISED_TRACK.md) §10.7).
2. **Every tested contrast variant is net-negative for a usable model**:
   - Revision 5 destroys plain `h` (0/31 [0.000, 0.110]) and plain `k` (17–26/73, shifting `k` $\to$ `ɡ` in 25–26/73).
   - Revision 6 `B6d` destroys plain `k` (decoded `k` 39/73 = 0.534; `k` judged `q` **29/73 = 0.397 [0.293, 0.512]**) and yields **lower** discriminability ($d' = 0.85\ [0.54, 1.17]$, $J = 0.326\ [0.203, 0.438]$) than revision 5 ($d' = 1.71\ [1.10, 2.31]$) and lower $d'$ than 1,000-step plain `K0b` ($d' = 1.06\ [0.57, 1.55]$, $k \to q = 4/72$).
   - Revision 6 `B6` collapses `q` recall to 0.316 (with $k \to q = 7/73 = 0.096$, $d' = 0.83\ [0.41, 1.24]$, $J = 0.220\ [0.121, 0.286]$), worse than 1,000-step plain `K0b` ($J = 0.242\ [0.153, 0.298]$, $d' = 1.06$).
3. **Operational cost vs benefit**: Plain supervision at 2,000 steps costs ~0.50 GPU-h (10–15 extra GPU-minutes vs 1,000 steps), requires **no** hand-engineered `--twin-pairs` list per language (which breaks down on non-binary vowel/tone inventories like French or Yoruba), holds no frozen teacher in memory, preserves `--resume`, and avoids an entire class of twin-collapse bugs.

### Scientific case (narrow — belongs in Track R, NOT Track S)
Uniform frame-level flow-matching MSE gives a short, rare segmental contrast (e.g., 50–80 ms of `sˤ`, `q`, clicks, or tones) $<2\%$ of utterance gradient weight. Notice `K0L` is still well below real speech on `sˤ` (0.404 vs 0.684, $\Delta = -0.281$) and `q` (0.527 vs 0.982, $\Delta = -0.455$). Even here, the **first** hypothesis to beat is **plain data/frame weighting** (oversampling target utterances as in M2, or alignment-weighted flow MSE without repulsion), not a twin-margin hinge.

### Exact results that would re-open a contrast term for Track S
Re-open **only if** at least one failure trigger (1a–c) holds **and** conditions (2) and (3) are met:
1. **Plain supervision demonstrably fails or plateaus**:
   - **(1a)** `K0Lb` fails replication (`joint zˤ < 100`, or full-panel $d'_q < 1.2$, or plain `k` fails calibrated twin integrity); **or**
   - **(1b)** `K0_4k` and `K_9h` plateau below practical bars (`joint zˤ < 115` while `T2k >= 130`, or `joint sˤ < 25/57` while `T2k >= 35/57`, or full-panel $J_q < 0.45$ while `T2k >= 0.60`); **or**
   - **(1c)** on a new Track S language (French nasal/front-rounded vowels, or a distant language in S5), plain supervision at 2,000–4,000 steps leaves calibrated per-phone error $>0.15$ above real floor while global PER has flattened.
2. **Plain targeted oversampling (`K0_over` / rare-segment upsampling, no contrast loss) fails to close that specific segmental gap.**
3. **A Track R objective strictly dominates plain supervision in a matched 2-seed comparison on EMA weights**: $\Delta d' \ge +0.40$ or $\Delta J \ge +0.10$ on the target contrast, plain twins statistically within $\pm 0.05$ of real speech/plain baseline, parent PER drift $\le +0.03$, and cap rate within $+2$ per language of plain.

---

## 3. How `K0L` changes the value of Track R

`K0L` does **not** shrink UPB's core research value — it **de-tangles** it. Until tonight, Track R was burning compute trying to patch a broken acquisition loss (`R6`) that Track S thought it needed. With plain supervision working on seen segments (pending `K0Lb`), Track S handles ordinary multilingual expansion (matching Mixed23's proven paradigm) while Track R focuses strictly on the mechanisms that distinguish UPB from an ordinary supervised TTS.

### (a) Questions plain supervision CANNOT answer (irreducible Track R)
1. **Zero-shot base-preserving composition of unseen identity + modifier combinations (P1)**
   - *Why plain supervision cannot answer it*: `K0L` trained on real `zˤ` and `sˤ` audio; it says nothing about generating an unseen combination. Currently P1 fails on 1 of 3 seeds (`seed 2`: `joint zˤ = 25/150`, `decoded z = 41/150`) due to encoder context overshoot (§28.4–28.5). Crucially, *every* P1 holdout seed was trained with the aggressive revision-5 twin term!
   - *Cheapest decisive experiment*: Run held-out `{zˤ, sˤ}` on `W2-HYBRID` with **plain supervision (`--twin-weight 0`, 2,000 steps)** on **seed 2 (`20261210`) first** (**~0.55 GPU-h**). Decision rule: if seed 2 jumps from `joint 25 / decoded z 41` to `joint >= 75` and `decoded z >= 100`, the overshoot was a twin-term artefact — immediately run seeds 1 & 3 + `W2-FLAT` plain control (**+1.10 GPU-h**, total **1.65 GPU-h**). If seed 2 still loses base `z` (`decoded z < 70`), the overshoot is inherent to the encoder's 20× LR / context layers, not the twin term.
2. **Cross-speaker / cross-language reuse (P3: host voices producing newly acquired sounds)**
   - *Why plain supervision cannot answer it*: Adding Kabyle audio teaches `zˤ`/`q` in Kabyle voices; nothing in flow-matching prevents speaker-entangled synthesis when prompted with English/Italian voices. Earlier P3 numbers are `INCONCLUSIVE` for lack of voice-shift probe calibration and speaker similarity.
   - *Cheapest decisive experiment*: Generate `K0L` on `zˤ` and full `q` panels using **host voice prompts** (`en, it, cs, sw`) (**~0.25 GPU-h**), then run **CPU-only** STIT speaker similarity + real-speech voice-shift probe calibration (`access_gate.py`, **0 GPU-h**). Only if the gate passes and shows a true host-voice deficit ($\Delta J \ge 0.15$ with preserved host speaker similarity) run 1 targeted intervention (2 seeds, `--donor-voice-dropout 0.5` or `--freeze-modules speaker_proj`, **~1.25 GPU-h**).
3. **Sequential retention WITHOUT old audio (continual learning beyond replay)**
   - *Why plain supervision cannot answer it*: Track S relies on audio replay (`A→J` kept 121/150). Plain sequential `A→B` without A's audio has never been measured *without* the revision-5 twin term (`A→B` dropped 110$\to$89 and 111$\to$85 under revision 5).
   - *Cheapest decisive experiment*: Read the already-running `AB6n`/`AB6` (**0 GPU-h**, keeping §30.4 item 7's caveat). Then run **1-seed plain `A→B`** (`--twin-weight 0`, 2,000 steps of A $\to$ 2,000 steps of B, **~0.95 GPU-h**) to measure true non-repulsive forgetting before investing another minute in retention regularizers.

### (b) Questions `K0L` makes MOOT (stop funding immediately)
1. **Further contrast-loss engineering for seen-segment acquisition** (`R3` teacher-capped contrast, two-sided detached local margin, tuning `B6`/`B6d` weights) — pointless if `K0Lb` replicates `K0L`.
2. **Post-hoc weight merging of single-capability twin-term arms** (§29.3 already failed on twins and parent languages; single consolidated plain runs replace it).
3. **3-way ablation of the over-damped `K0s` bundle** (which cut encoder LR integral by **6.98×** to 14.3% of `K0`; see §6.2 below).

### (c) Questions `K0L` makes CHEAPER / CLEANER to study
1. **Does supervised phonological breadth unlock zero-shot cross-language composition?**
   - *Why cheaper*: Track S already pays to train French (`FR3`) and G2 (`fr + kab [+ de]`).
   - *Cheapest decisive experiment*: **Zero-training inference probe (~0.15 GPU-h)** of `FR3` vs `FS0` (replay-only) on **unseen German front-rounded vowels (`y, ø`)** and **unseen Kabyle `q`** (testing whether French uvular `ʁ` moves the backbone toward uvular place with zero target-language training!). Repeat inference-only on G2 vs G1 (**~0.25 GPU-h**).
2. **Does UPB's articulatory feature encoder beat a flat atomic phoneme table under plain supervised expansion?**
   - *Why cheaper*: `W2-FLAT` already exists as an immutable anchor; plain supervision needs no twin-pair engineering.
   - *Cheapest decisive experiment*: Run `W2-FLAT` (`--atomic-add-donor-segments`, `--twin-weight 0`) on the exact same French `FR1` (1 h, 1k steps, **~0.45 GPU-h**) and Kabyle `K0L` (3 h, 2k steps, **~0.65 GPU-h**) subsets — **1.10 GPU-h total** answers the key architectural justification of UPB that was previously deferred ([docs/SUPERVISED_TRACK.md](docs/SUPERVISED_TRACK.md) §10).
3. **Clean causal diagnostics without twin-term distortion**
   - *Why cheaper*: Evaluating `K0` and `K0L` on **EMA vs raw weights** (**~0.40 GPU-h**, zero training) immediately separates genuine continual-learning stopping drift from constant-LR raw-iterate noise without training a single stabilisation arm first.

---

## 4. Pre-registerable allocation of the remaining ~57 GPU-hours and next two weeks

**Headline budget split (57.0 GPU-h remaining; ceiling is a maximum, not a target):**
- **Track X (shared evaluators, EMA audit, promotion tooling)**: **3.9 GPU-h** (+ major CPU work)
- **Track S (supervised dose/selection, distant language, Replay Bank v1, G2 + conditional retry)**: **19.5 GPU-h** (+ 1.5 conditional S/X stopping fix + 2.2 shared R/S exposure closure)
- **Track R (refocused mechanisms: plain holdout, P3 access, HYBRID-vs-FLAT, plain retention, post-G2 probe)**: **9.2 GPU-h** (+ 2.2 shared R/S exposure closure)
- **Total allocated if EVERY conditional branch fires**: **36.3 GPU-h** (**~22–24 GPU-h** expected base spend).
- **Hard unallocated reserve**: **20.7 GPU-h** (unlocked ONLY by a pre-registered escalation trigger — e.g., `K0Lb` fails replication and triggers `R3`, or a decisive Track R finding merits a 3-seed replication).

### Ordered pre-registered execution schedule (Weeks 1–2)

| Order | Days | Track | Experiment / Action (arms, controls, seeds) | GPU-h | Entry Gate | Stopping / Branching Rule |
|---|---|---|---|---:|---|---|
| **P0.1** | D1 | X | Read all queued/running outputs: `fr_r1/r2` (`FS0/FR1/FP1/FR3/FR1b/FP1b`), `preserve_pv3–6` (`K0b/K0s/K0L/K0Lb/AB6n/AB6`), `K0L` full `q`, `K0Lb`, rev-6 stage-1 telemetry (§30.4 #8). | **0.00** (CPU) | Immediate (before any new launch) | Hard prerequisite. If `K0Lb` fails `joint zˤ >= 100`, freeze G2 planning and prioritize **E1 + E2**. |
| **P0.2** | D1–2 | X | **EMA vs raw weight audit** on existing `K0`, `K0L`, `FR1` checkpoints (generate `panel_test8` + Kabyle `zˤ`/full `q` with `--weights ema`, before `retain` strips checkpoints). | **0.40** | P0.1 done | If EMA keeps `K0L` `joint zˤ >= 100` AND keeps calibrated-lang caps within `+2` of G1 EMA $\to$ **skip E5**. If EMA drops `zˤ` by `> 10` or caps exceed `+2` $\to$ **unlock E5**. |
| **E1** | D2–3 | R/S | **M1: Matched `T2k`** (twin-term @ 2k steps, 3k Kabyle, checkpoints 1k & 2k) vs `K0L`/`K0Lb`, 1 seed first (`0.65`), 2nd seed (`+0.65`) only if `|T2k - K0L|` is 5–25 tokens or ambiguous on $J_q$. | **1.30** (max) | P0.1 done | If `K0L`/`K0Lb` pass AND `T2k - K0L` upper CI `< +15` joint `zˤ` and `< +0.10` $J_q$ (or `T2k` ruins twins) $\to$ **close contrast terms in Track S**. |
| **E2** | D2–3 | R/S | **M2: `K0_over`** (plain 1k steps, 8 donor rows/step: 4 uniform + 4 `contrast_rows`, 4 replay) vs `seen`/`K0`/`K0L`, 1 seed first (`0.45`), 2nd (`+0.45`) if `joint zˤ >= 95`. | **0.90** (max) | P0.1 done | If `K0_over >= 100` & $q \ge 0.36$ at 1k steps $\to$ exposure confound closed & oversampling validated. If `< 90` $\to$ stop oversampling work. |
| **E3** | D3–4 | S | **M3: Kabyle steps vs unique hours**: `K0_4k` (3k rows, 4k steps, 1 seed, `0.95`) + `K_9h` (all 9,793 rows, 2k steps, 1 seed, `0.55`). | **1.50** | P0.1 done | If `K0_4k - K0L < +5` `zˤ` and `< +0.05` $J_q$ $\to$ cap Track S single-lang steps at 2k. If `K_9h - K0L >= +12` `zˤ` or `+0.10` $J_q$ $\to$ use full 9.8 h Kabyle in G2. |
| **E4** | D3–5 | S | **French S3 dose & selection (conditional on P0.1 French)**: Branch A (`FR1` passed): `FR20m`/`FP20m` + `FR1_2k` + `FD1` (depth-profile 1 h only if `FP1` helped rare phones). Branch B (`FR1` failed, `FR3` passed): `FP3` + `FR1_2k` + `FD1`. Branch C (both failed): **STOP S-Dist/S-G2**, diagnose French G2P/lengths + `FR3_2k`. | **2.50** (max) | P0.1 French read | If `FP1`/`FD1` fail rule 4 across 2 seeds $\to$ keep random selection for acquisition, restrict `stit.select` to replay-bank construction. |
| **E5** | D4–5 | S/X | **Conditional stopping/EMA fix (`X3`)** — 1 factor at a time (NOT `K0s` bundle): (a) cosine cool-down `--lr-min-ratio 0.1` over 2k steps at **full** `lr_encoder=2e-4`, (b) EMA initialized from parent EMA (reviewed patch), (c) `--anchor-eos-weight 0.2` alone. | **1.50** (cond.) | **Only if P0.2 fails** | Stop at first factor that holds `joint zˤ >= 100` and keeps EMA calibrated caps within `+2` of G1 EMA. |
| **R-A** | D4 | R | **Zero-training cross-language composition probe**: `FR3` vs `FS0` (inference only) on unseen German `y, ø` and Kabyle `q`. | **0.15** | P0.1 French done | Readout only; if `FR3 - FS0 >= +0.10` on German front-rounded vowels, log as Track R finding. |
| **R-B** | D5–7 | R | **Plain-supervised held-out `{zˤ, sˤ}` (P1)**: seed 2 (`20261210`) first (`0.55`, plain 2k steps). If `joint >= 75` & `decoded z >= 100` $\to$ seeds 1, 3 + `W2-FLAT` plain control (`+1.10`). Else $\to$ **R-B2** (`1.50`, encoder LR `1e-4` / context-layer regularization on holdout). | **1.65** (+**1.50** cond.) | P0.2 done | Stops if plain seed 2 replicates across 3 seeds vs `W2-FLAT` (P1 base-identity blocker resolved!) OR if R-B2 also fails `decoded z >= 100` (halts P1 until new encoder design). |
| **R-C** | D5–7 | R | **Cross-speaker access (P3)**: generate `K0L` with host voices (`0.25`) + CPU `access_gate.py` (STIT speaker sim + real-speech voice-shift calibration). Only if gate passes & host gap $\ge 0.15$: 1 intervention (`--donor-voice-dropout 0.5` or `--freeze-modules speaker_proj`, 2 seeds, `1.25`). | **1.50** (max) | P0.1 done | If probe fails voice-shift validity $\to$ **STOP P3 GPU spend**, fix probe on CPU. If host gap `< 0.10` $\to$ solved by plain supervision. |
| **R-D** | D6–7 | R | **`W2-HYBRID` vs `W2-FLAT` plain data efficiency**: matched `W2-FLAT` (`--atomic-add-donor-segments`) on French `FR1` (`0.45`) and Kabyle `K0L` (`0.65`), 1 seed each. | **1.10** | P0.1 done | If `|HYBRID - FLAT| < 0.03` PER and `< 12` tokens $\to$ stop (no supervised data-efficiency edge shown); else confirm with 2nd seed from reserve. |
| **X-Eval** | D6–9 | X | **Promotion infrastructure (required before G2)**: wire legacy WER recogniser for `hi/xh/yo` (+ `fr/de`) (`~1.0`), STIT speaker similarity on G1 808-item (CPU), trailing-silence & duration-ratio & 25–40 s long-utt suite on G1 (`0.5`), French per-phone confusion rules (CPU), G1 vs Mixed23 vs G0 808-item matched panel (`0.8`), cross-lingual cloning baseline (`1.0`), cold-start `X2` (`0.2`). | **3.50** (+CPU) | Parallel with Phase 2 | Hard gate before **S-G2**: G2 cannot be promoted without calibrated `hi/xh/yo` (or explicit `UNVERIFIED` card), speaker similarity, and non-cap stopping metrics. |
| **S-Dist** | D7–9 | S | **Second & distant language (S5)**: German `de` (1 h & 3 h, `1.1`) + 1 calibrated distant language (`tr` or `ko`, licence & floor $\le 0.30$ verified first, `1.4`). | **2.50** | E4 Branch A/B passed | If real-speech floor `> 0.30` on recogniser, wait for X-Eval WER wiring; if distant language fails, exclude from G2 and record data limit. |
| **R-E** | D8–9 | R | **Plain sequential retention**: `A_plain -> B_plain` (2k $\to$ 2k, 1 seed, `0.95`). Conditional (`0.85`): if `AB6` beat `AB6n` in P0.1 AND plain `A->B` forgets (`< 95`), test `retain_terms` on plain `A->B`; else if `AB6` failed, run `0.15` flow-head swap diagnostic and **stop** `retain_terms`. | **1.80** (max) | P0.1 `AB6` read | Stops all audio-free retention work if plain `A->B` retains `>= 95` OR if flow head carries loss. |
| **S-RB** | D9 | S | **Replay Bank v1 vs stratified pool**: matched 1k-step check on `FR1` or `K0L` recipe before locking G2 replay mix. | **1.00** | E4 + X-Eval | Adopt Replay Bank v1 iff preservation PER & caps match or beat stratified pool; else keep stratified pool. |
| **S-G2** | D10–12 | S | **G2 Candidate 1 (plain consolidated run from G1 EMA)**: 7 parent langs + French + Kabyle [+ German if S-Dist passed], 3k–6k steps, rolling checkpoints, **high-effort independent review BEFORE launch**, full promotion suite (Q5) on EMA weights. | **6.50** | E1/E3/E4/E5/X-Eval/S-RB + review | If all Q5 gates pass $\to$ **STOP G2 training**, hand listening pack to owner, run **R-F**. |
| **S-G2r** | D12–13 | S | **Conditional G2 Candidate 2**: single targeted fix (replay ratio / steps / E5 fix) ONLY if Candidate 1 misses a single diagnosable gate. | **5.50** (cond.) | S-G2 misses 1 gate | Hard stop after Candidate 2: if it still fails, diagnose on CPU; do not burn reserve on a 3rd retry. |
| **R-F** | D14 | R | **Post-G2 compositionality re-test**: inference + 1 holdout probe on promoted G2 vs G1. | **1.50** | S-G2 promoted | Records whether broader supervised backbone improves zero-shot composition. |

### What I would NOT fund (0 GPU-hours unless an explicit escalation rule trips)
1. **`R3` (teacher-capped contrast) and two-sided detached local margin**: do not write trainer code, tests, or reviews for a 4th contrast loss unless `K0Lb` fails replication or `T2k` beats `K0_4k` by $\ge 15$ tokens without destroying twins.
2. **Ablating the `K0s` bundle**: dead as designed (see §6.2); test individual stability levers (E5) *only* if EMA weights still regress stopping in P0.2.
3. **French `R10` (10 h random)**: skip unless `FR3` improves clearly over `FR1` yet still fails Rule 2 by $> 0.03$.
4. **Further `ħ` / `ʕ` (Capability B) training**: zero GPU-hours until a calibrated evaluator passes negative controls on CPU.
5. **Core-lane (`held-out q`) composition retries**: already `NEGATIVE`; requires a new encoder hypothesis first.
6. **Checkpoint merging / weight averaging across single-language arms**: already failed (§29.3).
7. **Packing tiny uncalibrated languages (0.3 h `am`/`ko`/`tr`) directly into G2** before calibrated evaluation and standalone dose curves exist.
8. **Sequential chaining (`G1 -> fr -> kab`) for G2**: §29.1 replicated the order/interference cost (`A->B` vs `A->J`); G2 must be a single consolidated run from G1.

---

## 5. Promoting G2 (French + Kabyle in one run): unmeasured gates & smallest defensible evidence set

### 5.1 Gates still unmeasured or broken today
1. **Uncalibrated parent & new-language evaluators**:
   - **3 of G1's 7 languages (43%) are blind** on the phone recogniser ([docs/MODEL_CAPABILITY.md](docs/MODEL_CAPABILITY.md) §4.1): real-speech floors for `hi` (0.531), `xh` (0.348), `yo` (0.454) all exceed the 0.30 calibration cutoff (`rw` 0.484 too).
   - **French new sounds**: global PER is calibrated (floor 0.178), but per-phone rules for French's sounds absent from G1 (nasal vowels `ɑ̃, ɛ̃, ɔ̃`, front rounded vowels `y, ø, œ`, uvular `ʁ`) do not exist yet.
   - **Kabyle**: `ħ` has no valid evaluator; **overall Kabyle sentence intelligibility** is unmeasured (only 3 isolated consonant probes exist).
2. **Speaker similarity & cross-lingual cloning**: **completely unmeasured** even on G1 ([docs/MODEL_CAPABILITY.md](docs/MODEL_CAPABILITY.md) §3).
3. **Stopping beyond the 240-frame cap & EMA weights**:
   - Only cap-hit counts ($\le 19$ s items) are reported, and on NC1 arms only on **raw** weights.
   - Unmeasured: **trailing silence / post-speech babble tails** below the cap, **duration-ratio tails** (p05/p50/p95 — catches both hangs and premature EOS truncation), **long utterances (25–40 s)** with a raised cap (critical because French MLS averages 14.9 s!), **EMA-weight stopping** on any continuation, and G1's pre-existing `yo` stopping failure (19/60 = 0.317 [0.213, 0.442] on standard eval; 7/24 on `panel_test8`).
4. **Under-powered retention panel**: `panel_test8` has only 12 items $\times$ 2 seeds = 24 utterances/language ($\pm 0.03\text{--}0.05$ CI width per language), giving weak power against a 0.05 degradation bar. The full 808-item panel has never been run on any continuation arm.
5. **Human listening**: **zero** listening packs for G1 as a general TTS or for plain-supervised French/Kabyle.
6. **Export/loader parity & runtime on G2**: verified on G1 (12/12 exact match), unrun on any G2 candidate; null-language sanity check unrun; CPU speed/memory and long-utterance memory unmeasured.
7. **Plain-`k` threshold miscalibration**: current Rules 2 & 4 (`k >= 45/73`, `k->q <= 4/73`) sit on top of real speech itself (`47/73`, `4/73`), causing **26.8%** and **37.1%** false-failure rates for a perfect real-speech oracle (see §6.3).

### 5.2 Smallest defensible evidence set for internal promotion of G2 beyond G1
Distinguish **internal generational promotion** (G2 becomes the new active parent anchor; open G1 release items like `xh` provenance and weights licence remain explicit *public-release* blockers on the card) from **public release**. Every check below is evaluated on **exported EMA weights**, paired against G1 EMA on identical items, prompts, and seeds:

1. **Powered, calibrated parent-language retention (808-item panel)**:
   - On `cs, en, it, sw` (phone recogniser): paired utterance bootstrap 95% CI upper bound of $\text{PER}(\text{G2}) - \text{PER}(\text{G1}) \le +0.03$, and point estimate within $+0.05$ of real floor.
   - On `hi, xh, yo`: score with the legacy WER / Whisper recogniser **only if** its real-speech floor is verified $\le 0.25$ per language (gate: paired 95% CI upper bound $\Delta\text{WER} \le +0.04$). Any language whose recogniser still fails calibration is explicitly labelled `UNVERIFIED — NOT CERTIFIED` on G2's card (never silently passed).
2. **Calibrated new-language acquisition (French + Kabyle)**:
   - *French*: 100 held-out sentences (16 held-out readers, 2 seeds): PER within $+0.05$ of real floor (0.178 $\to \le 0.228$) AND $\ge 0.05$ better than G1/`FS0`; plus calibrated per-phone recognition on nasal vowels, front rounded vowels, and `/ʁ/` (within 0.15 of real-speech rate, or explicit gap on card).
   - *Kabyle*: `joint zˤ >= 100/150`, `joint sˤ >= 23/57`, full `q` panel (`q` recall $\ge 0.40$, $d' \ge 1.5$, `plain k judged q` within $+0.05$ of real speech's 0.055 and `plain k decoded k` within $-0.10$ of real speech's 0.644), `plain h >= 14/31`, `plain z >= 20/24`, **with alignment coverage $\ge 95\%$ and missing-sample worst-case bounds**. `ħ` explicitly listed `UNSUPPORTED`.
3. **Stopping beyond the frame cap (EMA weights)**:
   - Cap rate per language on 808-item + French + Kabyle: within $+2$ percentage points of G1 EMA (and $\le 3\%$ on all languages except `yo`, where G2 must be $\le$ G1 EMA — never worse).
   - **Duration ratio (`gen / ref`)**: median in $[0.85, 1.20]$, p95 $\le 1.50$, p05 $\ge 0.65$ per language.
   - **Trailing silence / post-speech tail** (STIT VAD, CPU): median $< 0.5$ s, p95 $< 2.0$ s.
   - **Long utterances**: 20 held-out items of 25–40 s (`en, fr, it`) with a 500-frame cap: cap rate $\le 10\%$, median duration ratio in $[0.85, 1.20]$.
4. **Speaker similarity & cross-lingual spot check (STIT direct runner, CPU)**:
   - Same-speaker prompt cosine similarity on 808-item + French 100 + Kabyle: paired mean $\text{sim}(\text{G2}) - \text{sim}(\text{G1}) \ge -0.03$, and margin $\ge +0.25$ above shuffled-speaker pairs.
   - Cross-lingual spot check (24 items: parent prompts on `fr/kab`, `fr/kab` prompts on `en/it`): report prompt-speaker vs language-centroid similarity (mandatory disclosure on card; blocks cross-lingual cloning claim if failed, does not block internal promotion).
5. **Bounded human listening pack (~45–55 items, ~6–8 min of owner listening)**:
   - 5 paired items per language (`cs, en, it, sw, hi, xh, yo, fr, kab`: Real vs G1 EMA vs G2 EMA, same prompt & seed) **plus** the 5 worst duration-ratio / trailing-silence / cap-hitting items of G2 (prevents cherry-picking). Owner pass: no disqualifying distortion, babble tail, or language collapse.
6. **Export parity, standalone loader, runtime, null-language sanity**:
   - Exact sample-level `export-parity` (12 items spanning parent + `fr` + `kab`: exported == G2 EMA) + `infer-parity` + GPU RTF & peak memory $\le 1.05\times$ G1 + null-language sanity check (no corruption of null-conditioned output).
7. **Provenance, leakage & licence audit**:
   - Immutable full resumable anchor + EMA export + manifest SHA-256s + zero speaker/text overlap with every eval split + dataset/subset licence receipts (with pre-existing G1 release blockers flagged transparently).

---

## 6. Where the authors are most likely fooling themselves in sections 30–31

Section 30.4 already caught several first-draft overclaims in 30.1–30.3; the **live** self-deceptions still sitting in sections 30–31 (and [docs/SUPERVISED_TRACK.md](docs/SUPERVISED_TRACK.md) §13.1) are:

1. **Declaring "the gap of `K0` to the twin-term arm was exposure" in §31.1 — violating the owner's instruction on a 1-seed, 6-way-confounded result.**
   - Section 31.1 states flatly: *"the gap of `K0` to the twin-term arm was exposure"* and *"q is exposure-limited too."*
   - In reality: (i) `K0L`'s 108/150 has 95% CI **[96.5, 117.9]** on 1 seed; (ii) **they missed the marking-vs-base split in their own table** — `K0L` is still **$-0.140\ [-0.215, -0.067]$ behind `seen_s1` on `marked zˤ`** (121 vs 142) and **$-0.180\ [-0.251, -0.115]$ behind `C_A`** (148), catching up on `joint` only via $+0.113\ [+0.030, +0.196]$ higher `decoded z` (134 vs 117); (iii) they missed that `acquire3.py` gave `seen` **8,000 donor passes (4,000 target-only, 0% text dropout)** at 1,000 steps while `K0` got 4,000 uniform passes (20% text dropout), so `K0` vs `seen` vs `K0L` confounds target oversampling, text dropout, optimizer steps, LR integral ($2.05\times$), passes, and replay draws.

2. **Writing off stopping regression AND stabilisation in §31.2 before reading ANY preservation panel of `K0b`, `K0s`, or `K0L` — while evaluating uncooled raw iterates and after breaking `K0s` with a 7× encoder LR cut.**
   - Section 31.2 concludes: *"the stopping regression that motivated the bundle is not reproduced by the two later plain arms, and the bundle's cost is the acquisition itself. No ablation of the bundle is funded until a plain arm shows a stopping problem again."*
   - **Three stacked errors**:
     - *Wrong panel*: Stopping regressed on `panel_test8` in every scored continuation (§29.4: `A-only` 17/188, `A→B` 11/188, `B→A` 6/188, `K0` 22/188), **even when Kabyle-panel caps were 0–2/304 (`A-only`)**! Yet `K0b`, `K0s`, and `K0L` all have `panel_test8` still **PENDING**. Kabyle caps (3/304, 0/304) cannot clear preservation stopping.
     - *Raw vs EMA*: All NC1 arms are scored on **raw** weights at constant LR (`--lr-min-ratio 1.0`). On G1, raw weights had 20/60 `en` caps vs 1/60 EMA ([docs/MODEL_CAPABILITY.md](docs/MODEL_CAPABILITY.md) §2). Swings from 52/304 (`K0`) to 3/304 (`K0b`) to 0/304 (`K0L`) are raw constant-LR iterate jitter; EMA stopping has never been measured on a single NC1 arm.
     - *Self-sabotaged `K0s`*: Combining `--lr-encoder 5e-5` ($0.25\times$) with cosine decay `--lr-min-ratio 0.1` ($0.573\times$ LR integral over 1,000 steps, verified via `train.py:lr_factor`) cut `K0s`'s encoder LR integral to **$0.143\times$ ($1/6.98$!) of `K0`** — roughly 143 steps of encoder learning, plus a replay anchor! Of course `K0s` failed (`joint zˤ 40/150` vs parent 31/150, $\Delta = +0.060\ [-0.036, +0.155]$). Blaming "stabilisation" when you choked encoder travel by 7× is a false negative.

3. **Comparing raw continuation caps in §29.4 against a mismatched `0/188` parent baseline.**
   - Section 29.4 lists `parent (campaign readout): at the cap 0`, making `A-only` (17/188), `A→B` (11/188), `B→A` (6/188), and `K0` (22/188) look like a universal continuation catastrophe.
   - Yet [docs/MODEL_CAPABILITY.md](docs/MODEL_CAPABILITY.md) §4.1 reports **G1 EMA itself at 10/188** (`yo 7, en 1, hi 1, xh 1`) on the exact same `panel_test8` — and G1 **raw** weights are much worse than G1 EMA! Comparing raw-weight standalone continuations against a non-matched historical `0/188` number makes the stopping regression's true magnitude unknown until G1 (both raw and EMA) is scored through the exact same `run.sh preserve` path.

4. **Missing that plain supervision (`K0b`) ALREADY failed their own Rule 2 (`plain k decoded k >= 45/73`) — and pre-registering a statistical coin-flip trap in §13.1.**
   - Section 30.4 item 4 quietly records `K0b decoded k 43 of 72` (0.597 [0.482, 0.703], vs parent 60/73 = 0.822 [0.719, 0.893], $\Delta = -0.225\ [-0.360, -0.077]$) without noticing that **43/72 fails Rule 2 (`>= 45/73`)** — the very bar §13.1 just copied onto `K0L` and `K0Lb`!
   - Worse, **real Kabyle speech itself** scores only **47/73 (0.644 [0.529, 0.744])** on `plain k decoded k` (significantly *below* the untrained parent's 60/73, $\Delta = -0.178\ [-0.313, -0.034]$ — likely Kabyle stop lenition/spirantisation!) and **4/73 (0.055 [0.022, 0.133])** on `plain k judged q`. A perfect oracle matching real speech's exact rates has a **26.8% chance of failing Rule 2 (`< 45/73`)** and a **37.1% chance of failing Rule 4 (`> 4/73`)** by binomial sampling alone! `K0b` (43/72) is statistically indistinguishable from real speech (47/73, $\Delta = -0.047\ [-0.199, +0.109]$), yet the uncalibrated hard bars will falsely convict real-speech-like plain models.

5. **Violating `AGENTS.md` Rule 2 across ALL of §§30–31: zero alignment coverage, zero paired common-sample comparisons, zero missing-sample bounds — while `K0` had 33/146 (22.6%) capped utterances!**
   - `K0b` quietly dropped from 73 to 72 plain `k` tokens (with 6 caps on the `q` panel) with no missing-sample bound. More seriously, `K0` hit the 240-frame cap on **33/146 (22.6%)** utterances of the `zˤ` panel and **15/100 (15.0%)** of the `ħ` panel, whereas `K0L` hit **0/304**. Without reporting alignment coverage and common-sample non-capped tokens, part of `K0L − K0` (+23 joint `zˤ`, +33 `q`) is confounded with cap-truncated alignments in `K0`.

6. **Headlining `K0L` `q = 0.527` (`0/16` plain `k`) as if `q` separation is established, and calling `K0L` "ACQUIRED" while `sˤ` and `q` sit ~40–45 points below real speech.**
   - `0/16` gives a 95% Wilson CI of **[0.000, 0.194]** (exact **[0.000, 0.206]**), so sub-panel $d' = 1.96\ [0.70, 3.22]$ cannot even rule out `B6d`-level false alarms until the queued 73-token `k` readout lands. Meanwhile, `K0L`'s `joint sˤ` (0.404 vs real 0.684, $\Delta = -0.281\ [-0.439, -0.098]$) and `q` (0.527 vs real 0.982, $\Delta = -0.455\ [-0.548, -0.353]$) remain far from real speech.

7. **Treating `K0Lb` passing as sufficient to jump straight to G2 (`docs/SUPERVISED_TRACK.md` §13.1).**
   - Even if `K0Lb` replicates `K0L`, the team has zero evidence on (a) French + Kabyle joint interference (including adjacent post-velar French `/ʁ/` + Kabyle `/q/` and mismatched utterance lengths: French median 14.7 s vs parent 4–6 s), (b) EMA-weight acquisition and stopping, (c) speaker similarity, (d) calibrated `hi/xh/yo` retention, or (e) human listening quality. Jumping directly to G2 without P0.2 and X-Eval risks spending 6–12 GPU-hours producing an unpromotable checkpoint.

8. **Over-interpreting the running `AB6n`/`AB6` stage-2 test.**
   - Even after §30.4 item 7's caveat, `AB6` tests `retain_terms` specifically against `B6d`'s pathological interference (39.7% `k -> q` leak, no repulsive gradient) and uses a recall-only stage-2 acquisition gate (`q >= 0.32`) with no pre-registered $d'$ or $J$ bar. Read it for free since it is already running, but do not generalize its verdict to plain-supervised sequential learning (`A_plain -> B_plain`).

---

## Verification boundaries (what was and was NOT verified)
- **Verified**: Bundle text and counts; trainer/objective/evaluator behavior directly in [upbn/acquire3.py](upbn/acquire3.py), [upbn/objective3.py](upbn/objective3.py), [upbn/train.py](upbn/train.py), [scripts/eval_upb_native.py](scripts/eval_upb_native.py), [standalone/run_generate.sh](standalone/run_generate.sh), [experiments/nc1/run.sh](experiments/nc1/run.sh); G1 baseline metrics in [docs/MODEL_CAPABILITY.md](docs/MODEL_CAPABILITY.md) and [STATE.md](STATE.md); all Wilson/Newcombe/Clopper-Pearson/$d'$ CIs, LR integrals, binomial failure rates, and GPU-hour sums computed in Python.
- **NOT verified**: No GPU or CPU model code was executed; raw JSON/table artifacts on the workers (`c5_*`, `c6_*`, `preserve_pv2.txt`, `train_telemetry.jsonl`) were not readable inside the review sandbox; per-item paired differences and alignment coverage could not be recomputed without raw item-level tables; pending readouts (`fr_r1/r2`, `preserve_pv3–6`, `AB6n/AB6`, `K0Lb`, `K0L` full `q`) have not been read; no audio was listened to.
