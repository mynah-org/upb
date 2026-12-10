# Independent Scientific & Code Review — UPB Campaign R9 (2026-12-10)

## Executive Verdict

1. **The overnight causal EOS work is the strongest scientific execution of the campaign, while almost every negative result in Kabyle acquisition (`f`, `g`, `h`, `j`) is heavily confounded or directly caused by concrete defects in [acquire.py](code/upbn/acquire.py), [encoder.py](code/upbn/encoder.py), and [run_acq_eval.sh](code/experiments_r9/acq/run_acq_eval.sh).**
2. **Cross-voice invariance (`A3`, `A4`) did not merely "fail to help"—its implementation actively destroys acquisition:** `dh` divides by `||d_donor||²` (exploding gradients `~1/||d_donor||` while contrasts are unacquired), backprops through un-detached `true_emb`/`twin_emb` to pin the encoder to the untrained parent's zero-contrast `d_donor`, teacher-forces Kabyle donor latents under a host voice, and keeps `lang_id = kab`.
3. **The host-reuse readout (`acq_readout.py`) is confounded before voice-prompt gating even begins:** at 4K (`FLAT-A2L`), in-donor `q|k` is `.54` while `host_kabvoice` (Kabyle voice + host text + host `lang_id`) collapses to `.10`, proving `lang_film.w[kab]` and/or host-language text context—and an uncalibrated positive probe in `cs/en/it`—are blocking reuse even with a Kabyle voice.
4. **The twin-margin loss (`A2K`) has a ~7× scale mismatch:** `row_flow_loss` averages over all 60–100 utterance frames while only 1–3 phones change, yet `--twin-margin 0.05` demands a `0.05` utterance-wide gap via un-detached `-l_twin`, forcing the model to corrupt plain phones (`k, ð, z, h, t, s, r`), degrading English/Xhosa PER in `FLAT-A2K` and fighting `core(ð)` inside `hybrid_v3`.
5. **The `A0` "replay-only drift" conclusion is an artefact of four stacked recipe/code errors:** `A0` actually takes **2×** `A2`'s replay exposure (`8,000` vs `4,000` rows, contradicting `acquire.py:23`), subsamples `r9pool7s` unstratified to `3,000` rows (leaving ~91 Xhosa rows), silently switches from Wave-1's `fbm=1` to rejected `fbm=4`, and evaluates raw weights after a cold AdamW restart.
6. **Composition (`A2X`) is NOT refuted yet—it was under-dosed and architecturally bypassed:** removing 2,806 `ðˤ` rows left `HYBRID-A2X` at only `.42/.44` on seen `zˤ/sˤ` at 1K steps (and `n=30/17` has zero statistical power), while `hybrid_v3` initializes `modifier` at huge `std=0.5`, feeds modifiers into the `inter` bypass, and applies nonlinear `ctx_blocks` + sphere normalization after summing.
7. **`W2B-FLAT` (5× Xhosa repeats) does not cleanly rule out Xhosa data scarcity:** repeating the same 348 rows 5× over 64K exposures puts Xhosa into the 25-pass overfitting regime proven in `RECOVERY_READOUT.md`, while the original `W1-DROP` vs `W2` comparison mismatched 12 vs 30 rows; Xhosa's 29% cfg-1 deletions point to long-prefix (>50-segment) / click attention collapse.
8. **`W2T-FLAT` (trimmed targets) is a genuine mechanistic fix, NOT yet verified complete on Yoruba:** it eliminated caps (`58/240 → 7/240`) and seed-locked stop frames, but Yoruba's median duration ratio dropped to `.67` and neither XLS-R nor ZIPA passes its real-speech floor on Yoruba, leaving Yoruba content completeness unverified.
9. **`train_repa.py` still carries a subtle RNG-shift bug that guarantees `W3R-ZEROCHECK` returns `DIFFERENT` and wastes 4 GPU-hours**, keeps a 300M teacher resident in VRAM, and is being screened on saturated `mls23clean` aggregate PER where ZIPA is already at real-speech floor.
10. **Stop running 5 concurrent lanes per GPU immediately:** 4–5-way GPU contention caused three 2–5 h timeouts and a 3.6× generation slowdown; enforce **1 active GPU job per machine**, cut S2/S3 factorial + legacy recovery + broken `A3/A4` + sentinels, and spend the next 24 GPU-hours on decisive causal diagnostics and fixed-recipe tests.

---

## 1. ERRORS (Statements in Your Records Unsupported by Evidence — Ordered by Severity)

### ER1. `A0` Is NOT a Matched Replay-Only Control for `A2`, and Its `sw/xh` Loss Does Not Exonerate Acquisition
- **Severity:** CRITICAL | **Confidence:** High (100% code-verified)
- **Evidence:** [acquire.py:23](code/upbn/acquire.py#L23) states: *"`--donor-share 0` is the replay-only control (same steps, optimiser and replay exposure, no donor rows)."* [ACQ_READOUT.md:240-241](upb/ACQ_READOUT.md#L240-L241) concludes: *"The replay-only control at 1K already shows the same sw / xh loss… So the measured cost is not attributable to acquiring Kabyle."*
- **Why it is wrong:** [acquire.py:348, 423](code/upbn/acquire.py#L348-L423) computes `n_donor = int(round(a.batch_size * a.donor_share))` and draws `a.batch_size - n_donor` replay rows per step. Thus `A0` (`donor_share=0, batch_size=8`) draws **8,000 replay exposures** (`2×` `A2`'s `4,000` replay exposures, equal to `A2L @2K`) from a 3,000-row unstratified slice containing only **~91 Xhosa rows**, at **`fbm=4`** (4× parent's `fbm=1`, equivalent to ~11 `fbm=1` passes over those 91 rows), evaluated on raw weights. That explains why `HYBRID-A0` (`.262`) is *worse* than `HYBRID-A2` (`.247`) and `HYBRID-A2L @2K` (`.244`): `A0` is measuring overfitting/drift of `acquire.py`'s misconfigured replay setup, not intrinsic retention cost.
- **Concrete action:** Correct `acquire.py:23` and `ACQ_READOUT.md:240-242`; fix `acquire.py` replay stratification, `fbm`, and EMA eval (see CD3 below), and match replay batch size (`batch_size=4` or matched step count) when running `A0`.

### ER2. "Unchanged Deletion Rates" Does Not Verify Yoruba Content Completeness in `W2T-FLAT`
- **Severity:** HIGH | **Confidence:** High (100% record-verified)
- **Evidence:** [REVIEW_PROMPT.md:35-36](REVIEW_PROMPT.md#L35-L36) and [EOS_INVESTIGATION.md:453-455](upb/EOS_INVESTIGATION.md#L453-L455) conclude that trimming removes caps *"without any measurable increase of deleted content on this panel and recogniser"*, citing ZIPA Yoruba deletion rates `.025/.020` (`:449`).
- **Why it is wrong:** ZIPA **fails its real-speech floor on Yoruba** (`:454`, and Yoruba ZIPA error on verified pairs was `.4–.6` in `:270-271`), where high substitution noise masks true deletions in edit alignment. Meanwhile, `W2T-FLAT` dropped Yoruba's median duration ratio to **`.67`** (`:422`), increased `short` flags (`ratio < 0.5`) from `0/404` to `7/404` (`:396-397`), and audited only the 5 items with `ratio < 0.5` on 2 streams—never the 15–18% of items below `0.8` or the 8-stream `EOSSEED-W2T` outputs.
- **Concrete action:** Run `independent_content.py` (OmniASR paired CER vs real recording) + `stit.ctc_tail` / listening on the 15 shortest `W2T-FLAT` vs `W2-FLAT` Yoruba items (`ratio < 0.8`) before promoting `W2T` as the default parent recipe.

### ER3. `W2B-FLAT` (5× Duplicated Xhosa Rows) Does Not Rule Out Xhosa Data Scarcity, and the `W1→W2` Xhosa Regression Was Unmatched
- **Severity:** HIGH | **Confidence:** High (record + math verified)
- **Evidence:** [WAVE2_READOUT.md:90-91](upb/WAVE2_READOUT.md#L90-L91): *"Xhosa dilution: NOT SUPPORTED. Five times the Xhosa exposure leaves Xhosa PER where it was (.414 → .424)."* Earlier (`:48-50`), Xhosa regression was read from `W1-DROP` (`.27` on **12 rows**) vs `W2` (`.34–.35` on **30 rows**).
- **Why it is wrong:** First, repeating the **same 348 Xhosa rows 5×** (`NEXT_20261209_campaign_R9.md:308-309`) in a 64K-exposure run yields **~25 passes** over those 348 rows—the exact 25-pass overfitting regime that degraded Arm B by `+.09` PER (`RECOVERY_READOUT.md:82-83`)! Second, `W1-DROP` and `W2-FLAT` were never compared on the same 30 (or same 12) Xhosa items, even though `EOS_INVESTIGATION.md:430, 441-451` shows a few very long Xhosa test sentences (up to 70 reference phones) drive massive deletions.
- **Concrete action:** Score `W2-FLAT` and `W2B-FLAT` on the exact 12 Xhosa rows of `W1-DROP` (5-second CPU filter on existing `results.json`) AND plot per-item Xhosa deletion rate vs segment length and click count before claiming dilution is falsified.

### ER4. `FLAT-A2K` vs `HYBRID-A2K` Is Confounded by Unverified Code Provenance and Unmatched Parent Stopping States
- **Severity:** MEDIUM-HIGH | **Confidence:** High (record-verified)
- **Evidence:** [ACQ_READOUT.md:150-152](upb/ACQ_READOUT.md#L150-L152) states *"The flat-parent gain of A2K is not reproduced on the hybrid parent"*, and `:186` states which code `FLAT-A3` ran is *"NOT VERIFIED"*.
- **Why it is wrong:** (1) `FLAT-A2K` ran before the E6 `_skip_rng` fix (`:63`), whereas `HYBRID-A2K` finished hours later (`:133`) with unstated code revision; both arms' exact `upbn/acquire.py` SHA-256 is already logged in `train/config.json` (`acquire.py:353`) and `source_hashes.sha256` (`run_acq_train.sh:20`)—so provenance *is* verifiable in 1 second. (2) `HYBRID-A2K` forked from raw weights with 34/188 caps vs `FLAT-P`'s 8/188. (3) As shown in CD2 below, the twin-margin loss itself interacts asymmetrically with `hybrid_v3`'s additive core vs `flat_v2`'s MLP.
- **Concrete action:** Check `sources["upbn/acquire.py"]` SHA-256 in `ACQ-{FLAT,HYBRID}-{A2K,A3,A4}/train/config.json`, annotate `ACQ_READOUT.md`, and do not judge twin margin until the margin scale/detachment bug (CD2) is fixed on EMA parents.

### ER5. `A2X` Composition Readout Compares Against an Unreachable Ceiling and Omits Validated `ʕ|ʁ` Cells
- **Severity:** MEDIUM | **Confidence:** High (100% record-verified)
- **Evidence:** [ACQ_READOUT.md:208-217](upb/ACQ_READOUT.md#L208-L217) compares `HYBRID-A2X` `ðˤ|ð` (`.23/.29`) against `HYBRID-A2` (`.80/.77` ceiling) and calls composition not supported. Meanwhile, despite correcting `VERIFICATION_OF_20261209_REVIEW.md:12` to note `ʕ|ʁ` is validated in `initial` and `medial`, **no table in `ACQ_READOUT.md` (L49–236) ever reports `ʕ|ʁ`**!
- **Why it is wrong:** Removing 2,806 `ðˤ` rows removed Kabyle's highest-frequency emphatic; at 1K steps `HYBRID-A2X` only reached `.42/.09` on seen `zˤ|z` and `.44/.03` on seen `sˤ|s` (`:211`), so the emphatic modifier `ˤ` itself was less than half acquired! Furthermore, with `n=30` (final) and `n=17` (medial) on 1 seed, `3/30 → 7/30` ($p=0.30$) and `3/17 → 5/17` ($p=0.69$) cannot distinguish a genuine `.15–.25` compositional lift from noise.
- **Concrete action:** Treat `A2X` at 1K as **inconclusive / under-dosed**, not a clean negative; print `ʕ|ʁ@initial` and `ʕ|ʁ@medial` from `acq_table.py` into `ACQ_READOUT.md`.

---

## 2. CODE DEFECTS (Exact File:Line — Ordered by Severity)

### CD1. Cross-Voice Invariance Term (`dh`) Explodes Gradients `~1/||d_donor||`, Pins the Encoder to the Untrained Parent, and Mismatches Audio/Language
- **Severity:** CRITICAL | **Confidence:** High (exact math + code-verified)
- **Exact lines:** [acquire.py:164, 168, 184-199, 435](code/upbn/acquire.py#L184-L199); [queue_acq.py:49, 51](code/experiments_r9/acq/queue_acq.py#L49-L51)
  ```python
  d_donor = ((h_true[li] - h_twin[li]) * m).detach().float()
  d_host = ((g_true[li] - g_twin[li]) * m).float()
  norm = d_donor.norm(dim=-1)
  w = norm / norm.amax(dim=1, keepdim=True).clamp_min(1e-6)
  scale = (w * norm.square()).sum().clamp_min(1e-6)
  terms.append((w * (d_donor - d_host).square().sum(-1)).sum() / scale)
  ```
- **Five compounding defects that explain Failure `(g)` (`FLAT-A3`, `FLAT-A4`, `HYBRID-A3`):**
  1. **Gradient explosion inversely proportional to `||d_donor||`:** $\frac{\partial\,\text{dh}}{\partial d_{\text{host}}} = \frac{2w(d_{\text{host}} - d_{\text{donor}})}{\sum w \|d_{\text{donor}}\|^2} \propto \frac{1}{\|d_{\text{donor}}\|}$. At step 1—before Kabyle contrasts are acquired—`||d_donor||` is tiny, yet `dh ≈ 1.0` (`20×` larger than `twin ≤ 0.05` and `4×` larger than `flow_loss ≈ 0.25` under `--dh-weight 1.0`) and its gradient explodes!
  2. **Un-detached `true_emb`/`twin_emb` pins the encoder to zero contrast:** `g_true`/`g_twin` reuse non-detached `true_emb`/`twin_emb` (`:164, 185-186`). Thus `dh` violently backprops into `enc` (at `lr_encoder=2e-4`, `20×` `lr_backbone`) and layers `0–12` to force `enc(true) - enc(twin)` to match the *unacquired* `d_donor.detach()`—destroying acquisition! In `A4` (`joint`), `dh` also corrupts `speaker_proj_weight` and `input_linear`, explaining why `FLAT-A4` collapsed below the parent (`ACQ_READOUT.md:179-184`).
  3. **Teacher-forced donor audio under host voice (`:168, 185`):** `run(true_emb, host_voice, host_frames, layers)` feeds **Kabyle donor `normalized` audio latents** after `host_voice`, creating an out-of-distribution voice contradiction that never occurs at free-running host inference.
  4. **`lang_id = kab` leak (`:164, 185`):** `g_true`/`g_twin` still pass `batch["pack"]` (`lang_id = kab`), never `null` or host `lang_id`, whereas `host_hostvoice` evaluates with `lang_id ∈ {cs, en, it}`.
  5. **Incomplete layer coverage (`:77`):** `dh_layers = (8, 12)` leaves layers `13–23` and `flow_net` unconstrained to re-gate on the voice prefix.
- **Concrete action:** Disable `A3`/`A4` immediately. If `Δh-INV` is ever revisited (only *after* voice/lang-dropout ablation—see §5), replace normalized MSE with **bounded cosine distance** `((1 - cos(d_host, d_donor)) * w).sum() / w.sum().clamp_min(1e-6)`, **detach `true_emb`/`twin_emb` inside `g_true`/`g_twin`**, start from a checkpoint that has *already* acquired `q ≥ .60` (never step 0!), use `dh_weight = 0.05–0.1`, pass `lang_id = null`, and hook layers `8, 12, 16, 20` + final `z`.

### CD2. Twin-Margin Loss (`A2K`) Applies an Uncalibrated `0.05` Whole-Utterance Margin to a 1–3 Phone Edit via Un-Detached `-l_twin`
- **Severity:** CRITICAL | **Confidence:** High (exact math + empirical match)
- **Exact lines:** [acquire.py:75, 148-155, 180-182](code/upbn/acquire.py#L148-L182)
  ```python
  return torch.zeros(mask.shape[0], ...).index_add_(0, rows, vec) / mask.sum(1).clamp_min(1)
  ...
  twin = F.relu(margin - (l_twin - l_true)).mean()
  ```
- **Why this explains Failure `(h)` and `A2K`'s preservation/EOS damage:**
  1. `row_flow_loss` averages over **all frames** of the utterance (`~60–100` frames), while `twin_text` changes only 1–3 segments (`~5%` of frames). Even a strong local `0.20` per-frame acoustic separation gives `l_twin - l_true ≈ 0.01`, which is **5× smaller than `--twin-margin 0.05`**!
  2. Consequently the hinge almost never saturates cleanly on the edited phone; `-l_twin` (un-detached!) pushes the loss of plain twins (`k, h, ð, z, t, s, r`—all core phones of `en, cs, it, sw, xh`!) *up across the entire utterance*.
  3. In `flat_v2`, `feat_mlp` warps plain phones nonlinearly (`FLAT-A2K`: plain FA drops to `.00`, while `en` degrades `.21 → .27`, `xh .32 → .39`, and `yo` caps jump `7 → 16`, `ACQ_READOUT.md:55, 62`). In `hybrid_v3`, `h(ðˤ) = core(ð) + gate * mod(ˤ)` shares `core(ð)` linearly with `h(ð)`, so corrupting `core(ð)` simultaneously degrades `ðˤ` (`.80/.77 → .53/.53` in `HYBRID-A2K`, `:141`).
  4. Minor: `row_flow_loss` uses `fbm=1` (`:152`) instead of `fbm=4` (high gradient variance), and `ʕ` is absent from default `--twin-pairs` (`:73`).
- **Concrete action:** Scale the margin per row by `changed_segments / total_segments` (e.g., `margin_i = 0.25 * n_changed_i / n_segs_i`, giving `~0.006–0.015` per row) OR compute `l_twin - l_true` only on frames with high `||z_true - z_twin||` (top-`k` frames where the text edit actually changed `z`!), and cap/regularize `l_twin` so plain-phone replay rows are never corrupted (e.g., include symmetric plain-phone donor rows in `contrast_rows`).

### CD3. Four Stacked Replay & Recipe Defects in `acquire.py` Explain Failure `(j)` (`A0` Degrades `sw`/`xh`)
- **Severity:** HIGH | **Confidence:** High (100% code-verified)
- **Exact lines:**
  1. **Unstratified replay subsample starves Xhosa to ~91 rows:** [acquire.py:248, 253-254](code/upbn/acquire.py#L248-L254) takes the first `3,000` rows of `r9pool7s` by uniform filename hash. Since `xh` is `348/11,412 = 3.05%` of `r9pool7s`, `acquire.py` keeps only **~91 Xhosa rows** (and `train.py:204` averages flow loss over *frames*, giving short `3.4 s` Swahili rows `3×` less gradient per row than `10.2 s` Italian/Yoruba rows, and Xhosa only ~1.5% of total frame weight!).
  2. **Silent `fbm=4` regression vs Wave-1 winner `fbm=1`:** [acquire.py:78](code/upbn/acquire.py#L78) defaults to `--flow-batch-multiplier 4`, which [run_acq_train.sh:30-34](code/experiments_r9/acq/run_acq_train.sh#L30-L34) never overrides—even though `W1-DROPFBM` (`fbm=4`) lost to `W1-DROP` (`fbm=1`) by `+.034` PER (`WAVE1_READOUT.md:13-14`)!
  3. **2× replay exposure in `A0` + cold AdamW + raw weights:** [acquire.py:53, 348, 423](code/upbn/acquire.py#L53-L423) forks from `raw` weights, throws away Adam second moments, runs `lr_encoder=2e-4` constant while freezing layers `4-7, 16-23, flow_net`, and [run_acq_eval.sh:16-18](code/experiments_r9/acq/run_acq_eval.sh#L16-L18) evaluates **raw** weights (never `--weights ema`).
  4. **Prompt assignment after truncation:** [acquire.py:254, 261](code/upbn/acquire.py#L254-L261) slices to 3,000 rows *before* `assign_independent_prompts`, dropping Italian reader speakers left with a singleton row.
- **Concrete action:** (a) Replace uniform replay slicing/sampling with **per-language stratified sampling** (`max_replay_rows` split equally per language, or draw balanced languages per batch in `acquire.py:368-377`), (b) compute **per-row mean** flow loss (not frame-pooled) so `3.4 s` Swahili equals `10 s` Yoruba, (c) match parent's `--flow-batch-multiplier 1`, (d) fork from `--parent-weights ema` and evaluate `--weights ema` (or load parent's optimizer state when scope matches), and (e) run `assign_independent_prompts` *before* slicing.

### CD4. `hybrid_v3` Architectural Leaks Prevent Modifier Composition (`encoder.py`)
- **Severity:** HIGH | **Confidence:** High (100% code-verified)
- **Exact lines:** [encoder.py:131-138, 260-277](code/upbn/encoder.py#L131-L138)
  ```python
  self.modifier = nn.Parameter(torch.randn(self.n_mod, d) * 0.5)   # norm ≈ 8.0 for unseen ˤ!
  self.mod_gate = nn.Linear(d, self.n_mod)                          # core-dependent gating!
  self.inter_in = nn.Linear(v3.FEATURE_DIM, cfg.interaction_rank)   # sees modifier bits too!
  ...
  if self.training and self.cfg.interaction_dropout > 0:
      keep = (torch.rand(inter.shape[:2], device=inter.device) >= self.cfg.interaction_dropout).to(inter.dtype)
      inter = inter * keep[..., None]                               # still unscaled by 1/(1-p)!
  ```
- **Why this hurts `A2X` (`ðˤ`) composition:**
  1. An unseen modifier (`ˤ`) starts with huge random Gaussian norm (`0.5 * sqrt(256) ≈ 8.0`), overwhelming `core` inside `front_norm` (`:272`).
  2. `inter_in` takes all `v3.FEATURE_DIM` bits (including modifiers) and is active 70% of training steps, letting `inter` memorize per-segment `(z, ˤ)` / `(s, ˤ)` shortcuts instead of forcing the shared additive `modifier[ˤ]` vector to work across bases.
  3. `mod_gate(core)` can selectively open `ˤ` on alveolar sibilants/stops (`z, s, t`) and partially close on dental `ð`.
  4. `front_norm → ctx_blocks (2 nonlinear ConvNeXt blocks) → out_norm → out_proj → L2-sphere normalization` (`:272-277`) breaks linear additivity before the backbone sees the embedding.
- **Concrete action:** In `hybrid_v4` (next parent retrain): zero/small-init `modifier` (`std=0.02`), feed **only non-modifier features** into `inter_in` (so modifiers *cannot* leak into the non-additive residual), fix inverted dropout `/(1 - p)`, and inject modifiers *after* `ctx_blocks` (or make `mod_gate` a per-modifier scalar, not `core`-dependent).

### CD5. `train_repa.py` Still Advances Global CPU RNG Before Encoder Init (Breaking `ZEROCHECK`), Leaks 300M Teacher in VRAM, and Keeps `ScaledLinear` Crawling
- **Severity:** HIGH | **Confidence:** High (100% code-verified)
- **Exact lines:** [train_repa.py:57-65, 131-138, 146-147, 228, 254](code/upbn/train_repa.py#L131-L147) vs [train.py:294, 304, 347](code/upbn/train.py#L294-L347)
- **Defects remaining after the E5 clipping fix:**
  1. **Guaranteed `ZEROCHECK` false failure:** `train.py:294` seeds CPU RNG, `:304` calls `make_model()`, where `train_repa.py:133` instantiates `ScaledLinear` (`nn.Linear` + `nn.init.normal_`), **advancing the global CPU RNG before `UPBEncoder.build_for_corpus()` runs at `train.py:347`**! Thus `W3R-ZERO` initializes `enc` differently from `W1-DROP`, guaranteeing `zero_compare.py` returns `DIFFERENT` and needlessly launching a full 4K-step `W3R-ZERO` training run!
  2. **300M `Wav2Vec2Model` teacher never freed from CUDA (`:146-147`)** and **`STATE["captured"]` autograd tensor never cleared (`:137, 228`)**, wasting GPU memory on already crowded machines; `cache_audio_rows` also runs the teacher on `dev` and `host` splits (`:149-152`) whose `repa` targets are never used (`:227` requires `torch.is_grad_enabled()`).
  3. **`ScaledLinear(gain=50)` + `clip(head, 1.0)` under AdamW (`:59-65, 254`):** Because `gain` cancels in cosine similarity, `ScaledLinear` only achieves a larger relative step while `||W|| ≈ 0.0004`; once `||W||` grows to normal scale (`~0.02`), `repa_proj` crawls at `lr_backbone = 1e-5` (50× slower than intended).
- **Concrete action:** Save/restore CPU RNG around `ScaledLinear` init (or replace `ScaledLinear` with plain `nn.Linear` in its own optimizer group at `lr_encoder`), `del STATE["teacher"]; torch.cuda.empty_cache()` after `train` caching (skip `dev`/`host` teacher passes), clear `STATE["captured"] = None` right after computing `repa`, and do NOT run `W3R-ZERO-TRAIN` if `ZEROCHECK` fails purely on initial `cpe` weights!

### CD6. `host_hostvoice` and `host_kabvoice` Evaluate Kabyle Phones Under Host `lang_id` (`cs/en/it`) on Raw Weights & Single Seed
- **Severity:** HIGH | **Confidence:** High (100% code-verified)
- **Exact lines:** [run_acq_eval.sh:18, 28-33](code/experiments_r9/acq/run_acq_eval.sh#L18-L33); [acq_panels.py:21](code/experiments_r9/acq/acq_panels.py#L21); [acq_readout.py:66](code/experiments_r9/acq/acq_readout.py#L66)
- **Why it invalidates the host-reuse verdict:** `run_acq_eval.sh:18` hardcodes `--seed 11 --lang-mode true` (and raw weights). During acquisition, `q` was only ever seen with `lang_id = kab` (60%) or `null` (40%)—never `cs/en/it`. Evaluating `host_kabvoice` with `lang_id = cs/en/it` collapsed `FLAT-A2L @4K` from `.54` (in-donor) to **`.10`** even *with* a Kabyle voice (`ACQ_READOUT.md:175`). Yet `acq_readout.py:66` sets `decides = True` without checking whether the `host_kabvoice` ceiling is even non-trivial!
- **Concrete action:** Add `--lang-mode null` (and a pure voice-swap panel: `kab_eval` text + host voice) to `run_acq_eval.sh`, switch to per-item seeding, and gate `acq_readout.py` host-reuse verdicts on `host_kabvoice` (or `kab_text + kab_voice`) exceeding `.40`.

---

## 3. RISKS (Unproven, Underpowered, or Open — Ordered by Severity)

### R1. Kabyle Acquisition Ceiling (`q|k = .54–.62` vs `.97`) Is Likely Scope-Limited (Layers `16–23` + `flow_net` Frozen)
- **Confidence:** High | **Evidence:** [ACQ_READOUT.md:143, 168-169](upb/ACQ_READOUT.md#L143-L169), [acquire.py:68, 314-320](code/upbn/acquire.py#L314-L320), [NEXT_20261209_campaign_R9.md:147-149](upb/NEXT_20261209_campaign_R9.md#L147-L149).
- **Analysis (Q8):** Because `A4` (`joint`) was only run with broken `--dh-weight 1.0`, **no clean run has ever unfrozen layers `16–23` or `flow_net`**—precisely where `grad_conflict.py` found the donor gradient energy (`0, 13–23` + `flow_net`). `A2L` forced `layers 0–3, 8–15` to approximate a uvular stop burst through a frozen acoustic head.
- **Cheapest test:** Run `A4_clean` (`joint`, `dh=0, twin=0`, `fbm=1`, stratified replay, EMA weights, 2K steps) or `A6_flow` (`0, 13-23 + out_norm + flow_net + out_eos`, 2K steps) on `W2T-FLAT` EMA.

### R2. Severe Statistical Underpowering & Single-Seed Correlation in Kabyle Screening Cells (Q7)
- **Confidence:** High | **Evidence:** [ACQ_READOUT.md:11, 149, 171, 205](upb/ACQ_READOUT.md#L11-L205), [run_acq_eval.sh:18](code/experiments_r9/acq/run_acq_eval.sh#L18).
- **Exact binomial 95% Wilson CIs (ignoring additional shared-seed-11 correlation):**
  - `sˤ|s` (`n=9` marked): `.44` has 95% CI `[.19, .73]` (1 token = `±.11`). **Unusable for arm ranking.**
  - `ħ|h` plain (`n=13`): `.61` `[.36, .82]` vs `.31` `[.13, .58]` ($p=0.24$, noise!).
  - `zˤ|z` (`n=19`): `.68` `[.46, .85]` vs `.74` `[.51, .88]` (1 token difference).
  - `ðˤ|ð` (`n=30` final, `17` medial): `3/30 (.10)` vs `7/30 (.23)` is $p=0.30$; `3/17 (.18)` vs `5/17 (.29)` is $p=0.69$.
  - `q|k` (`n=72`): `39/72 (.54)` vs `45/72 (.62)` is $p=0.40$ (only `1K → 4K` is statistically decisive, $p < 10^{-7}$).
- **Concrete action:** Switch `eval_upb_native.py` to deterministic per-item seeding (`sha256(f"{seed}|{filename}")`) and evaluate promising arms over **4 per-item seeds** (quadrupling effective token counts in `ðˤ`, `zˤ`, `ħ|h`, and `host` pairs), reporting exact paired McNemar / cluster-bootstrap CIs in `acq_table.py`.

### R3. High Plain-Twin False Alarms on `ħ|h` (`.31–.61`) Have an Undiagnosed Codec/Data Split (Q8)
- **Confidence:** Medium-High | **Evidence:** [ACQ_READOUT.md:13, 17, 55, 141, 168-169](upb/ACQ_READOUT.md#L13-L169), [STIT_CAPABILITY_MATRIX.md:23, 27](upb/STIT_CAPABILITY_MATRIX.md#L23-L27).
- **Analysis:** Even untouched parents trigger `ħ|h` plain FA at `.61` (`FLAT-P`) / `.31` (`HYBRID-P`), while `FLAT-A2K` dropped it to `.00`. Two causes are confounded: (1) Mimi codec frication distortion on glottal `h` crossing the L12 probe hyperplane, and (2) scarcity of plain `h` in Kabyle training rows leaving the parent's harsh/breathy `h` uncalibrated.
- **Cheapest test (5 min CPU):** Run `kab_probe_score.py` on **Mimi codec-reconstructed real Kabyle `h` tokens** (and count `h` vs `ħ` in `kab_train.jsonl`). If codec-reconstructed real `h` stays `≤ .10`, it is a model/scarcity issue; if it jumps to `.40+`, the `ħ|h` probe is invalid on Mimi audio.

### R4. Xhosa 29% Content Loss at `cfg=1` and the `.08` `cfg 1 vs cfg 2` Gap Are Undiagnosed (Q8)
- **Confidence:** High | **Evidence:** [EOS_INVESTIGATION.md:430, 441-456](upb/EOS_INVESTIGATION.md#L430-L456), [WAVE2_READOUT.md:12-15, 67](upb/WAVE2_READOUT.md#L12-L67), [train.py:185-186](code/upbn/train.py#L185-L186), [phonetics_v2.py:8-9](code/upbn/phonetics_v2.py#L8-L9).
- **Analysis:**
  - **Xhosa `cfg=1` deletions (29%):** Item `1398…` has **70 reference phones** (~75–85 UPB segments + ~60 voice frames ≈ 140 prefix tokens, well beyond Pocket's ~50-token BPE comfort zone) and loses 62–68/70 phones at `cfg=1` and 31–39/70 at `cfg=2`. Coupled with clicks absent from the English parent, weak unguided attention at `cfg=1` skips/drops long prefixes.
  - **`cfg 1 vs cfg 2` gap (`.08–.09` vs English parent's `.027`):** UPB sequences are 2–3× longer than BPE and newly learned from scratch; under `text_dropout=0.2` × `voice_dropout=0.2`, both are dropped simultaneously only **4%** of the time, while `cfg=1` receives unamplified cross-attention to a freshly attached prefix encoder.
- **Cheapest tests:** (1) **0 GPU (5 min CPU):** Correlate existing `zipa_per_W2-FLAT` per-item deletion rate at `cfg=1` and `cfg=2` against (a) `segment_length`, (b) prompt RMS level, and (c) click density (`ǀ, ǃ, ǁ, ᵑ`). (2) **15 min GPU:** Sweep `cfg ∈ {1.0, 1.5, 2.0, 2.5}` and `out_gain` scaling `{1.0, 1.25, 1.5}` on Xhosa + English to test whether prefix norm / attention sharpness closes the `cfg 1` gap.

### R5. `W2T` Unverified Edges: Remaining `7/240` Caps, Consonant-Final Trim Safety, and `EOSPROMPT` / `EOSTEMP` Reading Criteria (Q5)
- **Confidence:** High | **Evidence:** [EOS_INVESTIGATION.md:148-157, 361-376, 418-456](upb/EOS_INVESTIGATION.md#L148-L456), [build_prompt_plan.py:49-100](code/experiments_r9/eos/build_prompt_plan.py#L49-L100), [build_temp_plan.py:38-44](code/experiments_r9/eos/build_temp_plan.py#L38-L44).
- **What is still unverified on `W2T`:** (1) Whether the remaining `7/240` Yoruba caps still sit on quiet prompts `H1, H3, H4, H5` (check existing `EOSSEED-W2T` records on CPU!); (2) consonant-final truncation (`EOS_INVESTIGATION.md:151` had only 30 fricatives and 21 stops; audit `W2T` English/Czech final-stop/fricative recall via `stit.ctc_tail` / `tail_missing`); (3) whether `W2T` + **prompt normalization** drives caps to `0/240`.
- **What to read `EOSPROMPT-FLAT` and `EOSTEMP-FLAT` for:**
  - **`EOSPROMPT-FLAT`:** Separate `norm` (gain only) vs `trim` (lead-silence only) vs `trim+norm` on **both** rescue (`H1, H3, H4, H5`) and induction (`gain-15` on `N1, N3, N5, I1`); inspect `diag/prompt_latents.jsonl` (`norm_mean`, `mean_abs`) to prove whether Mimi latents shift strongly with ±15 dB gain; **mandatory safety checks:** speaker similarity (`spk_sim`), output RMS level, and premature-stop rate (if `+15 dB` amplifies room noise and changes voice identity, normalize active speech only with a noise-floor cap).
  - **`EOSTEMP-FLAT`:** Read `s=0.0` (does cap rate hit 100% after `c`, proving zero deterministic EOS drift in the attractor?), read **English separately from noisy Yoruba** (since `content_frames.py:56` accepts `content_error ≤ 0.6`), and for `s=1.5, 2.0` read **`continuation.py` class + tail peak dBFS** (ensuring higher tail noise does not trigger EOS by emitting an audible pop/grunt/syllable right before stopping!).

### R6. `W3R-REPA` Screen Risks Another False-Tie on Aggregate PER (Q6)
- **Confidence:** High | **Evidence:** [queue_repa.py:11, 21-22, 34](code/experiments_r9/v2/queue_repa.py#L11-L34), [NEXT_20261209_campaign_R9.md:206-216, 235-237](upb/NEXT_20261209_campaign_R9.md#L206-L237).
- **Why aggregate `cfg=2` PER at 2K/4K on `mls23clean` will likely tie:** On `W1-DROP`, ZIPA PER is already at or below real-speech floor in `it/sw/xh` (`.19/.16/.27` vs `.25/.23/.30`), leaving almost no headroom for a `≥ .02` aggregate gain—and the registered XLS-R PER is circular with the teacher.
- **Decisive readouts to run on the already-training `W3R-REPA` vs `W3R-SHUF` checkpoints (mostly CPU / cheap):**
  1. **Early convergence curve (step 500 & 1,000 EMA, ZIPA + OmniASR):** REPA's main proven literature effect is 2–4× faster phonetic convergence—`queue_repa.py:34` skips steps 500 and 1,000 completely!
  2. **`cfg 1` vs `cfg 2` gap & Xhosa `cfg 1` deletion rate (ZIPA):** Better layer-12 phonetic grounding should shrink the `.08` guidance gap and 29% Xhosa `cfg=1` deletions.
  3. **Unseen diphone recall & calibrated affricates (`secondary_outcomes.py` on ZIPA + raw XLS-R) + linear-probe phonetic/speaker ratio at layer 12:** Because `teacher_frames` is per-utterance mean/variance normalized (`train_repa.py:74`), measure whether layer-12 hidden states become **more phonetically separable and less speaker-clustered** than `W3R-SHUF` (directly testing whether REPA helps voice independence!).
  4. **Downstream Kabyle acquisition speed (if 1–3 are positive):** Does a REPA-grounded parent acquire Kabyle `q|k` faster or with better cross-voice transfer than `W3R-SHUF`?

---

## 4. AGREEMENTS (Verified Strong Work Tonight)

- **AG1 — Causal noise intervention (`EOS_INVESTIGATION.md` §9–10):** Textbook causal neuroscience on a TTS model. The exact identity check (`14/14`), necessity (`A` without draw `w-1` → cap), sufficiency (`B` + draw `w-1` → stop at `132`), frame-for-frame shift (`+7 / +15 / -7`), and early-copy eligibility test (`24..29` → no early stop) cleanly establish the two-stage mechanism (*content eligibility → single-draw noise trigger out of a silence region*). Your prompt self-correction in §10 (`pairwise L2 = 0.14–0.26`, not identical) is exemplary.
- **AG2 — Factorial stage S1 (`EOS_INVESTIGATION.md` §13) & Original-Parent control (§12):** Proving `55/60` vs `5/60` prompt control (completely overturning text-bound assumptions) and proving `0/240` caps with `21–26` distinct stop frames on the unmodified English parent (isolating the defect to our training) are decisive, durable findings.
- **AG3 — Honest empirical refutation of my own E2 mechanism (`EOS_INVESTIGATION.md` §7):** Testing `inter_out * 0.7` on `W2-HYBRID` raw (`19/60 en, 26/60 yo` vs `20/60, 25/60`) cleanly falsified my hypothesis that unscaled dropout caused the raw-weight cap spike. *(To diagnose the true cause of `W2-HYBRID` raw vs EMA caps, swap `encoder` EMA + `backbone` raw vs `encoder` raw + `backbone` EMA in 5 min GPU—testing whether `hybrid_v3`'s constant-LR `lr_encoder=5e-4` stochastic residual bouncing or the backbone drives it.)*
- **AG4 — Withdrawing the false Xhosa truncation verdict (`EOS_INVESTIGATION.md` §17):** Checking `W2-FLAT` on the exact same Xhosa item (`68/62` vs `68/67` deletions) prevented a false negative against `W2T` and uncovered the real Xhosa `cfg=1` content-loss bug.
- **AG5 — Confirmed dose curve for Kabyle `q|k` (`ACQ_READOUT.md:145, 172`):** Moving `q|k` from `.07/.17` (1K) to `.54/.62` (4K) with `.03/.06` plain FA ($p < 10^{-7}$) proves the UPB-native backbone *can* acquire a brand-new uvular stop without catastrophic forgetting.

---

## 5. NEW IDEAS (Targeted Mechanisms for Compositionality, Voice Independence, Retention & EOS)

1. **Zero-Training 2×2 Factor Decomposition of Host Reuse (`kab_text`/`host_text` × `kab_voice`/`host_voice` × `lang=true`/`null`/`kab` × level-normalized prompts):** 15 minutes of inference on existing `HYBRID-A2L @4K` immediately tells you how much of the `.54 → .10 → .03` drop is `lang_film.w[kab]`, host-text context, prompt level, or true voice-prompt gating—before spending a single GPU-hour on new invariance trainers.
2. **Asymmetric Donor Dropout (`voice_dropout=0.75, lang_dropout=1.0`, freeze `lang_film.w[kab]=0`) for Voice Independence:** Apply heavy voice/language dropout **only to donor rows** while keeping replay rows at `0.2`. This breaks the 100% spurious correlation between `(Kabyle voice, lang=kab)` and `(q, ðˤ, zˤ, ħ, ʕ)` using the backbone's already-working CFG unconditional-voice path—zero fragile auxiliary losses, zero risk of `1/||d||` gradient explosion.
3. **Post-ConvNeXt Modifier Injection + Modifier-Excluded `inter` + Training-Only Articulatory Feature Head (`hybrid_v4`):** To make `ð + ˤ → ðˤ` actually compose: (a) strip modifier bits from `inter_in` so modifiers *cannot* be memorized per-segment; (b) inject small-init `modifier` vectors *after* `ctx_blocks` with a base-independent scalar gate; (c) add a cheap training-only linear head on backbone layer 12 predicting the target frame's UPB articulatory features (forcing the backbone's internal phonetic space to stay factorized by feature rather than atomic prototypes).
4. **Per-Row Normalized Flow & EOS Loss + Serving-Time Active-Speech Prompt Normalization (`-21.5 dBFS`, lead silence trimmed):** Replacing frame-pooled `flow_loss` and `eos_loss` (`train.py:199, 204`) with per-row means fixes Swahili's 3× duration under-weighting and long-row EOS dilution simultaneously; normalizing prompt RMS + trimming leading silence in the serving/training prompt loader removes the prompt-level stopping failure *and* eliminates a major confound in cross-voice reuse.
5. **Top-`k` Active-Frame Twin Margin:** Instead of averaging `l_twin - l_true` over 80 mostly unchanged frames, select the top `K = max(4, 3 * n_changed)` frames with largest `||z_true - z_twin||` and apply the hinge margin (`0.05`) *only* on those active frames (with `l_twin` clamped or paired with plain-twin donor rows). That targets the exact phone frames without corrupting the rest of the utterance.

---

## 6. Prioritised 24-Hour Experiment Plan (2 Machines × 24 GPU-h = 48 GPU-h)

### Immediate Process Rules (Before Starting)
- **Strict 1 active GPU job per machine** (eliminates the 3.6× contention slowdown and timeouts; CPU scorers/ZIPA/OmniASR run freely in parallel).
- **Cut immediately from queues:** `R9b-EOSFACT-FLAT-S2/S3`, all remaining legacy `R9-RECOVER-*` / `CFGSWEEP` / `LISTEN-RECOVERY`, all `ACQ-*-SENT-*` sentinels, `W2-ATOMIC/SHUF-EVAL-FINAL-RAW`, `ACQ-*-A3/A4` (broken `dh`), and `W3R-ZERO-TRAIN` (if triggered solely by CD5's RNG init shift).

| Priority | Experiment & Machine | Budget | Hypothesis | Control | Falsification Criterion |
|---:|---|---:|---|---|---|
| **0 (CPU)** | **Audit & Patch Bundle** (`acquire.py` CD1–CD3 + `fbm=1` + stratified replay + per-row loss + EMA defaults; `eval_upb_native.py` per-item seeding; verify `A2K/A3/A4` `config.json` SHAs; check `W2-FLAT` vs `W1-DROP` on matched 12 Xhosa rows + Xhosa deletion vs `segment_length`/clicks; check `W2T` remaining `7/240` caps vs prompt level; run `kab_probe` on Mimi-reconstructed real `h`; run `analogy.py` emphatic pairs on `A2X`; print `ʕ\|ʁ` in `acq_table.py`). | CPU only (~1.5 h wall) | Bugs CD1–CD6, scope/length confounds, and probe/codec shifts explain overnight anomalies. | Existing logs & real Mimi-reconstructed audio. | If Mimi real `h` FA `≤ .10`, `ħ\|h` FA is model-driven; if Xhosa deletions are flat across `segment_length`, length cliff is falsified; if `analogy.py` fails on `HYBRID-A2X`, encoder itself failed to compose `ðˤ`. |
| **1 (A)** | **Finish `R9b-EOSPROMPT-FLAT` + `R9b-EOSTEMP-FLAT` + `W2T` Yoruba Content Check (`OmniASR` + `ctc_tail`) + `HYBRID` raw/EMA encoder-vs-backbone swap.** | **~3.5 GPU-h** (Machine A) | (a) Quiet prompt gain/lead-silence causally causes caps via Mimi latent shift; (b) `s=0` noise causes 100% caps after `c`; (c) `W2T` preserves Yoruba & consonant-final content; (d) `HYBRID` raw caps sit in `enc` vs `backbone`. | Original prompts (`EOSPROMPT`), `s=1.0` (`EOSTEMP`), `W2-FLAT` (`OmniASR`/ZIPA), unswapped raw/EMA. | (a) `norm` & `trim` fail to cut `H1/H3/H4/H5` caps below `6/12` or `gain-15` fails to induce caps on `N1/N3/N5/I1`; (b) `s=0` still stops `>25%` of items; (c) `W2T` worsens Yoruba OmniASR CER by `>+.03` or cuts English/Czech final stops; (d) `enc`-EMA + `bb`-raw still caps `>15/60` on English. |
| **2 (B)** | **2×2 Host-Reuse Factor Decomposition on Existing `HYBRID-A2L @4K` & `FLAT-A2L @4K`** (`kab_text`/`host_text` × `kab_voice`/`host_voice` × `lang=true/null/kab` × level-matched prompts, 2 per-item seeds) + **finish `W2-SHUF` EMA eval**. | **~2.5 GPU-h** (Machine B) | The `.54 → .10 → .03` drop on `host_kabvoice`/`host_hostvoice` is driven by `lang_film.w[kab]` and/or host-text context, not solely voice-prompt gating. | In-donor `kab_text + kab_voice + lang=kab` (`.54/.62`) and untouched parent floor. | If `kab_text + host_voice + lang=kab` drops `q\|k` from `.54/.62` to `<.15` while `host_text + kab_voice + lang=null` recovers `>.40`, voice-prompt gating is the true bottleneck; if `kab_text + host_voice` stays `>.40`, the issue was `lang_id`/host-text context! |
| **3 (A)** | **Decisive `W3R-REPA` vs `W3R-SHUF` Readout (on already-finished trainings):** Evaluate steps **500, 1000, 2000, 4000 EMA** with **ZIPA + OmniASR** + `cfg 1` Xhosa deletion audit + layer-12 linear phonetic/speaker probe. | **~3.0 GPU-h** (Machine A, eval only) | Sub-frame SSL grounding accelerates convergence (500–1K), shrinks the `cfg 1–cfg 2` gap & Xhosa `cfg=1` deletions, and increases layer-12 phonetic/speaker invariance even if 4K `cfg=2` PER ties. | `W3R-SHUF` (matched time-shuffled teacher) and `W1-DROP` (no-SSL). | REPA fails to beat SHUF on ZIPA at steps 500–1000 (`< .015`), fails to reduce `cfg=1` Xhosa deletions (`< 3 pp`), and shows no higher layer-12 phonetic-to-speaker probe ratio → **park REPA cleanly**. |
| **4 (B)** | **Clean Acquisition Scope & Retention Fix Screen on `W2T-FLAT` EMA (3 arms, 2K steps, `fbm=1`, per-row loss, stratified replay, EMA eval, 4 per-item seeds):** **(i) `A0_fix`** (matched `4K` replay rows), **(ii) `A4_clean`** (`joint`, `dh=0, twin=0`), **(iii) `A6_flow`** (`0, 13-23 + out_norm + flow_net + out_eos`). | **~7.5 GPU-h** (Machine B) | (1) Fixing replay stratification + `fbm=1` + EMA eliminates `A0`'s `sw/xh` loss; (2) unfreezing `layers 16-23 + flow_net` pushes `q\|k` to `≥ .75` by 2K steps (beating `A2L @2K .38`). | `W2T-FLAT` EMA parent floor (`P`) and `A0_fix` (matched drift control). | (1) `A0_fix` still degrades `sw/xh` by `> +.02` PER; (2) `A4_clean` and `A6_flow` stay `≤ .45` on `q\|k` at 2K (falsifying scope as the bottleneck → revert to `4K` dose / LR `3e-5`). |
| **5 (A)** | **Voice-Independence Screen on Winning Scope from #4 (2K steps, `W2T-FLAT` EMA, 4 per-item seeds):** **(i) `VD75-LNULL`** (`voice_dropout=0.75, lang_dropout=1.0` on donor rows only, `lang_film.w[kab]=0` frozen), **(ii) `VD75 + TopK-Twin`** (fixed local active-frame twin margin, CD2 fix). | **~5.0 GPU-h** (Machine A) | Breaking the spurious `(kab_voice, lang=kab) ↔ q` correlation via asymmetric donor dropout achieves genuine cross-voice transfer (`kab_text + host_voice` and `host_text + host_voice`, `lang=null`) without hurting in-donor acquisition or preservation. | Plain winning-scope arm (`A4_clean` or `A6_flow` from #4, standard `vd=0.2`). | `VD75-LNULL` yields `host_voice q\|k < .20` (or `< +.15` over #4 control) while in-donor `q\|k ≥ .65`, OR degrades speaker cosine by `> .03` → falsifies dropout-only independence; triggers stage-2 fixed-cosine `Δh-INV` or voice-diversified rollout distillation. |
| **6 (A+B)** | **Decisive Compositional Test (Two-Part, Clean Architecture):** **(a) Machine B:** `W3A` encoder-only access holdout (`ɲ`) on frozen `W2T-FLAT` EMA backbone (`hybrid_v4` vs `flat_v2` vs `shuffled` vs `atomic_fixed`, 2K steps each, ~5 GPU-h); **(b) Machine A:** `A2X` (`ðˤ` held out) at **winning scope / 4K steps** (`hybrid_v4` modifier-excluded `inter` vs `flat_v2`, evaluated on 4 per-item seeds = `188` marked `ðˤ` tokens, ~6 GPU-h — requires `W2T-HYBRID` EMA parent retrain ~5 GPU-h first if `hybrid_v4` is tested end-to-end, else run `W2T-HYBRID` with `inter` frozen on `mod` lane). | **~11–16 GPU-h** (split A & B) | With matched `zˤ/sˤ ≥ .70` acquisition and no modifier-to-`inter` bypass, `hybrid` composes unseen `ðˤ` (`≥ .45` with FA `≤ .10`) and `ɲ` significantly above `flat_v2` and `shuffled`. | `flat_v2` and `hybrid_v3_shuffled` (matched steps, data, seed, frozen backbone in `W3A`). | Seen `zˤ/sˤ ≥ .70` and `analogy.py` passes, yet `hybrid` unseen `ðˤ` stays `≤ .25` (or within `.10` of `flat_v2` / `shuffled`) → falsifies encoder-only compositionality and proves **backbone-level compositional pressure** (auxiliary articulatory feature head / episodic LOCO) is mandatory. |
| **7 (Reserve)** | **Xhosa `cfg=1` Prefix-Gain / `W2T-HYBRID` Retrain with Per-Row EOS + Prompt Normalization (`r9pool7s` trimmed + level-normalized prompts).** | **~8–10 GPU-h** (remaining reserve) | Combining `W2T` target trim + prompt level normalization + per-row EOS drives caps to `≤ 1/240` on both `FLAT` and `HYBRID` and narrows `cfg=1` Xhosa deletions. | `W2T-FLAT` (`7/240` yo caps, `29%` xh cfg-1 deletions). | Caps do not drop below `5/240` or `xh` `cfg=1` deletions stay `≥ 25%` → isolates Xhosa `cfg=1` failure to prefix length/click data scarcity (requiring longer-context / new Xhosa data). |
