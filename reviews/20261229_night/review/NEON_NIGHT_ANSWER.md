Confirmed `END OF INPUT` marker; file count = 5 (`FILE 1: upstream D1/D3/D5 + bottom line`, `FILE 2: negatives audit counts + R1-R3 spec`, `FILE 3: R1 receipt`, `FILE 4: Arabic sec.d receipt`, `FILE 5: eosfix LAN prerequisites`). Read-only scientific review only — no edits, commands, launches, credential access, or GO granted.

---

## 0. Attack on Coordinator "Verified Facts" & Bundle Gaps

Before Q1–Q4, six claims in the opening summary do not survive audit against the 5 inlined files:

1. **Symmetric deployment is NOT established (`[UNVERIFIED]`).** Only `dgx1` is reported redeployed to `499618b4`; `dgx2` SHA, environment fingerprint, and vendored `pocket_tts` tree identity (`FILE 1 §8`) are absent, yet `FILE 5` requires symmetric SHA/env recording on *both* workers before queueing. Also `[UNVERIFIED]` whether `230.859/380 GPU-h` is the reconciled two-worker cumulative total or `dgx1` alone, and why Stage-0 battery runs pinned legacy bundle `e58f996` while `dgx1` is at `499618b4`.
2. **Stage -1 Amharic and KA-VEL2 receipts are not inlined (`[UNVERIFIED]`).** Taking the summary at face value reveals two red flags:
   - **Amharic:** `QW = 1 token` and `Q value UNFROZEN A1` mean the inventory is not schema-frozen; passing the `CH` gate does not make Amharic ready for training or evaluation (`[HYPOTHESIS]`).
   - **KA-VEL2 split-hygiene alarm:** The summary says *"staged FLEURS donor pool exhausted (461 rows; all 219 k' rows already used by KAVEL v1+v2)"* AND *"FLEURS `ka_ge` not in worker cache."* Standard FLEURS train splits are typically ~2–3k rows, whereas `dev`/`test` splits are ~300–600 rows (`[HYPOTHESIS]`). If those 461 rows came from a `dev`/`test` split or unreceipted subset, KAVEL v1+v2 may have trained on an evaluation split — audit the provenance of those 461 rows before using them as either donor or eval (`[UNVERIFIED]`).
3. **Arabic diag-ID accounting is missing 4 of 10 rows (`[MEASURED FACT]` gap in `FILE 4`).** `FILE 4` checks only 6 IDs (`2` in heldout: `24039826, 24052986`; `4` in neither: `25190608, 28272318, 32907365, 19532641`) for a 10-row pack. The other 4 rows are unaccounted for. Moreover, `FILE 4` checked `ar_train_full_written.jsonl`, **not** the actual training manifest `ar_donor/R1.jsonl` (`[UNVERIFIED]` byte-identity).
4. **Bundle omissions limit audit scope (`[UNVERIFIED]`).** The following referenced items are **absent** from the 5 files and cannot be verified here: `NEG-17`, the full `VALID NEGATIVE` table, `D10` (EMA vs raw), the `§13.43` exact GPU envelope, and any definition/preregistration of `fixed-Tv`.

---

## Q1 — Upstream Divergences (`D1 > D3 > D5`), Rejected Mechanisms, SEQTRIM, and Best Discriminator

### 1. Attack on the `D1 > D3 > D5` ranking
The ranking conflates **availability of prior UPB measurements** with **causal leverage on the current residual failure modes** (19.8% excess silence, 2.26% `caps8`), and collapses distinct endpoints onto one axis:

- **D3 is systematically under-ranked relative to D1 for `caps8`.** Look at the measured effect sizes in `FILE 1`:
  - Changing only `cfg=1 → cfg=2` on identical weights and identical untrimmed data moves caps from **54/100 → 1/100** (`[MEASURED FACT]`, `FILE 1 D3`).
  - At stop time, `logit_guided = +0.91` while `logit_cond = -6.14` (`[MEASURED FACT]`, `FILE 1 D3`). Since `out_eos` is affine (`[MEASURED FACT]`, `flow_lm.py:127`), `logit_guided(cfg=2) = 2·logit_cond − logit_null`, which algebraically implies **`logit_null = 2·(-6.14) − 0.91 = -13.19`** (`[MEASURED FACT]` arithmetic from reported logits).
  - **Consequence (`[HYPOTHESIS]` — directly testable at 0 GPU-h):** UPB's serving EOS works *only* by accidental extrapolation of two deeply negative logits. Once audio drifts into trailing silence, the unconditioned pass (`null`) sees silence resembling end-of-utterance; if `logit_null` rises faster than `2·logit_cond`, **`2·logit_cond − logit_null` goes *down* in silence**, actively suppressing EOS and trapping the decoder into Type-A silent-tail caps!
- **D1 cannot explain AR's residual EOS defects on its own.** `FILE 1 D1` reports donor AR was *already* built trimmed at speech-end + 0.15 s (median 0.13 s, p90 0.19 s, `[MEASURED FACT]`). Any residual AR excess silence or caps must come from replay-pool bleed (replay p90 = 1.03 s, `[MEASURED FACT]`), D3 (untrained guided EOS), or free-run drift (`TF→free AUC 1.000 → 0.639`, `[MEASURED FACT]`, S74-08) — not from AR's own targets.
- **D3 and D5 were never causally tested in UPB** (`[MEASURED FACT]`: no guided-EOS training run exists; no UPB-native `E-B` run exists). Ranking D1 #1 because SEQTRIM ran while D3/D5 didn't is lamppost bias. For **new pool construction**, D1 is #1 (cheap prevention); for **explaining/curing established checkpoints**, **D3 × free-run exposure bias (M1)** is at least co-equal with D1, and plausibly dominant for `caps8` (`[HYPOTHESIS]`).

### 2. Is SEQTRIM prevention being over-read vs the inconclusive cure?
**Yes — substantially over-read on four counts:**
1. **Pathology mismatch (`[MEASURED FACT]`):** SEQTRIM fixed a severe failure regime where **69–97%** of manifest rows had trails `>0.25 s`, producing **53/53 (100%) Type-A silent-tail caps** on PV (`FILE 1 D1`). Generalising that to the current checkpoints (replay pool 24.7% `>0.5 s`, AR already trimmed at 0.15 s, mixed silent/babble defects) over-extrapolates.
2. **Missing content/clipping readout (`[UNVERIFIED]`):** `FILE 1 D1` reports SEQTRIM only as *"PV caps 0 vs 5, DE intact"* — no excess-silence delta and no terminal-consonant clipping audit. Energy-based trimming (`speech_bounds` / energy-end) is explicitly uncalibrated for quiet terminal consonants (`[MEASURED FACT]`, `FILE 5`), and `§67` trimmed replay showed an **adverse point estimate on PT-premature** (`[MEASURED FACT]`, `FILE 1 D1`).
3. **Inconclusive cure was under-dosed, not a clean falsification (`[MEASURED FACT]`):** `§67` trimmed only the replay pool (leaving the PT donor untrimmed, `-1.62%` dose shift, loose `0.24 s` pad; `FILE 1 D1`, `FILE 2 §5.3`). You cannot both cite SEQTRIM as proving D1 is #1 and dismiss both-trimmed cure on the basis of `§67`.
4. **Wrong next D1 discriminator in `FILE 1`:** Testing *"cut every row incl. ≤0.25 s vs threshold rule"* shifts targets by **0–100 ms = 0–1.25 Mimi frames** (at 12.5 fps = 80 ms/frame), inside upstream's own `TRAIL_SEC = 0.20 s` allowance (`[MEASURED FACT]`), while maximizing quiet-coda clipping risk (`[HYPOTHESIS]`).

### 3. Are any rejected mechanisms (`min-frames`, `recurrent/FSM`, `threshold`) still live?
- **Threshold / `frames_after_eos` (D2):** **Dead as a standalone caps/silence cure** (`[MEASURED FACT]`, `§60/61` global `Δb ∈ [-4, +4]` falsified; upstream #347). **Marginally live in the opposite direction (`[HYPOTHESIS]`):** UPB keeps 0 frames after EOS at `-1.0` vs upstream's 1–3 frames at `-4.0` (`[MEASURED FACT]`, `FILE 1 D2`). If R1's PT `k=4` flip (`72.2%` final phones < 1 Mimi frame) reflects genuine acoustic clipping, `frames_after_eos = 0` could contribute to terminal release clipping (and threshold recalibration becomes live again *after* D3 fixes the guided logit).
- **Min-frames guard (D4):** **Dead for 19.8% silence and 2.26% `caps8`** (wrong sign, `[MEASURED FACT]`). **Not yet cleanly closed for empty-generation spikes (`[UNVERIFIED]`):** the 0-GPU `E-C` trace count of `<6-frame` crossings was never executed (`FILE 1 D4`), and Tamil-LoRA already showed 1–3 frame empty spikes. Run `E-C` on CPU to close it properly; never adopt `min-6` for caps/silence.
- **Recurrent / FSM / stateful progress tracking:** **STILL LIVE — prematurely dismissed (`[HYPOTHESIS]` + `[UNVERIFIED]` gaps).**
  - First, the frozen-probe/alignment negatives that motivated abandoning explicit progress trackers are incomplete (`NEG-25` used broad classes, not phone-level GEN heads; `NEG-31` G2a never ran; `FILE 2`).
  - Second, an inference-time external FSM/monitor conflicts with UPB's core architecture constraint (no extra inference-time modules), **but** *training-time* monotonic-cursor / stateful-completion supervision (including M2's `C` factor or explicit alignment-progress auxiliary losses) does **not** violate it. Until S0 measures whether the backbone actually maintains a monotonic attention cursor in free-run, we do not know whether the transformer can even track utterance completion without explicit progress supervision.

### 4. Single experiment that most discriminates D1 vs D3 vs on-manifold feedback (M0/M1) per GPU-hour
Split into the mandatory 0-GPU precondition and the single training discriminator:
- **0 GPU-h prerequisite (must precede training):** Per-frame decomposition of `logit_cond(t)`, `logit_null(t)`, and `logit_guided(t) = 2·logit_cond(t) − logit_null(t)` on existing free-run captures (capped vs late-silence vs on-time), **paired with** teacher-forced `logit_cond`/`logit_null` evaluated on those *same generated latents* vs ground-truth audio. This directly separates: (a) **D3 null-cancellation** (`logit_null` rising in silence suppresses `logit_guided`), (b) **M1 off-manifold drift** (`logit_cond` collapses on generated vs GT latents), and (c) **D1 silence delay** (clean crossing shifted by a silence offset).
- **Single highest-discriminating GPU training experiment per GPU-h:** **Matched `M0` (ordinary continuation) vs `D3-supervised` (BCE supervision directly on `out_eos(z_guided)` at `cfg=2`, NOT a parent-preserving anchor!)** on identical untrimmed data, parent `D3A3000`, 2 seeds, 300–500 steps (~1.5–3 GPU-h total).
  - **Why this discriminates better per GPU-h than running M1 first:** Running M1 while `out_eos(z_guided)` remains untrained is **confounded** (an M1 negative cannot distinguish "exposure bias isn't the bottleneck" from "serving still extrapolates `z_guided` outside the trained EOS manifold"). Conversely, if **D3-supervised** succeeds without rollouts, D3 is the primary fix; if **D3-supervised** fails in free-run while TF AUC stays ~1.0, it cleanly isolates **off-manifold free-run drift (M1)** as the causal bottleneck — and the trained `M0` control is already banked for M1 with zero wasted spend. (Note: `D3-supervised` requires paired `cond`+`null` forward passes on the supervised subset; keep weight/fraction matched and log compute overhead.)

---

## Q2 — Historical Negatives, R1/R2/R3 Warrants, and `k=2` vs `k=4` Premise

### 1. Missing items in the bundle (explicit `[UNVERIFIED]`)
- **`NEG-17` does not appear anywhere in FILES 1–5 (`[UNVERIFIED]`).** Neither does the full `VALID NEGATIVE` ledger table. Do not treat `NEG-17` or unlisted `VALID NEGATIVE` rows as reviewed by this pass.

### 2. Attack on R1 (`NEG-15` + `NEG-06`) and `k=2` vs `k=4`
**`k=2` (40 ms) is NOT defensible as a standalone closure, and the "zero-premature premise holds" conclusion in `FILE 3` is premature. The premise is INCONCLUSIVE / STILL OPEN for PT.** Five concrete defects:

1. **Resolution mismatch with Mimi (`[MEASURED FACT]`):** Mimi operates at 12.5 fps = **80 ms/frame**, while the recogniser operates at 50 Hz = **20 ms/frame**. Thus `k=2` (40 ms) is **0.5 Mimi frames**, and `k=4` (80 ms) is **1.0 Mimi frame**. Stopping 1 Mimi frame early can shave a final phone down to 40–60 ms (passing `k=2`, failing `k=4`, audibly clipped; `[HYPOTHESIS]`).
2. **Missing control rate at `k=4` (`[MEASURED FACT]` omission in `FILE 3`):** `FILE 3` leaves `k=1` and `k=4` **blank** for both PT and AR control bands! Without `PT complete (control)` at `k=4`, the `72.2%` (13/18) premature incomplete rate at `k=4` (and AR's `33.3%`, 10/30) is completely uninterpretable:
   - If PT control at `k=4` is ~15–30% incomplete vs premature 72.2%, **premature stops are genuinely clipping final phones** and the premise is **REOPENED**.
   - Only if PT control at `k=4` is also ~65–75% incomplete (natural short PT unstressed final vowels/codas) is `k=4` a phonological artifact.
3. **Even at `k=2`, PT premature is 2.5× worse than control — NOT "zero premature" (`[MEASURED FACT]`):** PT premature strict-incomplete = **4/18 = 22.2%** (Wilson95 `[0.090, 0.452]`) vs PT control = **7/80 = 8.75%** (`1 − 0.9125`; +13.5 pp excess). Setting the reopen gate at **≥50% of premature-band items** tests whether a *majority* of premature stops are truncated, NOT whether premature headroom is zero: at the upper CI bound (`45.2%` of 18 = 8 items = **8% of the 100-item PT panel**), premature truncation would exceed `caps8` (`2.26%`) by 3.5× yet still be declared "zero-premature holds"!
4. **R1(i) was not executed and spans were not recomputed (`[MEASURED FACT]`, `FILE 3`):** The `−13.9f` PT free-run offset (`FILE 2`) remains undiagnosed; `r1_strict_coverage.py` read existing `oracle_v1.json` without re-running the recogniser on stop-sliced audio (`[UNVERIFIED]` whether `oracle_v1.json` predates S69-04 or absorbs trailing silence into `end[L-1]`); 2/100 PT rows (`18+80=98`) and AR control `n` are unreported.
5. **Fastest resolution (0 GPU-h, <15 min):** Print `k=1,2,3,4` and final-phone duration distributions for **both premature and control bands** from existing `r1_strict_*.json`, execute R1(i) on stop-sliced audio, and have a human listen to the 13 PT premature wavs failing `k=4` (4 failing `k=2` + 9 failing `k=4` only).

### 3. Attack on R2 (`NEG-31` — G2a PT→AR frozen transfer)
- **Step 1 + Step 2 on existing captures (0 GPU-h): warranted**, because `NEG-28` was cited panel-wide despite G2a being `NOT_TESTED` (`[MEASURED FACT]`, `FILE 2`).
- **Three design flaws to fix before running R2:**
  1. **Confounded negative from transfer-only design:** Training a probe on PT (`FREECAP27`) and testing zero-shot on AR (`PT→AR`) cannot distinguish *"AR states lack completion signal"* from *"AR's completion direction differs from PT's."* Add an **in-panel AR→AR group-CV ceiling** alongside `PT→AR`.
  2. **Unclarified CFG/tap parity (`[UNVERIFIED]`):** Compare against BOTH `AR raw EOS logit (guided)` and `cond`, and test `[z_cond, z_null]` jointly — otherwise `NEG-28` and R2 conflate "backbone lacks signal" with "fixed `2·z_cond − z_null` projection destroys it."
  3. **Reject the `≤0.6 GPU-h` capture fallback:** Even a positive R2 cannot become a UPB serving controller (no external inference modules), so R2 is diagnostic-only. Do not spend GPU-h capturing AR taps if Step 1 finds them absent; record `NOT_TESTED-capture` and move on.

### 4. Attack on R3 (`NEG-25` — Phone-level GEN completeness head)
- **Warranted as 0-GPU CPU work, but CURRENTLY CONFOUNDED against acoustic shortcuts (`[HYPOTHESIS]`):**
  - Evaluating `full vs TRUNC25` (artificially truncated utterances) is trivially solvable by **acoustic finality cues** (abrupt mid-speech cutoff, terminal energy, absent prosodic deceleration/silence) without decoding linguistic phone completion! Clock/length baselines do not block acoustic-finality shortcuts.
  - **Required fix:** Add (a) an **acoustic-energy/prosody-only baseline**, and (b) **hard compositional negatives** — mid-utterance long pauses and **text-mismatch (`C=0, A=1`: full audio paired with longer target text)** — before interpreting `AUC ≥ 0.80` as linguistic completion decodability.
  - **Sample-size warning (`[MEASURED FACT]`):** `n = 45` paired items with a multi-feature head (`quantiles, tail-residual, argmax agreement, path margin`) over ~40+ phone classes trained on tiny GEN captures risks severe overfitting; report nested speaker-disjoint CV and feature-count sensitivity.

### 5. Premature `VALID NEGATIVE` / rejected-rerun closures visible in the excerpts
- **`NEG-06` ("zero premature headroom"):** Prematurely closed; reopened/inconclusive on PT per above.
- **`NEG-28` ("no frozen readout lifts; adaptation must change states"):** Over-generalized beyond PT (`NEG-31`), and never tested separate `(z_cond, z_null)` linear weights against the untrained `2·z_cond − z_null` CFG extrapolation (`[UNVERIFIED]`).
- **`FILE 2 §5.3` rejection of H1 both-trim rerun vs `FILE 1` D1:** Direct internal contradiction (`[MEASURED FACT]`): `§5.3` rejects the both-trimmed cure rerun citing `§67` (which only tested *replay-only* trim at `-1.62%` dose shift — invalid generalization beyond tested form), while `FILE 1` ranks D1 #1 and proposes an even weaker continuation dose-form test. Resolve this contradiction explicitly.

---

## Q3 — Stage-0 Execution (`Battery`, `S0 Parity`, `Arabic`)

### 1. `D3A3000 raw` + `D3b@3000-R1 EMA` + `D3A3000 EMA` preserve-panel baselines
- **Raw + EMA on `D3A3000`:** Justified **only** to close the raw-vs-EMA (`D10`, `[UNVERIFIED]` in bundle) sensitivity question and bridge historical `D3A3000 raw` diagnostics to EMA serving checkpoints — **provided** (a) per-run cost is modest (`[UNVERIFIED]`, GPU-h not stated), and (b) **≥3 seeds** are run (single-seed runaway variance is unrankable per `FILE 1 §7.5`, `[MEASURED FACT]`).
- **Two hard attacks on the queued battery:**
  1. **"Preserve-panel" vs registered EOS battery (`[UNVERIFIED]`):** `FILE 5` requires multi-language, `≥2` seeds, **`first-pause > 0.8 s`**, **`quiet terminal consonants`**, caps, and excess terminal silence. If the queued "preserve-panel" lacks the pause and quiet-coda slices, you are paying for 3 baselines on a legacy panel that will have to be re-run before M0/M1/M2.
  2. **Legacy bundle `e58f996` trace completeness (`[UNVERIFIED]`):** If `e58f996` does not save per-frame `logit_cond`, `logit_null`, and `logit_guided`, you are running 3 full baselines while missing the exact zero-extra-cost trace data needed for the D3 decomposition.

### 2. S0 parity via `FREECAP-PT` cloning (`without/with --attn`; wav hashes + EOS traces)
**This design as queued FAILS the binding S0 gate in `FILE 5` on three independent grounds:**

1. **Wrong baseline — fails to close `97/100` capture-vs-nocapture non-identity (`[MEASURED FACT]`):** Comparing `FREECAP without --attn` vs `FREECAP with --attn` tests *taps-only vs taps+attn*. It **omits** both `FILE 5` Gate (i) (`uninstalled/clean serving vs disarmed proxy`) and Gate (ii) (`armed vs uninstalled`). If the base `FREECAP` tap hooks already perturb 3/100 utterances, the paired comparison will report "100% identical" while the `97/100` bug remains wide open!
2. **Missing Gate (iii) — silent measurement corruption (`[MEASURED FACT]`):** Even **100% bit-exact wav-hash and EOS-trace parity proves ZERO about attention-weight correctness** if `--attn` runs as a side-channel recomputation! Because external `pocket_tts` SDPA internals (causal mask, RoPE, scale, GQA broadcast, pad mask, whether `k` includes current `q` / `kv_len`) are `[UNVERIFIED]` (`FILE 5`), `--attn` can leave audio untouched while logging completely corrupted attention matrices. **Gate (iii) — `max |(recomputed_w @ v) - real_sdpa_out| < 1e-3` across all 24 layers on ≥1 prefill + decode step, plus `kv_len` and `layout=[n_b, n_v, n_seg]` pinned via `cursor_contract` — is mandatory.**
3. **What happens if armed capture perturbs silently, and what metrics are required:**
   - *Mechanisms of silent forward perturbation (`[HYPOTHESIS]`):* switching from fused Flash/cuDNN SDPA to eager math SDPA (`~1e-4` rounding compounding autoregressively into EOS flips), touching CUDA/PyTorch RNG inside a hook (shifting flow-matching noise `ε`), or in-place mutation/aliasing of KV cache tensors.
   - *Why wav hashes alone are bad:* wav SHA-256 cannot distinguish a benign 1-LSB PCM difference from a chaotic trajectory divergence, nor pinpoint the first failing `(step, layer)`.
   - *Exact required metrics (3-way: `uninstalled` vs `disarmed` vs `armed`, `N ≥ 20`, fixed seeds):*
     - `max_t |z_diff| == 0.0` (disarmed vs uninstalled; and armed vs uninstalled if side-channel, else FAIL CLOSED and report first `(step, layer)` with `diff > 0`).
     - `max_t |eos_logit_diff| == 0.0` separately on `cond`, `null`, `guided`.
     - `100%` stop-frame identity (`N/N`) + wav SHA-256 + `max |wav_diff|`.
     - Median latency delta `< 1%` (disarmed vs uninstalled).
     - `max |(recomputed_w @ v) - real_sdpa_out| < 1e-3` across all 24 layers (prefill + decode).
   - Also flag: `FILE 5` notes the 4 `EOSFIX` modules still lack independent review (PROVISIONAL) — verify the cloned `FREECAP-PT` job actually runs `499618b4` code and not stale bundle scripts.

### 3. Arabic Arm-C drop and Arm-B pool-IPA plan
- **Arm-C drop:** Scientifically sound *if* the actual training manifest has zero stress marks, but **currently PROVISIONAL (`[UNVERIFIED]`)** because `FILE 4` checked `ar_train_full_written.jsonl`, not `ar_donor/R1.jsonl`, and did not verify whether the trainer reads `ipa` or `ipa_g2p`. Confirm both on CPU in <1 min before making the drop permanent.
- **Arm-B pool-IPA plan & powered A/B blockers (`[MEASURED FACT]` in `FILE 4`):**
  1. **No Arm A exists for new texts:** The gallery's undocumented Arabic frontend is still `UNKNOWN (S74-13)`, so a powered 30-row Arm-B vs Arm-A experiment is **currently unexecutable**.
  2. **Missing 4/10 diag IDs** must be audited against `ar_donor/R1.jsonl` (train) before citing zero leakage.
  3. **`prompt_ipa` analysis missed the false-negative bug (`[HYPOTHESIS]` from `FILE 4 §d.2`):** Stale/mismatched `prompt_ipa` does not only risk spurious skips — it **defeats the `prompt_ipa == ipa` same-text guard**, allowing target-text leakage into the voice prompt, and can alter which prompt `select_prompt` chooses from a candidate pool (indirect acoustic effect!).
  4. **`§d.4 zipa REF` floor is unrun (`[UNVERIFIED]`):** Do not spend GPU-h on a powered Arabic A/B until CPU `zipa` on human Arabic reference audio confirms zipa can actually resolve emphatics, pharyngeals, uvulars, vowel length, and gemination.

---

## Q4 — Ranked Next GPU Spends (149.1 GPU-h Remaining) & Single Kill Schema

**Mandatory 0-GPU CPU prerequisites (run in parallel with Stage 0, before launching Ranks 2–5):**
(a) D3 per-frame `cond/null/guided` EOS-logit decomposition on existing captures;
(b) R1 `k=4` control table + R1(i) stop-sliced trigger + 10-min human listen on 13 PT premature wavs;
(c) `E-C` `<6-frame` crossing count;
(d) R2 Step 1/2 (0-GPU only, with AR→AR ceiling) & R3 (0-GPU only, with acoustic-only + `C=0, A=1` text-mismatch controls);
(e) Fix S0 to full 3-way + 24-layer SDPA fidelity gate & close `dgx2` symmetric deployment;
(f) Arabic CPU checks (`ar_donor/R1.jsonl`, `ipa` vs `ipa_g2p`, 4 missing diag IDs, S74-13 frontend trace, `§d.4 zipa REF`).

### Ranked GPU Spend Order (post Stage-0 battery & valid S0)

1. **`E-B end_on_pause` serving A/B (D5)** — *~0.2–0.5 GPU-h, inference-only, ready immediately.*
   - Highest closure-per-GPU-hour before any training: settles whether 5 s mid-word prompt cuts pollute the evaluation battery (onset/bursts or caps) before spending training budget against it. Zero trainer risk, zero review bottleneck.
2. **`D3` guided-EOS *supervised* continuation vs shared `M0` control** — *~1.5–3.0 GPU-h (2 seeds, 300–500 steps on `D3A3000`, gated on 0-GPU `cond/null/guided` decomposition).*
   - **Critical wording attack:** Q4 says *"guided-EOS **anchor** (D3)."* **Do NOT run a parent-only guided-EOS anchor as a cure** — anchoring to a parent that already has 19.8% silence and 2.26% `caps8` preserves the parent's bad EOS (`[HYPOTHESIS]`). Run **supervised BCE loss on `out_eos(z_guided)` at `cfg=2`** (with optional parent anchor only for non-EOS retention). Banks the `M0` control for Rank 3 and removes the D3 confound before M1.
3. **`M0/M1` on-manifold flow-feedback** — *~2–4 GPU-h incremental (reusing `M0` from Rank 2; 2 seeds, matched parent/data/steps).*
   - Directly attacks the measured `1.000 → 0.639` TF→free AUC collapse (`[MEASURED FACT]`, S74-08), but **blocked** until (i) torch rollout port is written + independently reviewed (`FILE 5`), (ii) S0 is valid, and (iii) D3 decomposition/experiment clarifies whether free-run drift or untrained CFG extrapolation is primary. (If M1's port + review finishes quickly, run `M0`, `D3-supervised`, and `M1` as one matched 3-arm parallel block across `dgx1`/`dgx2`.)
4. **`Arabic powered A/B` — HOLD / GATED** — *~0.5–1.5 GPU-h inference once unblocked.*
   - High Track-S value, low cost, **strictly blocked** until S74-13 (Arm A identity), `§d.4 zipa REF` floor, `ar_donor/R1.jsonl` parity, and 10/10 diag-ID accounting close on CPU.
5. **`fixed-Tv` — HOLD / UNVERIFIED (last)** — *cost/spec absent from bundle (`[UNVERIFIED]`).*
   - Cannot authorize GPU spend on an item with no specification, hypothesis, or baseline in the review bundle (and note `FILE 1 D6` indicates UPB already trains and serves at fixed 5.0 s).
6. **`trimmed-target continuation dose-form test (D1)` — KILL OUTRIGHT** (schema below).

### Kill Schema (Single Item Killed Outright)

```yaml
kill_item: "D1 trimmed-target continuation dose-form test (upstream-strength <=0.25s vs >0.25s threshold rule)"
status: KILL_OUTRIGHT
reasons:
  - sub_frame_dose: "Trimming <=0.25s trails with 0.15-0.20s pad shifts endpoints by 0-100 ms (0-1.25 Mimi frames at 12.5 fps), inside upstream's own 0.20s TRAIL_SEC allowance [MEASURED FACT]."
  - wrong_regime: "Prevention is already supported by 3-seed SEQTRIM [MEASURED FACT]; apply safe trimming at pool-build time for new pools rather than spending GPU-h tuning a continuation threshold."
  - prior_rejection_and_harm: "FILE 2 §5.3 already rejected an H1 continuation rerun, and §67 showed an adverse PT-premature point [MEASURED FACT]; aggressive energy trimming of <=0.25s tails with uncalibrated energy thresholds (FILE 5) risks clipping quiet terminal consonants and worsening PT's R1(ii) k=4 short-coda regime [HYPOTHESIS]."
reopen_only_if: "D3-supervised AND M1 both fail to close Type-A silent-tail excess silence AND coda-safe (aligned/human-verified, not raw energy) trimming is ready — then test both-trimmed (donor+replay) vs verbatim, never <=0.25s vs >0.25s."
```

---

## Verdicts

- **Q1 Verdict (`REVISE RANKING & DISCRIMINATOR`):** Reject the naive `D1 > D3 > D5` ordering for established checkpoints (D3's `cfg=1 → cfg=2` 54→1 cap swing and `2·logit_cond − logit_null` null-cancellation hypothesis make D3 at least co-equal with D1 for `caps8`, while SEQTRIM prevention is over-read vs the under-dosed `§67` cure). `min-frames` and global `threshold` are dead for caps/silence (with `E-C` trace count owed for empty spikes and `frames_after_eos` marginally live if PT clipping is real); training-time **recurrent/cursor/stateful completion** mechanisms remain **LIVE** pending S0 and R3.
- **Q2 Verdict (`PREMISE STILL OPEN; FIX R1/R2/R3 BEFORE CITING`):** `k=2` alone does **not** close `NEG-06` — missing `k=4` control rates, 2.5× excess incompleteness even at `k=2` (22.2% vs 8.75%), a vacuous 50% reopen bar, and unexecuted R1(i) (`−13.9f` offset) leave PT premature truncation **INCONCLUSIVE / OPEN**. Run R2 (0-GPU only, adding AR→AR ceiling, killing the 0.6 GPU-h capture fallback) and R3 (0-GPU only, adding acoustic-only and `C=0, A=1` text-mismatch controls). `NEG-17` and unlisted `VALID NEGATIVE` rows were not in the bundle (`[UNVERIFIED]`).
- **Q3 Verdict (`S0 FAILS GATE AS QUEUED; BATTERY & ARABIC HAVE OPEN GAPS`):** The queued S0 `FREECAP` without/with `--attn` pair **does not satisfy `FILE 5` Gates (i), (ii), or (iii)** — it cannot close the `97/100` nocapture non-identity and cannot detect silent attention-weight corruption without 24-layer `|(recomputed_w @ v) - real_sdpa_out| < 1e-3`. Raw+EMA on `D3A3000` is defensible only if `≥3` seeds on the full registered battery (incl. pause and quiet-coda slices) with per-frame `cond/null/guided` traces. Arabic Arm-C drop is provisional until `ar_donor/R1.jsonl` + field selector are checked; powered Arm-B vs Arm-A is blocked by S74-13, missing 4/10 diag IDs, and unrun `§d.4 zipa REF`.
- **Q4 Verdict (`RUN E-B FIRST, THEN M0 vs D3-SUPERVISED; KILL D1 DOSE-FORM TEST`):** Kill the D1 continuation dose-form test outright; hold `Arabic powered A/B` (CPU-gated) and `fixed-Tv` (`[UNVERIFIED]`); sequence `E-B` (cheap serving closure) → `M0 vs D3-supervised` (NOT parent-only anchor) → `M1` (reusing `M0` once torch-ported and reviewed).

### Single Highest-Value Next Experiment
**Matched `M0` (ordinary continuation) vs `D3-supervised` (`out_eos(z_guided)` BCE supervision at `cfg=2`, NOT a parent-only anchor) short continuation (300–500 steps, 2 seeds, parent `D3A3000`, evaluated on the full registered EOS battery), immediately preceded by the 0-GPU CPU per-frame `cond/null/guided` EOS-logit decomposition on existing captures.** It targets the largest measured EOS effect in UPB (`54/100 → 1/100` caps across `cfg`), costs ~1.5–3 GPU-h with no rollout-engineering delay, resolves the D3 vs M1 confound cleanly (banking `M0` for M1 if D3 fails in free-run), and avoids wasting a run on a parent-preserving anchor.

*(Reminder: scientific review input only — not an implementation verification, release gate, or owner GO.)*
