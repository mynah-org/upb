**Evidence tags used throughout:** **(E)** follows directly from the provided design doc, diff, tests, and repository source ([upbn/acquire3.py](file:///Users/gabrielemastrapasqua/source/personal/upb/upbn/acquire3.py), [upbn/objective3.py](file:///Users/gabrielemastrapasqua/source/personal/upb/upbn/objective3.py), [upbn/encoder.py](file:///Users/gabrielemastrapasqua/source/personal/upb/upbn/encoder.py), [upbn/acquire.py](file:///Users/gabrielemastrapasqua/source/personal/upb/upbn/acquire.py), [upbn/train.py](file:///Users/gabrielemastrapasqua/source/personal/upb/upbn/train.py)); **(H)** hypothesis / mechanism to test; **(S)** speculation.

---

### 1. Mathematics

#### (a) Detached hinge $L_{\text{pos}}$
With $S_i = S_i(\text{sg}[z_\theta(\text{true})], \text{sg}[z_\theta(\text{twin})])$, shared $(x_0, \tau)$ and dropout/history draws, $e_{\theta,i,t}(\text{text}) = \frac{1}{C}\|v_\theta(z_{\theta,i,t}(\text{text}),\tau,\tau,x_\tau)-(x_1-x_0)\|_2^2$, and $g_i(\theta) = p_{\text{equal}}\frac{1}{|S_i|}\sum_{t\in S_i}(\text{sg}[e_{\theta,i,t}(\text{twin})] - e_{\theta,i,t}(\text{true}))$:
$$L_{\text{pos}}(\theta) = \frac{1}{B}\sum_{i=1}^{B}\max\big(0,\; m - g_i(\theta)\big).$$
Let $A_i(\theta) = \mathbf{1}[g_i(\theta) < m]$ (subgradient $\in [0,1]$ on the measure-zero boundary $g_i = m$). Because $e_\theta(\text{twin})$ is under `no_grad` and $S_i$ is detached, the exact gradient is **(E)**:
$$\nabla_\theta L_{\text{pos}}(\theta) = \frac{p_{\text{equal}}}{B}\sum_{i=1}^{B} A_i(\theta)\,\frac{1}{|S_i|}\sum_{t\in S_i}\nabla_\theta e_{\theta,i,t}(\text{true}).$$

What this actually optimises — and where it fails the document's claim:
- **Not a contrastive gradient; a stochastically gated extra flow-diag loss (E).** On active rows ($A_i=1$), $\nabla_\theta L_{\text{pos}}$ is identical to an extra weight $w_{\text{twin}}p_{\text{equal}}$ on the instantaneous flow-matching loss $e_\theta(\text{true})$ over frames $S_i$. It is a **semi-gradient** (not the gradient of any scalar potential, since changing $\theta$ also moves $\text{sg}[e_\theta(\text{twin})]$).
- **Can be reduced via shared parameters and history-ignoring shortcuts (E/H).** Can the model lower $e(\text{true})$ by making $z$ ignore text and lean on the teacher-forced audio history `c_history`? **(E)** Ignoring text cannot *shut off* the hinge (it drives $g_i \to 0 < m$, leaving $A_i=1$), **but** $\nabla_\theta L_{\text{pos}}$ has zero awareness that reducing $e(\text{true})$ via `c_history` continuation, `flow_net` calibration, or shared consonant features (`voiceless`, `stop`/`fricative`) *simultaneously* reduces $e(\text{twin})$. When $e(\text{true})$ and $e(\text{twin})$ fall together, $g_i < m$ stays permanently active, turning $L_{\text{pos}}$ into a permanent extra donor-only `flow_diag` weight that distorts the donor/replay balance and `flow_diag`/`flow_distill`/`eos` ratio **(H)**.
- **Noisy per-row gating bias (E).** $A_i$ is evaluated on a single Monte Carlo $(x_0,\tau)$ draw per frame. By Jensen's inequality, $\mathbb{E}[\max(0, m - G)] \ge \max(0, m - \mathbb{E}[G])$, so even when the true expected gap exceeds $m$, high-variance draws where $e(\text{true})$ spikes keep firing the gate.

#### (b) Local twin anchor $L_{\text{keep}}$
$$L_{\text{keep}}(\theta) = \frac{\frac{1}{|S|}\sum_{(i,t)\in S}\frac{1}{D}\|z_{\theta,i,t}(\text{twin}) - z_{\theta_0,i,t}(\text{twin})\|_2^2}{\max\big(10^{-8},\; \frac{1}{|S|}\sum_{(i,t)\in S}\frac{1}{D}\|z_{\theta_0,i,t}(\text{twin})\|_2^2\big)}.$$
- **Scale normalisation (E).** Because $z_{\theta_0}$ is frozen, the denominator is constant w.r.t. $\theta$ (no norm-inflation exploit). When `z_proj` is `None`, $z_{\theta_0}$ comes from `out_norm` (LayerNorm), so the denominator is well-conditioned $O(1)$. If `z_proj` is ever active and near-zero on selected frames, `clamp_min(1e-8)` prevents NaN but amplifies gradients by up to $10^8$. Also note an **aggregation mismatch (E)**: $L_{\text{pos}}$ averages per-row first (all rows equal weight), whereas `local_anchor` pools uniformly over all selected frames in the batch (longer utterances get proportionally larger weight in $L_{\text{keep}}$ and $L_{\text{ret}}$).
- **Trivial satisfaction of $L_{\text{keep}}$ while still damaging the plain twin (E/H).** `L_keep` anchors $z_\theta(\text{twin})$ only — it sends **zero gradient** to `flow_net` and `out_eos` (both trainable in `joint` scope). The model can satisfy $L_{\text{keep}} \approx 0$ while shifting `flow_net` or `out_eos` in ways that degrade plain `h`/`k` **(H)**.
- **Student-dependent $S$ creates both a moving target and a collapse pathology (E/H).**
  1. **Collapse / early-step failure (E):** Whenever $z_\theta(\text{true}) \approx z_\theta(\text{twin})$ on a row, `d[b]` is near zero across valid frames; at exact equality `topk` deterministically selects the **first** $\lceil \rho T_i\rceil$ frames of the utterance regardless of where `m` occurs, anchoring the start of the utterance and leaving the actual segment unanchored.
  2. **Selection gaming across steps (H):** Although $S$ is detached within a step, frames where the student shrinks $\|z(\text{true})-z(\text{twin})\|$ drop *out* of $S$ on subsequent steps (escaping $L_{\text{keep}}$), while frames where `z_true` diverges elsewhere (e.g., late causal frames where `z_twin` stays close to `tz`) enter $S$ and lower $L_{\text{keep}}$ without preserving `p` on its actual frames.
  3. **Causal smear (E/H):** Because the transformer is causal, changing a prefix token shifts $z$ at *every* audio frame that attends to it (not only the acoustic span of `m`), so top-25% of $\|z_{\text{true}}-z_{\text{twin}}\|$ is not guaranteed to align with `m` early in training.

#### (c) Edited-text retention $L_{\text{ret}}$
Well-defined mathematically except for two implementation/formulation issues:
- Because $S'$ is chosen by the frozen teacher $\theta_0$ (modulo stochastic `keep_voice`, `history_noise`, and encoder dropouts), the student cannot game $S'$ **(E)**.
- **Multi-pair over-editing defect (E/H):** In `AB6`, `--retain-pairs z:zˤ,s:sˤ,t:tˤ,ð:ðˤ,r:rˤ` is passed to `twin_text` ([upbn/acquire.py:120-134](file:///Users/gabrielemastrapasqua/source/personal/upb/upbn/acquire.py#L120-L134)), which replaces **every** occurrence of all five high-frequency Kabyle consonants simultaneously in each utterance. This creates a heavily pharyngealised out-of-distribution text where far more than 25% of frames shift, so `retain_frame_frac=0.25` can systematically starve rarer or smaller-norm retained contrasts (e.g., `zˤ`, `ðˤ`) in favour of frequent ones (`tˤ`, `sˤ`, `rˤ`) **(H)**.

---

### 2. Risk of Removing All Repulsive Gradient & Safer Bounded Forms

- **Does removing all repulsion risk non-separation? Yes (H).** In `hybrid_v3` ([upbn/schema_v3.py:35-62](file:///Users/gabrielemastrapasqua/source/personal/upb/upbn/schema_v3.py#L35-L62)), `q` vs `k` differs only in `place_uvular` vs `place_velar` and `ħ` vs `h` only in `place_pharyngeal` vs `place_glottal`; those novel feature columns are untrained at step 0, while ~100+ shared features, `lang_film`, backbone, and `flow_net` are shared. Under `B6d` (`detach_twin` only, no `L_keep`), descending $\nabla_\theta e(\text{true})$ can easily reduce `e(true)` via shared features, `w[kab]`, `flow_net`, and `c_history` — dragging `p` toward `m` (increasing false alarms) while failing to separate `m` from `p`.
- **Important structural note on `B6` vs `B6d` (H):** `L_keep` is not merely a preservative term — by penalising movement of shared parameters on `z_twin`, `L_keep` acts as an *implicit orthogonal projection* forcing $\nabla_\theta e(\text{true})$ into the encoder dimensions that differ between `true` and `twin`. Thus `B6` may actually separate *better* than `B6d` (or conversely stall if `L_keep` locks `w[kab]` too tightly; see §3).
- **Conditions under which flow loss alone ($L_{\text{flow}} + L_{\text{pos}}$ without repulsion) separates `m` from `p` (H):**
  1. Real positive audio of **both** `m` and `p` appears in comparable contexts (either in donor rows or via replay rows that share the `p` representation without `w[kab]` decoupling them).
  2. Encoder distinctive features have enough LR/signal (`lr_encoder >> lr_backbone`) to outpace shared backbone/`flow_net` shortcuts.
  3. Teacher-forced `c_history` cannot explain `m` alone (adequate `history_noise` and text attention at segment onset).
  4. Training horizon is long enough for sparse feature columns to converge (1,000 steps with 4 contrast rows/step is tight).
  5. Shared parameters are prevented from absorbing `m` into `p` (via `L_keep` or real `p` supervision).
- **Safer bounded alternatives to test beside or instead of pure detached $L_{\text{pos}}$:**
  1. **Teacher-capped contrast (zero repulsion past the unmodified parent's error):**
     $$L_{\text{cap}} = \frac{1}{B}\sum_{i=1}^{B}\max\!\Big(0,\; m - p_{\text{equal}}\frac{1}{|S_i|}\sum_{t\in S_i}\big(\min(e_{\theta,i,t}(\text{twin}),\; e_{\theta_0,i,t}(\text{twin})) - e_{\theta,i,t}(\text{true})\big)\Big)$$
     Whenever $e_\theta(\text{twin}) < e_{\theta_0}(\text{twin})$ (i.e., `p` is collapsing *toward* `m` — false-alarm drift), repulsion activates to push $e_\theta(\text{twin})$ back up only to the parent's baseline $e_{\theta_0}(\text{twin})$; once $e_\theta(\text{twin}) \ge e_{\theta_0}(\text{twin})$, the repulsive gradient is **identically zero**, so it can never degrade `p` below the parent. Since `keep` already computes $z_{\theta_0}(\text{twin})$, evaluating $e_{\theta_0}(\text{twin})$ costs only one `no_grad` flow-head call.
  2. **Detached-twin representation separation hinge (repulsion on `z_true` only, zero grad on `z_twin`):**
     $$L_{\text{sep}} = \frac{1}{|S|}\sum_{(i,t)\in S}\max\!\left(0,\; \delta - \frac{\|z_{\theta,i,t}(\text{true}) - \text{sg}[z_{\theta,i,t}(\text{twin})]\|_2}{\text{rms}(z_{\theta_0,i,t}(\text{twin})) + \epsilon}\right)$$
     Pushes `z_true` directly away from `z_twin` (overcoming lazy shared-parameter updates) with **zero gradient into `z_twin`** and a bounded margin $\delta$ calibrated to parent inter-segment $z$-distances, while $L_{\text{flow}}+L_{\text{pos}}$ supplies the acoustic direction.
  3. **Two-sided detached margin using real `p` donor rows (data-side, zero repulsion anywhere):** If Kabyle donor data contains real `k` and `h` rows, apply detached $L_{\text{pos}}$ symmetrically to `m`-audio (true=`m`, twin=`p`) and `p`-audio (true=`p`, twin=`m`).

---

### 3. The Anchor's Target in Stage 1

**Yes — pinning $z_\theta(\text{twin})$ to $z_{\theta_0}(\text{twin})$ directly conflicts with learning the new language in Stage 1 (`B6`) (E).**

Tracing [upbn/acquire3.py:443,473](file:///Users/gabrielemastrapasqua/source/personal/upb/upbn/acquire3.py#L443-L473) and [upbn/encoder.py:97-102,174-181](file:///Users/gabrielemastrapasqua/source/personal/upb/upbn/encoder.py#L97-L102):
1. **Direct tug-of-war on `lang_film.w[kab]` (E):** Both `enc` and `t_enc` call `add_language("kab", ...)` with the fresh initialisation (zeros = null language if `--init-language-from` is empty, or mean of `init_from`). With `lang_dropout=0.4`, on **60% of contrast rows** `lang_film` applies `w[kab]` to **every segment** in `twin_pack`. Any adaptation of `w[kab]` to Kabyle prosody/phonetics changes `z_twin` on $S$ and is directly penalised by `L_keep`, pulling `w[kab]` back to its untrained step-0 state.
2. **Off-manifold audio-history conflict (E/H):** `c_history` on frames in $S$ is real Kabyle audio of the marked segment `m` (`q`, `ħ`). The frozen parent $\theta_0$ has never seen Kabyle acoustics or `q`/`ħ` in its causal history. Pinning `z_student(p | history=m, lang=kab)` to the untrained parent's OOD response resists the backbone learning to process Kabyle audio history on those exact frames.
3. **Speaker/channel conflict (H):** Any backbone adaptation to Kabyle speaker/recording acoustics on those frames also increases $L_{\text{keep}}$.

**What to anchor instead:**
- **Minimum surgical fix inside `L_keep`:** Evaluate `L_keep` with **`lang_id = 0` (null language)** on `twin_pack` (for both student and teacher) during Stage 1, so `L_keep` protects the **language-agnostic** representation of `p` without fighting `w[kab]`.
- **Cleaner structural alternative (on-manifold):** Split preservation into two pieces:
  1. **Encoder-space anchor** on `p`'s pre-`lang_film` (or null-language) encoder output `front(twin_pack)` / `enc(twin_pack, lang=0)` — zero audio-history mismatch, zero `w[kab]` conflict.
  2. **Targeted replay-row anchor** on **real parent-language rows that actually contain `h`, `k`, `z`, …** (the earlier replay anchor in Table §2 was diluted across all replay rows, many of which come from languages without `h`), anchoring `z`, `eos_logits`, and optionally `flow_net` output on **real `p`-audio** in languages the teacher actually knows.

---

### 4. Retention by Edited Text ($L_{\text{ret}}$)

**Validity as a proxy:** Only a **partial, necessary-not-sufficient** proxy **(E/H)**. At the onset frame of `m'`, the preceding history is close to on-manifold (ignoring anticipatory pharyngeal coarticulation), so $L_{\text{ret}}$ can resist encoder/prefix forgetting of the initial cue. Across the body of `m'` and in autoregressive generation, it is NOT a valid proxy for end-to-end retention.

**Concrete failure modes:**
1. **`flow_net` drift (E/H):** `L_ret` stops at `z` and sends **zero gradient** to `flow_net`. In `joint` scope, 1,000 steps of Stage B can drift `flow_net` so that an unchanged `z(zˤ)` no longer decodes to pharyngealised acoustics.
2. **Autoregressive exposure / off-manifold history mismatch (E/H):** `c_history` is real plain-`p` audio (and non-pharyngealised flanking vowels), never `m'` audio. The backbone's self-conditioning on pharyngealised audio history is completely unanchored; free-running generation can lose `zˤ` mid-segment or become unstable once it generates its first pharyngealised frame.
3. **Simultaneous 5-pair over-editing & frame starvation (E/H):** `twin_text` mutates every `z, s, t, ð, r` in the utterance at once, putting `A-only` (the teacher) on an OOD all-pharyngealised prefix and letting high-frequency segments (`t, s, r`) dominate the 25% `topk` budget at the expense of `zˤ` (which is the pilot's primary retention readout!).
4. **`out_eos` drift (E/H):** `L_ret` does not anchor `out_eos` (unlike replay `anchor_terms`), leaving generation length / frames-at-the-cap unprotected.
5. **Interference with Stage-B segments on shared rows (E/H):** Stage-B donor rows containing both a plain `t/s/r/z/ð` and a Stage-B target (`q`/`ħ`) are anchored to `A-only` (which does not know `q`/`ħ`), potentially resisting Stage-B learning if `S'` overlaps causal frames of `q`/`ħ`.

**Controls that would expose these failure modes:**
1. **Mandatory matched training control `AB6_noret`** (`A→B` + `--twin-detach --twin-keep-weight 1 --twin-frame-frac 0.25`, **no** `--retain-weight`): isolates whether retention actually comes from `L_ret` rather than from `B6`'s changes (`--twin-detach` + `--twin-keep-weight 1` anchoring to `A-only`).
2. **Zero-training-cost inference component swap** on `AB6`: run `AB6` (encoder + backbone) paired with `A-only`'s `flow_net` (and separately `out_eos`). Recovery of `zˤ` directly exposes FM1 (`flow_net` drift).
3. **Diagnostic comparison of `z`-drift on real A-dev audio vs edited B-audio** (0 training cost): if `L_ret` stays small on edited B-audio while `z` diverges on real A-dev `zˤ` audio, that directly exposes FM2 (history mismatch).
4. **Optional specificity control (if `L_ret` works):** unedited B-row anchor to `A-only` (or single-segment-per-row edit) to verify the *edit* itself matters beyond generic weight/function regularisation toward `A-only`.

---

### 5. Implementation Audit (Line-by-Line)

Every defect below is **(E)** from the diff and full source files (line numbers refer to the post-patch files):

1. **Asymmetric `--resume` refusal allows silently resuming an r6 checkpoint as r5 (`upbn/acquire3.py:53-59, 368-369, 383-385`) — HIGH.**
   - `RESUME_LOCKED` does not include `twin_detach`, `twin_keep_weight`, `retain_pairs`, `retain_weight`, or `retain_frame_frac`.
   - Line 368 only checks CLI flags (`if a.resume and (a.twin_detach or a.twin_keep_weight > 0 or a.retain_weight > 0):`).
   - Passing an r6 checkpoint (e.g., from `B6` or `AB6`) to `--resume` with r6 flags omitted bypasses line 368 AND passes `options_diff` (which only checks `RESUME_LOCKED`), silently continuing an r6 run with rev-5 repulsive gradients and no `L_keep`/`L_ret`.
   - **Fix:** Inside `if a.resume:`, also inspect `ck["config"]` and refuse if any r6 term was enabled in the checkpoint (`ck["config"].get("twin_detach")`, `> 0` for `twin_keep_weight`/`retain_weight`).

2. **Differentiable tensor smuggled inside the metrics dict (`upbn/objective3.py:301-303`, `upbn/acquire3.py:718-720`) — MEDIUM.**
   - `contrast_terms3` puts the live autograd tensor `keep_term` into `out["keep_term"]`, breaking the invariant that metrics dicts contain only JSON-serialisable scalars (contrast with `native_loss3`, which folds `anchor` into `total` using `anchor["z_weight"]`). Any caller that omits `cs.pop("keep_term", None)` either silently drops `L_keep` from the loss and retains the computation graph, or crashes on `json.dumps`.
   - **Fix:** Either pass `keep_weight` (or `keep["weight"]`, matching `anchor`) and fold `keep_weight * keep_term` into the returned loss, or return a 3-tuple / separate tensor cleanly, keeping `out` strictly scalar.

3. **`retain_terms` crashes to `NaN` on empty selection (`upbn/objective3.py:353`) — MEDIUM.**
   - `local_anchor` guards `n = m.sum().clamp_min(1)` (returning `0.0` when `sel` is all-False, explicitly tested in `test_objective6.py`), but line 353 computes `(tz_edit.float() - tz_true.float()).norm(dim=-1)[sel].mean()` directly on an empty slice, producing `NaN` in `retain_teacher_separation` (which is then written as non-standard JSON `NaN`).
   - **Fix:** Guard with `if bool(sel.any()) else 0.0`.

4. **`--retain-weight > 0` does not check `--donor-share > 0` (`upbn/acquire3.py:362-367, 722`) — MEDIUM.**
   - `use_contrast` requires `a.donor_share > 0`, and lines 366-367 enforce it for `--twin-detach` / `--twin-keep-weight`, but `a.retain_weight > 0` has no such guard. Running a replay-only control (`--donor-share 0`) with `--retain-weight > 0` would silently train on donor rows in `retain_terms`.

5. **CLI pair-direction footgun + silent self-mapping (`upbn/acquire3.py:97, 105-107, 533`; `upbn/acquire.py:128-130`) — MEDIUM.**
   - `--twin-pairs` expects `MARKED:PLAIN` (`q:k,zˤ:z`), whereas `--retain-pairs` expects the **reverse** `PLAIN:ACQUIRED` (`z:zˤ`). Reversing `--retain-pairs` on a manifest where ≥4 rows happen to contain `zˤ` will silently anchor the plain segment instead of the acquired one.
   - `twin_text` increments `changed` even if `k == v` (`z:z`), and `x.split(":")` gives raw `ValueError` on malformed specs (e.g., `" , "` passes `bool(a.retain_pairs.strip())`). Also `retain_frame_frac` is unvalidated when `retain_weight == 0` or `< 0` / `> 1`.

6. **Unnecessary autograd graph retained on `z_twin` when `detach_twin=True, keep=None` (`upbn/objective3.py:229, 241, 271-275`) — LOW/MEDIUM.**
   - In arm `B6d`, `twin_emb = enc(twin_pack)` and `z_twin = run(twin_emb)` execute with grad enabled even though `z_twin` is only used detached in `frame_selection` and inside `torch.no_grad()` for `e_twin`. This spikes peak VRAM inside `contrast_terms3` (freed only upon function return) and wastes backward-metadata setup. Wrap `twin_emb` and `z_twin` in `torch.no_grad()` when `detach_twin and keep is None`.
   - Also note peak VRAM in `AB6` (`upbn/acquire3.py:704-732`): `native_loss3` (B=8) + `contrast_terms3` (`z_true` B=4 + `z_twin` B=4) + `retain_terms` (`z` B=4) hold **20 full transformer forward graphs** simultaneously before `loss.backward()`.

7. **Telemetry / provenance omissions & `feat` pollution (`upbn/acquire3.py:497-503, 531-541, 562-585, 704-707`) — LOW.**
   - `pack_of` mutates `feat` counters for `retain_pack` (already happened for `twin_pack`, so rev-5 parity is unaffected when `retain_weight == 0`, but `config["featurization"]` now double-counts edited texts).
   - `config.json` does not log `retain_rows` count or parsed `retain_pairs`, and `train_telemetry.jsonl` does not log `retain_passes` (unlike `donor_passes` / `replay_passes`).
   - Line 538 uses `assert` (stripped under `python -O`) instead of `raise ValueError`.
   - `--donor-voice-dropout` help text says "main batch and contrast pass" but `contrast_vd` is also passed to `retain_terms` (line 726).

8. **What checked out clean (E):**
   - **Options-OFF parity with rev 5:** With defaults (`twin_detach=False, twin_keep_weight=0, retain_weight=0`), `use_teacher == use_anchor`, `retain_rows` is skipped, `contrast_terms3` takes the exact rev-5 branch without drawing extra RNG or adding keys to `out`. (Note: `fresh_encoder` inside `if use_teacher:` does consume CPU torch RNG when `use_teacher=True`, but `acquire3.py:638` re-seeds `torch.manual_seed(a.seed + 1)` before step 1, so training RNG is unaffected by teacher construction.)
   - **RNG snapshots/restores inside `contrast_terms3` (`keep`) and `retain_terms`:** `state`, `body`, and `after` correctly align encoder dropouts (`lang_dropout`, `interaction_dropout`, `unk_dropout`) and backbone calls between student and teacher (both in `.train()` mode) and restore `after` cleanly. Note that when `retain_weight > 0` (`AB6`), `draw("retain", ...)` shares the global Python `random` RNG and `retain_terms` advances torch RNG, so `AB6` will not see the same step-2+ batch/noise draws as `A→B`.
   - **Out-of-place `scale_rows.index_add` (`upbn/objective3.py:298-300`):** Uses out-of-place `index_add`, not `index_add_`, so `scale_rows` is not corrupted between `twin_err_true` and `twin_err_twin`.
   - **Dtype/device & masks:** `local_anchor` and `flow_diag_frames` cast to `.float()`, `keep_voice` stays CPU bool matching `assemble`, and `frame_selection` masks padding with `-1.0` and `keep & mask`.
   - **Parameter gradient routing (confirmed):**
     - `L_pos` (`detach_twin=True`): `flow_net` + backbone (except `out_eos`, `conditioner.embed`) + `enc` (via `true` only).
     - `L_keep`: backbone (except `flow_net`, `out_eos`, `conditioner.embed`) + `enc` (via `twin` only); zero grad to `teacher` and `flow_net`.
     - `L_ret`: backbone (except `flow_net`, `out_eos`, `conditioner.embed`) + `enc` (via `edit` only); zero grad to `teacher` and `flow_net`.

---

### 6. Tests (`tests/test_objective6.py`)

#### Claims of the document NOT covered by tests (E):
1. **`--resume` refusal** (neither direction: r6 flags on `--resume`, nor resuming an r6 checkpoint with r6 flags off).
2. **End-to-end `acquire3.py` integration** (not even 1 CPU step): `use_teacher` without `use_anchor`, `anchor=None` passed to `native_loss3` when `use_anchor=False`, `retain_rows` construction via `twin_text`, `cs.pop("keep_term")`, weighting `keep_term` and `ret` into `loss`, JSON-serialisability of `rec`, `--retain-weight -1`, `--retain-weight 1 --donor-share 0`.
3. **Encoder gradients & `teacher["enc"]` frozen check:** `test_keep_...` and `test_retention_...` only assert grad on one transformer layer (`layers.1`/`layers.2`) and `p.grad is None` on `teacher["model"]` — they never check `enc` gets gradient, never check `teacher["enc"]` has `grad is None`, and never check `flow_net`/`out_eos` get zero grad from `retain_terms`.
4. **`detach_twin=True` with `frame_frac > 0`:** `test_detached_twin_cannot_be_met_...` uses default `frame_frac=0.0`; its docstring claim ("does not depend on the twin text at all") is **false** when `frame_frac > 0` (the actual pilot setting `0.25`), because `sel` depends on `twin_pack`.
5. **That `contrast_terms3` passes the same `sel` to `local_anchor` and `flow_diag_frames`.**
6. **`retain_terms` edge cases:** `frame_frac=0`, `voice_dropout=1.0`, empty `sel` (would hit the `NaN` bug on line 353), and RNG restoration after `t_run`.
7. **Backbone dropout RNG sharing:** the toy `Transformer` in `test_objective3.py` has no dropout, so `rng_restore(body)` is never exercised.

#### Tests that PASS even if the implementation is WRONG (surviving mutations, E):
1. **`test_retention_is_zero_at_the_stage_start_local_and_teacher_selected` (line 109) — TAUTOLOGICAL ASSERTION:**
   `assert st2["retain_frames"] == st["retain_frames"]` only checks the *fraction* of selected frames (`sel.sum() / mask.sum()`). Because `frame_selection` ALWAYS picks `ceil(frac * n)` frames per row, `retain_frames` is **invariant to which frames are chosen**. Replacing teacher selection with student selection or random selection still passes!
2. **`test_keep_is_zero_at_the_stage_start_and_pulls_the_twin_branch_back` (lines 76-88):**
   Replacing `twin_pack`/`z_twin` with `batch["pack"]`/`z_true` in the `keep` block still gives `0.0` at step 0, `> 0` after perturbing `layers[1]`, nonzero grad on `layers[1]`, zero grad on `flow_net`, and `None` on `teacher["model"]`. **Anchoring the wrong branch passes all tests.**
3. **`test_retention_is_zero_at_the_stage_start_local_and_teacher_selected` (lines 100-112):**
   Anchoring `z(batch["pack"])` to `tz_true` instead of `z(edit_pack)` to `tz_edit` still passes every assertion.
4. **`test_keep_acts_only_on_the_selected_valid_frames` (lines 91-97):**
   Because `tz = torch.ones(2, 4, 3)` has `scale == 1.0`, **deleting `/ scale.clamp_min(1e-8)` completely** from `local_anchor` still returns `1.0` and passes.
5. **`test_options_off_draw_and_return_exactly_what_revision5_did` (lines 33-40):**
   Compares `contrast_terms3` against itself (defaults vs explicit `False/None`) at `history_noise=0.0` only — never checks a pinned rev-5 golden value or `history_noise > 0`.
6. **Whole suite:** Deleting `loss = loss + a.twin_keep_weight * keep_term` or `loss = loss + a.retain_weight * ret` in `acquire3.py` passes 100% of `test_objective6.py`.

---

### 7. Pilot Design

#### Are the three arms and controls matched? **No — two severe confounds (E):**
1. **`AB6` vs `A→B` is a 4-way confound (E).** `AB6` adds `--twin-detach`, `--twin-keep-weight 1`, `--twin-frame-frac 0.25`, **and** `--retain-pairs ... --retain-weight 1` relative to `A→B` (rev 5). Because `--twin-keep-weight 1` already anchors `z_twin` to `A-only` and `--twin-detach` removes rev-5's destructive repulsive gradient, `AB6` vs `A→B` **cannot isolate** whether `--retain-weight` retains A!
2. **`B6d` vs `B6` is confounded on `--twin-frame-frac` (E).** Section 5 specifies `B6` with `--twin-detach --twin-keep-weight 1 --twin-frame-frac 0.25`, and `B6d` with "`--twin-detach` only" (listing `--twin-frame-frac 0.25` as one of "the three options"). Unless rev-5 `B-only` already used `--twin-frame-frac 0.25` (not stated), `B6` vs `B6d` changes both `keep_weight` and `frame_frac` simultaneously — and `frame_frac=0.25` vs `0.0` drastically changes both the active-row rate and effective per-frame gradient of `L_pos`.

#### Are the thresholds defensible?
- **Rule 1 (`plain h decoded h ≥ 12/31`, parent 17, rev 5: 0):** Defensible as a coarse smoke bar against collapse (`0/31`), **not** as proof of full preservation (95% Wilson CI for 12/31 is $[0.24, 0.56]$, overlapping parent 17/31 $[0.38, 0.71]$) **(E)**.
- **Rule 2 (`q judged q ≥ 0.32` of 110, `< 0.15` fail):** Defensible ($n=110$, SE $\approx 0.045$; clearly separates acquisition from parent $0.02$ and allows a $-0.10$ trade-off vs B-only's $0.42$) **(E)**.
- **Rule 3 (`plain k judged q ≤ 1/16`) — INSUFFICIENT (E):** $n=16$ has very low power (a 20% false-alarm rate still passes $\le 1/16$ ~14% of the time), and **plain `k` damage (`plain k decoded k` / `decoded ɡ` of 73, which was 26/73 in §1!) is completely omitted from the decision rules.** A run that destroys `k → ɡ` would pass Rule 3.
- **Rule 5 (`AB6` `joint zˤ ≥ 100` vs `A→B`'s 89) — MISSING ACQUISITION GATE (E):** `AB6` has no decision rule requiring that Stage B (`q` judged `q` $\ge 0.32$) was actually acquired or that plain `h`/`k`/`z` stayed intact! Over-anchoring (`AB6` staying frozen near `A-only`) would trivially pass Rule 5. Also, the denominator of `joint zˤ` is not stated, and single-seed +11 tokens (89→100) is a narrow margin.
- **Missing replay preservation check (E):** No replay-language readout is listed despite changing donor-to-replay gradient ratios.

#### Single additional arm / measurement (~1 GPU-hour total):
- **Add arm `AB6_noret`** (`A→B` + `--twin-detach --twin-keep-weight 1 --twin-frame-frac 0.25`, **without** `--retain-weight`) — ~15 min (~0.25 GPU-h). Also **match `--twin-frame-frac`** between `B6` and `B6d` (either both `0.25` or both matching rev-5 `B-only`). With 4 arms × ~15 min = ~1.0 GPU-h training (or if 1.0 GPU-h strictly includes evals, run `B6`, `B6d` [matched `frame_frac`], `AB6_noret`, and `AB6` by trimming intermediate checkpoints/evals, or defer `AB6` until `B6`/`B6d` pass Rules 1–2!).
- **Zero-training-cost measurement additions:** (i) add `plain k decoded k` / `decoded ɡ` (of 73) to the rules; (ii) gate `AB6` on `q ≥ 0.32` and plain `h`/`z` in addition to `joint zˤ ≥ 100`; (iii) log replay dev loss and per-step `twin_active`/`twin_err_true`/`twin_err_twin`/`twin_keep`/`retain`; (iv) if `AB6` fails retention, run the `A-only` `flow_net` swap at inference to isolate `flow_net` drift.

---

### 8. Verdict: **GO WITH CHANGES** (for a small GPU pilot)

Do **not** launch the GPU pilot on the current branch until the following ordered changes are made:

1. **(Blocker — Safety/Contract) Fix asymmetric `--resume` refusal** in `upbn/acquire3.py`: refuse resuming any checkpoint whose `ck["config"]` had r6 options enabled (or add r6 options to `RESUME_LOCKED` with backward-compatible defaults), and add a test for both resume directions.
2. **(Blocker — Pilot Validity) Fix the two matched-control confounds in `docs/OBJECTIVE_R6.md`:**
   - Match `--twin-frame-frac` between `B6` and `B6d` (and explicitly state rev-5 `B-only`'s `twin-frame-frac`).
   - Add **`AB6_noret`** (matched to `AB6` without `--retain-weight`), OR split the pilot into a 2-arm Stage-1 screen (`B6`, `B6d`) first and run `AB6_noret` + `AB6` only if `B6`/`B6d` pass Rules 1–3.
   - Add **`plain k decoded k` / `ɡ` (of 73)** to the rules, and gate `AB6` on **Stage-B acquisition (`q ≥ 0.32`) + plain `h`/`z` preservation** as well as `joint zˤ`.
3. **(Blocker — Tests & Bugs) Fix implementation & test gaps before GPU smoke:**
   - Guard empty `sel` in `retain_terms` (`upbn/objective3.py:353`) against `NaN`.
   - Remove the live tensor `"keep_term"` from the metrics dict (pass `keep_weight` or return a clean tuple so `out` stays pure scalars).
   - Guard `a.retain_weight > 0` against `a.donor_share <= 0` and validate `--retain-pairs` (reject empty/malformed/self-mapping pairs); log `retain_rows` and `retain_pairs` in `config.json`.
   - Fix the 4 tautological / mutation-surviving tests in `tests/test_objective6.py`: verify `keep` anchors `z_twin` (not `z_true`), `retain` anchors `edit_pack` (not `batch["pack"]`), `retain` selection uses teacher *indices* (not just `retain_frames` count!), `local_anchor` divides by `scale` (`tz = 5.0`), `enc` gets grad and `teacher["enc"]` gets `None`, plus a 1-step CPU `acquire3.main()` smoke test (including `json.dumps` of telemetry).
4. **(Strongly Recommended — Objective Quality before/in pilot):**
   - For Stage-1 `B6`, consider evaluating `L_keep` with **`lang_id = 0`** (or keep as an explicit logged caveat and monitor `lang_film.w[kab]` norm in `B6` vs `B6d` to measure whether `L_keep` freezes `w[kab]`).
   - For `AB6`, monitor per-segment coverage of `S'` across `{z, s, t, ð, r}` (or edit at most 1–2 segments / one randomly chosen target segment per row instead of all 5 simultaneously) so `t/s/r` do not starve `zˤ`.
   - Wrap `twin_emb`/`z_twin` in `torch.no_grad()` when `detach_twin and keep is None`.
   - Pre-register the fallback if `B6` preserves `h` (`≥ 12/31`) but loses `q` (`< 0.32`): test **teacher-capped contrast $L_{\text{cap}}$** or **detached-twin `z`-separation $L_{\text{sep}}$** (§2) rather than reverting to unbounded repulsion.

---

**What was NOT verified:** No commands, Python scripts, or pytest suites were executed; this review is based strictly on static reading of the provided design document, diff, tests, and the main-branch context in `upbn/`. No GPU behaviour, memory footprint, or convergence rates were measured.
