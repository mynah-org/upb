Confirmed: END-OF-BUNDLE-MARKER-7Q4 is visible (bundle received intact, not truncated).

**Scope of reading:** In addition to the bundled text (`OBJECTIVE_R6.md`, `upbn/objective3.py`, readout sections 28–30), I inspected the sibling repository source directly referenced by the objective and evaluators ([acquire3.py](upbn/acquire3.py), [encoder.py](upbn/encoder.py), [schema_v3.py](upbn/schema_v3.py), [phonetics_v2.py](upbn/phonetics_v2.py), [acquire.py](upbn/acquire.py), [identity_calib.py](experiments/r9/next/identity_calib.py), [SUPERVISED_TRACK.md](docs/SUPERVISED_TRACK.md), [NEXT_CYCLE.md](docs/NEXT_CYCLE.md)). All statistical intervals below were computed directly from the reported counts.

---

### Executive Finding (Signal-Detection Check on Stage 1)

Before addressing each question, one quantitative calculation changes the entire reading of Section 30. Treating `q judged q` (TPR) and `plain k judged q` (FPR) jointly in signal-detection space ($d' = \Phi^{-1}(\text{TPR}) - \Phi^{-1}(\text{FPR})$, criterion $c = -\tfrac{1}{2}[\Phi^{-1}(\text{TPR})+\Phi^{-1}(\text{FPR})]$, Youden's $J = \text{TPR}-\text{FPR}$, and odds ratio $\text{OR}$):

| arm (full q panel: 434 `q`, 73 `k`) | `q` TPR | `k` FPR | Youden $J$ ($\pm 1.96\text{ SE}$) | $d'$ [95% CI] | criterion $c$ | OR [95% CI] |
|---|---:|---:|---:|---:|---:|---:|
| real speech (419/434, 4/73) | 0.965 | 0.055 | $+0.911 \pm 0.055$ | $+3.42\ [+2.90,+3.94]$ | $-0.11$ | $481.9\ [155, 1495]$ |
| parent (13/434, 3/73) | 0.030 | 0.041 | $-0.011 \pm 0.048$ | $-0.14\ [-0.71,+0.43]$ | $+1.81$ | $0.72\ [0.20, 2.59]$ |
| `B-only` rev 5 (180/434, 2/73) | 0.415 | 0.027 | $+0.387 \pm 0.060$ | $+1.71\ [+1.10,+2.31]$ | $+1.07$ | $25.16\ [6.09, 103.9]$ |
| **`B6d`** (314/434, 29/73) | **0.724** | **0.397** | **$+0.326 \pm 0.120$** | **$+0.85\ [+0.54,+1.17]$** | **$-0.17$** | **$3.97\ [2.37, 6.64]$** |
| **`B6`** (137/434, 7/73) | **0.316** | **0.096** | **$+0.220 \pm 0.080$** | **$+0.83\ [+0.41,+1.24]$** | **$+0.89$** | **$4.35\ [1.94, 9.73]$** |

- **`B6d` vs `B6`:** $\Delta d' = +0.028 \pm 0.523$ ($p = 0.92$); $\Delta \log \text{OR} = -0.091 \pm 0.955$ ($p = 0.85$); $\Delta J = +0.106\ [-0.038,+0.251]$ (95% CI includes 0); criterion shift $\Delta c = -1.06$ SD.
- **`B6d` vs `B-only`:** $\Delta d' = -0.851 \pm 0.683$ ($p = 0.015$); $\Delta J = -0.061\ [-0.195,+0.073]$.

**Implication:** `B6d` did **not** acquire more $q|k$ contrast than revision 5 — its $d'$ is **half** of `B-only`'s (though `B-only` achieved separation partly by destroying `k→ɡ`), and `B6d` and `B6` sit at **virtually identical $q|k$ discriminability** ($d' = 0.85$ vs $0.83$; $\text{OR} = 3.97$ vs $4.35$) shifted by $\sim 1.06$ SD along the same operating curve. (Token-level uncertainty on $\Delta d'$ is $\pm 0.52$, so equality is not proven either.)

---

### 1. Stage-2 Choice of `B6d`: Defensibility, Scientific Value, Scope, and `B6`

#### 1.1 Defensibility under the pre-written text (`OBJECTIVE_R6.md` §5)
- **Literally compliant on a narrow procedural reading, but driven by a specification/editing loophole.** Section 5 literally gates Stage 2 on *"only if stage 1 meets rules 1 and 3 in at least one arm"*. `B6d` passed Rule 1 (`h = 20 ≥ 12`) and Rule 3 (`q = 0.724 ≥ 0.32`), whereas `B6` passed Rules 1 and 2 (`h = 23`, `k = 58 / ɡ = 0`) and missed Rule 3 by 2 tokens (`137/434 = 0.3157 < 0.32`; sub-panel `34/110 = 0.309 < 0.32`). Refusing to move the `0.32` bar post hoc respects `AGENTS.md` Rule 5.
- **Why the gate itself is defective:** When plain `k` preservation (Rule 2) and the 73-token false-alarm bar (Rule 4) were added after independent review (§6), neither **Rule 5** (still reads *"rules 1-3"*, omitting Rule 4) nor the **Stage-2 release gate** (*"rules 1 and 3"*, omitting Rules 2 and 4) was updated. Consequently, Stage 2 was triggered by an arm that failed **both** plain-`k` rules (`decoded k = 39/73 < 45`; `k judged q = 29/73 = 39.7%` vs bar `≤ 4/73 = 5.5%`) — violating the document's own premise (*"a contrast that cannot be met by damaging the plain twin"*).
- **Procedural violation of §5 before Stage-2 release:** Section 5 also specified Stage-1 readouts that are **absent** from Section 30: the `zˤ` panel counts for `B6d`/`B6`, parent-language replay-dev losses, per-step `twin_active`/`twin_err_true`/`twin_err_twin`/`twin_keep`, and `||lang_film.w[kab]||`. Releasing Stage 2 before reading those diagnostics bypassed required Stage-1 measurements.

#### 1.2 Is `B6d` the scientifically more informative choice?
- **For testing `L_ret` as an isolated mechanism: YES — arguably more informative than `B6` alone.**
  1. `AB6` vs `AB6n` on `B6d` gives a clean 1-factor test of `L_ret` (`--retain-pairs z:zˤ,s:sˤ --retain-weight 1`) with **zero `L_keep` confound**. Had Stage 2 used `B6`, `L_keep` (anchoring to `A-only`) could already stabilize shared weights and create a ceiling effect that hides whether `L_ret` itself adds retention.
  2. Because `B6d` perturbs shared weights aggressively (`q` shifted to `0.724`), it puts `L_ret` under a **high-interference stress test**, avoiding the "retained because the second stage barely moved" failure mode.
  3. Starting `B6d` from `A-only` (which already trained `w[kab]` and Kabyle `k` for 1,000 steps) yields a free diagnostic: whether `B6d`'s `k→q` leak persists once `w[kab]` and Kabyle `k` are already established.
- **For validating a usable continual-learning / consolidation recipe: NO.** Even if `AB6` scores `joint zˤ ≥ 100`, `q ≥ 0.32`, and `h ≥ 12/31`, the resulting checkpoint is still trained with a disqualified objective (`B6d` corrupts `k`), and the Stage-2 acquisition gate (`q ≥ 0.32`, `h ≥ 12/31`) omits `plain k judged q` — so an arm can satisfy Stage 2's acquisition bar purely through unselective `k→q` drift.

#### 1.3 What Stage 2 (on `B6d`) measures vs. does NOT measure
- **Measures:**
  1. **Isolated retention effect of `L_ret` under high Stage-B drift** (`AB6 − AB6n` on `joint zˤ`, `sˤ`, marking vs base, and any collateral cost to `q`, `h`, stopping, and parent languages).
  2. **Whether rev-5's `A→B` forgetting (`110 → 89`) was driven by the repulsive twin gradient** (confounded with `frame_frac = 0.25`): `AB6n` vs rev-5 `A→B` (`89`).
  3. **Whether forgetting resides in `flow_net`** (if `AB6` fails retention and the pre-registered `A-only` `flow_net` swap recovers `zˤ`).
- **Does NOT measure:**
  1. **Valid dual-capability consolidation** (Capability B `ħ` has no valid evaluator; `q` was already seen in `A-only` at `30/110 = 0.273`; and `B6d` fails plain `k` preservation/selectivity).
  2. **Clean separation of `--twin-detach` from `--twin-frame-frac 0.25`** in `AB6n` vs rev-5 `A→B`.
  3. **Whether `L_keep` alone (`B6` without `L_ret`) retains A**, or whether `L_keep + L_ret` over-constrains Stage B.
  4. **Modest retention gains at realistic power:** `A→B` lost `21` tokens relative to `A-only` (`110 → 89`), while §5 states that single-seed `|AB6 − AB6n| < 18` decides nothing. Unless `AB6n` drops well below `89` (or `AB6` climbs near `C_A`), Stage 2 has almost no dynamic range to declare `L_ret` superior over `AB6n` at one seed.

#### 1.4 Should `B6`'s recipe have been run as well, and what would each outcome mean?
- **Should it be run right now? No — wait for Stage-1 telemetry and `AB6n`/`AB6` first.** Spending another ~0.8 GPU-h on a `B6` Stage-2 pair (`AB6n_keep`, `AB6_keep`) before diagnosing why `B6` missed `q ≥ 0.32` (and before testing superior Stage-1 formulations in §4) risks an uninterpretable "retained by freezing" run if `L_keep` holds `AB6n_keep` near `A-only`.
- **If `B6` Stage 2 were run alongside `B6d` (a 2×2 over `L_keep ∈ {0,1}` × `L_ret ∈ {0,1}`), the outcomes separate five hypotheses:**
  1. `AB6n` (`B6d`) forgets A (`<100`), while `AB6n_keep` (`B6`, no `L_ret`) retains A (`≥100`) **and** achieves selective `q` (`≥0.32`, `k` FA `≤6/73`, gaining clearly over `A-only`'s `0.273`): `A-only`'s pretrained `w[kab]` rescues `B6`'s Stage-1 `q` deficit, and `L_keep` alone provides sufficient function-space stability; `L_ret` is redundant.
  2. `AB6n_keep` retains A (`≥100`) **but** fails `q` (`<0.32` or no gain over `A-only`'s `0.273`): retention by freezing; `L_keep` on `A-only` chokes Stage-B plasticity.
  3. Both `AB6n` and `AB6n_keep` lose A (`<100`), while `AB6` (and/or `AB6_keep`) retains A (`≥100`) with genuine Stage-B acquisition: direct proof that edited-text rehearsal `L_ret` carries specific retention that neither removing repulsion nor `L_keep` supplies.
  4. `AB6` (`B6d + L_ret`) fails A (`<100`), while `AB6_keep` (`B6 + L_ret`) passes A (`≥100`) and selective `q`: `L_ret` is overwhelmed by unanchored `B6d` drift, and `L_keep` + `L_ret` are complementary.
  5. Both `AB6` and `AB6_keep` fail A (`<100`), and swapping `A-only`'s `flow_net` restores A: forgetting lives in `flow_net`, which neither `z`-space anchor touches.

---

### 2. Mechanistic Explanation from the Code + Competing Hypotheses & Zero-Training Tests

#### 2.1 What the code actually differentiates (`B6d` vs `B-only` vs `B6`)
In [objective3.py:171–281](upbn/objective3.py#L171-L281):
- **Rev 5 (`B-only`, `detach_twin=False`, `frame_frac=0.0`):** `sel = mask` (all $T_i$ valid frames).
  $$\nabla_\theta L_{\text{twin}}^{\text{r5}} = \frac{p_{\text{equal}}}{B_c}\sum_{i:\,g_i < m} \frac{1}{T_i}\sum_{t=1}^{T_i}\Big(\nabla_\theta e_{\theta,i,t}(\text{true}) - \nabla_\theta e_{\theta,i,t}(\text{twin})\Big).$$
  Because the encoder trains at $20\times$ the backbone rate (`lr_encoder = 2e-4` vs `lr_backbone = 1e-5`, [acquire3.py:119–120](upbn/acquire3.py#L119-L120)), the repulsive term $-\nabla_\theta e_\theta(\text{twin})$ quickly pushes `k` (`→ ɡ`, 25/73) and `h` (`→ 0/31`) away from the marked audio. That raises $e_\theta(\text{twin})$, opens $g_i \ge m$ **early**, and **shuts off the hinge** before `q` is fully converged — while every `q` frame in active steps was also diluted by $1/T_i$ over the whole utterance.
- **Rev 6 detached (`B6d`, `detach_twin=True`, `frame_frac=0.25`, `keep=None`):** `sel` keeps the top $|S_i| = \lceil 0.25\,T_i\rceil$ frames by $\|z_\theta(\text{true}) - z_\theta(\text{twin})\|_2$ ([objective3.py:171–183](upbn/objective3.py#L171-L183)), and `e_twin` runs inside `torch.no_grad()` ([objective3.py:253–256](upbn/objective3.py#L253-L256)):
  $$\nabla_\theta L_{\text{pos}}^{\text{B6d}} = \frac{p_{\text{equal}}}{B_c}\sum_{i:\,g_i < m} \frac{1}{|S_i|}\sum_{t \in S_i}\nabla_\theta e_{\theta,i,t}(\text{true}), \qquad \frac{1}{|S_i|} \approx \frac{4}{T_i}.$$
- **Feature overlap in the encoder ([schema_v3.py:35–62](upbn/schema_v3.py#L35-L62), [phonetics_v2.py:100–101](upbn/phonetics_v2.py#L100-L101), [encoder.py:299–316](upbn/encoder.py#L299-L316)):** Unlike emphatics (`zˤ`), `q` has **no modifier bit** (`x[..., a:b] == 0`). `q` and `k` share identical `is_consonant`, `e1/e2_manner_stop`, `voiced=0`, prosody, `state_*`, `front_norm`, `lang_film.w[kab]`, `ctx_blocks`, `out_proj`, the 24-layer backbone, and `flow_net`. They differ **only** in two one-hot core bits: `e1/e2_place_uvular` (almost untrained in parent G1: 13 pretraining rows) vs `e1/e2_place_velar`.

This produces a **positive-feedback non-shutoff loop**:
1. Descending $\nabla_\theta e_\theta(\text{true})$ on `q`-audio frames with $4\times$ local frame weight (`frame_frac=0.25`) updates the shared stop/dorsal/Kabyle parameters (`additive[manner_stop]`, `w[kab]`, `ctx_blocks`, `out_proj`, backbone, `flow_net`) alongside the untrained `place_uvular` column.
2. Updating shared parameters lowers $e_\theta(\text{twin})$ **at the same time** as $e_\theta(\text{true})$ (pulling `k` toward `q`!).
3. Because $e_\theta(\text{twin})$ drops with $e_\theta(\text{true})$, the gap $g_i = p_{\text{equal}}\,\overline{(e_\theta(\text{twin}) - e_\theta(\text{true}))}$ fails to clear $m = 0.05$, so **the hinge stays permanently open (`twin_active ≈ 1`)**.
4. Staying open delivers sustained $4\times$ local `q` flow supervision for 1,000 steps (raising raw `q` to `0.724`) **precisely by dragging the shared dorsal-stop distribution toward `q`** — shifting the common operating point by $\Delta c = -1.06$ SD (raising `k judged q` to `29/73 = 39.7%` while leaving $d' \approx 0.85$ unchanged!).
5. In `B6`, adding `L_keep` (`w_keep = 1.0`) under `lang_id = 0` ([objective3.py:258–271](upbn/objective3.py#L258-L271)) pins the shared encoder (`additive`, `ctx_blocks`, `out_proj`) and all 24 backbone layers to $\theta_0$ on the exact same `q`-audio frames `sel` — simultaneously blocking shared-parameter drift (restoring `k` to `58/73`), letting $e_\theta(\text{twin})$ stay high (shutting off `L_pos` earlier), and potentially crowding the encoder gradient clip (`clip_grad_norm_(encoder_params, 1.0)`, [acquire3.py:785](upbn/acquire3.py#L785)).

#### 2.2 Five competing explanations and zero-training measurements to separate them

| Hypothesis | Mechanism in code | Decisive measurement on EXISTING checkpoints / generations / logs (0 training) | What separates it |
|---|---|---|---|
| **H1. Shared-parameter co-drift + hinge non-shutoff** (sub-split **H1a**: encoder `additive`/`ctx_blocks`/`w[kab]` vs **H1b**: backbone/`flow_net`) | `L_pos` with `detach_twin=True` updates shared stop/Kabyle weights → `e_twin` falls with `e_true` → hinge never shuts off (`twin_active ≈ 1`) → both `q` and `k` shift toward `q` (same $d'$, $\Delta c = -1.06$). | (1) Read `train_telemetry.jsonl` (`twin_active`, `twin_err_true`, `twin_err_twin`, `twin_gap`, `twin_keep`, `grad_norm_by_group`, `clipping`) for `B6d`, `B6`, `B-only`. (2) CPU encoder geometry on `parent`/`B6d`/`B6`/`B-only`: `||enc(q)-enc(k)||`, `cos(enc(k), enc_parent(k))`, `||w[kab]||`, and module-wise `||θ−θ_0||` (`place_uvular` vs `manner_stop` vs `ctx_blocks` vs `flow_net`). (3) Zero-training chimera (`derive_chimera.py`): `(B6d enc + B6 bb)` vs `(B6 enc + B6d bb)` + `B6d` generated with `lang=None` on the q panel. | H1 predicts `B6d` has falling `twin_err_twin` and persistently high `twin_active` (unlike `B-only` where `twin_err_twin` rises and `twin_active` falls, and `B6` where `twin_err_twin` stays pinned). Chimera + `lang=None` cleanly separates `w[kab]` vs shared encoder (H1a) vs backbone/`flow_net` (H1b). |
| **H2. `judged q` one-vs-rest evaluator threshold / ambiguity bias** | In [identity_calib.py:49–60](experiments/r9/next/identity_calib.py#L49-L60), `judged q` tests $\log p_q - \log \max_{c\neq q} p_c \ge t$. Because real `q` has weak recogniser posterior, $t$ is typically negative. Notice on `B6d` plain `k`: only **5/73** decode `q` (39 `k`, 5 `t`, 12 deleted), yet **29/73** are judged `q`! If `B6d` makes stops muffled/ambiguous (lowering $\max_{c\neq q} p_c$ while $p_q \ge 0.001$), *both* `q` and `k` cross $t$ without genuine canonical uvular `q`. | (1) From already-extracted posteriors of `B6d`, `B6`, `B-only`, `K0b`, `real`: report full greedy-decode confusion matrix of `q` (434 tokens — currently **unreported**!), cross-tab `greedy_decode × judged_q` for `q` and `k`, separate distributions of $\log p_q$ and $\log \max_{c\neq q} p_c$, and **threshold-free continuous ROC-AUC** of `q` vs `k`. (2) CPU acoustic check on existing WAV/FLACs: stop burst spectral centroid & adjacent-vowel F2 transition (uvular `q` lowers burst centroid and F2 relative to velar `k`). | If H2 dominates: `B6d`'s greedy-decoded `q` barely increases over `B-only`, the 24 non-`q`-decoded `k` false alarms come from low $\max_{c\neq q} p_c$ (low-confidence/lenited stops) rather than high $p_q$, and acoustic burst centroid / F2 shows no uvular shift on `k`. If H1 dominates: `p_q` genuinely rises and F2/burst centroid shifts uvular on both `q` and `k`. |
| **H3. `frame_frac = 0.25` concentration & causal smear / degenerate `topk`** | Confounded with `--twin-detach` vs rev-5 `B-only` (`frame_frac=0`). Divides by $0.25\,T_i$ ($4\times$ gradient on `sel`). Also, because `transformer` is causal, a `q` prefix token alters $z$ on downstream frames, so top-25% of $\|z_{\text{true}}-z_{\text{twin}}\|$ spills onto neighboring vowels and downstream `k` tokens in the same utterance (and collapses onto the first 25% of frames when $z_{\text{true}}\approx z_{\text{twin}}$ early). | (1) Forward pass (no training) of `frame_selection(..., 0.25)` on cached Kabyle donor/dev rows at `parent`, `B6d`, `B6`, `B-only`, aligned against CTC timestamps: measure precision/recall of `sel` on true `q`/`ħ` intervals and what fraction of plain `k` frames in those rows fall inside `sel`. (2) On existing `B6d` q-panel generations, stratify `k judged q` (73 tokens) into (a) `k` in utterances with **no `q`** (or before any `q`) vs (b) `k` **after `q`** in the same utterance. | If `k` leaks equally in `q`-free utterances, leak is global (H1), not causal smear. If leak spikes on `k` following `q` and `sel` captures downstream `k` frames, H3 causal smear contributes materially. |
| **H4. Donor/replay exposure imbalance (`contrast_batch` oversampling `q`)** | Every step draws 4 donor + 4 replay rows (`native_loss3`) **plus** 4 `contrast_rows` drawn exclusively from rows containing `q`/`ħ` ([acquire3.py:571–577, 760](upbn/acquire3.py#L571-L577)) after removing 5,081 emphatic rows. When `twin_active ≈ 1`, `B6d` effectively doubles Kabyle `q`/`ħ` presence (with $4\times$ local weight), while parent-language `k` is spread across 7 replay languages (~0.57 rows/lang/step) and carries zero `w[kab]`. | (1) Manifest audit (CPU): count `q`, `k`, `ħ`, `h` token frequencies in B-only `donor_raw`, `contrast_rows`, and `replay_raw` to quantify the exact `q:k` gradient ratio in `B6d` vs `K0`. (2) Score plain `k` in parent languages (`cs, en, it, sw`) on `B6d` vs `B6` vs `parent` (and read `replay_dev` losses in `progress.jsonl`). | If parent-language `k` also degrades and `replay_dev` rises in `B6d` (not `B6`), donor-heavy `L_pos` overwhelmed replay globally. If parent `k` is untouched while Kabyle `k` leaks, replay held language-agnostic `k` and the imbalance is Kabyle-internal. |
| **H5. `L_keep` gradient-clipping & off-manifold `q`-history suppression (explaining `B6`'s `q` drop)** | `L_keep` anchors `z_θ(twin, lang=0)` to $\theta_0$ on `q`-audio causal history (`c_history`) across the shared encoder + 24 backbone layers at `w_keep=1.0`, pooling frames across the batch while `L_pos` averages rows ([objective3.py:189–192, 276](upbn/objective3.py#L189-L192)). Large `L_keep` gradients can also saturate `clip_grad_norm_(encoder_params, 1.0)` ([acquire3.py:785](upbn/acquire3.py#L785)), rescaling `L_pos` down. | From `B6` vs `B6d` `train_telemetry.jsonl` + checkpoints: compare `clipping["upb_encoder"]["clipped_share"]`, `max_norm`, `grad_norm_by_group`, and `||Δ additive[:, place_uvular]||` vs `||Δ transformer||`. | If `clipped_share` and `max_norm` spike in `B6` while `||Δ additive[:, place_uvular]||` is tiny, `L_keep` starved `q` via clip-crowding / backbone anchoring. If `||Δ place_uvular||` is comparable and only shared weights moved less in `B6`, then `B6d`'s extra `0.41` raw `q` was mostly co-drift. |

---

### 3. Uncertainty Analysis: Does One Seed Support "The Local Anchor Trades Leak Against Acquisition"?

#### 3.1 Exact token-level binomial 95% confidence intervals
*(Important statistical caveat: these binomial intervals treat tokens as i.i.d. within one training run. Because tokens cluster within utterances and speakers, true within-seed CIs via speaker bootstrap are **wider**; and with $n_{\text{seed}} = 1$, between-seed training variance is completely unestimated.)*

| Metric | Count | Rate | 95% Wilson CI | 95% Clopper-Pearson CI |
|---|---:|---:|---|---|
| `B6d` plain `k` judged `q` | **29 / 73** | **0.3973** | **[0.2929, 0.5119]** | **[0.2845, 0.5186]** |
| `B6` plain `k` judged `q` | **7 / 73** | **0.0959** | **[0.0472, 0.1850]** | **[0.0394, 0.1876]** |
| `B6` `q` judged `q` (full) | **137 / 434** | **0.3157** | **[0.2737, 0.3609]** | **[0.2722, 0.3617]** |
| `B6d` `q` judged `q` (full) | **314 / 434** | **0.7235** | **[0.6796, 0.7635]** | **[0.6788, 0.7651]** |
| *Context:* real `k` judged `q` | 4 / 73 | 0.0548 | [0.0215, 0.1326] | [0.0151, 0.1344] |
| *Context:* parent `k` judged `q` | 3 / 73 | 0.0411 | [0.0141, 0.1140] | [0.0086, 0.1154] |
| *Context:* `B-only` `q` judged `q` | 180 / 434 | 0.4147 | [0.3693, 0.4616] | [0.3680, 0.4627] |
| *Context:* `B6d` vs `B6` `k` decoded `k` | 39 vs 58 / 73 | 0.534 vs 0.795 | [0.421, 0.644] vs [0.688, 0.871] | [0.414, 0.652] vs [0.684, 0.880] |

**Key contrasts (unpaired Newcombe-Wilson 95% CI; two-sided Fisher exact $p$):**
- `B6d − B6` on `k` judged `q`: **$+0.301\ [+0.164, +0.426]$**, $p = 3.7 \times 10^{-5}$.
- `B6d − B6` on `q` judged `q`: **$+0.408\ [+0.345, +0.466]$**, $p = 1.3 \times 10^{-12}$.
- `B6 − real` on `k` judged `q` (`7/73` vs `4/73`): **$+0.041\ [-0.051, +0.136]$**, $p = 0.53$ (indistinguishable from real speech; even at true $p = 4/73$, $P(X \ge 5) = 0.371$ and $P(X \ge 7) = 0.105$).
- `B6` vs Rule-3 bar (`137/434` vs `0.32`): 95% CI `[0.274, 0.361]` straddles `0.32` almost symmetrically ($P(X \le 137 \mid p = 0.32) = 0.446$).
- **Selectivity (`B6d − B6`):** $\Delta J = +0.106\ [-0.038, +0.251]$; $\Delta d' = +0.028 \pm 0.523$ ($p = 0.92$); $\Delta \log\text{OR} = -0.091 \pm 0.955$ ($p = 0.85$).

#### 3.2 Verdict on the authors' reading
**Not supported as stated.** Within seed `20261209`, the co-movement of `q` ($+40.8$ pp) and `k` ($+30.1$ pp) is far beyond token-sampling noise. However, calling this *"the local anchor trades leak against acquisition"* overreaches for four reasons:
1. **No evidence of a *selectivity* trade-off:** `B6d` and `B6` have essentially identical $d'$ ($0.85$ vs $0.83$) and odds ratios ($3.97$ vs $4.35$), differing by a $-1.06$ SD criterion shift. You have not shown that `L_keep` sacrifices *discriminative* acquisition — only that it removes a shared shift affecting both `q` and `k`.
2. **Two points (`w_keep ∈ {0, 1}`) at one seed do not identify a Pareto frontier:** Seed variance in this project has been large (`K0` vs `K0b` moved stopping `33 → 3/146` and `zˤ` `85 → 72`; held-out `{zˤ, sˤ}` swung `80 → 25 → 65` across 3 seeds).
3. **Unreported clustering & telemetry:** Speaker-bootstrap intervals and `twin_active`/`twin_keep`/clipping logs are missing.
4. **Specificity:** Even if replicated, this is a property of *anchoring the shared backbone under null language on off-manifold `q`-audio at weight 1*, not a general law of local anchoring.

#### 3.3 What a second seed (`20261210`) would need to show
- **To replicate the `B6d` vs `B6` shift (directionally):** In seed 2, (a) `B6d` must again show severe `k` leak (`k judged q ≥ 18/73` [25%], `B6d − B6 ≥ +15` pp with speaker-bootstrap 95% CI $> 0$, and `B6` retaining `decoded k ≥ 45/73`, ahead of `B6d` by $\ge 10$ tokens), **and** (b) `B6d` must again exceed `B6` on `q judged q` by $\ge 20$ pp (speaker-bootstrap 95% CI $> 0$).
- **To distinguish "criterion shift" from "genuine acquisition loss":** Report continuous `q`-vs-`k` ROC-AUC and $d'$ in both seeds. Only if `B6d` beats `B6` on $d'$ / ROC-AUC across both seeds (not just raw `q` TPR!) is there evidence that `L_keep` genuinely costs contrastive acquisition rather than merely shifting the criterion back to `k`.
- **Budget warning:** Even a clean second seed of `B6d` and `B6` only replicates two arms that **both failed Stage 1**. Do **not** spend ~1.0 GPU-h replicating failed arms before testing a better formulation from §4 on seed 1; reserve second-seed budget for an arm that actually passes all four Stage-1 rules.

---

### 4. Alternative Objective Formulations (Zero Coefficient Sweeps)

Notation matches [objective3.py](upbn/objective3.py): $e_{\theta,i,t}(c)$ is per-frame `flow_diag_frames` under shared $(x_0,\tau)$ and dropout draws, $\bar{e}_{\theta,i}(c) = p_{\text{equal}}\frac{1}{|S_i|}\sum_{t\in S_i} e_{\theta,i,t}(c)$ over `frame_frac = 0.25`, $m = 0.05$, $B_c = 4$, `w_twin` unchanged from `B6d`. All GPU-h estimates use ~0.25–0.40 GPU-h per 1,000-step training arm + ~0.25 GPU-h for full Stage-1 readouts (`ħ` sub-panel, full `q` panel, `zˤ` panel).

---

#### (A) Pre-registered Teacher-Capped Contrast (`L_cap`)
- **Loss** (row-mean cap; see nuance below):
  $$g_i^{\text{cap}}(\theta) = \min\!\big(\bar{e}_{\theta,i}(\text{twin}),\; \bar{e}_{\theta_0,i}(\text{twin})\big) - \bar{e}_{\theta,i}(\text{true}), \qquad L_{\text{cap}}(\theta) = \frac{1}{B_c}\sum_{i=1}^{B_c} \max\!\big(0,\; m - g_i^{\text{cap}}(\theta)\big),$$
  with $\bar{e}_{\theta_0,i}(\text{twin})$ under `torch.no_grad()` on the frozen stage-start teacher $\theta_0$ (same audio history, voice, noise, and $\tau$; `twin_keep_weight = 0`).
  Gradient on active rows ($g_i^{\text{cap}} < m$):
  $$\nabla_\theta L_{\text{cap}} = \frac{1}{B_c}\sum_{i:\,g_i^{\text{cap}}<m}\Big(\nabla_\theta \bar{e}_{\theta,i}(\text{true}) - \mathbf{1}\!\big[\bar{e}_{\theta,i}(\text{twin}) < \bar{e}_{\theta_0,i}(\text{twin})\big]\,\nabla_\theta \bar{e}_{\theta,i}(\text{twin})\Big).$$
- **Why no rev-5 collapse & no `B6d` leak:**
  - *No rev-5 collapse:* Once `p` degrades enough that $\bar{e}_{\theta,i}(\text{twin}) \ge \bar{e}_{\theta_0,i}(\text{twin})$, the indicator is identically $0$ — repulsion shuts off strictly at the stage-start parent's baseline and cannot push `h → 0` or `k → ɡ`.
  - *No `B6d` leak:* Whenever shared-parameter drift pulls `k` toward `q`, `k` starts predicting `q`-audio *better* than the parent did ($\bar{e}_\theta(\text{twin}) < \bar{e}_{\theta_0}(\text{twin})$), switching the indicator to $1$ and applying targeted restorative repulsion $-\nabla_\theta \bar{e}_\theta(\text{twin})$ — breaking `B6d`'s co-drift loop without freezing the backbone via `L_keep`.
  - *Implementation nuance:* Cap at the **row-mean** level ($\min(\bar{e}_\theta, \bar{e}_{\theta_0})$), NOT frame-by-frame. Per-frame `min` with a single $(x_0,\tau)$ draw suffers severe Jensen ratcheting ($\mathbb{E}[\min(X,Y)] < \min(\mathbb{E}[X],\mathbb{E}[Y])$), firing repulsion on ~50% of frames even when $\mathbb{E}[e_\theta] = \mathbb{E}[e_{\theta_0}]$.
- **Failure modes:** (1) Residual Jensen ratchet at the row level when $\bar{e}_\theta \approx \bar{e}_{\theta_0}$ can slowly nudge `p` above $\theta_0$; (2) **Kabyle-adaptation conflict:** on non-`q` frames inside `sel`, learning Kabyle prosody/acoustics naturally lowers $\bar{e}_\theta(\text{twin})$ below the Kabyle-naive parent $\bar{e}_{\theta_0}(\text{twin})$, causing false repulsion against benign Kabyle learning; (3) never sees real `k`/`h` audio in the contrast pass.
- **Falsifiable prediction (Stage-1 rules 1–4):** Rule 1 PASS (`h` 15–22/31); Rule 2 PASS (`k` 50–62/73, `ɡ ≤ 4`); Rule 3 PASS (`q` 0.40–0.58 with $d' > 1.2$, beating `B6` by removing `L_keep`); Rule 4 PASS/borderline (`k judged q ≤ 4–6/73`).
- **Minimal controlled experiment:** 1 arm `B6cap` = `B6d` with `--twin-detach` replaced by `--twin-cap-teacher` (1-line flag swap; row-mean cap). Existing controls: `B6d`, `B6`, `B-only`, `parent`. Cost: ~0.35 h train + 0.25 h readouts = **~0.60 GPU-h** (requires small trainer diff + tests + focused review).

---

#### (B) Two-Sided Detached Local Margin (`L_2det`, Zero Repulsion, Real `p` Donor Rows)
- **Loss:** Draw marked contrast batch $\mathcal{B}_m$ (`q`/`ħ` donor rows; twin = `k`/`h`) and plain contrast batch $\mathcal{B}_p$ (real Kabyle `k`/`h` donor rows; counterfactual twin = `q`/`ħ`), both using `frame_frac = 0.25` and `detach_twin = True` (no teacher model):
  $$L_{\text{2det}}(\theta) = \frac{1}{B_m}\sum_{i\in\mathcal{B}_m}\max\!\Big(0,\; m - \big(\text{sg}[\bar{e}_{\theta,i}(p)] - \bar{e}_{\theta,i}(m)\big)\Big) + \frac{1}{B_p}\sum_{j\in\mathcal{B}_p}\max\!\Big(0,\; m - \big(\text{sg}[\bar{e}_{\theta,j}(m)] - \bar{e}_{\theta,j}(p)\big)\Big).$$
  *(Differs fundamentally from the failed rev-2 symmetric margin in §2 Table, which doubled unbounded repulsive gradients at utterance level; here repulsion is identically zero on both sides and frames are local.)*
- **Why no rev-5 collapse & no `B6d` leak:**
  - *No rev-5 collapse:* Zero repulsive gradient anywhere — every gradient minimizes flow error of a true text on its **own real Kabyle audio** (covering `enc`, `w[kab]`, backbone, and `flow_net`!).
  - *No `B6d` leak:* `B6d` leaked because `q` got $4\times$ local positive flow supervision with zero balancing local supervision on real `k`. Under `L_2det`, any drift of `k` toward `q` lowers $\bar{e}_\theta(m)$ and raises $\bar{e}_\theta(p)$ on real `k`-audio, immediately firing the second hinge to restore real Kabyle `k`. Both hinges can shut off simultaneously **only** when distinctive features (`place_uvular` vs `place_velar`, `place_pharyngeal` vs `place_glottal`) carry the separation. No frozen teacher is needed, and `k`/`h` are grounded on-manifold.
- **Failure modes:** (1) Both hinges can stay active together (balanced $4\times$ local positive weight on both `q` and `k`), potentially converging more slowly on `q` within 1,000 steps if `place_uvular` moves slowly without repulsion; (2) scarcity of real `h` rows in Kabyle B-only manifest could cause overfitting on `h` (check `len(plain_h_rows)` on CPU before running; if tiny, draw `h` from both Kabyle and replay!).
- **Falsifiable prediction (Rules 1–4):** Rule 1 PASS (`h` 18–24/31); Rule 2 PASS (`k` 55–65/73, `ɡ = 0`); Rule 3 PASS (`q` 0.40–0.60, $d' > 1.3$ — failing to `<0.32` would cleanly prove balanced positive-only local weighting is insufficient without repulsion); Rule 4 PASS (`k judged q ≤ 4/73`).
- **Minimal controlled experiment:** 1 arm `B6sym` = `B6d` + `--twin-two-sided` (1-line flag: runs a second detached `contrast_terms3` batch on donor rows holding plain `k`/`h` with reversed map `k:q,h:ħ`, without mixing both swaps on the same utterance). Existing controls: `B6d`, `B6`, `B-only`, `K0b`. Cost: ~0.35 h train + 0.25 h readouts = **~0.60 GPU-h**.

---

#### (C) Twin Anchor on the Twin's Own Real Audio from Replay (`L_repk`)
- **Loss:** Keep `B6d`'s `L_pos` on donor `q`/`ħ` rows, and replace `B6`'s off-manifold `L_keep` (which anchored `z(twin)` on donor `q`-audio) with a local anchor on **real `k`/`h`-bearing replay rows** $\mathcal{R}_{k,h}$ (from parent languages `en, it, cs, sw, ...`), where $S_j$ selects the top 25% of frames moved by the counterfactual edit `k→q, h→ħ`:
  $$L_{\text{repk}}(\theta) = L_{\text{pos}}^{\text{B6d}} + \text{local\_anchor}\big(z_\theta(\text{true}_r),\; z_{\theta_0}(\text{true}_r),\; S_{\mathcal{R}}\big) + \frac{1}{|S_{\mathcal{R}}|}\sum_{(j,t)\in S_{\mathcal{R}}} \big\|v_\theta(z_{\theta,j,t},\tau,x_\tau) - v_{\theta_0}(z_{\theta_0,j,t},\tau,x_\tau)\big\|_2^2$$
  *(or purely data-anchored without $\theta_0$ by replacing the anchor with local `flow_diag` $\bar{e}_{\theta,j}(\text{true}_r)$ on $\mathcal{R}_{k,h}$, avoiding teacher VRAM).*
- **Why no rev-5 collapse & no `B6d` leak (and fixes `B6`):**
  - Zero repulsion; and unlike `B6` (which pinned the backbone on off-manifold `q`-audio history), anchoring on real replay `k`/`h` audio leaves the backbone completely free to adapt on Kabyle `q` frames while concentrating preservation (~10–20× tighter than the diluted all-replay anchor in §2 Table) onto `place_velar`/`place_glottal`, shared encoder, and `flow_net` (`v_θ` term fixes `L_keep`'s `flow_net` blind spot).
- **Failure modes:** **The `w[kab]` bypass.** Parent replay rows never carry `lang_id = kab`, so `L_repk` sends zero gradient to `lang_film.w[kab]`. Once the backbone is unpinned on Kabyle `q` frames, `B6d`'s `L_pos` can route the `k→q` leak into `w[kab]` (preserving English/Italian `k` while still leaking Kabyle `k`).
- **Falsifiable prediction (Rules 1–4):** Rule 1 PASS (`h` 19–24/31); Rule 2 PASS (`k` 50–60/73, `ɡ = 0`, unless `w[kab]` absorbs the leak); Rule 3 PASS (`q` 0.45–0.65, well above `B6`'s 0.316); Rule 4 BORDERLINE (`k judged q` 4–12/73 depending on `w[kab]` bypass).
- **Minimal controlled experiment:** 1 arm `B6rk` = `B6` with `--twin-keep-source replay` (1-line flag redirecting `L_keep` from donor `q`-audio twin branch to real `k`/`h` replay rows + `v_θ` match). Existing controls: `B6`, `B6d`, `B-only`. Cost: ~0.35 h train + 0.25 h readouts = **~0.60 GPU-h**.

---

#### (D) Gradient-Routed Contrast on Novel Feature / Modifier Parameters Only (`L_route`)
- **Loss & exact routing (grounded in [encoder.py:128–145, 299–316](upbn/encoder.py#L128-L145)):**
  Main `native_loss3` updates **all** parameters normally (real donor + replay audio). On the contrast pass (`contrast_terms3`, `frame_frac = 0.25`), mask the contrast gradient by binary mask $M_{\mathcal{N}}$ which is `1` **only** on the encoder parameters active on the marked segment and **identically `0`** on the plain twin — specifically, for Stage-1 `q:k, ħ:h` (which have **no modifier bit!**), the columns of `enc.additive.weight` for `{e1_place_uvular, e2_place_uvular, e1_place_pharyngeal, e2_place_pharyngeal}` (and for emphatics, the `pharyngealized` row of `enc.modifier`):
  $$\tilde{\nabla}_\theta L_{\text{route}} = M_{\mathcal{N}} \odot \nabla_\theta L_{\text{twin}}(\theta).$$
  *Exact structural identity:* Because `twin_pack` (`k`, `h`, `z`) has input coordinate `0` on every column in $\mathcal{N}$, $\partial e_\theta(\text{twin}) / \partial \theta_{\mathcal{N}} \equiv 0$ identically! The contrast pass therefore delivers **strictly zero gradient** to `front(k)`, `front(h)`, `w[kab]`, `ctx_blocks`, `out_proj`, backbone, and `flow_net`.
- **Why no rev-5 collapse & no `B6d` leak:** It is mathematically impossible for `L_route` to corrupt `k`/`h` or pull shared stop parameters toward `q`; the *only* way `L_route` can reduce the hinge is to move `place_uvular` / `place_pharyngeal` into a distinct direction in `d_enc` space, while ordinary `L_flow` trains the backbone/`flow_net` without `q`-biased oversampling.
- **Failure modes:** (1) **Backbone/`flow_net` bottleneck:** because `q` is a new acoustic place not composed zero-shot (`FINDINGS.md`), if `q` needs extra backbone/`flow_net` gradient beyond `L_flow` in 1,000 steps, `L_route` may plateau near `K0b`'s `0.30`; (2) **`front_norm` LayerNorm overshoot ([encoder.py:311](upbn/encoder.py#L311)):** unconstrained growth of `||additive[:, place_uvular]||` can swamp `manner_stop` and `voiceless` inside `front_norm`, causing `q` to lose stop identity (the exact core-lane analog of seed-2's modifier overshoot in §28.5!).
- **Falsifiable prediction (Rules 1–4):** Rule 1 PASS (`h` 18–23/31); Rule 2 PASS (`k` 55–63/73, `ɡ = 0`); Rule 4 PASS (`k judged q ≤ 4/73`); Rule 3 **diagnostic split** — PASS (`0.40–0.55`) if `q` is encoder-bottlenecked, FAIL (`0.25–0.31`, matching `K0b`) if `q` is backbone/`flow_net`-bottlenecked.
- **Minimal controlled experiment:** 1 arm `B6route` = `B6d` + `--twin-route-novel` (1-line flag installing a contrast-pass gradient mask on `M_N`, inferred automatically from `true_features > twin_features`). Existing controls: `B6d`, `B6`, `K0b`, `B-only`. Cost: ~0.30 h train (no teacher!) + 0.25 h readouts = **~0.55 GPU-h**.

---

#### (E) Classifier-Free / Posterior-Matching Formulation (`L_post`)
- **Loss:** Under shared $(x_0, \tau)$, the flow-matching error difference defines the Diffusion-Classifier log-odds $\ell_i(\theta) = \beta\big(\bar{e}_{\theta,i}(c^-) - \bar{e}_{\theta,i}(c^+)\big)$ between true text $c^+$ and twin $c^-$. Fix $\beta$ **analytically** to the existing margin $m=0.05$ at label-smoothing $\varepsilon = 0.05$: $\beta = \frac{1}{m}\log\frac{1-\varepsilon}{\varepsilon} \approx 58.9$ (no sweep). Apply two-sided label-smoothed KL posterior matching over marked rows $\mathcal{B}_m$ (`c+ = m, c- = p`) and real plain rows $\mathcal{B}_p$ (`c+ = p, c- = m`):
  $$L_{\text{post}}(\theta) = \frac{1}{B_m}\sum_{i\in\mathcal{B}_m} D_{\text{KL}}\!\big(\text{Bern}(1-\varepsilon)\,\|\,\text{Bern}(\sigma(\ell_i))\big) + \frac{1}{B_p}\sum_{j\in\mathcal{B}_p} D_{\text{KL}}\!\big(\text{Bern}(1-\varepsilon)\,\|\,\text{Bern}(\sigma(\ell_j))\big),$$
  whose gradient w.r.t. $\ell_i$ is $\sigma(\ell_i) - (1-\varepsilon)$.
- **Why no rev-5 collapse & no `B6d` leak:**
  - *Self-bounding equilibrium:* Unlike ReLU hinge or unsmoothed BCE, $L_{\text{post}}$ has a unique finite stationary point at $\bar{e}(c^-) - \bar{e}(c^+) = m$; past $m$, the gradient **reverses sign**, preventing runaway distortion of $c^-$.
  - *Two-sided Bayes calibration aligned with CFG=2:* Every `k`/`h` is supervised as $c^+$ on real `k`/`h` audio (blocking `k→ɡ`, `h→0`, and `k→q` leak simultaneously) while matching the conditional log-likelihood ratio used by CFG guidance at inference (`CFG=2`).
- **Failure modes:** (1) **High single-draw logit variance:** with a single $(x_0,\tau)$ draw per frame, $\beta \approx 59$ can saturate $\sigma(\ell_i)$ onto random noise unless `fbm > 1` is also used in the contrast pass (raising compute); (2) **Nonzero repulsion below $1-\varepsilon$:** if Kabyle has very few real `h` rows, $\mathcal{B}_p$ overfits those few `h` contexts while $\mathcal{B}_m$ still repels `h` broadly across diverse `ħ` rows.
- **Falsifiable prediction (Rules 1–4):** Rule 1 PASS (`h` 14–22/31; fails only if real `h` donor rows are scarce); Rule 2 PASS (`k` 52–64/73, `ɡ ≤ 2`); Rule 3 PASS (`q` 0.45–0.65, $d' > 1.4$); Rule 4 PASS (`k judged q ≤ 4/73`).
- **Minimal controlled experiment:** 1 arm `B6post` = `B6d` + `--twin-posterior-eps 0.05` (1-line flag replacing detached hinge with two-sided smoothed KL posterior matching). Existing controls: `B6d`, `B6`, `B-only` (and `B6sym` to isolate soft repulsion vs zero repulsion). Cost: ~0.40 h train + 0.25 h readouts = **~0.65 GPU-h**.

---

#### (F) Plain Supervision + Targeted Oversampling of Minimal-Pair / Target+Twin Rows (`L_plain-os`, No Contrast Term)
- **Loss:** Pure ordinary flow matching + EOS (`--twin-weight 0`, zero contrast pass, zero teacher):
  $$L_{\text{plain-os}}(\theta) = L_{\text{flow}}(\mathcal{B}_{\text{os}}) + w_{\text{eos}} L_{\text{eos}}(\mathcal{B}_{\text{os}}),$$
  changing **only** the donor half (`n_donor = 4`) of each batch from uniform donor sampling to a balanced quota: 2 rows containing marked targets (`q`/`ħ`, prioritizing rows that also contain `k`/`h` or near-minimal pairs) + 1 row containing plain twins (`k`/`h`) + 1 uniform donor row (keeping `donor_share = 0.5`, `replay = 4`, `fbm = 4`).
- **Why no rev-5 collapse & no `B6d` leak:** Pure MLE on real speech — zero repulsion (`K0`/`K0b` already preserved `h = 20–21/31`, `z = 21–24/24`), and balanced real `k`/`h` + `q`/`ħ` exposure in Kabyle means any `k→q` leak strictly increases `L_flow` on the oversampled real `k` rows. Meanwhile, it matches the $2\times$ `q`/`ħ` row exposure that `contrast_batch` gave `B-only`/`B6d` without distorting the `flow_diag`/`flow_distill`/`eos` ratio.
- **Failure modes:** (1) Utterance-level `L_flow` weights every frame equally, so short stop bursts (~5% of frames) may still separate more slowly than frame-localized losses at 1,000 steps; (2) repeated passes over rare `h` rows can increase memorization or stopping regression.
- **Falsifiable prediction (Rules 1–4):** Rule 1 PASS (`h` 18–23/31); Rule 2 PASS (`k` 55–65/73, `ɡ = 0`); Rule 3 PASS (`q` 0.34–0.48, improving on `K0b`'s already-close `0.297` full-panel; failing `< 0.32` cleanly proves exposure alone is not enough); Rule 4 PASS (`k judged q ≤ 4/73`).
- **Minimal controlled experiment:** 1 arm `B0os` = `B-only` with `--twin-weight 0 --oversample-pairs q:k,ħ:h` (1-line recipe change; and optionally `K0os` on all-Kabyle directly matched to `K0`/`K0b`/`K0L`). Existing controls: `K0b`, `K0L` (once read), `B-only`, `B6d`, `B6`. Cost: ~0.23 h train (fastest arm — no contrast pass!) + 0.25 h readouts = **~0.48 GPU-h**.

---

#### 4.7 Ranking by Expected Information per GPU-Hour

| Rank | Formulation | Cost (1 arm + readouts) | Why this rank |
|---:|---|---:|---|
| **1** | **(F) Plain + targeted oversampling (`B0os` / `K0os`)** | **~0.48 GPU-h** | Cheapest, zero objective complexity, zero teacher, highest leverage for BOTH Track S and Track R. `K0b` is already at `0.297` full-panel `q` with uniform sampling; if `K0L` (already running) or `B0os` clears `≥ 0.32` with clean twins, every bespoke contrast loss is immediately unnecessary for Track S. If it fails despite $2\times$ exposure, it rigorously proves frame-local/contrastive supervision is required. |
| **2** | **(B) Two-sided detached local margin (`B6sym`)** | **~0.60 GPU-h** | Cleanest direct fix to `B6d`'s exact asymmetry with zero repulsion, zero teacher, zero `w[kab]` bypass, and on-manifold `flow_net` supervision. Directly falsifies whether repulsion is needed at all once positive local supervision is balanced. |
| **3** | **(A) Teacher-capped contrast (`B6cap`, row-mean `min`)** | **~0.60 GPU-h** | Already pre-registered in §5 and immediately promoted to #1 if (F) and (B) fail Rule 3 (proving bounded repulsion is necessary) or if real Kabyle `h` rows are too scarce for (B). Ranked behind (F)/(B) only because it uses a teacher model, stays off-manifold (`q`-audio only), and carries the Kabyle-adaptation/Jensen-ratchet risk. |
| **4** | **(D) Gradient-routed novel features (`B6route`)** | **~0.55 GPU-h** | High *mechanistic* value per GPU-h (no teacher, mathematically guaranteed zero twin damage, simultaneously tests whether `q` is encoder- vs backbone-bottlenecked), but higher risk of Rule-3 ceiling (`front_norm` overshoot / backbone bottleneck for novel places) and encoder-specific. |
| **5** | **(C) Real-replay-audio twin anchor (`B6rk`)** | **~0.60 GPU-h** | Diagnoses `B6`'s off-manifold `q`-audio conflict cleanly, but strictly dominated by (B) because parent replay rows bypass `lang_film.w[kab]`. |
| **6** | **(E) Two-sided posterior matching (`B6post`)** | **~0.65 GPU-h** | Elegant and CFG-aligned, but highest variance ($\sigma(\beta\hat{g})$ on single draws), adds $\beta$-scale sensitivity, and bundles two factors (two-sided real `p` data + soft bounded repulsion) that (B) and (A) separate more cleanly one at a time. Run only if (B) under-acquires `q` and (A) shows residual noise-ratchet twin damage. |

*(First do the zero-GPU checks in §2.2 + read `K0L` before queuing any of these!)*

---

### 5. Plain Supervision vs. Any Contrast Term for Track S (Generational Promotion)

#### 5.1 Burden of proof in Track S
Track S ([SUPERVISED_TRACK.md](docs/SUPERVISED_TRACK.md) §§1, 6, 10.7) exists to promote ONE consolidated checkpoint generation after generation ($G_1 \to G_2 \to G_3 \dots$). Any contrast term carries structural multi-generation costs:
- Manual per-language phonological pair engineering (`--twin-pairs` does not automatically generalize to French, German, Korean, etc.);
- Broken `--resume` contract (rev 6 refuses `--resume`);
- 1.5–2× higher wall-clock GPU cost per step (so **compute-matched** plain supervision gets 1,500–2,000 steps for the exact budget of 1,000 contrast steps!);
- Compounding plain-twin erosion across generations: even a 4–5% leak or twin loss per generation compounds disastrously across 5–10 generations.

Meanwhile, plain supervision (`K0`, `K0b`) **already** preserves plain twins (`h = 21, 20/31`; `z = 21, 24/24`), matches base identity (`decoded z = 120, 129/150`), and reaches **`0.297` full-panel `q` in `K0b` — statistically indistinguishable from `B6`'s `0.316` (`Δ = −0.018 [−0.079, +0.043]`)** in just 1,000 uniform steps (~1.3 passes over 3,000 rows), while `K0L` (2,000 steps) is not even read yet!

Therefore, keeping ANY contrast term in Track S's **default** recipe is justified **only** if matched evidence shows:
1. **Plain supervision fails even at matched compute / exposure** (`K0L` at 2,000 steps and/or `K0os` targeted oversampling still plateaus below the acquisition bar — not merely under-trained at 1.3 passes);
2. **The contrast term delivers a replicated, net-selective acquisition gain** (on joint identity and $J = \text{TPR}-\text{FPR}$ / $d'$, never raw recall alone);
3. **Zero plain-twin collapse and zero false-alarm leak** across all plain twins;
4. **No hidden regressions** on parent-language PER, stopping, speaker similarity, or `--resume`; and
5. **Cross-language generality** (otherwise it belongs as an opt-in targeted tool for specific contrast-failing languages, NOT the Track S default).

#### 5.2 Pre-registered decision rule for adopting contrast term `X` into Track S
**Setup:** Same parent (`W2-HYBRID` EMA), same donor/replay manifests, **compute-matched** plain baseline (`K0_matched`: 1,500–2,000 steps or `K0os` equal GPU-h to `X` at 1,000 steps), **2 acquisition seeds** (`20261209`, `20261210`) for both `plain` and `X`, evaluated on `zˤ` (150/24), `sˤ` (57/45), full `q` (434/73), `ħ` sub-panel (31 `h`), and parent preservation (188 items).

**Adopt `X` over plain ONLY IF ALL FIVE gates pass (fail-closed):**
1. **Plain-deficit gate (necessity):** `K0_matched` fails acquisition in at least one seed or pooled mean (`joint zˤ < 100/150` OR full-panel `q judged q < 0.32` with `k` FA `≤ 0.08`). If compute-matched plain passes both with intact twins, **KEEP PLAIN**.
2. **Net-selective superiority gate (efficacy, BOTH seeds):** `X` beats `K0_matched` in **each seed** by `Δ(joint zˤ) ≥ +15/150` and/or `Δ(q Youden J = TPR_q − FPR_k) ≥ +0.10` with paired speaker-bootstrap 95% CI excluding `0`, **and** meets absolute bars (`joint zˤ ≥ 100/150`, full `q ≥ 0.35`, greedy-decoded `q` non-decreasing vs `plain`).
3. **Plain-twin safety gate (BOTH seeds):**
   - `plain h decoded h ≥ 12/31` AND within 4 tokens of `plain`;
   - `plain k decoded k ≥ 45/73`, `decoded ɡ ≤ 6/73`;
   - **`plain k judged q ≤ 6/73` in each seed AND pooled `≤ 10/146` (`≤ 6.8%`)** *(replaces the underpowered `≤ 4/73` single-seed bar, which falsely rejects a true real-speech rate $p=4/73$ 37.1% of the time; this two-seed rule passes a 5.0% model 82.9% [5.48%: 75.6%] of the time while rejecting a 10% leak 89.8%, a 15% leak 99.84%, and a 40% leak $>99.99\%$ of the time)*;
   - `plain z decoded z ≥ 20/24` AND `z` false alarm `≤ plain + 2/24`.
4. **Multilingual & stopping non-inferiority gate (BOTH seeds):** No calibrated parent language (`cs, en, it, sw`) PER worse than `plain` by `> 0.03` (or anchor by `> 0.05`); frame caps not worse than `plain` by `> 3/188` on preservation (`> 2` in any language) or `> 5` on any Kabyle panel.
5. **Default-recipe promotion gate (vs opt-in only):** Bit-exact `--resume` verified and at least one non-Kabyle language (e.g., French or a distant language) shows either a replicated gain or strict non-inferiority without fragile hand-written pair lists. Failing Gate 5 while passing Gates 1–4 admits `X` strictly as an **opt-in** for contrast-failing languages, never the default.

---

### 6. Acquisition vs. Retention: Remaining Confounds and What Existing Controls Bound

| Confound in "A retained after B" (`joint zˤ` of 150) | Already bounded by existing controls? | Exact gap that REMAINS unbounded |
|---|---|---|
| **1. Continuation drift** (optimizer steps, constant LR, EMA reset, replay alone without conflicting B data) | **Largely bounded** by `A→replay only` (`AR`: `107` vs `A-only` `110`, `A→B` `89`; §28.1–28.2). | One seed only; `AR` sees **zero Kabyle rows** (so `lang_film.w[kab]` receives zero gradient, leaving Kabyle-channel drift unbounded), and per [acquire.py:23–25](upbn/acquire.py#L23-L25) a `--donor-share 0` run at batch 8 doubles replay batch size unless halved. Notice `AR` still eroded `q` (`30 → 19`). |
| **2. Evaluator validity for B ("retention without B" / freezing)** | **NOT bounded** for `ħ` (`Rule 2 FAILED`: `A-only` scored `0.70` vs ceiling `0.40`). `A→B`, `B→A`, `C_B`, `MERGE` provide **zero** valid evidence on B. | Substituting `q ≥ 0.32` in R6 Stage 2 is **still confounded**: (a) `A-only` *already* trained on `q` and starts at `30/110 = 0.273` (only +5 tokens below `0.32`!), so `q` is not an A-disjoint capability and a nearly frozen arm can cross `0.32`; (b) Stage 2 omits a `plain k` false-alarm bar, so unselective `k→q` leak satisfies `q ≥ 0.32`. |
| **3. Order effects & recency bias** | **Partially bounded** by `B→A` (`116, 111` vs `A→B` `89, 85`, replicated across 2 seeds, §29.1), `C_A` (`130`), and rehearsal `A→J` (`121`, §29.2). Proves B does not permanently block learning A afterwards and A's rows prevent/reverse loss. | Because B (`ħ`) has no valid evaluator, `B→A` **cannot separate pure recency (last-task-wins symmetrically: `B→A` keeps A and forgets B!) from asymmetric interference**. And `q` appears in both A-rows and B-rows, so `q` gets 2,000 steps in both orders. |
| **4. Stopping regressions & alignment survivorship** (`FINDINGS.md` OWN-32: unaligned items dropped from rates) | **Only weakly bounded** by low Kabyle cap counts (`0–2/146`) in the NC1 rev-5 arms (§28.1). | **No alignment coverage, paired common-sample counts, or missing-token worst-case bounds** are reported in §§28–30 (violating `AGENTS.md` Rule 2). Even at `0` caps, deletion rates vary sharply (`B6d`: 12/73 plain `k` deleted). Comparisons to `K0` (`33/146` caps) or `chimera`/`modscale` (`27–33/146` caps) are directly survivorship-confounded. Parent-language stopping regresses in **every** tested continuation (`6–22/188` vs `0/188`) and is unreported for `C_A`, `AR`, `A→J`, `B6d`, `B6`. |
| **5. Linear weight-space interference / encoder vs backbone locus** | **Bounded (linear merge)** by `MERGE100`/`MERGE050` (§29.3): low cosine `0.27` still destroys plain twins (`h=0`, `k=0`) and degrades parent languages (`en +0.058`), ruling out naive task-vector addition. **`ABE0`** (§29.2) proved rev-5 plain-`h` collapse goes through the encoder (`h=22/31`). | **`ABE0` (`joint zˤ = 98` vs `89`) is INCONCLUSIVE** (+9 tokens inside seed spread), leaving the locus of `zˤ` forgetting (encoder vs backbone vs `flow_net`) unbounded. |
| **6. Single-panel / single-segment proxy + pharyngeal overlap + raw-vs-EMA fork + single gen seed** | **NOT bounded** by any existing control. | (a) Capability A is 5 emphatics, yet only `zˤ` (150 tokens, 24 plain `z` twins with $\pm 15\text{–}20$ pp CI) decides; `sˤ` dropped proportionally *more* in `A→B` (`26 → 20/57`, vs `32` in `C_A`/`AR`), and `ðˤ`/`tˤ`/`rˤ` are untabled. (b) Stage B (`ħ`, `ʕ`) shares **pharyngeal constriction** with Stage A (`zˤ`–`rˤ`) and shares Kabyle `w[kab]`/speakers — likely *masking* forgetting relative to a disjoint second language. (c) Stage 1 starts from `W2-HYBRID` **EMA**, while Stage 2 starts from `A-only` **raw** weights (`NEXT_CYCLE.md` line 126) with an EMA reset on fork. (d) All NC1 panels use 1 generation seed (`seed 11`) and Kabyle voices only (zero cross-voice retention check). |

---

### 7. Audit of Section 30: Overstatements and Bookkeeping Errors

#### 7.1 Statements in Section 30 stronger than their evidence

1. **§30.1: *"removing the repulsive gradient ends the collapse of the plain twin (h 0 → 20)"***
   - **Two overstatements:** (a) `B6d` vs `B-only` **confounds** `--twin-detach` with `--twin-frame-frac 0.25` (rev-5 `B-only` used `0.0`); §5 explicitly noted they are *"stated, not separated"*, yet §30.1 drops the caveat and attributes the effect solely to removing repulsion. (b) It saved `h`, **not** "the plain twin" generally: plain `k` still degraded sharply in `B6d` (`decoded k`: `60/73 → 39/73`, $\Delta = -28.8$ pp `[-42.1, -13.7]`, 12 deleted, `29/73` judged `q`).
2. **§30.1: *"and does not cost acquisition"* / *"q acquired MORE than revision 5 (0.72 vs 0.41)"***
   - Violates `AGENTS.md` Rule 2 (*"High recall alone is not capability"*). With `k` false alarms (`29/73 = 0.397` vs `B-only`'s `2/73 = 0.027`), `B6d` has **lower** net selectivity ($J = +0.326$ vs `B-only`'s $+0.387$; $\Delta J = -0.061\ [-0.195, +0.073]$) and **half the discriminability** ($d' = 0.85$ vs $1.71$, $p = 0.015$). Furthermore, greedy-decoded phones for `B6d`'s 434 `q` tokens are not even reported.
3. **§30.1: *"without any repulsion the new segment generalises onto its plain twin instead (k judged q 29 of 73), the mirror image of the revision-5 defect."***
   - Plain supervision (`K0`, `K0b`) also has zero repulsion and keeps plain twins intact (though `K0`/`K0b` plain `k` is unreported!). The leak is not caused simply by "absence of repulsion", but by asymmetric $4\times$-localized positive-only `L_pos` without balanced `k` supervision — and it is observed on `q:k` only (1 seed; `h→ħ` is unmeasurable).
4. **§30.1: *"The local anchor trades that leak against acquisition."***
   - Overstates 1 seed and 2 operating points (`w_keep ∈ {0,1}`) with identical $d'$ ($0.85$ vs $0.83$, $p=0.92$) and zero telemetry read (`twin_active`, `twin_keep`, `||w[kab]||`).
5. **§30.2: *"`B6d`'s ... is the only arm in which the second stage demonstrably happens ... and `B6`'s recipe sits under that bar alone"***
   - `B6d`'s `q = 0.724` with `39.7%` false alarm on `k` does **not** prove selective Stage-B acquisition, while `B6`'s `137/434 = 0.3157` sits within 0.2 SE of `0.32` ($P(X \le 137 \mid p=0.32) = 0.446$) at the exact same $d' = 0.83$ and 4× fewer false alarms (`7/73`, statistically indistinguishable from real speech `4/73`, $p = 0.53$).
6. **§30.2: *"the leak is read again in both stage-2 arms (full q panel) and decides nothing about retention."***
   - Unselective dorsal-stop drift in Stage 2 directly undermines the Stage-2 acquisition gate (`q ≥ 0.32`) and prevents any valid claim of dual-capability retention+acquisition.
7. **§30.3 (`K0b` rule 3): *"about at the twin-term arm's level in one seed"***
   - **Factually overstated.** The twin-term seen arm's sub-panel `q` is **`0.364` (`40/110`)** (`B-only` is `0.418`, `46/110`; full-panel seen is `0.35`). `K0b` is **`0.264` (`29/110`)** — a **10.0 pp deficit** vs the seen arm (`Δ = -0.100 [-0.219, +0.022]`; pooled `K0 + K0b = 54/220 = 0.245 [0.193, 0.306]`). The author conflated the pre-registered **bar `0.26`** (which was set `0.10` *below* the twin-term arm!) with the twin-term arm's own level (`0.36`).
8. **§30.3 (`K0b` rule 4): *"it is seed-dependent, not a property of plain supervision."***
   - **Premature and overstated:** (a) `K0b`'s parent-language preservation panel (where `K0` had **22/188** caps, worst of all arms) is **not yet scored**; (b) `K0b` still has `3/146` (`zˤ`) and **`6` caps on the `q` panel** (denominator unstated) vs `0/0/0` in `B-only` and `B6d`; and (c) 1 of 2 seeds collapsing to `33/146` caps is a 50% seed failure rate, not evidence that plain supervision avoids stopping regression.

#### 7.2 Prediction, Rule, and Required-Readout Bookkeeping Errors

1. **Splitting conjunctive pre-registered predictions in §30.1:**
   - Prediction (i) (*"`B6d` already preserves plain h **and** k"*) is a conjunction — plain `k` failed Rules 2 and 4, so **Prediction (i) FAILED** (recording *"HELD for h, FAILED for k"* softens a falsification of the claim *"the damage came from the repulsive gradient"*).
   - Prediction (ii) (*"q is lower than in B-only **in both arms** but above 0.15"*) **FAILED** (`B6d` went `+0.309` higher, opposite sign); splitting it into *"FAILED for `B6d`, HELD for `B6`"* credits half of a failed mechanistic prediction.
2. **Missing prediction tally in §30.3 (`K0b`):**
   - `SUPERVISED_TRACK.md` §9 pre-registered 4 predictions for `K0`, tallied in §29.5. Section 30.3 **omits the prediction tally completely** for `K0b` — omitting in particular that prediction (iv) (*"stopping regresses as in every continuation"*) **failed** on `K0b`'s Kabyle panels and remains **unscored** on its preservation panel.
3. **Rule-3 verdict mismatch in §30.3 (`K0b`):**
   - Under `SUPERVISED_TRACK.md` §9 Rule 3, `≥ 0.26` triggers *"q did not need the twin term either"* (`K0b`: `0.264`, MET) while `0.12 < q < 0.26` is in-between (`K0`: `0.227`). Section 30.3 neither records the formal split verdict cleanly nor reports `K0b`'s plain `k` (`decoded k` and `judged q`) even though `K0b` was clearly scored on the full `q` panel (`0.297` reported in prose).
4. **Rule-renumbering / gate inconsistency carried from `OBJECTIVE_R6.md` §5 into §30.1–30.2:**
   - `OBJECTIVE_R6.md` §5 Rule 5 reads *"B6 against B6d on rules 1-3"* (forgetting to update after Rule 2 `plain k` was inserted and twin false alarm shifted to Rule 4), yet §30.1 item 5 silently includes Rule 4 (`7 against 29`) — right scientifically, inconsistent with the written rule. Meanwhile, §30.2 enforces the exact same un-updated Stage-2 gate (*"rules 1 and 3"*) literally, bypassing Rules 2 and 4.
5. **Pre-registered fallback trigger framing (§30.1):**
   - Under §5's literal wording (*"if a twin is preserved (rules 1, 2) but q is lost (rule 3 below 0.32)"*), `B6` **did** trigger the fallback (Rule 4 was not in the trigger clause), yet §30.1 inconsistently calls `B6` *"lower acquisition, not none"* in item 3 and then *"q lost ... by 2 tokens"* two paragraphs later.
6. **Five pre-registered Stage-1 readouts & mandatory reporting fields omitted from §30:**
   - Omitted despite being explicitly required by `OBJECTIVE_R6.md` §5: (1) `zˤ` panel counts for `B6d`/`B6`/`B-only` (only frame caps shown); (2) replay-dev losses per parent language; (3) per-step `twin_active`, `twin_err_true`, `twin_err_twin`, `twin_keep`; (4) final `||lang_film.w[kab]||`.
   - Omitted despite `AGENTS.md` Rule 2: (5) alignment coverage, paired common-sample results, missing-sample bounds, integer numerator for `B6d` (`314/434` never printed in §30), greedy-decoded breakdown of `q` tokens, `q`-panel utterance denominator for cap counts, and `12/73` unaccounted plain-`k` decodes in `B6d` (`39+0+5+5+12 = 61` of 73).
   - Minor table provenance slip: §30.3 cites `K0` `sˤ` joint = `14 of 57` in prose even though §29.5's `K0` table did not report `sˤ`.

---

### What Was NOT Verified

No GPU jobs, training runs, CPU model evaluations, or pytest suites were executed, and no audio files, raw `reviews/20261212_nc1/tables/c5_*` files, or `train_telemetry.jsonl` logs were read directly (only the counts printed in sections 28–30 plus static inspection of the linked repository source files and exact statistical calculations in Python). All mechanistic diagnoses in §2 and predictions in §4 remain **HYPOTHESIS** until the listed zero-training checks and controlled GPU runs are performed.
