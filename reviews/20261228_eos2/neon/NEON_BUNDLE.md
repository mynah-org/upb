# Neon High independent review — UPB EOS/temporal architecture, round 2

You are an independent scientific co-investigator. Read-only review: do not
propose editing files, running commands, or launching jobs. Classify every
material claim as measured fact vs hypothesis. Your first line must confirm:
"MARKER CONFIRMED <n> files" and you must quote the END OF INPUT marker at
the end of this bundle verbatim in your last line.

Context: UPB is a compact multilingual TTS backbone (Pocket-TTS-derived,
single causal transformer stream, IPA prefix + voice prefix + acoustic
frames at 12.5 fps, EOS decided by a head on the acoustic latent z with a
countdown in serving). Repeated phonetic acquisitions succeed; temporal
generation (stopping, terminal silence, premature stops) is fragile.
Frozen-state EOS monitors were falsified as a class (linear probes on
frozen hidden states incl. an EOS tap carrying completion information do
not beat baselines free-running); induced representations via backbone
adaptation remain open. Previous round adopted: P0 = IPA-prefix
attention-cursor diagnostic + on-manifold flow-feedback training;
P1 = factorised linguistic-completion x acoustic-ending heads;
P2 = stop-gradient twin aux after words[] QA. This round audits the real
attention implementation, prototypes P0/P1 on CPU synthetics, revises a
causal terminal-silence gate, designs shared temporal supervision, and
prepares acquisitions.

## Questions

Q1 (P0 attention cursor): Given the audited implementation (diagnostic
extraction via SDPA side-band proxy; training-time terminal EOS slot;
CFG row 0 conditional), is the attention-cursor diagnostic well-posed?
Which confounders (attention sink, row-0-only signal, capture-vs-nocapture
97/100 non-identity, term10 off-by-one) could fake or mask a cursor?
Critique the falsification gates in the prototype README. Is
diagnostic-only extraction truly zero-overhead, and what gate proves it?

Q2 (P0+P1 factorisation): The CPU synthetic result is: with hard negatives
in training all head families saturate; only under compositional holdout
does conditional factorisation compose. Is the proposed LAN requirement
(hold out C x A cells from aux supervision) sufficient and identifiable?
What alternative simpler mechanisms beat factorisation here? Where can
target leakage or clock-only shortcuts enter through the A head
(silence-age definition) or the cursor features?

Q3 (combined P0+P1): Are the ablation switches (cursor-only / heads-only /
both / parent pass-through) identifiable as designed, or do interactions
(on-manifold feedback changing the very attention the cursor reads)
break attribution? Propose the minimal discriminating experiment matrix.

Q4 (terminal-silence gate v2): One false cut is proved unavoidable by any
energy-only causal rule (17.5 s pause). Is the pause-adaptive hangover +
completion-conditional backstop design sound, and is retaining 63% of
legit savings at 0 false cuts (proxy) the right operating point vs the
oracle? What would you require before any serving use?

Q5 (shared temporal state + rate): The temporal design proposes one
per-frame trunk (progress, boundary distance, pause-now) with rate as a
separate prefill scalar, and attributes rate non-transfer to learned
pooling from prompt/content decorrelation. Attack this: alternative
mechanisms, identifiability of the C-1 battery predictions, and whether
the shared trunk risks the same clock-shortcut failure. Rank P0/P1/P2
vs the shared-state screen by expected information per GPU-hour.

End with a clear verdict per question: PURSUE / REVISE / DROP, plus the
single most informative next experiment.


===== FILE: reviews/20261228_eos2/attention/ATTENTION_AUDIT.md =====
# Attention audit — UPB / Pocket-TTS transformer (Mac-only, read-only)

Date: 2026-12-28. Scope: source actually in this repo (`upbn/`, pinned
evaluator, TF/free-run instrumented loops). No SSH, no GPU, no checkpoint
load, no worker artifact read. The backbone transformer itself
(`pocket_tts`, imported from an external `--pocket-root` on workers) is
**not in this repo**; every claim about its internals below is either
inferred from in-repo call sites / captured shapes or marked UNVERIFIED.

Verdict up front: **diagnostic-only extraction of per-frame attention to
the IPA prefix is feasible with the already-proven SDPA side-band
pattern, at near-zero serving cost when the proxy is not installed, and
with a bounded, summaries-only storage cost when it is. It is not a
validated serving signal**: the causal (ablation) form over the tested
heads is falsified, the head-averaged aggregate is a measured null, and
an attention cursor as a *readout* is unbounded by, and must still earn
itself against, the M1/G1 frozen-readout closures (§7).

## 1. Where attention is computed — one causal stream, no cross-attention

- The UPB encoder has **no attention at all**. `UPBEncoder.forward`
  (`upbn/encoder.py:454-461`) is front-end → language FiLM → two
  depthwise-conv `ContextBlock`s (kernel 3 then 5,
  `upbn/encoder.py:131-145,199`, mask-multiplied) → projection to
  `d_model` (default 1024, `upbn/encoder.py:88,201`) renormalised to
  `target_norm`. IPA context mixing inside the encoder is therefore
  convolutional (stacked receptive field ≈ ±3 segments), not attentional.
- Attention lives only inside the external Pocket backbone
  `flow_lm.transformer`, and every in-repo call site passes **one
  concatenated sequence**, with no separate encoder-output/memory argument:
  - training: `out = fl.out_norm(fl.transformer(x, model_state=None))`
    (`upbn/train.py:243`; revision-3 identical in
    `_backbone_z`, `upbn/objective3.py:88-93`);
  - serving evaluator: `out = flow_lm.out_norm(flow_lm.transformer(inp, state))`
    (`scripts/eval_upb_native.py:367`), mirrored verbatim in
    `experiments/r9/eos/eos_factorial_gen.py:194`,
    `experiments/prosody/cfg_tomography.py:386`,
    `experiments/prosody/activation_capture.py:1325`.
  Text embeddings are *written into* that same sequence by `assemble`
  (§2), so "prefix attention" is self-attention from acoustic positions
  onto earlier prefix positions. The D4 design note states the intended
  reading explicitly: "Pocket-TTS is a single causal stream with a
  phonetic prefix (no cross-attention); 'prefix attention' =
  self-attention from generated positions onto prefix positions"
  (`reviews/20261223_night/D4_DESIGN_NOTE.md:7-9`). A repo-wide search
  finds no cross-attention module, encoder–decoder memory argument, or
  second transformer call in `upbn/`, the evaluator, or the instrumented
  loops.
- UNVERIFIED from this repo: the causal mask, RoPE/scale, and KV
  mechanics *inside* `pocket_tts.modules.attention` /
  `stateful_module` (external package). In-repo wrappers nevertheless
  prove the deployed call shape empirically on workers: SDPA receives
  4-D `q,k,v` `[batch, heads, positions, d_head]`, exactly 24 calls per
  decode step in layer order
  (`reviews/20261223_night/D4_RECEIPT.md:20-22`;
  `experiments/r9/next/tf_attn.py:279-319` fail-closed shape checks).
  `activation_capture` records the assumption set honestly as
  UNVERIFIED until its own worker smoke
  (`experiments/prosody/activation_capture.py:96-103`).

## 2. Exact positions: prefix vs acoustic frames vs terminal/EOS slot

### Training layout (`upbn/train.py:204-228 assemble`, `collate:180-201`)

`x` is `[bos_before_voice, voice, text, bos, audio]` (docstring,
`upbn/train.py:205`), with per-row lengths `v_len`, `t_len` zeroed under
conditional dropout (`upbn/train.py:213-214`) and
`prefix = 1 + v_len + t_len` (`upbn/train.py:215`):

| absolute position | content | source |
|---|---|---|
| `0` | `bos_before_voice[0]` (1 vector) | `upbn/train.py:217` |
| `1 .. v_len` | voice embeddings `speaker_proj(voice)` | `upbn/train.py:211,220-222` |
| `1+v_len .. 1+v_len+t_len-1` | text embeddings, one row per IPA segment; segment `j` at `1+v_len+j` | `upbn/train.py:224-225`, `text_emb = enc(pack)` `:235` |
| `prefix + 0` | `input_linear(bos_emb)` — first acoustic position carries BOS, not a latent | `upbn/train.py:208-209` |
| `prefix + k`, k≥1 | `input_linear(normalised[k-1])` (teacher-forced shift) | `upbn/train.py:209,226-227` |
| `prefix + n_real` | **terminal EOS slot** (see below) | `upbn/train.py:183,187-195` |

Terminal/EOS slot (training only as a *position*): `collate` allocates
`T = max_n + 1` with zero latents and `mask=False` in the extra slot
(`upbn/train.py:183,187-195`), so `normalized` there is
`(0−emb_mean)/emb_std`, its input embedding is the last real latent, and
its output `z` is the EOS-positive target: `is_eos = ~mask` with
`is_eos[:,0]=False`, EOS loss over the shifted mask
(`upbn/train.py:249-253`; same in `upbn/objective3.py:96-102`).
`cfg_tomography.teacher_sequence` states the identical convention:
step 0 consumes bos, "the EOS-positive z is at index len(frames), the
step that consumes the last frame (the training terminal slot)"
(`experiments/prosody/cfg_tomography.py:113-123`).

### Serving / free-run layout (`scripts/eval_upb_native.py:326-397 generate`)

- `row_cond = [bos_before_voice[0], v_emb, t_emb]`
  (`scripts/eval_upb_native.py:346`), with `n_b = len(bos_before_voice)`,
  `n_v`, `n_seg` read from shapes (same pattern
  `experiments/r9/eos/eos_factorial_gen.py:171-172`,
  `experiments/prosody/cfg_tomography.py:330-331`). Segment `j` sits at
  absolute position `n_b + n_v + j` on the conditional row
  (`experiments/prosody/activation_capture.py:1297-1302` target_pos).
- Rows are **right-aligned** into a `[R, width, d]` prefix tensor,
  `prefix[b, width-len(r):] = r`, left pads recorded per row in the
  state (`scripts/eval_upb_native.py:349-359`). The conditional row has
  pad 0; the unconditional CFG row (length `n_b` only) is mostly left
  zero-pad (§5).
- First AR step: `inp = [prefix, input_linear(bos_emb)]` — `width+1`
  queries, populating KV for the whole prefix at once
  (`scripts/eval_upb_native.py:360-366`). Every later step: one query
  (the previously generated latent, expanded to both CFG rows,
  `:385`). The newest-query output `z` for generated frame `f` is read
  at `out[:, -1]` (`:371`); EOS is a *head* on that `z`
  (`out_eos(z)`, threshold + countdown, `:375-383`), not a token in the
  sequence. **There is no EOS/terminal token position in the serving
  prefix**; the only "terminal" positions in prefix-attention work are
  the last text segments themselves (§6, term10).
- Off-by-one hazard (measured in code, unresolved from repo alone):
  D4/scan384 define `kv0` = KV length of the *first captured generation
  call* and term10 as `kv[:, kv0-10:kv0]`
  (`reviews/20261224_followup/d4_scan384.py:48,60`;
  `experiments/r9/next/tf_attn_abl.py:345-382`). If that first call's KV
  already includes the bos acoustic position (as the serving `inp`
  above does), term10 = last 9 text segments + bos slot; if the pocket
  state excludes the current query from `k`, it is exactly the last 10
  text segments. The pocket KV slicing is external, so the repo cannot
  settle this; any new cursor work must pin it against captured
  `layout=[n_b,n_v,n_seg]` metadata (§6) rather than assume it.

## 3. Extractability, diagnostic-only, zero overhead when off

Yes — this is the established in-repo pattern, used in three places:

1. `experiments/r9/eos/eos_factorial_gen.py:103-122`
   `install_attention_capture`: wraps `att_mod.F`; the proxy forwards
   every attribute to the real functional namespace and calls the real
   SDPA with unchanged inputs/output; only when `CAPTURE["on"]` is a list
   does it recompute newest-query softmax (`q[0,:,-1:] @ k[0].T`, bool
   mask → `-inf`, head-mean) and append it.
2. `experiments/r9/next/tf_attn.py:253-319` `make_attention_proxy`:
   same form, full per-head `[batch, heads, kv]`; explicitly "When the
   getter returns None (disarmed …) nothing is recorded and the call is
   a pure forward" and torch is imported lazily only on the armed path
   (`tf_attn.py:265-269,291-297`).
3. `experiments/prosody/activation_capture.py:1115-1186`: routing
   side-band follows the factorial form on row 0 only, with the torch
   functional as fallback; errors are counted and the row dropped, never
   raised into generation (`_maybe_capture`).
   `scripts/audit_generated_text_attention.py:126-150` and
   `scripts/guided_per_head_attention.py:174-205` are the older
   torch-functional variants (second also restores the original after).

Overhead accounting, honestly:

- **Proxy not installed** (or restored: `audit_generated_text_attention.py:220`,
  `guided_per_head_attention.py:205`): overhead is exactly zero — no
  in-repo serving code changes, no hook remains.
- **Proxy installed but disarmed**: one Python dispatch per SDPA call
  (24/step) remains. "Pure forward" in the code means *no tensor work*,
  not literally zero cycles. A serving build that must claim zero must
  not install the proxy.
- **Foreword hooks are not a substitute for weights**:
  `register_forward_hook` on `transformer.layers[i]`
  (`upbn/acquire.py:142`, `upbn/train_repa.py:136`) captures block
  *outputs* only. Attention probabilities require the SDPA side-band
  above (or ownership of the external attention module).
- **Empirical parity caveat**: by construction the wrapper returns the
  real SDPA result, and the D4 fork-identity control with capture
  installed was 100/100 exact; but capture-vs-no-capture panel identity
  was 97/100 (3 items differ, one stop by 1 frame), and whether that is
  capture perturbation or run-config nondeterminism was *not separated*
  (`reviews/20261223_night/D4_RECEIPT.md:9-19`). Any new diagnostic
  still owes a one-entry smoke with EOS-logit identity pinned, per
  `reviews/20261223_night/D4_DESIGN_NOTE.md:39-50`.

Recompute cost when armed (newest query only, all wrappers):
scores `[R,H,1,d] @ [R,H,KV,d]ᵀ` in float32 + softmax over KV, per
layer per frame — FLOPs negligible next to the step itself, but every
in-repo implementation synchronises to CPU per call
(`.detach().cpu()`, `tf_attn.py:318`; `eos_factorial_gen.py:121`), which
stalls the async pipeline and, if full weights are kept, explodes
storage: D4 full captures were ~41 GB/cell × 3
(`reviews/20261223_night/D4_RECEIPT.md:130-133`). Summaries-only
capture (below) removes the storage problem; the per-call CPU sync
remains the real price of being armed.

## 4. KV-cache layout and per-frame causal readability

- Allocation is external but its *contract* is visible at every call
  site: `state = init_states(flow_lm, R, width + max_frames + 2)`, per-row
  `pad` copied in (`scripts/eval_upb_native.py:355-359`), then
  `increment_steps(..., increment=inp.shape[1])` after each transformer
  call (`:370`) — i.e. `width+1` positions at prefill, +1 per AR step.
  Captured SDPA shapes confirm KV grows as `prefix + step` with one
  call per layer per step (`reviews/20261223_night/D4_RECEIPT.md:20-22`).
- Therefore prefix attention **is readable causally per generated
  frame**: at step `f` the newest query's distribution over
  `[bos_before_voice | voice | text | bos | generated≤f−1]` keys is
  exactly the SDPA call that produces `z_f`. No future position exists
  in KV yet; no recomputation over history is needed. All wrappers
  exploit precisely this (`q[:, :, -1:]`).
- Memory/compute per frame: the scores matmul over all KV is required
  anyway for a correct softmax (§6); slicing prefix columns afterwards
  is free. Storage is the only scaling term: full weights cost
  `R·H·KV` floats per layer per frame; prefix-slice summaries cost
  `R·H·n_seg` compute-side and O(1)–O(n_seg) stored. The KV cache itself
  (external layout/dtype UNVERIFIED) is `2 · layers · R · KVlen ·
  d_model` elements — with `d_model=1024`, 24 layers, R=2,
  KVlen≈width+max_frames+2 ≈ 370, ≈36M elements (≈72 MB fp16 / 144 MB
  fp32) as an order-of-magnitude inference, **not** a verified layout.
- Prefill exception: on step 0 the transformer processes `width+1`
  queries at once. Existing wrappers record only the *last* query
  (eos_factorial/tf_attn) or skip the step entirely
  (`query.shape[-2]==1` gate, `audit_generated_text_attention.py:128`,
  `guided_per_head_attention.py:178`). Attention *among prefix positions
  themselves* (e.g. text-on-text at prefill) is therefore not in any
  existing artifact; capturing it costs one `O(H·width²·d)` pass per
  layer, once per utterance — cheap, but it is new capture code, not a
  flag on the existing wrappers.
- Streaming caveat: the unconditional CFG row's KV contains left pads +
  `bos_before_voice` + its own generated history. Its "prefix slice" is
  pad slots, not text. Per-frame reads must be row-aware (§5) and
  pad-aware (external `pad` masking UNVERIFIED).

## 5. CFG: two batched rows, one transformer call, row 0 carries the cursor

- Coupled serving (`cfg ≠ 1`, the default `cfg=2.0` everywhere):
  `rows = [row_cond, bos_before_voice]`, `R=2`, **one** transformer call
  per AR step on the batched tensor (`scripts/eval_upb_native.py:347-367`).
  Both rows share the generated-latent input each step and are finally
  blended in `z`-space: `z = z_uncond + cfg·(z_cond − z_uncond)`
  (`:371-372`), then a single `flow_net` decode and a single
  `out_eos(z)` (`:374-375`). At `cfg=1`, `R=1`, row 0 alone.
- Each row has its own attention: SDPA arrives as `[2,16,1,KV]` at
  decode steps — row 0 conditional, row 1 unconditional
  (`experiments/r9/next/tf_attn.py:260-262`). Row 1's prefix is
  `[bos_before_voice]` right-aligned into `width` with zero left-pad
  (`scripts/eval_upb_native.py:348,353-354`); it has no voice and no
  text keys to attend to (its text-span positions are pads). **The
  cursor signal, if any, lives on row 0 only.** Row 1 is useful only
  as a null-conditioning control (e.g. cond−uncond attention delta).
  Wrappers already encode this choice: eos_factorial and
  activation_capture take `q[0,…]` only
  (`eos_factorial_gen.py:118`; `activation_capture.py` `_routing_row_from_qkv`),
  tf_attn/tf_freecap keep both rows `[B,H,KV]`.
- Decoupled tomography (`experiments/prosody/cfg_tomography.py:179-193,107-110`):
  `R=2` whenever either `cfg_flow≠1` or `cfg_eos≠1` (or forced), else
  `R=1`; the flow path blends `z`, the EOS path blends the two rows'
  logits separately (`eos_eos`), and stopping uses `eos_eos`. Attention
  is untouched by this split — the blend happens after the transformer —
  but the *trajectory* (hence future attention) follows `z_flow`.
  Training analogue: per-row text/voice dropout inside one batch
  (`upbn/train.py:239-242`), i.e. the unconditional branch is a dropped
  prefix in the same stream, mirroring row 1's layout.

## 6. What an "attention cursor" would concretely be

Computable object, per AR frame `f`, per layer `l` (24), per head `h`
(16), row 0 only: the newest-query softmax row
`w[l,h,f,:] ∈ R^{KV}` over absolute positions, recomputed side-band as
`softmax(q·kᵀ/√d)` with the call's mask applied (all wrappers).
From it, two different statistics exist in-repo and must not be conflated:

- **Absolute COM** over all positions:
  `cursor_com = Σ i·w_i / Σ w_i` (`activation_capture.py:800-803`,
  `routing_row:875-887`). Includes sink/voice/history mass; this is the
  "STALL/SKIP/PARK" diagnostic defined at `activation_capture.py:91-96`
  (plateau / jump-over-target / steady advance). Note its `final_mass`
  column is mass on the *last attended position* `P−1` — at decode time
  that is the previous generated frame, **not** the text terminal (§2).
- **Text-renormalised COM**: slice `[n_b+n_v, n_b+n_v+n_seg)`,
  renormalise, centre-of-mass in `[0, n_seg−1]`
  (`eos_factorial_gen.region_masses:92-100` returns bos/voice/text/
  generated masses + text centre + last-segment mass together;
  `guided_per_head_attention.py:116` `target_text_normalized_mean`).
  Renormalisation deletes sink/history mass by construction — cleaner
  as a progress coordinate, but blind to "parked off-text".

Issues that decide whether either means anything:

- **Heads/layers**: no sparse head set exists. Head-averaged prefix
  mass is a measured null (§7). The 384-head scan is broadly
  distributed (top-16 = 16.5% of score; §7), and its top heads have
  weak COM tracking (`track_r` mostly |r|≤0.33; the best tracker found,
  L14H8 r=0.668, ranks only 14th by the collapse/diverge score —
  `reviews/20261224_followup/d4_scan384_out.json`). A cursor must
  therefore be a multi-head/layer-band aggregate or a learned readout
  over per-head prefix features — which re-enters the frozen-readout
  burden of §7, since per-head attention features as probe inputs were
  explicitly *not* excluded
  (`reviews/20261228_eos/EOS_EVIDENCE_MAP.md:296-299`).
- **Softmax temperature/scale**: every wrapper recomputes with the
  hardcoded scale `q.shape[-1] ** -0.5` in float32 and forwards any
  SDPA `**kw` (e.g. a custom `scale=`) to the real call *without* using
  it (`eos_factorial_gen.py:118,122`; `tf_attn.py:298-319`). If deployed
  pocket attention uses a non-default scale, qk-norm, or bias, the
  recompute silently disagrees with the model's true weights. Mask
  handling also differs by wrapper: tf_attn handles bool (`masked_fill
  −inf`) and additive (`s += m`) masks (`tf_attn.py:311-317`);
  eos_factorial/activation_capture assume bool
  (`masked_fill(~mask)`), and activation_capture drops the row on
  exception. `guided_per_head_attention.py:47` additionally
  `nan_to_num`s all-`-inf` rows to 0 — a different convention again.
  UNVERIFIED which convention the deployed `att_mod.F` actually uses.
- **Attention sink**: position 0 is `bos_before_voice` on every row
  (`upbn/train.py:217`); on row 1 positions `0..width−n_b−1` are zero
  pads (masking external). Sink mass on pos 0 / voice / pads drags the
  absolute COM toward 0 and inflates entropy; the text-slice
  renormalisation hides it entirely. Report raw text mass *and*
  renormalised COM together (the eos_factorial 6-column form does).
- **Weight ≠ influence**: `w_j` ignores `‖v_j‖`. activation_capture
  carries a `target_value_norm` column for exactly this reason
  (`activation_capture.py:86-87,833-843`); the older wrappers do not.
  A `w_j·‖v_j‖`-weighted COM is a distinct, untested statistic.
- **Encoder mixing**: each text key `j` is already a conv mixture of
  ≈±3 neighbouring segments (§1), so even a perfect cursor localises
  to a smeared segment neighbourhood, not a pure segment identity.

## 7. Already measured vs falsified (existing artifacts)

| artifact | what was measured | verdict / scope |
|---|---|---|
| `scripts/audit_generated_text_attention.py` (historical C24-style) | head+layer-mean text/history mass per generated frame, production output unchanged (`:126-135`); contract in-code: diagnostic only (`:260`) | instrument exists; no results JSON in this Mac repo — numbers NOT verified here |
| `scripts/guided_per_head_attention.py` | per-head target mass on 5 guided cases, cfg=2, temp 0.3 (`:154-166,212`); ranks heads by text-normalised target mean | alignment candidate only (`:216`); results on worker, NOT in repo |
| `eos_factorial_gen.install_attention_capture` + `region_masses` | free-run head-mean `[bos,voice,text,generated,centre,last_seg]` per frame/layer saved in diag `.npz` (`eos_factorial_gen.py:233-240`) | worker artifacts; form is the template for §3 |
| `activation_capture` routing (F7) | row-0 head-mean summaries: `cursor_com, entropy, final_mass, target_mass, target_value_norm, n_positions` (`:203-204,875-887`); STALL/SKIP/PARK readings defined (`:91-96`) | implemented + pure-tested; header states GPU path smoke-validated only / no GPU execution at write time (`:160-165`); its own worker smoke status NOT verified here |
| D4 TF capture (`experiments/r9/next/tf_attn.py`, D3A3000, PT 100/cell) | head/layer-mean prefix mass agrees within ~0.03 across BASE/RATE_SLOW/TRUNC_ONLY at matched fractions (end: 0.494/0.489/0.498; term10 ≈0.216) despite +73-frame trunc stop delta (`D4_RECEIPT.md:35-46`) | **measured descriptive null** for the aggregate statistic; per-head nominal-step flips (0.3–0.7) confounded by alignment (`:48-62`), resolved content-aligned curves for L0H5/L1H13/L21H13/L0H6/L11H13 + inverse L1H9 are correlational only (`:64-86`) |
| scan384 (`reviews/20261224_followup/d4_scan384.py`, P0.3) | all 384 heads, score=\|collapse\|+\|diverge\| on term10: K16=0.165, K32=0.275, K64=0.441, K128=0.683; 259/384 >0.05, 157 >0.10; top L1H13 0.588, L21H13 0.562 (`P0_RECEIPT.md:11-19`, `d4_scan384_out.json` local copy read) | signal **broadly distributed** — predicts single-head ablation null; later recorded reliability Spearman 0.970 (`PLAN.md:1606` area, `EOS_EVIDENCE_MAP.md:297-298`); split-half null was still owed at P0 (`P0_RECEIPT.md:20-21,126`) |
| ABL-TERM (`experiments/r9/next/tf_attn_abl.py:333-464`) | mask last-10 KV positions (`kv0−10:kv0`) for candidate sets ablcollapse (L0H5,L1H13,L21H13,L0H6,L11H13) / ablrise (L1H9) / ablall vs controls ablbase (100/100 exact) and ablctrl L5H0 (100/100 exact); candidate median firing shift **0** in all cells, 8–15/100 items move bidirectionally (`D4_RECEIPT.md:97-113`) | **FALSIFIED-FORM**: no directional EOS control via tested heads under TF; heads are coupled but not a steering lever (`EOS_EVIDENCE_MAP.md:96,281-301`). SHIFT-END: no run evidence found in repo — NOT-TESTED |
| M1 explicit cursor probes (context bound, not attention weights) | linear+MLP progress probes on z/L-taps, frozen D3A3000, PT+DE, audio+text side: terminal AUC 0.29–0.52, false-complete ≥0.89 (`EOS_EVIDENCE_MAP.md:222-247`) | Level I-a **FALSIFIED-FORM**; attention features as probe inputs explicitly not excluded (`:296-299`) |

Also falsified adjacent forms that bound any cursor claim:
frozen free-run monitors (`EOS_EVIDENCE_MAP.md:90-95`, rows 1–6) and
TF→free transfer failure (0.639 < 0.75). A new attention-cursor readout
inherits the free-run evaluation burden; TF-only tracking (the D4
aligned curves) does not transfer by default.

## 8. Feasibility verdict (diagnostic-only extraction)

**Feasible, with the existing pattern, under four conditions:**

1. Capture row 0 only, newest query, prefix slice + region masses
   (bos/voice/text/generated + text-renormalised COM + last-segment +
   pos-0 sink mass), per layer/head, stored summaries-only
   (float16 `[frames, 24, 16, n_seg]` worst case — orders below D4's
   41 GB/cell full-KV dumps). Never store full KV rows for a cursor.
2. Use the tf_attn-form proxy (bool + additive mask handling, fail-closed
   shape checks, disarmed = pure forward); read the SDPA `scale` kwarg
   if present instead of hardcoding `d**-0.5`; pin the term10/kv0
   off-by-one (§2) against saved `layout=[n_b,n_v,n_seg]` before
   interpreting any "last segment" mass.
3. Serving claim rule: proxy not installed ⇒ exactly zero overhead;
   proxy installed-but-disarmed ⇒ one Python dispatch per SDPA call
   (not zero). One-entry smoke must show EOS-logit identity vs the
   no-capture evaluator (the 97/100 caveat, §3).
4. Report raw and text-renormalised statistics separately, and
   `w·‖v‖`-weighted variants alongside plain `w` (§6). Prefill
   text-on-text attention is a separate one-time capture if wanted.

Not feasible as stated: a serving-time cursor controller / EOS trigger
from these weights. That form is falsified for the tested heads
(ABL-TERM), the aggregate is a null, and any learned multi-head readout
is a new frozen-monitor preregistration that must clear the G1/M1
free-run gates — diagnostic extraction does not pre-clear it.

## 9. NOT verified in this audit

- Anything inside external `pocket_tts` (`transformer`, `attention.F`,
  `stateful_module.init_states/increment_steps`): causal masking, RoPE,
  SDPA scale/backend, head-dim split, KV tensor layout/dtype, pad
  masking, and whether `att_mod.F` is the deployed routing point on
  current workers (wrappers + D4 worker receipt say it worked in those
  harnesses; `activation_capture`'s own smoke is recorded as pending in
  its header).
- The serving bridge `hybrid.tts.phonemes.batch` (external): evaluator
  parity is asserted in docstrings (`scripts/eval_upb_native.py:328`)
  but the bridge source is not in this repo and was not audited.
- All worker-side artifacts: D4 `[B,H,KV]` npz cells (~41 GB/cell),
  `d4_scan384_out.json` worker original (a local copy under
  `reviews/20261224_followup/` was read), guided_per_head and
  audit_generated results JSONs (not in repo), eos_factorial diag npzs.
- No code was executed: no checkpoint load, no GPU/CPU forward, no test
  run (pure tests for tf_attn/activation_capture exist, e.g.
  `tests/test_tf_attn_capture.py`, `tests/test_activation_capture.py`;
  not run under this read-only mandate). No files outside this audit
  were modified; no commits made.

===== FILE: upbn/train.py lines 204-265 (assemble + forward excerpt) =====
def assemble(fl, normalized, text_emb, text_lens, voice, voice_frames, keep_text, keep_voice):
    """Pocket layout [bos_before_voice, voice, text, bos, audio] with per-row conditional dropout."""
    B, T, _ = normalized.shape
    dev = normalized.device
    bos = fl.bos_emb.view(1, 1, -1).expand(B, 1, -1)
    audio_emb = fl.input_linear(torch.cat([bos, normalized[:, :-1]], dim=1))
    dtype = audio_emb.dtype
    voice_emb = F.linear(voice.to(fl.speaker_proj_weight.dtype), fl.speaker_proj_weight)
    Tv, Lmax = voice_emb.shape[1], text_emb.shape[1]
    v_len_cpu = voice_frames.cpu().long().clamp(max=Tv) * keep_voice.long()
    t_len_cpu = text_lens.cpu().long().clamp(max=Lmax) * keep_text.long()
    prefix_cpu = 1 + v_len_cpu + t_len_cpu
    x = torch.zeros(B, int((prefix_cpu + T).max()), audio_emb.shape[-1], device=dev, dtype=dtype)
    x[:, 0] = fl.bos_before_voice[0].to(dtype)
    v_len, t_len, prefix = v_len_cpu.to(dev), t_len_cpu.to(dev), prefix_cpu.to(dev)
    rows = torch.arange(B, device=dev)
    vmask = torch.arange(Tv, device=dev)[None, :] < v_len[:, None]
    vpos = (1 + torch.arange(Tv, device=dev))[None, :].expand(B, -1)
    x[rows[:, None].expand(-1, Tv)[vmask], vpos[vmask]] = voice_emb.to(dtype)[vmask]
    tmask = torch.arange(Lmax, device=dev)[None, :] < t_len[:, None]
    tpos = 1 + v_len[:, None] + torch.arange(Lmax, device=dev)[None, :]
    x[rows[:, None].expand(-1, Lmax)[tmask], tpos[tmask]] = text_emb.to(dtype)[tmask]
    apos = prefix[:, None] + torch.arange(T, device=dev)[None, :]
    x[rows[:, None].expand(-1, T).reshape(-1), apos.reshape(-1)] = audio_emb.reshape(-1, audio_emb.shape[-1])
    return x, prefix


def native_loss(model, enc, batch, *, text_dropout=0.0, voice_dropout=0.0, fbm=1, eos_weight=0.1, force_null=False):
    fl = model.flow_lm
    normalized = (batch["latents"] - fl.emb_mean) / fl.emb_std
    B, T, _ = normalized.shape
    text_emb = enc(batch["pack"])
    if force_null:
        keep_text = keep_voice = torch.zeros(B, dtype=torch.bool)
    else:
        keep_text = torch.rand(B) >= text_dropout if text_dropout > 0 else torch.ones(B, dtype=torch.bool)
        keep_voice = torch.rand(B) >= voice_dropout if voice_dropout > 0 else torch.ones(B, dtype=torch.bool)
    x, prefix = assemble(fl, normalized, text_emb, batch["pack"]["lengths"], batch["voice"], batch["voice_frames"],
                         keep_text, keep_voice)
    out = fl.out_norm(fl.transformer(x, model_state=None))
    if fl.z_proj is not None:
        out = fl.z_proj(out)
    idx = prefix[:, None] + torch.arange(T, device=out.device)[None, :]
    z = out.gather(1, idx[:, :, None].expand(-1, -1, out.shape[-1]))
    mask = batch["mask"]
    shifted = torch.cat([mask[:, :1], mask[:, :-1]], dim=1)
    is_eos = ~mask
    is_eos[:, 0] = False
    eos_logits = fl.out_eos(z).squeeze(-1)
    eos_loss = ((is_eos * F.softplus(-eos_logits) + (~is_eos) * F.softplus(eos_logits)) * shifted).sum() / shifted.sum().clamp_min(1)
    sel_z, target = z[mask].float(), normalized[mask].float()
    if fbm > 1:
        sel_z, target = sel_z.repeat(fbm, 1), target.repeat(fbm, 1)
    vec, _, _ = model.flow.loss(partial(fl.flow_net, sel_z), torch.randn_like(target), target)
    flow_loss = vec.mean()
    total = flow_loss + eos_weight * eos_loss
    return total, {"total": float(total.detach()), "flow": float(flow_loss.detach()), "eos": float(eos_loss.detach()),
                   "dropped_text": int((~keep_text).sum()), "dropped_voice": int((~keep_voice).sum())}


@torch.no_grad()
def eval_loss(model, enc, items, batch_size, device, seed, force_null=False) -> dict:

===== FILE: experiments/r9/next/tf_attn.py lines 253-345 (attention proxy excerpt) =====
def make_attention_proxy(capture_list_getter, real_F):
    """Proxy for a torch.nn.functional-like namespace (pure factory).

    Mirrors eos_factorial_gen.install_attention_capture: every
    attribute forwards to `real_F`, and scaled_dot_product_attention
    forwards its inputs unchanged and returns the real result. When
    `capture_list_getter()` returns a list (armed), the FULL
    newest-query softmax weights per batch row and head
    ([batch, heads, kv]; production CFG calls arrive batch=2 —
    row 0 conditional, row 1 unconditional) are appended to it first
    -- recomputed exactly as the factorial capture does (scores
    q.K/sqrt(d), bool mask masked to -inf, additive float mask
    added), minus its head mean. When the getter returns None
    (disarmed: parity probe / no item armed), nothing is recorded
    and the call is a pure forward. Torch is imported lazily only on
    the armed path (for no_grad), so importing this module and the
    disarmed forward needs no torch. Fail-closed: while armed, SDPA
    tensors with ndim != 4, mismatched batch across q/k/v, or an
    attn_mask with ndim outside {2, 3, 4}, raise RuntimeError (as
    eos_hook does) before the real call.
    """
    class _Proxy:
        def __getattr__(self, name):
            return getattr(real_F, name)

        @staticmethod
        def scaled_dot_product_attention(q, k, v, attn_mask=None, **kw):
            cap = capture_list_getter()
            if cap is not None:
                for _name, _t in (("query", q), ("key", k), ("value", v)):
                    if _t.ndim != 4:
                        raise RuntimeError(
                            f"unexpected SDPA {_name} shape: {tuple(_t.shape)} "
                            f"(expected ndim 4)")
                if not (q.shape[0] == k.shape[0] == v.shape[0]):
                    raise RuntimeError(
                        f"unexpected SDPA batch mismatch: q{tuple(q.shape)} "
                        f"k{tuple(k.shape)} v{tuple(v.shape)}")
                try:
                    import torch
                    _ctx = torch.no_grad()
                except Exception:
                    torch = None
                    _ctx = contextlib.nullcontext()
                with _ctx:
                    s = (q[:, :, -1:].float() @ k.float().transpose(-1, -2)) / (
                        q.shape[-1] ** 0.5)
                    if attn_mask is not None:
                        if attn_mask.ndim == 4:
                            m = attn_mask[:, :, -1:]
                        elif attn_mask.ndim == 3:
                            m = attn_mask[:, -1:]
                        elif attn_mask.ndim == 2:
                            m = attn_mask[-1:]
                        else:
                            raise RuntimeError(
                                f"unexpected SDPA attn_mask ndim {attn_mask.ndim} "
                                f"shape {tuple(attn_mask.shape)}")
                        _is_bool = (attn_mask.dtype == torch.bool
                                    if torch is not None else
                                    str(attn_mask.dtype) in ("torch.bool", "bool"))
                        if _is_bool:
                            s = s.masked_fill(~m, float("-inf"))
                        else:
                            s = s + m.to(s.dtype)
                    cap.append(s.softmax(-1)[:, :, 0, :].detach().cpu())
            return real_F.scaled_dot_product_attention(q, k, v, attn_mask, **kw)

    return _Proxy()


def install_attention_capture(att_mod, capture_list_getter):
    """Wrap `att_mod.F` with make_attention_proxy (factorial pattern)."""
    att_mod.F = make_attention_proxy(capture_list_getter, att_mod.F)


class StretchTailRefusal(ValueError):
    """Tail-short refusal for freeze-trunc/delete-abs/trunc plans: the
    manipulation is undefined for this (short) item. Unlike other plan
    refusals this is an expected panel condition, handled by feeding
    the BASE stream and marking the item unapplied (paired denominators
    already restrict to applied items)."""


def stretch_plan(kind, frames, tend_requested, gt_len_full, end_min, end_max):
    """Pure plan for one judged item (sec.66). Returns dict with tend_eff
    (clipped Tend_GT frames), ins (insert/delete point), insert_len,
    delete_len, manip_tend (last manipulated-stream GT index)."""
    if kind == "0":
        if int(frames) != 0:
            raise ValueError("kind 0 requires frames 0")
        return {"kind": "0", "ins": None, "insert_len": 0, "delete_len": 0,
                "tend_eff": None, "manip_tend": None}

===== FILE: reviews/20261228_eos2/proto/README.md =====
# EOS P0+P1 CPU prototypes (attention cursor × factorised heads)

Mac-only, synthetic-only mechanism prototypes for the LAN queue in
`PLAN.md` §13.41. Read-only inputs: `EOS_CANDIDATE_MECHANISMS.md`
(candidate D = P1 here) and `neon/RECONCILIATION.md` (P0 = Neon #6
attention-cursor diagnostic + on-manifold flow-feedback training;
P1 = factorised heads; P2 stop-gradient twin gated on `words[]` QA).
Rejected forms (recurrent in-loop state, NeuTTS FSM/event tokens) are
**not** reopened here. Nothing in this directory touches checkpoints,
workers, or the trainer; there is no flow loss, no `words[]`
dependency, and no serving code.

## Files

| file | role |
|---|---|
| `synthetic.py` | shared scenario generator + ground truth (one latent frame table drives both prototypes) |
| `cursor.py` | (a) P0 attention-cursor extraction + decodability readout |
| `factorised_heads.py` | (b) P1 heads: joint vs independent vs conditional, synthetic training loop |
| `combined.py` | (c) combined P0+P1 policy sketch with ablation switches |
| `test_cursor.py` / `test_factorised_heads.py` / `test_combined.py` | 28 pytest tests (all pass; see below) |

Run:

```
python3 -m pytest -q reviews/20261228_eos2/proto/
python3 reviews/20261228_eos2/proto/factorised_heads.py   # comparison table, both regimes
```

Observed 2026-12-28 (Mac, CPU): **28/28 pass in ~2.4 s**. The
conflation mutation check (scratch copy, `verified=True` on the
declared-complete branch) fails 4 cursor tests including the
swapped-stream killer — the tests bite on exactly the defect they
guard against.

## Shared ground truth (`synthetic.py`)

Scenarios: `clean`, `omission`, `wrong_suffix`, `repetition_loop`,
`repetition_then_complete`, `internal_pause`, `rate_fast`,
`rate_slow`. Per frame: attention `[T, L]` over prefix positions
`0..n` (index `n` = terminal sentinel), hidden `[T, 8]`, head feats
`[T, 6]`, and labels `C`, `A`, `END` with

- `C[t]` — linguistic completion (CONTENT-based): all target units
  acoustically evidenced by `t` (strict in-order credit on segment
  completion). Pause/omission/wrong-suffix: `C=0`.
- `A[t]` — acoustic ending evidence: `silence_age[t] >= 3`. Fires
  during long internal pauses too — by design; `A` alone never stops.
- `END[t] = C[t] and A[t]`.
- `declared_pos[t]` — attention-bump centre (the declared plan).
  May jump to terminal under omission, advance over wrong content,
  stall under repetition/pause. **Never** used to compute `C`.

Head feats are noisy stand-ins for z-encoded cues (f0 realised
fraction, f1 silence age, f2/f3 energy, f4 clock nuisance, f5 pure
noise). Declared position is deliberately **not** a head feature.
These features are generator-side stand-ins, not LAN-available
oracles: at LAN the heads must extract this information from `z`.

### Synthetic controls (all exercised in tests)

| control | construction | required behaviour |
|---|---|---|
| omission | final unit unrealised; declared jumps `n-2 → n` | declared complete, realised incomplete, **never verified** |
| repetition | unit repeats (loop) / stalls then completes | loop: stall flag, never verified; then-complete: verifies |
| wrong-suffix | suffix classes wrong, declared advances cleanly | `WRONG_SUFFIX_SUSPECTED`, never verified |
| internal pause | 8 silence frames mid-utterance, declared frozen | cursor frozen, `C=0`, `A` fires late in pause, `END=0`; completes only after suffix |
| rate variation | 0.5× / 2× frames-per-unit | both verify; cursor travel-per-frame scales with rate |

## (a) P0 attention cursor (`cursor.py`)

Mechanism: per-frame attention over the IPA prefix is summarised by
cursor features computed **only from attention** — expected position
`Σ k·α_t(k)` (raw + normalised), entropy, mass-on-terminal
`α_t(L-1)`, peak position/mass, per-frame advance `Δexpected`,
backward-jump total/count, stall fraction. `DeclaredCursor` is
complete iff final mass-on-terminal ≥ 0.25 **and** final expected
position ≥ 0.85·(L−1) (`CursorConfig`).

Realised content is read **only from hidden states**: a centroid
decoder fit on a separate calibration stream (majority-of-3 smoothed)
decodes per-frame classes; `realised_complete` iff the
duplicate-collapsed non-silence sequence equals the target exactly.

`CursorReport.verified_complete` requires declared **and** realised.
Verdicts: `COMPLETE_VERIFIED` > `OMISSION_SUSPECTED` /
`WRONG_SUFFIX_SUSPECTED` (declared complete, realised not; prefix
match distinguishes them) > `REPETITION_SUSPECTED` > `INCOMPLETE`.

Decodability readout (reported separately, never pooled): ridge
(interleaved even/odd split) cursor-features → true declared progress
R²; same probe form → true realised progress R²; content-decoder
frame accuracy. Observed: clean R²declared ≈ 0.94 (gap to realised
≈ 0.06); omission gap ≈ 0.18; wrong-suffix gap ≈ 0.44. The gap is
the declared≠realised signature P0 exists to measure.

Conflation-killer tests: `test_swapped_hidden_...` (fixed attention,
swapped hidden streams — verdict must follow content) and
`test_declared_alone_never_verifies_anywhere`. Both fail under the
`verified = declared` mutation (verified on a scratch copy: 4 cursor
tests fail).

Gradient path (P0 diagnostic): none — readout only. The P0 training
half (on-manifold flow feedback: `z̃_t = sg(Flow(h_{t-1}))` replacing
a scheduled fraction of context frames) is **not** prototyped here;
it needs trainer machinery (see NOT-verified). If a cursor
regulariser is added later, its gradient must be scoped to trunk
params under the same 5–10% grad-norm cap as P1, never into the
attention parameters on the basis of declared targets alone.

## (b) P1 factorised heads (`factorised_heads.py`)

Mechanism: `P(END) = P(C) · P(A|C)`, two in-model heads on a shared
trunk (prototype trunk: Linear→tanh; LAN: upper backbone under flow
co-training). Zero-init residual onto the parent EOS logit
(`a=b=0, c=1`, candidate D) is a LAN serving detail, not modelled in
this CPU prototype.

Exact losses (mean-reduced BCE; `factorised_heads.losses`):

- **joint**: `BCEWithLogits(logit_end, END)`
- **independent**: `BCE(C) + BCE(A) + BCE(pC·pA, END)`
- **conditional**: `BCE(C) + maskedBCE(A|C, A; mask=C=1) + BCE(pC·p(A|C), END)`,
  with `logit_C` **stop-gradient** into the `A|C` head
  (`[h, sg(logit_C)]` input).

Gradient paths (which params get which grads):

| loss term | head_C | head_A / head_A\|C | trunk |
|---|---|---|---|
| BCE(C) | ✓ | — | ✓ |
| BCE(A) (independent) | — | ✓ | ✓ |
| masked BCE(A\|C) (conditional) | — (sg) | ✓ (C=1 frames only) | ✓ |
| BCE(p_end, END) | ✓ (× other factor) | ✓ (× pC; vanishes as pC→0) | ✓ |

`detach_trunk=True` (the P2 stop-gradient twin switch) detaches trunk
input: **no** loss reaches trunk params; heads still train. Tested
both ways (`test_detach_trunk_twin_blocks_backbone_grads`,
`test_stopgrad_logitC_protects_C_head`,
`test_conditional_mask_blocks_agivenC_grad_without_C1`).

Parameter counts (prototype, hidden=16, measured):
joint **129**, independent **146**, conditional **147** — i.e. the
factorisation costs +17/+18 params over joint at this scale. LAN
estimate (candidate D, design-only, unmeasured): <0.5M total for two
small heads on `z`; two matmuls/frame at 12.5 fps.

Observed comparison (seed 0; seeds 1–3 cross-checked in development):

| regime | joint AUC / hardNegFire | independent | conditional |
|---|---|---|---|
| hard negatives in train | 0.999 / 0.054 | 1.000 / 0.045 | 1.000 / 0.045 |
| compositional holdout (unseen C×A combos) | 0.966 / **0.973** | 0.991 / 0.732 | 0.994 / **0.625** |

Finding: with hard negatives in training all families saturate and
the comparison is uninformative; only under held-out C×A combinations
does the product structure compose where the joint head fires on
~everything. **LAN implication: P1 must hold out combination cells
(pause/omission/wrong-suffix) from aux supervision, or it will
measure saturation.** Pause fire under holdout: joint 0.196,
conditional 0.100. Independent vs conditional ordering is not stable
across seeds — no claim is made between them; the claim is
factorised (either) vs joint under holdout.

## (c) Combined policy (`combined.py`)

`FusionConfig(cursor_enabled, heads_enabled, tau_end)`; fail-closed
on missing signals. Rules: heads-only `p_end ≥ τ`; cursor-only
declared ∧ realised (never declared alone); both: conjunction;
neither: parent-EOS pass-through. Every `Decision` records
`signals_used`, both completion booleans, and `p_end`, so an ablation
diff is attributable to exactly one named signal (tested:
`test_ablation_identifiability` — identical inputs, flipping
`cursor_enabled` flips the omission decision). An internal assertion
re-checks `verified == declared ∧ realised` at decision time so a
future conflation edit fails loudly instead of silently.

Inference policy at LAN (sketch, not implemented): heads evaluate
per CFG row; the stop decision uses the **conditional** row
(catching the trace convention), `p_end` from the conditional
factorisation; cursor gating, if kept at serving, is a reported
guarded-serving claim with its own gates — the supervision-only /
head-discarded arm remains the default reading (PLAN §0: no extra
inference-time modules).

## Falsification gates (LAN, pre-register before any GPU spend)

- **P0 diagnostic**: cursor→declared decodability must beat the
  prompt-aware clock on elapsed-matched free-run pairs, and must
  shift under `FREEZE50`/`RATE_SLOW`; zero error-slice lift on
  premature-EOS/`hit_max` episodes falsifies the readout's value.
  Omission cells must show declared-complete ∧ realised-incomplete
  (the gap signature) — if attention and content never diverge on
  real captures, P0's premise is empty.
- **P0 training (on-manifold feedback)**: matched control, retention
  guard; falsified if the TF→free gap (0.639) does not narrow toward
  ≥0.78 or free-run error rates do not improve.
- **P1**: paired Δ(late silent-tail + pooled caps8) with CI excluding
  0, without content-truncation/babble/retention/PER breaches;
  mechanism legs: held-out text-negative L-AUC ≥ 0.85 (elapsed-
  matched), A pause-specificity (no fire-rate rise on pause-stress
  cells), **combination cells held out of aux supervision** (per the
  saturation finding above). Any leg failing closes that form.
- **Combined**: the both-on arm must beat each single-signal arm on
  its targeted slice (cursor: omission/wrong-suffix non-stops;
  heads: tail/pause stops) with the other arm's slice unharmed;
  otherwise the added signal is dropped, not kept "just in case".

## Estimated LAN GPU cost (inherited estimates, ±50%, not measured here)

P0 diagnostic 0.1–0.2 GPU-h; P0 on-manifold training screen ~2 GPU-h;
P1 matched pair ~1.5–3 GPU-h (candidate D accounting: 2 seeds × 600
steps + battery-subset eval). Combined ablation reuses the same
trained artefacts (decision-level, no extra training). Total staged
envelope to first decisive reads ≈ 4–5.5 GPU-h. Re-read the budget
guard on the worker before any spend; the 380 GPU-h ceiling is
owner-set and untouched.

## NOT verified

- **No real captures inspected.** Attention matrices, hidden states,
  and head features are synthetic templates with oracle-grade
  structure (f0 is a stand-in for z-encoded content). Whether real
  Pocket-TTS attention tracks the IPA prefix monotonically, and
  whether real `z` carries separable C/A signals free-running
  (the RT→GENflow 0.446 / TF→free 0.639 burden), is entirely unproven
  by this prototype. P0 Stage-0 on existing captures is the test.
- **P0 training half not prototyped**: on-manifold single-step flow
  feedback needs trainer rollout machinery that does not exist yet;
  only its diagnostic half (cursor extraction/decodability) is here.
- **No trainer/backbone integration**: no partial-load manifest, no
  L12/L20 taps, no flow co-training, no replay anchors/census, no
  zero-init-residual bit-exactness check, no CFG branch semantics
  beyond a documented sketch. Gradient-path claims are verified only
  for the prototype trunk.
- **LAN label pipelines not addressed**: P1 targets need STIT
  `speech_bounds` on training/generated audio + text-negative rows
  with flow loss masked; P2 (stop-gradient twin) remains gated on
  `words[]` QA closure (C-3) — the `detach_trunk` switch here is the
  twin's control arm only, not a P2 design.
- **Param/latency/GPU-h figures at LAN scale are design estimates**
  inherited from `EOS_CANDIDATE_MECHANISMS.md` / Neon reconciliation,
  not measurements. Prototype param counts (129/146/147) are exact
  for this code only.
- **Independent review owed** (`docs/REVIEW_POLICY.md`): these
  prototypes are author-written and author-tested; results stay
  PROVISIONAL until reviewed. The mutation check above is a
  development sanity check on a scratch copy, not a review.
- No commits made; nothing deployed; workers untouched.

===== FILE: reviews/20261228_eos2/proto/cursor.py =====
"""P0 -- attention-cursor extraction interface (synthetic prototype).

P0 (Neon #6, PLAN section 13.41): read the *declared* reading cursor from
per-frame attention over the IPA prefix, and keep it strictly apart from
*realised* phonetic content decoded from hidden states.

THE conflation this API makes impossible to express silently:

- ``DeclaredCursor`` is a pure function of the attention matrix only.
  It may report "complete" (mass on the terminal sentinel, expected
  position at the end) while nothing was realised -- that is omission.
- ``RealisedContent`` is a pure function of hidden states only (via a
  centroid decoder fit on a separate calibration stream). It knows
  nothing about attention.
- ``CursorReport.verified_complete`` requires BOTH. No code path in
  this module derives completion from attention alone, and the
  swapped-stream tests in test_cursor.py fail if one is introduced
  (swap hidden streams between clean and omission with attention
  fixed: verdicts must follow the hidden stream, not the cursor).

Decodability readout: ridge probes (closed form, deterministic split)
from cursor features to (i) true declared progress and (ii) true
realised progress, plus a centroid content decoder accuracy. On clean
streams cursor->declared is high; under omission/wrong-suffix the
cursor->realised gap is the measurable signature of declared!=realised.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

EPS = 1e-12


@dataclass(frozen=True)
class CursorConfig:
    mass_terminal_thr: float = 0.25   # final-frame mass on terminal sentinel
    expected_norm_thr: float = 0.85   # final expected position / (L-1)
    stall_delta_eps: float = 0.05     # |delta expected| below this = stall
    backward_eps: float = 0.05        # delta below -eps counts as backward jump


@dataclass
class CursorFeatures:
    expected_pos: np.ndarray        # [T] sum_k k * attn[t,k]
    expected_norm: np.ndarray       # [T] expected_pos / (L-1)
    entropy: np.ndarray             # [T] -sum_k a log a
    mass_terminal: np.ndarray       # [T] attn[t, L-1]
    peak_pos: np.ndarray            # [T] argmax_k attn[t,k]
    peak_mass: np.ndarray           # [T] max_k attn[t,k]
    delta_expected: np.ndarray      # [T] diff with delta[0]=0
    backward_jump_total: float      # sum of -min(delta,0) over frames
    n_backward_jumps: int           # frames with delta < -backward_eps
    stall_fraction: float           # fraction frames |delta|<eps (t>=1)
    final_expected_norm: float
    max_expected_norm: float
    final_mass_terminal: float


def cursor_features(attn: np.ndarray, config: CursorConfig = CursorConfig()) -> CursorFeatures:
    """Pure attention-only features. Input attn: [T, L] rows summing to 1."""
    attn = np.asarray(attn, dtype=np.float64)
    if attn.ndim != 2 or attn.shape[1] < 2 or attn.shape[0] == 0:
        raise ValueError(f"attn must be [T>=1, L>=2], got {attn.shape}")
    if not np.all(np.isfinite(attn)) or np.any(attn < 0):
        raise ValueError("attn must be finite and non-negative")
    row_sum = attn.sum(axis=1, keepdims=True)
    if np.any(row_sum <= 0):
        raise ValueError("attn rows must have positive mass")
    attn = attn / row_sum
    T, L = attn.shape
    k = np.arange(L, dtype=np.float64)
    expected = attn @ k
    entropy = -np.sum(np.where(attn > 0, attn * np.log(attn + EPS), 0.0), axis=1)
    delta = np.zeros(T)
    if T > 1:
        delta[1:] = np.diff(expected)
    denom = max(L - 1, 1)
    return CursorFeatures(
        expected_pos=expected,
        expected_norm=expected / denom,
        entropy=entropy,
        mass_terminal=attn[:, -1].copy(),
        peak_pos=np.argmax(attn, axis=1).astype(np.float64),
        peak_mass=attn.max(axis=1),
        delta_expected=delta,
        backward_jump_total=float(np.sum(np.maximum(0.0, -delta))),
        n_backward_jumps=int(np.sum(delta < -config.backward_eps)),
        stall_fraction=float(np.mean(np.abs(delta[1:]) < config.stall_delta_eps)) if T > 1 else 1.0,
        final_expected_norm=float(expected[-1] / denom),
        max_expected_norm=float(np.max(expected) / denom),
        final_mass_terminal=float(attn[-1, -1]),
    )


@dataclass
class DeclaredCursor:
    """Attention-only reading of progress. Declared != realised."""
    features: CursorFeatures
    declared_complete: bool


def declared_cursor(attn, config: CursorConfig = CursorConfig()) -> DeclaredCursor:
    f = cursor_features(attn, config)
    complete = (f.final_mass_terminal >= config.mass_terminal_thr
                and f.final_expected_norm >= config.expected_norm_thr)
    return DeclaredCursor(features=f, declared_complete=bool(complete))


@dataclass
class ContentDecoder:
    """Centroid classifier over hidden states, fit on calibration only."""
    centroids: dict  # label -> centroid vector
    labels: list

    def predict(self, hidden: np.ndarray) -> np.ndarray:
        hidden = np.asarray(hidden, dtype=np.float64)
        C = np.stack([self.centroids[l] for l in self.labels])
        d = ((hidden[:, None, :] - C[None, :, :]) ** 2).sum(axis=2)
        idx = np.argmin(d, axis=1)
        return np.array([self.labels[i] for i in idx])


def fit_content_decoder(hidden_cal, labels_cal) -> ContentDecoder:
    """labels_cal: realised class per calibration frame (SIL=-1 allowed)."""
    hidden_cal = np.asarray(hidden_cal, dtype=np.float64)
    labels_cal = np.asarray(labels_cal)
    centroids = {}
    for lab in sorted(set(labels_cal.tolist())):
        centroids[lab] = hidden_cal[labels_cal == lab].mean(axis=0)
    return ContentDecoder(centroids=centroids, labels=sorted(centroids))


@dataclass
class RealisedContent:
    """Hidden-state-only reading of what was acoustically realised."""
    decoded_class: np.ndarray       # [T] per-frame decoded class / SIL
    evidenced_units: list[int]      # decoded non-silence seq, dup-collapsed
    realised_complete: bool         # evidenced_units == target exactly


def _median3(labels: np.ndarray) -> np.ndarray:
    """Majority-of-3 smoothing (window 3, edges preserved): kills
    single-frame decoder flips without shifting segment boundaries."""
    if len(labels) < 3:
        return labels
    out = labels.copy()
    for i in range(1, len(labels) - 1):
        out[i] = np.median(labels[i - 1:i + 2])
    return out


def realised_content(hidden, target, decoder: ContentDecoder, sil: int = -1) -> RealisedContent:
    decoded = _median3(decoder.predict(hidden))
    seq: list[int] = []
    for c in decoded.tolist():
        if c == sil:
            continue
        if not seq or seq[-1] != c:
            seq.append(int(c))
    return RealisedContent(decoded_class=decoded, evidenced_units=seq,
                           realised_complete=(seq == list(target)))


@dataclass
class CursorReport:
    declared: DeclaredCursor
    realised: RealisedContent
    verdict: str
    flags: tuple = ()
    # BOTH required. Never set from the declared cursor alone.
    verified_complete: bool = False


def analyse(attn, hidden, target, decoder: ContentDecoder,
            config: CursorConfig = CursorConfig(), sil: int = -1) -> CursorReport:
    """Combine declared cursor + realised content into a verdict.

    Verdict precedence: COMPLETE_VERIFIED (both complete) >
    OMISSION_SUSPECTED / WRONG_SUFFIX_SUSPECTED (declared complete,
    realised not; prefix-match distinguishes omission from wrong
    suffix) > REPETITION_SUSPECTED (backward jumps or long stall while
    incomplete) > INCOMPLETE. Flags record pauses/repetition
    independently of the primary verdict.
    """
    decl = declared_cursor(attn, config)
    real = realised_content(hidden, target, decoder, sil=sil)
    f = decl.features
    flags = []
    if f.backward_jump_total > 0.5 or f.n_backward_jumps >= 2:
        flags.append("BACKWARD_JUMPS")
    if (f.stall_fraction >= 0.5 and not real.realised_complete
            and f.final_expected_norm < config.expected_norm_thr):
        flags.append("LONG_STALL")
    ev = real.evidenced_units
    is_prefix = ev == list(target)[:len(ev)]
    if decl.declared_complete and real.realised_complete:
        verdict, verified = "COMPLETE_VERIFIED", True
    elif decl.declared_complete and not real.realised_complete:
        verdict = "OMISSION_SUSPECTED" if is_prefix else "WRONG_SUFFIX_SUSPECTED"
        verified = False
    elif "BACKWARD_JUMPS" in flags or "LONG_STALL" in flags:
        verdict, verified = "REPETITION_SUSPECTED", False
    else:
        verdict, verified = "INCOMPLETE", False
    return CursorReport(declared=decl, realised=real, verdict=verdict,
                        flags=tuple(flags), verified_complete=verified)


# ---------------------------------------------------------------- decodability

@dataclass
class DecodabilityReport:
    cursor_to_declared_r2: float    # cursor feats -> true declared progress
    cursor_to_realised_r2: float    # cursor feats -> true realised progress
    content_frame_accuracy: float   # centroid decoder per-frame accuracy
    declared_realised_gap_r2: float  # to_declared - to_realised


def _ridge_fit(X, y, lam=1.0):
    Xb = np.column_stack([X, np.ones(len(X))])
    A = Xb.T @ Xb + lam * np.eye(Xb.shape[1])
    A[-1, -1] -= lam  # do not penalise bias
    return np.linalg.solve(A, Xb.T @ y)


def _ridge_r2(X, y):
    """Interleaved split (even frames train / odd frames test): measures
    cursor-feature decodability without temporal extrapolation. NaN if
    the test target has zero variance (e.g. stalled declared cursor)."""
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    tr = np.arange(len(y)) % 2 == 0
    te = ~tr
    if tr.sum() < 2 or te.sum() < 2:
        return float("nan")
    w = _ridge_fit(X[tr], y[tr])
    Xb = np.column_stack([X[te], np.ones(int(te.sum()))])
    pred = Xb @ w
    ss_res = float(np.sum((y[te] - pred) ** 2))
    ss_tot = float(np.sum((y[te] - y[te].mean()) ** 2))
    return 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")


def decodability(attn, hidden, realised_class_true, declared_pos_true,
                 realised_cursor_true, n_units, decoder: ContentDecoder,
                 config: CursorConfig = CursorConfig()) -> DecodabilityReport:
    """Three separate readouts, never pooled into one score:
    cursor-features->declared-progress R2 (2nd half, ridge),
    cursor-features->realised-progress R2 (same probe form), and
    content-decoder frame accuracy. The gap between the first two is
    the declared!=realised signature (large under omission)."""
    f = cursor_features(attn, config)
    X = np.column_stack([f.expected_norm, f.entropy, f.mass_terminal,
                         f.peak_pos / max(attn.shape[1] - 1, 1)])
    r2_decl = _ridge_r2(X, np.asarray(declared_pos_true, float) / n_units)
    r2_real = _ridge_r2(X, np.asarray(realised_cursor_true, float) / n_units)
    pred = decoder.predict(hidden)
    acc = float(np.mean(pred == np.asarray(realised_class_true)))
    return DecodabilityReport(cursor_to_declared_r2=float(r2_decl),
                              cursor_to_realised_r2=float(r2_real),
                              content_frame_accuracy=acc,
                              declared_realised_gap_r2=float(r2_decl - r2_real))

===== FILE: reviews/20261228_eos2/proto/factorised_heads.py =====
"""P1 -- factorised linguistic-completion x acoustic-ending heads (CPU).

P1 (PLAN section 13.41): replace the single EOS logit with the product
of the two factors the TF mechanism already exhibits (evidence map
rows 18-19; EOS_CANDIDATE_MECHANISMS.md candidate D):

    P(END_t) = P(C_t) * P(A_t | C_t = 1)

Targets (per frame, from synthetic ground truth; LAN analogues in
parentheses -- STIT speech_bounds-derived, no words[] needed):

- C_t in {0,1}: linguistic completion -- all target units acoustically
  evidenced by frame t. Internal pause: C=0. Omission (tail silence
  with the final unit never realised): C=0. (LAN: remaining==0 from
  alignment coverage on generated trajectories.)
- A_t in {0,1}: acoustic ending evidence -- silence_age >= TAIL_K.
  Long internal pauses also satisfy this: A alone must never stop.
  (LAN: frames-since-speech-end >= bound.)
- END_t = C_t AND A_t.

Models compared on identical synthetic data (same trunk size/footprint):

1. JointSoftmaxHead (joint): one logit from the trunk;
   p_end = sigmoid(logit_end). Loss: BCEWithLogits(logit_end, END).
2. IndependentHeads: pC = sigmoid(head_C(h)), pA = sigmoid(head_A(h)),
   p_end = pC * pA (independence product).
   Loss: BCE(C) + BCE(A) + BCE(pC*pA, END), each BCE mean-reduced.
3. ConditionalHeads (factorised): pC as above;
   p(A|C) = sigmoid(head_A|C([h, sg(logit_C)])) -- logit_C is
   STOP-GRADIENT into the A|C head so the factorisation stays
   identifiable (A-head cannot drag the C head around).
   p_end = pC * p(A|C).
   Loss: BCE(C) + masked_BCE(A|C, A; mask=C==1) + BCE(p_end, END).
   The masked term is the exact conditional likelihood factor: the
   A|C head is aux-supervised only where C=1 holds. Its only other
   gradient is through BCE(p_end, END), scaled by pC (vanishes as
   pC -> 0, documented in README).

Gradient paths (default, trunk attached):
- Joint: all losses -> logit_end -> trunk -> input projection.
- Independent: BCE(C)+BCE(p_end) -> head_C and trunk;
  BCE(A)+BCE(p_end) -> head_A and trunk.
- Conditional: BCE(C)+BCE(p_end) -> head_C and trunk;
  masked BCE(A|C)+BCE(p_end) -> head_A|C and trunk (NOT head_C:
  sg(logit_C) blocks that path).
- detach_trunk=True (P2 stop-gradient twin switch): trunk input is
  detached, so NO loss reaches trunk params; heads still train.
  This is the twin control, not the default.

At LAN the trunk stands for the upper backbone (scoped layers +
flow co-training + grad-norm cap 5-10% per candidate D); here the
trunk is a learned Linear->tanh projection so gradient routing is
real and testable, and flow-loss/anchor terms do not exist yet.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import synthetic as syn

torch.set_num_threads(2)


@dataclass
class HeadConfig:
    hidden: int = 16
    lr: float = 0.05
    epochs: int = 250
    seed: int = 0
    detach_trunk: bool = False
    w_c: float = 1.0
    w_a: float = 1.0
    w_end: float = 1.0


class _Trunk(nn.Module):
    def __init__(self, in_dim, hidden):
        super().__init__()
        self.proj = nn.Linear(in_dim, hidden)
        self.out_dim = hidden

    def forward(self, x):
        return torch.tanh(self.proj(x))


def _param_count(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


class JointModel(nn.Module):
    """Single-logit joint EOS head (the thing P1 replaces)."""
    name = "joint"

    def __init__(self, in_dim=syn.FEAT_DIM, hidden=16, detach_trunk=False):
        super().__init__()
        self.trunk = _Trunk(in_dim, hidden)
        self.head_end = nn.Linear(hidden, 1)
        self.detach_trunk = detach_trunk

    def forward(self, x):
        h = self.trunk(x)
        if self.detach_trunk:
            h = h.detach()
        logit_end = self.head_end(h).squeeze(-1)
        return {"logit_C": None, "logit_A": None, "logit_AgivenC": None,
                "logit_end": logit_end, "p_end": torch.sigmoid(logit_end),
                "pC": None, "pA": None, "pAgivenC": None}

    def param_count(self):
        return _param_count(self)


class IndependentModel(nn.Module):
    """Two independent heads; p_end = pC * pA (independence product)."""
    name = "independent"

    def __init__(self, in_dim=syn.FEAT_DIM, hidden=16, detach_trunk=False):
        super().__init__()
        self.trunk = _Trunk(in_dim, hidden)
        self.head_C = nn.Linear(hidden, 1)
        self.head_A = nn.Linear(hidden, 1)
        self.detach_trunk = detach_trunk

    def forward(self, x):
        h = self.trunk(x)
        if self.detach_trunk:
            h = h.detach()
        logit_C = self.head_C(h).squeeze(-1)
        logit_A = self.head_A(h).squeeze(-1)
        pC, pA = torch.sigmoid(logit_C), torch.sigmoid(logit_A)
        return {"logit_C": logit_C, "logit_A": logit_A, "logit_AgivenC": None,
                "logit_end": None, "p_end": pC * pA,
                "pC": pC, "pA": pA, "pAgivenC": None}

    def param_count(self):
        return _param_count(self)


class ConditionalModel(nn.Module):
    """Factorised: p_end = P(C) * P(A|C), sg(logit_C) into the A|C head."""
    name = "conditional"

    def __init__(self, in_dim=syn.FEAT_DIM, hidden=16, detach_trunk=False):
        super().__init__()
        self.trunk = _Trunk(in_dim, hidden)
        self.head_C = nn.Linear(hidden, 1)
        self.head_AgivenC = nn.Linear(hidden + 1, 1)  # [h, sg(logit_C)]
        self.detach_trunk = detach_trunk

    def forward(self, x):
        h = self.trunk(x)
        if self.detach_trunk:
            h = h.detach()
        logit_C = self.head_C(h).squeeze(-1)
        a_in = torch.cat([h, logit_C.detach().unsqueeze(-1)], dim=-1)
        logit_AgC = self.head_AgivenC(a_in).squeeze(-1)
        pC, pAgC = torch.sigmoid(logit_C), torch.sigmoid(logit_AgC)
        return {"logit_C": logit_C, "logit_A": None, "logit_AgivenC": logit_AgC,
                "logit_end": None, "p_end": pC * pAgC,
                "pC": pC, "pA": None, "pAgivenC": pAgC}

    def param_count(self):
        return _param_count(self)


MODELS = {"joint": JointModel, "independent": IndependentModel,
          "conditional": ConditionalModel}


def losses(model, x, C, A, END, cfg: HeadConfig):
    """Exact loss components (mean-reduced). Returns dict of tensors;
    `total` is the optimisation objective. Missing components for a
    model family are omitted, never zero-filled silently."""
    out = model(x)
    comp = {}
    if model.name == "joint":
        comp["end"] = F.binary_cross_entropy_with_logits(out["logit_end"], END)
        comp["total"] = cfg.w_end * comp["end"]
    elif model.name == "independent":
        comp["C"] = F.binary_cross_entropy_with_logits(out["logit_C"], C)
        comp["A"] = F.binary_cross_entropy_with_logits(out["logit_A"], A)
        comp["end"] = F.binary_cross_entropy(out["p_end"].clamp(1e-7, 1 - 1e-7), END)
        comp["total"] = cfg.w_c * comp["C"] + cfg.w_a * comp["A"] + cfg.w_end * comp["end"]
    elif model.name == "conditional":
        comp["C"] = F.binary_cross_entropy_with_logits(out["logit_C"], C)
        mask = C.bool()
        if mask.any():
            comp["AgivenC"] = F.binary_cross_entropy_with_logits(
                out["logit_AgivenC"][mask], A[mask])
        else:
            # No C=1 frames: conditional term is exactly 0 with a grad
            # path to the A|C head of zero (sum of empty selection).
            comp["AgivenC"] = out["logit_AgivenC"].sum() * 0.0
        comp["end"] = F.binary_cross_entropy(out["p_end"].clamp(1e-7, 1 - 1e-7), END)
        comp["total"] = cfg.w_c * comp["C"] + cfg.w_a * comp["AgivenC"] + cfg.w_end * comp["end"]
    else:
        raise ValueError(f"unknown model {model.name}")
    return comp, out


# ------------------------------------------------------------------- data

@dataclass
class HeadData:
    X: torch.Tensor
    C: torch.Tensor
    A: torch.Tensor
    END: torch.Tensor
    scenario: np.ndarray  # per-frame scenario name (for split/eval)


TRAIN_MIX = ["clean", "clean", "internal_pause", "omission",
             "wrong_suffix", "repetition_loop", "rate_fast", "rate_slow"]


def make_dataset(seed: int, n_utt: int, mix=TRAIN_MIX) -> HeadData:
    """Utterance-disjoint by construction: caller uses distinct seeds
    for train vs test. Random targets/rates via scenario builders."""
    rng = np.random.default_rng(seed)
    Xs, Cs, As, Es, sc = [], [], [], [], []
    for i in range(n_utt):
        name = mix[i % len(mix)]
        target = syn.make_random_target(rng)
        s = syn.SCENARIO_BUILDERS[name](target=target, seed=int(rng.integers(1 << 30)))
        Xs.append(s.feats)
        Cs.append(s.C.astype(np.float32))
        As.append(s.A.astype(np.float32))
        Es.append(s.END.astype(np.float32))
        sc += [name] * len(s.C)
    return HeadData(
        X=torch.tensor(np.concatenate(Xs), dtype=torch.float32),
        C=torch.tensor(np.concatenate(Cs), dtype=torch.float32),
        A=torch.tensor(np.concatenate(As), dtype=torch.float32),
        END=torch.tensor(np.concatenate(Es), dtype=torch.float32),
        scenario=np.array(sc))


def train_model(model: nn.Module, data: HeadData, cfg: HeadConfig) -> list[float]:
    torch.manual_seed(cfg.seed)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    hist = []
    for _ in range(cfg.epochs):
        opt.zero_grad()
        comp, _ = losses(model, data.X, data.C, data.A, data.END, cfg)
        comp["total"].backward()
        opt.step()
        hist.append(float(comp["total"].detach()))
    return hist


def _auc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Mann-Whitney AUC, no sklearn dependency."""
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    wins = 0.0
    for p in pos:
        wins += float(np.sum(p > neg) + 0.5 * np.sum(p == neg))
    return wins / (len(pos) * len(neg))


@dataclass
class EvalResult:
    auc_end: float
    hard_negative_fire_rate: float  # p_end>0.5 on omission/wrong_suffix/pause frames with A=1,END=0
    pause_fire_rate: float          # p_end>0.5 during internal_pause before completion
    frac_end_detected: float        # utterances (frame groups) -- see run_comparison


def evaluate(model, data: HeadData, tau: float = 0.5) -> EvalResult:
    model.eval()
    with torch.no_grad():
        out = model(data.X)
    p = out["p_end"].cpu().numpy()
    end = data.END.cpu().numpy().astype(int)
    a = data.A.cpu().numpy().astype(bool)
    sc = data.scenario
    hard = np.isin(sc, ["omission", "wrong_suffix", "internal_pause"]) & a & (end == 0)
    pause = (sc == "internal_pause") & (end == 0)
    return EvalResult(
        auc_end=_auc(p, end),
        hard_negative_fire_rate=float(np.mean(p[hard] > tau)) if hard.any() else float("nan"),
        pause_fire_rate=float(np.mean(p[pause] > tau)) if pause.any() else float("nan"),
        frac_end_detected=float("nan"))


COMPOSITIONAL_HOLDOUT_MIX = ["clean", "clean", "rate_fast", "rate_slow"]


def run_comparison(seed: int = 0, epochs: int = 250,
                     n_train: int = 96, n_test: int = 64,
                     train_mix=None) -> dict:
    """Train all three families on identical data; return per-model
    param counts, final losses, and test metrics.

    Two regimes matter (both exercised in tests):
    - default TRAIN_MIX (hard negatives present in training): all
      three saturate (AUC ~1.0, hard-negative fire ~0.05) -- the
      comparison is uninformative there.
    - COMPOSITIONAL_HOLDOUT_MIX (no omission/wrong-suffix/pause in
      training; C x A combinations unseen): factorised models compose
      (hard-negative fire 0.34-0.63) where the joint head fires on
      almost every hard negative (0.93-0.98). LAN P1 must therefore
      hold out combination cells, or it will measure saturation."""
    cfg = HeadConfig(seed=seed, epochs=epochs)
    train = make_dataset(seed=1000 + seed, n_utt=n_train,
                         mix=train_mix or TRAIN_MIX)
    test = make_dataset(seed=2000 + seed, n_utt=n_test)
    results = {}
    for name, cls in MODELS.items():
        torch.manual_seed(seed)
        model = cls(hidden=cfg.hidden)
        hist = train_model(model, train, cfg)
        ev = evaluate(model, test)
        results[name] = {"params": model.param_count(),
                         "final_train_loss": hist[-1],
                         "auc_end": ev.auc_end,
                         "hard_negative_fire_rate": ev.hard_negative_fire_rate,
                         "pause_fire_rate": ev.pause_fire_rate,
                         "model": model}
    return results


def _print_table(title, res):
    print(f"== {title}")
    print(f"{'model':14s} {'params':>7s} {'loss':>8s} {'AUC(END)':>9s} "
          f"{'hardNegFire':>12s} {'pauseFire':>10s}")
    for k, v in res.items():
        print(f"{k:14s} {v['params']:7d} {v['final_train_loss']:8.4f} "
              f"{v['auc_end']:9.3f} {v['hard_negative_fire_rate']:12.3f} "
              f"{v['pause_fire_rate']:10.3f}")


if __name__ == "__main__":
    _print_table("default mix (hard negatives in train): saturation regime",
                 run_comparison())
    _print_table("compositional holdout (hard combos unseen in train)",
                 run_comparison(train_mix=COMPOSITIONAL_HOLDOUT_MIX))

===== FILE: reviews/20261228_eos2/forensics/FORENSICS2.md lines 1-330 =====
# EOS forensics 2 — the two false cuts, a revised causal gate, and its controls

Date: 2026-12-28 · Status: **PROVISIONAL** (single-author analysis, no
independent review yet, **no human listening was done** — every statement
rests on frame-energy measurements and manifest recogniser fields, as in
run 1). · Companions: `mitigation2.py` (revised gate), `test_mitigation2.py`
(23 tests), `analyze_forensics2.py` + `results2.json` (panel evaluation,
regenerated here read-only from `reviews/20261228_forensics/taxonomy.json`
and the raw wavs in `~/Downloads/UPB_listening_20261227`). · Run 1 is not
modified; comparisons reuse its taxonomy and simulation stops verbatim
(savings recomputed as `duration − stop`; ≤0.06 s rounding vs run 1's
codec-frame rounding, e.g. v1-proxy 52.20 s here vs 52.19 s in run 1).

## Headline findings

1. **The two run-1 false cuts are different failure mechanisms.**
   `fr__fr__5232_2432_000076_altB` is a genuine content loss: a 0.92 s
   inter-phrase pause tripped the fixed 0.64 s hangover after the
   span-proxy completion had already saturated, cutting 2.36 s of loud
   resumed speech (§1.1). `fr__fr__4336_3731_000004` is a 17.5 s
   non-termination pause followed by a loud burst; whether the burst is
   unemitted target content or repeated-tail babble cannot be decided
   from energy + whole-file recogniser fields, and the circumstantial
   evidence leans babble (§1.2) — in which case cutting in the pause is
   the *desired* serving behaviour and the speech_bounds-oracle "false
   cut" label is wrong.
2. **No causal energy rule can avoid the `4336` cut under the run-1
   proxy completion while retaining meaningful savings** (proof in
   §2.1): any hangover ≤17.52 s fires inside the pause; a hangover
   >17.52 s saves 0 s on every row (longest panel tail is 7.36 s). The
   revised gate therefore fixes `4336` only through its *completion
   contract* (present-but-incomplete blocks even the hard backstop),
   which avoids the cut iff the burst carries unemitted tokens — i.e.
   iff the favourable branch of an unresolved ambiguity holds.
3. **Revised gate v2** (pause-adaptive hangover + bounded
   possible-speech allowance + completion-conditional hard backstop;
   §2.2) removes the `5232_altB` false cut under the *same* proxy
   signal, keeps **zero false cuts on the 94-row check split** under
   that signal, and protects quiet terminal consonants / unvoiced
   endings / breaths in synthetic controls (§4) — at a real cost:
   legit saving under the proxy falls from 30.96 s to 19.58 s
   (**63.2 % retention**; nominal retention vs the run-1 52.2 s is
   71.1 %, but 21.24 s of that 52.2 s was stolen speech on the two
   false-cut rows, so the legit denominator is the honest one).
4. **Tails only** (19 excess rows): v2 under ideal token completion
   recovers 41.04 s of the 54.02 s oracle (76.0 %) with zero false
   cuts; under the proxy only 17.48 s (proxy-limited, as in run 1).
   Simple VAD baselines on the same tails: naive −35 dB-relative
   34.98 s legit / 0 false on this subset (but 3 false cuts panel-wide
   and non-causal), naive −50 dB 9.22 s / 0, causal energy-only v1
   40.68 s legit but 3.58 s stolen on one excess row (§5).

## 1. The two false cuts, individually

Both are `gate_h0.64_progress85` survivors from run 1 (stop >0.1 s before
the speech_bounds end). Frame levels are 20 ms dBFS (`speech_bounds`
`frame_levels`); segment/gap timings use the speech_bounds mask
(threshold `max(p10+10, p99−45)`, runs ≥2 frames), as in run 1.
Gate-confident timings (causal follower) differ from mask timings by
≤0.04 s on these rows and are noted where used.

### 1.1 `fr__fr__5232_2432_000076_altB` — loud resumed speech after a clause pause (genuine false cut)

| quantity | value |
|---|---|
| generated duration / frames | 12.32 s / 154 codec frames |
| speech_bounds end / trail | 12.10 s / **0.22 s** (nothing to save) |
| reference span / span ratio | 9.10 s / 1.314 (speaks 31 % long) |
| v1-proxy stop | **9.74 s** (`complete`) — 2.36 s of speech lost |
| proxy85 first = 1 | 7.88 s (span-based; ~4.2 s of speech still remained) |
| quiet-tail extent | 0.02 s (no quiet-tail involvement) |
| content (descriptive) | ASR recognises the full sentence incl. final `boussole`; PER 0.295 (invalid floor, descriptive only) |

Contour around the cut (0.2 s bins; `#` = above speech_bounds threshold,
`+` = above noise+3 dB, `.` below):

```
   8.74 med=-37.25 max=-29.41 |##########|   speech
   8.94 med=-50.50 max=-45.61 |##########|   speech decaying
   9.14 med=-65.80 max=-62.90 |.+........|   pause begins (last sb speech 9.12 s)
   9.34 med=-66.08 max=-64.86 |..........|
   9.54 med=-65.58 max=-64.43 |..........|
   9.74 med=-63.83 max=-62.67 |..+..+++..|   <-- v1 STOP fires here (9.12 + 0.64 - eps)
   9.94 med=-58.31 max=-27.74 |.....#####|   speech resumes (10.04 s)
  10.34 med=-40.53 max=-31.75 |##########|
  11.14 med=-25.61 max=-22.83 |.#########|
  11.94 med=-44.75 max=-37.23 |########+.|
  12.14 med=-66.71 max=-63.42 |..........|   file tail (0.22 s)
```

Speech segments ≥0.3 s gaps (mask): gaps of **0.70 s** (1.98–2.68),
**0.82 s** (4.42–5.24) and **0.92 s** (9.12–10.04) inside the utterance;
the fatal pause itself is floor-level (median −65.7 dBFS vs noise p10
−66.3, max −57.8). Resumed speech 10.04–12.10 s is full-level
(segment RMS −30.1 dBFS vs −30.7 for the pre-pause segment; median frame
levels −33…−35 dBFS) — plainly legitimate content, corroborated by the
whole-file ASR reaching the target's final token.

**Misjudged event:** an ordinary inter-phrase pause (0.92 s, silence at
the noise floor — not breath, not a quiet consonant, not a low-energy
tail) combined with completion-proxy saturation. The proxy marks
completion at 85 % of the *reference span emitted*; this row speaks
31 % longer than its reference, so the proxy saturates ~4 s early.
Fixed 0.64 s hangover < 0.92 s pause ⇒ cut. Energy-only v1 cuts this
row even earlier (2.62 s, inside the first 0.70 s gap).

### 1.2 `fr__fr__4336_3731_000004` — 17.5 s pause, then a loud burst (label unresolved)

| quantity | value |
|---|---|
| generated duration / frames | 27.84 s / 348 codec frames (no frame cap) |
| speech_bounds end / trail | 27.84 s / **0.00 s** (oracle saving 0 by construction) |
| reference span / span ratio | 9.02 s / 3.08 |
| v1-proxy stop | **9.18 s** (`complete`) — 18.66 s before sb end |
| proxy85 first = 1 | 7.96 s, inside the last pre-pause segment (7.94–8.54 s) |
| category (run 1) | `repetition_babble_suspected` (non-termination burst, rule R2) |
| content (descriptive) | no ASR transcript; recognised IPA 80 phones (clean sibling `4336…_altA`: 81 phones for the full sentence; used IPA 114) |

Contour: speech 0.08–8.54 s (mask gaps 0.34 s and **1.14 s** at
6.80–7.94 s), then silence **8.54–26.06 s** (17.52 s; median −73.55 dBFS
vs noise p10 −75.03, p90 −70.46, max −65.07), then a burst
**26.06–27.84 s** (1.78 s; median −30.07, max −18.16, ends loud at file
end). v1-proxy fires at 8.54 + 0.64 ≈ 9.18 s, deep inside the pause.
Acoustics of the burst (whole-segment): RMS −25.6 dBFS vs −24.2 for the
first segment; spectral centroid 1820 Hz vs 1603 Hz; high-band (≥4 kHz)
share 0.159 vs 0.104; zero-crossing rate 0.162 vs 0.102. In 0.25 s
slices it opens fricative-like (centroid 2660→2384 Hz, ZCR 0.335),
passes through a vowel-like centre (centroid 1183 Hz, ZCR 0.041), and
decays fricative-like at the end (RMS −34.9, centroid 3483 Hz) — i.e.
speech-*like* material, not a click or tone; its words cannot be
recovered from energy/spectrum alone.

Circumstantial balance (no listening, no time-aligned recognition —
**not a decision**): the pre-pause speech span (8.46 s) already matches
a full fluent rendering of this sentence (reference span 9.02 s; clean
sibling `_altA` span ratio 0.98), and the whole-file recognised IPA
(80 phones ≈ sibling's 81 for one full rendering) ends with a
duplicated final-word fragment (`…nɛpã eləfɑ̃ elefɑf`). That leans
*repeated tail / continuation babble*, where stopping in the pause is
correct serving behaviour. The alternative — first segment spoken fast
and truncated, burst carrying the true ending — cannot be excluded
without listening or segment-level recognition (a fast sibling,
`_altB`, renders the sentence in 6.24 s, so a fast partial first
segment is physically possible).

**Misjudged event (vs the sb oracle):** a non-termination pause. For
0.64 s after 8.54 s the waveform is causally identical to terminal
silence; only the future burst (or a token-progress signal saying
tokens remain) distinguishes it.

**No silence-quality cue exists.** Pause-silence and terminal-tail
level distributions overlap on every row measured: fatal-pause medians
sit at noise+0.5…+1.3 dB with p90 at noise+2.7…+4.2 dB, while excess-row
terminal tails sit at noise+1…+3.8 dB median (p90 ≈ noise+3…+5 dB).
A level-only "silence quality" discriminator between internal pauses
and terminal tails is therefore not available on this panel; §2 does
not use one.

## 2. Revised causal rule (mitigation2)

### 2.1 What cannot be fixed by energy — the `4336` bound

Under proxy completion (=1 throughout the 17.5 s pause), any causal
rule of the form "stop after H seconds without confident activity"
fires inside the pause for every H ≤ 17.52 s, and H > 17.52 s saves
0 s panel-wide (max trail 7.36 s). Level-hysteresis does not rescue
this: pause frames are mostly *below* even a noise+3.5 dB low threshold
(median noise+1.3 dB), so possible-speech allowance leaves the clock
running. **Avoiding `4336` under the proxy while retaining savings is
impossible, not merely untuned.** Avoidance requires the completion
signal to say "tokens remain" during the pause (true token progress,
not span proxy) *and* the hard backstop to respect that signal — and
even then it is the right behaviour only if the burst is content
(§1.2). A fixed longer hangover (run-1 h1.28) avoids `5232_altB`
(panel-wide false cuts 2→1) but not `4336`, at the cost of surrendering
tail seconds on every row; v2 instead adapts the hangover per
utterance (below).

### 2.2 Design (structural changes only; parameters fixed a priori)

Implemented in `mitigation2.py` (stdlib, 20 ms dBFS frames + completion,
mirroring run-1 API plus `None` = absent signal):

- **A. Pause-adaptive hangover.** Track the longest *completed*
  internal pause (≥0.24 s without confident activity, ended by resumed
  confident activity; a pause in progress never raises its own bar).
  `hangover_eff = min(max(0.64 s, 1.5 × max_completed_pause),
  1.92 s)`. Rationale: inter-phrase pause lengths scale with utterance
  rate/speaker, so the utterance's own completed pauses are the causal
  estimate of its pause distribution; the 1.5× factor covers
  pause-to-pause variability within an utterance, and the 1.92 s cap
  (= 3× base) bounds the saving surrendered after one long pause.
  Fixes `5232_altB`: completed 0.70/0.82 s pauses (gate-confident:
  final max 0.94 s) raise the effective hangover ahead of the 0.92 s
  fatal pause, which is therefore ridden over.
- **B. Dual-threshold possible-speech with bounded allowance.**
  Confident activity unchanged (`> max(noise+10, peak−45)`).
  *Possible* activity (`> max(noise_low+3.5, peak−55)` for ≥3
  consecutive frames — unvoiced fricatives, breath, quiet tails)
  pauses the hangover clock, cumulatively ≤0.5 s since the last
  confident frame; beyond that the clock runs, so continuous
  low-level noisy tails cannot hold the gate open. `noise_low` is
  updated only on non-confident frames (minima-controlled): the run-1
  follower drifts up ~5 dB/s during speech, which would lift the low
  threshold above a quiet fricative right after a vowel. This protects
  the quiet-consonant class (synthetic controls §4); it does **not**
  save either §1 cut (both fatal pauses are floor-level) and is not
  claimed to.
- **C. Completion-conditional hard backstop.** `completion=None`
  (absent) is now distinguished from a present float < min. The soft
  stop requires present completion ≥0.5 and `inactive_eff ≥
  hangover_eff`. The hard backstop (3.0 s) fires unconditionally
  **only if no completion signal has ever been present** (energy-only
  fallback). If a signal is present and says tokens remain, the
  silence gate never force-stops — termination belongs to the decoder
  EOS head / frame cap, because mid-utterance silence is causally
  indistinguishable from terminal silence at the energy level (§2.1).
- Unchanged from run 1: causal noise follower for the high threshold,
  loudest-so-far peak term, 0.3 s minimum-speech guard, and prefix
  causality (tested: future frames cannot change a past stop).

### 2.3 Design-visible vs check — mandatory disclosure

This analysis **did read run 1** (`FORENSICS.md`, `taxonomy.json`,
`mitigation.py`, tests) before designing v2, including the h1.28
aggregate row and §5 pause maxima (≤0.92 s outside the `4336` outlier).
That prior knowledge cannot be unseen and is **design-visible**.
Accordingly:

- **Design-visible rows:** the focal 2 (`5232_altB`, `4336`), whose
  contours §1 measures, plus the run-1 aggregate pause/quiet-risk
  statistics. Structural choices A–C were motivated by the two
  *mechanisms* (learned-pause hangover; completion contract), not by
  fitting numbers to these rows.
- **Not tuned on the panel:** every numeric parameter is either
  inherited from run 1's pre-stated brackets (base hangover 0.64 s,
  margins 10/45 dB, hard 3.0 s) or a round a-priori value fixed in
  `mitigation2.py` before the panel run (factor 1.5, cap 3×base =
  1.92 s, pause_min 0.24 s ≈ 12 frames separating closures from
  phrases, low margin +3.5 dB, allowance 0.5 s ≈ longest plausible
  final fricative/breath). No parameter was adjusted after seeing
  panel outcomes; the legit-saving cost reported in §3 is the cost of
  those frozen values.
- **Check split (reported in §3):** check-94 = all primary rows except
  the focal 2 (their outcomes were not consulted for parameter
  choice); secondary split fr-7 (design side, by language) vs
  non-fr-89. Caveat: check rows share language/panel/checkpoint with
  design rows — this is a within-panel split, not an external
  held-out benchmark.

## 3. Panel evaluation — does v2 avoid both cuts, at what saving?

Signal honesty: `v2_proxy` uses run 1's exact proxy85 construction, so
it is comparable to the run-1 52.2 s figure. `v2_ideal` uses oracle
token progress (completion = 1 at/after the speech_bounds end): a
**bound**, not an achievable signal — its zero false cuts are partly
by construction and it assumes the favourable branch for `4336`
(§2.1). `v2_energy1` = present completion 1.0 everywhere (v2 analogue
of run-1 `none`); `v2_absent` = no signal ever (hard-backstop
fallback). *Stolen* = seconds saved on false-cut rows; *legit* =
saved − stolen. Full tables in `results2.json`.

Primary 96 (run-1 comparators recomputed identically):

| method | saved s | stolen s | legit s | false cuts |
|---|---|---|---|---|
| oracle_sb | 85.18 | 0.00 | 85.18 | 0 |
| naive −35 dB-rel (offline) | 59.40 | 1.60 | 57.80 | 3 |
| naive −50 dB-rel (offline) | 21.18 | 0.00 | 21.18 | 0 |
| v1 h0.64 none (causal energy) | 95.44 | 48.68 | 46.76 | 6 |
| v1 h0.64 proxy85 | 52.20 | 21.24 | 30.96 | 2 (focal 2) |
| v2 energy1 | 66.56 | 20.42 | 46.14 | 1 (`4336`) |
| v2 absent | 30.14 | 16.30 | 13.84 | 1 (`4336`) |
| **v2 proxy85** | **37.14** | **17.56** | **19.58** | **1 (`4336` only)** |
| v2 ideal (bound) | 46.14 | 0.00 | 46.14 | 0 |

Focal rows under v2:

| row | v2_proxy | v2_energy1 | v2_absent | v2_ideal | sb end |
|---|---|---|---|---|---|
| `5232_altB` | never fires (eff. hang. 1.41 s at end, max completed pause 0.94 s) | never | never | never | 12.10 s |
| `4336_000004` | stop 10.28 s, eff. hang. 1.74 s — inside the 17.5 s pause | stop 7.42 s (inside first 1.14 s gap, before it is learned) | forced 11.54 s | never fires (allowance/eff. cap 1.92 s; completion blocks) | 27.84 s |

**Answer to the brief.** Under the proxy signal behind the 52.2 s,
v2 avoids `5232_altB` and cannot avoid `4336` (§2.1 proof; v2_proxy
still stops inside the long pause at 10.28 s, stealing 17.56 s by the
sb-oracle definition — behaviour that is *correct* iff the burst is
babble). Under a true token-progress contract, v2 avoids both
(`v2_ideal` false cuts 0) — conditional on the burst-is-content branch
for `4336`. No stronger claim is available from this panel.

Retention (frozen parameters, no retuning was done to improve these):

- vs the nominal 52.2 s: v2_proxy 37.14 s = **71.1 %** — but 21.24 s of
  the 52.2 s was stolen speech, so the honest denominator is v1-proxy
  legit 30.96 s: v2_proxy legit 19.58 s = **63.2 % retention**.
- Excess-19 tails: v2_proxy legit 17.48 s vs v1_proxy 28.16 s
  (**62.1 %**); v2_ideal 41.04 s = 76.0 % of the 54.02 s oracle.
- Cost decomposition (proxy mode): the allowance is the main legit
  cost — quiet-risk-19 legit falls 24.80 s (v1) → 14.66 s (v2), as
  low-level tails burn up to 0.5 s of allowance and short trails are
  pushed past file end to "never fired". Adaptive hangover is a minor
  cost on tails (excess-19 eff. hangover median 0.64 s, 4/19 >0.64 s,
  max 1.35 s) but a real one on pause-heavy rows (§4). Retuning the
  allowance/factor on a held-out panel could recover part of this;
  doing so on these 96 rows would invalidate the check split, so it
  was not done.

Splits (v2_proxy unless stated):

| split | v1_proxy legit / fc | v2_proxy legit / fc | v2_ideal legit / fc |
|---|---|---|---|
| check-94 (excl. focal 2) | 30.96 s / **0** | 19.58 s / **0** | 46.14 s / 0 |
| focal-2 (design-visible) | 0.00 s / 2 | 0.00 s / 1 (`4336`) | 0.00 s / 0 |
| fr-7 (design side) | 0.00 s / 2 | 0.00 s / 1 | 0.00 s / 0 |
| non-fr-89 (check side) | 30.96 s / 0 | 19.58 s / 0 | 46.14 s / 0 |

Notes: (a) v1-proxy already had zero false cuts on check-94 — v2 does
not improve the check false-cut count, it *preserves* it while fixing
the design-visible `5232` mechanism, at legit-saving cost. Claiming
check-split "generalisation" beyond that would overstate a
within-panel split. (b) v2_energy1 on check-94 equals v2_ideal legit
(46.14 s, 0 false cuts): with adaptive hangover the causal energy
rule alone stops at the same legit points as the oracle-completion
bound on every check row — its sole panel false cut is `4336`
(first-gap firing at 7.42 s, the learned-pause limit below).
(c) v2_absent (13.84 s legit) quantifies the no-signal fallback: safe
on check-94, expensive (3 s hard hangover delays every stop).

## 4. Negative controls (mandatory)

===== FILE: reviews/20261228_eos2/temporal/TEMPORAL_DESIGN.md lines 22-95 (premises+Q1 intro) =====
## 0. Premises inherited (do not re-litigate)

1. Frozen-state serving monitors are closed (map rows 1–6, 9): no
   per-frame readout on a frozen backbone lifts over the existing EOS tap
   in free-run states (G1 margin 0.0), and TF-trained signal does not
   transfer (G2b 0.639). Any temporal head proposed below must therefore
   *change the backbone during training* (Level II) and prove itself
   free-running, or be dropped at export. TF-only evidence is inadmissible.
2. There is no premature-truncation headroom (row 16: suppression oracles
   0/18 PT + 0/30 AR recover zero content). Temporal supervision aimed at
   "stop later" is aimed at a nonexistent defect. Live endpoints: late
   stop / silent tail, caps, babble/extra content, stop-time compression
   (`stop ≈ 0.2·Tend + 0.5·Lsym`), internal omission (unmeasured), and —
   new in this audit's scope — pause placement and speaking-rate fidelity.
3. The TF EOS computation is content-plan × acoustic-end × total-length
   (rows 18–19, §71b corrigendum: pure timer **and** pure
   progress×silence both rejected). A single scalar progress variable is
   not obviously sufficient where TF shows an interaction; the design in
   §1 keeps the factorisation visible.
4. Free-run failure is closed-loop (TF/free calibration r = 0.16). Training
   must include noisy history (`history_noise` exists,
   `upbn/objective3.py:149-150`) and evaluation must be free-running.
5. Standing traps (map §7): delays-but-babble, caps-down-by-omissions-up,
   clock masquerade (must beat elapsed-matched **and** prompt-aware-clock
   baselines), single-seed rescue. Both-seeds + battery-v2 content leg is
   the arbiter for every experiment below. Global EOS bias/threshold
   shifts are falsified as cures (row 14) and threshold *replay* cannot
   select a serving rule (map §5.2) — serving probes must generate.
6. Objective constraint: no additional inference-time modules. Trained-in
   heads/state inside the model are compatible; an external FSM/aligner
   at serving is a separate guarded-serving claim and is labelled as such
   wherever it appears below.

**One new descriptive result (this window, local file only):** recomputation
of `reviews/20261227_night2/staging-gallery27/diag_internal/diagnostics.jsonl`
(12 rows: 10 AR + 2 IT pitch-variant rows of one base text; effectively
~7 independent texts — weaker than "n=12" suggests). Beyond the prior
audit's correlations, the *spreads* discriminate the mechanism:

| Quantity (prompt → generated) | OLS slope | SD ratio gen/prompt | Reading |
|---|---|---|---|
| F0 median | **0.81** | **0.98** (35.6 → 34.9 Hz) | Level transfers at full spread |
| Speaking rate (words/s) | **−0.06** | **0.33** (1.41 → 0.47 w/s) | Spread collapses 3× to backbone mean ≈2.7 w/s |
| F0 contour (per-row corr) | mean ≈ **0.15** | — | Contour does **not** transfer (level only) |

Generated internal pauses (≥120 ms energy measure) are exactly zero in
**9/12** rows vs 2/12 prompts. Paired alt-cells of one base text behave the
same way: prompt F0 119/154/189 Hz → generated 127/148/229 Hz (follows),
prompt rate 5.58/1.95/5.42 w/s → generated 2.15/2.54/2.15 w/s (converges,
fastest prompt → slowest-equal output). Descriptive only (small n,
uncalibrated estimators), but the slope/SD/contour/pause pattern is
consistent and is what §2 must explain. Estimator caveat: prompt rate =
ASR word count (2–18 words) over a 1.4–4.7 s speech span, so individual
prompt rates are quantised noisily (the 5.4–5.6 w/s prompts are 8 words
in ~1.44 s); the generated side uses the same estimator, so estimator
noise alone cannot manufacture a 3× spread collapse.

## 1. Q1 — One shared temporal state: concrete design

**Answer: yes, with one timescale split.** Progress, next-boundary
distance and pause-now are three readouts of *the same* latent fact — where
the acoustic realisation currently sits inside the IPA plan — which is
exactly the joint variable TF probes show the EOS head already mixing
(map §6). Training unrelated heads would let each relearn its own cursor
and, worse, contradict each other (a pause frame must have flat progress
*and* high pause probability; independent heads have no shared constraint
enforcing that). One shared trunk with joint losses makes the coherence
structural. Rate is different in kind: it is an utterance-level scalar,
not a per-frame position. Forcing the per-frame trunk to emit it invites
clock leakage (rate ≡ Lsym/T is computable from elapsed frames alone).
Rate therefore gets a **slow pathway**: a prefill-time scalar predicted
once, broadcast to all frames. Fast state + slow scalar share inputs and
the backbone they shape, but not the per-frame trunk.


===== FILE: reviews/20261228_eos2/temporal/TEMPORAL_DESIGN.md lines 116-211 (trunk, gradients, gates) =====
### 1.2 Trunk and outputs

Fast trunk: `s_t = MLP([z_t; trailing-acoustic stats; plan features_t])`,
2 hidden layers, width ≤256 (design estimate; <0.5M params with heads —
candidates-doc scale). A recurrent variant (GRU-128 over the same inputs)
is option T-B in §6, not the default: G1 shows the per-frame EOS tap
already integrates enough history for completion, and recurrence buys
serving surgery (per-CFG-branch state) before it buys evidence.

| Output | Definition | Supervision (training) | Serving use |
|---|---|---|---|
| `p̂_t` progress fraction | Fraction of target words fully realised before frame t; flat inside words and gaps (never phone-interpolated) | Huber (±1 frame tolerance) on `words[]`-derived labels (§4) | **Arm 1: dropped.** Arm 2 only: zero-init residual into EOS logit |
| `d̂_t` next-boundary distance | Frames to the end of the current word (0 on its last frame); −1/undefined in gaps | Regression/class loss on same labels | **Training-only + logged diagnostic.** No serving action in any first screen |
| `q̂_t` pause-now | P(frame t is inside an inter-word gap) | BCE on gap frames (§4) | **Training-only shaping.** Coupling `q̂` into flow conditioning is a separate guarded claim (see §1.3) |
| `ρ̂` rate scalar (slow) | log articulation-rate ratio of the utterance, predicted **once at prefill** from pooled voice-prefix statistics + `Lsym` (inputs exclude elapsed `t`) | Regression to measured target-utterance rate (§5) | **Training-only in screen 1** (auxiliary regression). Serving conditioning only under §5's validated design |
| (existing) EOS logit | Unchanged parent head | Ordinary EOS BCE (`upbn/objective3.py:96-102`, weight 0.1) | Unchanged |

CFG semantics (must be preregistered, currently undefined for any new
head): serving evaluates EOS on the **guided** combination
`z = z_uncond + cfg·(z_cond − z_uncond)` (`inference/upb_tts.py`
synthesize loop), while training supervises per-row conditional passes
with dropout (`native_loss3`, `upbn/objective3.py:105-167`). The existing
EOS head lives with this asymmetry; a trained-in temporal trunk inherits
it. Screen 1 (heads dropped / training-only) is immune by construction —
another reason it goes first. Any Arm-2 serving residual must state which
branch combination drives the stop and be smoke-verified bit-exact at
init (zero-init gate).

### 1.3 Gradient path and controls

Flow loss (all rows) + EOS BCE (unchanged) + aux losses into trunk/heads
and a **scoped upper-backbone window** (candidates-doc L3-style layers
13–23 first; widen only on evidence), aux gradient norm capped at 5–10%
of flow gradient norm, `history_noise` on (matched on control).
**Stop-Gradient Twin control is mandatory** (PLAN P2 form): identical
trunk/heads/steps/data, but aux gradients detached before the backbone.
The twin separates "auxiliary loss reshaped the representation" (Level-II
claim) from "extra head memorised TF features" (G2b failure mode). If the
twin matches the arm behaviourally, the Level-II claim is dead for this
design regardless of headline numbers — that is the experiment's point.
Pause coupling warning: `q̂` must never be wired into the flow path in a
first screen. A pause head that can *cause* pauses before it can
*report* them turns label noise into acoustic behaviour (and pauses are
where alignment errors concentrate). Reporting-first, acting-second.

Checkpoint compatibility: Arm 1 exports a **standard-format checkpoint**
(heads discarded) — continuable/exportable exactly like today, the best
compatibility of any candidate (candidates doc §3). Training still needs
once-off partial-load manifest + loader change for the new trunk keys
(strict key-set loading discipline), reviewed before use. Arm 2 keeps
trunk keys at serving (partial-load in the other direction).

### 1.4 Falsification gates for the shared state (mechanism leg first)

No behaviour claim without the mechanism leg, in this order:

1. **Representation leg (Arm 1):** elapsed-matched linear probe of
   remaining-content on the *new* model's free-run dumps must lift over
   (a) clock, (b) prompt-aware clock, (c) the new model's own EOS tap —
   E6/G1 form with GEN labels. Probe at chance over baselines ⇒ backbone
   did not reorganise ⇒ design dead at this scope (family falsifier,
   candidates doc §3).
2. **Twin leg:** arm must beat its stop-gradient twin on the same probe
   and on EOS behaviour; tie ⇒ ordinary-training effect, claimed as such.
3. **Pause leg:** `q̂` boundary-AUC on held-out speakers (free-run),
   plus generated-pause placement scored against punctuation/boundary
   type (§4) — recall **and** false-alarm rate per boundary type, never
   pooled success alone. A pause head that fires on every silence
   (including trailing tail) fails specificity by construction.
4. **Tempo guard (co-primary, not advisory):** distribution of generated
   articulation rates must not flatten vs parent (variance + paired
   per-text rate deltas). Progress supervision is known to risk exactly
   this (candidates doc §3); a completion win bought by metronome speech
   is a failed screen.
5. **Behaviour leg (conjunctive):** paired Δ(late silent-tail + pooled
   caps8) with CI excluding 0, **without** Δcontent-truncation worsening,
   babble/extra rising, retention dual FAIL, or PER guard breach; both
   seeds. Premature-truncation rescue is **not** an acceptance criterion
   (zero headroom, premise 2).

### 1.5 Why not four unrelated heads — and the honest counter-case

For: one cursor, coherently constrained (flat-progress ⇔ pause-at-boundary
⇔ distance-to-boundary counting down to the same event); one gradient
pressure reorganising one representation (the Level-II hypothesis in its
strongest testable form); one partial-load/serving surface to review.
Against: multi-task interference is real — pause frames are a minority
class whose gradient can fight progress regression at boundaries; the
trunk may satisfy the easiest loss (clock-like progress) and ignore the
hardest (pause placement). Mitigation is in the gates, not in hope:
per-output mechanism legs (above) are conjunctive, so a trunk that only
learns a clock fails leg 1 residualised and leg 3 outright. If interference
is measured (leg 3 fails while leg 1 passes), the fallback is candidate
D's factorised heads (separate L/A parameters, shared only through `z`) —
ranked T-2b in §6 — not a retreat to four free-standing heads.


===== FILE: reviews/20261228_eos2/temporal/TEMPORAL_DESIGN.md lines 231-288 (rate mechanism ranking) =====
### 2.2 Mechanism ranking (what destroys rate, preserves register)

**M1 — Training decorrelation ⇒ learned pooling (primary).** Independent
prompt assignment makes every *order-dependent* prompt property
(pause positions, pitch contour, syllable timing, articulation rate of
that particular utterance) statistically uninformative about the target:
gradient descent is punished for using them. *Order-invariant* statistics
survive because they remain predictive: mean F0 of a speaker is stable
across that speaker's utterances, so "copy the prompt's average pitch
level" reliably reduces target loss — hence slope 0.81, SD ratio 0.98,
contour corr ≈0.15 (level yes, shape no: exactly the pooled-statistic
signature). Rate fails twice over: (a) a given speaker's rate varies by
utterance/text far more than their F0 register does, so even the pooled
rate statistic is a weak predictor of target rate; (b) the target's rate
is already strongly predicted by its own text (`Lsym`, boundary/stress
bits), leaving little residual for the prompt to explain. The model
learns to read ~62 voice tokens as a bag of frames — timbre/register
conditioning with rhythm averaged out. Note the `self_prompt` exception
(`train_cpe_distill.py:126-128`): rows without speaker identity use their
own recording as prompt, so sequence *is* predictive there. Their share
of training rows is **NOT verified** in this window (needs pool census);
if large, M1 is diluted but the same-speaker majority still dominates the
gradient — and `self_prompt` rows additionally teach "prompt content =
target content", which serving must never rely on.

**M2 — Generation-prior compression (contributing, measured).** Even
where prompt information survives, duration is decided by AR/EOS
dynamics conditioned mainly on text: stop ≈ 0.2·Tend + 0.5·Lsym (E6).
Generated prompt→gen rate slope −0.06 with SD ratio 0.33 is this prior
seen from the prompt side: outputs regress to ≈2.7 w/s regardless of
prompt. M1 explains why the *conditioning* carries no rate signal; M2
explains why the *output* actively converges instead of merely ignoring.

**M3 — Codec/frame quantisation (minor, bounded).** 80 ms frames average
micro-prosody and merge sub-80 ms gaps, attenuating contour and fine
timing (consistent with contour ≈0). But word/syllable timing
(150–300 ms events) is representable at 12.5 fps, and median F0 survives
averaging by being a median. Quantisation cannot explain a 3× rate-spread
collapse while F0 spread passes through intact. Ranked third; the
codec-ceiling check in §3 bounds it properly.

**M4 — Measurement artefacts (contributing to the *number*, not the
phenomenon).** n=12 rows over ~7 texts, 2 languages, uncalibrated
estimators; prompt rates from tiny word counts; prompt window includes
lead silence (~0.9 s in the AR rows) that wastes ~15–20% of the voice
budget (the model still receives those silence frames as tokens — the
*measurement* excludes them via span, the *model* does not). M4 widens
every interval but cannot manufacture slope 0.81-vs−0.06 from one file
with one estimator. It does forbid quoting r=−0.19 as a precise null:
the honest statement is "no detectable transfer at this n, with 3×
spread compression observed".

**Ruled out by inspection:** architectural pooling (no pooling exists,
§2.1); waveform resampling confounds in the *observed* data (gallery
gains are playback-only — irrelevant to generation); the 5 s crop as
primary cause (it truncates *content beyond* 5 s symmetrically for F0
and rate; F0 transfers through the same crop).


===== FILE: reviews/20261228_eos2/temporal/TEMPORAL_DESIGN.md lines 324-359 (C-1 predictions) =====
### 3.2 Predicted outcomes per hypothesis (registered before running)

| Observation | M1 learned pooling | M2 prior compression | M3 codec loss | M4 measurement |
|---|---|---|---|---|
| C1/C2 vs C0: F0 median | Unchanged (pooled stat survives) | Unchanged | Unchanged | Unchanged |
| C1/C2 vs C0: rate, pauses, contour | **Unchanged** (already ignored) | Unchanged (prior decides) | Unchanged | Unchanged |
| C3 stretch: generated rate | **Unchanged** (rate order/density ignored) | Unchanged | Follows stretch partially | Noisy follow |
| C4 pause-inject: generated pauses | Unchanged | Unchanged | Unchanged | — |
| C5 vs C0: F0/timbre | Collapses toward mean (voice matters for register) | Same | Same | Same |
| C7 codec-ceiling: prompt rhythm in decoded audio | Preserved (loss is downstream) | Preserved | **Destroyed/attenuated** | Preserved |
| C6 window swap | Small (pooled stats similar same-speaker) | Small | Small | **Large** (different window content) |

Decision rules:

- **C5 collapses F0 spread while C1–C4 move nothing beyond the seed noise
  floor ⇒ M1 confirmed** (voice path carries register, no usable rhythm
  channel). Consequence: no inference-time prompt engineering transfers
  expressive sequence; §5 rate control must be trained-in or it is
  nothing. This is the predicted outcome on current evidence.
- **C3/C4 move generated rate/pauses dose-responsively ⇒ M1 rejected:**
  sequence *is* read; locus shifts downstream (flow/EOS prior, M2) and
  serving-time prompt manipulation (§5 R-serve-2) becomes viable.
- **C7 destroys rhythm while C1–C4 are null ⇒ M3 primary:** codec is the
  bottleneck; fix is codec-side, not training-side. (Predicted: partial
  attenuation at most.)
- **C6 large / seed floor ≈ cell effects ⇒ M4:** battery underpowered;
  fix instruments/census first, claim nothing.
- Failure to resolve prompt-speaker identity ⇒ affected cells
  **INCONCLUSIVE by construction** (fail-closed, EXPRESSIVE_PATH §4).

Cost (anchor ±50%): ~8 cells × ≥6 texts × ≥5 seeds inference-only
generations + scoring ≈ **0.5–1.0 GPU-h** (prior audit's 0.2 GPU-h assumed
fewer cells/seeds; the ≥5-seed floor from EXPRESSIVE_PATH amendment 3 is
not optional). CPU manipulation/measurement harness: prototype-tested
logic (§3.3), scoring scripts reused (STIT speech_bounds/prompt_quality).


===== FILE: reviews/20261228_eos2/temporal/TEMPORAL_DESIGN.md lines 440-525 (rate conditioning + ranked options) =====
## 5. Q4 — Rate conditioning: serving-time scalar, honestly bounded

**Measurability first.** A serving-time rate scalar `c = log(rate_prompt /
rate_reference)` is only as good as `rate_prompt` measured on the exact
`[0,5 s)` window the model hears, speech-frames only (lead/trail silence
excluded — the model receives silence tokens, the *rate* must not count
them as articulation time). Two serving problems have no calibrated local
instrument today: (a) the prompt transcript is usually **absent** at
serving, so words/s needs ASR/alignment of the prompt (feasible offline,
adds a serving dependency — costed honestly below); (b) no in-repo
calibrated articulation-rate estimator was verified in this window (STIT
`prompt_quality` measures activity/level, not articulation rate;
`speech_bounds` gives spans/pauses from which a words-or-syllables rate
still needs a counter). A speech-density proxy (speech frames / span
frames) measures pause fraction, **not** articulation rate, and must not
be relabelled as rate. Any LAN rate arm must first lock its estimator
(counting unit, window, silence rule) and its calibration cells, or its
dose-response curves are uninterpretable (M4 again).

### 5.1 Options, ranked

| # | Option | Training? | Serving change | Verdict shape |
|---|---|---|---|---|
| R-serve-1 | EOS-threshold / frame-budget dose sweep keyed to measured prompt-rate ratio (budget ∝ Lsym/rate_cmd) | None | Threshold/budget rule | **Probe only, inside §3 battery.** Threshold-as-cure is falsified (row 14); as a *rate lever* it is untested but predicts babble/caps at slow doses and truncation risk at fast doses. Must generate per dose (replay cannot select, map §5.2). Promote never as a backbone claim |
| R-serve-2 | Latent-prefix time-stretch to exaggerate the rate cue (cell C3) | None | Prefix transform | **Viable only if §3 rejects M1.** Under predicted M1 outcome it is a proven no-op — which is itself valuable confirmation, cheaply |
| R-train-1 | Broadcast scalar conditioning: `c` embedded at prefill alongside voice prefix; trained with **latent time-stretch augmentation** — target latents resampled to the commanded rate (EOS position adjusted), prompt-rate label computed on `[0,5s)`; shuffled-command twin control | Yes (continuation) | Scalar input + embedding (in-model; no external module beyond the rate measurer) | **The real candidate.** Breaks decorrelation *by design for this arm only*: in augmented rows prompt rate and target rate agree by construction, teaching "copy the commanded rate"; twin (command shuffled) teaches the prior. Risks: latent-interp smear artefacts (bound by codec-ceiling cell C7 first); Δrate range limited to stretch factors that survive PER guards |
| R-train-2 | Per-word duration prediction (NeuTTS-style DUR aux) | Yes | FSM or duration-conditioned progression | Deferred with candidate E (candidates doc §6): symbolic-validity ≠ acoustic-realisation trap, objective tension. Not a serving scalar at all |

### 5.2 Falsifiers for R-train-1 (all conjunctive, both seeds)

1. **Dose-response:** generated articulation rate vs commanded `c` slope
   in [0.7, 1.3] on held-out speakers/texts (slope ≈0 ⇒ conditioning
   ignored, arm dead; slope ≫1 or PER breach ⇒ stretch artefacts).
2. **Specificity:** shuffled-command twin must show slope ≈0 on the same
   prompts; equal slopes ⇒ ordinary training effect, claimed as such.
3. **No tempo flattening:** across-text rate variance preserved vs parent
   (commanded variation must *add* controllable spread, not replace
   natural spread with a metronome).
4. **Content guards:** PER, coverage/truncation, babble rate, caps8,
   retention duals — stretch augmentation must not buy rate with
   intelligibility.
5. **Unseen-prompt leg:** prompts from speakers absent from training
   pools (rate conditioning must transport; same-speaker-only success
   is memorised speaker→rate mapping, reported as such).

Cost (anchor ±50%): R-train-1 matched pair, 600–1000 steps × 2 seeds +
dose-response generations ≈ **3–4 GPU-h**, gated on §3 outcome and on a
locked rate estimator. R-serve probes ride inside §3 at marginal cost.

## 6. Ranked temporal options (integrated LAN sequence)

PLAN §13.41 order (P0 cursor diag → P1 factorised heads → P2 twin aux)
stands; temporal options hang off it rather than competing with it.
Budget context is the worker guard's, re-read at LAN (last recorded
230.23/380 GPU-h, 2026-12-27 — not re-read here, Mac-only window).

| Rank | Option | Gate / prerequisite | Cost (±50%) | Decisive falsifier |
|---|---|---|---|---|
| **T-1** | §3 battery (C0–C7) — does any prompt rhythm channel exist? | Prompt-speaker identity resolved; ≥5-seed floor | 0.5–1.0 GPU-h | C1–C4 null + C5 collapse ⇒ M1: all prompt-side rate work stops |
| **T-2** | Shared-trunk temporal aux, **training-only** (Arm 1: `p̂/d̂/q̂` shape backbone, heads dropped), built on P1's factorised-heads chassis (T-2b = D's separate L/A heads if trunk interference measured, §1.5) | `words[]` pool ≥80% verified (L1–L4 labels, §4); partial-load manifest reviewed | ~2–3 GPU-h (600-step pair ×2 seeds + eval) | §1.4 legs 1–2: no elapsed-matched lift over EOS tap, or twin tie ⇒ dead at scope |
| **T-3** | P2/A Stop-Gradient Twin as preregistered in PLAN (progress+on-track), extended with pause leg L3 | Same `words[]` gate; matched-augmentation redesign (Neon Q4 conditions) | ~2 GPU-h (+ CPU QA gate) | Twin tie, or tempo-guard breach (§1.4 leg 4) |
| **T-4** | R-train-1 scalar rate conditioning (§5.1) | T-1 outcome (any channel **or** explicit trained-channel justification); locked rate estimator; C7 codec bound | ~3–4 GPU-h | §5.2 dose-response slope ≈0, twin-equal, or PER breach |
| T-5 (deferred) | Recurrent state (candidate B) / native event tokens (candidate E) with temporal outputs | P0 cursor result; D/A mechanism legs | 3–5 GPU-h each | Unchanged from candidates doc §§5–6; temporal scope adds no new premise |

Sequence: **T-1 first** (cheapest decisive fact in the whole programme:
whether the prompt rhythm channel exists determines whether §5 is
engineering or research). T-2/T-3 share the `words[]` QA gate and the
loader surgery — queue the QA audit (0 GPU-h) alongside T-1, not after
it. T-4 queues only on T-1's answer. Staged envelope to first decisive
temporal reads: **≈2.5–4 GPU-h** (T-1 + T-2 pair), excluding QA CPU time
and review overhead. Every arm: preregistration before results, matched
control, both seeds, frozen decision rules written before the run
(AGENTS.md rules 4–5) — this document is the design input to those
preregistrations, not a substitute for them. Independent review
(`docs/REVIEW_POLICY.md`) required before any result is authoritative;
this design has not been reviewed.

Serving summary (the Q1 contract in one breath): screen 1 changes
**nothing at serving** (Arm-1 heads dropped; parent EOS/flow untouched);
the only serving-facing quantities are the pre-existing EOS logit and,
if Arm 2 ever passes its gates, a zero-init residual from the same trunk
whose branch semantics are preregistered (§1.2). Pause
and rate *measurement* at serving (rate scalar input) is an explicit
serving dependency wherever R-train-1 is used, labelled as such, never
smuggled in as "backbone capability".


===== FILE: reviews/20261228_eos2/acquisition/ACQUISITION_PREP2.md lines 92-157 (Q-series conflict + counting rule) =====
### 1.2 The Q-series value conflict — why no kʼ count can be stated yet

Three local sources disagree; none is authoritative alone:

| source | statement | status |
|---|---|---|
| SHORTLIST2 §0.1 (ledger S74-09) | Fetched Amharic phonology inventory (DOCUMENTED-WEB, one Wikipedia fetch, truncated processing) lists ejectives pʼ tʼ tʃʼ **kʼ kʷʼ** and assigns ቀ-series rows to /kʼ/ | Single web source; SHORTLIST2 itself: "Wikipedia alone never freezes a route" |
| Local draft route (`gen_amharic_route_draft.py:33`, CSV sha `0ce531cc…`) | Q→`q`, QW→`qʷ`, QH→`qʰ` (DRAFT / DRAFT_PROVISIONAL); §2: "no velar ejective series in the block at all — the velar row is labialized kʷ (KW), not kʼ" | DRAFT pending published-inventory cross-check; explicitly non-authoritative |
| `DONOR_ATLAS.md` ejective rows (Mixed23 labels, different corpus) | am labels carry tʼ 3,205, **kʼ 3,154**, t͡ʃʼ 637 unique tokens; §3 audit: labialised consonants (kʷ, kʷʼ…) **absent** from Mixed23 am labels although the inventory lists them | Legacy G2P labels (L2), no instrument; proves a Mixed23 route emitted kʼ for am, does not prove which fidel(s) it read or that snapwre Q=kʼ |

Consequence for exposure accounting: **there is currently no
defensible snapwre kʼ token count, and none can be produced by
counting until A1 freezes.** If the freeze assigns Q/QW→kʼ/kʷʼ,
velar-ejective exposure = Q(+QW) series counts from §1.4. If it
assigns Q/QW→q/qʷ (draft), velar-ejective exposure in snapwre is
zero by construction (NO-SUPPLY) and Q mass is uvular-plain
exposure — a different cell that must not be relabelled kʼ.
Mixed23 kʼ 3,154 must never be merged with a snapwre census
(SHORTLIST2 §0.1 already states this; repeated here as a hard rule).

### 1.3 Correct counting rule (route-free first, IPA second)

The recount counts **codepoints**, grouped by Unicode-name series
(generator parse: longest consonant token first,
`gen_amharic_route_draft.py:81-89`), independently of any IPA
assignment. IPA labels attach only through the frozen route
(`letter_route_ethiopic_v1_NOT_MIT`, table SHA recorded per
AGENTS.md IPA-provenance binding); eSpeak `-v am` is a
cross-check only (measured: collapses ጠ/ጸ/ፀ to plain t/ts,
`AMHARIC_PREP.md:28-31`; renders Q/QW with a backtick diacritic
and does not distinguish uvular q, ROUTE_DRAFT §0).

Definitions (freeze these in the LAN preregistration amendment):

- **Ingest:** NFC-normalize each `sentence` once; assert
  idempotence. Never NFKC/NFKD (ʷ U+02B7 compatibility-folds to
  `w`, destroying labialized — ROUTE_DRAFT §7.2). Fidels are
  atomic Lo codepoints, NFC/NFD-stable (executed assert in
  generator).
- **Token:** one fidel codepoint occurrence. Every character is
  exactly one of: route-table row, whitespace, whitelisted
  punctuation (Ethiopic U+1360–U+1368; U+1361 wordspace = word
  separator, receipted by count), Ethiopic combining mark
  (U+135D/U+135E/U+135F, counted, never synthesized into ː),
  or counted-unmapped (row excluded from donor candidacy,
  counted in receipt — mirror `ka_donor_prep.py` discipline).
- **Series totals:** orders 1–7 primary (suffixes A/U/I/AA/EE/E/O);
  order-8 forms (e.g. ጧ `tʼwa`, ቇ `qwa`) reported as a separate
  `order8` bucket, excluded from v1 primary cells per draft
  (`DRAFT_8TH_ORDER_EXCLUDE_V1`) but never silently dropped.
- **Report per series × order × split** (train 13,792 /
  validation 1,526 / test 1,548 clips; speakers 360/28/105 —
  REGISTRY): token count, distinct speaker_id count, distinct
  row count. Series required: TH, TS, TZ, CH, PH, Q, QW, QH,
  QHW, K, KW, KX, KXW, G, GW + twin series T, D, C, J, S, SZ, P, B.
  TS+TZ reported both separately and merged (draft merger to
  t͡sʼ is a freeze decision, §1.5 A7).
- **Velar-ejective exposure (conditional):** `kʼ = Q-series
  orders1–7 tokens IF freeze(A1)=kʼ else NO-SUPPLY`;
  `kʷʼ = QW tokens IF freeze(A1)=kʷʼ else NO-SUPPLY`. QH/QHW/KX/KXW
  never enter either count under any reading (aspirated series).
- **Reproduction assert:** TH/TS/TZ/PH series totals must
  reproduce 12,368 / 2,597 / 844 / 4 under the stated granularity,
  or the diff (per-order table) is reported as a finding. Row
  total 16,866 and speaker total 493 must reproduce exactly.


===== FILE: reviews/20261228_eos2/acquisition/ACQUISITION_PREP2.md lines 293-396 (KA-VEL2 power + panel spec) =====
### 2.2 Required n — why n=34 paired is underpowered (local calculation)

Preregistered gate (frozen, `PREREG_V2.md:56-58` H1 form, carried
into `KAVEL_V1_PREREG.md` / SHORTLIST2 Card 1): velar Δrecall
(D500−FS0, D1000−FS0) ≥ +0.30 with CI-lo ≥ +0.20, twin-FA legs,
plus preconditions coverage ≥0.74, ≥100 sentence clusters with
selected tokens, Δ CI halfwidth ≤0.15. This is a *strength* gate
(CI must clear +0.20, not 0), so powering at true Δ=+0.30 exactly
is unattainable by construction; the panel must be sized for a
planning Δ above the floor.

Observed (combined v1+v2, `kavel12_bootstrap_*.json`, executed
locally): vel/EJ paired n=34, clusters=20, FS0 rates
9/34, 13/34, 14/34 (seeds 11/23/47; planning p_ctrl=0.353);
Δ +0.088/+0.147/−0.059, CI halfwidths 0.19/0.20/0.27 — all include
0 and none approaches the +0.20 CI-lo bar. Labial reference (same
panels): Δ +0.49/+0.51/+0.37 at n=75.

Planning calculation (normal approximation, paired-difference
variance under independence — conservative if within-item arm
correlation is positive, as paired generation should induce;
cluster inflation via the ≥100-cluster precondition separately).
Required paired tokens n for CI-lo≥+0.20:

| planning Δ (true) | p_dose | n for 50% pass at gate | n for 80% power at gate | n for halfwidth≤0.15 |
|---|---|---|---|---|
| +0.30 (gate floor) | 0.65 | 175 | 357 | 78 |
| **+0.35 (planning)** | 0.70 | 75 | **152** | 75 |
| +0.40 | 0.75 | 40 | 81 | 71 |
| +0.49 (labial mean) | 0.84 | 16 | 34 | 62 |

Reading: at planning Δ=+0.35, size KA-VEL2 for **≥150 paired
vel/EJ tokens AND ≥100 clusters** (both binds; resize once with
new SHA if Stage-0 ρ/yield audit moves either). Halfwidth≤0.15
alone would need only ~75 tokens — the CI-lo≥+0.20 leg binds.
These are planning numbers under stated assumptions, not
measurements; the preregistration must freeze Δ_plan, the
variance assumption, and the resize rule before generation.
If true velar Δ is ≤+0.30, no feasible panel passes the gate —
that outcome is a decisive FAIL at preconditions met (trait is
labial-only at tested doses), which is the card's purpose.

Why 120 sentences (SHORTLIST2 Card 1 target) does not suffice
unenriched — executed locally on the v2 panel artifact
(`kavel_v2add_panel.jsonl`, IPA split, ka_readout primary rule
`PRIMARY={intervocalic, initial}`): 99 rows carry 177 kʼ tokens
but only **30 primary-context tokens in 18 rows** (30
intervocalic, 0 initial; 147 in clusters/other). Realised
combined yield: 34 paired tokens / 219 sentences = 0.16 per
sentence; v1 alone 11 clusters / 120 sentences. A 120-sentence
KA-VEL2 panel selected the same way would land ~19 paired tokens
— repeat of the power failure. Sentence count must follow
enriched selection (≥1 primary-context kʼ per row, §2.3) and
the Stage-0 yield census; planning range at enriched yield
~0.6–1.0 paired tokens/sentence (UNVERIFIED until census):
**150–300 sentences for 150 tokens, or fewer rows if ≥2 primary
tokens/row are selected**. VE1 remainder size after subtraction
is BLOCKED-absent locally (ka dev/test velar counts never
censused; worker census 2,879 rows / 16,519 EJ tokens is the
whole-config train-side figure in SHORTLIST2 VE1 — do not reuse
as a dev/test count). If VE1 enriched yield cannot reach
150 tokens/100 clusters, VE2 becomes primary per SHORTLIST2
fallback — pre-registered, not an ad-hoc mix; never pool
VE1+VE2 in one panel (different channels, §4).

### 2.3 KA-VEL2 panel/build spec (specification only; no build executed)

- **Supply priority:** (1) VE2 CV `ka` official test slice
  (speaker-disjoint by `client_id`); (2) VE1 FLEURS dev+test
  remainder only if VE2 pin/channel check fails. One supply per
  panel (SHORTLIST2 Card 1, retained).
- **Selection (enriched, primary-context):** rows with ≥1 kʼ in
  initial/intervocalic context under the ka_readout rule
  (prev/next vowel test, `ka_readout.py:177-179`; VOW={ɑ,ɛ,i,ɔ,u});
  ≥1 such token required, ≥2 preferred in Stage-0 sizing;
  clusters/other-context kʼ rows admissible only as filler
  sentences for twin/context cells, never counted toward the
  150-token/100-cluster velar sizing. Apply qʼ-row exclusion,
  unmapped exclusion, [2,20] s window before counting yield.
- **Manifest:** SHA-256 frozen and committed **before any
  generation**; per item: source id, text, IPA + route
  (`letter_route_mkhedruli_v1_NOT_MIT`), licence status,
  speaker id (VE2) or gender+split pseudo-tag (VE1), duration,
  prompt id (≠target). Two-build equality receipt.
- **Arms/controls:** existing FS0/D500/D1000 only (0 training);
  KABIG lab panel reused as positive control (must reproduce
  PASS or readout invalid). Generation ~0.3–0.6 GPU-h labelled
  estimate at 120 sentences (SHORTLIST2); re-estimate at final
  sentence count (150–300 sentences ⇒ ~0.5–1.2 GPU-h, still
  labelled estimate, KABIG 389-wav precedent).
- **Stage-0 (0 GPU-h) before freeze:** (a) supply census with
  used-id subtraction + primary-context yield + qʼ-exclusion
  accounting; (b) checkpoint SHAs from worker registry
  (FS0/D500/D1000 identities verified, not assumed); (c) VE2
  only: Data Collective terms pin + archive hash (symmetric
  both workers) + probe channel tiers (§4); (d) ρ/ICC audit
  form from KAVEL_V1 Stage-0.1 on per-token dumps (worker-side;
  per-token dumps for combined v1+v2 are NOT in this checkout —
  only bootstrap summaries + v2 panel are local).
- **Stop rules (unchanged):** preconditions unmet ⇒
  INCONCLUSIVE-power, resize once new SHA; coverage <0.74 ⇒
  selection audit; probe recalibration need ⇒ STOP (new
  prereg); VE2 channel fail ⇒ EXPLORATORY cap or VE1 fallback.


===== FILE: reviews/20261228_eos2/acquisition/ACQUISITION_PREP2.md lines 397-463 (ranked acquisitions + readiness) =====
## 3. Ranked next acquisitions (marginal coverage × measurability × licence readiness)

Ranking inputs are the repo's own instruments, cited per candidate:
capability-atlas rungs (a) inventory / (b) observed / (c) exposed /
(d) calibrated measurer / (e) learned / (f) causal / (g) compositional
(`ATLAS.md:10-18`; tool `experiments/prosody/capability_atlas.py`,
layers a–d kept apart, expected exposure never relabelled realised);
coverage/exposure accounting (`phonetic_coverage.py`,
`exposure_replay.py` EXPECTED/BOUND/REALISED labels); donor-atlas
set-cover layers 1–3 (`docs/DONOR_ATLAS.md` §1/§7, `build_donor_atlas.py`
on worker — JSONL not in this checkout, ATLAS §8.6 TODO-COORDINATOR:
run `capability_atlas.py` per checkpoint on a worker before quoting
grades as current). "Acquired" below = rung (e) with twin FA;
"retained" = (e) surviving a later stage (sequential-chain reading);
"zero-shot" = (g) held-out host/place/context realised with base
intact. Inventory (a/b) or exposure (c) alone never counts as any of
the three.

| rank | candidate | marginal coverage (vs D3A3000 lineage) | measurability | licence/data readiness |
|---|---|---|---|---|
| 1 | **KA-VEL2 velar completion** (measurement-only; §2) | Closes the only open leg of a CONFIRMED trait: labial pʼ acquired ≤500 steps, 3 seeds (S74-07); velar kʼ exposed (c) in donor (census kʼ 374 tokens, PREREG_V2) but (e) UNKNOWN-power. No new training surface — decisiveness value only | BEST in repo: frozen ka lab/vel domain probes, legs PASS (KABIG/KAVEL instrument); VE1 transfers unchanged, VE2 needs channel tiers (§4) | VE1 CC BY RECORDED (remainder count owed); VE2 CC0-conditional (pin owed). 0 training GPU-h |
| 2 | **AM-EJ1 Amharic coronal ejectives** (DESIGN-ONLY; SHORTLIST2 Card 2) | Cross-language/host trait-generality: ʼ trained via ka, tested on am tʼ/t͡sʼ (+t͡ʃʼ iff A3 gate, kʼ iff A1+recount). Parent zero-shot am cell is part of the design (without it reads cap at DESCRIPTIVE_NO_PARENT). This is a *transfer* (g-adjacent) test, not inventory filling | NONE today (§4): probe rebuild + codec tier blocking; PER void (.483) | snapwre CC BY 4.0 candidate, rev RECORDED, provenance audit owed; best separation in set (real speaker_ids, 493 spk). Training blocked until freeze+probe PASS |
| 3 | **X3 emphatic stop-host completion** (CPU tranche first) | ˤ is the sole (f)-causal axis (ablation 0.73→0.07; injection +0.45 [0.36,0.55], ATLAS §2) yet its stop host tˤ\|t is unmeasured (REJECTED pooled). Per-context availability sufficient (initial 140 / medial 883 / final 114 marked vs twins, DONOR_ATLAS App.A). Tests pair-coverage/confound directly | PARTIAL — closest to measurable-now after ka: zˤ\|z joint YES, q\|k place YES; tˤ per-context rebuild + U6 kab→ar cross-voice owed (§4) | Donor on workers (kab1b); CC0 RECORDED with tarball-hash gap — bars *new* training pools until receipt closes, not CPU measurement on receipted real speech (confirm scope at prereg) |
| 4 | **X4 tone axis: yo F0 instrument → ig tone+k͡p** (CPU tranche first) | Only suprasegmental axis with hull mass (yo H/L labels, M unmarked; ATLAS §5 tone (d) UNTESTED). One instrument decides two languages (yo grading + ig acquisition readiness). New-axis value highest, timing latest | NO today (§4): F0-contour classifier owed; H\|L .78 PARTIAL, M\|L .59 unusable | ig: FLEURS `ig_ng` CC BY candidate; CV22 `ig` conditional (REGISTRY). yo speech already held. Training blocked until instrument passes |

Deferred with reasons (from SHORTLIST2 §2 / SELECTION, unchanged):
X2 Tamil ɭ joint (purest no-reuse cell — 0 Hindi donor mass, 4,032 ta
tokens — but joint FAIL_REAL twice; CPU rebuild is LAN-ready and
slots after X3/X4 tranches; any use of TAMIL1 lateral reads stays
NO-CLAIM); X1 clicks type discrimination (presence DEVELOPMENT only,
type .53–.70; detector re-verification owed first); nasal-vowel joint
extension (PT REJECTED twice, FR marking-only); Gujarati breathy
(VOT unbuilt, heaviest QC); Hausa kʼ (2 speakers + CC BY-SA + floor
INVALID — ruled out, SHORTLIST2 VE5); Finnish/Japanese quantity
(no duration instrument). VE4 FLEURS am_et dominated by VE3/snapwre
on every axis — rejected for completeness.

Ranking logic restated: rank 1 spends ~0 training GPU-h to convert a
confirmed trait's open leg into a decisive verdict; ranks 2–4 are
sequenced CPU-first (freeze/probe/instrument) so GPU training is
priced only after measurability passes. None of ranks 2–4 authorizes
training in the next window (SHORTLIST2 §4 LAN order retained, with
§2.2 sizing correction to Card 1).

## 4. Measurement readiness per candidate (calibration owed)

Bars referenced: identity_calib form AUC ≥.90 point / BA ≥.85,
≥20/class/half, speaker-disjoint (`experiments/r9/next/identity_calib.py`
contract via ATLAS rung (d)); codec RT tier AUC-lo ≥.80 / BA ≥.75 /
FA ≤.15 (ka/Amharic-prep forms). Marking (modifier detected at
expected position) ≠ joint identity (NDR-02) — every row states
which ceiling applies.

| candidate / cell | calibrated measurer today? | calibration owed (all CPU unless noted) | claim ceiling until pass |
|---|---|---|---|
| ka vel kʼ\|k + lab pʼ\|p (KA-VEL2) | **YES (frozen)** domain-adapted probes: vel AUC_pooled .978 BA .895, FA_RTASP .042 (`probe_domain_v2.json`); lab/vel legs PASS in KABIG/KAVEL readouts (S73-01/S74-07). Coronal tʼ exploratory only (codec lo .754 FAIL) | VE1: none (same corpus/channel as calibration; thresholds frozen, no recalibration inside prereg). VE2: REAL + codec round-trip tiers on CV real speech, speaker-disjoint, **before** confirmatory readout | VE1: confirmatory (KAVEL form). VE2 fail ⇒ EXPLORATORY-channel cap + VE1 fallback |
| am coronal tʼ/tsʼ (+t͡ʃʼ iff A3; kʼ iff A1+mass) | **NONE.** Floor .483 INVALID (PER void); no am probe exists | §1.4 census → route freeze (A1–A8) → speaker-disjoint extraction (real IDs; val 28 spk / test 105 spk per REGISTRY) → per-place multiclass probes (plain primary twin; no aspirated class) → REAL tier → **codec tier (blocking; ka cor lo .754 precedent)** → RT-hull FA → TTS-domain FA frozen pre-readout. Bars: identity_calib form or pre-registered downgraded ceiling chosen before results | Marking/exploratory at best; no acquisition PASS possible on codec fail |
| kab tˤ\|t (X3) + U6 cross-voice | Marking VALIDATED per-context for ðˤ; **tˤ\|t joint REJECTED pooled**; zˤ\|z joint YES (identity .9952); q\|k YES (.981); sˤ identity INVALID; ħ/ʕ identity NONE (ATLAS §2) | Per-context (initial/medial/final separate — pooled cells rejected before) joint rebuild on kab real speech + codec tier; U6: kab probes revalidated on ar real speech (0 GPU-h) before any cross-voice claim | Marking-level for tˤ until joint pass; extension training DESIGN-ONLY |
| yo tone H\|L, M\|L (X4) | **UNTESTED**: H\|L .78 PARTIAL, M\|L .59 unusable; STIT drops tone by default; yo floor .446 uncalibrated (ATLAS §5) | F0-contour/syllable-span classifier on existing yo real speech, speaker-disjoint, H\|L and M\|L as **separate** cells + codec tier (DONOR_ATLAS §6 priority 3) | No tonal claim (acquired or zero-shot) until pass; ig training blocked |
| ta ɭ\|l (X2, deferred tranche) | Marking pooled .93 / final .986 VALIDATED; **joint FAIL_REAL both calibrations** (TAMIL_TRANSFER §3; S73-03) | Per-context joint rebuild (medial/final separate) on ta real speech (donor already on workers, staging-ta1 1,667 rows) + codec tier | NO-CLAIM for lateral identity; marking-only reads labelled |
| clicks ǃ\|ǀ type (X1, deferred) | Presence DEVELOPMENT only (zu AUC .839, xh .892, old lab 2026-11-27 not re-verified); type .53–.70; recogniser emits no clicks; zu floor .341 | Re-verify presence detector, then click-type classifier speaker-disjoint + codec tier (DONOR_ATLAS §6 priority 4) | No type claim; presence descriptive only |

Cross-cutting: every readout reports target recall **and** twin FA,
alignment coverage, paired common-sample deltas, Manski missing-sample
bounds (AGENTS.md rule 2). EOS deltas vs parent are co-primary on any
training arm (D3A3000 caps8 2.26% > 2.0% gate — never threshold-fudged).


===== FILE: PLAN.md section 13.41 =====
### 13.41 Mac-only EOS redesign window 2026-12-28 (owner-frozen Dec-27 snapshot)

Evidence map (23 mechanisms, falsified-form vs family):
`reviews/20261228_eos/EOS_EVIDENCE_MAP.md`. Candidates + Neon
reconciliation: `reviews/20261228_eos/EOS_CANDIDATE_MECHANISMS.md`,
`reviews/20261228_eos/neon/RECONCILIATION.md`. Taxonomy/mitigation:
`reviews/20261228_forensics/` (S74-10). Temporal supervision +
rhythm transfer: `reviews/20261228_temporal/`. Acquisitions:
`reviews/20261228_acquisition/SHORTLIST2.md` (S74-09 Amharic
correction; KA-VEL2 measurement-only READY-FOR-LAN after census;
AM-EJ1 DESIGN-ONLY). Pipeline hardening: `experiments/nc1/clone_guard.py`
+ `tests/test_clone_guard.py` (16 tests reproducing the overnight
defect classes; worker redeploy still owed).

LAN priority order (next window):
- **P0** Neon #6: IPA-prefix attention-cursor diagnostic on existing
  captures (0.1–0.2 GPU-h), then on-manifold flow-feedback training
  screen (~2 GPU-h, matched control + retention guard).
- **P1** Factorised linguistic-completion × acoustic-ending heads
  (~1.5 GPU-h; taxonomy precondition met: 19.8% excess-silence).
  Causal terminal-silence gate (forensics mitigation.py) as
  serving comparator/baseline.
- **P2** Joint progress aux as Stop-Gradient Twin (~2 GPU-h),
  gated on words[] QA closure (C-3, incl. EN anomaly).
- Deferred/rejected: coupled boundary-into-acoustics, NeuTTS-style
  interleaved FSM (reject-for-now), recurrent in-loop state
  (reject-as-specified). Frozen-state monitors remain closed
  (S74-05/08); induced representations are the open direction.

===== FILE: reviews/20261228_eos/neon/RECONCILIATION.md (previous round) =====
# Neon reconciliation — EOS redesign candidates (2026-12-28)

Neon bundle: NEON_BUNDLE.md (5 files, marker confirmed). Answer:
NEON_ANSWER.md. Subagent A ranking (EOS_CANDIDATE_MECHANISMS.md):
D factorised > A joint aux > C monotonic > B recurrent > E NeuTTS events.
Neon ranking below. Disposition per candidate:

| Candidate | Neon | Coordinator disposition |
|---|---|---|
| **#6 IPA-prefix attention-cursor diagnostic + on-manifold flow-feedback training (NEW)** | PURSUE FIRST (0.1–0.2 GPU-h diag; ~2 GPU-h training) | **ADOPT as P0 LAN experiment.** Attention-cursor readout on existing captures is cheap and unprobed; on-manifold feedback directly targets the measured RT→GENflow/TF→free shift (0.446/0.639) that killed G2b. No words[] dependency, no inference module. |
| Factorised linguistic-completion × acoustic-ending heads | PURSUE SECOND (Stage-0 taxonomy first; internal heads only; reject external SSL verifier at serving) | **ADOPT as P1.** Precondition now measured (Track B): dominant pathology is complete+excess terminal silence (19.8% of 96) — boundary/tail errors are substantial, so the factorised test is triggered. Stage-0 taxonomy: reviews/20261228_forensics/. |
| Joint progress/on-track aux supervision (backbone-adapted) | CONDITIONAL after words[] QA; Stop-Gradient Twin form | **CONDITIONAL P2.** Blocked on C-3 (words[] QA closure incl. EN anomaly) on LAN. Twin form adopted (head-discarded vs head-trained free-run comparison is the discriminating control). |
| Boundary/event prediction coupled into acoustics | DEFER (gated on uncoupled success) | **DEFER.** Agreed; 80 ms frame collisions + second exposure-bias loop. |
| Monotonic soft alignment (3B) | DEFER (fallback if attention cursor weak/non-monotonic) | **FALLBACK.** CPU prototype exists (proto/monotonic_tracker.py, 10 tests) as diagnostic only. |
| NeuTTS-style interleaved events + hard FSM (3A) | REJECT-FOR-NOW | **REJECTED for now.** Symbolic-completion illusion + missing NeuTTS scaffolding (20 ms offsets, 3-branch CFG, timed prefill) make retrofit cost/ risk disproportionate. Ideas-only remains. |
| Recurrent temporal state in-loop | REJECT-AS-SPECIFIED | **REJECTED.** Unmotivated by FREEZE/RATE/TRUNC causal evidence; amplifies exposure bias instead of fixing shift. Revisit only for long/repetitive failures vs parameter-matched stateless control. |

Point of agreement with Neon §1: S74-05+S74-08 abandon *linear
final-layer/EOS-tap probes and TF-only-trained probes*, not readouts
as a class — the #6 diagnostic is precisely a readout on a different
signal (prefix attention mass), in-domain.

## LAN queue order (next window)

P0: attention-cursor diagnostic on existing captures (CPU/GPU-light)
→ on-manifold flow-feedback training screen (~2 GPU-h, matched
control, retention guard).
P1: factorised completion×acoustic-end heads (~1.5 GPU-h) informed
by taxonomy shares; terminal-silence mitigation baseline
(forensics mitigation.py) as serving-side comparator.
P2 (after C-3 words QA): stop-gradient twin aux screen (~2 GPU-h).
Deferred/rejected as above.

===== END OF INPUT =====
