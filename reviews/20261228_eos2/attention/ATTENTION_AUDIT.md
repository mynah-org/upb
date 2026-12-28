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
