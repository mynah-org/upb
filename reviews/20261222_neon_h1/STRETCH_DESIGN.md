# Pause/stretch anti-leakage TF probe — design (2026-12-22, read-only)

Status: DESIGN ONLY. No code changed, nothing run. TF v3 measured: after Tend trim + identical silence the head fires far more than after a 0.5*Tend trim + identical silence ([TF_V3_ANALYSIS.md](/Users/gabrielemastrapasqua/source/personal/upb/reviews/20261222_tfsmoke/TF_V3_ANALYSIS.md:40)), but "cannot distinguish closed-loop content tracking from an open-loop elapsed+length timer" ([TF_V3_ANALYSIS.md](/Users/gabrielemastrapasqua/source/personal/upb/reviews/20261222_tfsmoke/TF_V3_ANALYSIS.md:58)); the pause/stretch probe was explicitly owed ([TF_V3_ANALYSIS.md](/Users/gabrielemastrapasqua/source/personal/upb/reviews/20261222_tfsmoke/TF_V3_ANALYSIS.md:71), [TF_V1_ANALYSIS.md](/Users/gabrielemastrapasqua/source/personal/upb/reviews/20261222_tfsmoke/TF_V1_ANALYSIS.md:35)).

## 1. Mechanisms

- **(i) TIMER:** firing is a function of elapsed injected steps (or expected duration from full phoneme conditioning), invariant to injected content. Signature: fire at ORIGINAL Tend clock.
- **(ii) PROGRESS:** firing tracks consumed phonetic content reaching completion (last conditioned phoneme observed). Signature: stalls with no new phoneme; needs completion observed.
- **(iii) RESIDUAL:** firing tracks estimated remaining content/duration from stream so far. Signature: responds to how much remains, even if completion never observed in order.
- **(iv) SILENCE/ACOUSTIC-END:** firing triggered by trailing-silence/acoustic-end cues per se. Pure (iv) already fails v3 (identical silence after 0.5*Tend did not fire, [TF_V3_ANALYSIS.md](/Users/gabrielemastrapasqua/source/personal/upb/reviews/20261222_tfsmoke/TF_V3_ANALYSIS.md:19)); live form is (iv) gated by (i)/(ii)/(iii). Mid-content silence insertion separates it.

Causality: the model only sees injected frames up to the current step ([tf_eos.py](/Users/gabrielemastrapasqua/source/personal/upb/experiments/r9/next/tf_eos.py:303)), so a firing shift following a manipulation cannot be peeking at total fed length; length is the manipulated variable, read via two clocks (original vs manipulated Tend).

## 2. Hook point and transforms

All transforms are pre-encoded-latent edits in `vl_wrap` arming, where v3 already splices: `gt = encode_gt(row["audio"])` ([tf_eos.py](/Users/gabrielemastrapasqua/source/personal/upb/experiments/r9/next/tf_eos.py:371); Mimi `encode_to_latent`, normalized `(raw-emb_mean)/emb_std`, `ldim` asserted, [tf_eos.py](/Users/gabrielemastrapasqua/source/personal/upb/experiments/r9/next/tf_eos.py:332)); trim then `torch.cat([gt, silence_latents(silence_n)], 0)` ([tf_eos.py](/Users/gabrielemastrapasqua/source/personal/upb/experiments/r9/next/tf_eos.py:385)). `silence_latents(n)` = first n frames of once-per-run 3 s digital silence, normalized identically, refuses n above encoded length ([tf_eos.py](/Users/gabrielemastrapasqua/source/personal/upb/experiments/r9/next/tf_eos.py:341)). The hook injects `gt[k-1]` at step k>=1, no-ops step 0 and past-end ([tf_eos.py](/Users/gabrielemastrapasqua/source/personal/upb/experiments/r9/next/tf_eos.py:309)), so any spliced length feeds automatically.

Design: extract a PURE plan helper (no torch, mirroring `trim_length`/`clip_trim`, [tf_eos.py](/Users/gabrielemastrapasqua/source/personal/upb/experiments/r9/next/tf_eos.py:107)) returning segment descriptors; `vl_wrap` materializes via `torch.cat`. Torch imports only inside `main` ([tf_eos.py](/Users/gabrielemastrapasqua/source/personal/upb/experiments/r9/next/tf_eos.py:282)), keeping pure tests dev-runnable.

```python
def stretch_plan(kind, frames, tend_eff, end_min, end_max):
    ins = clip(trim_length(0.5, end_min, end_max), tend_eff)  # tf_eos.py:107-122
    # -> dict(ins, insert_len, manip_tend, segments=[("gt",a,b),("repeat_last",i,K),
    #        ("silence",K),("each2",a,b),("flip",a,b)])  or SystemExit/RuntimeError refusal
```

Materialization (gt rows [T,ldim], indexed at [tf_eos.py](/Users/gabrielemastrapasqua/source/personal/upb/experiments/r9/next/tf_eos.py:312)); prefix everywhere is `gt[:ins]`:

| kind | segments after `gt[:ins]` | manip_tend |
|---|---|---|
| freeze | `gt[ins-1:ins].repeat(K,1)`, `gt[ins:tend_eff]` | tend_eff+K |
| silence | `silence_latents(K)`, `gt[ins:tend_eff]` | tend_eff+K |
| stretch2 | `gt[ins:tend_eff].repeat_interleave(2,0)` | ins+2*(tend_eff-ins) |
| delete | `gt[ins+D:tend_eff]`, D=round(0.25*tend_eff) | tend_eff-D |
| flip (control) | `gt[ins:ins+K].flip(0)`, `gt[ins+K:tend_eff]` | tend_eff |

Tend mirrors v3: requested `trim_length(1.0,...)` ([tf_eos.py](/Users/gabrielemastrapasqua/source/personal/upb/experiments/r9/next/tf_eos.py:380)), effective `clip_trim(req, gt_len_full)` ([tf_eos.py](/Users/gabrielemastrapasqua/source/personal/upb/experiments/r9/next/tf_eos.py:113)); clipped items leave primary denominator (precedent [TF_V3_ANALYSIS.md](/Users/gabrielemastrapasqua/source/personal/upb/reviews/20261222_tfsmoke/TF_V3_ANALYSIS.md:10)). Manipulated cells append the same trailing `silence_latents(25)` as v3 ([tf_eos.py](/Users/gabrielemastrapasqua/source/personal/upb/experiments/r9/next/tf_eos.py:387)). Stage-1 position p=0.5*Tend makes pre-insert logits causally identical across paired cells (check in sec.6).

Failure modes (distribution shifts; claims need convergence across kinds, sec.5): freeze holds one Mimi frame (80 ms at FPS=12.5, [tf_eos.py](/Users/gabrielemastrapasqua/source/personal/upb/experiments/r9/next/tf_eos.py:60)) for K frames — off-manifold, may read as steady-state/silence-like; silence-insert uses digital zeros ([tf_eos.py](/Users/gabrielemastrapasqua/source/personal/upb/experiments/r9/next/tf_eos.py:345)), not natural pauses, and resumption may read as a new utterance (partly the (iv) test itself); stretch2 doubles phoneme durations against conditioning (confounds a conditioning-duration timer); delete/flip splice mid-phoneme (impossible coarticulation, calibrated by sec.6 boundary check). K=25 fits the ~37-frame silence cache ([tf_eos.py](/Users/gabrielemastrapasqua/source/personal/upb/experiments/r9/next/tf_eos.py:348)).

## 3. Flags, refusals, provenance

New own flags parsed beside `parse_tf_v3_flags` ([tf_eos.py](/Users/gabrielemastrapasqua/source/personal/upb/experiments/r9/next/tf_eos.py:166)); `=`-form refused by extending the loop at [tf_eos.py](/Users/gabrielemastrapasqua/source/personal/upb/experiments/r9/next/tf_eos.py:76); duplicates/missing via `_arg` ([tf_eos.py](/Users/gabrielemastrapasqua/source/personal/upb/experiments/r9/next/tf_eos.py:39)); canonical enumerated values only (frac "1.0"/"0.5" [tf_eos.py](/Users/gabrielemastrapasqua/source/personal/upb/experiments/r9/next/tf_eos.py:92), silence "0"/"25" [tf_eos.py](/Users/gabrielemastrapasqua/source/personal/upb/experiments/r9/next/tf_eos.py:98)):

- `--stretch-kind VALUE`: exactly `0|freeze|silence|stretch2|delete|flip`. Absent/"0" = no-op (v3 base).
- `--stretch-frames VALUE`: exactly `0` or `25`. Matrix (precedents [tf_eos.py](/Users/gabrielemastrapasqua/source/personal/upb/experiments/r9/next/tf_eos.py:87), [tf_eos.py](/Users/gabrielemastrapasqua/source/personal/upb/experiments/r9/next/tf_eos.py:102)): freeze/silence/flip REQUIRE 25; stretch2/delete REQUIRE 0 (magnitude derives from Tend, recorded per item).
- Refuse any combo with `--trim-frac`/`--trim-content-end`/`--silence-continue`: kind!=0 already implies Tend trim + trailing silence-25, and the `elif` chain ([tf_eos.py](/Users/gabrielemastrapasqua/source/personal/upb/experiments/r9/next/tf_eos.py:377)) would silently shadow it.
- Add both names to the evaluator-argv strip tuple ([tf_eos.py](/Users/gabrielemastrapasqua/source/personal/upb/experiments/r9/next/tf_eos.py:425)) or they leak to the pinned evaluator. Unchanged: EOS silenced ([tf_eos.py](/Users/gabrielemastrapasqua/source/personal/upb/experiments/r9/next/tf_eos.py:167)), exactly-once cfg/seed/lang ([tf_eos.py](/Users/gabrielemastrapasqua/source/personal/upb/experiments/r9/next/tf_eos.py:170)), values 2/11/true ([tf_eos.py](/Users/gabrielemastrapasqua/source/personal/upb/experiments/r9/next/tf_eos.py:178)).

Provenance: marker gains `stretch_kind`/`stretch_frames` beside `trim_frac`/`silence_continue` ([tf_eos.py](/Users/gabrielemastrapasqua/source/personal/upb/experiments/r9/next/tf_eos.py:270); hashes [tf_eos.py](/Users/gabrielemastrapasqua/source/personal/upb/experiments/r9/next/tf_eos.py:272) unchanged). Receipt gains same beside [tf_eos.py](/Users/gabrielemastrapasqua/source/personal/upb/experiments/r9/next/tf_eos.py:442) plus fail-closed counts mirroring [tf_eos.py](/Users/gabrielemastrapasqua/source/personal/upb/experiments/r9/next/tf_eos.py:455): nonzero-kind run manipulating zero judged items = FAILED; `n_stretch_clipped` counted. Arm/trace fields beside [tf_eos.py](/Users/gabrielemastrapasqua/source/personal/upb/experiments/r9/next/tf_eos.py:402)/[tf_eos.py](/Users/gabrielemastrapasqua/source/personal/upb/experiments/r9/next/tf_eos.py:506): `stretch_kind, ins, insert_len, manip_tend_frames, tend_eff_frames, stretch_applied` (unjudged items [tf_eos.py](/Users/gabrielemastrapasqua/source/personal/upb/experiments/r9/next/tf_eos.py:496) fed unmanipulated, `stretch_applied=false`).

## 4. Cells (minimal paired, cheapest first)

Per judged item, paired (v3 structure [TF_V1_ANALYSIS.md](/Users/gabrielemastrapasqua/source/personal/upb/reviews/20261222_tfsmoke/TF_V1_ANALYSIS.md:28)):

- **Stage 1 (core):** base (kind 0 = v3 Tend+silence-25), silence-25, freeze-25, delete-quarter. These three manipulations separate all four mechanisms (sec.5); freeze is the same-K/same-length non-silence insertion.
- **Stage 2 (only if stage 1 ambiguous):** stretch2-half (opposite-sign length change, no inserted silence, no single-frame repeat) and flip-25 (same frames, destroyed order); position controls p=0.25/0.75*Tend for silence-insert (timer predicts d_orig≈0 at every p, content predicts d_manip≈0 at every p).
- **K tied to power:** K=25 frames = 2 s, identical to the v3 dose ([tf_eos.py](/Users/gabrielemastrapasqua/source/personal/upb/experiments/r9/next/tf_eos.py:98)) that fires at Tend, so insertion silence is dose-matched to trailing silence; ±K shifts exceed the 12-frame window ([tf_eos.py](/Users/gabrielemastrapasqua/source/personal/upb/experiments/r9/next/tf_eos.py:63)). Delete separation D=0.25*Tend is <12 only when Tend<48 frames, hence continuous Δ primary (sec.5), D recorded per item; stretch2 span 0.5*Tend gives maximal separation.
- **Arms/panels:** stage 1 = D3A3000 only on pt+pv. PAR23/D3A3000 profiles were near-identical in v1 and v3 ([TF_V1_ANALYSIS.md](/Users/gabrielemastrapasqua/source/personal/upb/reviews/20261222_tfsmoke/TF_V1_ANALYSIS.md:14), [TF_V3_ANALYSIS.md](/Users/gabrielemastrapasqua/source/personal/upb/reviews/20261222_tfsmoke/TF_V3_ANALYSIS.md:34)), so a second arm buys nothing until a mechanism is found. Judged n after v3 exclusions: pt 28, pv 77/arm ([TF_V3_ANALYSIS.md](/Users/gabrielemastrapasqua/source/personal/upb/reviews/20261222_tfsmoke/TF_V3_ANALYSIS.md:19)). Cost precedent ~0.2-0.5 GPU-h/cell-set ([TF_V1_ANALYSIS.md](/Users/gabrielemastrapasqua/source/personal/upb/reviews/20261222_tfsmoke/TF_V1_ANALYSIS.md:34)).

## 5. Endpoints and predicted patterns

Pinned indexing: `exact[0]` boundary (no injection), GT frame i at step i+1, last GT-influenced logit index = manip_tend ([tf_eos.py](/Users/gabrielemastrapasqua/source/personal/upb/experiments/r9/next/tf_eos.py:129)). New pure helper `stretch_endpoint(logits, manip_tend, ins, insert_len, silence_len=25)`:

- `j_fire`: first index with logit>-1 (strict, [tf_eos.py](/Users/gabrielemastrapasqua/source/personal/upb/experiments/r9/next/tf_eos.py:149)); None = censored at manip_tend+silence_len, never firing (precedent [tf_eos.py](/Users/gabrielemastrapasqua/source/personal/upb/experiments/r9/next/tf_eos.py:137)).
- `d_orig = j_fire-(tend_eff+1)`, `d_manip = j_fire-(manip_tend+1)`, `d_ins_end = j_fire-(ins+insert_len+1)`; `fire_during_insert` over exact[ins+1 .. ins+insert_len].
- `logit_ins_k1/k3/k6/k12` = exact[ins+k]; manip-end `logit_manip_k3/k6/k12` by REUSING `silence_endpoint(exact, manip_tend, 25)` ([tf_eos.py](/Users/gabrielemastrapasqua/source/personal/upb/experiments/r9/next/tf_eos.py:125)) — its `trim_len` is just last-GT index ([tf_eos.py](/Users/gabrielemastrapasqua/source/personal/upb/experiments/r9/next/tf_eos.py:132)), so manip_tend plugs in exactly. Paired deltas vs base at matched clocks, mirroring v3 ([TF_V3_ANALYSIS.md](/Users/gabrielemastrapasqua/source/personal/upb/reviews/20261222_tfsmoke/TF_V3_ANALYSIS.md:24)).

| cell | (i) timer | (ii) progress | (iii) residual | (iv) silence-cue |
|---|---|---|---|---|
| base Tend+sil25 | d_orig≈0 | d_manip≈0 | d_manip≈0 | fires in sil window |
| freeze-25 @0.5T | d_orig≈0 | d_manip≈0, d_orig≈+25 | d_manip≈0 | d_manip≈0 (no cue yet) |
| silence-25 @0.5T | d_orig≈0, may fire mid-insert | d_manip≈0, no fire in insert | d_manip≈0, no fire in insert | FIRE DURING INSERT k≈3-12 |
| stretch2 2nd half | d_orig≈0 (mid-stretch, ~75% content) | d_manip≈0, d_orig≈+0.5T | d_manip≈0 | d_manip≈0 |
| delete-quarter | d_orig≈0 → d_manip≈+D (into trailing sil) | NO manip-window fire (completion never seen) | d_manip≈0, EARLY absolute | d_manip≈0 |
| flip-25 (stage2) | d_orig≈0 | degraded/no window fire | d_manip≈0 (remaining set intact) | d_manip≈0 |

Read-out (preregister): timer if median d_orig≈0 across freeze/silence/stretch2 while d_manip tracks manipulation; progress if freeze+silence+stretch2 agree d_manip≈0 AND delete shows no manip-window fire; residual if delete fires at d_manip≈0 despite unseen completion; (iv) only if silence-25 fires during insert and freeze-25 (matched K/length) does not. Non-convergent kinds = artifact, no claim. The 12-frame window ([tf_eos.py](/Users/gabrielemastrapasqua/source/personal/upb/experiments/r9/next/tf_eos.py:63)) is secondary for delete: timer predicts fire at silence-k=D, possibly >12 or >25, handled by `j_fire` censoring.

## 6. Controls and artifact checks

- **Insertion content (matched K and total length):** freeze vs silence vs flip — differences cannot be length/elapsed; freeze+stretch2 agreement cannot be a single-frame-repeat artifact.
- **Total-length confound:** manip_tend differs by design (Tend, Tend+K, Tend-D, ~1.5Tend); both clocks always reported so length is never hidden; freeze/silence/flip length-matched against each other.
- **Pre-insert identity:** exact[0..ins] identical across paired cells (hook causality [tf_eos.py](/Users/gabrielemastrapasqua/source/personal/upb/experiments/r9/next/tf_eos.py:303)); deviation = nondeterminism/arming bug, fail closed. `exact[0]` parity ([tf_eos.py](/Users/gabrielemastrapasqua/source/personal/upb/experiments/r9/next/tf_eos.py:129)) and logit slicing ([tf_eos.py](/Users/gabrielemastrapasqua/source/personal/upb/experiments/r9/next/tf_eos.py:483)) untouched.
- **Boundary spike:** splice discontinuity hits exact[ins+1] (first insert-influenced logit). Report logit_ins_k1 separately; k1-only transient decaying by k6 = splice response, not mechanism. Freeze k1 is the clean read (no content jump at ins+1).
- **Carried-over nets:** filename match ([tf_eos.py](/Users/gabrielemastrapasqua/source/personal/upb/experiments/r9/next/tf_eos.py:478)), hook/trace cross-check ([tf_eos.py](/Users/gabrielemastrapasqua/source/personal/upb/experiments/r9/next/tf_eos.py:488)), FPS assert ([tf_eos.py](/Users/gabrielemastrapasqua/source/personal/upb/experiments/r9/next/tf_eos.py:471)) unchanged. Audio-clock `classify` ([tf_eos.py](/Users/gabrielemastrapasqua/source/personal/upb/experiments/r9/next/tf_eos.py:495)) reported only for base; manipulated cells judged on Δ clocks (classifying vs original Tend would bake in the timer hypothesis). Partial windows = None never firing ([tf_eos.py](/Users/gabrielemastrapasqua/source/personal/upb/experiments/r9/next/tf_eos.py:147)); free-tail never silence-labelled ([tf_eos.py](/Users/gabrielemastrapasqua/source/personal/upb/experiments/r9/next/tf_eos.py:133)).

## 7. Pure-test plan (mirroring tests/test_tf_eos_v3.py)

Importlib load, no torch at import ([test_tf_eos_v3.py](/Users/gabrielemastrapasqua/source/personal/upb/tests/test_tf_eos_v3.py:14)); suggested new file `tests/test_tf_eos_stretch.py`:

- **Plan hand-values** (mirror [test_tf_eos_v3.py](/Users/gabrielemastrapasqua/source/personal/upb/tests/test_tf_eos_v3.py:75)): tend_eff=50 → ins=25; freeze/silence/flip manip=75; stretch2 manip=75; delete D=round(12.5)=12 (pin banker's rounding explicitly), manip=38.
- **Clip/refusal edges** (mirror [test_tf_eos_v3.py](/Users/gabrielemastrapasqua/source/personal/upb/tests/test_tf_eos_v3.py:84)): Tend beyond encoded GT clips per [tf_eos.py](/Users/gabrielemastrapasqua/source/personal/upb/experiments/r9/next/tf_eos.py:113); ins>=tend_eff, ins+D>tend_eff, ins+K>tend_eff (flip), tend_eff<=0 refuse.
- **Parse refusals** parametrized (mirror [test_tf_eos_v3.py](/Users/gabrielemastrapasqua/source/personal/upb/tests/test_tf_eos_v3.py:42)): `=`-forms, duplicates, missing values, loose spellings (`Freeze`, `freeze25`, `0.50`, `025`, `+25`, `1e0`, `2.5`), kind/frames mismatch matrix, frames with kind 0, stretch-kind combined with `--trim-frac`/`--trim-content-end`/`--silence-continue`. Defaults-off mirror [test_tf_eos_v3.py](/Users/gabrielemastrapasqua/source/personal/upb/tests/test_tf_eos_v3.py:26).
- **Endpoint indexing/bounds** (mirror [test_tf_eos_v3.py](/Users/gabrielemastrapasqua/source/personal/upb/tests/test_tf_eos_v3.py:91)): synthetic `exact[i]=i-20`; fire at ins+1 counts during-insert, at ins does not; manip_tend+12 vs +13 window boundary pinned.
- **Strict threshold** (mirror [test_tf_eos_v3.py](/Users/gabrielemastrapasqua/source/personal/upb/tests/test_tf_eos_v3.py:118)): exactly -1.0 never fires.
- **Censoring** (mirror [test_tf_eos_v3.py](/Users/gabrielemastrapasqua/source/personal/upb/tests/test_tf_eos_v3.py:127)): short run → j_fire None (not not-fired); k-labels absent beyond fed silence; Δs None when j_fire None.
- **Clock discrimination** (new): synthetic arrays firing exactly at original Tend vs manip Tend under freeze/stretch2/delete plans; assert d_orig/d_manip signs per sec.5 table — swapping clocks must fail a test.
- Silence-cache bound is worker-only (torch materialization in `vl_wrap`); covered by smoke, not pure tests.

Mutation targets: off-by-one at ins (first insert logit is exact[ins+1], [tf_eos.py](/Users/gabrielemastrapasqua/source/personal/upb/experiments/r9/next/tf_eos.py:129)); tend_eff passed instead of manip_tend to reused endpoint; censored counted as not-fired; non-canonical token accepted (silent non-preregistered cell, cf. [test_tf_eos_v3.py](/Users/gabrielemastrapasqua/source/personal/upb/tests/test_tf_eos_v3.py:4)).

Smoke before batch (one entry first, [TF_V1_ANALYSIS.md](/Users/gabrielemastrapasqua/source/personal/upb/reviews/20261222_tfsmoke/TF_V1_ANALYSIS.md:34)): single freeze-25 cell D3A3000/pt subset — receipt COMPLETE ([tf_eos.py](/Users/gabrielemastrapasqua/source/personal/upb/experiments/r9/next/tf_eos.py:529)), zero refusals ([tf_eos.py](/Users/gabrielemastrapasqua/source/personal/upb/experiments/r9/next/tf_eos.py:445)), n_stretched>0, arms==traces ([tf_eos.py](/Users/gabrielemastrapasqua/source/personal/upb/experiments/r9/next/tf_eos.py:451)), hook/trace match ([tf_eos.py](/Users/gabrielemastrapasqua/source/personal/upb/experiments/r9/next/tf_eos.py:488)), pre-insert logits identical to same-run base on >=3 items, manip-end window uncensored on unclipped items, boundary logits recorded. Then stage 1.

## 8. NOT verified / open questions for Neon/coordinator

- NOT verified: design only — no manipulation run, no firing pattern observed, repeat-latent shift unmeasured.
- (ii) vs (iii) separation rests on my operationalizations (completion-observed vs remaining-content estimate); if the head conflates them, delete/flip may not separate them. Neon: is a further cell needed (e.g. delete-then-restore-tail, or insertion of future content frames)?
- Step-count timer vs conditioning-duration timer both predict d_orig≈0 and are NOT separated here; that needs a conditioning-side manipulation (out of scope).
- Delete trailing silence: timer predicts fire at silence-k=D, D up to ~44 for long items, beyond fed 25 and near the 3 s cache bound ([tf_eos.py](/Users/gabrielemastrapasqua/source/personal/upb/experiments/r9/next/tf_eos.py:341)). Options: 6 s encoded silence, cap D, or survival-style paired analysis. Decide before stage 1.
- stretch2 manip_tend ~1.5*Tend may hit evaluator run caps (cf. [tf_eos.py](/Users/gabrielemastrapasqua/source/personal/upb/experiments/r9/next/tf_eos.py:528)); smoke must show uncensored windows or stretch2 shrinks span.
- Single K=25 dose, no dose-response (stage-2 option).
- Base cell: rerun under new code hash vs reuse v3 f1.0 traces as paired baseline (marker hashes [tf_eos.py](/Users/gabrielemastrapasqua/source/personal/upb/experiments/r9/next/tf_eos.py:272) make equivalence checkable; pre-insert identity is cleanest within one version). Coordinator call.
- Banker's rounding at .5 boundaries ([tf_eos.py](/Users/gabrielemastrapasqua/source/personal/upb/experiments/r9/next/tf_eos.py:110) precedent) — pin either way by hand-value tests.
