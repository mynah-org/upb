You are an independent reviewer (role: Neon, high effort) of a proposed change to a training objective. Be adversarial and concrete. Do not be agreeable: the author wants defects found before a GPU run.

CONTEXT. A phoneme-conditioned flow-matching TTS model (transformer backbone giving conditioning vectors z per audio frame to a flow head; a small phonetic feature encoder turns IPA segments into text embeddings). New segments of a new language (Kabyle) are acquired in 1,000-step continuations. A "twin margin" term reads rows holding a marked segment (q, ħ, zˤ) twice over the same real audio: true text, and twin text with the plain counterpart (k, h, z). The current term has gradient through both errors, and measurements show the plain twin is damaged (plain h decoded h in 0 of 31 tokens after acquisition; parent 17; real speech 22). The proposal (revision 6) is below: design document, the diff against the current trainer, and the new tests.

YOUR TASKS (answer each, numbered):
1. MATHEMATICS. Is each of the three terms (detached hinge, local twin anchor, edited-text retention) well defined and does it do what the document claims? Derive the gradient of L_pos and say precisely what it optimises. Is there a degenerate solution (e.g. the model lowers e(true) by making z ignore text; the anchor being satisfied trivially; scale normalisation by the teacher's norm misbehaving; the frame selection S depending on the student and creating a moving target or a way to shrink the loss by changing which frames are selected)?
2. Does removing ALL repulsive gradient risk that the marked segment never separates from its twin when the encoder gives them nearly identical inputs? Under what conditions does the flow loss alone separate them? Is there a safer bounded form you would test instead or beside it (state it mathematically)?
3. THE ANCHOR'S TARGET. In a first stage the teacher has never seen the new language; its language embedding for it is a fresh initialisation. Is pinning z_student(twin text) to z_teacher(twin text) on the selected frames in conflict with learning the new language on those same frames (the audio history is real audio of the marked segment)? What would you anchor instead?
4. RETENTION BY EDITED TEXT. The audio history under the edited text is the audio of the plain segment. Is anchoring z there a valid proxy for keeping the earlier capability in free-running generation? Name failure modes and a control that would expose them.
5. IMPLEMENTATION. Read the diff line by line: random-stream handling (snapshots / restores), no_grad placement, which parameters receive gradient from each term, the `keep_term` plumbing through the metrics dict, masks and padding, dtype / device, the refusal of --resume, anything that changes behaviour when the options are OFF. Report every defect with the line.
6. TESTS. Which claims of the document are NOT covered by the tests? Which test would pass even if the implementation were wrong?
7. PILOT. Are the three arms and their controls matched? Are the thresholds defensible? What single additional arm or measurement would most increase what the pilot can decide, within about 1 GPU-hour total?
8. VERDICT: GO / GO WITH CHANGES (list them, ordered) / NO-GO for a small GPU pilot.
Separate clearly: (E) what follows from the evidence given, (H) hypotheses, (S) speculation.

=== DESIGN DOCUMENT (docs/OBJECTIVE_R6.md) ===
# Trainer revision 6: a contrast that cannot be met by damaging the plain twin (proposal, 2026-12-12)

Status: **PROPOSED, implemented behind options that are off by default, unit-tested on CPU, NOT yet reviewed, NOT
yet run on a GPU.** Ledger finding: D12-16. Revision 5 and its evidence are unchanged: with the new options off the
code draws the same random numbers and returns the same values (test
`test_options_off_draw_and_return_exactly_what_revision5_did`); the pinned revision-5 source list stays the record
of every arm trained so far.

## 1. The defect (revision 3-5)
Rows that hold a marked segment m (q, ħ, zˤ …) are read twice over the same real audio x: with the true text and
with the twin text where m is replaced by its plain twin p (k, h, z …). With e(text) the flow-matching error on the
selected frames, the term is

    L_twin = mean_rows relu(margin − (e(twin) − e(true)))        gradient through BOTH errors.

The gradient through e(twin) says "the text with p must predict the audio of m WORSE". Nothing says what the text
with p should produce instead, so any change of p satisfies it, damage included, and p's parameters are shared with
every other occurrence of p. What was measured (cycle NC1 and the arms before it, `FINDINGS.md`):
- plain h decoded as h: parent 17 of 31, real speech 22; after an acquisition with the pair ħ:h **0 of 31** (seen
  arm), **0 of 31** (B-only), 4 of 31 (the held-out {zˤ, sˤ} arm of seed 1, which trains the pair ħ:h);
- plain k: decoded ɡ in 26 of 73 in the seen arm; judged q by the calibrated rule in 3 of 16 (A-only);
- the pair probe counts a damaged twin as a successful contrast (it measures separation): q "marked" 338 of 433
  with q judged in 0.35 of the tokens.
The term is one-sided in its data too: it never shows the model a real p.

## 2. What was tried before and is NOT repeated
| earlier form | result | why revision 6 is a different thing |
|---|---|---|
| symmetric margin: both directions listed (`q:k,k:q`), utterance-level hinge, gradient through both errors | q recall −0.33 [−0.47, −0.22] against the one-way margin: NEGATIVE for that form | it doubles the repulsive gradient (each text is pushed away from the other's audio). Revision 6 has NO repulsive gradient at all |
| function-space anchor of the REPLAY rows (parent languages) to the parent | INCONCLUSIVE (preservation deltas −0.02 … +0.03) | it anchored other languages' rows, never the twin text in the donor language. Revision 6 anchors the twin text itself, on the frames of the contrast |
| weight interpolation parent → acquired | negative, one path | not a training term |
| cross-voice invariance term | negative for that implementation | unrelated |

## 3. The proposal
Notation: θ student, θ₀ the frozen model the stage starts from (the parent in a first stage; the first-stage arm in
a second stage), z_θ(text) the conditioning vectors the backbone gives the flow head on the audio frames, S the
frames selected for a row (the share `--twin-frame-frac` of its valid frames where the student's z differs most
between true and twin text; all valid frames at 0), sg[·] stop-gradient.

**(a) Positive supervision of the acquired segment** — unchanged flow loss on every donor row, plus the hinge with
the twin detached (`--twin-detach`):

    L_pos = mean_rows relu(margin − (sg[e_θ(twin)] − e_θ(true)))

Its gradient is that of e_θ(true) on the rows whose gap is still under the margin: extra weight on the true text
exactly where the model does not yet separate the two texts, and it switches off per row once the gap is open. It
cannot be reduced by changing what the twin text produces (test `test_detached_twin_cannot_be_met_…`).

**(b) Explicit preservation of the plain twin** (`--twin-keep-weight`):

    L_keep = mean_{frames in S} ‖z_θ(twin) − z_θ₀(twin)‖² / mean_{frames in S} ‖z_θ₀(twin)‖²

same audio history, same voice, same random draws for student and teacher. The text with p keeps, in the contexts
where m is being learned, the function it had before the stage. It is exactly zero at step 0 (test), it needs no
audio of p, and it is the piece the old term lacked: the "negative" of the contrast is ANCHORED instead of repelled.

**(c) Local contrast** — (a) and (b) act on the same selected frames S of the same rows. Together they define the
contrast locally: over the audio of m, the text with m must predict it better (a) while the text with p must stay
what it was (b); the gap e(twin) − e(true) then opens through e(true) only. Limit: S is chosen from the student's
own separation (no forced alignment exists for these rows); early in training that selection is noisy.

**(d) Preservation of capabilities acquired in an earlier stage** (`--retain-pairs p:m,… --retain-weight`): rows of
the current stage that hold the plain p of an EARLIER acquired m′ are read with p replaced by m′ (same segment
count). Student and stage-start model both read the edited text over the same history:

    L_ret = mean_{frames in S′} ‖z_θ(edit) − z_θ₀(edit)‖² / mean_{frames in S′} ‖z_θ₀(edit)‖²

with S′ the frames where the TEACHER separates the edited text from the true one most (it holds the capability, so
its selection is meaningful and does not move with the student). This is rehearsal of the function without any
audio of the earlier capability. Limits: the audio history under the edit is that of p, not of m′; it resists
drift, it is not positive supervision.

Total: L = L_flow + w_eos·L_eos + w_twin·L_pos + w_keep·L_keep + w_ret·L_ret (+ the existing optional terms).

What revision 6 deliberately does NOT have: a gradient that raises any text's error on any audio. If the marked
segment then fails to separate, that is a measured cost and is reported (section 5): the earlier "marking" may have
been produced partly by the damage itself.

## 4. Implementation
`upbn/objective3.py`: `contrast_terms3(..., detach_twin=False, keep=None)`, `local_anchor`, `retain_terms`;
`upbn/acquire3.py`: `--twin-detach`, `--twin-keep-weight`, `--retain-pairs`, `--retain-weight`,
`--retain-frame-frac`; the teacher is the existing frozen copy of the stage parent (same construction as the
replay anchor: the donor language added with the same initialisation). Revision-6 terms refuse `--resume` (their
options are not in the resume contract yet; runs of the pilot are single pieces of about 15 minutes). Tests:
`tests/test_objective6.py` (8 cases) and the unchanged `tests/test_objective3.py`.
Cost per step: one frozen forward of the contrast batch for (b), two frozen and one student forward of a second
small batch for (d); one more copy of the model in memory.

## 5. Matched pilot (small; to run only after the independent review and a stage gate for revision 6)
All arms: hybrid anchor W2-HYBRID, seed 20261209, 1,000 steps, the recipe of cycle NC1. Controls already exist.
| arm | recipe | control (exists) | question |
|---|---|---|---|
| `B6` | B-only + `--twin-detach --twin-keep-weight 1 --twin-frame-frac 0.25` | B-only (revision 5), parent | is plain h kept while q is still acquired? |
| `B6d` | B-only + `--twin-detach` only | B-only, `B6` | is the anchor needed, or is removing the repulsive gradient enough? |
| `AB6` | A→B (from A-only) + the three options + `--retain-pairs z:zˤ,s:sˤ,t:tˤ,ð:ðˤ,r:rˤ --retain-weight 1` | A→B (89), C_A, A-only (110) | does the edited-text anchor retain A through the second stage? |
Readouts: ħ sub-panel (plain h decoded h of 31; q judged by the calibrated one-against-the-rest rule of 110; plain
k judged q of 16), zˤ panel (joint zˤ, plain z decoded z), frames at the cap. About 1.0 GPU-hour.
Rules, fixed before any run:
1. **Plain twin preserved**: plain h decoded h ≥ 12 of 31 in `B6` (parent 17, real 22, revision 5: 0). Below 6:
   NOT preserved. Between: PARTIAL.
2. **Acquisition not lost**: q judged q in `B6` ≥ 0.32 (B-only 0.42 minus 0.10; real 0.97). Below 0.15 (the parent
   is 0.02): the positive-only contrast does not acquire q — recorded as the cost of removing the repulsion.
3. **Twin false alarm**: plain k judged q ≤ 1 of 16 in `B6`.
4. `B6d` against `B6` on the three counts says whether the anchor adds anything.
5. **Retention** (`AB6`): rule 4 of cycle NC1 as it stands (joint zˤ ≥ 100 RETAINED; within 18 of B-only's 5
   FORGOTTEN; PARTIAL otherwise), against A→B's 89.
Capability B (ħ) stays UNSUPPORTED by its evaluator and decides nothing here.
Predictions: (i) `B6` preserves plain h (rule 1 met); (ii) q in `B6` is lower than in B-only but above 0.15;
(iii) `B6d` already preserves most of h — the damage came from the repulsive gradient; (iv) `AB6` is RETAINED.
A larger campaign (seeds, the A side, the joint recipe) only if rules 1 and 2 are both met.

=== DIFF AGAINST THE CURRENT TRAINER (git diff main..r6-objective -- upbn) ===
diff --git a/upbn/acquire3.py b/upbn/acquire3.py
index dcaab0a..b3fd4dc 100644
--- a/upbn/acquire3.py
+++ b/upbn/acquire3.py
@@ -98,6 +98,15 @@ def parse(argv=None) -> argparse.Namespace:
     p.add_argument("--twin-weight", type=float, default=0.0)
     p.add_argument("--twin-margin", type=float, default=0.05)
     p.add_argument("--twin-frame-frac", type=float, default=0.0, help="0 = every frame; else the top share per row")
+    p.add_argument("--twin-detach", action="store_true",
+                   help="revision 6: the twin text's error is a constant of the hinge (it cannot be met by degrading the plain twin)")
+    p.add_argument("--twin-keep-weight", type=float, default=0.0,
+                   help="revision 6: weight of the local anchor of the twin text's conditioning vectors to the stage-start model")
+    p.add_argument("--retain-pairs", default="",
+                   help="revision 6: PLAIN:ACQUIRED pairs of capabilities acquired before this stage (z:zˤ,...); rows holding the plain "
+                        "segment are read with it replaced and anchored to the stage-start model")
+    p.add_argument("--retain-weight", type=float, default=0.0)
+    p.add_argument("--retain-frame-frac", type=float, default=0.25)
     p.add_argument("--anchor-z-weight", type=float, default=0.0)
     p.add_argument("--anchor-eos-weight", type=float, default=0.0)
     p.add_argument("--history-noise", type=float, default=0.0, help="std of noise on the teacher-forced history (normalised latents)")
@@ -350,6 +359,15 @@ def main(argv=None) -> int:
     use_anchor = a.anchor_z_weight > 0 or a.anchor_eos_weight > 0
     if use_anchor and int(round(a.batch_size * a.donor_share)) >= a.batch_size:
         raise SystemExit("the anchor acts on replay rows: --donor-share leaves none in the batch")
+    if a.twin_keep_weight < 0 or a.retain_weight < 0:
+        raise SystemExit("--twin-keep-weight and --retain-weight must be >= 0")
+    if (a.retain_weight > 0) != bool(a.retain_pairs.strip()):
+        raise SystemExit("--retain-weight and --retain-pairs go together")
+    if (a.twin_detach or a.twin_keep_weight > 0) and not (a.twin_weight > 0 and a.donor_share > 0):
+        raise SystemExit("--twin-detach / --twin-keep-weight act in the margin pass: it is off (--twin-weight, --donor-share)")
+    if a.resume and (a.twin_detach or a.twin_keep_weight > 0 or a.retain_weight > 0):
+        raise SystemExit("revision-6 terms cannot be resumed: their options are not part of the resume contract (run them in one piece)")
+    use_teacher = use_anchor or a.twin_keep_weight > 0 or a.retain_weight > 0
     last_step = min(a.steps, a.stop_at) if a.stop_at else a.steps
     save_steps = {int(x) for x in a.save_every.split(",") if x.strip()} | {last_step}
     random.seed(a.seed); torch.manual_seed(a.seed)
@@ -463,7 +481,7 @@ def main(argv=None) -> int:
             raise SystemExit("atomic vocabulary: " + "; ".join(bad))
 
     teacher = None
-    if use_anchor:
+    if use_teacher:
         pck = ck if not a.resume else torch.load(a.parent, map_location="cpu", weights_only=False)
         t_model_state, t_cpe_state = weights_of(pck, a.parent_weights)
         t_model = copy.deepcopy(model)
@@ -510,6 +528,17 @@ def main(argv=None) -> int:
             it["twin_pack"] = pack_of(text, it.get("language"))
             assert it["twin_pack"]["features"].shape[0] == it["pack"]["features"].shape[0], "twin changed the segment count"
             contrast_rows.append(i)
+    retain_rows = []
+    if a.retain_weight > 0:
+        retain_pairs = dict(x.split(":") for x in a.retain_pairs.split(",") if x.strip())
+        for i, it in enumerate(donor):
+            text, n = twin_text(it["ipa"], retain_pairs, seg_cfg)
+            if n:
+                it["retain_pack"] = pack_of(text, it.get("language"))
+                assert it["retain_pack"]["features"].shape[0] == it["pack"]["features"].shape[0], "the retention edit changed the segment count"
+                retain_rows.append(i)
+        if len(retain_rows) < a.contrast_batch:
+            raise RuntimeError("not enough donor rows carry the plain counterpart of a retained segment")
     use_contrast = a.twin_weight > 0 and a.donor_share > 0
     if use_contrast and len(contrast_rows) < a.contrast_batch:
         raise RuntimeError("not enough donor rows carry a target phone")
@@ -675,16 +704,29 @@ def main(argv=None) -> int:
         loss, m = O.native_loss3(model, enc, T.collate(rows, device), assemble=T.assemble, text_dropout=a.text_dropout,
                                  voice_dropout=a.voice_dropout, fbm=a.flow_batch_multiplier, eos_weight=a.eos_weight,
                                  history_noise=a.history_noise, voice_dropout_rows=vd_rows,
-                                 anchor=({**teacher, "rows": anchor_rows} if teacher is not None else None))
+                                 anchor=({**teacher, "rows": anchor_rows} if use_anchor else None))
         rec = dict(m)
         if use_contrast:
             crow = [donor[i] for i in draw("contrast", contrast_rows, a.contrast_batch)]
             cb = T.collate(crow, device)
             twin_pack = T.collate([{**it, "pack": it["twin_pack"]} for it in crow], device)["pack"]
             twin, cs = O.contrast_terms3(model, enc, cb, twin_pack, assemble=T.assemble, margin=a.twin_margin,
-                                         voice_dropout=contrast_vd, frame_frac=a.twin_frame_frac, history_noise=a.history_noise)
+                                         voice_dropout=contrast_vd, frame_frac=a.twin_frame_frac, history_noise=a.history_noise,
+                                         **({"detach_twin": a.twin_detach, "keep": teacher if a.twin_keep_weight > 0 else None}
+                                            if (a.twin_detach or a.twin_keep_weight > 0) else {}))
             loss = loss + a.twin_weight * twin
+            keep_term = cs.pop("keep_term", None)
+            if keep_term is not None:
+                loss = loss + a.twin_keep_weight * keep_term
             rec.update(cs)
+        if a.retain_weight > 0:
+            rrow = [donor[i] for i in draw("retain", retain_rows, a.contrast_batch)]
+            rb = T.collate(rrow, device)
+            edit_pack = T.collate([{**it, "pack": it["retain_pack"]} for it in rrow], device)["pack"]
+            ret, rs = O.retain_terms(model, enc, rb, edit_pack, teacher, assemble=T.assemble, voice_dropout=contrast_vd,
+                                     frame_frac=a.retain_frame_frac, history_noise=a.history_noise)
+            loss = loss + a.retain_weight * ret
+            rec.update(rs)
         if not torch.isfinite(loss):
             raise RuntimeError(f"non-finite loss at step {step}")
         loss.backward()
diff --git a/upbn/objective3.py b/upbn/objective3.py
index 4445091..2bd386b 100644
--- a/upbn/objective3.py
+++ b/upbn/objective3.py
@@ -194,10 +194,31 @@ def frame_selection(z_true: torch.Tensor, z_twin: torch.Tensor, mask: torch.Tens
     return keep & mask
 
 
+def local_anchor(z: torch.Tensor, tz: torch.Tensor, sel: torch.Tensor) -> torch.Tensor:
+    """Mean squared distance between the student's and a frozen teacher's conditioning vectors on the selected
+    frames, per dimension, relative to the teacher's mean square there (scale-free, as `anchor_terms`)."""
+    m = sel.unsqueeze(-1).float()
+    n = m.sum().clamp_min(1)
+    scale = (tz.float().square().mean(-1, keepdim=True) * m).sum() / n
+    return ((z.float() - tz.float()).square().mean(-1, keepdim=True) * m).sum() / n / scale.clamp_min(1e-8)
+
+
 def contrast_terms3(model, enc, batch: dict, twin_pack: dict, *, assemble, margin: float, voice_dropout: float = 0.0,
-                    frame_frac: float = 0.0, history_noise: float = 0.0) -> tuple[torch.Tensor, dict]:
+                    frame_frac: float = 0.0, history_noise: float = 0.0, detach_twin: bool = False,
+                    keep: dict | None = None) -> tuple[torch.Tensor, dict]:
     """Hinge on (twin error - true error) per row, flow_diag only, everything random shared between the two texts.
 
+    Revision 6 (audit ledger D12-16; both off by default, and then no extra random number is drawn and the pass is
+    bit-identical to revision 5):
+    `detach_twin`  the twin text's error enters the hinge as a constant. Before, the hinge could be met by RAISING
+                   the error of the plain twin's text on the marked segment's audio — by any change to the plain
+                   segment, damage included. Detached, the only way to meet it is to lower the true text's error.
+    `keep`         {"model": frozen, "enc": frozen}: the stage-start model. The student's conditioning vectors under
+                   the TWIN text are pulled to the teacher's under the same twin text, same inputs and same random
+                   draws, on the frames the hinge uses: the plain twin keeps the function it had before the stage,
+                   in the very contexts where the marked segment is learned. Returned in the metrics as a tensor
+                   under "keep_term" (the caller weights it); "twin_keep" is its value.
+
     `history_noise` (revision 4, audit ledger NA-I03): the teacher-forced audio history of the contrast pass gets
     the same kind of noise as the main pass (inputs only, targets clean, training mode only), ONE draw shared by the
     true and the twin text, so that a donor arm trained with history noise does not see a clean history in the
@@ -247,17 +268,90 @@ def contrast_terms3(model, enc, batch: dict, twin_pack: dict, *, assemble, margi
     head = rng_snapshot(dev)
     e_true = flow_diag_frames(model, z_true[sel].float(), target, noise, t)
     rng_restore(head)
-    e_twin = flow_diag_frames(model, z_twin[sel].float(), target, noise, t)
+    if detach_twin:
+        with torch.no_grad():
+            e_twin = flow_diag_frames(model, z_twin[sel].float(), target, noise, t)
+    else:
+        e_twin = flow_diag_frames(model, z_twin[sel].float(), target, noise, t)
+    keep_term = None
+    if keep is not None:
+        after = rng_snapshot(dev)
+        with torch.no_grad():
+            rng_restore(state)                                 # the frozen encoder takes the twin text's dropout draws
+            t_emb = keep["enc"](twin_pack)
+            rng_restore(body)
+            tx, tprefix = assemble(keep["model"].flow_lm, c_history, t_emb, lens, batch["voice"], batch["voice_frames"], keep_text, keep_voice)
+            tz = _backbone_z(keep["model"].flow_lm, tx, tprefix, Ta)
+        rng_restore(after)
+        keep_term = local_anchor(z_twin, tz, sel)
     scale = float(getattr(model.flow, "p_equal", 1.0))
     rows = torch.arange(B, device=dev)[:, None].expand_as(sel)[sel]
     count = sel.sum(1).clamp_min(1)
     gap = scale * torch.zeros(B, device=dev, dtype=e_true.dtype).index_add_(0, rows, e_twin - e_true) / count
     twin = F.relu(margin - gap).mean()
-    return twin, {"twin_gap": float(gap.mean().detach()), "twin_gap_diag": float(gap.mean().detach()) / scale,
-                  "twin_scale": scale, "twin": float(twin.detach()),
-                  "twin_active": float((gap.detach() < margin).float().mean()),
-                  "twin_frames": float(sel.sum()) / max(float(mask.sum()), 1.0),
-                  "twin_dropped_voice": int((~keep_voice).sum()), "twin_history_rms": c_rms}
+    out = {"twin_gap": float(gap.mean().detach()), "twin_gap_diag": float(gap.mean().detach()) / scale,
+           "twin_scale": scale, "twin": float(twin.detach()),
+           "twin_active": float((gap.detach() < margin).float().mean()),
+           "twin_frames": float(sel.sum()) / max(float(mask.sum()), 1.0),
+           "twin_dropped_voice": int((~keep_voice).sum()), "twin_history_rms": c_rms}
+    if detach_twin or keep is not None:                        # revision-6 telemetry only when a revision-6 option is on
+        scale_rows = torch.zeros(B, device=dev, dtype=e_true.dtype)
+        out["twin_err_true"] = float((scale * scale_rows.index_add(0, rows, e_true.detach()) / count).mean())
+        out["twin_err_twin"] = float((scale * scale_rows.index_add(0, rows, e_twin.detach()) / count).mean())
+    if keep_term is not None:
+        out["twin_keep"] = float(keep_term.detach())
+        out["keep_term"] = keep_term
+    return twin, out
+
+
+def retain_terms(model, enc, batch: dict, edit_pack: dict, teacher: dict, *, assemble, voice_dropout: float = 0.0,
+                 frame_frac: float = 0.0, history_noise: float = 0.0) -> tuple[torch.Tensor, dict]:
+    """Retention of a capability acquired BEFORE this stage, without its audio (revision 6).
+
+    The rows are rows of the current stage whose text holds the PLAIN counterpart of an earlier acquired segment;
+    `edit_pack` is the same text with that plain segment replaced by the acquired one (same segment count). The
+    stage-start model (`teacher`, frozen, it holds the capability) and the student both read the EDITED text over
+    the same audio history with the same random draws; the student's conditioning vectors are pulled to the
+    teacher's on the frames where the TEACHER separates the edited text from the true one most (`frame_frac` of the
+    valid frames per row; <= 0: all valid frames). What is kept is the function "this text makes these vectors",
+    which is what generation uses; no audio of the earlier capability is needed.
+    Limits: the audio history is that of the plain segment, not of the acquired one; and nothing here is positive
+    supervision of the earlier capability, it only resists drift away from the stage-start function."""
+    fl = model.flow_lm
+    normalized = (batch["latents"] - fl.emb_mean) / fl.emb_std
+    B, Ta, _ = normalized.shape
+    dev = normalized.device
+    keep_text = torch.ones(B, dtype=torch.bool)
+    keep_voice = torch.rand(B) >= voice_dropout if voice_dropout > 0 else torch.ones(B, dtype=torch.bool)
+    history = normalized
+    if history_noise > 0 and model.training:
+        history = normalized + history_noise * torch.randn_like(normalized) * batch["mask"].unsqueeze(-1)
+    lens = batch["pack"]["lengths"]
+    if not torch.equal(lens, edit_pack["lengths"]):
+        raise ValueError("true and edited texts must have the same segment counts")
+    state = rng_snapshot(dev)
+    s_emb = enc(edit_pack)
+    body = rng_snapshot(dev)
+    x, prefix = assemble(fl, history, s_emb, lens, batch["voice"], batch["voice_frames"], keep_text, keep_voice)
+    z = _backbone_z(fl, x, prefix, Ta)
+    after = rng_snapshot(dev)
+    tfl = teacher["model"].flow_lm
+
+    def t_run(pack):
+        rng_restore(state)
+        emb = teacher["enc"](pack)
+        rng_restore(body)
+        tx, tprefix = assemble(tfl, history, emb, lens, batch["voice"], batch["voice_frames"], keep_text, keep_voice)
+        return _backbone_z(tfl, tx, tprefix, Ta)
+
+    with torch.no_grad():
+        tz_edit, tz_true = t_run(edit_pack), t_run(batch["pack"])
+    rng_restore(after)
+    sel = frame_selection(tz_edit, tz_true, batch["mask"], frame_frac)
+    term = local_anchor(z, tz_edit, sel)
+    moved = (tz_edit.float() - tz_true.float()).norm(dim=-1)[sel].mean() / tz_true.float().norm(dim=-1)[sel].mean().clamp_min(1e-8)
+    return term, {"retain": float(term.detach()), "retain_frames": float(sel.sum()) / max(float(batch["mask"].sum()), 1.0),
+                  "retain_teacher_separation": float(moved)}
 
 
 def group_of(name: str) -> str:

=== UNCHANGED CONTEXT: the full contrast function and helpers after the change (upbn/objective3.py, excerpt) ===
    is_eos = ~mask
    is_eos[:, 0] = False
    logits = fl.out_eos(z).squeeze(-1)
    loss = ((is_eos * F.softplus(-logits) + (~is_eos) * F.softplus(logits)) * shifted).sum() / shifted.sum().clamp_min(1)
    return loss, logits


def native_loss3(model, enc, batch, *, assemble, text_dropout=0.0, voice_dropout=0.0, fbm=1, eos_weight=0.1,
                 force_null=False, history_noise=0.0, anchor=None, voice_dropout_rows=None):
    """The revision-2 objective with a fixed loss weight expected on the model, its terms reported separately,
    optional noise on the teacher-forced audio history (inputs only, targets clean) and an optional function-space
    anchor: anchor = {"model": frozen, "enc": frozen, "rows": bool (B,), "z_weight": w, "eos_weight": w}.
    `voice_dropout_rows` (B,) gives each row its own voice-dropout probability (donor rows against replay rows); it
    consumes the same random draw as the scalar whenever the scalar would draw, and one draw when only the per-row
    probabilities are non-zero."""
    from functools import partial

    fl = model.flow_lm
    normalized = (batch["latents"] - fl.emb_mean) / fl.emb_std
    B, T, _ = normalized.shape
    enc_rng = rng_snapshot(normalized.device)
    text_emb = enc(batch["pack"])
    if force_null:
        keep_text = keep_voice = torch.zeros(B, dtype=torch.bool)
    else:
        keep_text = torch.rand(B) >= text_dropout if text_dropout > 0 else torch.ones(B, dtype=torch.bool)
        if voice_dropout_rows is not None and (voice_dropout > 0 or bool((voice_dropout_rows > 0).any())):
            keep_voice = torch.rand(B) >= voice_dropout_rows.to(torch.float32).cpu()
        else:
            keep_voice = torch.rand(B) >= voice_dropout if voice_dropout > 0 else torch.ones(B, dtype=torch.bool)
    history = normalized
    if history_noise > 0 and model.training:
        history = normalized + history_noise * torch.randn_like(normalized) * batch["mask"].unsqueeze(-1)
    lens, voice, vframes = batch["pack"]["lengths"], batch["voice"], batch["voice_frames"]
    body_rng = rng_snapshot(normalized.device)                 # for the anchor teacher: same draws in the backbone too
    x, prefix = assemble(fl, history, text_emb, lens, voice, vframes, keep_text, keep_voice)
def anchor_terms(z, tz, eos_logits, t_logits, mask, rows):
    """Mean squared distance to the frozen parent on the valid audio frames of the selected rows: conditioning
    vector (per dimension, relative to the parent's mean square so the weight is scale-free) and EOS logit
    (every slot that carries an EOS target, i.e. the valid frames and the terminal slot)."""
    m = (mask & rows[:, None]).unsqueeze(-1).float()
    n = m.sum().clamp_min(1)
    scale = (tz.float().square().mean(-1, keepdim=True) * m).sum() / n
    a_z = ((z.float() - tz.float()).square().mean(-1, keepdim=True) * m).sum() / n / scale.clamp_min(1e-8)
    shifted = torch.cat([mask[:, :1], mask[:, :-1]], dim=1)
    e = (shifted & rows[:, None]).float()
    a_eos = ((eos_logits.float() - t_logits.float()).square() * e).sum() / e.sum().clamp_min(1)
    return a_z, a_eos


def flow_diag_frames(model, z_sel: torch.Tensor, target: torch.Tensor, noise: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """Instantaneous flow-matching error per frame (mean over latent dimensions), at given noise and time."""
    x_t = t * target + (1 - t) * noise
    pred = model.flow_lm.flow_net(z_sel, t, t, x_t)
    return (pred - (target - noise)).square().mean(-1)


def frame_selection(z_true: torch.Tensor, z_twin: torch.Tensor, mask: torch.Tensor, frac: float) -> torch.Tensor:
    """Bool (B, T): the valid frames kept for the margin. frac <= 0 keeps all valid frames; otherwise, per row, the
    ceil(frac * valid) frames where the two texts move the conditioning vector most."""
    if frac <= 0:
        return mask.clone()
    d = (z_true.detach().float() - z_twin.detach().float()).norm(dim=-1).masked_fill(~mask, -1.0)
    keep = torch.zeros_like(mask)
    for b in range(mask.shape[0]):
        n = int(mask[b].sum())
        if n:
            keep[b, d[b].topk(min(n, max(1, math.ceil(frac * n)))).indices] = True
    return keep & mask


def local_anchor(z: torch.Tensor, tz: torch.Tensor, sel: torch.Tensor) -> torch.Tensor:
    """Mean squared distance between the student's and a frozen teacher's conditioning vectors on the selected
    frames, per dimension, relative to the teacher's mean square there (scale-free, as `anchor_terms`)."""
    m = sel.unsqueeze(-1).float()
    n = m.sum().clamp_min(1)
    scale = (tz.float().square().mean(-1, keepdim=True) * m).sum() / n
    return ((z.float() - tz.float()).square().mean(-1, keepdim=True) * m).sum() / n / scale.clamp_min(1e-8)


def contrast_terms3(model, enc, batch: dict, twin_pack: dict, *, assemble, margin: float, voice_dropout: float = 0.0,
                    frame_frac: float = 0.0, history_noise: float = 0.0, detach_twin: bool = False,
                    keep: dict | None = None) -> tuple[torch.Tensor, dict]:
    """Hinge on (twin error - true error) per row, flow_diag only, everything random shared between the two texts.

    Revision 6 (audit ledger D12-16; both off by default, and then no extra random number is drawn and the pass is
    bit-identical to revision 5):
    `detach_twin`  the twin text's error enters the hinge as a constant. Before, the hinge could be met by RAISING
                   the error of the plain twin's text on the marked segment's audio — by any change to the plain
                   segment, damage included. Detached, the only way to meet it is to lower the true text's error.
    `keep`         {"model": frozen, "enc": frozen}: the stage-start model. The student's conditioning vectors under
                   the TWIN text are pulled to the teacher's under the same twin text, same inputs and same random
                   draws, on the frames the hinge uses: the plain twin keeps the function it had before the stage,
                   in the very contexts where the marked segment is learned. Returned in the metrics as a tensor
                   under "keep_term" (the caller weights it); "twin_keep" is its value.

    `history_noise` (revision 4, audit ledger NA-I03): the teacher-forced audio history of the contrast pass gets
    the same kind of noise as the main pass (inputs only, targets clean, training mode only), ONE draw shared by the
    true and the twin text, so that a donor arm trained with history noise does not see a clean history in the
    margin and a noised one in the main loss. With 0 no random number is drawn: the pass is bit-identical to
    revision 3. `twin_history_rms` reports the measured noise level on the valid frames.

    Units. The errors are multiplied by the flow objective's own weight of the flow_diag term (`model.flow.p_equal`,
    0.75 in the base recipe), so margin and weight mean what they mean in the main loss at the fixed loss weight
    (flow = p_equal * flow_diag on the steps without self-distillation). The revision-2 margin was computed on
    that weighted loss (times exp of the drifting log-variance, about 0.80-0.81 in all); the first revision-3
    version used the bare per-dimension error, i.e. a margin about 1.25 times looser in flow_diag units and a
    gradient 1.24-1.33 times larger than revision 2 at the same options (implementation audit 2026-12-10, D-10).
    `twin_gap_diag` reports the gap in bare flow_diag units."""
    fl = model.flow_lm
    normalized = (batch["latents"] - fl.emb_mean) / fl.emb_std
    B, Ta, _ = normalized.shape
    dev = normalized.device
    keep_text = torch.ones(B, dtype=torch.bool)
    keep_voice = torch.rand(B) >= voice_dropout if voice_dropout > 0 else torch.ones(B, dtype=torch.bool)
    c_history, c_rms = normalized, 0.0
    if history_noise > 0 and model.training:
        c_delta = history_noise * torch.randn_like(normalized) * batch["mask"].unsqueeze(-1)   # one draw for both texts
        c_history = normalized + c_delta
        # measured on what the backbone will really get (history minus clean history), valid frames only
        c_rms = float((c_history - normalized)[batch["mask"]].float().square().mean().sqrt()) if bool(batch["mask"].any()) else 0.0
    state = rng_snapshot(dev)
    true_emb = enc(batch["pack"])
    rng_restore(state)
    twin_emb = enc(twin_pack)
    lens = batch["pack"]["lengths"]
    if not torch.equal(lens, twin_pack["lengths"]):
        raise ValueError("true and twin texts must have the same segment counts")

    def run(emb):
        x, prefix = assemble(fl, c_history, emb, lens, batch["voice"], batch["voice_frames"], keep_text, keep_voice)
        return _backbone_z(fl, x, prefix, Ta)

    body = rng_snapshot(dev)
    z_true = run(true_emb)
    rng_restore(body)                                          # same draws in the backbone for the twin, if it has any
    z_twin = run(twin_emb)
    mask = batch["mask"]
    sel = frame_selection(z_true, z_twin, mask, frame_frac)
    target = normalized[sel].float()
    noise = torch.randn_like(target)
    t = model.flow.sample_t(target)
    head = rng_snapshot(dev)
    e_true = flow_diag_frames(model, z_true[sel].float(), target, noise, t)
    rng_restore(head)
    if detach_twin:
        with torch.no_grad():
            e_twin = flow_diag_frames(model, z_twin[sel].float(), target, noise, t)
    else:
        e_twin = flow_diag_frames(model, z_twin[sel].float(), target, noise, t)
    keep_term = None
    if keep is not None:
        after = rng_snapshot(dev)
        with torch.no_grad():
            rng_restore(state)                                 # the frozen encoder takes the twin text's dropout draws
            t_emb = keep["enc"](twin_pack)
            rng_restore(body)
            tx, tprefix = assemble(keep["model"].flow_lm, c_history, t_emb, lens, batch["voice"], batch["voice_frames"], keep_text, keep_voice)
            tz = _backbone_z(keep["model"].flow_lm, tx, tprefix, Ta)
        rng_restore(after)
        keep_term = local_anchor(z_twin, tz, sel)
    scale = float(getattr(model.flow, "p_equal", 1.0))
    rows = torch.arange(B, device=dev)[:, None].expand_as(sel)[sel]
    count = sel.sum(1).clamp_min(1)
    gap = scale * torch.zeros(B, device=dev, dtype=e_true.dtype).index_add_(0, rows, e_twin - e_true) / count
    twin = F.relu(margin - gap).mean()
    out = {"twin_gap": float(gap.mean().detach()), "twin_gap_diag": float(gap.mean().detach()) / scale,
           "twin_scale": scale, "twin": float(twin.detach()),
           "twin_active": float((gap.detach() < margin).float().mean()),
           "twin_frames": float(sel.sum()) / max(float(mask.sum()), 1.0),
           "twin_dropped_voice": int((~keep_voice).sum()), "twin_history_rms": c_rms}
    if detach_twin or keep is not None:                        # revision-6 telemetry only when a revision-6 option is on
        scale_rows = torch.zeros(B, device=dev, dtype=e_true.dtype)
        out["twin_err_true"] = float((scale * scale_rows.index_add(0, rows, e_true.detach()) / count).mean())
        out["twin_err_twin"] = float((scale * scale_rows.index_add(0, rows, e_twin.detach()) / count).mean())
    if keep_term is not None:
        out["twin_keep"] = float(keep_term.detach())
        out["keep_term"] = keep_term
    return twin, out


def retain_terms(model, enc, batch: dict, edit_pack: dict, teacher: dict, *, assemble, voice_dropout: float = 0.0,
                 frame_frac: float = 0.0, history_noise: float = 0.0) -> tuple[torch.Tensor, dict]:
    """Retention of a capability acquired BEFORE this stage, without its audio (revision 6).

    The rows are rows of the current stage whose text holds the PLAIN counterpart of an earlier acquired segment;
    `edit_pack` is the same text with that plain segment replaced by the acquired one (same segment count). The
    stage-start model (`teacher`, frozen, it holds the capability) and the student both read the EDITED text over
    the same audio history with the same random draws; the student's conditioning vectors are pulled to the
    teacher's on the frames where the TEACHER separates the edited text from the true one most (`frame_frac` of the
    valid frames per row; <= 0: all valid frames). What is kept is the function "this text makes these vectors",
    which is what generation uses; no audio of the earlier capability is needed.
    Limits: the audio history is that of the plain segment, not of the acquired one; and nothing here is positive
    supervision of the earlier capability, it only resists drift away from the stage-start function."""
    fl = model.flow_lm
    normalized = (batch["latents"] - fl.emb_mean) / fl.emb_std
    B, Ta, _ = normalized.shape
    dev = normalized.device
    keep_text = torch.ones(B, dtype=torch.bool)
    keep_voice = torch.rand(B) >= voice_dropout if voice_dropout > 0 else torch.ones(B, dtype=torch.bool)
    history = normalized
    if history_noise > 0 and model.training:
        history = normalized + history_noise * torch.randn_like(normalized) * batch["mask"].unsqueeze(-1)
    lens = batch["pack"]["lengths"]
    if not torch.equal(lens, edit_pack["lengths"]):
        raise ValueError("true and edited texts must have the same segment counts")
    state = rng_snapshot(dev)
    s_emb = enc(edit_pack)
    body = rng_snapshot(dev)
    x, prefix = assemble(fl, history, s_emb, lens, batch["voice"], batch["voice_frames"], keep_text, keep_voice)
    z = _backbone_z(fl, x, prefix, Ta)
    after = rng_snapshot(dev)
    tfl = teacher["model"].flow_lm

    def t_run(pack):
        rng_restore(state)
        emb = teacher["enc"](pack)
        rng_restore(body)
        tx, tprefix = assemble(tfl, history, emb, lens, batch["voice"], batch["voice_frames"], keep_text, keep_voice)
        return _backbone_z(tfl, tx, tprefix, Ta)

    with torch.no_grad():
        tz_edit, tz_true = t_run(edit_pack), t_run(batch["pack"])
    rng_restore(after)
    sel = frame_selection(tz_edit, tz_true, batch["mask"], frame_frac)
    term = local_anchor(z, tz_edit, sel)
    moved = (tz_edit.float() - tz_true.float()).norm(dim=-1)[sel].mean() / tz_true.float().norm(dim=-1)[sel].mean().clamp_min(1e-8)
    return term, {"retain": float(term.detach()), "retain_frames": float(sel.sum()) / max(float(batch["mask"].sum()), 1.0),
                  "retain_teacher_separation": float(moved)}


def group_of(name: str) -> str:

=== NEW TESTS (tests/test_objective6.py) ===
"""Revision-6 objective terms (audit ledger D12-16): the hinge with a detached twin, the local anchor of the plain
twin to the stage-start model, retention by edited text. CPU torch, the toy world of test_objective3 (lab host)."""
import copy
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

sys.path.insert(0, str(Path(__file__).parents[1]))
sys.path.insert(0, str(Path(__file__).parent))
from upbn import objective3 as O  # noqa: E402
from upbn.train import assemble  # noqa: E402
from test_objective3 import world  # noqa: E402


def setup():
    model, enc, batch = world()
    O.fix_flow_weight(model)
    twin_pack = {**batch["pack"], "features": batch["pack"]["features"].roll(1, dims=1)}
    t_model, t_enc = copy.deepcopy(model), copy.deepcopy(enc)
    for p in list(t_model.parameters()) + list(t_enc.parameters()):
        p.requires_grad_(False)
    t_model.train(); t_enc.train()
    return model, enc, batch, twin_pack, {"model": t_model, "enc": t_enc}


def grads(model, enc, loss):
    for p in list(model.parameters()) + list(enc.parameters()):
        p.grad = None
    loss.backward()
    return {n: p.grad.clone() for n, p in list(model.named_parameters()) + [("enc." + k, v) for k, v in enc.named_parameters()] if p.grad is not None}


def test_options_off_draw_and_return_exactly_what_revision5_did():
    """The defaults must not change a number or a random draw: revision-5 arms stay reproducible."""
    model, enc, batch, twin_pack, _ = setup()
    torch.manual_seed(4); a, sa = O.contrast_terms3(model, enc, batch, twin_pack, assemble=assemble, margin=0.05, voice_dropout=0.5, frame_frac=0.5); ra = torch.rand(3)
    torch.manual_seed(4); b, sb = O.contrast_terms3(model, enc, batch, twin_pack, assemble=assemble, margin=0.05, voice_dropout=0.5, frame_frac=0.5,
                                                    detach_twin=False, keep=None); rb = torch.rand(3)
    assert torch.equal(a, b) and sa == sb and torch.equal(ra, rb)
    assert "twin_keep" not in sa and "twin_err_twin" not in sa and "keep_term" not in sa


def test_revision6_options_leave_the_value_and_the_random_stream_unchanged():
    """Detaching changes gradients, not the hinge's value; the teacher pass must not shift the stream after it."""
    model, enc, batch, twin_pack, teacher = setup()
    torch.manual_seed(4); a, _ = O.contrast_terms3(model, enc, batch, twin_pack, assemble=assemble, margin=10.0, voice_dropout=0.5, history_noise=0.3); ra = torch.rand(3)
    torch.manual_seed(4); b, sb = O.contrast_terms3(model, enc, batch, twin_pack, assemble=assemble, margin=10.0, voice_dropout=0.5, history_noise=0.3,
                                                    detach_twin=True, keep=teacher); rb = torch.rand(3)
    assert torch.allclose(a, b, atol=1e-7) and torch.equal(ra, rb)
    assert sb["twin_err_twin"] - sb["twin_err_true"] == pytest.approx(sb["twin_gap"], abs=1e-5)


def test_detached_twin_cannot_be_met_by_changing_the_twin_branch():
    """The defect: the hinge's gradient raised the twin text's error, by any means. Detached, with every row active
    the hinge's gradient is the gradient of the true text's error alone: it does not depend on the twin text at all.
    The revision-5 form does depend on it (the control that this test can see the difference)."""
    model, enc, batch, twin_a, _ = setup()
    twin_b = {**batch["pack"], "features": batch["pack"]["features"].roll(2, dims=1)}
    out = {}
    for name, twin_pack in (("a", twin_a), ("b", twin_b)):
        for detach in (False, True):
            torch.manual_seed(2)
            term, st = O.contrast_terms3(model, enc, batch, twin_pack, assemble=assemble, margin=10.0, detach_twin=detach)
            assert st["twin_active"] == 1.0
            out[name, detach] = grads(model, enc, term)
    for k in out["a", True]:
        assert torch.allclose(out["a", True][k], out["b", True][k], atol=1e-6), k
    assert any(not torch.allclose(out["a", False][k], out["b", False][k], atol=1e-6) for k in out["a", False])
    assert any(not torch.allclose(out["a", False][k], out["a", True][k], atol=1e-6) for k in out["a", True])


def test_keep_is_zero_at_the_stage_start_and_pulls_the_twin_branch_back():
    model, enc, batch, twin_pack, teacher = setup()
    torch.manual_seed(6)
    _, st = O.contrast_terms3(model, enc, batch, twin_pack, assemble=assemble, margin=0.05, voice_dropout=0.5, history_noise=0.3, frame_frac=0.5, detach_twin=True, keep=teacher)
    assert st["twin_keep"] == 0.0                              # identical student: same draws, same inputs, exactly zero
    with torch.no_grad():
        model.flow_lm.transformer.layers[1].lin.weight.add_(0.05)
    torch.manual_seed(6)
    _, st = O.contrast_terms3(model, enc, batch, twin_pack, assemble=assemble, margin=0.05, voice_dropout=0.5, history_noise=0.3, frame_frac=0.5, detach_twin=True, keep=teacher)
    assert st["twin_keep"] > 0
    g = grads(model, enc, st["keep_term"])
    assert g["flow_lm.transformer.layers.1.lin.weight"].abs().sum() > 0
    assert "flow_lm.flow_net.lin.weight" not in g or g["flow_lm.flow_net.lin.weight"].abs().sum() == 0   # the anchor is on z, not on the flow head
    assert all(p.grad is None for p in teacher["model"].parameters())


def test_keep_acts_only_on_the_selected_valid_frames():
    z = torch.zeros(2, 4, 3); tz = torch.ones(2, 4, 3)
    sel = torch.tensor([[1, 0, 0, 0], [0, 0, 0, 0]], dtype=torch.bool)
    z2 = z.clone(); z2[0, 1:] = 50.0; z2[1] = -9.0             # changes outside the selection: no effect
    assert torch.equal(O.local_anchor(z, tz, sel), O.local_anchor(z2, tz, sel))
    assert float(O.local_anchor(z, tz, sel)) == pytest.approx(1.0)
    assert float(O.local_anchor(z, tz, torch.zeros_like(sel))) == 0.0     # nothing selected: zero, not NaN


def test_retention_is_zero_at_the_stage_start_local_and_teacher_selected():
    model, enc, batch, edit_pack, teacher = setup()
    torch.manual_seed(8)
    term, st = O.retain_terms(model, enc, batch, edit_pack, teacher, assemble=assemble, voice_dropout=0.5, frame_frac=0.25, history_noise=0.3)
    assert float(term) == 0.0 and st["retain_teacher_separation"] > 0 and 0 < st["retain_frames"] < 1
    with torch.no_grad():
        model.flow_lm.transformer.layers[2].lin.weight.add_(0.05)
    torch.manual_seed(8)
    term, st2 = O.retain_terms(model, enc, batch, edit_pack, teacher, assemble=assemble, voice_dropout=0.5, frame_frac=0.25, history_noise=0.3)
    assert float(term) > 0 and st2["retain_frames"] == st["retain_frames"]       # the selection is the teacher's: unchanged by the student
    g = grads(model, enc, term)
    assert g["flow_lm.transformer.layers.2.lin.weight"].abs().sum() > 0
    assert all(p.grad is None for p in teacher["model"].parameters())


def test_retention_refuses_an_edit_that_changes_the_segment_count():
    model, enc, batch, edit_pack, teacher = setup()
    bad = {**edit_pack, "lengths": edit_pack["lengths"] - 1}
    with pytest.raises(ValueError):
        O.retain_terms(model, enc, batch, bad, teacher, assemble=assemble)


@pytest.mark.parametrize("opts,match", [(["--retain-weight", "1"], "go together"), (["--retain-pairs", "z:zˤ"], "go together"),
                                        (["--twin-detach"], "margin pass"), (["--twin-keep-weight", "1"], "margin pass"),
                                        (["--twin-keep-weight", "-1", "--twin-weight", "1"], ">= 0")])
def test_trainer_refuses_inconsistent_revision6_options(tmp_path, opts, match):
    from upbn import acquire3 as A3
    argv = ["--parent", str(tmp_path / "p" / "x.pt"), "--model-dir", "m", "--pocket-root", "r", "--donor-manifest", "d",
            "--donor-dev-manifest", "d", "--donor-language", "kab", "--replay-manifest", "r", "--replay-dev-manifest", "r",
            "--out", str(tmp_path / "o"), "--scope", "joint", "--device", "cpu"]
    with pytest.raises(SystemExit, match=match):
        A3.main(argv + opts)
