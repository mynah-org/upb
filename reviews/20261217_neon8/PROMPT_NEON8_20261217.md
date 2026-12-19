# UPB - Neon High implementation review #8 (2026-12-17, read-only) - r8 velocity distillation

Independent implementation reviewer, NOT approver. Read actual diff/tests. Read-only. First line: confirm END OF INPUT + file count (3). Verdict per area + overall.

Context: r8 adds anchor_vel_term (frozen-parent instantaneous velocity matching on replay rows) to upbn/objective3.py + CLI wiring in acquire3.py (--anchor-vel-weight, --anchor-vel-null-prob), per your #7 Q4 spec (~30 lines). Hard requirements: vel_weight=0 must be bit-identical to r7 (total, metrics dict shape, RNG stream); teacher frozen; anchor rows = replay rows only; CLI refusals consistent with existing anchor rules. Tests: 27 new (identity zero-grad, grad attribution incl flow_net nonzero / out_eos zero / a_z contrast, row isolation bit-exact, RNG non-interference, null pass, CLI refusals) + 6 mutation tests; existing suites 92 pass. NOT yet: real pocket flow_net shapes/CUDA RNG (toy fakes), VRAM/wall-time, 6-step GPU smoke, efficacy.

QUESTIONS
Q1 (correctness): defects that could silently corrupt training or silently no-op the distillation (RNG stream, interpolant sharing student/teacher, keep_text handling in null pass, mask/rows semantics, resume compat, metrics).
Q2 (tests): do tests pin the invariants (each mutation fails a named test)? Missing coverage?
Q3 (scope): is anything beyond minimal scope changed in acquire3 (option locking, resume keys)? Any r7 behaviour change when vel off?
Q4 (verdict): APPROVE-FOR-SMOKE (deploy symmetric + 6-step GPU smoke next) / FIX-FIRST (list blocking) / REJECT.

END OF INPUT MARKER AT THE VERY END. Confirm in line 1.

===== FILE 1 r8 diff: reviews/20261217_neon8/R8_DIFF.patch =====
diff --git a/upbn/acquire3.py b/upbn/acquire3.py
index 16d06805..daf6bd42 100644
--- a/upbn/acquire3.py
+++ b/upbn/acquire3.py
@@ -17,11 +17,16 @@ verification of 2026-12-10 (`reviews/20261210_neon_training_review/VERIFICATION.
   scope            --selective-modules / --freeze-modules name backbone modules besides transformer layers, so
                    the flow head, the input projection and the voice projection can be isolated.
   retention        optional function-space anchor of the replay rows to the frozen parent (--anchor-z-weight,
-                   --anchor-eos-weight); optional noise on the teacher-forced audio history (--history-noise).
-                   Section 28 (ANCHOR-EOS): --anchor-eos-weight alone (z weight 0) matches the child's EOS logits
-                   to the frozen parent's on replay rows, same dropout draws. The trainer has no separate
-                   unconditional/CFG pass (only per-row text/voice dropout in the one conditioned pass), so the
-                   serving-time guided combination is not anchored; this limit is recorded in the run config.
+                   --anchor-eos-weight, --anchor-vel-weight); optional noise on the teacher-forced audio history
+                   (--history-noise). Section 28 (ANCHOR-EOS): --anchor-eos-weight alone (z weight 0) matches the
+                   child's EOS logits to the frozen parent's on replay rows, same dropout draws. r8:
+                   --anchor-vel-weight matches the parent's instantaneous flow velocity on replay rows (same
+                   interpolant point; exact at the fork), and --anchor-vel-null-prob additionally anchors the
+                   velocity of a random subset of replay rows with the text dropped (the unconditional branch
+                   cfg serving combines). The z/EOS anchors and the guided combination itself still have no
+                   unconditional pass (only per-row text/voice dropout in the one conditioned pass, plus the
+                   r8 null-velocity pass), so the serving-time guided combination is not anchored; this limit
+                   is recorded in the run config.
   dev losses       evaluated with the fixed weight and reported per term, so they are comparable across runs.
 
 Symmetric twins need no code: list both directions in --twin-pairs (q:k,k:q,...).
@@ -55,10 +60,12 @@ from upbn.encoder import build_encoder  # noqa: E402
 MODULES = {"flow_net": ("flow_net",), "input_linear": ("input_linear",), "out_norm": ("out_norm",), "out_eos": ("out_eos",),
            "speaker_proj": ("speaker_proj_weight",), "bos": ("bos_emb", "bos_before_voice")}
 # arguments that define the experiment: a resume must carry the same values as the checkpoint it continues
+ANCHOR_VEL_KEYS = ("anchor_vel_weight", "anchor_vel_null_prob")   # r8: absent from pre-r8 checkpoints, where both were off (0.0)
 RESUME_LOCKED = ("parent_weights", "donor_language", "init_language_from", "replay_languages", "exclude_donor_segments",
                  "max_donor_rows", "max_replay_rows", "max_dev_rows", "replay_stratified", "scope", "selective_layers", "selective_modules",
                  "freeze_modules", "steps", "batch_size", "donor_share", "contrast_batch", "twin_pairs", "twin_weight",
-                 "twin_margin", "twin_frame_frac", "anchor_z_weight", "anchor_eos_weight", "history_noise",
+                 "twin_margin", "twin_frame_frac", "anchor_z_weight", "anchor_eos_weight", "anchor_vel_weight",
+                 "anchor_vel_null_prob", "history_noise",
                  "flow_batch_multiplier", "text_dropout", "voice_dropout", "donor_voice_dropout", "lr_backbone",
                  "lr_encoder", "lr_min_ratio", "warmup", "weight_decay", "clip", "ema_decay", "eos_weight", "eval_every",
                  "seed", "eval_seed", "max_seconds", "prompt_seconds", "allow_existing_language")
@@ -117,6 +124,12 @@ def parse(argv=None) -> argparse.Namespace:
     p.add_argument("--anchor-eos-weight", type=float, default=0.0,
                    help="section 28 ANCHOR-EOS: weight lambda of EOS-logit matching to the frozen parent on replay rows, same dropout draws (0 = off); "
                         "conditioned pass only -- no unconditional/CFG pass exists in training, so the serving guided combination is not anchored")
+    p.add_argument("--anchor-vel-weight", type=float, default=0.0,
+                   help="r8: weight of instantaneous-velocity matching to the frozen parent on replay rows, at the same interpolant point "
+                        "for student and teacher (0 = off, bit-identical to the pre-r8 objective); applies to replay rows only, like the other anchors")
+    p.add_argument("--anchor-vel-null-prob", type=float, default=0.0,
+                   help="r8: share of anchor (replay) rows that additionally get a keep_text=False velocity pass against the frozen parent, "
+                        "anchoring the unconditional branch cfg serving combines (0 = off; needs --anchor-vel-weight > 0); EOS/z anchors stay conditioned-only")
     p.add_argument("--history-noise", type=float, default=0.0, help="std of noise on the teacher-forced history (normalised latents)")
     p.add_argument("--flow-batch-multiplier", type=int, default=1)
     p.add_argument("--text-dropout", type=float, default=0.2)
@@ -371,7 +384,10 @@ def options_diff(stored: dict | None, a) -> dict:
     if not stored:
         return {"options": ("not recorded in the checkpoint", "cannot validate the resume")}
     now = locked_options(a)
-    return {k: (stored.get(k), now[k]) for k in RESUME_LOCKED if stored.get(k) != now[k]}
+    # pre-r8 checkpoints have no r8 keys: they were off there, so a missing key reads as 0.0 (resume with the r8
+    # velocity anchor on is still refused, as (0.0, given) differs)
+    return {k: (stored.get(k, 0.0 if k in ANCHOR_VEL_KEYS else None), now[k]) for k in RESUME_LOCKED
+            if stored.get(k, 0.0 if k in ANCHOR_VEL_KEYS else None) != now[k]}
 
 
 def fresh_encoder(cfg_json: dict, state: dict | None = None):
@@ -399,10 +415,15 @@ def main(argv=None) -> int:
         raise SystemExit("--selective-layers / --selective-modules need --scope selective")
     if a.scope != "joint" and frozen:
         raise SystemExit("--freeze-modules needs --scope joint")
-    if not (math.isfinite(a.anchor_z_weight) and math.isfinite(a.anchor_eos_weight)) \
-            or a.anchor_z_weight < 0 or a.anchor_eos_weight < 0:
-        raise SystemExit("--anchor-z-weight and --anchor-eos-weight must be finite and >= 0 (0 = off)")
-    use_anchor = a.anchor_z_weight > 0 or a.anchor_eos_weight > 0
+    if not (math.isfinite(a.anchor_z_weight) and math.isfinite(a.anchor_eos_weight)
+            and math.isfinite(a.anchor_vel_weight) and math.isfinite(a.anchor_vel_null_prob)) \
+            or a.anchor_z_weight < 0 or a.anchor_eos_weight < 0 or a.anchor_vel_weight < 0:
+        raise SystemExit("--anchor-z-weight, --anchor-eos-weight and --anchor-vel-weight must be finite and >= 0 (0 = off)")
+    if not 0.0 <= a.anchor_vel_null_prob <= 1.0:
+        raise SystemExit("--anchor-vel-null-prob must be in [0, 1] (share of anchor rows anchored with the text dropped)")
+    if a.anchor_vel_null_prob > 0 and a.anchor_vel_weight == 0:
+        raise SystemExit("--anchor-vel-null-prob needs --anchor-vel-weight > 0 (it only adds an unconditional pass to the velocity anchor)")
+    use_anchor = a.anchor_z_weight > 0 or a.anchor_eos_weight > 0 or a.anchor_vel_weight > 0
     if use_anchor and not 0.0 <= a.donor_share <= 1.0:
         raise SystemExit("--donor-share must be in [0, 1] when the anchor is on (anchor rows are the replay rows)")
     if use_anchor and int(round(a.batch_size * a.donor_share)) >= a.batch_size:
@@ -557,8 +578,15 @@ def main(argv=None) -> int:
             raise SystemExit("anchor teacher and student disagree on the language list")
         for p in list(t_model.parameters()) + list(t_enc.parameters()):
             p.requires_grad_(False)
-        t_model.train(); t_enc.train()          # train mode: the frozen encoder must take the student's dropout draws
-        teacher = {"model": t_model, "enc": t_enc, "z_weight": a.anchor_z_weight, "eos_weight": a.anchor_eos_weight}
+        assert not any(p.requires_grad for p in list(t_model.parameters()) + list(t_enc.parameters())), \
+            "the anchor teacher must stay frozen (requires_grad False on model and encoder throughout)"
+        # train mode (NOT eval) on purpose: frozen means requires_grad False plus the no_grad teacher passes in
+        # native_loss3; train mode lets the teacher take the student's dropout draws (enc_rng/body_rng restores),
+        # which is what makes the anchor exactly zero at the fork. eval() would disable teacher dropout and
+        # silently break that identity.
+        t_model.train(); t_enc.train()
+        teacher = {"model": t_model, "enc": t_enc, "z_weight": a.anchor_z_weight, "eos_weight": a.anchor_eos_weight,
+                   "vel_weight": a.anchor_vel_weight, "vel_null_prob": a.anchor_vel_null_prob}
         del pck
 
     from pocket_tts.data.audio_utils import convert_audio
@@ -672,8 +700,14 @@ def main(argv=None) -> int:
         "languages": list(enc.cfg.languages), "twin_pairs": pairs,
         **({"retain_pairs_parsed": retain_pairs, "retain_rows": len(retain_rows)} if a.retain_weight > 0 else {}),
         **({"anchor_eos_pass": "conditioned_pass_only",
-            "anchor_cfg_limitation": "no unconditional/CFG pass exists in this trainer; the serving-time guided "
-                                     "combination (cfg) is not anchored (section 28)"} if use_anchor else {}),
+            "anchor_cfg_limitation": "no unconditional/CFG pass exists in this trainer for the z/EOS anchors; the "
+                                     "serving-time guided combination (cfg) itself is not anchored (section 28)"} if use_anchor else {}),
+        **({"anchor_vel_pass": "instantaneous velocity matching to the frozen parent on replay rows at the same "
+                               "interpolant point (r8)",
+             **({"anchor_vel_null_pass": "keep_text=False velocity matching on a random subset of anchor rows "
+                                         "(the unconditional branch cfg serving combines); z/EOS anchors remain "
+                                         "conditioned-pass only"} if a.anchor_vel_null_prob > 0 else {})}
+            if a.anchor_vel_weight > 0 else {}),
         "manifests_sha256": {str(p): T.sha256(p) for p in (a.donor_manifest, a.donor_dev_manifest, a.replay_manifest, a.replay_dev_manifest)},
     })
     write_json(a.out / "config.json", config)
@@ -746,6 +780,10 @@ def main(argv=None) -> int:
         replay_by_lang.setdefault(str(it.get("language")), []).append(i)
     replay_langs_sorted = sorted(replay_by_lang)
     clip_stats.load(clip_state)
+    # anchor rows are marked BY POSITION in the mixed main batch: rows[:n_donor] are donor rows and rows[n_donor:]
+    # are replay rows (the batch is built donor-first below), so the replay tail is the anchor set for every
+    # anchor term (z, EOS, velocity). There is no per-row flag in the manifests; a row is an anchor row iff it
+    # was drawn from the replay pool into this position.
     anchor_rows = torch.arange(a.batch_size) >= n_donor          # the replay rows of the main batch
     vd_rows = None
     if contrast_vd != a.voice_dropout:
@@ -762,9 +800,13 @@ def main(argv=None) -> int:
         del _cm_loss
         O.rng_restore(st); T.set_flow_rng_state(model, fr)       # the training (and flow) streams continue untouched
         anchor_calibration = {"step": 0, "anchor_z": cm.get("anchor_z"), "anchor_eos": cm.get("anchor_eos"),
+                              "anchor_vel": cm.get("anchor_vel"), "anchor_vel_ratio": cm.get("anchor_vel_ratio"),
+                              "anchor_vel_weighted_ratio": cm.get("anchor_vel_weighted_ratio"),
+                              "anchor_vel_null": cm.get("anchor_vel_null"),
                               "eos": cm["eos"], "anchor_eos_ratio": cm.get("anchor_eos_ratio"),
                               "anchor_eos_weighted_ratio": cm.get("anchor_eos_weighted_ratio"),
                               "anchor_eos_weight": a.anchor_eos_weight, "anchor_z_weight": a.anchor_z_weight,
+                              "anchor_vel_weight": a.anchor_vel_weight, "anchor_vel_null_prob": a.anchor_vel_null_prob,
                               "eos_weight": a.eos_weight, "rows": "first replay rows, all anchored",
                               "note": "fork-identity sanity check only: at the fork the student equals the parent, "
                                       "so the anchor terms are ~0 by construction and this record cannot calibrate "
diff --git a/upbn/objective3.py b/upbn/objective3.py
index facf44f6..a6af0ac0 100644
--- a/upbn/objective3.py
+++ b/upbn/objective3.py
@@ -19,7 +19,10 @@ was produced by them. This module holds the corrections verified on 2026-12-10
    An optional frame selection restricts the margin to the frames where the two texts change the conditioning
    most (top fraction of ||z_true - z_twin|| per row, detached).
 4. Function-space anchor. `anchor_terms` keeps the student's conditioning vector and EOS logit on selected rows
-   close to those of a frozen copy of the parent under identical inputs and dropout draws.
+   close to those of a frozen copy of the parent under identical inputs and dropout draws. `anchor_vel_term`
+   (r8) additionally matches the instantaneous flow velocity itself on the selected rows: the parent velocity
+   at the same interpolant point is a zero-variance distillation target (exact at the fork), unlike the
+   ground-truth flow-matching target, and it constrains the flow net that `anchor_terms` cannot see.
 5. `grad_report` gives the gradient norm per parameter group and the clipping decision, for telemetry.
 """
 from __future__ import annotations
@@ -103,7 +106,8 @@ def native_loss3(model, enc, batch, *, assemble, text_dropout=0.0, voice_dropout
                  force_null=False, history_noise=0.0, anchor=None, voice_dropout_rows=None):
     """The revision-2 objective with a fixed loss weight expected on the model, its terms reported separately,
     optional noise on the teacher-forced audio history (inputs only, targets clean) and an optional function-space
-    anchor: anchor = {"model": frozen, "enc": frozen, "rows": bool (B,), "z_weight": w, "eos_weight": w}.
+    anchor: anchor = {"model": frozen, "enc": frozen, "rows": bool (B,), "z_weight": w, "eos_weight": w} plus the
+    optional r8 keys "vel_weight" (default 0) and "vel_null_prob" (default 0, see below).
     `voice_dropout_rows` (B,) gives each row its own voice-dropout probability (donor rows against replay rows); it
     consumes the same random draw as the scalar whenever the scalar would draw, and one draw when only the per-row
     probabilities are non-zero.
@@ -111,10 +115,16 @@ def native_loss3(model, enc, batch, *, assemble, text_dropout=0.0, voice_dropout
     The anchor (docs/SUPERVISED_TRACK.md section 28, ANCHOR-EOS) runs the frozen parent on the SAME inputs and the
     SAME dropout draws (the teacher pass restores both RNG snapshots, so it never shifts the student's stream) and
     adds z_weight * anchor_z + eos_weight * anchor_eos on the selected rows only; either weight may be 0 (EOS-only
-    anchoring leaves the z term computed but unweighted). LIMIT: there is no separate unconditional/CFG pass in this
-    trainer -- `force_null` exists here but no training caller uses it, and the serving-time guided combination
-    (cfg in experiments/nc1/run.sh generation) is NOT anchored; only the single conditioned pass, with its per-row
-    random text/voice dropouts shared with the teacher, is matched. With the anchor active the metrics carry
+    anchoring leaves the z term computed but unweighted). With vel_weight > 0 the frozen parent's instantaneous
+    velocity is matched too (`anchor_vel_term`, same interpolant point for student and teacher; the velocity noise
+    and time are drawn inside the restored-RNG block, so the student's stream and the native flow/EOS terms are
+    bit-identical to the vel_weight = 0 path). With vel_null_prob > 0 a random subset of the anchor rows (drawn in
+    that same block) additionally gets a second student/teacher pass with keep_text forced off, anchoring the
+    unconditional velocity branch that cfg serving combines (`anchor_vel_null`); text embeddings are reused from
+    the conditioned pass, which is exact because `assemble` writes no text token for a dropped row. LIMIT: the
+    z/EOS anchors and the guided combination itself are still not anchored -- only the conditioned pass (per-row
+    random text/voice dropouts shared with the teacher) and, when vel_null_prob > 0, the unconditional velocity
+    on the drawn subset are matched. With the anchor active the metrics carry
     `anchor_eos_ratio` = anchor_eos / (eos_weight * eos), the section-28 lambda-calibration audit ratio (0 when the
     denominator is 0); with no anchor the returned dict and total are exactly as before."""
     from functools import partial
@@ -153,6 +163,12 @@ def native_loss3(model, enc, batch, *, assemble, text_dropout=0.0, voice_dropout
            "flow_distill": float(metrics["flow_distill"].detach()) / dim if "flow_distill" in metrics else None,
            "dropped_text": int((~keep_text).sum()), "dropped_voice": int((~keep_voice).sum())}
     if anchor is not None and bool(anchor["rows"].any()):
+        vel_weight = float(anchor.get("vel_weight", 0.0))       # r8: absent in pre-r8 anchor dicts, where it was off
+        vel_null_prob = float(anchor.get("vel_null_prob", 0.0))
+        if not math.isfinite(vel_weight) or vel_weight < 0:
+            raise ValueError(f"anchor vel_weight must be finite and >= 0, got {vel_weight}")
+        if not 0.0 <= vel_null_prob <= 1.0:
+            raise ValueError(f"anchor vel_null_prob must be in [0, 1], got {vel_null_prob}")
         after = rng_snapshot(normalized.device)
         with torch.no_grad():
             rng_restore(enc_rng)                               # the frozen encoder sees the same dropout draws
@@ -161,15 +177,59 @@ def native_loss3(model, enc, batch, *, assemble, text_dropout=0.0, voice_dropout
             tx, tprefix = assemble(anchor["model"].flow_lm, history, t_emb, lens, voice, vframes, keep_text, keep_voice)
             tz = _backbone_z(anchor["model"].flow_lm, tx, tprefix, T)
             t_logits = anchor["model"].flow_lm.out_eos(tz).squeeze(-1)
-        rng_restore(after)
+        vel_noise = vel_t = vel_null_noise = vel_null_t = vel_null_rows = None
+        if vel_weight > 0:
+            rng_restore(after)                                 # velocity draws come from the pre-teacher snapshot...
+            sel = mask & anchor["rows"].to(mask.device)[:, None]
+            vel_noise = torch.randn_like(normalized[sel].float())
+            vel_t = torch.rand((int(sel.sum()), 1), device=normalized.device, dtype=torch.float32)
+            if vel_null_prob > 0:
+                rows_cpu = anchor["rows"].detach().cpu()
+                vel_null_rows = rows_cpu & (torch.rand(rows_cpu.shape[0]) < vel_null_prob)
+                nsel = mask & vel_null_rows.to(mask.device)[:, None]
+                vel_null_noise = torch.randn_like(normalized[nsel].float())
+                vel_null_t = torch.rand((int(nsel.sum()), 1), device=normalized.device, dtype=torch.float32)
+            rng_restore(after)                                 # ...and the student's stream continues bit-identical
+        else:
+            rng_restore(after)                                 # as before r8: the teacher pass never shifts the stream
         a_z, a_eos = anchor_terms(z, tz, eos_logits, t_logits, mask, anchor["rows"].to(mask.device))
-        total = total + anchor["eos_weight"] * a_eos
+        if anchor.get("eos_weight", 0.0) > 0:                   # never attach 0.0 * a_eos to the graph (as for a_z below)
+            total = total + anchor["eos_weight"] * a_eos
         if anchor["z_weight"] > 0:                              # never attach 0.0 * a_z to the graph (section-28 EOS-only mode)
             total = total + anchor["z_weight"] * a_z
         denom = eos_weight * float(eos_loss.detach())          # section 28: ratios of the anchor EOS term to the weighted native EOS BCE
         out.update({"anchor_z": float(a_z.detach()), "anchor_eos": float(a_eos.detach()),
                     "anchor_eos_ratio": float(a_eos.detach()) / denom if denom > 0 else 0.0,
-                    "anchor_eos_weighted_ratio": anchor["eos_weight"] * float(a_eos.detach()) / denom if denom > 0 else 0.0})
+                    "anchor_eos_weighted_ratio": anchor.get("eos_weight", 0.0) * float(a_eos.detach()) / denom if denom > 0 else 0.0})
+        if vel_weight > 0:
+            a_vel, vel_rel = anchor_vel_term(model, anchor["model"], z, tz, normalized, mask,
+                                             anchor["rows"].to(mask.device), noise=vel_noise, t=vel_t)
+            total = total + vel_weight * a_vel
+            fdenom = float(flow_loss.detach())                 # ratios of the velocity anchor to the native flow term
+            v = float(a_vel.detach())
+            out.update({"anchor_vel": v,
+                        "anchor_vel_ratio": v / fdenom if fdenom > 0 else 0.0,
+                        "anchor_vel_weighted_ratio": vel_weight * v / fdenom if fdenom > 0 else 0.0,
+                        "anchor_vel_rel": float(vel_rel.detach()) if vel_rel is not None else None})
+            if vel_null_rows is not None and bool(vel_null_rows.any()):
+                keep_text_null = keep_text.clone()             # the unconditional branch: selected anchor rows lose their text
+                keep_text_null[vel_null_rows] = False
+                rng_restore(body_rng)                          # same backbone draws as the conditioned passes
+                kx, kprefix = assemble(fl, history, text_emb, lens, voice, vframes, keep_text_null, keep_voice)
+                kz = _backbone_z(fl, kx, kprefix, T)
+                with torch.no_grad():
+                    rng_restore(body_rng)
+                    ktx, ktprefix = assemble(anchor["model"].flow_lm, history, t_emb, lens, voice, vframes, keep_text_null, keep_voice)
+                    ktz = _backbone_z(anchor["model"].flow_lm, ktx, ktprefix, T)
+                rng_restore(after)                             # the student's stream is still untouched
+                a_vel_null, null_rel = anchor_vel_term(model, anchor["model"], kz, ktz, normalized, mask,
+                                                       vel_null_rows.to(mask.device), noise=vel_null_noise, t=vel_null_t)
+                total = total + vel_weight * a_vel_null
+                vn = float(a_vel_null.detach())
+                out.update({"anchor_vel_null": vn,
+                            "anchor_vel_null_ratio": vn / fdenom if fdenom > 0 else 0.0,
+                            "anchor_vel_null_rel": float(null_rel.detach()) if null_rel is not None else None,
+                            "anchor_vel_null_rows": int(vel_null_rows.sum())})
     out["total"] = float(total.detach())
     return total, out
 
@@ -190,6 +250,27 @@ def anchor_terms(z, tz, eos_logits, t_logits, mask, rows):
     return a_z, a_eos
 
 
+def anchor_vel_term(model, t_model, z, tz, normalized, mask, rows, *, noise, t):
+    """Mean squared instantaneous-velocity distance to the frozen parent on the valid frames of the selected
+    rows, in the same units as `flow_diag_frames`: the student reads its own conditioning `z`, the teacher
+    (under no_grad) reads `tz`, and both read the SAME interpolant x_t = t * x1 + (1 - t) * noise at the same t.
+    `noise` is shaped like the selected x1 frames and `t` is (n_frames, 1). Returns (term, rel) where
+    rel = term / mean(v_teacher^2) is a scale-free diagnostic, None when the teacher velocity is exactly zero
+    or no frame is selected (an exact-zero denominator has no meaningful ratio; these terms are diagnostics,
+    unlike the clamped scale in `anchor_terms`)."""
+    sel = mask & rows[:, None]
+    if not bool(sel.any()):
+        return z.new_zeros(()), None
+    z_s, z_t, x1 = z[sel].float(), tz[sel].float(), normalized[sel].float()
+    x_t = t * x1 + (1.0 - t) * noise
+    v_s = model.flow_lm.flow_net(z_s, t, t, x_t)
+    with torch.no_grad():
+        v_t = t_model.flow_lm.flow_net(z_t, t, t, x_t)
+    term = (v_s - v_t).square().mean()
+    denom = float(v_t.square().mean().detach())
+    return term, (term.detach() / denom if denom > 0 else None)
+
+
 def flow_diag_frames(model, z_sel: torch.Tensor, target: torch.Tensor, noise: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
     """Instantaneous flow-matching error per frame (mean over latent dimensions), at given noise and time."""
     x_t = t * target + (1 - t) * noise

===== FILE 2 tests: tests/test_anchor_vel.py =====
"""r8 anchor-velocity distillation (Neon Q4): parent velocity matching on replay rows.

Zero-at-identity, full-path gradient attribution (contrast with a_z), row isolation, RNG
non-interference / backward compatibility, the keep_text=False null pass, CLI validation, and
mutation sensitivity (each mutation is monkeypatched in and must break the assertion that guards it).
Torch is required; run on a worker through cpu.sh (never bare pytest on the development machine).
"""
import copy
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
from torch import nn  # noqa: E402

sys.path.insert(0, str(Path(__file__).parents[1]))
from upbn import objective3 as O  # noqa: E402
from upbn import acquire3 as A3  # noqa: E402

C = D = 4
B, T, L = 3, 5, 2
ROWS = [False, True, True]                                  # row 0 = donor, rows 1-2 = replay (anchor rows)
MASK = [[True] * 5, [True, True, True, False, False], [True, True, True, True, False]]


class _Enc(nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(2, D)

    def forward(self, pack):
        return self.lin(pack["feats"].float())


class _Transformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(D, D)

    def forward(self, x, model_state=None):
        return x + torch.tanh(self.lin(x))


class _FlowNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(D + 3 * C, C)                  # conditioning, s, t, x_t

    def forward(self, c, s, t, x):
        return self.lin(torch.cat([c, torch.broadcast_to(s, x.shape), torch.broadcast_to(t, x.shape), x], dim=-1))


class _FlowLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("emb_mean", torch.zeros(C))
        self.register_buffer("emb_std", torch.ones(C))
        self.register_buffer("z_shift", torch.zeros(D))
        self.transformer = _Transformer()
        self.out_norm = nn.LayerNorm(D)
        self.z_proj = nn.Linear(D, D)
        self.out_eos = nn.Linear(D, 1)
        self.flow_net = _FlowNet()


class _Flow(nn.Module):
    def loss(self, v_t, x_0, x_1):
        t = torch.rand((x_1.shape[0], 1), device=x_1.device)
        d = (v_t(t, t, t * x_1 + (1 - t) * x_0) - (x_1 - x_0)).square().mean(-1)
        return d, {"flow_diag": d.mean()}, t


def _assemble_factory(recorder=None):
    def assemble(fl, history, text_emb, lens, voice, vframes, keep_text, keep_voice):
        if recorder is not None:
            recorder.append(keep_text.clone())
        txt = text_emb.float().mean(1) * keep_text.float().to(text_emb.device)[:, None]
        return history.float() + fl.z_shift + txt.unsqueeze(1), torch.zeros(history.shape[0], dtype=torch.long)
    return assemble


def _batch(seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"latents": torch.randn(B, T, C, generator=g), "mask": torch.tensor(MASK),
            "pack": {"feats": torch.randn(B, L, 2, generator=g), "lengths": torch.tensor([L] * B)},
            "voice": torch.randn(B, 2, C, generator=g), "voice_frames": torch.ones(B, dtype=torch.long)}


def _world(seed=0, perturb=False):
    """Student, frozen teacher (exact clone taken before any perturbation), encoders, batch."""
    torch.manual_seed(seed)
    student = nn.Module(); student.flow_lm, student.flow = _FlowLM(), _Flow()
    enc = _Enc()
    teacher, t_enc = copy.deepcopy(student), copy.deepcopy(enc)
    for p in list(teacher.parameters()) + list(t_enc.parameters()):
        p.requires_grad_(False)
    if perturb:
        with torch.no_grad():
            student.flow_lm.transformer.lin.weight.add_(0.3)
            student.flow_lm.flow_net.lin.weight.add_(0.2)
            student.flow_lm.flow_net.lin.bias.add_(0.1)
            enc.lin.weight.add_(0.3)
    student.train(); enc.train()
    return student, enc, teacher, t_enc, _batch()


def _anchor(teacher, t_enc, *, z=0.0, eos=0.0, vel=None, null=None):
    a = {"model": teacher, "enc": t_enc, "rows": torch.tensor(ROWS), "z_weight": z, "eos_weight": eos}
    if vel is not None:
        a["vel_weight"] = vel
    if null is not None:
        a["vel_null_prob"] = null
    return a


def _run(student, enc, batch, anchor=None, seed=7, assemble=None, text_dropout=0.3, voice_dropout=0.3, **kw):
    torch.manual_seed(seed)
    return O.native_loss3(student, enc, batch, assemble=assemble or _assemble_factory(), anchor=anchor,
                          text_dropout=text_dropout, voice_dropout=voice_dropout, **kw)


# --- helper-level: identity, rel diagnostic, empty selection -----------------------------------------------------
def test_anchor_vel_term_zero_at_identity_and_zero_grads():
    student, _, teacher, _, batch = _world(perturb=False)
    torch.manual_seed(3)
    z = torch.randn(B, T, D, requires_grad=True)
    tz = z.detach().clone()
    rows = torch.tensor(ROWS)
    n = int((batch["mask"] & rows[:, None]).sum())
    term, rel = O.anchor_vel_term(student, teacher, z, tz, batch["latents"], batch["mask"], rows,
                                  noise=torch.randn(n, C), t=torch.rand(n, 1))
    assert float(term.detach()) < 1e-6 and float(rel) == 0.0
    term.backward()
    assert z.grad is not None and float(z.grad.abs().sum()) == 0.0
    assert all(p.grad is None for p in teacher.parameters())


def test_anchor_vel_term_rel_is_term_over_teacher_mean_square():
    student, _, teacher, _, batch = _world(perturb=True)
    torch.manual_seed(3)
    z, tz = torch.randn(B, T, D), torch.randn(B, T, D)
    rows = torch.tensor(ROWS)
    sel = batch["mask"] & rows[:, None]
    n = int(sel.sum())
    noise, t = torch.randn(n, C), torch.rand(n, 1)
    term, rel = O.anchor_vel_term(student, teacher, z, tz, batch["latents"], batch["mask"], rows, noise=noise, t=t)
    x_t = t * batch["latents"][sel].float() + (1 - t) * noise
    v_t = teacher.flow_lm.flow_net(tz[sel].float(), t, t, x_t)
    assert float(term.detach()) > 0 and rel is not None
    assert float(rel) == pytest.approx(float(term.detach()) / float(v_t.square().mean()))


def test_anchor_vel_term_zero_teacher_velocity_has_no_rel():
    student, _, teacher, _, batch = _world(perturb=True)
    with torch.no_grad():
        teacher.flow_lm.flow_net.lin.weight.zero_(); teacher.flow_lm.flow_net.lin.bias.zero_()
    rows = torch.tensor(ROWS)
    n = int((batch["mask"] & rows[:, None]).sum())
    term, rel = O.anchor_vel_term(student, teacher, torch.randn(B, T, D), torch.randn(B, T, D),
                                  batch["latents"], batch["mask"], rows, noise=torch.randn(n, C), t=torch.rand(n, 1))
    assert float(term.detach()) > 0 and rel is None            # exact-zero denominator: no meaningful ratio


def test_anchor_vel_term_empty_selection_is_zero_without_rel():
    student, _, teacher, _, batch = _world()
    term, rel = O.anchor_vel_term(student, teacher, torch.randn(B, T, D), torch.randn(B, T, D),
                                  batch["latents"], batch["mask"], torch.zeros(B, dtype=torch.bool),
                                  noise=torch.zeros(0, C), t=torch.zeros(0, 1))
    assert float(term.detach()) == 0.0 and rel is None


# --- integration: identity through native_loss3 ------------------------------------------------------------------
def test_anchor_vel_zero_at_identity_through_native_loss():
    student, enc, teacher, t_enc, batch = _world(perturb=False)
    _, m = _run(student, enc, batch, anchor=_anchor(teacher, t_enc, vel=1.0), eos_weight=0.0)
    assert m["anchor_vel"] < 1e-6 and m["anchor_vel_rel"] == 0.0 and m["anchor_vel_ratio"] == 0.0
    assert m["anchor_z"] == 0.0 and m["anchor_eos"] == 0.0     # the conditioned teacher pass really ran


def test_anchor_vel_positive_after_perturbation_and_ratios_consistent():
    student, enc, teacher, t_enc, batch = _world(perturb=True)
    _, m = _run(student, enc, batch, anchor=_anchor(teacher, t_enc, vel=2.0), eos_weight=0.1)
    assert m["anchor_vel"] > 0 and m["anchor_vel_rel"] > 0
    assert m["anchor_vel_ratio"] == pytest.approx(m["anchor_vel"] / m["flow"])
    assert m["anchor_vel_weighted_ratio"] == pytest.approx(2.0 * m["anchor_vel_ratio"])


# --- gradient attribution: grads of the anchor term alone (on minus off, identical seeds/copies) ------------------
def _sub(a, b):
    if a is None and b is None:
        return None
    if a is None:
        return -b
    if b is None:
        return a
    return a - b


def _diff_grads(make_anchor):
    outs = {}
    for on in (False, True):
        student, enc, teacher, t_enc, batch = _world(perturb=True)
        loss, _ = _run(student, enc, batch, anchor=make_anchor(teacher, t_enc, on), eos_weight=0.0)
        loss.backward()
        outs[on] = {f"model.{n}": (p.grad.detach().clone() if p.grad is not None else None)
                    for n, p in student.named_parameters()}
        outs[on].update({f"cpe.{n}": (p.grad.detach().clone() if p.grad is not None else None)
                         for n, p in enc.named_parameters()})
    return {k: _sub(outs[True][k], outs[False][k]) for k in outs[True]}


def _assert_vel_attribution(g):
    for name in ("cpe.lin.weight", "model.flow_lm.transformer.lin.weight", "model.flow_lm.out_norm.weight",
                 "model.flow_lm.z_proj.weight", "model.flow_lm.flow_net.lin.weight"):
        v = g[name]
        assert v is not None and float(v.abs().sum()) > 0, name
    v = g["model.flow_lm.out_eos.weight"]
    assert v is None or float(v.abs().sum()) == 0.0, "a_vel must not touch out_eos"


def test_anchor_vel_gradients_cover_the_whole_path_but_not_out_eos():
    g = _diff_grads(lambda teacher, t_enc, on: _anchor(teacher, t_enc, vel=1.0 if on else 0.0))
    _assert_vel_attribution(g)


def test_anchor_z_contrast_has_no_flow_net_gradient():
    g = _diff_grads(lambda teacher, t_enc, on: _anchor(teacher, t_enc, z=1.0 if on else 0.0))
    v = g["model.flow_lm.flow_net.lin.weight"]
    assert v is None or float(v.abs().sum()) == 0.0            # a_z cannot see the flow net (the r8 gap)
    v = g["model.flow_lm.transformer.lin.weight"]
    assert v is not None and float(v.abs().sum()) > 0          # power: the diff really is a_z's gradient


def test_frozen_teacher_gets_no_grads_from_anchor_vel():
    student, enc, teacher, t_enc, batch = _world(perturb=True)
    loss, _ = _run(student, enc, batch, anchor=_anchor(teacher, t_enc, vel=1.0))
    loss.backward()
    assert all(p.grad is None for p in list(teacher.parameters()) + list(t_enc.parameters()))


# --- row isolation --------------------------------------------------------------------------------------------------
def test_anchor_terms_ignore_non_anchor_rows_bit_exactly():
    student, enc, teacher, t_enc, batch = _world(perturb=True)
    anchor = _anchor(teacher, t_enc, z=1.0, eos=1.0, vel=1.0)
    _, m1 = _run(student, enc, batch, anchor=anchor)
    hit = copy.deepcopy(batch)                                 # perturb the donor row (row 0) only
    hit["latents"] = hit["latents"].clone(); hit["latents"][0] += 10.0
    hit["pack"] = {**hit["pack"], "feats": hit["pack"]["feats"].clone()}
    hit["pack"]["feats"][0] += 10.0
    hit["voice"] = hit["voice"].clone(); hit["voice"][0] += 10.0
    _, m2 = _run(student, enc, hit, anchor=anchor)
    for k in ("anchor_vel", "anchor_z", "anchor_eos"):
        assert m2[k] == m1[k], k                               # bit-identical
    miss = copy.deepcopy(batch)                                # power: perturbing an anchor row does move a_vel
    miss["latents"] = miss["latents"].clone(); miss["latents"][1] += 10.0
    _, m3 = _run(student, enc, miss, anchor=anchor)
    assert m3["anchor_vel"] != m1["anchor_vel"]


# --- RNG non-interference and backward compatibility --------------------------------------------------------------
def _snapshot(student, enc, batch, anchor, seed=11):
    total, m = _run(student, enc, batch, anchor=anchor, seed=seed)
    return float(total.detach()), m, torch.rand(4)


def test_vel_zero_is_bit_identical_to_the_pre_r8_anchor_dict():
    student, enc, teacher, t_enc, batch = _world(perturb=True)
    snaps = []
    for anchor in (_anchor(teacher, t_enc, z=0.3, eos=0.2),                    # pre-r8 shape: no vel keys at all
                   _anchor(teacher, t_enc, z=0.3, eos=0.2, vel=0.0),           # explicit off
                   _anchor(teacher, t_enc, z=0.3, eos=0.2, vel=0.0, null=0.0)):
        total, m, post = _snapshot(student, enc, batch, anchor)
        snaps.append((total, m, post))
        assert "anchor_vel" not in m                           # off means the r8 keys are absent, as before r8
    for total, m, post in snaps[1:]:
        assert total == snaps[0][0] and m == snaps[0][1] and torch.equal(post, snaps[0][2])


def test_vel_positive_leaves_native_terms_and_stream_bit_identical():
    student, enc, teacher, t_enc, batch = _world(perturb=True)
    t0, m0, p0 = _snapshot(student, enc, batch, _anchor(teacher, t_enc, z=0.3, eos=0.2, vel=0.0))
    t1, m1, p1 = _snapshot(student, enc, batch, _anchor(teacher, t_enc, z=0.3, eos=0.2, vel=1.7))
    for k in ("flow", "eos", "flow_diag", "anchor_z", "anchor_eos"):
        assert m1[k] == m0[k], k                               # native terms untouched by the velocity draws
    assert torch.equal(p1, p0)                                 # student's stream bit-identical
    assert m1["anchor_vel"] > 0
    assert t1 == pytest.approx(t0 + 1.7 * m1["anchor_vel"], rel=1e-6)
    t2, m2, p2 = _snapshot(student, enc, batch, _anchor(teacher, t_enc, z=0.3, eos=0.2, vel=1.7))
    assert m2["anchor_vel"] == m1["anchor_vel"] and torch.equal(p2, p0)   # deterministic draws


# --- vel_null_prob: unconditional velocity pass ----------------------------------------------------------------------
def _assert_null_applied(recorder):
    assert len(recorder) == 4                                  # student cond, teacher cond, student null, teacher null
    assert recorder[0].tolist() == [True, True, True]
    for rec in recorder[2:]:
        assert rec.tolist() == [True, False, False]            # anchor rows lose their text, donor row untouched


def test_anchor_vel_null_forces_keep_text_off_on_anchor_rows_only():
    recorder = []
    student, enc, teacher, t_enc, batch = _world(perturb=True)
    _, m = _run(student, enc, batch, anchor=_anchor(teacher, t_enc, vel=1.0, null=1.0),
                assemble=_assemble_factory(recorder), text_dropout=0.0)
    _assert_null_applied(recorder)
    assert m["anchor_vel_null"] > 0 and m["anchor_vel_null_rows"] == 2
    assert m["anchor_vel"] > 0                                 # the conditioned term runs too


def test_anchor_vel_null_is_zero_at_identity():
    student, enc, teacher, t_enc, batch = _world(perturb=False)
    _, m = _run(student, enc, batch, anchor=_anchor(teacher, t_enc, vel=1.0, null=1.0))
    assert m["anchor_vel"] == 0.0 and m["anchor_vel_null"] == 0.0


def test_anchor_vel_null_leaves_conditioned_terms_and_stream_bit_identical():
    student, enc, teacher, t_enc, batch = _world(perturb=True)
    _, m0 = _run(student, enc, batch, anchor=_anchor(teacher, t_enc, z=0.3, eos=0.2, vel=1.3, null=0.0))
    p0 = torch.rand(4)
    _, m1 = _run(student, enc, batch, anchor=_anchor(teacher, t_enc, z=0.3, eos=0.2, vel=1.3, null=1.0))
    p1 = torch.rand(4)
    for k in ("flow", "eos", "anchor_z", "anchor_eos", "anchor_vel"):
        assert m1[k] == m0[k], k                               # conditioned velocity drawn before the null draws
    assert torch.equal(p1, p0)
    assert "anchor_vel_null" not in m0 and m1["anchor_vel_null"] > 0


def test_objective_rejects_bad_vel_keys():
    student, enc, teacher, t_enc, batch = _world(perturb=True)
    with pytest.raises(ValueError, match="vel_weight"):
        _run(student, enc, batch, anchor=_anchor(teacher, t_enc, vel=-1.0))
    with pytest.raises(ValueError, match="vel_null_prob"):
        _run(student, enc, batch, anchor=_anchor(teacher, t_enc, vel=1.0, null=1.5))


# --- mutations (monkeypatched; each must break the assertion that guards it) -----------------------------------------
def test_mutation_desynchronised_interpolant_breaks_zero_at_identity(monkeypatch):
    """Mutation: the teacher reads a different interpolant point than the student."""
    def desync(model, t_model, z, tz, normalized, mask, rows, *, noise, t):
        sel = mask & rows[:, None]
        z_s, z_t, x1 = z[sel].float(), tz[sel].float(), normalized[sel].float()
        with torch.no_grad():
            v_t = t_model.flow_lm.flow_net(z_t, t, t, t * x1 + (1 - t) * noise.flip(0))
        v_s = model.flow_lm.flow_net(z_s, t, t, t * x1 + (1 - t) * noise)
        return (v_s - v_t).square().mean(), None
    monkeypatch.setattr(O, "anchor_vel_term", desync)
    student, enc, teacher, t_enc, batch = _world(perturb=False)
    _, m = _run(student, enc, batch, anchor=_anchor(teacher, t_enc, vel=1.0))
    with pytest.raises(AssertionError):
        assert m["anchor_vel"] < 1e-6                          # the identity assertion must catch this


def test_mutation_detaching_student_z_breaks_grad_attribution(monkeypatch):
    """Mutation: .detach() on the student's z inside anchor_vel_term."""
    real = O.anchor_vel_term

    def detached(model, t_model, z, tz, normalized, mask, rows, *, noise, t):
        return real(model, t_model, z.detach(), tz, normalized, mask, rows, noise=noise, t=t)
    monkeypatch.setattr(O, "anchor_vel_term", detached)
    g = _diff_grads(lambda teacher, t_enc, on: _anchor(teacher, t_enc, vel=1.0 if on else 0.0))
    with pytest.raises(AssertionError):
        _assert_vel_attribution(g)                             # enc/transformer grads vanish: must be caught


def test_mutation_ignoring_rows_breaks_row_isolation(monkeypatch):
    """Mutation: the selection ignores `rows` (all valid frames anchor)."""
    student, _, teacher, _, batch = _world(perturb=True)
    torch.manual_seed(3)
    z, tz = torch.randn(B, T, D), torch.randn(B, T, D)
    rows = torch.tensor(ROWS)
    n_all = int(batch["mask"].sum())

    real = O.anchor_vel_term

    def mutated(model, t_model, zz, tt, normalized, mask, rr, *, noise, t):
        return real(model, t_model, zz, tt, normalized, mask, torch.ones_like(rr), noise=noise, t=t)
    # control: the real helper (anchor-sized draws) is insensitive to the donor row
    n_anchor = int((batch["mask"] & rows[:, None]).sum())
    c_noise, c_t = torch.randn(n_anchor, C), torch.rand(n_anchor, 1)
    c1, _ = real(student, teacher, z, tz, batch["latents"], batch["mask"], rows, noise=c_noise, t=c_t)
    z2 = z.clone(); z2[0] += 5.0                               # donor-row perturbation
    c2, _ = real(student, teacher, z2, tz, batch["latents"], batch["mask"], rows, noise=c_noise, t=c_t)
    assert float(c2) == float(c1)
    monkeypatch.setattr(O, "anchor_vel_term", mutated)
    noise, t = torch.randn(n_all, C), torch.rand(n_all, 1)
    term1, _ = mutated(student, teacher, z, tz, batch["latents"], batch["mask"], rows, noise=noise, t=t)
    term2, _ = mutated(student, teacher, z2, tz, batch["latents"], batch["mask"], rows, noise=noise, t=t)
    with pytest.raises(AssertionError):
        assert float(term2) == float(term1)                    # isolation must catch the leak


def _skip_restores_from(monkeypatch, first_skipped):
    real_restore = O.rng_restore
    calls = {"n": 0}

    def skipping(state):
        calls["n"] += 1
        if calls["n"] >= first_skipped:
            return
        return real_restore(state)
    monkeypatch.setattr(O, "rng_restore", skipping)


def test_mutation_drawing_velocity_after_the_restore_shifts_the_stream(monkeypatch):
    """Mutation: velocity draws are not undone (restore calls from the post-draw restore on are skipped:
    1=enc_rng, 2=body_rng, 3=after pre-draw, 4=after post-draw)."""
    student, enc, teacher, t_enc, batch = _world(perturb=True)
    _, _, expected = _snapshot(student, enc, batch, _anchor(teacher, t_enc, vel=1.0))
    _skip_restores_from(monkeypatch, 4)
    _, _, post = _snapshot(student, enc, batch, _anchor(teacher, t_enc, vel=1.0))
    with pytest.raises(AssertionError):
        assert torch.equal(post, expected)


def test_mutation_removing_the_after_restore_shifts_the_stream(monkeypatch):
    """Mutation: rng_restore(after) removed entirely (every restore from the pre-draw one on is skipped)."""
    student, enc, teacher, t_enc, batch = _world(perturb=True)
    _, _, expected = _snapshot(student, enc, batch, _anchor(teacher, t_enc, vel=1.0))
    _skip_restores_from(monkeypatch, 3)
    _, _, post = _snapshot(student, enc, batch, _anchor(teacher, t_enc, vel=0.0))
    with pytest.raises(AssertionError):
        assert torch.equal(post, expected)


def test_mutation_not_forcing_keep_text_off_breaks_the_null_pass():
    """Mutation: assemble never drops the text (the keep_text=False forcing is undone inside it)."""
    recorder = []
    base = _assemble_factory()

    def mutated(fl, history, text_emb, lens, voice, vframes, keep_text, keep_voice):
        used = torch.ones_like(keep_text)                      # what assemble actually uses under the mutation
        recorder.append(used)
        return base(fl, history, text_emb, lens, voice, vframes, used, keep_voice)
    student, enc, teacher, t_enc, batch = _world(perturb=True)
    _run(student, enc, batch, anchor=_anchor(teacher, t_enc, vel=1.0, null=1.0), assemble=mutated, text_dropout=0.0)
    with pytest.raises(AssertionError):
        _assert_null_applied(recorder)


# --- CLI --------------------------------------------------------------------------------------------------------------
REQUIRED = ["--parent", "p", "--model-dir", "m", "--pocket-root", "r", "--donor-manifest", "d",
            "--donor-dev-manifest", "dd", "--donor-language", "fr", "--replay-manifest", "rp",
            "--replay-dev-manifest", "rd", "--out", "o", "--scope", "joint"]


def _argv(tmp_path, *extra):
    return ["--parent", str(tmp_path / "p" / "x.pt"), "--model-dir", "m", "--pocket-root", "r",
            "--donor-manifest", "d", "--donor-dev-manifest", "dd", "--donor-language", "fr",
            "--replay-manifest", "rp", "--replay-dev-manifest", "rd", "--out", str(tmp_path / "o"),
            "--scope", "joint", "--device", "cpu", *extra]


def test_cli_anchor_vel_defaults_off_and_is_resume_locked():
    a = A3.parse(REQUIRED)
    assert a.anchor_vel_weight == 0.0 and a.anchor_vel_null_prob == 0.0
    assert "anchor_vel_weight" in A3.RESUME_LOCKED and "anchor_vel_null_prob" in A3.RESUME_LOCKED
    assert A3.locked_options(a)["anchor_vel_weight"] == 0.0
    a = A3.parse(REQUIRED + ["--anchor-vel-weight", "1.5", "--anchor-vel-null-prob", "0.25"])
    assert a.anchor_vel_weight == 1.5 and a.anchor_vel_null_prob == 0.25
    assert A3.locked_options(a)["anchor_vel_null_prob"] == 0.25


def test_pre_r8_checkpoint_options_read_the_vel_keys_as_off():
    stored = A3.locked_options(A3.parse(REQUIRED))
    del stored["anchor_vel_weight"], stored["anchor_vel_null_prob"]      # a pre-r8 checkpoint's record
    assert A3.options_diff(stored, A3.parse(REQUIRED)) == {}
    diff = A3.options_diff(stored, A3.parse(REQUIRED + ["--anchor-vel-weight", "0.5"]))
    assert diff["anchor_vel_weight"] == (0.0, 0.5)


def test_cli_refuses_negative_vel_weight(tmp_path):
    with pytest.raises(SystemExit, match="anchor-vel-weight"):
        A3.main(_argv(tmp_path, "--anchor-vel-weight=-0.5"))


def test_cli_refuses_vel_without_replay_rows(tmp_path):
    with pytest.raises(SystemExit, match="replay rows"):
        A3.main(_argv(tmp_path, "--anchor-vel-weight", "1.0", "--donor-share", "1.0"))
    with pytest.raises(SystemExit, match="donor-share must be in"):
        A3.main(_argv(tmp_path, "--anchor-vel-weight", "1.0", "--donor-share", "1.5"))


def test_cli_refuses_null_prob_without_vel_or_out_of_range(tmp_path):
    with pytest.raises(SystemExit, match="anchor-vel-null-prob"):
        A3.main(_argv(tmp_path, "--anchor-vel-null-prob", "0.5"))
    with pytest.raises(SystemExit, match="anchor-vel-null-prob"):
        A3.main(_argv(tmp_path, "--anchor-vel-weight", "1.0", "--anchor-vel-null-prob", "1.5"))
    with pytest.raises(SystemExit, match="anchor-vel-null-prob"):
        A3.main(_argv(tmp_path, "--anchor-vel-weight", "1.0", "--anchor-vel-null-prob=-0.1"))

===== FILE 3 impl report: reviews/20261217_r8impl/REPORT.md =====
# r8 anchor-velocity trainer change — implementation report (2026-12-17)

Status: **implemented and unit-tested; NOT independently reviewed, NOT deployed, NOT queued.**
No training run was executed. No trainer-revision registry / audit ledger edit was made (coordinator,
after the Neon/Muse implementation review). Worker deployed trees were not modified; tests ran on a
labelled staging copy only.

Spec: `reviews/20261217_neon7/NEON_RAW7_20261217.txt` Q4. Files changed (local checkout, uncommitted):

| file | sha256 (final) | pre-change sha256 |
|---|---|---|
| `upbn/objective3.py` | `d9810c57a5fed8ae5afc15a817ac377ed52c34637be98190083c11cbc1ba5bb8` | `615d5e46fdf5dce53d87bcb3bea3ea847fe30d3c480677415db2a73cf38ca0c8` |
| `upbn/acquire3.py` | `cc6f8161003b215857a53d85ab1c53fc89b2aa7c5aebeb489bd650f5ec987097` | `232add332ae6b7893bc95c94b2849c60e26043cbd4500a591e8e9f7bd1403963` |
| `tests/test_anchor_vel.py` (new, 490 lines) | `b3ade705753c10b6084ae8ec0a228b8b4bf3ef55e750d70881479217047c53ee` | — |

Both DGX staging copies
(`grad_audit_phaseA2_20261217/upbn/`) still hash to the pre-change values after this work (deployed
trees untouched, verified by sha256sum at the end).

## Diff summary

### `upbn/objective3.py`
- `anchor_vel_term(model, t_model, z, tz, normalized, mask, rows, *, noise, t)` at **objective3.py:253**,
  immediately below `anchor_terms`. Selection `mask & rows[:, None]`; `x_t = t*x1 + (1-t)*noise`;
  student `model.flow_lm.flow_net(z_sel, t, t, x_t)`; teacher under `no_grad` on `tz`, same `x_t`.
  Returns `(term, rel)`, `rel = term / mean(v_teacher^2)`, `None` when the denominator is exactly 0 or
  the selection is empty (empty → `(z.new_zeros(()), None)`).
- `native_loss3` anchor block (**objective3.py:166-236**): optional `vel_weight` / `vel_null_prob`
  from the anchor dict via `.get(..., 0.0)` (pre-r8 dicts unchanged), validated (`ValueError` on
  negative/non-finite weight or prob outside [0,1]) before any RNG snapshot is consumed.
  Velocity noise/time (and the null-row draw + its noise/time) are drawn bracketed by
  `rng_restore(after)` … `rng_restore(after)`; the `vel_weight == 0` path restores `after` exactly as
  pre-r8. EOS anchor term now guarded by `anchor.get("eos_weight", 0.0) > 0`, mirroring the existing
  `z_weight > 0` discipline. When `vel_weight > 0`: `total += vel_weight * a_vel` and metrics
  `anchor_vel`, `anchor_vel_ratio` (= a_vel/flow, 0.0 on zero denom), `anchor_vel_weighted_ratio`,
  `anchor_vel_rel` (None on zero teacher velocity). When `vel_weight == 0` **no r8 keys are added**,
  so the returned dict is key-identical to pre-r8.
- `vel_null_prob > 0` (proper implementation, not a stub): the null-row subset is drawn inside the
  pre-restore block; a second student+teacher pair of passes runs with `keep_text` forced False on
  exactly those rows (`keep_voice` unchanged), both starting from `body_rng` so backbone draws match
  the conditioned passes; metric `anchor_vel_null` (+ ratio/rel/row-count), weighted by `vel_weight`.
  Text embeddings are reused from the conditioned pass — exact, because `assemble`
  (`upbn/train.py:214-225`) writes no text token for a dropped row (`t_len = 0`), so the embedding
  content cannot affect those rows. Cost is paid only when `vel_null_prob > 0` and at least one row
  is drawn. z/EOS anchors remain conditioned-only; the guided combination itself is still not anchored
  (docstring LIMIT updated accordingly).

### `upbn/acquire3.py`
- CLI: `--anchor-vel-weight` (default 0.0) at **acquire3.py:127**, `--anchor-vel-null-prob`
  (default 0.0) at **acquire3.py:130**.
- Validation (**acquire3.py:418-425**, before checkpoint loading): weights finite and ≥ 0;
  `0 ≤ vel_null_prob ≤ 1`; `vel_null_prob > 0` requires `vel_weight > 0`. `use_anchor` now includes
  `vel_weight > 0`, so the existing replay-row refusals apply unchanged (`donor_share` outside [0,1]
  refused; `round(batch_size*donor_share) >= batch_size` refused — new tests cover both).
- Resume contract: both keys added to `RESUME_LOCKED`; `options_diff` (**acquire3.py:389**) reads a
  missing r8 key in a pre-r8 checkpoint as `0.0` (`ANCHOR_VEL_KEYS`, acquire3.py:63), so pre-r8
  checkpoints resume with vel off, and resuming a vel run with a different weight is refused.
- Teacher dict carries `vel_weight`/`vel_null_prob` (**acquire3.py:589**); frozen-teacher assert added
  (**acquire3.py:581-582**). **Deviation from Neon Q4's literal ".eval()" wording, deliberate:** the
  teacher stays in `train()` mode (pre-existing design) because frozen = `requires_grad_(False)` +
  `no_grad` passes, while train mode is what lets the teacher take the student's dropout draws
  (`enc_rng`/`body_rng` restores) and keeps the anchor exactly zero at the fork — `eval()` would
  disable teacher dropout and silently break fork identity (guarded by
  `test_anchor_is_zero_against_an_identical_parent_and_positive_after_a_change` in test_objective3,
  which passes). Recorded in a code comment at the site.
- Anchor rows verified (**acquire3.py:782-787** comment): marked **by position** in the mixed main
  batch — `anchor_rows = arange(batch_size) >= n_donor`, batch built donor-first then replay
  (`rows = [donor…] + [replay…]`, acquire3.py:832 area). There is no per-row manifest flag; a mixed
  replay-manifest row is an anchor row iff drawn from the replay pool into the tail positions.
  The step-0 calibration record now also carries `anchor_vel*` fields (via `.get`, absent when off).
- Run-config records `anchor_vel_pass` / `anchor_vel_null_pass` when on; the pre-existing
  `anchor_cfg_limitation` string was reworded (no consumer parses it — grepped `experiments/`,
  `scripts/`, `tests/`).

### Design deviations / decisions for the reviewer
1. **Velocity draws** are bracketed `rng_restore(after)` → draw → `rng_restore(after)`, i.e. drawn
   from the pre-teacher snapshot itself rather than from the post-teacher stream. The guarantee the
   spec cares about (student stream and native flow/EOS bit-identical, vel on or off) is identical,
   and the draws do not depend on how much RNG the teacher pass consumed.
2. **`rel` zero-denominator → `None`** (then `anchor_vel_rel: None` in metrics), following the
   existing `flow_distill: None` diagnostic convention rather than `anchor_terms`' clamped scale,
   where a clamp would manufacture a huge finite ratio from an exact zero.
3. **`RECIPE_REVISION` left at 3** (revision-6 terms set the precedent of guarding resume instead of
   bumping). Coordinator to confirm whether r8 should bump it.
4. `anchor_eos_weighted_ratio` now reads `anchor.get("eos_weight", 0.0)` (identical value for every
   existing caller, which always sets the key) so the new `> 0` guard cannot KeyError on a dict
   without the key.

A bug was caught in self-review of the first draft (the unconditional `rng_restore(after)` after the
teacher pass had been dropped on the `vel_weight == 0` path) and fixed before the first test run
(`else: rng_restore(after)`); the bit-identity tests below guard exactly that path.

## Test evidence (where run, exact counts)

Staging copy `~/fable-upb-staging/r8test_20261217/` on dgx (worker 1, spark-950f): full `upbn/`
rsync + the four test files; hashes on the worker verified identical to local. Run via
`~/fable-upb-staging/cpu.sh` (CUDA hidden, memory-capped) with `UPB_MODEL_TESTS=1`,
`PYTHONPATH=<staging>`, `python -m pytest -q -p no:cacheprovider`. No torch test was run on the
development machine. **No GPU was used.**

| suite | result |
|---|---|
| `tests/test_anchor_vel.py` (new) | **27 passed** |
| `tests/test_anchor_eos28.py` + `tests/test_objective6.py` | **31 passed** |
| `tests/test_objective3.py` | **34 passed** |
| all four together | **92 passed**, 1 warning (pre-existing style `float(tensor-with-grad)` in a mutation test) |

Backward compatibility evidence: the unchanged pre-existing suites pass, including
`test_anchor_does_not_shift_the_training_random_stream` and
`test_flag_off_is_numerically_unchanged_at_the_loss_dict_level` (test_objective3 / test_anchor_eos28);
new `test_vel_zero_is_bit_identical_to_the_pre_r8_anchor_dict` compares total, the **full** metrics
dict, and the post-call RNG draw across (a) a pre-r8-shaped anchor dict (no vel keys), (b) explicit
`vel_weight=0.0`, (c) both keys 0.0 — bit-identical. `test_vel_positive_…` shows native
flow/eos/anchor_z/anchor_eos and the post-call stream bit-identical with vel on, and
`total = base + vel_weight * anchor_vel`.

Coverage in `test_anchor_vel.py`: zero-at-identity (helper: term < 1e-6, zero grads; integration:
`anchor_vel == 0` with dropouts on); `rel` recomputed independently; zero-teacher-velocity → `rel is
None`; empty selection; grad attribution by on-minus-off diff on identical seeded copies (enc,
transformer, out_norm, z_proj, flow_net nonzero; out_eos exactly zero; a_z contrast zero on flow_net);
frozen teacher grads None; row isolation bit-exact incl. power check; null pass (keep_text recorder:
anchor rows False, donor row untouched; zero at identity; conditioned terms/stream bit-identical);
objective-level `ValueError`s; CLI defaults/resume-lock, pre-r8 options compat, negative weight,
`donor_share ≥ 1` / out-of-range refusals, null-prob refusals.

### Mutation outcomes (monkeypatched in-test; each must be caught — all were)
| mutation | guarding assertion | outcome |
|---|---|---|
| teacher reads a flipped-noise interpolant (desync noise/t) | zero-at-identity | `anchor_vel > 0` at identity → assertion raised as required |
| `.detach()` on student z in `anchor_vel_term` | grad attribution | enc/transformer diffs vanish → assertion raised |
| selection ignores `rows` | row isolation (helper level, with real-helper control) | donor-row perturbation moves the term → assertion raised |
| post-draw `rng_restore(after)` skipped (draw after restore) | stream bit-identity | post-call draw differs → assertion raised |
| all `after` restores skipped (restore removed) | stream bit-identity (vel=0 path) | post-call draw differs → assertion raised |
| assemble never drops text (null forcing undone) | null-pass recorder | recorder shows all-True → assertion raised |

(Mutation tests pass by demonstrating the assertion fires under the mutation; the unmutated
counterparts pass normally in the same file.)

## Smoke command for the coordinator (6-step GPU, after independent review + symmetric deployment)

Placeholders are worker-local paths (parent = the DE@500 checkpoint, ES donor = the matched s11
screen's manifests/flags; keep every other flag identical to the matched control):

```bash
python3 upbn/acquire3.py \
  --parent <DE500_CKPT> --parent-weights ema \
  --model-dir <MODEL_DIR> --pocket-root <POCKET_ROOT> \
  --donor-manifest <ES_MANIFEST> --donor-dev-manifest <ES_DEV_MANIFEST> --donor-language es \
  --replay-manifest <REPLAY_MANIFEST> --replay-dev-manifest <REPLAY_DEV_MANIFEST> \
  --replay-languages <S11_REPLAY_LANGS> \
  --out <SMOKE_OUT> --scope joint --steps 6 \
  --anchor-vel-weight 1.0 --anchor-eos-weight <SECTION28_LAMBDA> \
  [--anchor-vel-null-prob 0.2] \
  <... all other s11-matched flags unchanged ...>
```

Inspect (exit 0 is not a pass): `train_telemetry.jsonl` — step-0/1 `anchor_vel` ≈ 0 at the fork and
finite thereafter; `anchor_vel_weighted_ratio` in the Neon-suggested [0.1, 2.0] band (calibrate
`--anchor-vel-weight` from this before any 500-step screen); `grad_norm_by_group` shows flow_net
participation; no NaN; wall-time overhead vs the matched control < 40%; parent checkpoint sha256
unchanged; `anchor_calibration.json` carries the vel fields. GPU run itself goes through the queue /
budget guard per `docs/dgx.md` — not launched by this subagent.

## NOT verified
- Real pocket-tts `flow_net` argument shapes/devices beyond the `flow_diag_frames` pattern the helper
  copies (tests use toy fakes on CPU); CUDA RNG behaviour (all runs CPU via cpu.sh); VRAM and
  wall-time overhead; any training efficacy / retention claim (no GPU run).
- `acquire3.main()` end-to-end past early validation (no training executed; CLI refusals tested at
  the validation point only, resume tested at `options_diff` level only).
- `train3.py`'s anchor-less `native_loss3` call and `eval_terms` — covered only by inspection
  (anchor=None path untouched) plus the passing suites.
- Symmetric deployment to both workers (deliberately not done; coordinator step).
  `docs/RESEARCH_TOOLS.md` documentation update (that file currently carries unrelated uncommitted
  changes from another session; not touched here — coordinator to fold in).
- Whether `RECIPE_REVISION` should bump for r8 (decision left to coordinator/reviewer).


END OF INPUT
