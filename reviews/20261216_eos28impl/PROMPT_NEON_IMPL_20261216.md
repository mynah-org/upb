# UPB — Neon High independent IMPLEMENTATION REVIEW (2026-12-16, read-only)

You are the independent reviewer (not approver) of a trainer change. Read-only: do not edit, execute, launch, or grant GO. First line: confirm the END OF INPUT marker and file count. Classify findings BLOCKING / NON-BLOCKING / QUESTION, each with file:line evidence. End with a verdict: READY-FOR-SMOKE or NOT-READY with the blocking list.

Change under review: Section 28 ANCHOR-EOS option in the UPB acquisition trainer. The core anchor plumbing pre-existed (--anchor-z-weight/--anchor-eos-weight, frozen parent teacher, replay-rows mask, RNG-snapshot-restored teacher pass in native_loss3). This change adds: negative-weight refusal, config limitation keys, anchor_eos_ratio telemetry, and a step-0 calibration record. Tests: tests/test_anchor_eos28.py (8 tests; flag-off bit-equivalence through native_loss3 with fakes; anchor_terms math). Full local suites test_objective3/test_objective6 pass (63 total with new).

Review questions:
R1. Flag-off equivalence: with both anchor weights 0 (or anchor=None), is the training loss/telemetry truly unchanged vs pre-change code? Any path where the new calibration block consumes RNG draws or sampler state on a fresh anchored run?
R2. Rows semantics: anchor acts on replay rows (arange >= n_donor). Is that the correct population for section 28 (replay-only anchoring), and is the donor_share guard sufficient?
R3. Teacher pass: same dropout draws as student (RNG snapshot/restore), no gradient into teacher, student stream untouched — verify in code.
R4. Calibration record: step-0 anchored pass over first replay rows with all-True rows mask — side effects (sampler, RNG, telemetry interleaving)? Is the recorded ratio meaningful given student==parent at fork (~0)? Is early-step telemetry (steps<=10 every step) sufficient to pick lambda by the stated rule (lambda * anchor_eos_ratio ~ 0.1-0.3)?
R5. Resume safety: weights in RESUME_LOCKED; calibration skipped on resume — any resume inconsistency?
R6. Any other correctness risk (device/dtype, empty rows, chunking, config recording) before a 6-step smoke and a 2000-step matched arm?

END OF INPUT MARKER AT THE VERY END. Confirm in line 1.

===== FILE 1: docs/SUPERVISED_TRACK.md section 28 =====
## 28. Stage B (training-side EOS): parent-anchored EOS-logit matching (PREREGISTERED 2026-12-16, HELD)

Design source: Neon co-investigator consultation 2026-12-16
(`reviews/20261216_eos28/`, ranking (a)>(b)>(c)>(d) adopted in reconciliation).
Launch order is binding: BB0/BB1/BB2 grafts + guided-logit TF audit read out
FIRST; trainer implementation with pure tests + independent source review
(REVIEW_POLICY) before any training entry; one 6-step smoke read before the arm.

- **Arm ANCHOR-EOS (first matched training arm):** B3 recipe exactly
  (parent W2, donor share 0.25 replay mix, seed 11, LR/steps as B3) PLUS one
  added term: on replay batches only, match the child's conditional EOS logit
  trace to the frozen parent's on the same inputs (same dropout mask; if the
  trainer's CFG/text-voice dropout pass exists, anchor BOTH conditioned and
  unconditioned passes so `l_uncond` cannot drift up and defeat `l_guided`).
  `λ` fixed by a stated calibration at the smoke: anchor loss ≈10–30% of the
  native EOS BCE at step 0, recorded; no mid-run tuning. Checkpoints
  500/2000 (4000 only if gates pass at 2000 and a separate decision is recorded).
- **Matched control:** B3 seed-11 existing checkpoints (500/2000/4000 exist;
  no retrain). Same panels/seeds for scoring.
- **Acceptance gates (all required):** (i) PV500 calibrated caps vs W2:
  Δcaps ≤ +2 AND material drop vs B3@500 (10 caps); (ii) FR guard: ΔPER vs
  CTRL@2000 within +0.01 (paired CI); (iii) PV@2000 macro-PER regression
  guard: CI upper ≤ +0.015 vs W2 (the §22 retention bound) — a guard, NOT a
  PV4000 rescue proof; (iv) TF anchor success measured: paired end-margin
  |Δ| < 0.05 vs parent on GT for cond (and guided once the audit exists).
- **Falsifier (Neon):** TF drift eliminated per (iv) yet gate (i) fails, or
  (i) passes only by regressing (ii)/(iii) → TF-visible EOS-calibration drift
  refuted as the PV500-cap cause; pivot to free-running trajectory dynamics
  (prefix-rollout / stretch), no λ escalation. If TF drift is NOT reduced,
  the arm is INCONCLUSIVE (under-weighted/conflicted), not a refutation.
- **Budget:** implementation + smoke ≈0.3 GPU-h; arm to 2000 steps ≈2–3 GPU-h
  (estimate from B3 realised rates, re-read guard before queueing). PV4000
  interior failure stays a separate localisation question (guided-TF on
  B3@4000) — no 4000-step arm is authorised by this section.
- **Rejected first arms (recorded):** (b) terminal-margin hinge (blunt,
  can raise global bias → premature crossings/tail deletions); (c) EOS-bias
  fine-tune (symptomatic; S1/S2 falsified head locus); (d) duration/stretch
  penalty (ill-posed under teacher-forced flow-matching without rollouts).

===== FILE 2: upbn/objective3.py lines 93-185 (_eos_loss, native_loss3 anchor, anchor_terms) =====
def _eos_loss(fl, z: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    shifted = torch.cat([mask[:, :1], mask[:, :-1]], dim=1)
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
    probabilities are non-zero.

    The anchor (docs/SUPERVISED_TRACK.md section 28, ANCHOR-EOS) runs the frozen parent on the SAME inputs and the
    SAME dropout draws (the teacher pass restores both RNG snapshots, so it never shifts the student's stream) and
    adds z_weight * anchor_z + eos_weight * anchor_eos on the selected rows only; either weight may be 0 (EOS-only
    anchoring leaves the z term computed but unweighted). LIMIT: there is no separate unconditional/CFG pass in this
    trainer -- `force_null` exists here but no training caller uses it, and the serving-time guided combination
    (cfg in experiments/nc1/run.sh generation) is NOT anchored; only the single conditioned pass, with its per-row
    random text/voice dropouts shared with the teacher, is matched. With the anchor active the metrics carry
    `anchor_eos_ratio` = anchor_eos / (eos_weight * eos), the section-28 lambda-calibration audit ratio (0 when the
    denominator is 0); with no anchor the returned dict and total are exactly as before."""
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
    z = _backbone_z(fl, x, prefix, T)
    mask = batch["mask"]
    eos_loss, eos_logits = _eos_loss(fl, z, mask)
    sel_z, target = z[mask].float(), normalized[mask].float()
    if fbm > 1:
        sel_z, target = sel_z.repeat(fbm, 1), target.repeat(fbm, 1)
    vec, metrics, _ = model.flow.loss(partial(fl.flow_net, sel_z), torch.randn_like(target), target)
    flow_loss = vec.mean()
    total = flow_loss + eos_weight * eos_loss
    dim = target.shape[-1]
    out = {"flow": float(flow_loss.detach()), "eos": float(eos_loss.detach()),
           "flow_diag": float(metrics["flow_diag"].detach()) / dim,
           "flow_distill": float(metrics["flow_distill"].detach()) / dim if "flow_distill" in metrics else None,
           "dropped_text": int((~keep_text).sum()), "dropped_voice": int((~keep_voice).sum())}
    if anchor is not None and bool(anchor["rows"].any()):
        after = rng_snapshot(normalized.device)
        with torch.no_grad():
            rng_restore(enc_rng)                               # the frozen encoder sees the same dropout draws
            t_emb = anchor["enc"](batch["pack"])
            rng_restore(body_rng)                              # and the same draws in the backbone, if it has any
            tx, tprefix = assemble(anchor["model"].flow_lm, history, t_emb, lens, voice, vframes, keep_text, keep_voice)
            tz = _backbone_z(anchor["model"].flow_lm, tx, tprefix, T)
            t_logits = anchor["model"].flow_lm.out_eos(tz).squeeze(-1)
        rng_restore(after)
        a_z, a_eos = anchor_terms(z, tz, eos_logits, t_logits, mask, anchor["rows"].to(mask.device))
        total = total + anchor["z_weight"] * a_z + anchor["eos_weight"] * a_eos
        denom = eos_weight * float(eos_loss.detach())          # section 28: ratio of the anchor EOS term to the weighted native EOS BCE
        out.update({"anchor_z": float(a_z.detach()), "anchor_eos": float(a_eos.detach()),
                    "anchor_eos_ratio": float(a_eos.detach()) / denom if denom > 0 else 0.0})
    out["total"] = float(total.detach())
    return total, out


def anchor_terms(z, tz, eos_logits, t_logits, mask, rows):
    """Mean squared distance to the frozen parent on the valid audio frames of the selected rows: conditioning
    vector (per dimension, relative to the parent's mean square so the weight is scale-free) and EOS logit
    (every slot that carries an EOS target, i.e. the valid frames and the terminal slot). The two terms are
    independent: with z_weight = 0 (section 28 EOS-only anchoring) the EOS term above is unchanged by any z
    distance, and slots outside the selected rows or outside the shifted EOS mask contribute nothing."""
    m = (mask & rows[:, None]).unsqueeze(-1).float()
    n = m.sum().clamp_min(1)
    scale = (tz.float().square().mean(-1, keepdim=True) * m).sum() / n
    a_z = ((z.float() - tz.float()).square().mean(-1, keepdim=True) * m).sum() / n / scale.clamp_min(1e-8)
    shifted = torch.cat([mask[:, :1], mask[:, :-1]], dim=1)
    e = (shifted & rows[:, None]).float()

===== FILE 3: upbn/acquire3.py lines 100-125 + 395-410 (flags, guards) =====
    p.add_argument("--contrast-batch", type=int, default=4)
    p.add_argument("--twin-pairs", default="q:k,ħ:h,ðˤ:ð,zˤ:z,tˤ:t,sˤ:s,rˤ:r")
    p.add_argument("--twin-weight", type=float, default=0.0)
    p.add_argument("--twin-margin", type=float, default=0.05)
    p.add_argument("--twin-frame-frac", type=float, default=0.0, help="0 = every frame; else the top share per row")
    p.add_argument("--twin-detach", action="store_true",
                   help="revision 6: the twin text's error is a constant of the hinge (it cannot be met by degrading the plain twin)")
    p.add_argument("--twin-keep-weight", type=float, default=0.0,
                   help="revision 6: weight of the local anchor of the twin text's conditioning vectors to the stage-start model")
    p.add_argument("--retain-pairs", default="",
                   help="revision 6: PLAIN:ACQUIRED pairs of capabilities acquired before this stage (z:zˤ,...); rows holding the plain "
                        "segment are read with it replaced and anchored to the stage-start model")
    p.add_argument("--retain-weight", type=float, default=0.0)
    p.add_argument("--retain-frame-frac", type=float, default=0.25)
    p.add_argument("--anchor-z-weight", type=float, default=0.0,
                   help="weight of the parent anchor on the conditioning vector z, replay rows (0 = off); section-28 runs leave it 0 unless stated")
    p.add_argument("--anchor-eos-weight", type=float, default=0.0,
                   help="section 28 ANCHOR-EOS: weight lambda of EOS-logit matching to the frozen parent on replay rows, same dropout draws (0 = off); "
                        "conditioned pass only -- no unconditional/CFG pass exists in training, so the serving guided combination is not anchored")
    p.add_argument("--history-noise", type=float, default=0.0, help="std of noise on the teacher-forced history (normalised latents)")
    p.add_argument("--flow-batch-multiplier", type=int, default=1)
    p.add_argument("--text-dropout", type=float, default=0.2)
    p.add_argument("--voice-dropout", type=float, default=0.2)
    p.add_argument("--donor-voice-dropout", type=float, default=-1.0,
                   help="voice dropout of donor rows, in the main batch, in the contrast pass and in the retention pass; "
                        "negative = same as --voice-dropout (replay rows always use --voice-dropout)")
        raise SystemExit("the output directory must not be inside the parent's run directory")
    selective, frozen = module_list(a.selective_modules), module_list(a.freeze_modules)
    if a.scope != "selective" and (a.selective_layers or a.selective_modules != "out_eos"):
        raise SystemExit("--selective-layers / --selective-modules need --scope selective")
    if a.scope != "joint" and frozen:
        raise SystemExit("--freeze-modules needs --scope joint")
    if a.anchor_z_weight < 0 or a.anchor_eos_weight < 0:
        raise SystemExit("--anchor-z-weight and --anchor-eos-weight must be >= 0 (0 = off)")
    use_anchor = a.anchor_z_weight > 0 or a.anchor_eos_weight > 0
    if use_anchor and int(round(a.batch_size * a.donor_share)) >= a.batch_size:
        raise SystemExit("the anchor acts on replay rows: --donor-share leaves none in the batch")
    if a.twin_keep_weight < 0 or a.retain_weight < 0:
        raise SystemExit("--twin-keep-weight and --retain-weight must be >= 0")
    if (a.retain_weight > 0) != bool(a.retain_pairs.strip()):
        raise SystemExit("--retain-weight and --retain-pairs go together")
    if (a.twin_detach or a.twin_keep_weight > 0) and not (a.twin_weight > 0 and a.donor_share > 0):

===== FILE 4: upbn/acquire3.py lines 540-560 + 660-680 (teacher build, config keys) =====
    if use_teacher:
        pck = ck if not a.resume else torch.load(a.parent, map_location="cpu", weights_only=False)
        t_model_state, t_cpe_state = weights_of(pck, a.parent_weights)
        t_model = copy.deepcopy(model)
        t_model.load_state_dict(t_model_state, strict=True)
        t_enc = fresh_encoder(pck["cpe_config"], t_cpe_state).to(device)
        if a.donor_language not in t_enc.cfg.languages:
            t_enc.add_language(a.donor_language, init_from=init or None, profile=profile)
        if a.atomic_add_donor_segments:                        # same ids as the student; rows = the parent's <unk>: the teacher's function is the parent's
            t_enc.add_segments([k for k in enc.cfg.atomic_vocab if k not in t_enc.seg_to_id])
        if list(t_enc.cfg.atomic_vocab) != list(enc.cfg.atomic_vocab):      # always: a teacher with other ids would be read with the student's
            raise SystemExit("anchor teacher and student disagree on the atomic vocabulary")
        if list(t_enc.cfg.languages) != list(enc.cfg.languages):
            raise SystemExit("anchor teacher and student disagree on the language list")
        for p in list(t_model.parameters()) + list(t_enc.parameters()):
            p.requires_grad_(False)
        t_model.train(); t_enc.train()          # train mode: the frozen encoder must take the student's dropout draws
        teacher = {"model": t_model, "enc": t_enc, "z_weight": a.anchor_z_weight, "eos_weight": a.anchor_eos_weight}
        del pck

    from pocket_tts.data.audio_utils import convert_audio
        "dropped_prompt": [d1, d2, d3, d4], "donor_rows_per_step": n_donor, "replay_rows_per_step": a.batch_size - n_donor,
        "replay_rows_by_language": {lg: sum(str(r.get("language")) == lg for r in replay)
                                    for lg in sorted({str(r.get("language")) for r in replay})},
        "layers_trained": layers_trained, "modules_trained": selective if a.scope == "selective" else None,
        "modules_frozen": frozen, "trainable_backbone_parameters": sum(p.numel() for p in backbone),
        "trainable_by_group": {g: sum(p.numel() for k, p in named.items() if O.group_of(k) == g)
                               for g in sorted({O.group_of(k) for k in named})},
        "trainable_encoder_parameters": sum(p.numel() for p in encoder_params), "featurization": feat,
        "languages": list(enc.cfg.languages), "twin_pairs": pairs,
        **({"retain_pairs_parsed": retain_pairs, "retain_rows": len(retain_rows)} if a.retain_weight > 0 else {}),
        **({"anchor_eos_pass": "conditioned_pass_only",
            "anchor_cfg_limitation": "no unconditional/CFG pass exists in this trainer; the serving-time guided "
                                     "combination (cfg) is not anchored (section 28)"} if a.anchor_eos_weight > 0 else {}),
        "manifests_sha256": {str(p): T.sha256(p) for p in (a.donor_manifest, a.donor_dev_manifest, a.replay_manifest, a.replay_dev_manifest)},
    })
    write_json(a.out / "config.json", config)
    t0 = time.time()

    clip_stats = ClipStats(a.clip)

    def draw(name: str, pool: list[int], n: int) -> list[int]:

===== FILE 5: upbn/acquire3.py lines 740-800 (calibration block + anchored step) =====
    replay_by_lang: dict[str, list[int]] = {}
    for i, it in enumerate(replay):
        replay_by_lang.setdefault(str(it.get("language")), []).append(i)
    replay_langs_sorted = sorted(replay_by_lang)
    clip_stats.load(clip_state)
    anchor_rows = torch.arange(a.batch_size) >= n_donor          # the replay rows of the main batch
    vd_rows = None
    if contrast_vd != a.voice_dropout:
        vd_rows = torch.where(anchor_rows, torch.tensor(a.voice_dropout), torch.tensor(contrast_vd))
    anchor_calibration = None
    if use_anchor and step == 0 and not a.resume and replay:     # section 28: the step-0 calibration record (audit only; lambda is never tuned here)
        chunk = replay[:a.batch_size]                            # deterministic first replay rows: no sampler draw is consumed
        st, fr = O.rng_snapshot(device), T.flow_rng_state(model)
        _, cm = O.native_loss3(model, enc, T.collate(chunk, device), assemble=T.assemble, text_dropout=a.text_dropout,
                               voice_dropout=a.voice_dropout, fbm=a.flow_batch_multiplier, eos_weight=a.eos_weight,
                               history_noise=a.history_noise,
                               anchor={**teacher, "rows": torch.ones(len(chunk), dtype=torch.bool)})
        O.rng_restore(st); T.set_flow_rng_state(model, fr)       # the training (and flow) streams continue untouched
        anchor_calibration = {"step": 0, "anchor_z": cm.get("anchor_z"), "anchor_eos": cm.get("anchor_eos"),
                              "eos": cm["eos"], "anchor_eos_ratio": cm.get("anchor_eos_ratio"),
                              "anchor_eos_weight": a.anchor_eos_weight, "anchor_z_weight": a.anchor_z_weight,
                              "eos_weight": a.eos_weight, "rows": "first replay rows, all anchored",
                              "note": "at the fork the student equals the parent, so the anchor terms are ~0 by "
                                      "construction; read lambda calibration (anchor_eos_ratio ~0.1-0.3) from the "
                                      "early-step telemetry of the smoke, not from this record alone"}
        with (a.out / "train_telemetry.jsonl").open("a") as f:
            f.write(json.dumps({**anchor_calibration, "calibration": True, "elapsed_s": time.time() - t0}) + "\n")

    def draw_replay(n: int) -> list[int]:
        if not a.replay_stratified:
            return draw("replay", replay_idx, n)
        out: list[int] = []
        for li in draw("replay_languages", list(range(len(replay_langs_sorted))), n):
            out.extend(draw(f"replay:{replay_langs_sorted[li]}", replay_by_lang[replay_langs_sorted[li]], 1))
        return out

    while step < last_step:
        step += 1
        if "backbone" in by_name:
            by_name["backbone"]["lr"] = a.lr_backbone * T.lr_factor(step, a.steps, a.warmup, a.lr_min_ratio)
        by_name["upb_encoder"]["lr"] = a.lr_encoder * T.lr_factor(step, a.steps, a.warmup, a.lr_min_ratio)
        opt.zero_grad(set_to_none=True)
        rows = [donor[i] for i in draw("donor", donor_idx, n_donor)] + [replay[i] for i in draw_replay(a.batch_size - n_donor)]
        loss, m = O.native_loss3(model, enc, T.collate(rows, device), assemble=T.assemble, text_dropout=a.text_dropout,
                                 voice_dropout=a.voice_dropout, fbm=a.flow_batch_multiplier, eos_weight=a.eos_weight,
                                 history_noise=a.history_noise, voice_dropout_rows=vd_rows,
                                 anchor=({**teacher, "rows": anchor_rows} if use_anchor else None))
        rec = dict(m)
        r6_terms: dict = {}
        if use_contrast:
            crow = [donor[i] for i in draw("contrast", contrast_rows, a.contrast_batch)]
            cb = T.collate(crow, device)
            twin_pack = T.collate([{**it, "pack": it["twin_pack"]} for it in crow], device)["pack"]
            twin, cs = O.contrast_terms3(model, enc, cb, twin_pack, assemble=T.assemble, margin=a.twin_margin,
                                         voice_dropout=contrast_vd, frame_frac=a.twin_frame_frac, history_noise=a.history_noise,
                                         **({"detach_twin": a.twin_detach, "keep": teacher if a.twin_keep_weight > 0 else None, "terms": r6_terms}
                                            if (a.twin_detach or a.twin_keep_weight > 0) else {}))
            loss = loss + a.twin_weight * twin
            if a.twin_keep_weight > 0:
                loss = loss + a.twin_keep_weight * r6_terms.pop("keep")
            rec.update(cs)

===== FILE 6: tests/test_anchor_eos28.py (whole) =====
"""Section 28 (ANCHOR-EOS): parent-anchored EOS-logit matching on replay rows.

Pure anchor-term math plus a minimal-fake integration through the real `native_loss3`, and CLI
parse/default checks for `--anchor-eos-weight`. The anchor terms operate on tensors, so torch is
required; it is guarded with importorskip (runs on the development machine and on a worker via
cpu.sh -- no GPU, no pocket-tts import at module level in acquire3).
"""
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
from torch import nn  # noqa: E402

sys.path.insert(0, str(Path(__file__).parents[1]))
from upbn import objective3 as O  # noqa: E402
from upbn import acquire3 as A3  # noqa: E402

C = D = 4


# --- pure anchor_terms math --------------------------------------------------------------------------------------
def test_anchor_terms_zero_for_identical_student_and_parent():
    z = torch.randn(2, 4, 3)
    logits = torch.randn(2, 4)
    mask = torch.tensor([[True, True, True, False], [True, True, False, False]])
    rows = torch.tensor([True, False])
    a_z, a_eos = O.anchor_terms(z, z.clone(), logits, logits.clone(), mask, rows)
    assert float(a_z) == 0.0 and float(a_eos) == 0.0


def test_anchor_eos_expected_mse_on_shifted_selected_slots_only():
    """Hand-computed: mask rows [1110]/[1100] -> shifted [1111]/[1110] (terminal slot included, later padding not).
    Diffs [[2,0,1,4],[0,3,0,9]] contribute (4+0+1+16) + (0+9+0) = 30 over 7 slots."""
    mask = torch.tensor([[True, True, True, False], [True, True, False, False]])
    student = torch.zeros(2, 4)
    teacher = student + torch.tensor([[2.0, 0.0, 1.0, 4.0], [0.0, 3.0, 0.0, 9.0]])
    z = torch.zeros(2, 4, 3)
    _, a_eos = O.anchor_terms(z, z.clone(), student, teacher, mask, torch.tensor([True, True]))
    assert float(a_eos) == pytest.approx(30.0 / 7.0)


def test_anchor_rows_mask_excludes_non_replay_rows():
    mask = torch.ones(2, 4, dtype=torch.bool)
    student = torch.zeros(2, 4)
    only_row1 = student + torch.tensor([[0.0] * 4, [5.0] * 4])
    z = torch.zeros(2, 4, 3)
    _, a_eos = O.anchor_terms(z, z.clone(), student, only_row1, mask, torch.tensor([True, False]))
    assert float(a_eos) == 0.0                       # the shifted logits sit on the non-replay row
    only_row0 = student + torch.tensor([[5.0] * 4, [0.0] * 4])
    _, a_eos = O.anchor_terms(z, z.clone(), student, only_row0, mask, torch.tensor([True, False]))
    assert float(a_eos) == 25.0                      # replay row only: 4 slots of squared diff 25


def test_eos_term_ignores_z_distance():
    """EOS-only anchoring (z_weight = 0): the EOS term must not see any z gap."""
    mask = torch.ones(2, 4, dtype=torch.bool)
    z = torch.zeros(2, 4, 3)
    tz = z + 7.0
    logits = torch.randn(2, 4)
    a_z, a_eos = O.anchor_terms(z, tz, logits, logits.clone(), mask, torch.tensor([True, True]))
    assert float(a_z) > 0 and float(a_eos) == 0.0


# --- minimal fakes through the real native_loss3 -------------------------------------------------------------------
class _Identity(nn.Module):
    def forward(self, x, model_state=None):
        return x


class _EosHead(nn.Module):
    """EOS logit = first z dimension + a fixed bias (the parent/child difference under test)."""

    def __init__(self, bias):
        super().__init__()
        self.register_buffer("bias", torch.tensor(float(bias)))

    def forward(self, z):
        return z[..., :1] + self.bias


class _FlowLM(nn.Module):
    def __init__(self, z_shift, eos_bias):
        super().__init__()
        self.register_buffer("emb_mean", torch.zeros(C))
        self.register_buffer("emb_std", torch.ones(C))
        self.register_buffer("z_shift", torch.full((D,), float(z_shift)))
        self.transformer, self.out_norm, self.z_proj = _Identity(), nn.Identity(), None
        self.out_eos = _EosHead(eos_bias)
        self.flow_net = nn.Identity()


class _Flow(nn.Module):
    def loss(self, v_t, x_0, x_1):
        d = (x_1 - x_0).square().mean(-1)
        return d, {"flow_diag": d.mean()}, None


def _student_teacher():
    student = nn.Module(); student.flow_lm, student.flow = _FlowLM(0.0, 0.0), _Flow()
    teacher = nn.Module(); teacher.flow_lm, teacher.flow = _FlowLM(2.0, 1.5), _Flow()
    for p in teacher.parameters():
        p.requires_grad_(False)
    return student, teacher


def _assemble(fl, history, text_emb, lens, voice, vframes, keep_text, keep_voice):
    return history + fl.z_shift, torch.zeros(history.shape[0], dtype=torch.long)


class _Enc(nn.Module):
    def forward(self, pack):
        return torch.zeros(1, 1, D)


def _batch():
    mask = torch.tensor([[True] * 5, [True, True, True, False, False], [True, True, True, True, False]])
    return {"latents": torch.zeros(3, 5, C), "mask": mask,
            "pack": {"lengths": torch.tensor([3, 2, 1])},
            "voice": torch.zeros(3, 1, C), "voice_frames": torch.ones(3, dtype=torch.long)}


def _anchor(teacher, z_weight, eos_weight):
    return {"model": teacher, "enc": _Enc(), "rows": torch.tensor([False, True, True]),
            "z_weight": z_weight, "eos_weight": eos_weight}


def test_flag_off_is_numerically_unchanged_at_the_loss_dict_level():
    """Anchor weights both 0 (and anchor=None) must give the same total and the same base terms, even with a
    teacher whose z and EOS logits differ: the 0-weighted terms contribute exactly nothing."""
    student, teacher = _student_teacher()
    torch.manual_seed(5)
    base_total, base = O.native_loss3(student, _Enc(), _batch(), assemble=_assemble, text_dropout=0.3, voice_dropout=0.3)
    torch.manual_seed(5)
    off_total, off = O.native_loss3(student, _Enc(), _batch(), assemble=_assemble, text_dropout=0.3, voice_dropout=0.3,
                                   anchor=_anchor(teacher, 0.0, 0.0))
    assert float(off_total) == float(base_total)
    for k in base:
        assert off[k] == base[k]
    assert off["anchor_eos"] > 0 and off["anchor_z"] > 0        # the teacher really was evaluated


def test_eos_only_mode_adds_lambda_times_anchor_eos_and_ignores_z():
    student, teacher = _student_teacher()
    torch.manual_seed(5)
    base_total, _ = O.native_loss3(student, _Enc(), _batch(), assemble=_assemble)
    torch.manual_seed(5)
    total, m = O.native_loss3(student, _Enc(), _batch(), assemble=_assemble, anchor=_anchor(teacher, 0.0, 0.3))
    assert m["anchor_z"] > 0                                    # a real z gap exists but is unweighted
    assert float(total) == pytest.approx(float(base_total) + 0.3 * m["anchor_eos"])


def test_anchor_eos_ratio_is_the_section28_calibration_audit():
    """Student logits are 0 everywhere (zero latents, zero bias) so the native EOS BCE is ln 2; the teacher's logit
    differs by z_shift + bias = 2.0 + 1.5 = 3.5 on every selected shifted slot, so anchor_eos = 3.5^2."""
    student, teacher = _student_teacher()
    _, m = O.native_loss3(student, _Enc(), _batch(), assemble=_assemble, eos_weight=0.1, anchor=_anchor(teacher, 0.0, 0.2))
    assert m["eos"] == pytest.approx(0.6931471805599453)
    assert m["anchor_eos"] == pytest.approx(12.25)
    assert m["anchor_eos_ratio"] == pytest.approx(12.25 / (0.1 * m["eos"]))


# --- CLI -----------------------------------------------------------------------------------------------------------
REQUIRED = ["--parent", "p", "--model-dir", "m", "--pocket-root", "r", "--donor-manifest", "d",
            "--donor-dev-manifest", "dd", "--donor-language", "fr", "--replay-manifest", "rp",
            "--replay-dev-manifest", "rd", "--out", "o", "--scope", "joint"]


def test_cli_anchor_eos_defaults_off_and_is_resume_locked():
    a = A3.parse(REQUIRED)
    assert a.anchor_eos_weight == 0.0 and a.anchor_z_weight == 0.0
    assert "anchor_eos_weight" in A3.RESUME_LOCKED and "anchor_z_weight" in A3.RESUME_LOCKED
    assert A3.locked_options(a)["anchor_eos_weight"] == 0.0
    assert vars(a)["anchor_eos_weight"] == 0.0                  # recorded in the run config via vars(a)
    a = A3.parse(REQUIRED + ["--anchor-eos-weight", "0.2"])
    assert a.anchor_eos_weight == 0.2
    assert A3.locked_options(a)["anchor_eos_weight"] == 0.2

===== END OF INPUT =====
