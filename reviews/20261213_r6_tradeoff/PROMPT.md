You are an independent scientific reviewer (role: Neon, maximum reasoning effort). You did not design these experiments. Read the objective document, the trainer's objective code and the readouts below, and give an independent assessment. Do not defer to the authors' reading; where the evidence does not support a statement, say so.

Setting. A compact phoneme-conditioned flow-matching TTS backbone acquires new sounds from real speech of a new language (Kabyle) starting from a multilingual anchor. A "twin term" contrasts a marked segment with its plain twin (q:k, ħ:h, zˤ:z ...): revision 5 used a hinge with a repulsive gradient on the twin text and destroyed the plain twin (plain h decoded h: 0 of 31). Revision 6 removes the repulsive gradient (`--twin-detach`), restricts the contrast to local frames (`--twin-frame-frac 0.25`) and optionally anchors the twin to the stage-start model (`--twin-keep-weight`). Stage 1 of its pilot (one seed) gave: detached twin (B6d): plain h kept (20/31), q acquired MORE than revision 5 (0.72 vs 0.41 of 434 tokens), but plain k judged q 29/73 and plain k decoded k 39/73; with the anchor (B6): plain k kept (58/73), false alarm 7/73, q 0.316 (bar 0.32). Plain supervision with no twin term (K0, K0b) keeps the twins and acquires q at 0.23-0.26 and the emphatic marking only partially. Stage 2 (retention of an earlier capability A through acquisition of B) was released on the B6d recipe because it is the only arm meeting rules 1 and 3; it is running now. No result of stage 2 exists yet.

Questions:
1. Is the choice of the B6d recipe for stage 2 defensible under the pre-written text (section 5 of the objective document), and is it the scientifically more informative choice? What does stage 2 then measure and NOT measure? Should B6's recipe have been run as well, and what would each outcome mean?
2. Explain mechanistically, from the code of the objective, why a detached twin with a positive-only local contrast would RAISE q acquisition above the repulsive version and LEAK q onto plain k. Give at least two competing explanations (e.g. encoder representation of k drifting toward q because nothing holds it; the judged-q evaluator's bias; frame selection; replay composition; the stop of the hinge) and, for each, a measurement on EXISTING generations or checkpoints (no new training) that would separate them.
3. Is the reading "the local anchor trades leak against acquisition" supported by one seed and these counts? Give the uncertainty (binomial intervals on 29/73, 7/73, 137/434, 314/434; what a second seed would need to show).
4. Propose alternative objective formulations that could keep BOTH acquisition and the plain twin, each with: the loss written out, the mathematical reason it should not reproduce the revision-5 collapse nor the B6d leak, its failure mode, a falsifiable prediction on the four stage-1 rules, and the minimal controlled experiment (arms, controls, one-line recipe change relative to the existing options, GPU-hours of the order of 0.35 per 1,000-step arm). Consider at least: the pre-registered teacher-capped contrast min(e_θ(twin), e_θ0(twin)); a two-sided bounded margin; anchoring the twin on the TWIN's own audio from replay (real k rows) instead of the stage-start model; contrast applied only to the new modifier/embedding parameters (gradient routing) with the shared encoder frozen for twin frames; a classifier-free / posterior-matching formulation; and plain supervision with targeted oversampling of minimal pairs and no contrast at all. Rank them by expected information per GPU-hour. Do NOT propose a coefficient sweep.
5. Plain supervision (K0, K0b, and K0L at 2,000 steps, not yet read) versus the twin term: given that the supervised track's goal is a model promoted generation after generation, which evidence would justify keeping ANY contrast term in the default recipe? State the decision rule you would pre-register.
6. Acquisition versus retention: the documents treat "A retained after B" by joint counts on one panel. What confounds remain (evaluator validity for B, order effects, continuation drift, stopping regressions changing which tokens are scorable), and which of the existing controls (replay-only continuation, rehearsal, reverse order, merge) already bound them?
7. List every statement in section 30 of the readout that is stronger than its evidence, and every prediction bookkeeping error you find.

Be concrete and quantitative. Where you compute an interval, show it.

===== FILE docs/OBJECTIVE_R6.md =====
# Trainer revision 6: a contrast that cannot be met by damaging the plain twin (proposal, 2026-12-12)

Status (2026-12-13): **IMPLEMENTED as trainer revision 6 (merged; options off by default), independently reviewed
(GO WITH CHANGES, applied: section 6), validated on both workers' CPUs (bit-identical to revision 5 with the options
off), stage `R6P` in the ledger. Pilot stage 1 (`B6d`, `B6`) has RUN on worker 2; its readout is in the night
readout (`reviews/20261211_evening/NIGHT_READOUT.md`, section 30) once written — until then the scientific result
is NOT READ. Current operational state: `STATE.md`.** Ledger finding: D12-16. Revision 5 and its evidence are unchanged: with the new options off the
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

same audio history, same voice, same random draws for student and teacher, both under the NULL language (section 6).
The text with p keeps, in the contexts where m is being learned, the function it had before the stage. It is exactly zero at step 0 (test), it needs no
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
`tests/test_objective6.py` (22 cases) and the unchanged `tests/test_objective3.py`.
Cost per step: one frozen forward of the contrast batch for (b), two frozen and one student forward of a second
small batch for (d); one more copy of the model in memory.

## 5. Matched pilot (small; staged; runs only after a stage gate for revision 6)
All arms: hybrid anchor W2-HYBRID, seed 20261209, 1,000 steps, the recipe of cycle NC1. Revision-5 B-only used
`--twin-frame-frac 0` (every valid frame); both revision-6 arms of the screen use 0.25, so the two differ in the
anchor ONLY, and their difference from B-only is "detached twin + local frames" together (stated, not separated).

**Stage 1 — screen (about 1.0 GPU-hour with its readouts)**
| arm | recipe | control | question |
|---|---|---|---|
| `B6d` | B-only + `--twin-detach --twin-frame-frac 0.25` | B-only (revision 5, exists), parent | without the repulsive gradient: is plain h kept, is q still acquired? |
| `B6` | `B6d` + `--twin-keep-weight 1` | `B6d` | does the anchor add preservation, and at what cost for q? |
Readouts for `B6d`, `B6` and B-only: ħ sub-panel and the FULL q panel (plain k: 73 tokens), zˤ panel; frames at
the cap; the trainer's replay-dev losses per parent language; per-step `twin_active`, `twin_err_true`,
`twin_err_twin`, `twin_keep`; norm of the new language's FiLM row at the end (does the anchor hold it back?).
Rules, fixed before any run:
1. **Plain h preserved**: decoded h ≥ 12 of 31 (parent 17, real 22, revision 5: 0). Below 6: NOT preserved.
   Between: PARTIAL. This is a bar against collapse, not proof of full preservation (12 of 31 and 17 of 31 have
   overlapping intervals).
2. **Plain k preserved**: decoded k ≥ 45 of 73 and decoded ɡ ≤ 8 of 73 on the q panel (parent: k 60, ɡ 0; seen
   arm of revision 5: k 26, ɡ 26).
3. **Acquisition not lost**: q judged q by the calibrated one-against-the-rest rule ≥ 0.32 of the q tokens (B-only
   0.42 on the sub-panel, minus 0.10; real 0.97; parent 0.02-0.03). Below 0.15: the positive-only contrast does
   not acquire q — recorded as the cost of removing the repulsion.
4. **Twin false alarm**: plain k judged q ≤ 4 of 73 (parent 0 of 16 on the sub-panel; the 16-token count is too
   small to decide and is only reported).
5. `B6` against `B6d` on rules 1-3 says what the anchor adds.
Capability B (ħ) stays UNSUPPORTED by its evaluator and decides nothing.
Predictions: (i) `B6d` already preserves plain h and k — the damage came from the repulsive gradient; (ii) q is
lower than in B-only in both arms but above 0.15; (iii) `B6` preserves at least as much as `B6d` and acquires q no
better. A failed prediction is recorded as such.
**Pre-registered fallback** if a twin is preserved (rules 1, 2) but q is lost (rule 3 below 0.32): the next form
to test is the reviewer's teacher-capped contrast — the twin's error enters the hinge as
min(e_θ(twin), e_θ₀(twin)), so a repulsive gradient exists only while the twin text predicts the marked audio
BETTER than the stage-start model did, and is exactly zero beyond that — not a return to the unbounded repulsion.

**Stage 2 — retention (about 0.8 GPU-hour; only if stage 1 meets rules 1 and 3 in at least one arm)**
| arm | recipe (from A-only, B's rows) | control | question |
|---|---|---|---|
| `AB6n` | the better stage-1 recipe, no retention term | A→B of revision 5 (89), C_A, A-only (110) | how much of A's loss was caused by the old twin term itself? |
| `AB6` | `AB6n` + `--retain-pairs z:zˤ,s:sˤ --retain-weight 1` | `AB6n` | does the edited-text anchor add retention? |
Only the two sibilants are edited (five simultaneous edits put the teacher on an all-pharyngealised text and let
the frequent segments take the selected frames from zˤ, the readout). Rules: rule 4 of cycle NC1 on joint zˤ (of
150: ≥ 100 RETAINED; within 18 of B-only's 5 FORGOTTEN; PARTIAL otherwise) AND, for the verdict to count, the
second stage must have happened: q judged q ≥ 0.32 and plain h ≥ 12 of 31 in the same arm (an arm frozen near
A-only would otherwise pass). One seed: a difference under 18 between `AB6` and `AB6n` decides nothing.
If `AB6` fails retention: read it with A-only's flow head swapped in (no training) to see whether the flow head,
which no anchor touches, carried the loss.

## 6. Independent review (Neon, high effort, 2026-12-12) and what was changed
Full text: `reviews/20261212_r6_objective/NEON_REVIEW.md`; dispositions: `RECONCILIATION.md` beside it. Verdict GO
WITH CHANGES. Reviewer agreement is not validation: nothing here has run on a GPU.
Accepted and applied before any run: both directions of `--resume` are refused; the anchor term no longer travels
in the metrics dictionary; an empty selection cannot write NaN; `--retain-weight` needs donor rows; pairs are
validated (malformed, self-mapping, reversed direction); the retention rows and passes are logged; the twin branch
builds no graph when nothing differentiates through it; **the anchor reads the twin text under the NULL language**
(under the donor language it would hold the new language's own FiLM row at its untrained value on every segment);
the tests were rewritten so that the six behaviour mutations the reviewer named are detected (run: all detected);
the pilot is staged, its arms are matched on the frame share, plain k has a rule with 73 tokens, the retention
verdict requires that the second stage was acquired, and a control without the retention term is added.
Known limits kept (stated, measured in the pilot where possible): L_pos is a gated extra weight on the true
text's flow loss, not a contrast by itself, and can stay active on every row; the frame selection is the
student's and can drift or, when the two texts give the same vectors, fall on the first frames; no anchor acts on
the flow head or the stop head; the history under an edited text is the plain segment's audio; the anchor pools
frames over the batch while the hinge averages rows.

===== FILE upbn/objective3.py =====
"""Corrected training objective and instrumentation (recipe revision 3).

The trainers of revision 2 (`train.py`, `acquire.py`) are kept unchanged: every result recorded before 2026-12-10
was produced by them. This module holds the corrections verified on 2026-12-10
(`reviews/20261210_neon_training_review/VERIFICATION.md`); revision-3 entry points import from here.

1. Fixed loss weight. The flow objective carries a learned log-variance network (`model.flow.w_s_t`) that is zero
   in the released base model and was trained inside the backbone group: one scalar drifting linearly, lowering
   every logged loss and dominating the clipped gradient norm. `fix_flow_weight` replaces it by a constant
   REFERENCE_LOGVAR = 0.0 (weight exp(0) = 1, i.e. the objective of the base model at its released state). The
   module keeps its tensors as buffers under the same names, so checkpoints of both revisions load each other
   strictly; the stored values are inert. It has no parameters: it cannot enter an optimiser, a clipped group or
   an EMA.
2. Separate terms. `native_loss3` returns the unweighted per-dimension flow_diag and flow_distill errors and the
   EOS loss separately (flow_distill is None on the steps where the objective skips it).
3. Contrast pass. `contrast_terms3` encodes the true and the twin text under the SAME dropout draws (language,
   interaction, unknown-symbol), the same voice-dropout decision, the same noise and the same flow time, and uses
   the instantaneous flow_diag error only: no gradient of the margin goes through the self-distillation term.
   An optional frame selection restricts the margin to the frames where the two texts change the conditioning
   most (top fraction of ||z_true - z_twin|| per row, detached).
4. Function-space anchor. `anchor_terms` keeps the student's conditioning vector and EOS logit on selected rows
   close to those of a frozen copy of the parent under identical inputs and dropout draws.
5. `grad_report` gives the gradient norm per parameter group and the clipping decision, for telemetry.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

REFERENCE_LOGVAR = 0.0
RECIPE_REVISION = 3


class FixedLogVar(nn.Module):
    """Constant log-variance in place of the learned network; same state-dict keys, no parameters."""

    def __init__(self, old: nn.Module, value: float = REFERENCE_LOGVAR):
        super().__init__()
        self.value = float(value)
        for module in old.modules():                           # any depth: no parameter of the old network survives
            holder = self if module is old else module         # tensors held by the old module itself move here
            for pname in list(module._parameters):
                t = module._parameters.pop(pname)
                if t is not None:
                    holder.register_buffer(pname, t.detach().clone())
        for pname, t in list(old._buffers.items()):
            if t is not None and pname not in self._buffers:
                self.register_buffer(pname, t)
        for name, child in old.named_children():
            self.add_module(name, child)

    def forward(self, input: torch.Tensor, *rest: torch.Tensor) -> torch.Tensor:  # noqa: A002
        return input.new_full((*input.shape[:-1], 1), self.value)


def fix_flow_weight(model, value: float = REFERENCE_LOGVAR) -> dict:
    """Replace the learned loss weight of `model.flow` by a constant. Idempotent. Returns what was found."""
    flow = model.flow
    old = getattr(flow, "w_s_t", None)
    if old is None:
        return {"present": False, "reference_logvar": value}
    if isinstance(old, FixedLogVar):
        old.value = float(value)
        return {"present": True, "already_fixed": True, "reference_logvar": value}
    found = {k: float(v.detach().abs().max()) for k, v in old.state_dict().items()}
    flow.w_s_t = FixedLogVar(old, value)
    assert not list(flow.w_s_t.parameters())
    return {"present": True, "already_fixed": False, "reference_logvar": value, "abs_max_before": found}


def rng_snapshot(device: torch.device):
    return torch.random.get_rng_state(), (torch.cuda.get_rng_state_all() if device.type == "cuda" else None)


def rng_restore(state) -> None:
    cpu, cuda = state
    torch.random.set_rng_state(cpu)
    if cuda is not None:
        torch.cuda.set_rng_state_all(cuda)


def _backbone_z(fl, x: torch.Tensor, prefix: torch.Tensor, T_audio: int) -> torch.Tensor:
    out = fl.out_norm(fl.transformer(x, model_state=None))
    if fl.z_proj is not None:
        out = fl.z_proj(out)
    idx = prefix[:, None] + torch.arange(T_audio, device=out.device)[None, :]
    return out.gather(1, idx[:, :, None].expand(-1, -1, out.shape[-1]))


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
        out.update({"anchor_z": float(a_z.detach()), "anchor_eos": float(a_eos.detach())})
    out["total"] = float(total.detach())
    return total, out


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
                    keep: dict | None = None, terms: dict | None = None) -> tuple[torch.Tensor, dict]:
    """Hinge on (twin error - true error) per row, flow_diag only, everything random shared between the two texts.

    Revision 6 (audit ledger D12-16; both off by default, and then no extra random number is drawn and the pass is
    bit-identical to revision 5):
    `detach_twin`  the twin text's error enters the hinge as a constant. Before, the hinge could be met by RAISING
                   the error of the plain twin's text on the marked segment's audio — by any change to the plain
                   segment, damage included. Detached, the only way to meet it is to lower the true text's error.
    `keep`         {"model": frozen, "enc": frozen}: the stage-start model. The student's conditioning vectors under
                   the TWIN text are pulled to the teacher's under the same twin text, same inputs and same random
                   draws, on the frames the hinge uses: the plain twin keeps the function it had before the stage,
                   in the very contexts where the marked segment is learned. Both read the twin text under the NULL
                   language (independent review 2026-12-12): under the donor language the anchor would hold the new
                   language's own FiLM row at its untrained value on every segment. This is one more student pass.
                   The term is returned as a tensor in `terms["keep"]` (the caller weights it; the metrics stay
                   plain numbers, "twin_keep" is its value). `keep` without `terms` is an error.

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
    if keep is not None and terms is None:
        raise ValueError("keep needs terms: the anchor term is returned through it")
    twin_free = detach_twin                                    # revision 6: nothing differentiates through the twin branch of the hinge
    state = rng_snapshot(dev)
    true_emb = enc(batch["pack"])
    rng_restore(state)
    twin_emb = enc(twin_pack)
    if twin_free:
        twin_emb = twin_emb.detach()
    lens = batch["pack"]["lengths"]
    if not torch.equal(lens, twin_pack["lengths"]):
        raise ValueError("true and twin texts must have the same segment counts")

    def run(emb):
        with torch.set_grad_enabled(torch.is_grad_enabled() and not (twin_free and emb is twin_emb)):   # no graph for a detached twin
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
        null_pack = {**twin_pack, "lang_ids": torch.zeros_like(twin_pack["lang_ids"])}      # id 0 = the null language
        rng_restore(state)
        s_emb = enc(null_pack)                                 # the student's twin text under the null language
        rng_restore(body)
        z_keep = run(s_emb)
        with torch.no_grad():
            rng_restore(state)                                 # the frozen encoder takes the same dropout draws
            t_emb = keep["enc"](null_pack)
            rng_restore(body)
            tx, tprefix = assemble(keep["model"].flow_lm, c_history, t_emb, lens, batch["voice"], batch["voice_frames"], keep_text, keep_voice)
            tz = _backbone_z(keep["model"].flow_lm, tx, tprefix, Ta)
        rng_restore(after)
        keep_term = local_anchor(z_keep, tz, sel)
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
        terms["keep"] = keep_term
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
    r_history = normalized                                     # (own names: the pinned mutation checks of the main pass locate its lines by text)
    if model.training and history_noise > 0:
        r_history = normalized + history_noise * torch.randn_like(normalized) * batch["mask"].unsqueeze(-1).to(normalized.dtype)
    lens = batch["pack"]["lengths"]
    if not torch.equal(lens, edit_pack["lengths"]):
        raise ValueError("true and edited texts must have the same segment counts")
    state = rng_snapshot(dev)
    s_emb = enc(edit_pack)
    body = rng_snapshot(dev)
    x, prefix = assemble(fl, r_history, s_emb, lens, batch["voice"], batch["voice_frames"], keep_text, keep_voice)
    z = _backbone_z(fl, x, prefix, Ta)
    after = rng_snapshot(dev)
    tfl = teacher["model"].flow_lm

    def t_run(pack):
        rng_restore(state)
        emb = teacher["enc"](pack)
        rng_restore(body)
        tx, tprefix = assemble(tfl, r_history, emb, lens, batch["voice"], batch["voice_frames"], keep_text, keep_voice)
        return _backbone_z(tfl, tx, tprefix, Ta)

    with torch.no_grad():
        tz_edit, tz_true = t_run(edit_pack), t_run(batch["pack"])
    rng_restore(after)
    sel = frame_selection(tz_edit, tz_true, batch["mask"], frame_frac)
    term = local_anchor(z, tz_edit, sel)
    moved = 0.0
    if bool(sel.any()):                                        # an empty selection (no valid frame) must not write NaN
        moved = float((tz_edit.float() - tz_true.float()).norm(dim=-1)[sel].mean() / tz_true.float().norm(dim=-1)[sel].mean().clamp_min(1e-8))
    return term, {"retain": float(term.detach()), "retain_frames": float(sel.sum()) / max(float(batch["mask"].sum()), 1.0),
                  "retain_teacher_separation": moved}


def group_of(name: str) -> str:
    """Parameter group of a `model.` / `cpe.` qualified name (same grouping as the gradient anatomy)."""
    if name.startswith("cpe."):
        return "upb_encoder"
    name = name.removeprefix("model.")
    if name.startswith("flow_lm.transformer.layers."):
        return "layer_%02d" % int(name.split(".")[3])
    for key in ("flow_lm.flow_net", "flow_lm.out_eos", "flow_lm.input_linear", "flow_lm.speaker_proj_weight",
                "flow_lm.out_norm", "flow."):
        if name.startswith(key):
            return key.split(".", 1)[1].rstrip(".") if key != "flow." else "flow_objective"
    return "other_backbone"


def grad_report(named: dict[str, torch.Tensor]) -> dict[str, float]:
    """Gradient L2 norm per parameter group, over the parameters that received a gradient."""
    sq: dict[str, float] = {}
    for name, p in named.items():
        if p.grad is not None:
            g = group_of(name)
            sq[g] = sq.get(g, 0.0) + float(p.grad.detach().float().square().sum())
    return {g: math.sqrt(v) for g, v in sorted(sq.items())}

===== FILE readout sections 28-30 =====
## 28. Cycle NC1, first part: one seed of every arm, the continuation controls, the swap and the strength diagnostics (12 December, 12:31-15:57 UTC)
Rules and predictions: `docs/NEXT_CYCLE.md` ("Cycle NC1" and its amendments, all written before the readouts they
judge). Tables: `reviews/20261212_nc1/tables/` (c1, c2). Every new arm has ONE acquisition seed here; the second
seed, A→J, the frozen-encoder arm, the merge and the preservation panels are in section 29. Generation uses the raw
weights of each arm, guidance 2, seed 11, as every readout of the cycle. "joint zˤ" = probe-marked AND greedy-decoded
z, of 150 (the rule's count); "calibrated" = marked AND judged z by the one-against-the-rest rule.

### 28.1 The arms
| arm | second stage | joint zˤ | calibrated | marked | plain z ok / 24 | sˤ joint / 57 | q judged q / 110 | plain h decoded h / 31 | ħ recall − h false alarm |
|---|---|---|---|---|---|---|---|---|---|
| real speech | — | 121 | 132 | 139 | 24 | 39 | 108 | 22 | 0.97 |
| parent | — | 31 | 30 | 38 | 18 | 8 | 2 | 17 | 0.21 |
| joint, twin term (seen arm, seed 1) | — | 112 | 125 | 142 | 23 | 29 | 40 | **0** | 0.82 |
| A-only | — | 110 | 129 | 135 | 21 | 26 | 30 | 20 | **0.70** |
| B-only | — | 5 | 5 | 5 | 22 | 7 | 46 | **0** | 0.97 |
| C_A (A-only + 1,000 steps of the same) | A's rows | 130 | 141 | 148 | 22 | 32 | 44 | 20 | 0.59 |
| C_B (B-only + 1,000 steps of the same) | B's rows | 1 | 2 | 2 | 22 | 8 | 64 | 1 | 0.91 |
| **A→B** | B's rows | **89** | 105 | 112 | 20 | 20 | 48 | 13 | 0.81 |
| **B→A** | A's rows | **116** | 132 | 136 | 24 | 31 | 63 | 14 | 0.65 |
| A→replay only | no Kabyle | 107 | 124 | 133 | 21 | 32 | 19 | 20 | 0.42 |
Generations at the frame cap: 0-2 of 146 / 58 / 100 in every arm above.

### 28.2 Verdicts by the pre-registered rules
1. **Rule 1 — A acquired by A-only: MET** (110 ≥ 100).
2. **Rule 2 — B absent without its rows: FAILED.** A-only, which never saw ħ or ʕ, reaches a ħ|h margin of 0.70
   (ceiling for "absent": 0.40), while its ħ is decoded f in 42 of 72 tokens. The probe margin does not separate
   "has ħ" from "has not": **capability B has no valid evaluator**, and every B statement of the cycle is
   UNSUPPORTED (the rule's other half — B-only 0.97 ≥ 0.60 — is therefore not a finding either). Real ħ itself is
   decoded ħ by the recogniser in 24 of 72 only.
3. **Rule 3 — A absent without its rows: A is absent in B-only** (5; the rule's wording expected "within 18 of the
   parent's 31", B-only is 26 BELOW it: training without the emphatics' rows removes even the parent's spurious
   marking). The never-saw-A level used by rule 4 is 5.
4. **Rule 4 — retention of A after B: PARTIAL** (89: under 100, far above 5). Against C_A (130) the second stage
   cost 41 of the count; against A-only (110), 21. The loss is in the MARKING (135 → 112 marked), not in the base
   (decoded z 122 → 123).
5. **Rule 5 — retention of B after A**: nominally RETAINED (0.65 ≥ 0.60), C_B 0.91 — UNSUPPORTED (rule 2).
6. **Rule 6 — order**: on A, B→A (116) is at the level of the single joint acquisition (112) and of A-only (110);
   A→B (89) is not. One seed each: section 29 has the replication.
7. **Amendment — A→replay only: RETAINED** (107). With A→B PARTIAL and the replay-only continuation RETAINED, the
   partial loss is **interference by the second stage's Kabyle training, not drift by continuation**.
Predictions recorded before the readouts: (i) A→B loses A at least partly — HELD; (ii) C_A stays ≥ 100 — HELD
(130); (iii) B→A keeps the ħ contrast less than C_B — nominally held (0.65 against 0.91) on an evaluator that
failed its control: NOT COUNTED.

### 28.3 What else the table shows (observations, not pre-registered)
- **The plain twin is damaged exactly where its pair is in the twin term.** Plain h decoded h: parent 17 of 31;
  arms whose last stage trained the pair ħ:h — seen 0, B-only 0, C_B 1; arms that never trained it — A-only 20,
  C_A 20, A→replay 20; arms that trained it in one of two stages — A→B 13, B→A 14 (h comes back when a later stage
  has no ħ:h pair and real h rows). Six arms on each side of the pair: this is the outcome the code reading of
  ledger D12-16 predicted, and the control for the revision-6 pilot.
- **q grows with exposure.** Judged q of 110 on the sub-panel: 1,000 steps with q rows — A-only 30, B-only 46,
  seen 40; 2,000 steps — C_A 44, A→B 48, B→A 63, C_B 64; A→replay (no further q rows) falls to 19. The seen arm's
  "partial q" is at least partly under-training, not only a matter of the objective.
- More steps on the same rows also raise A (C_A 130 against 110, calibrated 141 of 150: above real speech's own 132
  on this panel).

### 28.4 Encoder / backbone swap in the joint holdout {zˤ, sˤ} (diagnostic files, zˤ panel)
Control (plain z decoded z ≥ 20 of 24): met by three swaps (22, 22, 21), **not** by backbone 2 + encoder 3 (19):
that one is UNINTERPRETABLE by the rule and is listed only. The swapped files stop badly (29-33 of 146 generations at
the cap in three of four; 2 in the fourth): the two halves are co-adapted, a second caveat.
| file | decoded z / 150 | judged z (calibrated) | marked | joint |
|---|---|---|---|---|
| seed 2 as trained | 41 | 0.52 | — | 25 |
| seed 3 as trained | 76 | 0.59 | — | — |
| backbone 3 + **encoder 2** | 32 | 0.24 | 120 | 25 |
| backbone 1 + **encoder 2** | 37 | 0.32 | 115 | 25 |
| backbone 2 + encoder 3 (control failed) | 70 | 0.55 | 111 | 53 |
| **backbone 2** + encoder 1 | 117 | 0.87 | 104 | 79 |
By the rule (the half whose origin in seed 2 gives judged z ≤ 0.65 carries the loss): **the encoder of seed 2
carries the loss of the base** — with either other backbone it gives seed 2's low count (32, 37 against 41), while
seed 2's backbone with the encoder of seed 1 gives 117 decoded z. With the front end measured equal across seeds
(section 26), what differs is in the encoder's context layers and projection. This CORRECTS the sentence of
section 27 that left "context layers or the backbone" open, and the earlier "ruled out for the encoder front" stays
true for the lookup only.

### 28.5 Modifier strength in seed 2 (the pharyngeal vector scaled in a diagnostic copy)
| strength | marked | decoded z | joint (rule: ≥ 60 at either strength) | calibrated joint |
|---|---|---|---|---|
| 1.00 (as trained) | — | 41 | 25 | 30 |
| 0.80 | 88 | 108 | **61** | 72 |
| 0.65 | 48 | 128 | 41 | 45 |
**An operating point exists** by the rule (61 at 0.80): lowering the modifier's strength by a fifth restores the
base (108 decoded z) while 88 of 150 stay marked. So in seed 2 the modifier, as its encoder uses it in context,
overshoots: the held-out zˤ is produced past z. Limits: one seed, one strength above the threshold by one token,
27-30 of 146 generations at the cap in both copies (the seed-2 arm's own stopping is not better), no calibration
of the strength on real speech. It is a diagnosis, not a recipe.

## 29. Cycle NC1, second part: second seed, rehearsal, frozen encoder, diagnostic merge, preservation; `K0` (12 December, 15:57-17:50 UTC)
Tables: `reviews/20261212_nc1/tables/` (c3, c4, `preserve_pv2.txt`). Rules: `docs/NEXT_CYCLE.md` (amendments of
14:22 and 15:10 UTC), `docs/SUPERVISED_TRACK.md` section 9. The analysis scripts were corrected after an independent
code review on 13 December (`reviews/20261213_code_review/`); a re-run of an analysed arm gives the same numbers.

### 29.1 Second seed (20261210) and the order effect
| arm | joint zˤ seed 1 | seed 2 | calibrated seed 2 | plain h decoded h, seed 2 |
|---|---|---|---|---|
| A-only | 110 | 111 | 121 | 21 |
| B-only | 5 | 13 | 14 | 0 |
| A→B | 89 | 85 | 99 | 13 |
| B→A | 116 | 111 | 126 | 21 |
By the rule written before these arms: **the order effect is REPLICATED** (B→A exceeds A→B by 26 in the second
seed; threshold 18; first seed 27). Rule 1 (A acquired alone): met again. Rule 3 (A absent without its rows): met.
Rule 4 (retention of A after B): **PARTIAL in both seeds** (89, 85). Two seeds in one direction make it a supported
observation, not an estimate of its size.

### 29.2 What retains A through a second stage
| second stage from A-only | joint zˤ | verdict (rule 4) | plain h decoded h |
|---|---|---|---|
| B's rows (A→B) | 89 | PARTIAL | 13 |
| B's rows, encoder frozen (`ABE0`) | 98 | PARTIAL, two tokens under the threshold | 22 |
| all rows, A's included (`A→J`) | 121 | **RETAINED** | 22 |
| A's rows again (C_A) | 130 | RETAINED | 20 |
| no Kabyle (A→replay) | 107 | RETAINED | 20 |
- **Rehearsal works**: with A's rows in the second stage A is kept and improved (121; calibrated 139).
- **Frozen encoder**: 98 against A→B's 89 — nine tokens, inside the spread of the seeds. By the amendment's rule the
  arm is not RETAINED, so the loss is not carried by the encoder alone; it is not shown to be carried by the
  backbone alone either. INCONCLUSIVE at one seed.
- **CORRECTION of section 28.3.** "The plain twin is damaged exactly where its pair is in the twin term" was too
  strong. Two arms train the pair ħ:h in their last stage and keep plain h (22 of 31): `A→J`, whose margin is
  already met on average when the stage starts (mean gap 0.15 at the first step, three times the margin; no row active at the last logged step), and `ABE0`, whose encoder
  does not move. What the eleven arms support: plain h is destroyed (0, 0, 1, 0 of 31) when the pair is trained
  from a model in which the margin is NOT yet met AND the encoder is trained; it is kept when either condition is
  absent. The damage goes through the encoder, as the revision-5 recipe trains it at twenty times the backbone's
  rate.

### 29.3 Diagnostic weight merge of A-only and B-only (not a consolidation method)
Weights: the two arms' changes from the parent are weakly aligned — cosine 0.25-0.38 per group, 0.27 overall
(encoder 0.25, transformer layers 0.28-0.38, flow head 0.33); norms about equal (7.4 and 7.6).
| file | joint zˤ | q judged q / 110 | plain h decoded h / 31 | plain k decoded k / 16 | at the cap (three panels) | parent languages |
|---|---|---|---|---|---|---|
| P + (A−P) + (B−P) | **105** (rule: present) | **91** | 0 | 0 | 0 | DEGRADED: en 0.272 against 0.214; cs, it, sw worse by 0.03-0.04 |
| P + ½ of the sum | 76 (PARTIAL) | 26 | 5 | 4 | 1 | as the parent |
Reading: the full sum keeps A and pushes q far above either arm (0.83; A-only 0.27, B-only 0.42) but destroys both
plain twins and degrades the parent languages; the half sum damages less and holds neither capability. **No outcome
is a dual-capability consolidation** (B has no valid evaluator, and the plain twins are gone where A and q are
high). Predictions: (i) cosine above 0.5 — FAILED; (ii) the full sum stops worse than either arm — FAILED (no
generation at the cap); (iii) the half sum holds A partially — HELD.

### 29.4 Parent languages and stopping after an acquisition (preservation panel, 188 generations)
| arm | cs | en | it | sw | at the cap: total (worst language) |
|---|---|---|---|---|---|
| real floor | 0.211 | 0.239 | 0.178 | 0.298 | — |
| parent (campaign readout) | 0.217 | 0.214 | 0.180 | 0.298 | 0 |
| joint with the twin term (campaign readout) | 0.238 | 0.222 | 0.194 | 0.310 | 9 (yo 9) |
| A-only | 0.213 | 0.221 | 0.184 | 0.259 | 17 (yo 10) |
| A→B | 0.220 | 0.190 | 0.183 | 0.277 | 11 (yo 6) |
| B→A | 0.221 | 0.217 | 0.190 | 0.286 | 6 (yo 5) |
| `K0` (no twin term) | 0.209 | 0.204 | 0.175 | 0.271 | 22 (en 4, sw 6, rw 6) |
No calibrated parent language is degraded by any trained arm (all within 0.03 of the parent; 24 utterances per
language: a coarse bar). **Stopping regresses in every arm** (6-22 of 188 against 0), with or without the twin
term. hi, xh, yo, rw are uncalibrated on this recogniser and decide nothing.

### 29.5 `K0`: Kabyle by plain supervised training, no twin term (first run of Track S; one seed, the second is being read)
| | joint zˤ | calibrated | marked | decoded z | q judged q | plain h decoded h | plain z | at the cap, zˤ / sˤ / ħ panels |
|---|---|---|---|---|---|---|---|---|
| `K0` | **85** | 103 | 105 | 120 | 25 (0.23) | 21 | 21 | 33 / 4 / 15 |
| joint with the twin term (seed 1) | 112 | 125 | 142 | 117 | 40 (0.36) | 0 | 23 | 0-2 in the arms of this cycle |
By the rules of `docs/SUPERVISED_TRACK.md` section 9: (1) emphatics without the twin term — **PARTIAL** (85; not
100, far above 49): the base is as good as with the term (decoded z 120 against 117), the MARKING is lower (105
against 142); (2) plain twins — **PRESERVED** (h 21 of 31, z 21 of 24), where the twin-term arm has h at 0;
(3) q — 0.23, between the two thresholds: lower than with the term, far above the parent's 0.02; (4) parent
languages — not degraded; stopping — REGRESSED, and on the Kabyle panels far more than in the twin-term arms of this
cycle (33 of 146 at the cap). Predictions: (i) emphatics ACQUIRED without the term — FAILED (PARTIAL);
(ii) plain twins preserved — HELD; (iii) q lower — HELD; (iv) stopping regresses — HELD.
What it means for Track S: plain supervised training acquires the BASE of the new sounds and keeps the plain twins,
but in 1,000 steps it separates the marked from the plain segment less than the twin term does, and it stops worse
on the new language. The twin term buys marking at the price of the plain twin. Whether the corrected objective
(revision 6) keeps both, and whether the stabilised recipe (`K0s`) repairs stopping, are the two runs in progress.

## 30. Revision-6 pilot, stage 1 (`B6d`, `B6`), and the second seed of `K0` (`K0b`) (collection c5, 18:45 UTC; read 21:20 UTC after a coordinator outage)
Tables: `reviews/20261212_nc1/tables/c5_*`. Rules: `docs/OBJECTIVE_R6.md` section 5 (stage 1),
`docs/SUPERVISED_TRACK.md` section 9 (`K0`). One seed per pilot arm. The collection ran on worker 1 without the
development machine; the numbers below are read from its tables, unchanged.

### 30.1 Stage 1 of the pilot (full q panel: 434 q tokens, 73 plain k; ħ sub-panel: 31 plain h)
| | plain h decoded h (of 31) | plain k decoded k / ɡ (of 73) | q judged q, full panel | q judged q, sub-panel (110) | plain k judged q (of 73) | at the cap zˤ / ħ / q panels |
|---|---|---|---|---|---|---|
| real speech | 22 | 47 / 2 | 0.965 | 0.982 | 4 | — |
| parent | 17 | 60 / 0 | 0.030 | 0.018 | 3 | — |
| B-only, revision 5 | 0 | 17 / 25 | 0.415 | 0.418 | 2 | 0 / 0 / 0 |
| `B6d` (twin detached, local frames) | **20** | **39** / 0 | **0.724** | 0.700 | **29** | 0 / 0 / 0 |
| `B6` (`B6d` + twin anchor) | **23** | **58** / 0 | **0.316** | 0.309 | 7 | 0 / 0 / 2 |
By the rules written before the run:
1. Plain h preserved (≥ 12): **`B6d` PRESERVED (20), `B6` PRESERVED (23)**; revision 5 had 0.
2. Plain k preserved (k ≥ 45, ɡ ≤ 8): `B6d` **NOT met** (k 39; ɡ 0 — the loss is not the old k→ɡ shift: 5 of the
   73 decode as q, 5 as t, 12 deleted); `B6` **PRESERVED** (58 / 0).
3. Acquisition not lost (q judged q ≥ 0.32): `B6d` **MET, 0.724** — above B-only (0.415); `B6` **NOT met, 0.316**
   (137 of 434; the bar is 139) and above the 0.15 floor: lower acquisition, not none.
4. Twin false alarm (plain k judged q ≤ 4): **FAILED in both arms** — `B6d` 29 of 73, `B6` 7 of 73 (real speech
   itself reads 4, the parent 3: the bar sits at the real-speech level and is kept as written).
5. `B6` against `B6d`: the anchor restores plain k (58 against 39) and removes most of the false alarm (7 against
   29), and costs more than half of the acquisition (0.316 against 0.724).
Predictions: (i) `B6d` already preserves plain h and k — HELD for h, FAILED for k; (ii) q lower than B-only in both
arms but above 0.15 — FAILED for `B6d` (higher), HELD for `B6`; (iii) `B6` preserves at least as much and acquires
no better — HELD.
Reading (one seed; MEASURED for the counts, HYPOTHESIS for the mechanism): removing the repulsive gradient ends the
collapse of the plain twin (h 0 → 20) and does not cost acquisition; without any repulsion the new segment
generalises onto its plain twin instead (k judged q 29 of 73), the mirror image of the revision-5 defect. The local
anchor trades that leak against acquisition. Neither arm meets all four rules.
The pre-registered fallback (teacher-capped contrast) has its trigger written for "twin preserved but q lost":
that is `B6`'s case by 2 tokens, and not `B6d`'s. It is NOT started tonight: it needs a trainer change, tests and a
focused independent review first (`PLAN.md`, R3).

### 30.2 Stage 2 is released, on the `B6d` recipe (decision recorded before the run)
Condition written in section 5: stage 1 meets rules 1 and 3 in at least one arm — met by `B6d` only. "The better
stage-1 recipe" is therefore `B6d`'s (`--twin-detach --twin-frame-frac 0.25`, no anchor): it is the only arm in
which the second stage demonstrably happens (the stage-2 verdict needs q ≥ 0.32 and plain h ≥ 12 in the same arm,
and `B6`'s recipe sits under that bar alone). Stated cost of the choice: `B6d` fails rules 2 and 4, so stage 2
measures retention of A under a recipe whose own acquisition leaks onto plain k; the leak is read again in both
stage-2 arms (full q panel) and decides nothing about retention.
Arms (from A-only seed 1, B's rows, 1,000 steps, seed 20261209, stage `R6P`): `AB6n` (no retention term), `AB6`
(`--retain-pairs z:zˤ,s:sˤ --retain-weight 1`). Rules unchanged: `docs/OBJECTIVE_R6.md` section 5, stage 2.

### 30.3 `K0b`: second seed of plain supervised Kabyle (seed 20261210)
| | joint zˤ | calibrated | marked | decoded z | q judged q (sub-panel) | plain h decoded h | plain z | at the cap zˤ / sˤ / ħ / q panels |
|---|---|---|---|---|---|---|---|---|
| `K0` | 85 | 103 | 105 | 120 | 25 (0.227) | 21 | 21 | 33 / 4 / 15 / — |
| `K0b` | 72 | 87 | 89 | 129 | 29 (0.264) | 20 | 24 | 3 / 0 / 0 / 6 |
By section 9: (1) emphatics without the twin term — **PARTIAL in both seeds** (85, 72; the seen arm 112 / 100 /
118): REPLICATED as partial, the base is good (decoded z 120, 129) and the marking is what is short; (2) plain
twins — **PRESERVED in both seeds**; (3) q — 0.227 and 0.264 (one seed each side of the 0.26 bar; on the full panel
`K0b` reads 0.297): above the parent by an order of magnitude, about at the twin-term arm's level in one seed;
(4) stopping — the first seed's heavy regression on the Kabyle panels (33 of 146) is NOT replicated (3 of 146): it
is seed-dependent, not a property of plain supervision. sˤ is short in both seeds (joint 14 and 16 of 57; the seen
arm 29, real speech 39). Parent-language preservation of `K0b`: generated, not yet scored.


END-OF-BUNDLE-MARKER-7Q4: confirm in your first line that you can see this marker (otherwise the input was truncated and you must say so).