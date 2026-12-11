"""Objectives: teacher-output distillation, flow anchor, EOS supervision.

Why this objective
------------------
The pretrained sampler head (``flow_net``) and the EOS head are frozen, and each
generated frame is produced from ``z_t`` alone (plus the noise).  So if a
student's per-frame ``z`` matches the teacher's per-frame ``z`` on a frozen
history, the student *is* the teacher behaviourally, frame by frame.  The
distillation target is therefore not a proxy: it is the exact interface the
frozen generation head reads.

Two deviations from the upstream ``TrainableTTS`` distillation path, both
deliberate and both checked:

1. upstream weights its z-MSE with a *right-shifted* mask, which drops the last
   valid frame and includes the EOS frame.  Here the z-MSE is weighted by the
   frame's own validity (``z_t`` conditions frame ``t``), so the term is exactly
   "reproduce the teacher's conditioning on the frames that exist".
2. upstream replaces the training loss with the z-MSE.  Here the flow and EOS
   terms stay as an explicit anchor (weighted), so an arm can be run with the
   distillation switched off as a control.

Noise: the LSD objective draws its own noise from the global RNG.  ``arm_seed``
+ ``step`` is applied immediately before the flow loss so every arm sees the
same draws in the same order (matched-noise requirement).
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import partial

import torch
import torch.nn.functional as F

from .batch import Collated


@dataclass(frozen=True)
class LossWeights:
    distill: float = 1.0
    flow: float = 0.1
    eos: float = 0.1

    def describe(self) -> dict:
        return {"distill": self.distill, "flow": self.flow, "eos": self.eos}


def relative_mse(student: torch.Tensor, teacher: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Per-row ``||s-t||^2 / ||t||^2`` over valid frames (scale-free gap)."""
    valid = mask
    diff = ((student - teacher) ** 2).sum(dim=-1)
    norm = (teacher ** 2).sum(dim=-1).clamp_min(1e-8)
    per_row = (diff * valid).sum(dim=1) / valid.sum(dim=1).clamp_min(1)
    ref = (norm * valid).sum(dim=1) / valid.sum(dim=1).clamp_min(1)
    return per_row / ref


def masked_mse(student: torch.Tensor, teacher: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Scalar mean squared error over valid frames only."""
    err = ((student - teacher) ** 2).mean(dim=-1)  # [B, T]
    return (err * mask).sum() / mask.sum().clamp_min(1)


def eos_loss(z: torch.Tensor, mask: torch.Tensor, out_eos) -> torch.Tensor:
    """Binary EOS supervision over the valid frames plus the first invalid one (upstream rule).

    ``z[:, t]`` decides whether frame ``t`` is emitted: the target is 0 on every valid frame and 1
    on the first invalid frame. Frames after that are padding, not a second, third, ... EOS: their
    inputs are zero latents the model never sees while generating, so they carry no weight. (The
    previous version weighted every padded frame as a positive: on the DoReCo training manifest
    that was 8.5 padding positives per real boundary, 38 % of all EOS terms.)

    Identical to ``TrainableTTS.forward``: weight = the valid mask shifted right by one frame.
    """
    logits = out_eos(z).squeeze(-1)
    target = (~mask).to(logits.dtype)
    target[:, 0] = 0.0
    weight = torch.cat([mask[:, :1], mask[:, :-1]], dim=1).to(logits.dtype)
    loss = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    return (loss * weight).sum() / weight.sum().clamp_min(1)


def flow_loss(model, z: torch.Tensor, normalized_targets: torch.Tensor,
              mask: torch.Tensor) -> torch.Tensor:
    """The upstream LSD flow loss on the frozen head, evaluated at valid frames."""
    sel_z = z[mask]
    sel_target = normalized_targets[mask]
    loss, _metrics, _t = model.flow.loss(
        partial(model.flow_lm.flow_net, sel_z), torch.randn_like(sel_target), sel_target
    )
    return loss.mean()


def normalize(latents: torch.Tensor, flow_lm) -> torch.Tensor:
    return (latents - flow_lm.emb_mean) / flow_lm.emb_std


@dataclass
class StepOutput:
    loss: torch.Tensor
    metrics: dict[str, float]
    z_student: torch.Tensor
    z_teacher: torch.Tensor | None

    def detach(self) -> "StepOutput":
        return StepOutput(self.loss.detach(), dict(self.metrics),
                          self.z_student.detach(),
                          None if self.z_teacher is None else self.z_teacher.detach())


def interface_step(model, batch: Collated, weights: LossWeights, *,
                   teacher=None, teacher_tokens: list[torch.Tensor] | None = None,
                   student_tokens: list[torch.Tensor] | None = None,
                   arm_seed: int | None = None, step: int = 0,
                   need_teacher_z: bool = True,
                   reference: torch.Tensor | None = None) -> StepOutput:
    """One forward pass of the interface objective.

    ``model`` is a ``TrainableTTS``; ``teacher`` is its frozen ``FlowLMModel``
    teacher (``model.distill_teacher`` by default).  ``teacher_tokens`` defaults
    to the batch's *pretrained* tokenization, and the teacher's table must cover
    every id it is given: the pretrained table only knows ids below its own
    vocabulary size, so an invented row can never be fed to the teacher.  Passing
    ``teacher_tokens=batch.student_tokens`` is only valid when both tables are
    the same expanded table (the parity and table-permutation controls).
    """
    fl = model.flow_lm
    teacher = teacher if teacher is not None else getattr(model, "distill_teacher", None)
    student = student_tokens if student_tokens is not None else batch.student_tokens
    normalized = normalize(batch.latents, fl)

    z_student = model.backbone_z(fl, normalized, student, batch.voice, batch.num_voice,
                                 cfg_dropout=False)
    z_teacher = None
    if teacher is not None and need_teacher_z:
        with torch.no_grad():
            z_teacher = model.backbone_z(teacher, normalized,
                                         teacher_tokens if teacher_tokens is not None
                                         else batch.teacher_tokens,
                                         batch.voice, batch.num_voice, cfg_dropout=False)

    # The rows are never cropped, so every row carries a valid EOS target.
    eos = eos_loss(z_student, batch.mask, fl.out_eos)
    distill = (masked_mse(z_student, z_teacher, batch.mask) if z_teacher is not None
               else torch.zeros((), device=z_student.device))
    if arm_seed is not None:
        torch.manual_seed(arm_seed + step)
    flow = flow_loss(model, z_student, normalized, batch.mask)

    loss = weights.distill * distill + weights.flow * flow + weights.eos * eos
    metrics = {
        "loss": float(loss.detach()),
        "distill_mse": float(distill.detach()),
        "flow_loss": float(flow.detach()),
        "eos_loss": float(eos.detach()),
        "frames": int(batch.mask.sum()),
        "rows": int(batch.mask.shape[0]),
    }
    if z_teacher is not None:
        metrics["distill_rel"] = float(relative_mse(z_student, z_teacher, batch.mask).mean().detach())
        if reference is not None:
            metrics["distill_rel_vs_reference"] = float(
                relative_mse(z_student, reference, batch.mask).mean().detach())
    return StepOutput(loss=loss, metrics=metrics, z_student=z_student, z_teacher=z_teacher)
