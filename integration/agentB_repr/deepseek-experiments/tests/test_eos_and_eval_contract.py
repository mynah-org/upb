"""Regressions for two contract defects found by the cross-package audit.

1. ``eos_loss`` weighted every padded frame as a positive EOS target (docstring and upstream:
   only the first invalid frame). In a mixed-length batch the loss then depended on logits at
   positions the sampler can never reach.
2. ``evaluate.py`` generated the student at cfg=1 only and classified it against the teacher at
   cfg=2.
"""
import importlib.util
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

from upb_lab.objectives import eos_loss

ROOT = Path(__file__).resolve().parents[1]


def _mask(lengths, width):
    return torch.arange(width)[None, :] < torch.tensor(lengths)[:, None]


def _identity_head(z):
    return z[..., :1]


def test_eos_loss_ignores_frames_after_the_first_invalid_one():
    mask = _mask([3, 6], 7)  # row 0: frames 0-2 valid, 3 = EOS target, 4-6 = padding
    logits = torch.randn(2, 7, 1)
    changed = logits.clone()
    changed[0, 4:] = -25.0  # confidently "no EOS" on padding: must not matter
    assert torch.equal(eos_loss(logits, mask, _identity_head), eos_loss(changed, mask, _identity_head))


def test_eos_loss_equals_the_upstream_formula():
    mask = _mask([2, 5, 4], 6)
    logits = torch.randn(3, 6, 1)
    is_eos = ~mask
    is_eos[:, 0] = False
    shifted = torch.cat([mask[:, :1], mask[:, :-1]], dim=1)
    lg = logits.squeeze(-1)
    upstream = ((is_eos * F.softplus(-lg) + ~is_eos * F.softplus(lg)) * shifted).sum() / shifted.sum()
    assert torch.allclose(eos_loss(logits, mask, _identity_head), upstream, atol=1e-6)


def test_eos_loss_has_exactly_one_positive_per_row():
    mask = _mask([3, 6], 7)
    # logits that are right on valid frames and the boundary, and wrong only on padding
    logits = torch.full((2, 7, 1), -30.0)
    logits[0, 3] = 30.0
    logits[1, 6] = 30.0
    assert float(eos_loss(logits, mask, _identity_head)) < 1e-6


def _evaluate():
    spec = importlib.util.spec_from_file_location("ds_evaluate", ROOT / "pkgA_interface" / "evaluate.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["ds_evaluate"] = module
    spec.loader.exec_module(module)
    return module


def _records():
    out = []
    for arm, cfg, seconds in (("student", 1.0, 9.0), ("student_cfg2", 2.0, 3.1),
                              ("teacher_cfg1", 1.0, 8.0), ("teacher_cfg2", 2.0, 3.0)):
        out.append({"key": "spk/a.wav", "seed": 11, "arm": arm, "cfg": cfg, "frames": int(seconds * 12.5),
                    "audio_seconds": seconds, "max_frames_hit": False})
    return out


def test_student_is_compared_with_the_teacher_at_the_same_cfg():
    evaluate = _evaluate()
    summary = evaluate.summarise(_records())
    assert abs(summary["delta_student_cfg2_vs_teacher_cfg2"]["mean"] - 0.1) < 1e-9
    assert abs(summary["delta_student_vs_teacher_cfg1"]["mean"] - 1.0) < 1e-9
    assert abs(summary["delta_vs_teacher_cfg2"]["mean"] - 6.0) < 1e-9  # legacy, mixed regime: kept, labelled


def test_classification_uses_the_matched_regime():
    evaluate = _evaluate()
    summary = evaluate.summarise(_records())
    asr = {"status": "MEASURED", "cer": {"student": 0.50, "student_cfg2": 0.10, "teacher_cfg1": 0.45,
                                         "teacher_cfg2": 0.10}}
    verdict, reasons = evaluate.classify(summary, asr)
    assert verdict == "VALID_FREE_RUNNING_RETAINED", reasons
    asr["cer"]["student_cfg2"] = 0.20
    assert evaluate.classify(summary, asr)[0] == "VALID_FREE_RUNNING_DEGRADED"
