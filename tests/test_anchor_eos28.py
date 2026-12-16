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


def test_anchor_eos_weighted_ratio_is_lambda_times_ratio():
    # Neon impl-review B2: the calibration quantity is lambda * anchor_eos_ratio,
    # i.e. the anchor term actually added to the loss over the weighted native EOS BCE.
    student, teacher = _student_teacher()
    _, m = O.native_loss3(student, _Enc(), _batch(), assemble=_assemble, eos_weight=0.1, anchor=_anchor(teacher, 0.0, 0.2))
    assert m["anchor_eos_weighted_ratio"] == pytest.approx(0.2 * m["anchor_eos_ratio"])
    assert m["anchor_eos_weighted_ratio"] == pytest.approx(0.2 * 12.25 / (0.1 * m["eos"]))


def test_anchor_eos_ratios_are_zero_when_native_eos_weight_is_zero():
    student, teacher = _student_teacher()
    _, m = O.native_loss3(student, _Enc(), _batch(), assemble=_assemble, eos_weight=0.0, anchor=_anchor(teacher, 0.0, 0.2))
    assert m["anchor_eos_ratio"] == 0.0 and m["anchor_eos_weighted_ratio"] == 0.0
    assert m["anchor_eos"] == pytest.approx(12.25)
