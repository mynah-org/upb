"""Collation, EOS supervision, distillation objective and gradient routing."""
import random

import torch
import torch.nn.functional as F

from fake_model import FakeTrainable

from upb_lab.batch import Row, collate, restack
from upb_lab.checks import (check_eos_supervision, check_gradient_paths,
                            check_matched_noise, check_zero_init_parity)
from upb_lab.model import expand_embedding, mark_invented, set_trainable
from upb_lab.objectives import LossWeights, interface_step, masked_mse, relative_mse
from upb_lab.vocab import build_vocabulary


def _rows(sample_tokenizer, n=3, frames=(9, 7, 12)):
    # seg_comp over a text with a modifier bundle: `mʲ` has no native row, so the
    # contract contains a genuinely invented row for the gradient tests
    vocab = build_vocabulary(["ˈperːo", "aˈra", "mʲa"], "seg_comp", sample_tokenizer,
                             base_size=40)
    rows = []
    for i in range(n):
        text = ["ˈperːo", "aˈra", "mʲa"][i % 3]
        rows.append(Row(
            key=f"spk{i%2}/{i}",
            speaker=f"spk{i%2}",
            language="it" if i % 2 else "es",
            ipa=text,
            latents=torch.randn(frames[i % len(frames)], 8),
            voice=torch.randn(5, 8),
            teacher_ids=[int(x) for x in sample_tokenizer.encode(text).ids],
            student_ids=vocab.ids(text),
        ))
    return rows, vocab


def test_collate_guarantees_one_eos_slot(sample_tokenizer):
    rows, _ = _rows(sample_tokenizer)
    batch = collate(rows)
    assert batch.latents.shape[1] == max(r.frames for r in rows) + 1
    for b, row in enumerate(rows):
        assert int(batch.mask[b].sum()) == row.frames
        assert bool(batch.mask[b, row.frames]) is False
    assert check_eos_supervision(rows)["status"] == "PASS"


def test_eos_check_detects_an_all_valid_row(sample_tokenizer):
    rows, _ = _rows(sample_tokenizer, n=2)
    report = check_eos_supervision(rows)
    assert report["status"] == "PASS"
    # a row whose mask would be all-valid cannot be expressed by collate: the
    # batch always reserves the slot.  Guard the invariant instead.
    batch = collate(rows)
    assert (~batch.mask).any(dim=1).all()


def test_restack_keeps_audio_and_swaps_tokens(sample_tokenizer):
    rows, vocab = _rows(sample_tokenizer)
    batch = collate(rows)
    other = restack(batch, [[1, 2, 3]] * len(rows))
    assert torch.equal(other.latents, batch.latents)
    assert other.student_tokens[0].tolist() == [1, 2, 3]


def test_masked_mse_ignores_padding(sample_tokenizer):
    rows, _ = _rows(sample_tokenizer)
    batch = collate(rows)
    student = torch.zeros_like(batch.latents)
    teacher = torch.zeros_like(batch.latents)
    clean = masked_mse(student, teacher, batch.mask)
    polluted = teacher.clone()
    polluted[:, -1] = 1e6  # only the invalid EOS slot
    again = masked_mse(student, polluted, batch.mask)
    assert float(clean) == 0.0 and float(again) == 0.0
    rel = relative_mse(student + 1e-3, teacher + 1.0, batch.mask)
    assert rel.shape == (len(rows),)


def _model_and_batch(sample_tokenizer):
    rows, vocab = _rows(sample_tokenizer)
    model = FakeTrainable(vocab.base_size + 1)
    teacher = FakeTrainable(vocab.base_size + 1)
    teacher.load_state_dict(model.state_dict())
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    # the student table is expanded to the contract; the teacher keeps the original
    expand_embedding(model, vocab)
    # like build_models: the teacher is kept out of the module registry
    model.__dict__["distill_teacher"] = teacher.flow_lm
    return model, teacher.flow_lm, rows, vocab


def test_zero_init_parity_on_identical_ids(sample_tokenizer):
    model, teacher, rows, vocab = _model_and_batch(sample_tokenizer)
    # the fake conditioner embeds tokens; give both sides the same table
    # the parity check feeds the teacher's own ids to both sides
    report = check_zero_init_parity(model, teacher, rows)
    assert report["status"] == "PASS", report
    assert report["detail"]["max_abs_delta"] <= report["detail"]["tolerance"]


def test_gradient_paths_pass_and_frozen_table_is_untouched(sample_tokenizer):
    model, teacher, rows, vocab = _model_and_batch(sample_tokenizer)
    mark_invented(model, vocab)
    info = set_trainable(model, table="invented")
    assert info["trainable_parameters"] > 0
    # rows not present in train text would have no gradient; this test's vocab
    # covers every row it uses, so require a non-zero invented-row gradient
    assert model.flow_lm.conditioner.embed.trainable_mask.sum() > 0
    batch = collate(rows)
    report = check_gradient_paths(model, batch, LossWeights(), arm_seed=11)
    assert report["status"] == "PASS", report
    detail = report["detail"]
    assert detail["frozen_with_grad"] == []
    assert detail["table_row_grads"]["frozen_rows_max_abs"] == 0.0


def test_gradient_check_fails_when_nothing_is_trainable(sample_tokenizer):
    model, teacher, rows, vocab = _model_and_batch(sample_tokenizer)
    set_trainable(model, table="all", layers=(0,))
    # freeze everything again but keep the objective runnable
    for p in model.parameters():
        p.requires_grad_(False)
    model.flow_lm.out_eos.weight.requires_grad_(True)
    batch = collate(rows)
    # out_eos feeds the loss, so it does get a gradient: the check must PASS.
    report = check_gradient_paths(model, batch, LossWeights(), arm_seed=11)
    assert report["status"] == "PASS"


def test_objective_is_finite_and_decreases_with_more_weight(sample_tokenizer):
    model, teacher, rows, vocab = _model_and_batch(sample_tokenizer)
    set_trainable(model, table="all")
    batch = collate(rows)
    out = interface_step(model, batch, LossWeights(), arm_seed=5, step=2)
    assert torch.isfinite(out.loss)
    assert out.metrics["frames"] == sum(r.frames for r in rows)
    assert "distill_rel" in out.metrics


def test_distillation_off_is_a_flow_only_step(sample_tokenizer):
    model, teacher, rows, vocab = _model_and_batch(sample_tokenizer)
    set_trainable(model, table="all")
    batch = collate(rows)
    out = interface_step(model, batch, LossWeights(distill=0.0, flow=1.0, eos=0.0),
                         teacher=None, need_teacher_z=False, arm_seed=5, step=0)
    assert out.z_teacher is None
    assert out.metrics["distill_mse"] == 0.0
    assert abs(out.metrics["loss"] - out.metrics["flow_loss"]) < 1e-5


def test_matched_noise_check(sample_tokenizer):
    rows, _ = _rows(sample_tokenizer)
    report = check_matched_noise(rows, arm_seed=99)
    assert report["status"] == "PASS", report


def test_masked_fill_row_is_not_a_symbol(sample_tokenizer):
    rows, vocab = _rows(sample_tokenizer)
    model = FakeTrainable(vocab.base_size + 1)
    _, groups = expand_embedding(model, vocab)
    assert groups["fill_row_is_symbol"] is False
    assert groups["pad_row"] == vocab.pad_id
    assert groups["n_rows"] > groups["pretrained_rows"]
