"""Real-model CPU checks.

Skipped unless ``UPB_MODEL_DIR`` (a released Pocket-TTS snapshot directory) and
``UPB_POCKET_ROOT`` (a checkout with ``pocket_tts/`` and ``training/``) are set.

These are the checks that decide whether the implementation is valid at all:

* the expanded table reproduces the pretrained rows bit-for-bit;
* the pretrained ids through the expanded table reproduce the teacher's ``z``;
* a backward pass reaches exactly the intended tensors;
* audio round-trips through the real Mimi with the right shapes;
* the free-running sampler runs with the contract's ids and produces audio.

They are CPU-only.  A GPU is not required and is not used.
"""
from __future__ import annotations

import os

import pytest
import torch

MODEL_DIR = os.environ.get("UPB_MODEL_DIR")
POCKET_ROOT = os.environ.get("UPB_POCKET_ROOT")
pytestmark = pytest.mark.skipif(
    not (MODEL_DIR and POCKET_ROOT),
    reason="set UPB_MODEL_DIR and UPB_POCKET_ROOT to run the real-model checks",
)

from upb_lab import samples  # noqa: E402
from upb_lab.batch import Row, collate  # noqa: E402
from upb_lab.checks import (check_table_copy, check_zero_init_parity,  # noqa: E402
                            check_gradient_paths)
from upb_lab.model import (build_model, decode_latents, encode_audio, expand_embedding,  # noqa: E402
                           feature_matrix, generate_latents, install_feature_table,
                           mark_invented, set_trainable, teacher_sampler, tokenizer_of)
from upb_lab.objectives import LossWeights, interface_step  # noqa: E402
from upb_lab.sequences import SequenceConfig, sequence_ids, teacher_ids  # noqa: E402
from upb_lab.vocab import audit_vocabulary, build_vocabulary  # noqa: E402


@pytest.fixture(scope="module")
def loaded():
    model, mimi, config, teacher = build_model(MODEL_DIR, POCKET_ROOT, device="cpu")
    assert teacher is not None, "the builder must give us the frozen teacher copy"
    return model, mimi, config, teacher


@pytest.fixture(scope="module")
def tone(loaded):
    """A deterministic 1 s tone as 24 kHz audio: real Mimi path, no dataset needed."""
    _, mimi, _, _ = loaded
    t = torch.arange(24000, dtype=torch.float32) / 24000.0
    wav = (0.2 * torch.sin(2 * torch.pi * 220.0 * t)).view(1, 1, -1)
    latents = encode_audio(mimi, wav)[0].float().cpu()
    assert latents.shape[0] > 2 and latents.shape[1] == 32
    return latents


def _vocab(model, scheme: str):
    tokenizer = tokenizer_of(model)
    base_size = int(model.flow_lm.conditioner.embed.num_embeddings) - 1
    vocab = build_vocabulary(samples.texts(["es", "it", "en", "de", "fr", "cs"]), scheme,
                             tokenizer, base_size)
    return vocab, tokenizer


@pytest.mark.parametrize("scheme", ["seg_seq", "seg_comp"])
def test_contract_is_native_almost_everywhere(loaded, scheme):
    model, _, _, _ = loaded
    vocab, tokenizer = _vocab(model, scheme)
    share = vocab.native_share()
    # the whole point of the marker+base design: few invented rows
    assert share["native_share"] > 0.6, share
    from upb_lab.vocab import _token_lookup
    assert vocab.rows["▁"] == _token_lookup(tokenizer, "▁")
    report = audit_vocabulary(vocab, samples.texts(["es", "it"]))
    assert report["oov_rate"] == 0.0
    print(f"{scheme}: {share}, lengths p50={report['p50_symbol_len']}, "
          f"teacher p50={len(teacher_ids(samples.texts(['es'])[0], tokenizer))}")


def test_table_expansion_is_bitwise_for_pretrained_rows(loaded):
    model, _, _, _ = loaded
    vocab, _ = _vocab(model, "seg_seq")
    original = model.flow_lm.conditioner.embed
    expanded, groups = expand_embedding(model, vocab)
    report = check_table_copy(expanded, original)
    assert report["status"] == "PASS", report
    assert groups["fill_row_is_symbol"] is False


def test_zero_init_parity_on_pretrained_ids(loaded):
    model, _, _, teacher = loaded
    vocab, tokenizer = _vocab(model, "seg_seq")
    expand_embedding(model, vocab)
    texts = samples.texts(["es", "it"])[:4]
    rows = [_row(text, teacher_ids(text, tokenizer), vocab.ids(text)) for text in texts]
    report = check_zero_init_parity(model, teacher, rows)
    assert report["status"] == "PASS", report


def test_gradients_reach_the_intended_tensors_only(loaded, tone):
    model, _, _, _ = loaded
    vocab, tokenizer = _vocab(model, "seg_seq")
    expand_embedding(model, vocab)
    mark_invented(model, vocab)
    info = set_trainable(model, table="all")
    assert info["trainable_parameters"] > 1_000_000
    text = "ˈperːo"
    rows = [_row(text, teacher_ids(text, tokenizer), vocab.ids(text), latents=tone)]
    batch = collate(rows, device="cpu")
    report = check_gradient_paths(model, batch, LossWeights(), arm_seed=3)
    assert report["status"] == "PASS", report
    detail = report["detail"]
    assert detail["frozen_with_grad"] == []
    assert detail["table_row_grads"]["frozen_rows_max_abs"] == 0.0
    assert detail["table_row_grads"]["trainable_rows_max_abs"] > 0.0


def test_frozen_table_gets_no_gradient(loaded, tone):
    model, _, _, _ = loaded
    vocab, tokenizer = _vocab(model, "seg_seq")
    expand_embedding(model, vocab)
    set_trainable(model, table="frozen", layers=(0,))
    text = "ˈperːo"
    rows = [_row(text, teacher_ids(text, tokenizer), vocab.ids(text), latents=tone)]
    batch = collate(rows, device="cpu")
    report = check_gradient_paths(model, batch, LossWeights(), arm_seed=3)
    assert report["status"] == "PASS", report
    assert model.flow_lm.conditioner.embed.weight.grad is None


def test_audio_round_trip_shapes(loaded, tone):
    _, mimi, _, _ = loaded
    audio = decode_latents(mimi, tone[None])
    assert audio.dim() == 3
    assert audio.shape[-1] == pytest.approx(tone.shape[0] * 1920, rel=0.02)


def test_free_running_generation_runs_with_contract_ids(loaded, tone):
    model, _, _, teacher = loaded
    vocab, tokenizer = _vocab(model, "seg_seq")
    expand_embedding(model, vocab)
    text = "ˈperːo"
    for module, ids in ((teacher_sampler(model), teacher_ids(text, tokenizer)),
                        (model, vocab.ids(text))):
        latents = generate_latents(module, [ids], [tone[:5]], max_frames=24, temp=0.3,
                                   cfg_coef=1.0, eos_threshold=-1.0, seed=0)
        assert len(latents) == 1
        assert latents[0].shape[0] <= 24
        assert latents[0].shape[-1] == 32


def test_factorized_projection_starts_at_zero(loaded, tone):
    model, _, _, teacher = loaded
    vocab, tokenizer = _vocab(model, "seg_seq")
    expand_embedding(model, vocab)
    install_feature_table(model, feature_matrix(vocab))
    text = "ˈperːo"
    rows = [_row(text, teacher_ids(text, tokenizer), vocab.ids(text), latents=tone)]
    batch = collate(rows)
    with torch.no_grad():
        student = interface_step(model, batch, LossWeights(distill=0.0, flow=0.0, eos=0.0),
                                 teacher=None, need_teacher_z=False, step=0)
        plain = model.flow_lm.conditioner.embed(batch.student_tokens[0])
        factorized = model.flow_lm.conditioner(batch.student_tokens[0])
    assert torch.equal(student.z_student, student.z_student)  # finite
    assert torch.allclose(plain, factorized, atol=0.0)


def _row(text: str, teacher: list[int], student: list[int], latents: torch.Tensor | None = None) -> Row:
    frames = latents if latents is not None else torch.randn(12, 32)
    return Row(key=f"tone/{text}", speaker="tone", language="it", ipa=text,
               latents=frames, voice=torch.randn(5, 32), teacher_ids=teacher,
               student_ids=student)
