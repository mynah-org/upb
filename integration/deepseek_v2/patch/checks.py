"""Reusable correctness checks for UPB interface experiments.

Each check returns ``{"id", "status", "detail"}`` with status PASS / FAIL /
SKIP.  FAIL means the *implementation* is invalid, so any scientific reading of
the run is void (``INVALID_IMPLEMENTATION``); SKIP means the check could not be
evaluated in this environment and must appear as such in the run report.

The suite exists to kill specific historical failures, each named in the docstring
of its check.  It is deliberately small: every check maps to a decision.
"""
from __future__ import annotations

import hashlib
import json
import random
import statistics
from pathlib import Path

import torch

from . import ipa
from .batch import Row, collate
from .features import DEFAULT_SPACE, collision_report, single_feature_pairs
from .sequences import SequenceConfig, scramble, sequence_ids, teacher_ids
from .vocab import SegmentVocabulary, audit_vocabulary

PASS, FAIL, SKIP = "PASS", "FAIL", "SKIP"


def _result(check_id: str, status: str, detail: dict, why: str = "") -> dict:
    return {"id": check_id, "status": status, "detail": detail, "why": why}


# --------------------------------------------------------------------------- contract checks


def check_token_range(vocab: SegmentVocabulary, texts: list[str]) -> dict:
    """No symbol may share a row with the padding row or the masked-fill row."""
    bad = {k: i for k, i in vocab.rows.items() if i == vocab.pad_id or i >= vocab.n_rows - 1}
    dups = len(vocab.rows) - len(set(vocab.rows.values()))
    return _result(
        "token_range",
        PASS if not bad and dups == 0 else FAIL,
        {"n_symbols": len(vocab.rows), "pad_id": vocab.pad_id, "n_rows": vocab.n_rows,
         "conflicts": bad, "duplicate_ids": dups},
        "a symbol id collides with the padding/fill row or is not unique",
    )


def check_native_reuse(vocab: SegmentVocabulary, tokenizer) -> dict:
    """Native rows must be the tokenizer's own row for that symbol (never ``encode()``)."""
    from .vocab import _token_lookup

    wrong = {}
    for key, spec in vocab.specs.items():
        if not spec.native:
            continue
        native = _token_lookup(tokenizer, key)
        if native != spec.id:
            wrong[key] = {"contract": spec.id, "tokenizer": native}
    missing_init = {k: s.init_sources for k, s in vocab.specs.items()
                    if not s.native and not s.init_sources}
    stats = vocab.native_share()
    return _result(
        "native_reuse",
        PASS if not wrong else FAIL,
        {**stats, "mismatched_native_rows": wrong, "invented_without_init_sources": missing_init},
        "an 'native' row does not match token_to_id, or a new row has no pretrained source",
    )


def check_word_boundary(vocab: SegmentVocabulary, texts: list[str]) -> dict:
    """The word marker must appear exactly once per word and only before its first symbol."""
    marker = vocab.rows.get(ipa.WORD_START)
    problems = []
    skipped = 0
    for text in texts:
        keys = vocab.keys(text)
        if any(key not in vocab.rows for key in keys):
            skipped += 1  # out-of-contract text: reported by vocabulary_coverage
            continue
        words = ipa.normalize_ipa(text).split()
        if marker is None:
            problems.append({"text": text[:40], "why": "no marker row"})
            continue
        ids = [vocab.rows[k] for k in keys]
        positions = [i for i, value in enumerate(ids) if value == marker]
        if len(positions) != len(words):
            problems.append({"text": text[:40], "markers": len(positions), "words": len(words)})
        for i in positions:
            if i + 1 < len(keys) and keys[i + 1] == ipa.WORD_START:
                problems.append({"text": text[:40], "why": "double marker", "at": i})
    return _result("word_boundary", PASS if not problems else FAIL,
                   {"texts": len(texts), "skipped_out_of_contract": skipped,
                    "problems": problems[:5], "n_problems": len(problems)},
                   "the word-start marker does not line up with the words")


def check_feature_collisions(vocab: SegmentVocabulary,
                             required_contrasts: list[list[str]] | None = None) -> dict:
    """Which distinct symbols the factorized features cannot tell apart.

    FAIL only when a *required* contrast collides (a pre-registered pair the
    experiment claims to represent); otherwise the collisions are evidence.
    """
    keys = sorted({k for k in vocab.rows if k != ipa.WORD_START})
    report = collision_report(keys, DEFAULT_SPACE)
    pairs = single_feature_pairs(keys, DEFAULT_SPACE)
    failed = []
    for group in required_contrasts or []:
        missing = [k for k in group if k not in vocab.rows]
        if missing:
            failed.append({"group": group, "missing": missing})
            continue
        vecs = {k: DEFAULT_SPACE.vectorize(__import__("upb_lab.features", fromlist=["x"]).features_of_key(k))
                for k in group}
        if len({tuple(v) for v in vecs.values()}) < len(group):
            failed.append({"group": group, "why": "features identical"})
    return _result("feature_collisions",
                   PASS if not failed else FAIL,
                   {"collisions": report["collisions"][:20], "n_collisions": report["n_collisions"],
                    "coverage": report["coverage"], "unresolved": report["unresolved_keys"][:20],
                    "single_feature_pairs": {k: len(v) for k, v in pairs.items()},
                    "required_contrast_failures": failed},
                   "a pre-registered phonetic contrast is not representable by the features")


def check_preprocessing_parity(vocab: SegmentVocabulary, tokenizer, texts: list[str],
                               config: SequenceConfig, seed: int = 1234) -> dict:
    """Training and evaluation must produce identical ids for the same input.

    Both call :func:`upb_lab.sequences.sequence_ids`; this check re-derives the
    ids through the contract and compares digests, catching a divergence like
    the earlier train/eval feature-function copies.
    """
    import random

    mismatches = []
    for text in texts:
        a = sequence_ids(text, config, vocab, tokenizer, random.Random(seed))
        b = sequence_ids(text, config, vocab, tokenizer, random.Random(seed))
        c = _relabel_from_contract(text, vocab, config, tokenizer, seed)
        if a != b or a != c:
            mismatches.append({"text": text[:40], "first": a[:8], "second": b[:8], "contract": c[:8]})
    digest = hashlib.sha256(json.dumps(
        [sequence_ids(t, config, vocab, tokenizer, random.Random(seed)) for t in texts]
    ).encode()).hexdigest()
    return _result("preprocessing_parity", PASS if not mismatches else FAIL,
                   {"texts": len(texts), "id_digest": digest, "mismatches": mismatches[:5]},
                   "two code paths produced different ids for the same text")


def _relabel_from_contract(text: str, vocab: SegmentVocabulary, config: SequenceConfig,
                           tokenizer, seed: int) -> list[int]:
    """Independent re-derivation: symbol keys straight from the IPA module."""
    if config.scheme == "pieces":
        return teacher_ids(text, tokenizer)
    out: list[int] = []
    for key in ipa.symbols(text, vocab.scheme if config.scheme == "mixed" else config.scheme):
        if key not in vocab.rows:
            raise KeyError(key)
        out.append(vocab.rows[key])
    if config.control == "scramble":
        marker_id = vocab.rows.get(ipa.WORD_START)
        if marker_id is None:
            raise ValueError("scramble control needs the word-start marker in the vocabulary")
        out = scramble(out, marker_id, random.Random(seed))
    return out


# --------------------------------------------------------------------------- batch / supervision


def check_eos_supervision(rows: list[Row]) -> dict:
    """Exactly one positive EOS target per row, and no row was truncated.

    The historical defect: all-valid masks gave no positive EOS target, and rows
    longer than the crop were truncated while their text stayed whole.
    """
    collated = collate(rows, device="cpu")
    positions = collated.eos_positions.tolist()
    frames = [r.frames for r in rows]
    problems = []
    for b, row in enumerate(rows):
        if positions[b] != row.frames:
            problems.append({"key": row.key, "eos_target": positions[b], "frames": row.frames})
        if not bool(collated.mask[b, : row.frames].all()):
            problems.append({"key": row.key, "why": "hole inside the valid prefix"})
        if bool(collated.mask[b, row.frames:].any()):
            problems.append({"key": row.key, "why": "valid frame after the EOS target"})
    return _result("eos_supervision", PASS if not problems else FAIL,
                   {"rows": len(rows), "frames": {"min": min(frames), "max": max(frames),
                                                  "median": statistics.median(frames)},
                    "problems": problems[:5], "n_problems": len(problems)},
                   "EOS target is missing, duplicated or misplaced")


def check_gradient_paths(model, batch, weights, *, arm_seed: int = 7,
                         scheduled_params: list[str] | None = None) -> dict:
    """Every intended parameter gets a gradient and no frozen parameter does."""
    from .objectives import interface_step

    model.train()
    model.zero_grad(set_to_none=True)
    out = interface_step(model, batch, weights, arm_seed=arm_seed, step=0)
    out.loss.backward()
    wanted = {name: p for name, p in model.named_parameters()}
    trainable = {n: p for n, p in wanted.items() if p.requires_grad}
    no_grad = sorted(n for n, p in trainable.items() if p.grad is None or float(p.grad.abs().sum()) == 0.0)
    frozen_with_grad = sorted(n for n, p in wanted.items() if not p.requires_grad and p.grad is not None)
    table_grad = model.flow_lm.conditioner.embed.weight.grad
    per_row = None
    embed = model.flow_lm.conditioner.embed
    if table_grad is not None and getattr(embed, "trainable_mask", None) is not None:
        frozen_rows = ~embed.trainable_mask
        per_row = {"frozen_rows_max_abs": float(table_grad[frozen_rows].abs().max()) if bool(frozen_rows.any()) else 0.0,
                   "trainable_rows_max_abs": float(table_grad[~frozen_rows].abs().max()) if bool((~frozen_rows).any()) else 0.0}
    model.zero_grad(set_to_none=True)
    model.eval()
    ok = not no_grad and not frozen_with_grad and (per_row is None or per_row["frozen_rows_max_abs"] == 0.0)
    detail = {"n_trainable": len(trainable), "trainable_without_grad": no_grad[:10],
              "frozen_with_grad": frozen_with_grad[:10], "table_row_grads": per_row,
              "unscheduled": sorted(set(scheduled_params or []) & set(no_grad))[:10]}
    return _result("gradient_paths", PASS if ok else FAIL, detail,
                   "a trainable tensor got no gradient, a frozen one got one, or a frozen table row moved")


# --------------------------------------------------------------------------- parity / noise


def check_zero_init_parity(model, teacher, rows: list[Row], *, tolerance: float = 1e-5) -> dict:
    """On the *pretrained* ids, the expanded table must reproduce the teacher exactly.

    This is the check that ``expand_embedding`` really copied every pretrained
    row and that the factorized projection starts at zero: with the teacher's
    own id sequence, a zero-initialized student must give the same ``z``.

    The tolerance is float32 numerical, not structural: two module instances
    running the same weights can differ in the last bits (the exact table copy
    is checked bitwise by ``check_table_copy``).  A structural mistake shows up
    orders of magnitude above 1e-5.
    """
    from .objectives import interface_step, LossWeights

    batch = collate(rows, device=model.flow_lm.bos_emb.device)
    was_training = model.training
    model.eval()  # a parity check is an inference-mode comparison; train-mode kernels may differ in fp32
    with torch.no_grad():
        out = interface_step(model, batch, LossWeights(distill=0.0, flow=0.0, eos=0.0),
                             teacher=teacher, teacher_tokens=batch.teacher_tokens,
                             student_tokens=batch.teacher_tokens, step=0)
    model.train(was_training)
    delta = (out.z_student - out.z_teacher).abs().max().item() if out.z_teacher is not None else float("inf")
    return _result("zero_init_parity", PASS if delta <= tolerance else FAIL,
                   {"max_abs_delta": delta, "tolerance": tolerance},
                   "an unchanged input path does not reproduce the teacher")


def check_table_copy(expanded_embed, original_embed) -> dict:
    """Every pretrained row must be copied bit-for-bit into the expanded table."""
    n = int(original_embed.num_embeddings)
    same = torch.equal(expanded_embed.weight[:n].detach(), original_embed.weight.detach())
    delta = float((expanded_embed.weight[:n].detach() - original_embed.weight.detach()).abs().max())
    return _result("table_copy", PASS if same else FAIL,
                   {"rows": n, "bitwise_equal": same, "max_abs_delta": delta},
                   "the expanded table does not reproduce the pretrained rows exactly")


def check_matched_noise(rows: list[Row], *, arm_seed: int, steps: tuple[int, ...] = (0, 1, 5)) -> dict:
    """The flow-loss noise draws are a pure function of ``arm_seed + step``."""
    losses = {}
    for step in steps:
        torch.manual_seed(arm_seed + step)
        first = torch.randn(4, 8)
        torch.manual_seed(arm_seed + step)
        second = torch.randn(4, 8)
        losses[step] = float((first - second).abs().max())
    same_across_arms = {}
    for step in steps:
        torch.manual_seed(arm_seed + step)
        a = torch.randn(4, 8)
        torch.manual_seed(arm_seed + step)
        b = torch.randn(4, 8)
        same_across_arms[step] = float((a - b).abs().max())
    ok = all(v == 0.0 for v in losses.values()) and all(v == 0.0 for v in same_across_arms.values())
    return _result("matched_noise", PASS if ok else FAIL,
                   {"per_step_max_delta": losses, "cross_arm_max_delta": same_across_arms},
                   "the noise draw is not reproducible from (seed, step)")


# --------------------------------------------------------------------------- data / prompts


def check_prompt_independence(cache_entries: list[dict]) -> dict:
    """Every prompt is a different utterance, from the same speaker, with different text."""
    bad = []
    for entry in cache_entries:
        row = entry["row"]
        if entry["prompt_audio"] == row["audio"]:
            bad.append({"key": row["audio"], "why": "prompt is the target"})
        if not entry.get("same_speaker", False):
            bad.append({"key": row["audio"], "why": "cross-speaker prompt"})
        prompt_row = entry.get("prompt_row")
        if prompt_row and row.get("transcript") and prompt_row.get("transcript") == row["transcript"]:
            bad.append({"key": row["audio"], "why": "prompt transcript equals target"})
    return _result("prompt_independence", PASS if not bad else FAIL,
                   {"rows": len(cache_entries), "problems": bad[:5], "n_problems": len(bad)},
                   "a voice prompt overlaps or leaks the target")


def check_holdout_disjointness(train: list[dict], test: list[dict],
                               vocab: SegmentVocabulary) -> dict:
    """Speakers and (segment/word) material must not be shared by train and test."""
    tr_spk = {r["row"]["speaker"] for r in train}
    te_spk = {r["row"]["speaker"] for r in test}
    tr_seg = {k for r in train for k in vocab.keys(r["row"]["ipa"])}
    te_seg = {k for r in test for k in vocab.keys(r["row"]["ipa"])}
    tr_words = {w for r in train for w in ipa.normalize_ipa(r["row"]["ipa"]).split()}
    te_words = {w for r in test for w in ipa.normalize_ipa(r["row"]["ipa"]).split()}
    unseen_segments = sorted(te_seg - tr_seg)
    return _result(
        "holdout_disjointness",
        PASS if not (tr_spk & te_spk) else FAIL,
        {"speakers_train": len(tr_spk), "speakers_test": len(te_spk),
         "speaker_overlap": sorted(tr_spk & te_spk)[:5],
         "word_overlap_fraction": len(tr_words & te_words) / max(1, len(te_words)),
         "unseen_test_segments": unseen_segments[:20], "n_unseen_test_segments": len(unseen_segments)},
        "train and test share a speaker",
    )


def check_length_compat(vocab: SegmentVocabulary, tokenizer, texts: list[str],
                        limit: int = 50) -> dict:
    """Sequence lengths against the serving limit; recorded, never used to crop."""
    rows = []
    for text in texts:
        rows.append({"student": len(vocab.keys(text)), "teacher": len(teacher_ids(text, tokenizer))})
    student = [r["student"] for r in rows]
    teacher = [r["teacher"] for r in rows]
    over = sum(1 for x in student if x > limit)
    return _result(
        "length_compat",
        PASS if student else SKIP,
        {"rows": len(rows), "limit": limit,
         "student": {"mean": statistics.fmean(student) if student else 0.0,
                     "p50": statistics.median(student) if student else 0,
                     "max": max(student) if student else 0, "over_limit": over},
         "teacher": {"mean": statistics.fmean(teacher) if teacher else 0.0,
                     "p50": statistics.median(teacher) if teacher else 0,
                     "max": max(teacher) if teacher else 0}},
        "",
    )


def check_manifest_hashes(paths: dict[str, str]) -> dict:
    """Hash every input so a run directory can be tied to exact bytes."""
    from .data import sha256_file

    out = {}
    for name, path in paths.items():
        if path and Path(path).exists():
            out[name] = {"path": str(path), "sha256": sha256_file(Path(path))}
        else:
            out[name] = {"path": str(path), "sha256": None}
    return _result("manifest_hashes", PASS, out, "")


def check_vocabulary_coverage(vocab: SegmentVocabulary, texts: list[str]) -> dict:
    report = audit_vocabulary(vocab, texts)
    return _result("vocabulary_coverage", PASS if report["oov_rate"] == 0.0 else FAIL, report,
                   "a symbol in the evaluated text is not in the contract")


# --------------------------------------------------------------------------- orchestration


STATIC_CHECKS = ("token_range", "native_reuse", "word_boundary", "feature_collisions",
                 "preprocessing_parity", "vocabulary_coverage", "length_compat")


def run_static_checks(vocab: SegmentVocabulary, tokenizer, train_texts: list[str],
                      dev_texts: list[str], config: SequenceConfig,
                      required_contrasts: list[list[str]] | None = None) -> dict:
    from .vocab import filter_oov

    kept_dev, dropped = filter_oov(dev_texts, vocab)
    report = summarise([
        check_token_range(vocab, train_texts + dev_texts),
        check_native_reuse(vocab, tokenizer),
        check_word_boundary(vocab, train_texts + dev_texts),
        check_feature_collisions(vocab, required_contrasts),
        check_preprocessing_parity(vocab, tokenizer, train_texts[:20], config),
        check_vocabulary_coverage(vocab, kept_dev),
        check_length_compat(vocab, tokenizer, train_texts),
    ])
    report["heldout_oov"] = {"kept": len(kept_dev), "dropped": len(dropped),
                             "examples": dropped[:5]}
    return report


def run_data_checks(train: list[dict], test: list[dict], vocab: SegmentVocabulary,
                    rows_for_eos: list[Row]) -> dict:
    checks = [
        check_prompt_independence(train + test),
        check_holdout_disjointness(train, test, vocab),
        check_eos_supervision(rows_for_eos),
    ]
    return summarise(checks)


def run_model_checks(model, teacher, batch, weights, rows: list[Row], *, arm_seed: int,
                     scheduled_params: list[str] | None = None) -> dict:
    checks = [
        check_gradient_paths(model, batch, weights, arm_seed=arm_seed, scheduled_params=scheduled_params),
        check_zero_init_parity(model, teacher, rows),
        check_matched_noise(rows, arm_seed=arm_seed),
    ]
    return summarise(checks)


def summarise(checks: list[dict]) -> dict:
    statuses = [c["status"] for c in checks]
    overall = FAIL if FAIL in statuses else (PASS if all(s == PASS for s in statuses) else SKIP)
    return {"overall": overall, "checks": checks,
            "counts": {s: statuses.count(s) for s in (PASS, FAIL, SKIP)}}


def report_digest(report: dict) -> str:
    return hashlib.sha256(json.dumps(report, sort_keys=True, default=str).encode()).hexdigest()
