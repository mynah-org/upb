#!/usr/bin/env python3
"""Post-training EOS repair tool (D1 mechanism) as a gated, fail-closed pipeline.

Problem / scientific basis
--------------------------
A trained checkpoint can keep generating past the end of the text (frame-cap
items, long trailing silence) even though its own backbone states still
separate "speaking" from "done": training moved the backbone, so the linear
EOS head (`flow_lm.out_eos`, 1,025 parameters) is calibrated to states the
model no longer produces in free running.  The historical D1 repair
(`reviews/20261217_eosrepair/REPORT.md` §§2-3, §7 mapping) refits ONLY that
linear head, by item-balanced logistic regression with L2 towards the
original head, on the checkpoint's OWN head-silenced free-running states,
labelled from the generated audio, and swaps the two tensors into a copy of
the checkpoint.  No acoustic weight changes.  December multi-regime runs
(`reviews/20261217_night3/RECEIPT.md` and the EOSDUMP-B3500 / EOSDUMP-DEACQ
screen artifacts on the workers) showed the refit is regime-specific and
that it can HARM a healthy checkpoint (the DE control), so this tool is a
gated pipeline, not an unconditional rewrite:

    diagnose -> (skip if healthy) -> label -> fit -> validate -> export

No fit maths is reimplemented here.  Dumps come from
``experiments/r9/next/eos_dump.py`` (head silenced, states recorded by a
forward hook), labels from ``experiments/r9/next/eos_label_dump.py``, the
fit itself from the unchanged historical tool ``tools/eos/eos_head_refit.py``
invoked as a subprocess (``--branch cfg --cfg 1 --l2 1e-3 --neg-rejected``),
offline replay/screening from ``experiments/r9/next/eos_replay.py``
(`replay`/`table`/`screen`), split assignment and join/prove helpers from
``experiments/r9/next/eos_fit_adapter.py`` (imported when available; small
pure mirrors below are the fallback for a staged single-file copy), and the
derived-checkpoint proof from ``experiments/r9/next/derive_eos_ckpt.py``
(imported for `replace_head`/`tree_diff`).  Presentation follows
`eos_fit_adapter.py` including the 2026-12-17 staging fix: every presented
``.npz`` carries ``zc`` AND ``zu`` AND ``cfg`` with ``zu = zc = z`` (the
dumped state).  At the fit tool's ``--cfg 1``,
``features = zu + 1*(zc-zu) = zc`` regardless of ``zu``, so ``zu=zc`` is
mathematically inert; it exists because the fit tool requires all three
arrays.  Presentation is proved explicitly: the ORIGINAL head applied to
the presented ``zc`` must reproduce the dumped logits within 2e-3.

Splits are speaker-disjoint (`eos_fit_adapter.split_of`, verified by its
`join`) PLUS text-disjoint: items whose text (dump-index IPA, else item
text/IPA) appears in more than one split are dropped from every mode and
reported.  Items with a split outside fit/replay/confirm are likewise
dropped and reported.  Refit bias selection happens INSIDE the fit tool on
the fit split only (early <= 2% rule); this tool never selects on the
replay split.  `--neg-rejected` is always passed to the fit tool
(continue-only frames from incomplete trajectories); rejected items are
never turned into positives here.

Modes (`--help` per mode for flags)
-----------------------------------
diagnose   Offline replay of the ORIGINAL (dumped) head per regime/language
           on fit+replay splits only (confirm is NEVER read offline — it is
           reserved for free-running confirmation).  EOS_HEALTHY (exit 0,
           recommendation SKIP-REPAIR) iff in EVERY regime the judged
           never-rate <= 1% and premature-rate (early+empty, disjoint in
           `eos_replay.classify`) <= 2%, with floors judged >= 20 and
           labelled_share >= 0.35; EOS_PATHOLOGY (exit 3) on any rate
           failure (`pathology_kind` caps vs premature, aligned with the
           healthy gate); EOS_INCONCLUSIVE (exit 4) on floor-only failure
           or head-proof failure.  The caps-equivalent rate
           (never+late)/judged is reported per regime and language but is
           not the healthy gate.  Pooled stats are reported both raw and
           cluster-de-duplicated by (language, filename) (repeat seeds of
           one panel are clustered, not independent trials).
fit        Present + prove + fit (see above).  Outputs ``head_refit.pt``
           and ``fit_receipt.json`` in a new ``--out-dir``: dump dirs +
           index/meta hashes, items per split/language, crossing-text
           drops, labelled share per language (selection-bias report),
           proof maxima, screen, phase timings.
validate   Two-level paired gate (Neon #6a Q2) over `eos_replay.screen`
           records + per-item paired classes on the replay split
           (confirm never read offline; --head-orig proof required for
           PASS).  premature = early+empty (disjoint classes in
           `eos_replay.classify`).  Items are aggregated per
           (language, filename) cluster (worst-seed safety, mean good;
           filename=None keyed by item id).  Coverage floors (per-regime
           unique >= 30, covered-language share >= 0.50, raw share >= 0.35;
           pooled unique >= 60) fail INCONCLUSIVE, checked BEFORE hard
           gates EXCEPT proven harm (CP-lower catastrophe, significant
           McNemar harm, screen parity), which FAILs at any n.  Pooled
           premature: point <= 0.03 AND one-sided 95% CP-upper <= 0.08
           (single monotone ceiling at every covered n).  Verdict
           precedence FAIL > INCONCLUSIVE > USE_BIAS_ONLY > PASS.
           Bias-only: ONE pooled shift selected on the deterministically
           sorted, de-duplicated pooled fit split (min_judged=60,
           max_unjudged_share=0.65 aligned with the raw-share floor; grid
           to +4, shift ADDED to logits in `eos_replay.stop_frame`),
           compared only when bias-only passes pooled AND per-regime
           safety; refit must beat it by pooled Δgood >= +0.02 else
           USE_BIAS_ONLY.  Premature-pathological gain requires McNemar
           p < 0.05 or an explicit >=3-cluster >=50% reduction.  Exit 0
           PASS, 4 FAIL/INCONCLUSIVE/USE_BIAS_ONLY (status distinguishes).
export     Derived checkpoint (one weight set) via the derive logic:
           every non-EOS tensor proved bit-exact against the source
           (optimiser key carried verbatim), source sha256 before/after,
           head tensors checked against the INPUT head dict.  Fail-closed
           binding: --fit-receipt (cfg must equal its valid_for.cfg) and
           --validate-receipt with pass True are required and their
           head_refit sha256 must match the exported head; a supplied
           --diagnose-receipt must be EOS_PATHOLOGY (pipeline always
           supplies one, with matching checkpoint/weights/cfg/
           threshold/countdown).  Three export stages: PASS ->
           CANDIDATE_PENDING_FREE_RUNNING_CONFIRM; hard-fail-free,
           proof-proven INCONCLUSIVE + `--allow-inconclusive-candidate`
           -> CANDIDATE_FROM_INCONCLUSIVE_PENDING_CONFIRM (any proven or
           recorded hard reason blocks this); other non-pass needs the
           diagnostic `--override-validate-fail` ->
           DIAGNOSTIC_OVERRIDE_DO_NOT_PROMOTE.  All stamped.  valid_for carries serving
           params (threshold/countdown/lang_mode/unknown_language, null
           + reason when unrecorded) and the coverage contract
           (covered/unvalidated languages, held-out guardrail languages,
           validated duration range, the export_stage above).  Refuses source == out
           and any existing output; the source is never overwritten.
pipeline   diagnose -> (skip if healthy) -> label (only when --items is
           NOT given; an explicit missing --items path is FileNotFound
           exit 2, never a silent label launch) -> fit -> validate ->
           export, fail-closed at the first failed gate.  --weights /
           --head-set are validated upfront (against each other and the
           dump metas) before any fit.
label      Command builder + subprocess for `eos_label_dump.py`.
dump       Optional command builder + subprocess for `eos_dump.py`
           (single-valued --cfg/--seed/--lang-mode, --eos-threshold
           1000000000, --cpe-root required).  The coordinator normally
           queues dump entries itself; `--dry-run` only prints the command.
extract-head  Extract one weight set's EOS head to a head file (fit format).

Exit codes: 0 ok/PASS/HEALTHY, 2 usage (incl. pipeline explicit missing
--items), 3 EOS_PATHOLOGY (diagnose only), 4 gate/integrity failure
(validate FAIL vs INCONCLUSIVE vs USE_BIAS_ONLY distinguished by the
receipt status/verdict fields, all exit 4), 6 output already exists.
Every JSON/text output this tool writes (receipts, derivation/config/
index, fit labels/stems/logs, extracted heads) goes through
tmp+fsync+replace and refuses to overwrite; receipts carry streamed
sha256 of inputs/outputs, this tool, and eos_replay.py /
eos_fit_adapter.py / derive_eos_ckpt.py from the resolved next dir.
Worker receipts carry host paths and phase timings — local runtime
artifacts, not files to commit raw to the public repo.

Limits (labelled Experimental until independent review)
-------------------------------------------------------
* A refitted head is valid for ONE checkpoint sha256, ONE weight set and
  ONE serving cfg (recorded in `valid_for`); it is never a training parent.
* Fit-regime coverage: regimes not present in the fit dumps (unseen
  languages, long-form texts, other guidance/prompt paths) are covered only
  if explicitly validated per regime; `validate` cannot pass a regime it
  was not given.
* The labeller decides which items are labelled at all; the labelled share
  per language is reported (selection bias) and rejected items stay in
  denominators in screens.  `--neg-rejected` only yields negatives for
  labels the D1 tool recognises (`ends_disagree` with CER < 0.5); the
  current labeller's reject vocabulary rarely produces those (fit2 on
  dgx: 0 negative-only items) — recorded, not hidden.
* Offline replay is a screen, not a result: after an earlier stop the
  free-running trajectory differs.  Free-running confirmation on a served
  generation is a separate coordinator-queued step, as in November.
* Diagnose gates on the never-rate; a checkpoint that stops late but
  always stops reads HEALTHY here while wasting trailing time (reported
  as caps-equivalent).
* Repeat seeds of one panel are clustered trials, not independent
  samples: gates aggregate per (language, filename) cluster
  (order-independent; filename=None keyed by item id).  Bias-shift
  *selection* runs on the deterministically sorted, de-duplicated
  pooled fit split (min_judged=60, max_unjudged_share=0.65), and the
  comparison itself is on cluster-aggregated pooled items.
* A refitted checkpoint is never a training parent (Neon #6a Q4): the
  next generation branches from the un-repaired anchor and refits fresh
  from that generation's own dumps/head, with full re-validation.

GPU path: this tool never runs a model itself except via the optional
`dump`/`label` subprocesses; loadings of head/checkpoint tensors are lazy
torch (extract/export/fit-proof IO layer).  The pure core (filtering,
gates, presented-array builder, command builders, receipt assembly) needs
only numpy + stdlib at import.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

SCHEMA_DIAGNOSE = "upb-eos-repair-diagnose/1"
SCHEMA_FIT = "upb-eos-repair-fit/1"
SCHEMA_VALIDATE = "upb-eos-repair-validate/1"
SCHEMA_EXPORT = "upb-eos-repair-export/1"
SCHEMA_PIPELINE = "upb-eos-repair-pipeline/1"
SCHEMA_DERIVATION = "upb-eos-head-derivation/2"
TOOL_REL = "experiments/prosody/eos_repair.py"

PROVE_TOLERANCE = 2e-3
DEFAULT_L2 = "1e-3"
FIT_CFG = 1.0  # presentation cfg for the fit tool: features = zu + 1*(zc-zu) = zc
# Bias-shift grid for eos_replay screening/selection.  VERIFIED in
# eos_replay.stop_frame: the shift is ADDED to every logit (v + shift >
# threshold), so POSITIVE shifts fire earlier — the direction a caps
# repair needs (fit2's refit bias rose +2.23).  The historical grid
# stopped at +1.0; extended to +4.0 at the same 0.5 resolution.  Recorded
# here so the grid can never again be mistaken for a threshold shift.
DEFAULT_SHIFTS = [-3.0, -2.5, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0,
                  1.5, 2.0, 2.5, 3.0, 3.5, 4.0]
VALID_SPLITS = ("fit", "replay", "confirm")
PREMATURE_CLASSES = ("early", "empty")  # disjoint in eos_replay.classify (verified)

# diagnose healthy gates (per regime, fit+replay judged denominators)
DIAG_MIN_JUDGED = 20
DIAG_MIN_LABELLED_SHARE = 0.35
DIAG_MAX_NEVER_RATE = 0.01
DIAG_MAX_PREMATURE_RATE = 0.02
DIAG_MAX_EARLY_RATE = DIAG_MAX_PREMATURE_RATE  # legacy alias (early+empty now gated)

# validate gates (Neon #6a Q2 two-level paired gate, replay split)
VAL_REGIME_MIN_UNIQUE_JUDGED = 30
VAL_REGIME_MIN_LABELLED_SHARE = 0.50
VAL_POOLED_MIN_UNIQUE_JUDGED = 60
VAL_POOLED_MAX_PREMATURE_RATE = 0.03
VAL_POOLED_MAX_CP_UPPER = 0.08


def pooled_cp_ceiling(n: int):
    """Single pooled CP-upper ceiling (Neon #6c Q2.1): 0.08 for every
    covered n.  The #6b two-tier ceiling (0.08 below n=80, 0.06 at n>=80)
    was NON-MONOTONE: (k=2, n=79) passed while (k=2, n=80) failed — adding
    a good item flipped PASS->FAIL.  Any step-down ceiling repeats that
    for some k, so the ceiling is constant.  Monotonicity is test-scanned
    for n=60..120, k=0..8."""
    return VAL_POOLED_MAX_CP_UPPER if n >= VAL_POOLED_MIN_UNIQUE_JUDGED else None
VAL_REGIME_MAX_PREMATURE_POINT = 0.05
VAL_REGIME_MAX_CP_LOWER = 0.02
VAL_REGIME_MAX_NEVER_RATE = 0.01
VAL_PATHOLOGICAL_MIN_DELTA_GOOD = 0.10
VAL_HEALTHY_MIN_DELTA_GOOD = -0.02
VAL_BIAS_MIN_DELTA_GOOD = 0.02
VAL_ALPHA = 0.05
# coverage contract (Neon #6a Q3) thresholds for export valid_for
COV_MIN_JUDGED_REPLAY = 15
COV_MIN_LABELLED_SHARE = 0.50
COV_MAX_PREMATURE_POINT = 0.05
COV_MAX_CP_LOWER = 0.02
COV_MAX_NEVER_RATE = 0.01
HELDOUT_MIN_JUDGED_REPLAY = 30
HELDOUT_MIN_LABELLED_SHARE = 0.50
HELDOUT_MAX_DELTA_PREMATURE = 0.02
HELDOUT_MIN_DELTA_GOOD = -0.02
EXPORT_STAGE = "CANDIDATE_PENDING_FREE_RUNNING_CONFIRM"
EXPORT_STAGE_INCONCLUSIVE = "CANDIDATE_FROM_INCONCLUSIVE_PENDING_CONFIRM"
EXPORT_STAGE_OVERRIDE = "DIAGNOSTIC_OVERRIDE_DO_NOT_PROMOTE"
VAL_REGIME_MIN_RAW_LABELLED_SHARE = 0.35

_HEAD_KEYS = {
    "raw": ("model", "flow_lm.out_eos.weight", "flow_lm.out_eos.bias"),
    "ema": ("ema", "model.flow_lm.out_eos.weight", "model.flow_lm.out_eos.bias"),
}

_REPO_ROOT = Path(__file__).resolve().parents[2]
_MODULE_CACHE: dict = {}

__all__ = [
    "SCHEMA_DIAGNOSE", "SCHEMA_FIT", "SCHEMA_VALIDATE", "SCHEMA_EXPORT",
    "SCHEMA_PIPELINE", "PROVE_TOLERANCE", "DEFAULT_L2", "FIT_CFG",
    "DEFAULT_SHIFTS", "VALID_SPLITS", "PREMATURE_CLASSES", "EXPORT_STAGE",
    "sha256_streamed", "write_json_atomic", "ensure_absent", "load_jsonl",
    "parse_regime_args", "text_key_for", "crossing_filter", "filter_items_crossing",
    "filter_pairs_crossing", "labelled_share_by_language", "counts_by_split_language",
    "presented_arrays", "cfg_features", "prove_max_abs",
    "binom_cdf_le", "binom_sf_ge", "cp_upper", "cp_lower", "mcnemar_p_more",
    "dedupe_by_filename", "percentile", "duration_range_s",
    "evaluate_diagnose", "evaluate_validate", "coverage_contract", "empty_table_row",
    "build_label_command", "build_fit_command", "build_dump_command",
    "find_next_dir", "load_head_arrays", "extract_head_to",
    "load_dump_dir", "load_trajectory",
    "run_diagnose", "run_fit", "run_validate", "run_export", "run_pipeline",
    "main",
]


# ---------------------------------------------------------------- utilities

def sha256_streamed(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def ensure_absent(path, label: str = "output") -> None:
    if os.path.exists(path):
        raise FileExistsError(f"{label} {path} already exists; refusing to overwrite")


def write_json_atomic(path, obj) -> str:
    """Refuse-overwrite atomic JSON write (tmp in same dir + fsync + replace).
    Returns the sha256 of the written file."""
    path = Path(path)
    ensure_absent(path, "output")
    tmp = path.with_name(path.name + ".tmp")
    ensure_absent(tmp, "temporary output")
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1, sort_keys=True)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    return sha256_streamed(path)


def write_text_atomic(path, text: str) -> str:
    """Refuse-overwrite atomic text write (tmp + fsync + replace)."""
    path = Path(path)
    ensure_absent(path, "output")
    tmp = path.with_name(path.name + ".tmp")
    ensure_absent(tmp, "temporary output")
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    return sha256_streamed(path)


def _fsync_file(path) -> None:
    fd = os.open(str(path), os.O_RDWR)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _next_source_hashes(next_dir) -> dict:
    """Streamed sha256 of the reused next-modules (symmetric-deployment
    provenance, Neon #6a Q4); None + reason when the dir is unavailable."""
    out = {}
    for fn in ("eos_replay.py", "eos_fit_adapter.py", "derive_eos_ckpt.py"):
        p = Path(next_dir) / fn if next_dir else None
        if p is not None and p.exists():
            out[fn] = {"path": str(p), "sha256": sha256_streamed(p)}
        else:
            out[fn] = {"path": str(p) if p else None, "sha256": None,
                       "reason": "eos-next dir not resolved or file absent"}
    return out


def load_jsonl(path) -> list:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _load_json_or_none(path):
    p = Path(path)
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def _tool_sha() -> str:
    try:
        return sha256_streamed(Path(__file__).resolve())
    except OSError:
        return None


def _base_receipt(schema: str) -> dict:
    return {
        "schema": schema,
        "tool": TOOL_REL,
        "tool_sha256": _tool_sha(),
        "status": None,
    }


def _timing(t0: float) -> float:
    return round(time.monotonic() - t0, 3)


def empty_table_row() -> dict:
    """Same shape as an `eos_replay.table` row with no items."""
    return {"n": 0, "judged": 0, "empty": 0, "early": 0, "good": 0, "late": 0,
            "never": 0, "rejected": 0, "censored": 0, "ambiguous": 0,
            "empty_rate": None, "early_rate": None, "good_rate": None,
            "late_rate": None, "never_rate": None}


# ------------------------------------------------- next-module loading (reuse)

def find_next_dir(explicit=None):
    """Directory holding eos_replay.py / eos_fit_adapter.py / derive_eos_ckpt.py:
    explicit arg > $UPB_EOS_NEXT_DIR > repo experiments/r9/next > cwd variant.
    Returns None when nothing is found (adapter mirrors then apply; replay
    and derive are required and raise)."""
    cands = []
    if explicit:
        cands.append(Path(explicit))
    env = os.environ.get("UPB_EOS_NEXT_DIR")
    if env:
        cands.append(Path(env))
    cands.append(_REPO_ROOT / "experiments" / "r9" / "next")
    cands.append(Path.cwd() / "experiments" / "r9" / "next")
    for c in cands:
        if (c / "eos_replay.py").exists():
            return c
    if explicit:
        raise FileNotFoundError(f"--eos-next-dir {explicit} holds no eos_replay.py")
    return None


def _load_next_module(name: str, filename: str, next_dir):
    if next_dir is None:
        return None
    key = (name, str(Path(next_dir).resolve()))
    if key in _MODULE_CACHE:
        return _MODULE_CACHE[key]
    path = Path(next_dir) / filename
    if not path.exists():
        return None
    spec = importlib.util.spec_from_file_location(f"_eosrepair_{name}", str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    _MODULE_CACHE[key] = mod
    return mod


# --- pure mirrors of eos_fit_adapter helpers (fallback when not importable).
# The adapter module itself is preferred whenever it can be loaded; these
# mirror its semantics exactly (same salt, same formulae) so a staged
# single-file copy of this tool still works.  Tests pin the mirror against
# the real module when it is present.

def _mirror_item_id(row: dict) -> str:
    return f"{row['condition']}|{row['filename']}|{row['seed']}"


def _mirror_split_of(language: str, speaker: str, salt: str = "upb-eos-split/1") -> str:
    h = int(hashlib.sha256(f"{salt}|{language}|{speaker}".encode()).hexdigest(), 16) % 3
    return ("fit", "replay", "confirm")[h]


def _mirror_apply_head(z, weight, bias: float) -> list:
    arr = np.asarray(z, dtype=np.float64)
    w = np.asarray(weight, dtype=np.float64).reshape(-1)
    return [float(v) for v in (arr.dot(w) + float(bias))]


def _mirror_head_consistency(recomputed, dumped, tolerance: float = PROVE_TOLERANCE):
    rec = [float(v) for v in recomputed]
    dum = [float(v) for v in dumped]
    if not rec or len(rec) != len(dum) or any(not np.isfinite(v) for v in rec + dum):
        return None
    return max((abs(a - b) for a, b in zip(rec, dum)), default=0.0)


def _mirror_d1_label(it: dict) -> dict:
    ok = not it.get("reject")
    out = {"ok": ok, "end_min": it.get("end_min"), "end_max": it.get("end_max")}
    if not ok:
        out["why"] = str(it.get("reject"))
    return out


def _mirror_valid_for(dump_meta: dict, head_set: str) -> dict:
    eff = dump_meta.get("effective_config") or {}
    ck = dump_meta.get("checkpoint") or {}
    cfgs = eff.get("cfg") if isinstance(eff.get("cfg"), list) else [eff.get("cfg")]
    if dump_meta.get("status") != "COMPLETE" or len(cfgs) != 1 or cfgs[0] is None \
            or not ck.get("sha256") or ck.get("weights") not in ("raw", "ema"):
        raise ValueError("the dump does not record one guidance value, a checkpoint sha256 and its weight set")
    if ck["weights"] != head_set:
        raise ValueError(f"the dump was generated with the {ck['weights']} weights, the head given is the {head_set} head")
    return {"checkpoint_sha256": ck["sha256"], "weights": ck["weights"], "cfg": cfgs[0],
            "never_a_training_parent": True}


def _mirror_join(index, items, verify_split: bool = False):
    """Mirror of eos_fit_adapter.join (see module docstring)."""
    by_id = { _mirror_item_id(r): r for r in index }
    problems = []
    if len(by_id) != len(index):
        problems.append("the dump index repeats a trajectory")
    ids = [it.get("id") for it in items]
    if any(not isinstance(i, str) or not i for i in ids):
        return [], ["an item without an id"]
    if len(set(ids)) != len(ids):
        problems.append("duplicate item ids")
    missing = sorted(set(ids) - set(by_id))
    if missing:
        problems.append(f"{len(missing)} labelled items are not in the dump, e.g. {missing[:2]}")
    unlabelled = sorted(set(by_id) - set(ids))
    if unlabelled:
        problems.append(f"{len(unlabelled)} dumped trajectories have no labelled item, e.g. {unlabelled[:2]}")
    speakers = lambda split: {(str(by_id[it["id"]].get("language")), str(by_id[it["id"]].get("speaker")))  # noqa: E731
                              for it in items if it.get("split") == split and it.get("id") in by_id
                              and by_id[it["id"]].get("speaker") is not None}
    bad = [it.get("id") for it in items if it.get("split") not in ("fit", "replay", "confirm")]
    if bad:
        problems.append(f"{len(bad)} items without a fit / replay / confirm split")
    for split in ("fit", "replay"):
        if not any(it.get("split") == split and not it.get("reject") for it in items):
            problems.append(f"no labelled item in the {split} split")
    if speakers("fit") & (speakers("replay") | speakers("confirm")) or speakers("replay") & speakers("confirm"):
        problems.append("a speaker is in more than one split")
    for it in items:
        d = by_id.get(it.get("id"))
        if d is not None and str(d.get("language")) != str(it.get("language")):
            problems.append(f"{it['id']}: language {it.get('language')} in the items, {d.get('language')} in the dump")
            break
    texts = lambda split: {by_id[it["id"]].get("ipa") for it in items  # noqa: E731
                           if it.get("split") == split and it.get("id") in by_id}
    shared = (texts("fit") & (texts("replay") | texts("confirm")) | texts("replay") & texts("confirm")) - {None, ""}
    if shared:
        problems.append(f"{len(shared)} texts are in both the fit and the replay split (or in the confirm split too)")
    if verify_split:
        wrong = [it["id"] for it in items if it["id"] in by_id and by_id[it["id"]].get("speaker") is not None
                 and it.get("split") != _mirror_split_of(str(by_id[it["id"]].get("language")), str(by_id[it["id"]]["speaker"]))]
        if wrong:
            problems.append(f"{len(wrong)} items are not in the split their speaker gives (split_of), e.g. {wrong[:2]}")
    if any(by_id[i].get("speaker") is None for i in ids if i in by_id):
        problems.append("dump rows without a speaker: the splits cannot be shown disjoint by speaker")
    return [(by_id[it["id"]], it) for it in items if it.get("id") in by_id], problems


def _adapter_ns(next_dir) -> SimpleNamespace:
    """eos_fit_adapter functions, imported when possible, mirrored otherwise."""
    mod = _load_next_module("eos_fit_adapter", "eos_fit_adapter.py", next_dir)
    if mod is not None:
        return SimpleNamespace(
            source="imported:eos_fit_adapter", item_id=mod.item_id, split_of=mod.split_of,
            join=mod.join, apply_head=mod.apply_head, head_consistency=mod.head_consistency,
            d1_label=mod.d1_label, valid_for=mod.valid_for,
            tolerance=float(getattr(mod, "TOLERANCE", PROVE_TOLERANCE)))
    return SimpleNamespace(
        source="mirror:eos_fit_adapter", item_id=_mirror_item_id, split_of=_mirror_split_of,
        join=_mirror_join, apply_head=_mirror_apply_head,
        head_consistency=_mirror_head_consistency, d1_label=_mirror_d1_label,
        valid_for=_mirror_valid_for, tolerance=PROVE_TOLERANCE)


def _replay_mod(next_dir):
    mod = _load_next_module("eos_replay", "eos_replay.py", next_dir)
    if mod is None:
        raise FileNotFoundError(
            "eos_replay.py not found (pass --eos-next-dir or set UPB_EOS_NEXT_DIR); "
            "offline replay/screening is not reimplemented here")
    return mod


def _derive_mod(next_dir):
    mod = _load_next_module("derive_eos_ckpt", "derive_eos_ckpt.py", next_dir)
    if mod is None:
        raise FileNotFoundError(
            "derive_eos_ckpt.py not found in the eos-next dir (pass --eos-next-dir "
            "or set UPB_EOS_NEXT_DIR); export proof is not reimplemented here")
    return mod


# ------------------------------------------------------- pure split filtering

def text_key_for(item: dict, dump_row: dict | None = None):
    """Text identity used for text-disjointness: dump-index IPA first, then
    item ipa/text.  None/'' never counts as a crossing text."""
    if dump_row is not None and dump_row.get("ipa") not in (None, ""):
        return dump_row.get("ipa")
    for k in ("ipa", "text"):
        if item.get(k) not in (None, ""):
            return item.get(k)
    return None


def crossing_filter(entries: list) -> tuple:
    """Entries: dicts with keys text/split/id.  Drop EVERY entry whose text
    appears in more than one split (conservative: dropping only the later
    occurrences would still leak the text across splits).
    -> (kept_entries, dropped_entries, sorted_crossing_texts).  Pure."""
    text_splits: dict = {}
    for e in entries:
        t = e.get("text")
        if t in (None, ""):
            continue
        text_splits.setdefault(t, set()).add(e.get("split"))
    crossing = sorted(t for t, ss in text_splits.items() if len(ss) > 1)
    cset = set(crossing)
    kept = [e for e in entries if e.get("text") not in cset]
    dropped = [e for e in entries if e.get("text") in cset]
    return kept, dropped, crossing


def filter_items_crossing(index_rows: list, items: list, item_id_fn=None) -> tuple:
    """Drop items with an invalid split or a crossing text (text from the
    dump index via item_id, else the item itself).
    -> (kept_items, report).  Pure, fail-closed: duplicate item ids or
    duplicate dump-row ids raise ValueError (never silently overwritten),
    and malformed rows propagate the item_id error instead of being
    skipped."""
    fn = item_id_fn or _mirror_item_id
    by_id: dict = {}
    for r in index_rows:
        rid = fn(r)  # KeyError/TypeError propagates: malformed row fails closed
        if rid in by_id:
            raise ValueError(f"duplicate dump-row id in index: {rid}")
        by_id[rid] = r
    seen_item_ids: set = set()
    for it in items:
        iid = it.get("id")
        if not isinstance(iid, str) or not iid:
            raise ValueError("an item without an id")
        if iid in seen_item_ids:
            raise ValueError(f"duplicate item id: {iid}")
        seen_item_ids.add(iid)
    invalid, entries = [], []
    for it in items:
        if it.get("split") not in VALID_SPLITS:
            invalid.append(it)
            continue
        row = by_id.get(it.get("id"))
        entries.append({"id": it.get("id"), "split": it.get("split"),
                        "text": text_key_for(it, row), "_item": it})
    kept_e, dropped_e, crossing = crossing_filter(entries)
    report = {
        "n_before": len(items),
        "n_after": len(kept_e),
        "crossing_texts": crossing,
        "dropped_crossing_ids": [e.get("id") for e in dropped_e],
        "dropped_invalid_split_ids": [it.get("id") for it in invalid],
        "dropped_invalid_split": {str(it.get("split")): sum(1 for x in invalid if x.get("split") == it.get("split"))
                                  for it in invalid},
    }
    # compact invalid-split histogram (dict above double-counts keys harmlessly
    # via comprehension over each row; rebuild cleanly)
    hist: dict = {}
    for it in invalid:
        hist[str(it.get("split"))] = hist.get(str(it.get("split")), 0) + 1
    report["dropped_invalid_split"] = hist
    return [e["_item"] for e in kept_e], report


def filter_pairs_crossing(pairs: list, item_id_fn=None) -> tuple:
    """Same filter over joined (dump_row, item) pairs -> (kept_pairs, report)."""
    fn = item_id_fn or _mirror_item_id
    entries = []
    for row, it in pairs:
        if it.get("split") not in VALID_SPLITS:
            entries.append({"id": it.get("id"), "split": it.get("split"),
                            "text": text_key_for(it, row), "_pair": (row, it), "_invalid": True})
        else:
            entries.append({"id": it.get("id"), "split": it.get("split"),
                            "text": text_key_for(it, row), "_pair": (row, it), "_invalid": False})
    valid = [e for e in entries if not e["_invalid"]]
    kept_e, dropped_e, crossing = crossing_filter(valid)
    report = {
        "n_before": len(pairs),
        "n_after": len(kept_e),
        "crossing_texts": crossing,
        "dropped_crossing_ids": [e.get("id") for e in dropped_e],
        "dropped_invalid_split_ids": [e.get("id") for e in entries if e["_invalid"]],
    }
    return [e["_pair"] for e in kept_e], report


def labelled_share_by_language(items: list) -> dict:
    """Selection-bias report: labelled share per language over ALL items
    given (rejected items are in the denominator).  Pure."""
    out: dict = {}
    for it in items:
        lang = str(it.get("language"))
        g = out.setdefault(lang, {"n": 0, "labelled": 0})
        g["n"] += 1
        if not it.get("reject") and it.get("end_min") is not None:
            g["labelled"] += 1
    for g in out.values():
        g["labelled_share"] = round(g["labelled"] / g["n"], 4) if g["n"] else None
    return out


def counts_by_split_language(items: list) -> dict:
    out: dict = {}
    for it in items:
        split = str(it.get("split"))
        lang = str(it.get("language"))
        cell = out.setdefault(split, {}).setdefault(
            lang, {"n": 0, "labelled": 0})
        cell["n"] += 1
        if not it.get("reject") and it.get("end_min") is not None:
            cell["labelled"] += 1
    return out


# ------------------------------------------- presented-array builder (pure)

def presented_arrays(z, cfg_value) -> dict:
    """Arrays for one presented fit-tool .npz: zc AND zu AND cfg, zu = zc = z
    (2026-12-17 staging fix).  At fit --cfg 1 the features are zc regardless
    of zu (see cfg_features), so zu=zc is inert but required by the tool."""
    arr = np.asarray(z)
    if arr.ndim != 2:
        raise ValueError(f"dumped states must be 2-D [frames, dim], got shape {arr.shape}")
    return {"zc": arr, "zu": np.array(arr, copy=True), "cfg": np.asarray(cfg_value)}


def cfg_features(zc, zu, cfg: float = FIT_CFG):
    """eos_head_refit.features(branch='cfg'): zu + cfg*(zc-zu).  At cfg=1 this
    is zc for ANY zu — the identity the presentation relies on."""
    zc = np.asarray(zc, dtype=np.float64)
    zu = np.asarray(zu, dtype=np.float64)
    return zu + float(cfg) * (zc - zu)


def prove_max_abs(weight, bias: float, z, dumped_logits):
    """Max |head(z) - dumped logits| (float64 recomputation), or None when
    lengths differ / values are non-finite / z has the wrong width. Pure."""
    w = np.asarray(weight, dtype=np.float64).reshape(-1)
    arr = np.asarray(z, dtype=np.float64)
    dum = np.asarray([float(v) for v in dumped_logits], dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != w.shape[0] or arr.shape[0] != dum.shape[0] \
            or arr.shape[0] == 0:
        return None
    if not np.isfinite(arr).all() or not np.isfinite(dum).all() or not np.isfinite(w).all() \
            or not np.isfinite(float(bias)):
        return None
    diff = np.max(np.abs(arr.dot(w) + float(bias) - dum))
    return float(diff)


# ------------------------------------------------------------ gate evaluation
# Pure binomial statistics (math.lgamma log-space; no scipy dependency).
# Clopper-Pearson one-sided 95% bounds by bisection on the binomial CDF.

def _binom_logpmf(i: int, n: int, p: float) -> float:
    if p <= 0.0:
        return 0.0 if i == 0 else -math.inf
    if p >= 1.0:
        return 0.0 if i == n else -math.inf
    return (math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1)
            + i * math.log(p) + (n - i) * math.log1p(-p))


def binom_cdf_le(k: int, n: int, p: float) -> float:
    """P(X <= k) for X ~ Bin(n, p)."""
    if n <= 0:
        return 1.0
    if k < 0:
        return 0.0
    if k >= n:
        return 1.0
    return min(1.0, sum(math.exp(_binom_logpmf(i, n, p)) for i in range(k + 1)))


def binom_sf_ge(k: int, n: int, p: float) -> float:
    """P(X >= k) for X ~ Bin(n, p)."""
    if n <= 0:
        return 0.0
    if k <= 0:
        return 1.0
    if k > n:
        return 0.0
    return max(0.0, min(1.0, 1.0 - binom_cdf_le(k - 1, n, p)))


def cp_upper(k: int, n: int, alpha: float = VAL_ALPHA):
    """One-sided (1-alpha) Clopper-Pearson upper bound for a binomial
    proportion: largest p with P(X <= k | p) >= alpha.  None when n == 0."""
    if n <= 0:
        return None
    if k >= n:
        return 1.0
    lo, hi = 0.0, 1.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if binom_cdf_le(k, n, mid) > alpha:
            lo = mid
        else:
            hi = mid
    return round(0.5 * (lo + hi), 6)


def cp_lower(k: int, n: int, alpha: float = VAL_ALPHA):
    """One-sided (1-alpha) Clopper-Pearson lower bound: smallest p with
    P(X >= k | p) >= alpha.  0.0 when k == 0; None when n == 0."""
    if n <= 0:
        return None
    if k <= 0:
        return 0.0
    lo, hi = 0.0, 1.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if binom_sf_ge(k, n, mid) < alpha:
            lo = mid
        else:
            hi = mid
    return round(0.5 * (lo + hi), 6)


def mcnemar_p_more(b: int, c: int) -> float:
    """Exact one-sided McNemar p-value for 'more b than c' among discordant
    pairs: P(X >= b) with X ~ Bin(b+c, 0.5).  1.0 when no discordant pairs."""
    n = int(b) + int(c)
    if n <= 0:
        return 1.0
    return binom_sf_ge(int(b), n, 0.5)


def dedupe_by_filename(items: list) -> tuple:
    """First-wins de-duplication by (language, filename) (repeat seeds of
    one panel are clustered trials).  Items with filename None are never
    de-duplicated (each is its own cluster).  -> (kept, n_dropped).  Pure.
    NOTE: gate computations use aggregate_clusters (order-independent);
    this first-wins form is for descriptive pooled counts / screen dedup."""
    seen, kept, dropped = set(), [], 0
    for it in items:
        fn = it.get("filename")
        if fn is None:
            kept.append(it)
            continue
        key = (str(it.get("language")), fn)
        if key in seen:
            dropped += 1
            continue
        seen.add(key)
        kept.append(it)
    return kept, dropped


_SAFETY_RANK = {"good": 0, "late": 1, "never": 2, "early": 3, "empty": 3}


def aggregate_clusters(items: list) -> list:
    """Order-independent cluster aggregation over repeat seeds (Neon #6b
    B2/Q2.7): group by (language, filename) (filename None = singleton
    clusters, never collapsed); safety classes are worst-seed (premature
    if premature in ANY seed, never if never in ANY seed, else the worst
    of late/good); good is the cluster MEAN fraction.  Returns cluster
    records consumable by the gates.  Pure."""
    groups: dict = {}
    order: list = []
    for idx, it in enumerate(items):
        fn = it.get("filename")
        # filename=None clusters key on the item ID (stable across lists,
        # so bias-only joins align); list position is only a last resort.
        key = (str(it.get("language")), fn) if fn is not None else \
            (str(it.get("language")), f"__none_{it.get('id', idx)}")
        if key not in groups:
            groups[key] = []
            order.append(key)
        groups[key].append(it)
    out = []
    for key in order:
        g = groups[key]
        durs = [float(x["duration_s"]) for x in g if x.get("duration_s") is not None]
        rec = {"language": g[0].get("language"), "filename": g[0].get("filename"),
               "key": key, "n_seeds": len(g),
               "duration_s": round(sum(durs) / len(durs), 4) if durs else None}
        for cand in ("served", "refit", "bias"):
            classes = [x.get(cand) for x in g if x.get(cand) is not None]
            if not classes:
                rec[cand] = None
                rec[cand + "_premature"] = False
                rec[cand + "_never"] = False
                rec[cand + "_late"] = False
                rec[cand + "_good_frac"] = None
                continue
            rec[cand] = max(classes, key=lambda c: _SAFETY_RANK.get(c, 0))
            rec[cand + "_premature"] = any(c in PREMATURE_CLASSES for c in classes)
            rec[cand + "_never"] = any(c == "never" for c in classes)
            rec[cand + "_late"] = any(c == "late" for c in classes)
            rec[cand + "_good_frac"] = round(sum(1 for c in classes if c == "good") / len(classes), 4)
        out.append(rec)
    return out


def _cluster_counts(clusters: list, cand: str) -> dict:
    n = len(clusters)
    good_fracs = [c[cand + "_good_frac"] for c in clusters if c.get(cand + "_good_frac") is not None]
    _gr = (sum(good_fracs) / len(good_fracs)) if good_fracs else None
    return {
        "n": n,
        "premature": sum(1 for c in clusters if c.get(cand + "_premature")),
        "never": sum(1 for c in clusters if c.get(cand + "_never")),
        "late": sum(1 for c in clusters if c.get(cand + "_late") and not c.get(cand + "_premature")
                    and not c.get(cand + "_never")),
        "good_rate": (round(_gr, 4) if _gr is not None else None),
        "good_rate_unrounded": _gr,
        "good_frac_mean_n": len(good_fracs),
    }


def percentile(values: list, q: float):
    """Linear-interpolation percentile (q in [0,100]); None when empty. Pure."""
    if not values:
        return None
    xs = sorted(float(v) for v in values)
    if len(xs) == 1:
        return round(xs[0], 4)
    pos = (q / 100.0) * (len(xs) - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(xs) - 1)
    frac = pos - lo
    return round(xs[lo] * (1.0 - frac) + xs[hi] * frac, 4)


def duration_range_s(durations: list) -> list | None:
    """[p05, p95] of judged-item durations, or None when empty. Pure."""
    if not durations:
        return None
    return [percentile(durations, 5), percentile(durations, 95)]


def _caps_equivalent_rate(row: dict):
    judged = row.get("judged") or 0
    if not judged:
        return None
    return round(((row.get("never") or 0) + (row.get("late") or 0)) / judged, 4)


def evaluate_diagnose(per_regime_tables: dict) -> dict:
    """Pure healthy/pathology gate over per-regime replay tables
    {regime: {"all": row, "by_language": {...}, "labelled_share": float}}
    (eos_replay.table rows, fit+replay splits only — confirm never read).
    HEALTHY requires per regime: judged >= DIAG_MIN_JUDGED, share >=
    DIAG_MIN_LABELLED_SHARE, never_rate <= 1%, premature (early+empty)
    <= 2%.  Verdict precedence: PATHOLOGY (any regime fails a rate gate)
    > INCONCLUSIVE (any regime fails a floor, none pathological) >
    HEALTHY.  pathology_kind distinguishes caps (never>1% only;
    caps-equivalent is reported, not gated) from premature-only regimes."""
    regimes: dict = {}
    any_pathology = False
    any_floor_fail = False
    kinds: set = set()
    for name, tab in (per_regime_tables or {}).items():
        row = tab.get("all") or {}
        judged = row.get("judged") or 0
        share = tab.get("labelled_share")
        never_r = row.get("never_rate")
        prem_n = (row.get("early") or 0) + (row.get("empty") or 0)
        prem_r = round(prem_n / judged, 4) if judged else None
        caps_eq = _caps_equivalent_rate(row)
        # kind aligns with the healthy gate: caps iff never_rate fails.
        # caps_equivalent (late-heavy) is reported but does NOT stamp a
        # caps kind on an otherwise healthy regime (Neon #6c B5/B7).
        is_caps = bool(judged and (never_r or 0) > DIAG_MAX_NEVER_RATE)
        is_prem = bool(judged and prem_r is not None and prem_r > DIAG_MAX_PREMATURE_RATE)
        kind = "both" if (is_caps and is_prem) else "caps" if is_caps else "premature" if is_prem else None
        reasons: list = []
        floor_fail = False
        if judged < DIAG_MIN_JUDGED:
            reasons.append(f"judged {judged} < floor {DIAG_MIN_JUDGED}")
            floor_fail = True
        if share is None or share < DIAG_MIN_LABELLED_SHARE:
            reasons.append(f"labelled_share {share} < floor {DIAG_MIN_LABELLED_SHARE}")
            floor_fail = True
        rate_fail = False
        if judged:
            if never_r is None or never_r > DIAG_MAX_NEVER_RATE:
                reasons.append(f"never_rate {never_r} > {DIAG_MAX_NEVER_RATE}")
                rate_fail = True
            if prem_r is None or prem_r > DIAG_MAX_PREMATURE_RATE:
                reasons.append(f"premature_rate {prem_r} > {DIAG_MAX_PREMATURE_RATE}")
                rate_fail = True
        healthy = bool(judged >= DIAG_MIN_JUDGED and share is not None and share >= DIAG_MIN_LABELLED_SHARE
                       and not rate_fail)
        if rate_fail:
            any_pathology = True
            if kind:
                kinds.add(kind)
        elif floor_fail:
            any_floor_fail = True
        regimes[name] = {
            "judged": judged,
            "labelled_share": share,
            "never_rate": never_r,
            "early_rate": row.get("early_rate"),
            "empty_rate": row.get("empty_rate"),
            "premature_count": prem_n,
            "premature_rate": prem_r,
            "late_rate": row.get("late_rate"),
            "good_rate": row.get("good_rate"),
            "caps_equivalent_rate": caps_eq,
            "healthy": healthy,
            "pathology_kind": kind,
            "floor_failed": floor_fail and not rate_fail,
            "reasons": reasons,
        }
    if not regimes:
        verdict, rec, overall_kind = "EOS_INCONCLUSIVE", "NO_DECISION", None
    elif any_pathology:
        verdict, rec = "EOS_PATHOLOGY", "PROCEED-TO-REPAIR"
        overall_kind = "both" if len(kinds) > 1 or "both" in kinds else (next(iter(kinds)) if kinds else "caps")
    elif any_floor_fail:
        verdict, rec, overall_kind = "EOS_INCONCLUSIVE", "NO_DECISION", None
    else:
        verdict, rec, overall_kind = "EOS_HEALTHY", "SKIP-REPAIR", None
    return {
        "verdict": verdict,
        "recommendation": rec,
        "healthy": verdict == "EOS_HEALTHY",
        "pathology_kind": overall_kind,
        "gates": {"min_judged": DIAG_MIN_JUDGED, "min_labelled_share": DIAG_MIN_LABELLED_SHARE,
                  "max_never_rate": DIAG_MAX_NEVER_RATE,
                  "max_premature_rate": DIAG_MAX_PREMATURE_RATE,
                  "premature_definition": "early+empty (disjoint classes in eos_replay.classify)",
                  "caps_pathology_definition": "never_rate > 0.01 (caps_equivalent never+late reported, not a kind gate)",
                  "scope": "per regime, fit+replay splits only (confirm never read offline); "
                           "per-language rows reported, not gated"},
        "regimes": regimes,
    }


def _class_counts(items: list, field: str) -> dict:
    """Raw (unclustered) class counts — kept for served-derived pathology
    classification in run_validate; gates proper use _cluster_counts."""
    out = {"premature": 0, "never": 0, "good": 0, "late": 0, "n": len(items)}
    for it in items:
        cls = it.get(field)
        if cls in PREMATURE_CLASSES:
            out["premature"] += 1
        elif cls == "never":
            out["never"] += 1
        elif cls == "good":
            out["good"] += 1
        elif cls == "late":
            out["late"] += 1
    return out


def _rate(numer: float, denom: int):
    return round(numer / denom, 4) if denom else None


def evaluate_validate(per_regime_data: dict, pooled_bias_items: list | None = None,
                      pooled_bias_shift=None, allow_unjudged_regime: bool = False,
                      held_out_failures: list | None = None) -> dict:
    """Neon #6b two-level paired gate (pure), cluster-aggregated.

    per_regime_data: {regime: {"screen": ..., "pathology_kind":
        "caps"|"premature"|"both"|"healthy" (legacy bool pathological ->
        caps), "labelled_share_covered": float|None,
        "labelled_share_raw": float|None, "labelled_share": legacy alias
        for covered, "items": raw paired replay items (repeat seeds ok)}}
    Items are aggregated order-independently by (language, filename)
    cluster (worst-seed safety, mean good).  Coverage floors are checked
    BEFORE hard gates (B1): an uncovered regime is INCONCLUSIVE (or
    SKIPPED with allow_unjudged_regime), never FAIL.  Precedence:
    FAIL > INCONCLUSIVE > USE_BIAS_ONLY > PASS.
    held_out_failures: languages (from run_validate, given fit-labelled
    languages) whose held-out guardrail regressed -> hard FAIL here too.
    """
    regimes: dict = {}
    pooled_raw: list = []
    any_path_improvement = False
    any_pathological = False
    for name, data in (per_regime_data or {}).items():
        data = data or {}
        raw_items = list(data.get("items") or [])
        clusters = aggregate_clusters(raw_items)
        n = len(clusters)
        kind = data.get("pathology_kind")
        if kind is None:
            kind = "caps" if data.get("pathological") else "healthy"
        pathological = kind in ("caps", "premature", "both")
        any_pathological = any_pathological or pathological
        share_cov = data.get("labelled_share_covered", data.get("labelled_share"))
        share_raw = data.get("labelled_share_raw", share_cov)
        refit_c = _cluster_counts(clusters, "refit")
        served_c = _cluster_counts(clusters, "served")
        prem_n, prem_r = refit_c["premature"], _rate(refit_c["premature"], n)
        served_prem_r = _rate(served_c["premature"], n)
        delta_good = None
        delta_raw = None
        if refit_c.get("good_rate_unrounded") is not None and served_c.get("good_rate_unrounded") is not None:
            # unrounded means for gate comparisons (Neon #6c Q2.2: 4dp
            # rounding flipped -1/30 across the -max(0.02,1/n) floor)
            delta_raw = refit_c["good_rate_unrounded"] - served_c["good_rate_unrounded"]
            delta_good = round(delta_raw, 4)
        b_new = sum(1 for c in clusters if c["refit_premature"] and not c["served_premature"])
        c_fixed = sum(1 for c in clusters if c["served_premature"] and not c["refit_premature"])
        net_new_prem = b_new - c_fixed
        prem_limit = max(1, int(math.ceil(0.03 * n))) if n else 1
        p_harm = mcnemar_p_more(b_new, c_fixed)
        b_gain = sum(1 for c in clusters if (c["refit_good_frac"] or 0) > (c["served_good_frac"] or 0))
        c_loss = sum(1 for c in clusters if (c["refit_good_frac"] or 0) < (c["served_good_frac"] or 0))
        p_gain = mcnemar_p_more(b_gain, c_loss)
        cp_lo = cp_lower(prem_n, n)
        cp_up = cp_upper(prem_n, n)
        healthy_delta_floor = -max(0.02, 1.0 / n) if n else -0.02
        checks: dict = {}
        hard_fail: list = []
        coverage_reasons: list = []
        coverage_ok = bool(n >= VAL_REGIME_MIN_UNIQUE_JUDGED
                           and share_cov is not None and share_cov >= VAL_REGIME_MIN_LABELLED_SHARE
                           and share_raw is not None and share_raw >= VAL_REGIME_MIN_RAW_LABELLED_SHARE)
        if n < VAL_REGIME_MIN_UNIQUE_JUDGED:
            coverage_reasons.append(f"unique judged {n} < {VAL_REGIME_MIN_UNIQUE_JUDGED}")
        if share_cov is None or share_cov < VAL_REGIME_MIN_LABELLED_SHARE:
            coverage_reasons.append(f"labelled_share_covered {share_cov} < {VAL_REGIME_MIN_LABELLED_SHARE}")
        if share_raw is None or share_raw < VAL_REGIME_MIN_RAW_LABELLED_SHARE:
            coverage_reasons.append(f"labelled_share_raw {share_raw} < {VAL_REGIME_MIN_RAW_LABELLED_SHARE} (selection-bias floor)")
        # --- hard gates (recorded always; enforced only when covered, B1) ---
        checks["premature_cp_lower_le_0.02"] = bool(cp_lo is not None and cp_lo <= VAL_REGIME_MAX_CP_LOWER)
        if not checks["premature_cp_lower_le_0.02"]:
            hard_fail.append(f"premature CP lower {cp_lo} > {VAL_REGIME_MAX_CP_LOWER} (k={prem_n}, n={n})")
        checks["premature_paired_nonregression"] = bool(net_new_prem <= prem_limit and p_harm > VAL_ALPHA)
        if not checks["premature_paired_nonregression"]:
            hard_fail.append(f"paired premature non-regression failed (net new {net_new_prem} > limit {prem_limit} or McNemar p={round(p_harm,4)} <= {VAL_ALPHA})")
        checks["never_rate_le_0.01"] = bool(n and _rate(refit_c["never"], n) is not None
                                            and _rate(refit_c["never"], n) <= VAL_REGIME_MAX_NEVER_RATE)
        if not checks["never_rate_le_0.01"]:
            hard_fail.append(f"refit never_rate {_rate(refit_c['never'], n)} > {VAL_REGIME_MAX_NEVER_RATE}")
        checks["never_not_worse_than_served"] = bool(refit_c["never"] <= served_c["never"])
        if not checks["never_not_worse_than_served"]:
            hard_fail.append(f"refit never {refit_c['never']} > served never {served_c['never']}")
        gain_ok = prem_reduction_ok = False
        proven_harm: list = []
        if cp_lo is not None and not checks["premature_cp_lower_le_0.02"]:
            proven_harm.append(f"premature CP lower {cp_lo} > {VAL_REGIME_MAX_CP_LOWER} (proven harm, k={prem_n}, n={n})")
        if p_harm <= VAL_ALPHA:
            proven_harm.append(f"McNemar harm p={round(p_harm,6)} <= {VAL_ALPHA} (proven harm, new={b_new} fixed={c_fixed})")
        if kind in ("caps", "both"):
            checks["delta_good_ge_0.10"] = bool(delta_raw is not None and delta_raw >= VAL_PATHOLOGICAL_MIN_DELTA_GOOD - 1e-9)
            checks["good_mcnemar_p_lt_0.05"] = bool(p_gain < VAL_ALPHA)
            gain_ok = bool(checks["delta_good_ge_0.10"] and checks["good_mcnemar_p_lt_0.05"])
            if not gain_ok:
                hard_fail.append(f"caps-pathological Δgood {delta_good} / McNemar gain p={round(p_gain,4)} fails (+{VAL_PATHOLOGICAL_MIN_DELTA_GOOD}, p<{VAL_ALPHA})")
        if kind in ("premature", "both"):
            # gain requires significance OR an explicit minimum reduction
            # (>=3 clusters AND >=50% relative), never a 1-item flip (Q5.1)
            _p_prem_gain = mcnemar_p_more(c_fixed, b_new)
            _reduction = served_c["premature"] - refit_c["premature"]
            _rel = (round(_reduction / served_c["premature"], 4) if served_c["premature"] else None)
            checks["premature_reduction"] = _reduction
            checks["premature_reduction_relative"] = _rel
            checks["premature_gain_mcnemar_p"] = round(_p_prem_gain, 6)
            checks["premature_reduced_vs_served"] = bool(
                refit_c["premature"] < served_c["premature"] and net_new_prem < 0
                and (_p_prem_gain < VAL_ALPHA or (_reduction >= 3 and (_rel or 0) >= 0.5)))
            prem_reduction_ok = bool(checks["premature_reduced_vs_served"])
            if not prem_reduction_ok:
                hard_fail.append(f"premature-pathological requires significant premature reduction (refit {refit_c['premature']} vs served {served_c['premature']}, net new {net_new_prem}, McNemar gain p={round(_p_prem_gain,4)}, reduction {_reduction})")
            checks["delta_good_ge_floor"] = bool(delta_raw is not None and delta_raw >= healthy_delta_floor - 1e-9)
            if not checks["delta_good_ge_floor"]:
                hard_fail.append(f"premature-pathological Δgood {delta_good} < floor {round(healthy_delta_floor,4)}")
        if kind == "healthy":
            checks["delta_good_ge_floor"] = bool(delta_raw is not None and delta_raw >= healthy_delta_floor - 1e-9)
            if not checks["delta_good_ge_floor"]:
                hard_fail.append(f"healthy-regime Δgood {delta_good} < floor {round(healthy_delta_floor,4)}")
        if kind == "caps":
            gain_ok_ = gain_ok
        elif kind == "premature":
            gain_ok_ = prem_reduction_ok and checks.get("paired_nonregression", checks.get("premature_paired_nonregression", False))
        elif kind == "both":
            gain_ok_ = gain_ok and prem_reduction_ok
        else:
            gain_ok_ = False
        # improvement counts ONLY from covered regimes (a skipped/uncovered
        # regime must never grant PASS, Neon #6c B1.2)
        if pathological and coverage_ok and gain_ok_ and checks["premature_paired_nonregression"]:
            any_path_improvement = True
        screen_refit = (((data.get("screen") or {}).get("candidates") or {}).get("refit") or {})
        screen_judged = (((screen_refit.get("replay") or {}).get("all")) or {}).get("judged")
        checks["screen_denominator_parity"] = bool(screen_judged is None or screen_judged == len(raw_items))
        if not checks["screen_denominator_parity"]:
            _parity_reason = f"screen refit replay judged {screen_judged} != paired raw items {len(raw_items)}"
            hard_fail.append(_parity_reason)
            proven_harm.append(_parity_reason + " (proven harm)")
        checks["premature_point_le_0.05"] = bool(prem_r is not None and prem_r <= VAL_REGIME_MAX_PREMATURE_POINT)
        if not checks["premature_point_le_0.05"]:
            # recorded BEFORE the coverage branch like every other hard
            # check (#6c fix 2): an uncovered regime exposes it via
            # recorded_hard_reasons_uncovered and can never be a candidate
            hard_fail.append(f"premature point {prem_r} > {VAL_REGIME_MAX_PREMATURE_POINT} (k={prem_n}, n={n})")
        # B1 precedence as amended by #6c: coverage first EXCEPT proven
        # harm (CP-lower catastrophe / significant McNemar harm / parity
        # failure), which FAILs at any n and blocks candidate export.
        if proven_harm:
            status = "FAIL"
            for _ph in proven_harm:
                if _ph not in hard_fail:
                    hard_fail.append(_ph)
        elif not coverage_ok:
            status = "SKIPPED_ALLOW_UNJUDGED" if allow_unjudged_regime else "INCONCLUSIVE"
        elif hard_fail or not checks["premature_point_le_0.05"]:
            status = "FAIL"  # premature-point reason already in hard_fail above
        else:
            status = "PASS"
        # Pooled honesty (#6c fix 3): pooled is the union over ALL regimes
        # (FAIL/SKIPPED included) so pooled.n_unique_judged and the pooled
        # reasons can never silently shrink by excluding a harmed regime.
        # Per-regime gates above are unchanged.
        pooled_raw.extend(raw_items)
        regimes[name] = {
            "status": status,
            "pathology_kind": kind,
            "pathological": pathological,
            "pathological_basis": data.get("pathological_basis"),
            "n_raw_paired": len(raw_items),
            "n_unique_judged": n,
            "n_seed_items": len(raw_items),
            "labelled_share_covered": share_cov,
            "labelled_share_raw": share_raw,
            "labelled_share": share_cov,
            "refit": refit_c,
            "served": served_c,
            "premature_rate": prem_r,
            "served_premature_rate": served_prem_r,
            "premature_cp_lower": cp_lo,
            "premature_cp_upper": cp_up,
            "never_rate": _rate(refit_c["never"], n),
            "delta_good": delta_good,
            "healthy_delta_good_floor": round(healthy_delta_floor, 4),
            "paired_premature": {"new": b_new, "fixed": c_fixed, "net_new": net_new_prem,
                                 "limit": prem_limit, "mcnemar_p_harm": round(p_harm, 6)},
            "paired_good": {"gain_clusters": b_gain, "loss_clusters": c_loss,
                            "mcnemar_p_gain": round(p_gain, 6)},
            "checks": checks,
            "coverage_ok": coverage_ok,
            "hard_fail_reasons": hard_fail if status == "FAIL" else [],
            "proven_harm_reasons": proven_harm,
            "recorded_hard_reasons_uncovered": hard_fail if status != "FAIL" else [],
            "coverage_reasons": coverage_reasons,
            "reasons": (hard_fail if status == "FAIL" else coverage_reasons),
        }

    # ---- pooled gates over cluster-aggregated unique items ----
    pooled_clusters = aggregate_clusters(pooled_raw)
    pn = len(pooled_clusters)
    p_refit = _cluster_counts(pooled_clusters, "refit")
    p_prem_r = _rate(p_refit["premature"], pn)
    p_cp_up = cp_upper(p_refit["premature"], pn)
    pooled_checks: dict = {}
    pooled_hard_fail: list = []
    pooled_inconclusive: list = []
    pooled_covered = pn >= VAL_POOLED_MIN_UNIQUE_JUDGED
    pooled_checks["unique_judged_ge_60"] = bool(pooled_covered)
    pooled_checks["unique_judged_ge_80"] = bool(pn >= 80)
    cp_ceiling = VAL_POOLED_MAX_CP_UPPER  # single monotone ceiling (pooled_cp_ceiling)
    pooled_checks["premature_point_le_0.03"] = bool(p_prem_r is not None and p_prem_r <= VAL_POOLED_MAX_PREMATURE_RATE)
    pooled_checks["premature_cp_upper"] = bool(p_cp_up is not None and p_cp_up <= cp_ceiling)
    pooled_checks["premature_cp_upper_ceiling"] = cp_ceiling
    # pooled recorded list (#6c fix 2): premature failures are recorded
    # regardless of pooled coverage (hard FAIL when covered, inconclusive
    # when underpowered) so export candidate eligibility can consult them
    pooled_recorded: list = []
    if not pooled_checks["premature_point_le_0.03"]:
        pooled_recorded.append(f"pooled premature point {p_prem_r} > {VAL_POOLED_MAX_PREMATURE_RATE}")
    if not pooled_checks["premature_cp_upper"]:
        pooled_recorded.append(f"pooled premature CP upper {p_cp_up} > {cp_ceiling}")
    if not pooled_covered:
        pooled_inconclusive.append(f"pooled unique judged {pn} < {VAL_POOLED_MIN_UNIQUE_JUDGED}")
        if not pooled_checks["premature_point_le_0.03"]:
            pooled_inconclusive.append(f"pooled premature point {p_prem_r} > {VAL_POOLED_MAX_PREMATURE_RATE} (underpowered: recorded, not hard FAIL)")
        if not pooled_checks["premature_cp_upper"]:
            pooled_inconclusive.append(f"pooled premature CP upper {p_cp_up} > {cp_ceiling} (underpowered: recorded, not hard FAIL)")
    else:
        if not pooled_checks["premature_point_le_0.03"]:
            pooled_hard_fail.append(f"pooled premature point {p_prem_r} > {VAL_POOLED_MAX_PREMATURE_RATE}")
        if not pooled_checks["premature_cp_upper"]:
            pooled_hard_fail.append(f"pooled premature CP upper {p_cp_up} > {cp_ceiling} (single monotone ceiling 0.08 at n>=60)")
    if not any_pathological:
        pooled_inconclusive.append("no pathological regime present (no significant gain can be shown)")
    elif not any_path_improvement:
        pooled_inconclusive.append("no pathological regime with significant paired gain")
    if held_out_failures:
        pooled_hard_fail.append("held-out-from-fit guardrail failed for: " + ", ".join(sorted(held_out_failures)))

    # ---- bias-only (pooled, safety-filtered per regime AND pooled) ----
    bias_info: dict = {"pooled_shift": pooled_bias_shift, "present": pooled_bias_items is not None,
                       "passes_safety_gates": None, "delta_good_refit_minus_bias": None,
                       "verdict_use_bias_only": False,
                       "applicability": ("APPLIED" if pooled_bias_shift is not None
                                         else "NOT_APPLICABLE_NO_QUALIFYING_POOLED_SHIFT")}
    if pooled_bias_items and pooled_bias_shift is not None:
        b_clusters = aggregate_clusters(list(pooled_bias_items))
        by_key = {c["key"]: c for c in b_clusters}
        common = [c for c in pooled_clusters if c["key"] in by_key and by_key[c["key"]].get("bias") is not None]
        bn = len(common)
        b_bias_c = _cluster_counts([by_key[c["key"]] for c in common], "bias")
        b_prem_r = _rate(b_bias_c["premature"], bn)
        b_cp_up = cp_upper(b_bias_c["premature"], bn)
        b_never_r = _rate(b_bias_c["never"], bn)
        pooled_safety = bool(bn and b_prem_r is not None and b_prem_r <= VAL_POOLED_MAX_PREMATURE_RATE
                             and b_cp_up is not None and b_cp_up <= cp_ceiling
                             and b_never_r is not None and b_never_r <= VAL_REGIME_MAX_NEVER_RATE)
        # per-regime safety: every regime with bias items must pass the
        # per-regime premature catastrophe + never guardrails
        per_regime_safety: dict = {}
        by_regime: dict = {}
        for it in pooled_bias_items:
            by_regime.setdefault(it.get("_regime"), []).append(it)
        regime_safety_ok = True
        for reg, ritems in by_regime.items():
            if reg is None:
                reg = "__none__"  # bare-API items without _regime: their own safety bucket, never skipped
            rc_ = aggregate_clusters(ritems)
            rn = len(rc_)
            rprem = _rate(_cluster_counts(rc_, "bias")["premature"], rn)
            rlo = cp_lower(_cluster_counts(rc_, "bias")["premature"], rn)
            rnever = _rate(_cluster_counts(rc_, "bias")["never"], rn)
            ok_r = bool(rn and rprem is not None and rprem <= VAL_REGIME_MAX_PREMATURE_POINT
                        and rlo is not None and rlo <= VAL_REGIME_MAX_CP_LOWER
                        and rnever is not None and rnever <= VAL_REGIME_MAX_NEVER_RATE)
            per_regime_safety[str(reg)] = {"n_unique": rn, "premature_rate": rprem,
                                           "cp_lower": rlo, "never_rate": rnever, "passes": ok_r}
            regime_safety_ok = regime_safety_ok and ok_r
        passes = bool(pooled_safety and regime_safety_ok)
        bias_info.update({
            "n_common_unique": bn,
            "bias_counts": b_bias_c,
            "bias_premature_rate": b_prem_r,
            "bias_cp_upper": b_cp_up,
            "bias_never_rate": b_never_r,
            "pooled_safety_passes": pooled_safety,
            "per_regime_safety": per_regime_safety,
            "passes_safety_gates": passes,
        })
        if bn:
            d_good = round(sum((c["refit_good_frac"] or 0) - (by_key[c["key"]]["bias_good_frac"] or 0)
                               for c in common) / bn, 4)
            bias_info["delta_good_refit_minus_bias"] = d_good
            if passes and d_good < VAL_BIAS_MIN_DELTA_GOOD:
                bias_info["verdict_use_bias_only"] = True

    any_fail = any(r["status"] == "FAIL" for r in regimes.values()) or bool(pooled_hard_fail)
    any_inconclusive = (any(r["status"] == "INCONCLUSIVE" for r in regimes.values())
                        or bool(pooled_inconclusive) or not regimes
                        or all(r["status"] == "SKIPPED_ALLOW_UNJUDGED" for r in regimes.values())
                        # SKIPPED recorded harm must never PASS (#6c fix 1)
                        or any(r["status"] == "SKIPPED_ALLOW_UNJUDGED"
                               and (r["recorded_hard_reasons_uncovered"] or r["proven_harm_reasons"])
                               for r in regimes.values()))
    # Neon #6b precedence: FAIL > INCONCLUSIVE > USE_BIAS_ONLY > PASS
    if any_fail:
        verdict = "FAIL"
    elif any_inconclusive:
        verdict = "INCONCLUSIVE"
    elif bias_info["verdict_use_bias_only"]:
        verdict = "USE_BIAS_ONLY"
    else:
        verdict = "PASS"
    return {
        "verdict": verdict,
        "pass": verdict == "PASS",
        "allow_unjudged_regime": bool(allow_unjudged_regime),
        "gates": {
            "premature_definition": "early+empty (disjoint classes in eos_replay.classify); cluster worst-seed safety, mean good",
            "regime_min_unique_judged": VAL_REGIME_MIN_UNIQUE_JUDGED,
            "regime_min_labelled_share_covered": VAL_REGIME_MIN_LABELLED_SHARE,
            "regime_min_labelled_share_raw": VAL_REGIME_MIN_RAW_LABELLED_SHARE,
            "pooled_min_unique_judged": VAL_POOLED_MIN_UNIQUE_JUDGED,
            "pooled_max_premature_rate": VAL_POOLED_MAX_PREMATURE_RATE,
            "pooled_max_cp_upper": VAL_POOLED_MAX_CP_UPPER,
            "pooled_cp_ceiling": "single monotone 0.08 at n>=60 (no tight tier: n=79->80 cliff removed, #6c Q2.1)",
            "regime_max_premature_point": VAL_REGIME_MAX_PREMATURE_POINT,
            "regime_max_cp_lower": VAL_REGIME_MAX_CP_LOWER,
            "regime_max_never_rate": VAL_REGIME_MAX_NEVER_RATE,
            "pathological_min_delta_good": VAL_PATHOLOGICAL_MIN_DELTA_GOOD,
            "healthy_min_delta_good": "-max(0.02, 1/n)",
            "bias_min_delta_good": VAL_BIAS_MIN_DELTA_GOOD,
            "alpha": VAL_ALPHA,
            "split": "replay",
            "denominators": "paired common judged clusters by (language, filename)",
            "precedence": "FAIL > INCONCLUSIVE > USE_BIAS_ONLY > PASS",
        },
        "regimes": regimes,
        "pooled": {
            "n_unique_judged": pn,
            "n_seed_items": len(pooled_raw),
            "n_deduped_repeat_seeds": len(pooled_raw) - pn,
            "refit_counts": p_refit,
            "premature_rate": p_prem_r,
            "premature_cp_upper": p_cp_up,
            "premature_cp_ceiling": cp_ceiling,
            "checks": pooled_checks,
            "hard_fail_reasons": pooled_hard_fail,
            "recorded_hard_reasons": pooled_recorded,
            "included_regimes": list(regimes.keys()),
            "inconclusive_reasons": pooled_inconclusive,
            "any_pathological": any_pathological,
            "any_pathological_significant_gain": any_path_improvement,
            "held_out_guardrail_failures": list(held_out_failures or []),
        },
        "bias_only": bias_info,
        "recommendation": ("USE_BIAS_ONLY" if verdict == "USE_BIAS_ONLY" else None),
    }

def coverage_contract(fit_receipt: dict | None, validate_receipt: dict | None) -> dict:
    """Coverage contract for export valid_for (Neon #6b Q3), pure over the
    fit + validate receipt dicts.

    fit languages = languages with LABELLED presented fit items
    (fit_labelled_by_language > 0 — rejected presented items contributed
    no training frames and do NOT count as seen-in-fit).  A language is
    covered only with judged_replay_unique >= 15, labelled_share >= 0.50,
    catastrophe guard (CP-lower <= 0.02 AND (premature point <= 0.05 OR
    premature count <= 1)), never_rate <= 0.01, delta_good >= -0.05 and
    delta_premature <= +0.05.  Held-out-from-fit languages validated at
    judged >= 15 / share >= 0.50 that FAIL the guardrail (never > 0,
    Δpremature > +0.02, or Δgood < -max(0.02, 1/n)) stamp scope
    HELD_OUT_GUARDRAIL_FAILED (export refuses unless a closed-language
    scope is declared); passing checked languages need judged >= 30.
    """
    fit_body = fit_receipt or {}
    val_body = validate_receipt or {}
    labelled = fit_body.get("fit_labelled_by_language") or {}
    if labelled:
        fit_langs = {lang for lang, c in labelled.items() if c and int(c) > 0}
    else:
        presented = fit_body.get("fit_presented_by_language") or {}
        if not presented:
            kept = fit_body.get("items_per_split_language_kept") or {}
            presented = kept.get("fit") or {}
        fit_langs = {lang for lang, c in presented.items() if c}
    vlang = ((val_body.get("coverage") or {}).get("languages")) or {}
    ckpt_langs = set((val_body.get("coverage") or {}).get("checkpoint_languages")
                     or fit_body.get("checkpoint_languages") or [])
    covered: list = []
    covered_details: dict = {}
    unvalidated: dict = {}
    held_checked: list = []
    held_failed: list = []
    held_in_ckpt: list = []
    held_not_ckpt: list = []
    for lang in sorted(set(fit_langs) | set(vlang.keys())):
        info = vlang.get(lang) or {}
        judged = info.get("judged_replay_unique") or 0
        share = info.get("labelled_share")
        prem_n = info.get("premature_count")
        prem_r = info.get("premature_rate")
        never_r = info.get("never_rate")
        never_n = info.get("never_count")
        dgood = info.get("delta_good")
        dprem = info.get("delta_premature")
        if prem_r is None and prem_n is not None and judged:
            prem_r = round(prem_n / judged, 4)
        cp_lo = cp_lower(prem_n, judged) if (prem_n is not None and judged) else None
        cp_up = cp_upper(prem_n, judged) if judged else None
        guard_ok = bool(cp_lo is not None and cp_lo <= COV_MAX_CP_LOWER
                        and ((prem_r is not None and prem_r <= COV_MAX_PREMATURE_POINT)
                             or (prem_n is not None and prem_n <= 1)))
        delta_ok = bool(dgood is not None and dgood >= -0.05 and dprem is not None and dprem <= 0.05)
        if judged >= COV_MIN_JUDGED_REPLAY and share is not None and share >= COV_MIN_LABELLED_SHARE \
                and guard_ok and delta_ok and never_r is not None and never_r <= COV_MAX_NEVER_RATE:
            covered.append(lang)
            covered_details[lang] = {"judged_replay_unique": judged, "labelled_share": share,
                                     "premature_rate": prem_r, "premature_count": prem_n,
                                     "cp_lower": cp_lo, "cp_upper": cp_up,
                                     "never_rate": never_r, "delta_good": dgood,
                                     "delta_premature": dprem}
        else:
            if share is None or share < COV_MIN_LABELLED_SHARE:
                reason = "LOW_LABEL_COVERAGE"
            elif judged < COV_MIN_JUDGED_REPLAY:
                reason = "INSUFFICIENT_JUDGED_REPLAY"
            elif never_r is None or never_r > COV_MAX_NEVER_RATE:
                reason = "NEVER_GUARD_FAILED"
            elif dgood is not None and dgood < -0.05:
                reason = "GOOD_REGRESSION_GUARD_FAILED"
            else:
                reason = "CATASTROPHE_GUARD_FAILED"
            unvalidated[lang] = reason
        # held-out-from-fit guardrail (fail-closed on ANY regression)
        if lang in vlang and lang not in fit_langs and judged >= COV_MIN_JUDGED_REPLAY \
                and share is not None and share >= HELDOUT_MIN_LABELLED_SHARE:
            floor_good = -max(0.02, 1.0 / judged) if judged else -0.02
            passed = bool((never_n or 0) == 0 and dprem is not None and dprem <= HELDOUT_MAX_DELTA_PREMATURE
                          and dgood is not None and dgood >= floor_good)
            if passed:
                if judged >= HELDOUT_MIN_JUDGED_REPLAY:
                    held_checked.append(lang)
                    (held_in_ckpt if lang in ckpt_langs else held_not_ckpt).append(lang)
            else:
                held_failed.append(lang)
    if held_failed:
        scope = "HELD_OUT_GUARDRAIL_FAILED"
    elif held_checked:
        scope = "HELD_OUT_GUARDRAIL_PASSED"
    else:
        scope = "CLOSED_LANGUAGE_SET_ONLY"
    return {
        "covered_languages": covered,
        "covered_language_details": covered_details,
        "unvalidated_languages": unvalidated,
        "held_out_languages_checked": held_checked,
        "held_out_from_fit_in_checkpoint": held_in_ckpt,
        "held_out_from_fit_and_checkpoint": held_not_ckpt,
        "held_out_guardrail_failed_languages": held_failed,
        "scope": scope,
        "validated_duration_range_s": (val_body.get("coverage") or {}).get("validated_duration_range_s"),
        "validated_duration_source": (val_body.get("coverage") or {}).get(
            "duration_source", "item end_max (s) for judged replay items; fallback dump frames/12.5"),
        "duration_buckets": (val_body.get("coverage") or {}).get("duration_buckets"),
        "per_regime_duration_range_s": (val_body.get("coverage") or {}).get("per_regime_duration_range_s"),
        "export_stage": EXPORT_STAGE,
        "fit_labelled_languages": sorted(fit_langs),
        "checkpoint_languages": sorted(ckpt_langs),
    }


# --------------------------------------------------------- command builders

def _single(value, name: str) -> str:
    if isinstance(value, (list, tuple)):
        if len(value) != 1:
            raise ValueError(f"{name} must be a single value, got {value!r}")
        value = value[0]
    if value in (None, ""):
        raise ValueError(f"{name} is required (single-valued)")
    return str(value)


def build_label_command(label_script, dump_dirs, items_out, method: str = "ctc_prefix",
                        max_phone_error: float = 0.3, python=None) -> list:
    if method not in ("ctc_prefix", "greedy"):
        raise ValueError("--method is ctc_prefix or greedy")
    dirs: list = []
    for d in dump_dirs or []:
        dirs += [x for x in str(d).split(",") if x]
    if not dirs:
        raise ValueError("label needs at least one dump dir")
    return [python or sys.executable, str(label_script), ",".join(dirs), str(items_out),
            "--method", str(method), "--max-phone-error", str(max_phone_error)]


def build_fit_command(fit_tool, presented_dump_dir, labels_path, head_orig, out_head,
                      l2: str = DEFAULT_L2, python=None) -> list:
    """The unchanged D1 fit tool invocation: branch cfg at presentation cfg 1,
    fixed L2 recorded by the caller, hard negatives on."""
    return [python or sys.executable, str(fit_tool), "fit",
            "--fit", f"{presented_dump_dir}:{labels_path}",
            "--head", str(head_orig), "--out", str(out_head),
            "--branch", "cfg", "--cfg", str(FIT_CFG), "--l2", str(l2),
            "--neg-rejected"]


def build_dump_command(dump_script, evaluator, checkpoint, panel, out_dir, cfg, seed,
                       lang_mode, cpe_root, weights=None, model_dir=None,
                       pocket_root=None, phoneme_root=None, unknown_language="null",
                       min_seconds=0, max_seconds=30, eos_countdown=1,
                       python=None) -> list:
    """Evaluator command for eos_dump.py: exactly one --cfg/--seed/--lang-mode,
    head silenced at --eos-threshold 1000000000, --cpe-root required (the dump
    tool itself requires --cpe-root/--phoneme-root/--pocket-root)."""
    for req_name, req_val in (("cpe_root", cpe_root), ("pocket_root", pocket_root),
                              ("phoneme_root", phoneme_root), ("evaluator", evaluator),
                              ("checkpoint", checkpoint), ("panel", panel), ("out_dir", out_dir)):
        if req_val in (None, ""):
            raise ValueError(f"dump command requires {req_name}")
    cmd = [python or sys.executable, str(dump_script), str(evaluator),
           "--checkpoint", str(checkpoint), "--manifest", str(panel),
           "--out", str(out_dir),
           "--cfg", _single(cfg, "cfg"), "--seed", _single(seed, "seed"),
           "--lang-mode", _single(lang_mode, "lang_mode"),
           "--eos-threshold", "1000000000", "--cpe-root", str(cpe_root)]
    if weights:
        cmd += ["--weights", _single(weights, "weights")]
    if model_dir:
        cmd += ["--model-dir", str(model_dir)]
    cmd += ["--pocket-root", str(pocket_root), "--phoneme-root", str(phoneme_root)]
    if unknown_language is not None:
        cmd += ["--unknown-language", str(unknown_language)]
    cmd += ["--min-seconds", str(min_seconds), "--max-seconds", str(max_seconds),
            "--eos-countdown", str(eos_countdown)]
    return cmd


def parse_regime_args(dump_dirs, regime_args) -> list:
    """-> [(regime_name, dump_dir)] from repeatable --dump (name = dir
    basename) and --regime NAME=DIR.  Duplicate regime names refuse."""
    specs, seen = [], set()
    def add(name, d):
        name, d = str(name), str(d)
        if not name or not d:
            raise ValueError("regime name and dump dir must be non-empty (NAME=DIR)")
        if name in seen:
            raise ValueError(f"duplicate regime name {name!r}")
        if (name, d) in [(n, x) for n, x in specs]:
            return
        seen.add(name)
        specs.append((name, d))
    for d in dump_dirs or []:
        for one in str(d).split(","):
            if one.strip():
                add(Path(one.strip()).name, one.strip())
    for r in regime_args or []:
        if "=" not in str(r):
            raise ValueError(f"--regime must be NAME=DIR, got {r!r}")
        name, d = str(r).split("=", 1)
        add(name.strip(), d.strip())
    if not specs:
        raise ValueError("at least one --dump or --regime is required")
    return specs


# --------------------------------------------------------------- dump loading

def load_dump_dir(dump_dir, regime: str) -> dict:
    dump_dir = Path(dump_dir)
    index_p = dump_dir / "dump_index.jsonl"
    if not index_p.exists():
        raise FileNotFoundError(f"dump index not found: {index_p}")
    rows = []
    for r in load_jsonl(index_p):
        row = dict(r)
        row["dump"] = str(dump_dir)
        row["_regime"] = regime
        rows.append(row)
    meta_p = dump_dir / "eos_dump.json"
    meta = _load_json_or_none(meta_p)
    return {"regime": regime, "dir": str(dump_dir), "rows": rows, "meta": meta,
            "index_sha256": sha256_streamed(index_p),
            "meta_sha256": sha256_streamed(meta_p) if meta_p.exists() else None}


def load_trajectory(row: dict):
    """(z, logit) float32 arrays of one dump row.  Raises KeyError/FileNotFound
    with the row context when the npz is missing or malformed."""
    p = Path(row["dump"]) / row["file"]
    with np.load(p) as f:
        if "z" not in f or "logit" not in f:
            raise ValueError(f"{p}: dump npz must hold z and logit, holds {sorted(f.files)}")
        return np.array(f["z"]), np.array(f["logit"])


def _dump_valid_for_agreement(dumps: list, adapter) -> tuple:
    """One checkpoint sha / weight set / serving cfg across all regime
    dump metas (adapter.valid_for semantics).  -> (valid_for, weights).
    Raises ValueError on missing/incomplete metas or any disagreement."""
    metas = []
    for d in dumps:
        if d["meta"] is None:
            raise ValueError(f"{d['dir']}: no eos_dump.json (valid_for cannot be established; failing closed)")
        metas.append(d["meta"])
    weight_sets = {((m.get("checkpoint") or {}).get("weights")) for m in metas}
    if len(weight_sets) != 1 or None in weight_sets:
        raise ValueError(f"dump metas disagree on weight set: {sorted(str(w) for w in weight_sets)}")
    weights = next(iter(weight_sets))
    vfs = [adapter.valid_for(m, weights) for m in metas]
    if any(v != vfs[0] for v in vfs):
        raise ValueError("regime dumps are not of one checkpoint, weight set and guidance value (valid_for disagreement)")
    return vfs[0], weights


def _enrich_valid_for(vf: dict, metas: list, threshold: float, countdown: int) -> dict:
    """valid_for + serving params from dump metas where recorded, else
    explicit null + reason (Neon #6a Q4).  The serving threshold is the
    caller's production threshold, NOT the dump's silenced 1e9."""
    lang_modes = set()
    unknown_langs = set()
    for m in metas or []:
        eff = (m or {}).get("effective_config") or {}
        lm = eff.get("lang_modes")
        if isinstance(lm, list):
            lang_modes.update(str(x) for x in lm)
        elif lm is not None:
            lang_modes.add(str(lm))
        if "unknown_language" in eff:
            unknown_langs.add(str(eff.get("unknown_language")))
    out = dict(vf)
    out["threshold"] = threshold
    out["countdown"] = countdown
    out["lang_mode"] = next(iter(lang_modes)) if len(lang_modes) == 1 else None
    out["lang_mode_reason"] = (None if len(lang_modes) == 1 else
                               "dump metas record no single lang_mode" if not lang_modes
                               else f"dump metas record {len(lang_modes)} lang_modes")
    out["unknown_language"] = next(iter(unknown_langs)) if len(unknown_langs) == 1 else None
    out["unknown_language_reason"] = (None if len(unknown_langs) == 1 else
                                      "not recorded in dump meta effective_config")
    return out


def _prepare(regime_specs_list, items_path, next_dir):
    """Load regimes + items under the hardened universe contract:
    valid_for agreement across regime metas; duplicate item/row ids fail;
    crossing/invalid-split drops are the ONLY explained missing labels;
    the merged universe must satisfy eos_fit_adapter.join semantics
    (speaker-disjoint, split_of, language agreement, strict equality of
    kept items and kept rows).  Any unexplained missing/extra label
    fails closed (ValueError) before any replay."""
    adapter = _adapter_ns(next_dir)
    items = load_jsonl(items_path)
    dumps = [load_dump_dir(d, name) for name, d in regime_specs_list]
    vf, dump_weights = _dump_valid_for_agreement(dumps, adapter)
    index_all = [r for d in dumps for r in d["rows"]]
    # duplicate dump-row ids across the merged index (repeat seeds differ
    # by seed in the id; identical ids are a collision, never an overwrite)
    row_ids = [adapter.item_id(r) for r in index_all]  # malformed rows raise here
    if len(set(row_ids)) != len(row_ids):
        from collections import Counter
        dup = sorted(x for x, c in Counter(row_ids).items() if c > 1)
        raise ValueError(f"duplicate dump-row ids across regimes (first: {dup[:3]}); refusing to mix universes")
    kept_items, filter_report = filter_items_crossing(index_all, items, adapter.item_id)
    dropped_ids = set(filter_report["dropped_crossing_ids"]) | set(filter_report["dropped_invalid_split_ids"])
    index_kept, dropped_row_ids = [], []
    for r, rid in zip(index_all, row_ids):
        if rid in dropped_ids:
            dropped_row_ids.append(rid)
        else:
            index_kept.append(r)
    filter_report = {**filter_report,
                     "n_index_rows_dropped_with_items": len(dropped_row_ids),
                     "n_index_rows_after_filter": len(index_kept),
                     "dropped_row_ids": dropped_row_ids}
    pairs_all, problems = adapter.join(index_kept, kept_items, verify_split=True)
    if problems:
        raise ValueError("REFUSED _prepare join (universe/split/language agreement): "
                         + "; ".join(problems[:6]))
    regimes = []
    for d in dumps:
        reg_pairs = [(row, it) for row, it in pairs_all if row.get("_regime") == d["regime"]]
        n_explained = sum(1 for rid in dropped_row_ids
                          if any(rid == adapter.item_id(r) for r in d["rows"]))
        regimes.append({**d, "pairs": reg_pairs,
                        "n_missing_label": 0,
                        "n_missing_label_explained_crossing": n_explained,
                        "n_confirm": sum(1 for _, it in reg_pairs if it.get("split") == "confirm")})
    return {"adapter": adapter, "items": items, "kept_items": kept_items,
            "filter_report": filter_report, "regimes": regimes, "index_all": index_all,
            "index_kept": index_kept, "valid_for": vf, "dump_weights": dump_weights,
            "metas": [d["meta"] for d in dumps]}


def _screen_item(item, row, logits, regime) -> dict:
    it = dict(item)
    it["logits"] = [float(v) for v in logits]
    it["group"] = regime
    it["language"] = row.get("language", item.get("language"))
    it.setdefault("censored_at", None)
    return it


def _prove_pairs(pairs, weight, bias):
    """(worst_max_abs_or_None, failures) proving a head against dumped logits."""
    worst = 0.0
    failures = []
    for row, it in pairs:
        try:
            z, logit = load_trajectory(row)
        except Exception as e:  # noqa: BLE001 - recorded as an integrity failure
            failures.append(f"{it.get('id')}: cannot load trajectory: {e}")
            continue
        c = prove_max_abs(weight, bias, z, logit)
        if c is None or c > PROVE_TOLERANCE:
            failures.append(f"{it.get('id')}: head does not reproduce dumped logits (max diff {c})")
        elif c is not None:
            worst = max(worst, c)
    return (None if failures else worst), failures


# ------------------------------------------------------------ head IO (lazy torch)

def load_head_arrays(path, weights: str | None = None):
    """(weight float64 ndarray, bias float, info) of an EOS head file
    ({weight,bias}) or of a checkpoint's raw/ema head.  Torch imported lazily."""
    import torch  # noqa: PLC0415 - lazy by design
    st = torch.load(str(path), map_location="cpu", weights_only=False)
    if isinstance(st, dict) and "weight" in st and "bias" in st:
        w = st["weight"].detach().float().cpu().numpy().reshape(-1).astype("float64")
        b = float(st["bias"].detach().float().cpu().numpy().reshape(-1)[0])
        kind = "head_file"
    else:
        if weights is None:
            raise ValueError("load_head_arrays on a checkpoint requires an explicit weights=raw|ema "
                             "(no silent raw default)")
        ws = weights
        if ws not in _HEAD_KEYS:
            raise ValueError(f"weights must be raw|ema, got {ws!r}")
        group, kw, kb = _HEAD_KEYS[ws]
        state = st.get(group) if isinstance(st, dict) else None
        if not isinstance(state, dict) or kw not in state or kb not in state:
            raise ValueError(f"{path}: no {ws} EOS head ({group}.{kw})")
        w = state[kw].detach().float().cpu().numpy().reshape(-1).astype("float64")
        b = float(state[kb].detach().float().cpu().numpy().reshape(-1)[0])
        kind = f"checkpoint:{ws}"
    return w, b, {"path": str(path), "sha256": sha256_streamed(path), "kind": kind,
                  "dim": int(w.shape[0]), "bias": b}


def extract_head_to(checkpoint, weights: str, out_path) -> dict:
    """Extract one weight set's EOS head ({weight,bias}) atomically; refuses
    to overwrite.  Torch lazy.  Returns head info for receipts."""
    if weights not in _HEAD_KEYS:
        raise ValueError(f"weights must be raw|ema, got {weights!r}")
    out_path = Path(out_path)
    ensure_absent(out_path, "head output")
    import torch  # noqa: PLC0415 - lazy by design
    ck = torch.load(str(checkpoint), map_location="cpu", weights_only=False)
    group, kw, kb = _HEAD_KEYS[weights]
    state = ck.get(group) if isinstance(ck, dict) else None
    if not isinstance(state, dict) or kw not in state or kb not in state:
        raise ValueError(f"{checkpoint}: no {weights} EOS head ({group}.{kw})")
    tmp = out_path.with_name(out_path.name + ".tmp")
    ensure_absent(tmp, "temporary head output")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"weight": state[kw].detach().reshape(-1).clone(),
                "bias": state[kb].detach().reshape(-1).clone()}, str(tmp))
    _fsync_file(tmp)
    os.replace(tmp, out_path)
    return {"checkpoint": str(checkpoint), "checkpoint_sha256": sha256_streamed(checkpoint),
            "weights": weights, "head": str(out_path), "head_sha256": sha256_streamed(out_path),
            "dim": int(state[kw].numel())}


# ------------------------------------------------------------------- diagnose

def run_diagnose(regime_specs_list, items_path, head_path=None, out_path=None,
                 threshold: float = -1.0, countdown: int = 1, next_dir=None):
    """-> (receipt, exit_code).  Fit+replay splits only (confirm never read
    offline).  Exit is written into the receipt; when out_path is given the
    receipt is written atomically (refuse overwrite)."""
    t0 = time.monotonic()
    if out_path:
        ensure_absent(out_path, "diagnose receipt")
    resolved_next = find_next_dir(next_dir)
    replay = _replay_mod(resolved_next)
    ctx = _prepare(regime_specs_list, items_path, resolved_next)

    head_info, head_w, head_b = None, None, None
    if head_path:
        head_w, head_b, head_info = load_head_arrays(head_path)
    integrity_failures: list = []
    per_regime_tables: dict = {}
    regime_receipts: dict = {}
    pooled_items: list = []
    for rc in ctx["regimes"]:
        # confirm split is reserved for free-running confirmation: never
        # read it offline here (not for tables, not even for the proof loop)
        eval_pairs = [(row, it) for row, it in rc["pairs"] if it.get("split") != "confirm"]
        screen_items = []
        worst, failures = (None, [])
        for row, it in eval_pairs:
            z, logit = load_trajectory(row)
            if head_w is not None:
                c = prove_max_abs(head_w, head_b, z, logit)
                if c is None or c > PROVE_TOLERANCE:
                    failures.append(f"{it.get('id')}: head does not reproduce dumped logits (max diff {c})")
                else:
                    worst = c if worst is None else max(worst, c)
            item = _screen_item(it, row, logit, rc["regime"])
            item["filename"] = row.get("filename")
            screen_items.append(item)
        pooled_items.extend(screen_items)
        if failures:
            integrity_failures += [f"{rc['regime']}:{f}" for f in failures]
        # Cluster floor (#6c fix 4): repeat seeds are ONE trial. The gated
        # table runs on the worst-seed representative of each
        # (language, filename) cluster (filename=None keyed by item id,
        # like aggregate_clusters), so seed repetition can never earn the
        # judged>=20 floor. Pooled raw counts above stay as provenance.
        _diag_clusters: dict = {}
        _diag_order: list = []
        for _dit in screen_items:
            _dfn = _dit.get("filename")
            _dkey = (str(_dit.get("language")), _dfn) if _dfn is not None else \
                (str(_dit.get("language")), f"__none_{_dit.get('id')}")
            if _dkey not in _diag_clusters:
                _diag_clusters[_dkey] = []
                _diag_order.append(_dkey)
            _diag_clusters[_dkey].append(_dit)
        cluster_items = []
        for _dkey in _diag_order:
            _grp = _diag_clusters[_dkey]
            _best, _best_rank = _grp[0], -1
            for _dit in _grp:
                if _dit.get("reject") or _dit.get("end_min") is None:
                    continue  # unjudged seed: never the cluster representative when a judged seed exists
                _dcls = _paired_class(replay, _dit, threshold, countdown)
                _drank = _SAFETY_RANK.get(_dcls, 0) if _dcls is not None else -1
                if _drank > _best_rank:
                    _best, _best_rank = _dit, _drank
            cluster_items.append(_best)
        if cluster_items:
            rule = lambda it: replay.replay(it, threshold, countdown)  # noqa: E731
            all_row = replay.table(cluster_items, rule).get("all") or empty_table_row()
            tab = replay.table(cluster_items, rule, key=lambda it: str(it.get("language")))
        else:
            tab, all_row = {}, empty_table_row()
        _lab = sum(1 for _, i in eval_pairs if not i.get("reject") and i.get("end_min") is not None)
        per_regime_tables[rc["regime"]] = {
            "all": all_row, "by_language": tab,
            "labelled_share": (round(_lab / len(eval_pairs), 4) if eval_pairs else None)}
        regime_receipts[rc["regime"]] = {
            "dump_dir": rc["dir"], "index_sha256": rc["index_sha256"],
            "meta_sha256": rc["meta_sha256"],
            "valid_for": _enrich_valid_for(ctx["valid_for"], [rc["meta"]], threshold, countdown),
            "n_rows": len(rc["rows"]), "n_joined": len(rc["pairs"]),
            "n_confirm_excluded": rc.get("n_confirm", 0),
            "n_evaluated_fit_replay": len(eval_pairs),
            "n_seed_items_evaluated": len(screen_items),
            "n_cluster_unique_items": len(cluster_items),
            "n_missing_label": rc.get("n_missing_label", 0),
            "n_missing_label_explained_crossing": rc.get("n_missing_label_explained_crossing", 0),
            "prove_status": ("not_proven_no_head" if head_w is None
                             else "FAILED" if failures else "PROVEN"),
            "prove_max_abs_diff": worst,
            "prove_failures_first": failures[:5],
            "table": {"all": all_row, "by_language": tab},
            "labelled_share_by_language": labelled_share_by_language([it for _, it in eval_pairs]),
        }
    gates = evaluate_diagnose(per_regime_tables)
    # pooled raw vs unique-by-filename (repeat seeds are clustered, not independent)
    def _pooled_row(items):
        if not items:
            return empty_table_row()
        return replay.table(items, lambda it: replay.replay(it, threshold, countdown)).get("all") or empty_table_row()
    unique_items, n_deduped = dedupe_by_filename(pooled_items)
    pooled = {
        "raw": {**_pooled_row(pooled_items), "n_items": len(pooled_items)},
        "unique_by_filename": {**_pooled_row(unique_items), "n_items": len(unique_items),
                               "n_deduped_repeat_seeds": n_deduped},
        "note": "repeat seeds of one panel share (language, filename); unique counts are the "
                "honest pooled denominators, raw counts are reported for provenance",
    }
    if integrity_failures:
        verdict, recommendation, code = "INTEGRITY_FAILED", "DO_NOT_PROCEED", 4
    elif gates["verdict"] == "EOS_HEALTHY" and head_w is None:
        # standalone diagnose without head proof can never claim HEALTHY
        # (#6c fix 4); the pipeline always supplies/extracts a head
        verdict, recommendation, code = "EOS_INCONCLUSIVE", "NO_DECISION", 4
    elif gates["verdict"] == "EOS_HEALTHY":
        verdict, recommendation, code = "EOS_HEALTHY", "SKIP-REPAIR", 0
    elif gates["verdict"] == "EOS_PATHOLOGY":
        verdict, recommendation, code = "EOS_PATHOLOGY", "PROCEED-TO-REPAIR", 3
    else:
        verdict, recommendation, code = "EOS_INCONCLUSIVE", "NO_DECISION", 4
    receipt = _base_receipt(SCHEMA_DIAGNOSE)
    receipt.update({
        "status": "COMPLETE" if not integrity_failures else "INTEGRITY_FAILED",
        "items": str(items_path), "items_sha256": sha256_streamed(items_path),
        "items_filter": ctx["filter_report"],
        "head_original": head_info,
        "threshold": threshold, "countdown": countdown,
        "valid_for": _enrich_valid_for(ctx["valid_for"], ctx["metas"], threshold, countdown),
        "adapter_source": ctx["adapter"].source,
        "next_sources": _next_source_hashes(resolved_next),
        "regimes": regime_receipts,
        "pooled": pooled,
        "gates": gates,
        "verdict": verdict, "recommendation": recommendation,
        "integrity_failures_first": integrity_failures[:10],
        "phase_costs_s": {"diagnose_s": _timing(t0)},
    })
    if out_path:
        write_json_atomic(out_path, receipt)
        receipt["out"] = str(out_path)
    return receipt, code


# ------------------------------------------------------------------------ fit

def run_fit(regime_specs_list, items_path, head_orig_path, out_dir, fit_tool,
            l2: str = DEFAULT_L2, head_set=None, threshold: float = -1.0,
            countdown: int = 1, next_dir=None, python=None):
    """Present + prove + fit.  -> (receipt, exit_code); receipt is written to
    <out_dir>/fit_receipt.json once the out dir exists.  Refusals before the
    out dir is created raise (CLI maps FileExistsError->6, others->4)."""
    t0 = time.monotonic()
    out_dir = Path(out_dir)
    ensure_absent(out_dir, "fit out dir")
    resolved_next = find_next_dir(next_dir)
    adapter = _adapter_ns(resolved_next)
    dumps = [load_dump_dir(d, name) for name, d in regime_specs_list]
    index_all = [r for d in dumps for r in d["rows"]]

    # valid_for: one checkpoint / weight set / serving cfg across all dumps
    metas = []
    for d in dumps:
        if d["meta"] is None:
            raise ValueError(f"{d['dir']}: no eos_dump.json (fit requires dump metadata with valid_for)")
        metas.append(d["meta"])
    inferred_weights = {((m.get("checkpoint") or {}).get("weights")) for m in metas}
    chosen_set = head_set or (inferred_weights.pop() if len(inferred_weights) == 1 else None)
    if chosen_set not in ("raw", "ema"):
        raise ValueError("fit needs one weight set: pass --head-set raw|ema (dump metas disagree or missing)")
    vfs = [adapter.valid_for(m, chosen_set) for m in metas]
    if any(v != vfs[0] for v in vfs):
        raise ValueError("the dumps are not of one checkpoint, weight set and guidance value")
    vf = vfs[0]
    serving_cfg = vf["cfg"]

    items = load_jsonl(items_path)
    kept_items, filter_report = filter_items_crossing(index_all, items, adapter.item_id)
    # Dropping an item must drop its dump row too, or the strict adapter join
    # refuses on the orphaned trajectory (the coordinator's manual workflow
    # used *_filt dump dirs for exactly this; the tool now does it itself).
    dropped_ids = set(filter_report["dropped_crossing_ids"]) | set(filter_report["dropped_invalid_split_ids"])
    index_kept = []
    for r in index_all:
        rid = adapter.item_id(r)  # malformed rows fail closed (no silent skip)
        if rid not in dropped_ids:
            index_kept.append(r)
    filter_report = {**filter_report, "n_index_rows_dropped_with_items": len(index_all) - len(index_kept),
                     "n_index_rows_after_filter": len(index_kept)}
    pairs, problems = adapter.join(index_kept, kept_items, verify_split=True)
    if problems:
        raise ValueError("REFUSED join: " + "; ".join(problems[:6]))

    t_prove = time.monotonic()
    w0, b0, head_info = load_head_arrays(head_orig_path)
    # confirm trajectories are never even loaded offline (Neon #6b Q1.3):
    prove_pairs = [(r, i) for r, i in pairs if i.get("split") != "confirm"]
    worst, failures = _prove_pairs(prove_pairs, w0, b0)
    prove_s = _timing(t_prove)
    if failures:
        raise ValueError("REFUSED prove (original head vs dumped logits): " + "; ".join(failures[:3]))

    # replay module is needed for the fit screen; load before writing anything
    try:
        replay = _replay_mod(resolved_next)
        replay_error = None
    except FileNotFoundError as e:
        replay, replay_error = None, str(e)

    t_present = time.monotonic()
    out_dir.mkdir(parents=True)
    d1_dump = out_dir / "d1" / "dump"
    labels: dict = {}
    stems: dict = {}
    presented_prove_worst = 0.0
    presented_prove_failures = []
    for n_item, (drow, it) in enumerate(pairs):
        if it["split"] != "fit":
            continue
        lang = str(drow["language"])
        name = f"item{n_item:06d}"
        stems[name] = it["id"]
        lang_dir = d1_dump / lang
        lang_dir.mkdir(parents=True, exist_ok=True)
        z, logit = load_trajectory(drow)
        arrays = presented_arrays(z, serving_cfg)
        # explicit presentation proof: original head on presented zc == dumped logits
        c = prove_max_abs(w0, b0, arrays["zc"], logit)
        if c is None or c > PROVE_TOLERANCE:
            presented_prove_failures.append(f"{it['id']}: presented zc reproduces dumped logits diff {c}")
        else:
            presented_prove_worst = max(presented_prove_worst, c)
        dest = lang_dir / f"{name}.v.npz"
        tmp = dest.with_name(dest.name + ".tmp")
        with open(tmp, "wb") as f:
            np.savez(f, **arrays)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, dest)
        labels[f"{lang}|{name}|v"] = adapter.d1_label(it)
    lab_p = out_dir / "d1" / "labels_fit.json"
    write_json_atomic(lab_p, {"items": labels})
    write_json_atomic(out_dir / "d1" / "stems.json", stems)
    present_s = _timing(t_present)

    presented_by_lang: dict = {}
    labelled_by_lang: dict = {}
    for _k, _v in labels.items():
        _lang = _k.split("|", 1)[0]
        presented_by_lang[_lang] = presented_by_lang.get(_lang, 0) + 1
        if _v.get("ok"):
            labelled_by_lang[_lang] = labelled_by_lang.get(_lang, 0) + 1
    _ckpt_langs: set = set()
    for _m in metas:
        _tl = (((_m.get("checkpoint") or {}).get("training") or {}).get("languages")) or []
        _ckpt_langs.update(str(x) for x in _tl)
    receipt = _base_receipt(SCHEMA_FIT)
    receipt.update({
        "status": "FAILED",
        "items": str(items_path), "items_sha256": sha256_streamed(items_path),
        "dumps": [{"regime": d["regime"], "dump_dir": d["dir"],
                   "index_sha256": d["index_sha256"], "meta_sha256": d["meta_sha256"]}
                  for d in dumps],
        "next_sources": _next_source_hashes(resolved_next),
        "fit_presented_by_language": presented_by_lang,
        "fit_labelled_by_language": labelled_by_lang,
        "checkpoint_languages": sorted(_ckpt_langs),
        "items_filter": filter_report,
        "items_per_split_language_all": counts_by_split_language(items),
        "items_per_split_language_kept": counts_by_split_language(kept_items),
        "labelled_share_by_language_all": labelled_share_by_language(items),
        "labelled_share_by_language_kept": labelled_share_by_language(kept_items),
        "adapter_source": adapter.source,
        "head_original": head_info,
        "valid_for": _enrich_valid_for(vf, metas, threshold, countdown),
        "serving_cfg": serving_cfg,
        "fit_cfg_presentation": FIT_CFG,
        "l2": str(l2),
        "neg_rejected": True,
        "prove_dumped_max_abs_diff": worst,
        "prove_presented_max_abs_diff": None if presented_prove_failures else presented_prove_worst,
        "presented_prove_failures_first": presented_prove_failures[:5],
        "fit_items_presented": len(labels),
        "fit_tool": {"path": str(fit_tool),
                     "sha256": sha256_streamed(fit_tool) if Path(fit_tool).exists() else None},
        "threshold": threshold, "countdown": countdown,
        "phase_costs_s": {"prove_s": prove_s, "present_s": present_s},
    })
    if presented_prove_failures:
        receipt["status"] = "FAILED"
        receipt["phase_costs_s"]["total_s"] = _timing(t0)
        write_json_atomic(out_dir / "fit_receipt.json", receipt)
        return receipt, 4

    t_fit = time.monotonic()
    new_p = out_dir / "head_refit.pt"
    cmd = build_fit_command(fit_tool, str(d1_dump), str(lab_p), head_orig_path, str(new_p),
                            l2=str(l2), python=python)
    run = subprocess.run(cmd, capture_output=True, text=True)
    write_text_atomic(out_dir / "fit_tool.log", run.stdout + "\n--- stderr ---\n" + run.stderr)
    receipt["fit_command"] = cmd
    receipt["fit_tool_rc"] = run.returncode
    receipt["phase_costs_s"]["fit_s"] = _timing(t_fit)
    if run.returncode != 0 and new_p.exists():
        os.replace(new_p, str(new_p) + ".from_failed_fit")
        receipt["head_from_failed_fit"] = str(new_p) + ".from_failed_fit"
    new_head = None
    if run.returncode == 0 and new_p.exists():
        try:
            w1, b1, info1 = load_head_arrays(new_p)
        except Exception as e:  # noqa: BLE001 - recorded, fit fails closed
            receipt["fit_problem"] = f"cannot load refitted head: {e}"
            w1 = b1 = None
        if w1 is not None:
            if w1.shape != w0.shape or not np.isfinite(w1).all() or not np.isfinite(b1) \
                    or not float(w1.dot(w1)) > 0:
                receipt["fit_problem"] = "refitted head is not a finite, non-zero vector of the original size"
            else:
                new_head = (w1, b1, info1)
    if new_head is None:
        receipt.setdefault("fit_problem", "fit tool failed or produced no usable head")
        receipt["phase_costs_s"]["total_s"] = _timing(t0)
        write_json_atomic(out_dir / "fit_receipt.json", receipt)
        return receipt, 4

    w1, b1, info1 = new_head
    receipt["head_refit"] = {**info1, "path": str(new_p),
                             "sha256": sha256_streamed(new_p),
                             "cosine_to_original": float(w0.dot(w1) / ((w0.dot(w0) ** 0.5) * (w1.dot(w1) ** 0.5))),
                             "bias_original": b0, "bias_refit": b1}
    # fit-tool recorded extras (neg-only count etc.) when present
    try:
        import torch  # noqa: PLC0415 - lazy, only to read fit-tool metadata fields
        hd = torch.load(str(new_p), map_location="cpu", weights_only=False)
        if isinstance(hd, dict):
            receipt["fit_tool_head_meta"] = {
                k: hd.get(k) for k in ("branch", "cfg", "n_items", "n_neg_only_items",
                                       "n_frames", "pos_frames", "note") if k in hd}
    except Exception:
        receipt["fit_tool_head_meta"] = None

    t_screen = time.monotonic()
    if replay is not None:
        screen_items, per_new = [], {}
        for drow, it in pairs:
            if it["split"] == "confirm":
                continue  # never read offline: reserved for free-running confirmation
            z, logit = load_trajectory(drow)
            screen_items.append(_screen_item(it, drow, logit, "head_silenced_dump"))
            per_new[it["id"]] = _adapter_ns(resolved_next).apply_head(
                np.asarray(z, dtype=np.float64), w1, b1)
        receipt["screen"] = replay.screen(screen_items, float(threshold), int(countdown),
                                          list(DEFAULT_SHIFTS), heads={"refit": per_new})
        receipt["screen_status"] = "COMPLETE"
    else:
        receipt["screen"] = None
        receipt["screen_status"] = f"UNAVAILABLE: {replay_error}"
    receipt["phase_costs_s"]["screen_s"] = _timing(t_screen)
    receipt["phase_costs_s"]["total_s"] = _timing(t0)
    receipt["status"] = "COMPLETE"
    write_json_atomic(out_dir / "fit_receipt.json", receipt)
    return receipt, 0


# -------------------------------------------------------------------- validate

def _paired_class(replay, item_with_logits, threshold, countdown, logits=None, shift=0.0):
    r = replay.replay(item_with_logits, threshold, countdown, shift=shift, logits=logits)
    if r["status"] != "ok":
        return None
    return replay.classify(r["frames"], r["fired"], item_with_logits["end_min"], item_with_logits["end_max"])


def run_validate(regime_specs_list, items_path, head_refit_path, head_orig_path=None,
                 out_path=None, allow_unjudged_regime: bool = False,
                 threshold: float = -1.0, countdown: int = 1, next_dir=None,
                 regime_pathological: dict | None = None,
                 regime_premature_pathological: dict | None = None,
                 fit_labelled_languages=None):
    """-> (receipt, exit_code) 0 PASS / 4 FAIL|INCONCLUSIVE|USE_BIAS_ONLY.

    Paired per-item classes are computed with eos_replay.replay/classify on
    the common judged replay set; eos_replay.screen is run per regime
    (record) and once pooled (the single bias-shift selection).  PASS
    requires --head-orig proof (head-orig missing => INCONCLUSIVE).
    regime_pathological: optional {regime: bool} from a diagnose receipt;
    otherwise derived per regime from served replay premature/never rates.
    """
    t0 = time.monotonic()
    if out_path:
        ensure_absent(out_path, "validate receipt")
    _regime_names = {n for n, _ in regime_specs_list}
    for _map, _flag in ((regime_pathological, "--regime-pathological"),
                        (regime_premature_pathological, "--regime-premature-pathological")):
        if _map:
            _unknown = sorted(set(_map) - _regime_names)
            if _unknown:
                raise ValueError(f"{_flag} names not among the regimes {_unknown} (valid: {sorted(_regime_names)})")
    resolved_next = find_next_dir(next_dir)
    replay = _replay_mod(resolved_next)
    ctx = _prepare(regime_specs_list, items_path, resolved_next)
    adapter = ctx["adapter"]

    w1, b1, refit_info = load_head_arrays(head_refit_path)
    receipt_head_orig = None
    integrity_failures: list = []
    w0 = b0 = None
    if head_orig_path:
        w0, b0, receipt_head_orig = load_head_arrays(head_orig_path)
        for rc in ctx["regimes"]:
            eval_pairs = [(r, i) for r, i in rc["pairs"] if i.get("split") != "confirm"]
            _, failures = _prove_pairs(eval_pairs, w0, b0)
            integrity_failures += [f"{rc['regime']}:{f}" for f in failures[:3]]

    # per-regime screens (record) + pooled screen (single bias selection)
    per_regime_screens: dict = {}
    regime_screen_items: dict = {}
    regime_per_new: dict = {}
    pooled_items_all: list = []
    pooled_per_new: dict = {}
    for rc in ctx["regimes"]:
        screen_items, per_new = [], {}
        for row, it in rc["pairs"]:
            if it["split"] == "confirm":
                continue
            z, logit = load_trajectory(row)
            item = _screen_item(it, row, logit, rc["regime"])
            item["filename"] = row.get("filename")
            item["_frames"] = row.get("frames")
            screen_items.append(item)
            per_new[it["id"]] = adapter.apply_head(np.asarray(z, dtype=np.float64), w1, b1)
        regime_screen_items[rc["regime"]] = screen_items
        regime_per_new[rc["regime"]] = per_new
        pooled_items_all.extend(screen_items)
        pooled_per_new.update(per_new)
        if screen_items:
            per_regime_screens[rc["regime"]] = replay.screen(
                screen_items, float(threshold), int(countdown), list(DEFAULT_SHIFTS),
                heads={"refit": per_new})
        else:
            per_regime_screens[rc["regime"]] = {
                "schema": "upb-eos-replay-screen/1", "threshold": threshold, "countdown": countdown,
                "bias_selection": {"chosen": None, "grid": []},
                "rejection_audit": {"fit": {}, "replay": {}},
                "candidates": {"served": {"fit": {"all": empty_table_row()}, "replay": {"all": empty_table_row()}},
                               "refit": {"fit": {"all": empty_table_row()}, "replay": {"all": empty_table_row()}}}}
    if pooled_items_all:
        # deterministic pooled-fit dedup across regime order (Neon #6c B2.2:
        # sort by (language, filename, id) BEFORE first-wins dedup), and
        # choose_shift aligned with the Q2.3 raw-share floor: at raw
        # labelled share in [0.35, 0.50) the upstream default
        # max_unjudged_share=0.50 would silently refuse every shift.
        _pooled_sorted = sorted(pooled_items_all,
                                key=lambda it: (str(it.get("language")), str(it.get("filename")), str(it.get("id"))))
        _pooled_dedup, _ = dedupe_by_filename(_pooled_sorted)
        _pooled_dedup_new = {it["id"]: pooled_per_new[it["id"]] for it in _pooled_dedup}
        pooled_screen = replay.screen(_pooled_dedup, float(threshold), int(countdown),
                                      list(DEFAULT_SHIFTS), heads={"refit": _pooled_dedup_new},
                                      min_judged=60, max_unjudged_share=0.65)
    else:
        pooled_screen = {"bias_selection": {"chosen": None, "grid": []}, "candidates": {}}
    pooled_shift = (pooled_screen.get("bias_selection") or {}).get("chosen")

    # paired replay items per regime (common judged set)
    per_regime_data: dict = {}
    regime_receipts: dict = {}
    pooled_bias_items: list = []
    all_paired: list = []
    for rc in ctx["regimes"]:
        name = rc["regime"]
        items_by_id = {it["id"]: it for it in regime_screen_items[name]}
        paired: list = []
        n_excluded_unjudged = 0
        for row, it in rc["pairs"]:
            if it.get("split") != "replay":
                continue
            if it.get("reject") or it.get("end_min") is None:
                continue  # not labelled: stays out of judged, counted in labelled_share
            sitem = items_by_id.get(it["id"])
            if sitem is None:
                n_excluded_unjudged += 1
                continue
            served_cls = _paired_class(replay, sitem, threshold, countdown)
            refit_cls = _paired_class(replay, sitem, threshold, countdown,
                                      logits=regime_per_new[name][it["id"]])
            bias_cls = (_paired_class(replay, sitem, threshold, countdown, shift=float(pooled_shift))
                        if pooled_shift is not None else None)
            if served_cls is None or refit_cls is None:
                n_excluded_unjudged += 1
                continue
            duration = it.get("end_max")
            if duration is None:
                duration = (row.get("frames") or 0) / 12.5
            rec = {"id": it["id"], "filename": row.get("filename"),
                   "language": row.get("language", it.get("language")),
                   "duration_s": round(float(duration), 4),
                   "served": served_cls, "refit": refit_cls, "bias": bias_cls}
            paired.append(rec)
            all_paired.append({**rec, "_regime": name})
            pooled_bias_items.append({**rec, "_regime": name})
        # labelled shares over DE-DUPLICATED replay clusters (lang, filename):
        # covered-language share (langs >=0.5) + raw share (0.35 floor);
        # low-share languages quarantined from covered denominator (Q2.3).
        replay_pairs = [(r, i) for r, i in rc["pairs"] if i.get("split") == "replay"]
        _keys_total: dict = {}
        _keys_lab: dict = {}
        for r, i in replay_pairs:
            _lang = str(r.get("language", i.get("language")))
            _k = (_lang, r.get("filename")) if r.get("filename") is not None else (_lang, f"__none_{id(i)}")
            _keys_total.setdefault(_lang, set()).add(_k)
            if not i.get("reject") and i.get("end_min") is not None:
                _keys_lab.setdefault(_lang, set()).add(_k)
        _per_lang_share = {lg: (len(_keys_lab.get(lg, set())) / len(ks) if ks else None)
                           for lg, ks in _keys_total.items()}
        _covered_langs = {lg for lg, sh in _per_lang_share.items() if sh is not None and sh >= 0.5}
        _cov_total = sum(len(_keys_total.get(lg, set())) for lg in _covered_langs)
        _cov_lab = sum(len(_keys_lab.get(lg, set())) for lg in _covered_langs)
        share_covered = round(_cov_lab / _cov_total, 4) if _cov_total else None
        _all_total = sum(len(ks) for ks in _keys_total.values())
        _all_lab = sum(len(ks) for ks in _keys_lab.values())
        share_raw = round(_all_lab / _all_total, 4) if _all_total else None
        share = share_covered
        # pathology kind: explicit maps win, else served-derived (caps vs premature)
        _caps_map = bool(regime_pathological and regime_pathological.get(name))
        _prem_map = bool(regime_premature_pathological and regime_premature_pathological.get(name))
        if (regime_pathological is not None and name in regime_pathological) or \
                (regime_premature_pathological is not None and name in regime_premature_pathological):
            pathological = _caps_map or _prem_map
            kind = "both" if (_caps_map and _prem_map) else "caps" if _caps_map else "premature" if _prem_map else "healthy"
            basis = "explicit pathology map (diagnose receipt kinds)"
        else:
            sc = _class_counts(paired, "served")
            prem_r = _rate(sc["premature"], len(paired))
            never_r = _rate(sc["never"], len(paired))
            caps_eq = _rate(sc["never"] + sc["late"], len(paired))
            _is_caps = bool(paired and (never_r or 0) > DIAG_MAX_NEVER_RATE)
            _is_prem = bool(paired and (prem_r or 0) > DIAG_MAX_PREMATURE_RATE)
            kind = "both" if (_is_caps and _is_prem) else "caps" if _is_caps else "premature" if _is_prem else "healthy"
            pathological = kind != "healthy"
            basis = (f"derived from served replay: premature={prem_r}, never={never_r}, caps_eq={caps_eq}")
        per_regime_data[name] = {
            "screen": per_regime_screens[name],
            "pathology_kind": kind,
            "pathological": pathological,
            "pathological_basis": basis,
            "labelled_share_covered": share_covered,
            "labelled_share_raw": share_raw,
            "labelled_share": share_covered,
            "items": paired,
        }
        regime_receipts[name] = {
            "dump_dir": rc["dir"], "index_sha256": rc["index_sha256"],
            "meta_sha256": rc["meta_sha256"],
            "valid_for": _enrich_valid_for(ctx["valid_for"], [rc["meta"]], threshold, countdown),
            "n_rows": len(rc["rows"]), "n_joined": len(rc["pairs"]),
            "n_confirm_excluded": rc.get("n_confirm", 0),
            "n_missing_label": rc.get("n_missing_label", 0),
            "n_missing_label_explained_crossing": rc.get("n_missing_label_explained_crossing", 0),
            "n_screen_items": len(regime_screen_items[name]),
            "n_paired_replay_common": len(paired),
            "n_replay_unjudged_excluded": n_excluded_unjudged,
            "labelled_share_replay": share,
            "labelled_share_covered": share_covered,
            "labelled_share_raw": share_raw,
            "pathology_kind": kind,
            "pathological": pathological,
            "pathological_basis": basis,
            "screen": per_regime_screens[name],
        }
    _fit_langs_set = set(fit_labelled_languages) if fit_labelled_languages is not None else None
    # coverage summary (consumed by run_export's coverage contract):
    # cluster-deduplicated denominators (judged clusters AND replay-item
    # clusters share the same (language, filename) basis, Neon #6b B2).
    pooled_clusters = aggregate_clusters(all_paired)
    _replay_keys_total: dict = {}
    _replay_keys_lab: dict = {}
    _fit_durations: list = []
    for rc in ctx["regimes"]:
        for row, it in rc["pairs"]:
            _lang = str(row.get("language", it.get("language")))
            if it.get("split") == "replay":
                _k = (_lang, row.get("filename")) if row.get("filename") is not None else (_lang, f"__none_{id(it)}")
                _replay_keys_total.setdefault(_lang, set()).add(_k)
                if not it.get("reject") and it.get("end_min") is not None:
                    _replay_keys_lab.setdefault(_lang, set()).add(_k)
            if it.get("split") == "fit" and not it.get("reject") and it.get("end_max") is not None:
                _fit_durations.append(float(it["end_max"]))
    lang_info: dict = {}
    for lang in sorted(set(_replay_keys_total) | {str(x.get("language")) for x in pooled_clusters}):
        cl = [c for c in pooled_clusters if str(c.get("language")) == lang]
        rc_c = _cluster_counts(cl, "refit")
        sc_c = _cluster_counts(cl, "served")
        n_j = len(cl)
        total = len(_replay_keys_total.get(lang, set()))
        lang_info[lang] = {
            "judged_replay_unique": n_j,
            "n_replay_items": total,
            "labelled_share": (round(len(_replay_keys_lab.get(lang, set())) / total, 4) if total else None),
            "premature_count": rc_c["premature"],
            "premature_rate": _rate(rc_c["premature"], n_j),
            "never_count": rc_c["never"],
            "never_rate": _rate(rc_c["never"], n_j),
            "good_rate_refit": rc_c["good_rate"],
            "good_rate_served": sc_c["good_rate"],
            "delta_good": (round(rc_c["good_rate"] - sc_c["good_rate"], 4)
                           if rc_c["good_rate"] is not None and sc_c["good_rate"] is not None else None),
            "delta_premature": (round(rc_c["premature"] / n_j - sc_c["premature"] / n_j, 4) if n_j else None),
        }
    durations = [c["duration_s"] for c in pooled_clusters if c.get("duration_s") is not None]
    def _bucket(d):
        return "short_lt3s" if d < 3 else "medium_3_8s" if d <= 8 else "long_gt8s"
    buckets: dict = {}
    for bname in ("short_lt3s", "medium_3_8s", "long_gt8s"):
        bc = [c for c in pooled_clusters if c.get("duration_s") is not None and _bucket(c["duration_s"]) == bname]
        buckets[bname] = {"judged_unique": len(bc),
                          "premature_count": sum(1 for c in bc if c["refit_premature"]),
                          "premature_rate": _rate(sum(1 for c in bc if c["refit_premature"]), len(bc)),
                          "never_count": sum(1 for c in bc if c["refit_never"])}
    per_regime_ranges: dict = {}
    for rc in ctx["regimes"]:
        _durs = [c["duration_s"] for c in all_paired
                 if c.get("_regime") == rc["regime"] and c.get("duration_s") is not None]
        per_regime_ranges[rc["regime"]] = duration_range_s(_durs)
    _ckpt_langs: set = set()
    for _m in ctx["metas"]:
        _ckpt_langs.update(str(x) for x in (((_m.get("checkpoint") or {}).get("training") or {}).get("languages") or []))
    coverage = {
        "languages": lang_info,
        "validated_duration_range_s": duration_range_s(durations),
        "per_regime_duration_range_s": per_regime_ranges,
        "fit_duration_range_s": duration_range_s(_fit_durations),
        "duration_buckets": buckets,
        "duration_source": "item end_max (s) for judged replay items (cluster mean over seeds); "
                           "fallback dump index frames/12.5",
        "n_pooled_unique_judged_replay": len(pooled_clusters),
        "checkpoint_languages": sorted(_ckpt_langs),
        "held_out_guardrail": ("EVALUATED" if _fit_langs_set is not None
                               else "NOT_EVALUATED_NO_FIT_LANGUAGES_DECLARED "
                                    "(standalone validate without --fit-labelled-language; "
                                    "export still fail-closes via coverage_contract)"),
    }
    # held-out-from-fit guardrail failures (fail-closed in the gate)
    held_out_failures: list = []
    if _fit_langs_set is not None:
        for lang, info in lang_info.items():
            if lang in _fit_langs_set:
                continue
            if info["judged_replay_unique"] >= COV_MIN_JUDGED_REPLAY and info["labelled_share"] is not None \
                    and info["labelled_share"] >= HELDOUT_MIN_LABELLED_SHARE:
                _floor = -max(0.02, 1.0 / info["judged_replay_unique"]) if info["judged_replay_unique"] else -0.02
                if (info["never_count"] or 0) > 0 or (info["delta_premature"] or 0) > HELDOUT_MAX_DELTA_PREMATURE \
                        or info["delta_good"] is None or info["delta_good"] < _floor:
                    held_out_failures.append(lang)
    gates = evaluate_validate(per_regime_data, pooled_bias_items=pooled_bias_items,
                              pooled_bias_shift=pooled_shift,
                              allow_unjudged_regime=allow_unjudged_regime,
                              held_out_failures=held_out_failures)
    if integrity_failures:
        verdict, code = "INTEGRITY_FAILED", 4
    elif not head_orig_path:
        verdict, code = "INCONCLUSIVE", 4
        gates = {**gates, "head_orig_proof": "MISSING (PASS requires --head-orig proof)"}
    else:
        verdict, code = gates["verdict"], (0 if gates["pass"] else 4)
        gates = {**gates, "head_orig_proof": ("FAILED" if integrity_failures else "PROVEN")}
    receipt = _base_receipt(SCHEMA_VALIDATE)
    receipt.update({
        "status": verdict,
        "pass": bool(verdict == "PASS"),
        "items": str(items_path), "items_sha256": sha256_streamed(items_path),
        "items_filter": ctx["filter_report"],
        "head_refit": {**refit_info, "sha256": sha256_streamed(head_refit_path)},
        "head_original": receipt_head_orig,
        "prove_status": ("not_proven_no_head" if not head_orig_path
                         else "FAILED" if integrity_failures else "PROVEN"),
        "integrity_failures_first": integrity_failures[:10],
        "threshold": threshold, "countdown": countdown,
        "valid_for": _enrich_valid_for(ctx["valid_for"], ctx["metas"], threshold, countdown),
        "adapter_source": adapter.source,
        "next_sources": _next_source_hashes(resolved_next),
        "regimes": regime_receipts,
        "pooled_screen": pooled_screen,
        "pooled_bias_shift": pooled_shift,
        "pooled_bias_selection_scope": "ONE shift selected on the pooled fit split across regimes "
                                       "(eos_replay.choose_shift); per-regime screen bias selections are records only",
        "coverage": coverage,
        "gates": gates,
        "verdict": verdict,
        "phase_costs_s": {"validate_s": _timing(t0)},
    })
    if out_path:
        write_json_atomic(out_path, receipt)
        receipt["out"] = str(out_path)
    return receipt, code


# ---------------------------------------------------------------------- export

def _gate_summary(receipt_path):
    if not receipt_path:
        return None
    body = _load_json_or_none(receipt_path)
    if body is None:
        raise FileNotFoundError(f"gate receipt not found: {receipt_path}")
    keys = ("schema", "status", "verdict", "pass", "recommendation")
    summ = {k: body.get(k) for k in keys if k in body}
    if isinstance(body.get("gates"), dict) and "verdict" in body["gates"]:
        summ["gates_verdict"] = body["gates"]["verdict"]
    summ["path"] = str(receipt_path)
    summ["sha256"] = sha256_streamed(receipt_path)
    return summ


def run_export(source_dir=None, step=None, out_dir=None, head_path=None, weights=None,
               cfg=None, checkpoint_sha256=None, fit_receipt_path=None,
               validate_receipt_path=None, diagnose_receipt_path=None,
               next_dir=None, checkpoint_file=None, override_validate_fail: bool = False,
               allow_inconclusive_candidate: bool = False, closed_language_scope=None):
    """Derived checkpoint via derive_eos_ckpt logic (imported).  -> (receipt, code).

    Fail-closed binding (Neon #6a Q1/Q5): --fit-receipt and
    --validate-receipt are REQUIRED; cfg must equal the fit receipt's
    valid_for.cfg; both receipts' head_refit sha256 must match the head
    being exported; validate pass must be True unless
    override_validate_fail (stamped into valid_for); a supplied diagnose
    receipt must read EOS_PATHOLOGY.  Writes <out_dir>/receipt.json always
    once the out dir is created."""
    t0 = time.monotonic()
    out_dir = Path(out_dir)
    ensure_absent(out_dir, "export out dir")
    if weights not in ("raw", "ema"):
        raise ValueError("export weights must be raw|ema")
    if checkpoint_file:
        ckpt_path = Path(checkpoint_file)
        src_dir = ckpt_path.parent
        if step is None:
            stem = ckpt_path.stem  # checkpoint_NNNNNN
            try:
                step = int(stem.rsplit("_", 1)[1])
            except Exception:
                raise ValueError(f"cannot derive step from checkpoint name {ckpt_path.name!r}; pass --step")
    else:
        if source_dir is None or step is None:
            raise ValueError("export needs --checkpoint or --source-dir + --step")
        src_dir = Path(source_dir)
        ckpt_path = src_dir / f"checkpoint_{int(step):06d}.pt"
    out_ckpt = out_dir / ckpt_path.name
    if Path(ckpt_path).resolve() == out_ckpt.resolve() or src_dir.resolve() == out_dir.resolve():
        raise ValueError("refusing: export output is the source checkpoint/dir (source is never overwritten)")
    if not ckpt_path.exists():
        raise FileNotFoundError(f"source checkpoint not found: {ckpt_path}")
    if not fit_receipt_path:
        raise ValueError("export requires --fit-receipt (fail-closed binding to the fit that produced the head)")
    if not validate_receipt_path:
        raise ValueError("export requires --validate-receipt (fail-closed binding to a passing validate; "
                         "see --override-validate-fail for the explicit, stamped escape)")

    fit_receipt = _load_json_or_none(fit_receipt_path)
    if fit_receipt is None:
        raise FileNotFoundError(f"fit receipt not found: {fit_receipt_path}")
    validate_receipt = _load_json_or_none(validate_receipt_path)
    if validate_receipt is None:
        raise FileNotFoundError(f"validate receipt not found: {validate_receipt_path}")
    diagnose_receipt = _load_json_or_none(diagnose_receipt_path) if diagnose_receipt_path else None
    if diagnose_receipt_path and diagnose_receipt is None:
        raise FileNotFoundError(f"diagnose receipt not found: {diagnose_receipt_path}")
    diagnose_verdict = None
    if diagnose_receipt is not None:
        diagnose_verdict = diagnose_receipt.get("verdict") or (diagnose_receipt.get("gates") or {}).get("verdict")
        if diagnose_verdict != "EOS_PATHOLOGY":
            raise ValueError(f"refusing export: diagnose receipt verdict is {diagnose_verdict!r}, "
                             "not EOS_PATHOLOGY (never repair/export a healthy checkpoint)")
    head_sha = sha256_streamed(head_path)
    fit_head_sha = ((fit_receipt.get("head_refit") or {}).get("sha256"))
    if not fit_head_sha or fit_head_sha != head_sha:
        raise ValueError("refusing export: head sha256 does not match fit receipt head_refit.sha256 "
                         f"({fit_head_sha!r} != {head_sha!r})")
    val_head_sha = ((validate_receipt.get("head_refit") or {}).get("sha256"))
    if not val_head_sha or val_head_sha != head_sha:
        raise ValueError("refusing export: head sha256 does not match validate receipt head_refit.sha256 "
                         f"({val_head_sha!r} != {head_sha!r})")
    # Two-stage binding (Neon #6b Q2): PASS -> normal candidate;
    # INCONCLUSIVE with zero hard fails + PROVEN head-orig proof ->
    # --allow-inconclusive-candidate; anything else needs the diagnostic
    # --override-validate-fail.  Stages are stamped into valid_for.
    val_pass = validate_receipt.get("pass") is True
    _vgates = validate_receipt.get("gates") or {}
    _hard = bool((_vgates.get("pooled") or {}).get("hard_fail_reasons")) or any(
        (r.get("hard_fail_reasons")) for r in (_vgates.get("regimes") or {}).values())
    _recorded = []
    for _r in (_vgates.get("regimes") or {}).values():
        _recorded += list(_r.get("proven_harm_reasons") or [])
        _recorded += list(_r.get("recorded_hard_reasons_uncovered") or [])
    # pooled recorded/inconclusive premature reasons also block (#6c fix 2):
    # current receipts carry recorded_hard_reasons; legacy receipts recorded
    # underpowered pooled premature failures only as inconclusive reasons
    _pooled_gates = _vgates.get("pooled") or {}
    _recorded += list(_pooled_gates.get("recorded_hard_reasons") or [])
    _recorded += list(_pooled_gates.get("recorded_premature_reasons") or [])
    for _pr in (_pooled_gates.get("inconclusive_reasons") or []):
        if "premature point" in str(_pr) or "premature CP upper" in str(_pr):
            _recorded.append(_pr)
    # defensive PASS branch (#6c fix 1): a PASS claim carrying any hard or
    # recorded harm, an unproven head, or a non-PASS verdict never exports
    # at the normal stage (stale/forged receipts included)
    pass_ok = bool(val_pass and validate_receipt.get("verdict") == "PASS"
                   and validate_receipt.get("prove_status") == "PROVEN"
                   and (_vgates.get("verdict") in (None, "PASS"))
                   and not _hard and not _recorded)
    inconclusive_eligible = bool(
        validate_receipt.get("verdict") == "INCONCLUSIVE"
        and validate_receipt.get("prove_status") == "PROVEN"
        and not _hard and not _recorded)
    candidate_used = bool(allow_inconclusive_candidate and inconclusive_eligible and not pass_ok)
    override_used = bool(override_validate_fail and not pass_ok and not candidate_used)
    if not pass_ok and not candidate_used and not override_used:
        raise ValueError(f"refusing export: validate receipt pass is not a clean PASS "
                         f"(pass={val_pass}, verdict={validate_receipt.get('verdict')!r}, "
                         f"prove_status={validate_receipt.get('prove_status')!r}, hard_fail={_hard}, "
                         f"recorded_hard_reasons={_recorded!r}, inconclusive_eligible={inconclusive_eligible}); "
                         "use --allow-inconclusive-candidate only for a proven, hard-fail-free INCONCLUSIVE, "
                         "or --override-validate-fail as an explicit stamped diagnostic override")
    export_stage = EXPORT_STAGE if pass_ok else EXPORT_STAGE_INCONCLUSIVE if candidate_used else EXPORT_STAGE_OVERRIDE

    source_sha = sha256_streamed(ckpt_path)
    if checkpoint_sha256 and checkpoint_sha256 != source_sha:
        raise ValueError(f"checkpoint sha256 mismatch: expected {checkpoint_sha256}, source is {source_sha}")
    vf_fit = fit_receipt.get("valid_for") or {}
    if not vf_fit.get("checkpoint_sha256") or vf_fit.get("checkpoint_sha256") != source_sha:
        raise ValueError("fit receipt valid_for.checkpoint_sha256 does not match the source checkpoint")
    if fit_receipt.get("status") != "COMPLETE":
        raise ValueError(f"refusing export: fit receipt status is {fit_receipt.get('status')!r}, not COMPLETE")
    if not vf_fit.get("weights") or vf_fit["weights"] != weights:
        raise ValueError(f"fit receipt valid_for.weights {vf_fit.get('weights')!r} != --weights {weights!r} (required, non-null)")
    if vf_fit.get("cfg") is None:
        raise ValueError("refusing export: fit receipt valid_for.cfg is null/missing (required, non-null)")
    if cfg is not None and float(cfg) != float(vf_fit["cfg"]):
        raise ValueError(f"refusing export: --cfg {cfg} != fit valid_for.cfg {vf_fit['cfg']} "
                         "(a head fitted at one serving cfg is invalid at another)")
    cfg_value = cfg if cfg is not None else vf_fit.get("cfg")
    if cfg_value is None:
        raise ValueError("export requires the serving cfg (--cfg must equal fit valid_for.cfg)")
    val_vf = validate_receipt.get("valid_for") or {}
    if not val_vf.get("checkpoint_sha256") or val_vf["checkpoint_sha256"] != source_sha:
        raise ValueError("validate receipt valid_for.checkpoint_sha256 missing or does not match the source checkpoint (required, non-null)")
    if not val_vf.get("weights") or val_vf["weights"] != weights:
        raise ValueError(f"validate receipt valid_for.weights {val_vf.get('weights')!r} != --weights {weights!r} (required)")
    if val_vf.get("cfg") is None or float(val_vf["cfg"]) != float(cfg_value):
        raise ValueError(f"validate receipt valid_for.cfg {val_vf.get('cfg')!r} != serving cfg {cfg_value!r} (required)")
    if val_vf.get("threshold") is None or vf_fit.get("threshold") is None \
            or float(val_vf["threshold"]) != float(vf_fit["threshold"]):
        raise ValueError(f"validate threshold {val_vf.get('threshold')!r} != fit threshold {vf_fit.get('threshold')!r} (required, non-null)")
    if val_vf.get("countdown") is None or vf_fit.get("countdown") is None \
            or int(val_vf["countdown"]) != int(vf_fit["countdown"]):
        raise ValueError(f"validate countdown {val_vf.get('countdown')!r} != fit countdown {vf_fit.get('countdown')!r} (required, non-null)")
    if diagnose_receipt is not None:
        _dvf = diagnose_receipt.get("valid_for") or {}
        if not _dvf.get("checkpoint_sha256") or _dvf["checkpoint_sha256"] != source_sha \
                or _dvf.get("weights") != weights:
            raise ValueError("diagnose receipt valid_for checkpoint/weights do not match the source "
                             f"(checkpoint={_dvf.get('checkpoint_sha256')!r}, weights={_dvf.get('weights')!r})")
        if _dvf.get("cfg") is None or float(_dvf["cfg"]) != float(cfg_value):
            raise ValueError(f"diagnose receipt valid_for.cfg {_dvf.get('cfg')!r} != serving cfg {cfg_value!r} (required)")
        if _dvf.get("threshold") is None or vf_fit.get("threshold") is None \
                or float(_dvf["threshold"]) != float(vf_fit["threshold"]):
            raise ValueError(f"diagnose threshold {_dvf.get('threshold')!r} != fit threshold {vf_fit.get('threshold')!r} (required)")
        if _dvf.get("countdown") is None or vf_fit.get("countdown") is None \
                or int(_dvf["countdown"]) != int(vf_fit["countdown"]):
            raise ValueError(f"diagnose countdown {_dvf.get('countdown')!r} != fit countdown {vf_fit.get('countdown')!r} (required)")
    if not (validate_receipt.get("coverage") or {}).get("languages"):
        raise ValueError("refusing export: validate receipt carries no coverage.languages "
                         "(re-run validate with the current tool so the coverage contract can be stamped)")

    coverage = coverage_contract(fit_receipt, validate_receipt)
    closed_scope_list = [str(x) for x in closed_language_scope] if closed_language_scope else None
    if closed_scope_list:
        _not_covered = sorted(set(closed_scope_list) - set(coverage["covered_languages"]))
        _failed_named = sorted(set(closed_scope_list) & set(coverage["held_out_guardrail_failed_languages"]))
        if _not_covered or _failed_named:
            raise ValueError("refusing export: --closed-language-scope must be a subset of covered_languages "
                             f"and disjoint from held-out failures (not covered: {_not_covered}, failed: {_failed_named})")
    if coverage["scope"] == "HELD_OUT_GUARDRAIL_FAILED" and not closed_scope_list:
        raise ValueError("refusing export: held-out-from-fit guardrail FAILED for "
                         f"{coverage['held_out_guardrail_failed_languages']}; declare a closed language "
                         "scope with --closed-language-scope LANG... to restrict the repair explicitly")
    valid_for = {
        "checkpoint_sha256": source_sha,
        "weights": weights,
        "cfg": cfg_value,
        "threshold": vf_fit.get("threshold", validate_receipt.get("threshold")),
        "countdown": vf_fit.get("countdown", validate_receipt.get("countdown")),
        "lang_mode": vf_fit.get("lang_mode"),
        "lang_mode_reason": vf_fit.get("lang_mode_reason"),
        "unknown_language": vf_fit.get("unknown_language"),
        "unknown_language_reason": vf_fit.get("unknown_language_reason",
                                              "not recorded in fit receipt valid_for"),
        "covered_languages": coverage["covered_languages"],
        "covered_language_details": coverage["covered_language_details"],
        "unvalidated_languages": coverage["unvalidated_languages"],
        "held_out_languages_checked": coverage["held_out_languages_checked"],
        "held_out_from_fit_in_checkpoint": coverage["held_out_from_fit_in_checkpoint"],
        "held_out_from_fit_and_checkpoint": coverage["held_out_from_fit_and_checkpoint"],
        "held_out_guardrail_failed_languages": coverage["held_out_guardrail_failed_languages"],
        "fit_labelled_languages": coverage["fit_labelled_languages"],
        "checkpoint_languages": coverage["checkpoint_languages"],
        "scope": ("CLOSED_LANGUAGE_SET_ONLY" if closed_scope_list and coverage["scope"] == "HELD_OUT_GUARDRAIL_FAILED"
                  else coverage["scope"]),
        "closed_language_scope": closed_scope_list,
        "validated_duration_range_s": coverage["validated_duration_range_s"],
        "validated_duration_source": coverage["validated_duration_source"],
        "duration_buckets": coverage["duration_buckets"],
        "per_regime_duration_range_s": coverage["per_regime_duration_range_s"],
        "export_stage": export_stage,
        "head_refit_sha256": head_sha,
        "never_a_training_parent": True,
        "validate_binding": {
            "pass": pass_ok,
            "verdict": validate_receipt.get("verdict"),
            "receipt_sha256": sha256_streamed(validate_receipt_path),
            "override_validate_fail": bool(override_validate_fail),
            "override_used": override_used,
            "allow_inconclusive_candidate": bool(allow_inconclusive_candidate),
            "candidate_used": candidate_used,
            "inconclusive_eligible": inconclusive_eligible,
        },
        "diagnose_binding": ({"verdict": diagnose_verdict,
                              "receipt_sha256": sha256_streamed(diagnose_receipt_path)}
                             if diagnose_receipt_path else "not_supplied"),
    }
    if override_used:
        valid_for["validate_override"] = {
            "reason": "explicit --override-validate-fail (diagnostic only, stamped at export)",
            "validate_pass": False,
            "validate_verdict": validate_receipt.get("verdict"),
            "export_stage": EXPORT_STAGE_OVERRIDE,
        }
    if candidate_used:
        valid_for["inconclusive_candidate"] = {
            "reason": "INCONCLUSIVE (coverage-only gap, zero hard fails, head-orig PROVEN); "
                      "exported as candidate pending free-running confirmation",
            "validate_verdict": "INCONCLUSIVE",
            "export_stage": EXPORT_STAGE_INCONCLUSIVE,
        }

    resolved_next = find_next_dir(next_dir)
    derive = _derive_mod(resolved_next)
    keys_map = getattr(derive, "KEYS", _HEAD_KEYS)

    import torch  # noqa: PLC0415 - lazy by design (export IO layer only)
    ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    head = torch.load(str(head_path), map_location="cpu", weights_only=False)
    rep = derive.replace_head(ck, head, weights)  # ValueError/RuntimeError -> CLI 4
    out_dir.mkdir(parents=True)
    unverified = str(out_ckpt) + ".unverified"
    torch.save(ck, unverified)
    _fsync_file(unverified)
    a = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    b = torch.load(unverified, map_location="cpu", weights_only=False)
    group, kw, kb = keys_map[weights]
    diff = derive.tree_diff(a, b, {(group, kw), (group, kb)})
    # head check against the INPUT head dict (not the mutated ck), both
    # tensors, values AND dtypes (Neon #6a Q5.1.2)
    exp_w = head["weight"].detach().reshape(a[group][kw].shape).to(a[group][kw].dtype)
    exp_b = head["bias"].detach().reshape(a[group][kb].shape).to(a[group][kb].dtype)
    replaced_ok = torch.equal(b[group][kw], exp_w) and torch.equal(b[group][kb], exp_b) \
        and b[group][kw].dtype == a[group][kw].dtype and b[group][kb].dtype == a[group][kb].dtype
    after = sha256_streamed(ckpt_path)
    ok = not diff and replaced_ok and after == source_sha
    final_path = derive.publish(unverified, str(out_ckpt), ok)
    derived_sha = sha256_streamed(final_path)

    derivation = {"schema": SCHEMA_DERIVATION,
                  "source": str(ckpt_path), "source_sha256": source_sha,
                  "source_sha256_after": after,
                  "derived": final_path, "derived_sha256": derived_sha,
                  "head": str(head_path), "head_sha256": head_sha,
                  "head_valid_for_weights": weights, "head_valid_for": valid_for,
                  "replaced": rep, "differences_outside_the_head": diff[:50],
                  "n_differences": len(diff), "head_written_as_given": bool(replaced_ok),
                  "top_level_keys": sorted(str(k) for k in a),
                  "status": "COMPLETE" if ok else "FAILED"}
    write_json_atomic(out_dir / "derivation.json", derivation)

    receipt = _base_receipt(SCHEMA_EXPORT)
    receipt.update({
        "status": derivation["status"],
        "lineage": {
            "parent": {"checkpoint": str(ckpt_path), "sha256": source_sha, "step": int(step),
                       "weights": weights},
            "repaired": {"dir": str(out_dir), "checkpoint": final_path, "sha256": derived_sha,
                         "step": int(step), "weights": weights},
            "head": {"path": str(head_path), "sha256": head_sha,
                     "valid_for": valid_for},
        },
        "valid_for": valid_for,
        "derivation": derivation,
        "gates": {"diagnose": _gate_summary(diagnose_receipt_path),
                  "validate": _gate_summary(validate_receipt_path),
                  "fit": _gate_summary(fit_receipt_path)},
        "next_sources": _next_source_hashes(resolved_next),
        "optimizer": "carried verbatim from the source checkpoint (proved by the whole-checkpoint "
                     "tree diff); stale for the replaced EOS head -- never a training parent",
        "dual_weight_hazard": "the OTHER weight set in the derived file keeps its un-repaired head; "
                              "evaluate only with --weights matching valid_for.weights",
        "phase_costs_s": {"export_s": _timing(t0)},
        "derive_tool_sha256": sha256_streamed(Path(resolved_next) / "derive_eos_ckpt.py")
        if resolved_next else None,
    })
    if not ok:
        write_json_atomic(out_dir / "receipt.json", receipt)
        return receipt, 4

    # config + index (derive_eos_ckpt layout), copied from the source train dir
    cfg_src = src_dir / "config.json"
    if cfg_src.exists():
        cfg_train = json.loads(cfg_src.read_text(encoding="utf-8"))
        config_origin = str(cfg_src)
    elif isinstance(ck, dict) and isinstance(ck.get("config"), dict):
        cfg_train = dict(ck["config"])
        config_origin = "checkpoint_dict:config"
    else:
        cfg_train = {}
        config_origin = "none_minimal_derived_from_only"
    cfg_train["derived_from"] = {"checkpoint": str(ckpt_path), "sha256": source_sha,
                                 "tool": "derive_eos_ckpt.py via eos_repair.py export",
                                 "head_valid_for_weights": weights, "head_valid_for": valid_for,
                                 "never_a_training_parent": True}
    write_json_atomic(out_dir / "config.json", cfg_train)
    receipt["config_origin"] = config_origin

    index_src = src_dir / f"checkpoint_{int(step):06d}.json"
    if index_src.exists():
        index = json.loads(index_src.read_text(encoding="utf-8"))
        index.update({"full": final_path, "full_sha256": derived_sha,
                      "derived_from": {"path": str(ckpt_path), "sha256": source_sha,
                                       "mode": "eos_head", "head_valid_for_weights": weights,
                                       "head_valid_for": valid_for}})
        write_json_atomic(out_dir / index_src.name, index)
        receipt["index_origin"] = str(index_src)
    else:
        receipt["index_origin"] = None
    receipt["phase_costs_s"]["export_s"] = _timing(t0)
    write_json_atomic(out_dir / "receipt.json", receipt)
    return receipt, 0


# -------------------------------------------------------------------- pipeline

def run_pipeline(regime_specs_list, items_path=None, label_out_path=None,
                 label_script=None, head_orig_path=None, checkpoint_file=None,
                 source_dir=None, step=None, weights=None, out_dir=None,
                 fit_tool=None, l2: str = DEFAULT_L2, head_set=None,
                 threshold: float = -1.0, countdown: int = 1,
                 allow_unjudged_regime: bool = False, next_dir=None,
                 python=None):
    """diagnose -> (skip if healthy) -> label (only when --items NOT given)
    -> fit -> validate -> export, fail-closed.  An explicit --items path
    that does not exist raises FileNotFoundError (CLI exit 2) — the label
    stage is never launched silently for a typo'd path.  --weights /
    --head-set are validated upfront (mutual agreement and against the
    dump metas) before any stage runs.  -> (receipt, exit_code)."""
    t0 = time.monotonic()
    # --- upfront validation, before creating the work dir or any stage ---
    if items_path is not None and not Path(items_path).exists():
        raise FileNotFoundError(f"--items {items_path} does not exist (explicit path; refusing silent label fallback)")
    if head_set is not None and weights is not None and head_set != weights:
        raise ValueError(f"--head-set {head_set!r} != --weights {weights!r} (validated upfront, before fit)")
    _peek_dumps = [load_dump_dir(d, name) for name, d in regime_specs_list]
    _peek_weights = {(((d["meta"] or {}).get("checkpoint") or {}).get("weights")) for d in _peek_dumps}
    if len(_peek_weights) != 1 or None in _peek_weights:
        raise ValueError(f"dump metas disagree on weight set (upfront check): {sorted(str(w) for w in _peek_weights)}")
    dump_weights = next(iter(_peek_weights))
    effective_weights = head_set or weights or dump_weights
    if head_set is not None and head_set != dump_weights:
        raise ValueError(f"--head-set {head_set!r} != dump weights {dump_weights!r} (validated upfront, before fit)")
    if weights is not None and weights != dump_weights:
        raise ValueError(f"--weights {weights!r} != dump weights {dump_weights!r} (validated upfront, before fit)")
    if (checkpoint_file or source_dir) and effective_weights not in ("raw", "ema"):
        raise ValueError("--weights raw|ema (or --head-set) is required upfront when a checkpoint is given")
    work = Path(out_dir)
    ensure_absent(work, "pipeline work dir")
    resolved_next = find_next_dir(next_dir)
    work.mkdir(parents=True)
    receipt = _base_receipt(SCHEMA_PIPELINE)
    receipt["next_sources"] = _next_source_hashes(resolved_next)
    receipt["effective_weights"] = effective_weights
    stages: dict = {}

    def finish(code):
        receipt["stages"] = stages
        receipt["phase_costs_s"] = {"total_s": _timing(t0)}
        receipt["status"] = "COMPLETE" if code == 0 else "FAILED"
        receipt["exit_code"] = code
        write_json_atomic(work / "pipeline_receipt.json", receipt)
        return receipt, code

    # head resolution (extract from checkpoint when only a checkpoint is given)
    head_path = head_orig_path
    if head_path is None:
        ckpt = checkpoint_file
        if ckpt is None and source_dir is not None and step is not None:
            ckpt = str(Path(source_dir) / f"checkpoint_{int(step):06d}.pt")
        if ckpt is None:
            stages["head"] = {"status": "FAILED", "reason": "pipeline needs --head or --checkpoint/--weights to extract it"}
            return finish(4)
        if effective_weights not in ("raw", "ema"):
            stages["head"] = {"status": "FAILED", "reason": "--weights raw|ema is required to extract the head / export"}
            return finish(4)
        try:
            info = extract_head_to(ckpt, effective_weights, work / "head_orig.pt")
            head_path = str(work / "head_orig.pt")
            stages["head"] = {"status": "COMPLETE", **info}
        except Exception as e:  # noqa: BLE001
            stages["head"] = {"status": "FAILED", "reason": str(e)}
            return finish(4)

    # label (only when --items was NOT given at all; an explicit missing
    # path already raised FileNotFoundError in the upfront checks)
    items = items_path
    if items is None:
        lab_out = label_out_path or str(work / "items.jsonl")
        script = label_script or str(_REPO_ROOT / "experiments" / "r9" / "next" / "eos_label_dump.py")
        dump_dirs = [d for _, d in regime_specs_list]
        cmd = build_label_command(script, dump_dirs, lab_out, python=python)
        t_lab = time.monotonic()
        run = subprocess.run(cmd, capture_output=True, text=True)
        write_text_atomic(work / "label.log", run.stdout + "\n--- stderr ---\n" + run.stderr)
        stages["label"] = {"status": "COMPLETE" if run.returncode == 0 else "FAILED",
                           "command": cmd, "rc": run.returncode,
                           "items": lab_out, "label_s": _timing(t_lab)}
        if run.returncode != 0:
            return finish(4)
        items = lab_out
    else:
        stages["label"] = {"status": "SKIPPED_ITEMS_GIVEN", "items": str(items)}

    # diagnose
    diag_receipt, diag_code = run_diagnose(regime_specs_list, items, head_path=head_path,
                                           out_path=str(work / "diagnose.json"),
                                           threshold=threshold, countdown=countdown,
                                           next_dir=resolved_next)
    stages["diagnose"] = {"verdict": diag_receipt.get("verdict"), "exit_code": diag_code,
                          "receipt": str(work / "diagnose.json")}
    receipt["diagnose_verdict"] = diag_receipt.get("verdict")
    if diag_code == 0:  # EOS_HEALTHY
        stages["fit"] = {"status": "SKIPPED_HEALTHY"}
        stages["validate"] = {"status": "SKIPPED_HEALTHY"}
        stages["export"] = {"status": "SKIPPED_HEALTHY"}
        receipt["recommendation"] = "SKIP-REPAIR"
        return finish(0)
    if diag_code != 3:  # pathology is the proceed signal; anything else fails closed
        return finish(diag_code)

    # per-regime pathology kinds from the diagnose receipt (caps vs premature)
    regime_pathological = {}
    regime_premature_pathological = {}
    for _name, _info in ((diag_receipt.get("gates") or {}).get("regimes") or {}).items():
        _kind = _info.get("pathology_kind")
        regime_pathological[_name] = _kind in ("caps", "both")
        regime_premature_pathological[_name] = _kind in ("premature", "both")
    receipt["regime_pathological"] = regime_pathological
    receipt["regime_premature_pathological"] = regime_premature_pathological

    # fit
    fit_receipt, fit_code = run_fit(regime_specs_list, items, head_path,
                                    str(work / "fit"), fit_tool, l2=str(l2),
                                    head_set=head_set or effective_weights,
                                    threshold=threshold, countdown=countdown,
                                    next_dir=resolved_next, python=python)
    stages["fit"] = {"status": fit_receipt.get("status"), "exit_code": fit_code,
                     "receipt": str(work / "fit" / "fit_receipt.json")}
    if fit_code != 0:
        return finish(fit_code)
    head_refit = str(work / "fit" / "head_refit.pt")

    # validate
    _fit_labelled_langs = [lg for lg, c in ((fit_receipt.get("fit_labelled_by_language") or {}).items())
                           if c and int(c) > 0]
    val_receipt, val_code = run_validate(regime_specs_list, items, head_refit,
                                         head_orig_path=head_path,
                                         out_path=str(work / "validate.json"),
                                         allow_unjudged_regime=allow_unjudged_regime,
                                         threshold=threshold, countdown=countdown,
                                         next_dir=resolved_next,
                                         regime_pathological=regime_pathological,
                                         regime_premature_pathological=regime_premature_pathological,
                                         fit_labelled_languages=_fit_labelled_langs)
    stages["validate"] = {"verdict": val_receipt.get("verdict"), "exit_code": val_code,
                          "receipt": str(work / "validate.json")}
    if val_code != 0:
        return finish(val_code)

    # export (weights validated upfront; effective_weights is the dump-agreed set)
    if effective_weights not in ("raw", "ema"):
        stages["export"] = {"status": "FAILED", "reason": "--weights raw|ema is required for export"}
        return finish(4)
    exp_receipt, exp_code = run_export(source_dir=source_dir, step=step,
                                       checkpoint_file=checkpoint_file,
                                       out_dir=str(work / "export"),
                                       head_path=head_refit, weights=effective_weights,
                                       fit_receipt_path=str(work / "fit" / "fit_receipt.json"),
                                       validate_receipt_path=str(work / "validate.json"),
                                       diagnose_receipt_path=str(work / "diagnose.json"),
                                       next_dir=resolved_next)
    stages["export"] = {"status": exp_receipt.get("status"), "exit_code": exp_code,
                        "dir": str(work / "export")}
    return finish(exp_code if exp_code != 0 else 0)


# ------------------------------------------------------------------------- CLI

def _add_regime_args(p):
    p.add_argument("--dump", action="append", default=[], metavar="DIR",
                   help="eos_dump output dir (repeatable; regime name = dir basename; comma lists split)")
    p.add_argument("--regime", action="append", default=[], metavar="NAME=DIR",
                   help="named dump regime (repeatable)")


def _add_threshold_args(p):
    p.add_argument("--threshold", type=float, default=-1.0)
    p.add_argument("--countdown", type=int, default=1)
    p.add_argument("--eos-next-dir", default=None,
                   help="dir holding eos_replay.py/eos_fit_adapter.py/derive_eos_ckpt.py "
                        "(default: repo experiments/r9/next, else $UPB_EOS_NEXT_DIR)")


def _default_next_file(name):
    return str(_REPO_ROOT / "experiments" / "r9" / "next" / name)


def _cmd_diagnose(a) -> int:
    specs = parse_regime_args(a.dump, a.regime)
    receipt, code = run_diagnose(specs, a.items, head_path=a.head, out_path=a.out,
                                 threshold=a.threshold, countdown=a.countdown,
                                 next_dir=a.eos_next_dir)
    print(json.dumps({"verdict": receipt["verdict"], "recommendation": receipt["recommendation"],
                      "out": a.out,
                      "regimes": {k: {"never_rate": v["never_rate"], "early_rate": v["early_rate"],
                                      "caps_equivalent_rate": v["caps_equivalent_rate"],
                                      "judged": v["judged"]}
                                  for k, v in receipt["gates"]["regimes"].items()}}, sort_keys=True))
    return code


def _cmd_fit(a) -> int:
    specs = parse_regime_args(a.dump, a.regime)
    receipt, code = run_fit(specs, a.items, a.head, a.out_dir, a.fit_tool, l2=a.l2,
                            head_set=a.head_set, threshold=a.threshold,
                            countdown=a.countdown, next_dir=a.eos_next_dir)
    print(json.dumps({"status": receipt.get("status"), "out_dir": a.out_dir,
                      "head_refit": receipt.get("head_refit", {}).get("path"),
                      "valid_for": receipt.get("valid_for")}, sort_keys=True))
    return code


def _cmd_validate(a) -> int:
    specs = parse_regime_args(a.dump, a.regime)
    _names = {n for n, _ in specs}
    for _flag, _vals in (("--regime-pathological", a.regime_pathological),
                         ("--regime-premature-pathological", a.regime_premature_pathological)):
        _unknown = sorted(set(_vals or []) - _names)
        if _unknown:
            print(f"{_flag} names not among the regimes {_unknown} (valid: {sorted(_names)})", file=sys.stderr)
            return 2
    pathological_map = prem_map = None
    if a.regime_pathological or a.regime_premature_pathological:
        pathological_map = {name: name in (a.regime_pathological or []) for name, _ in specs}
        prem_map = {name: name in (a.regime_premature_pathological or []) for name, _ in specs}
    receipt, code = run_validate(specs, a.items, a.head_refit, head_orig_path=a.head_orig,
                                 out_path=a.out,
                                 allow_unjudged_regime=a.allow_unjudged_regime,
                                 threshold=a.threshold, countdown=a.countdown,
                                 next_dir=a.eos_next_dir,
                                 regime_pathological=pathological_map,
                                 regime_premature_pathological=prem_map,
                                 fit_labelled_languages=a.fit_labelled_language or None)
    print(json.dumps({"verdict": receipt["verdict"], "pass": receipt["pass"], "out": a.out,
                      "pooled_unique_judged": receipt["gates"]["pooled"]["n_unique_judged"],
                      "pooled_bias_shift": receipt.get("pooled_bias_shift"),
                      "regimes": {k: {"status": v["status"], "n_unique_judged": v["n_unique_judged"],
                                      "delta_good": v["delta_good"], "reasons": v["reasons"]}
                                  for k, v in receipt["gates"]["regimes"].items()}}, sort_keys=True))
    return code


def _cmd_export(a) -> int:
    receipt, code = run_export(source_dir=a.source_dir, step=a.step,
                               checkpoint_file=a.checkpoint, out_dir=a.out_dir,
                               head_path=a.head_refit, weights=a.weights, cfg=a.cfg,
                               checkpoint_sha256=a.checkpoint_sha256,
                               fit_receipt_path=a.fit_receipt,
                               validate_receipt_path=a.validate_receipt,
                               diagnose_receipt_path=a.diagnose_receipt,
                               next_dir=a.eos_next_dir,
                               override_validate_fail=a.override_validate_fail,
                               allow_inconclusive_candidate=a.allow_inconclusive_candidate,
                               closed_language_scope=a.closed_language_scope or None)
    print(json.dumps({"status": receipt.get("status"), "out_dir": a.out_dir,
                      "derived": receipt.get("lineage", {}).get("repaired", {}).get("checkpoint"),
                      "valid_for": receipt.get("valid_for")}, sort_keys=True))
    return code


def _cmd_pipeline(a) -> int:
    if a.items is not None and not Path(a.items).exists():
        print(f"--items {a.items} does not exist (explicit path; refusing silent label fallback)",
              file=sys.stderr)
        return 2
    fit_tool = a.fit_tool or str(_REPO_ROOT / "tools" / "eos" / "eos_head_refit.py")
    specs = parse_regime_args(a.dump, a.regime)
    receipt, code = run_pipeline(specs, items_path=a.items, label_out_path=a.label_out,
                                 label_script=a.label_script, head_orig_path=a.head,
                                 checkpoint_file=a.checkpoint, source_dir=a.source_dir,
                                 step=a.step, weights=a.weights, out_dir=a.out_dir,
                                 fit_tool=fit_tool, l2=a.l2, head_set=a.head_set,
                                 threshold=a.threshold, countdown=a.countdown,
                                 allow_unjudged_regime=a.allow_unjudged_regime,
                                 next_dir=a.eos_next_dir)
    print(json.dumps({"status": receipt.get("status"), "exit_code": code,
                      "diagnose_verdict": receipt.get("diagnose_verdict"),
                      "stages": {k: (v.get("status") or v.get("verdict")) for k, v in receipt["stages"].items()},
                      "out_dir": a.out_dir}, sort_keys=True))
    return code


def _cmd_label(a) -> int:
    cmd = build_label_command(a.script, a.dump, a.out, method=a.method,
                              max_phone_error=a.max_phone_error)
    if a.dry_run:
        print(json.dumps({"command": cmd}, sort_keys=True))
        return 0
    ensure_absent(a.out, "items output")
    run = subprocess.run(cmd, capture_output=True, text=True)
    sys.stdout.write(run.stdout)
    sys.stderr.write(run.stderr)
    return run.returncode


def _cmd_dump(a) -> int:
    cmd = build_dump_command(a.dump_script, a.evaluator, a.checkpoint,
                             a.panel or a.manifest, a.out, a.cfg, a.seed, a.lang_mode,
                             a.cpe_root, weights=a.weights, model_dir=a.model_dir,
                             pocket_root=a.pocket_root, phoneme_root=a.phoneme_root,
                             unknown_language=a.unknown_language,
                             min_seconds=a.min_seconds, max_seconds=a.max_seconds,
                             eos_countdown=a.eos_countdown, python=a.python)
    if a.dry_run:
        print(json.dumps({"command": cmd}, sort_keys=True))
        return 0
    ensure_absent(a.out, "dump out dir")
    run = subprocess.run(cmd, capture_output=True, text=True)
    sys.stdout.write(run.stdout)
    sys.stderr.write(run.stderr)
    return run.returncode


def _cmd_extract_head(a) -> int:
    info = extract_head_to(a.checkpoint, a.weights, a.out)
    print(json.dumps(info, sort_keys=True))
    return 0


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="eos_repair", formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description="gated post-training EOS (D1) repair: diagnose/fit/validate/export/pipeline "
                    "(see module docstring; Experimental until independent review)")
    sub = p.add_subparsers(dest="mode", required=True)

    pd = sub.add_parser("diagnose", help="replay the original head; EOS_HEALTHY->0/SKIP-REPAIR, EOS_PATHOLOGY->3")
    _add_regime_args(pd)
    pd.add_argument("--items", required=True, help="items.jsonl labelled by eos_label_dump.py")
    pd.add_argument("--head", default=None, help="original head file (head_orig.pt); proves dumped logits when given")
    pd.add_argument("--out", required=True, help="diagnose receipt JSON (must not exist)")
    _add_threshold_args(pd)
    pd.set_defaults(fn=_cmd_diagnose)

    pf = sub.add_parser("fit", help="present+prove+fit the EOS head (D1 fit tool, --neg-rejected)")
    _add_regime_args(pf)
    pf.add_argument("--items", required=True)
    pf.add_argument("--head", required=True, help="original head file for the dumped weight set")
    pf.add_argument("--out-dir", required=True, help="new fit dir (head_refit.pt + fit_receipt.json)")
    pf.add_argument("--fit-tool", default=str(_REPO_ROOT / "tools" / "eos" / "eos_head_refit.py"))
    pf.add_argument("--l2", default=DEFAULT_L2, help="fixed before the run; recorded (D1 value 1e-3)")
    pf.add_argument("--head-set", choices=["raw", "ema"], default=None,
                    help="weight set of --head; default inferred from the dump metas (must agree)")
    _add_threshold_args(pf)
    pf.set_defaults(fn=_cmd_fit)

    pv = sub.add_parser("validate", help="offline replay screen refit vs served per regime; PASS->0 else 4")
    _add_regime_args(pv)
    pv.add_argument("--items", required=True)
    pv.add_argument("--head-refit", required=True)
    pv.add_argument("--head-orig", default=None,
                    help="original head; proof REQUIRED for PASS (missing => verdict INCONCLUSIVE)")
    pv.add_argument("--out", required=True, help="validate receipt JSON (must not exist)")
    pv.add_argument("--regime-pathological", action="append", default=[], metavar="NAME",
                    help="regime name(s) classified pathological from a diagnose receipt "
                         "(repeatable; default derived from served replay rates)")
    pv.add_argument("--regime-premature-pathological", action="append", default=[], metavar="NAME",
                    help="regime name(s) classified premature-pathological (repeatable)")
    pv.add_argument("--fit-labelled-language", action="append", default=[], metavar="LANG",
                    help="language(s) with labelled fit items (held-out guardrail input; repeatable)")
    pv.add_argument("--allow-unjudged-regime", action="store_true",
                    help="explicitly record skipping regimes failing coverage floors "
                         "(default: INCONCLUSIVE)")
    _add_threshold_args(pv)
    pv.set_defaults(fn=_cmd_validate)

    pe = sub.add_parser("export", help="derive a checkpoint with the refitted head (bit-exact proof)")
    pe.add_argument("--checkpoint", default=None, help="source checkpoint file (step from its name, or --step)")
    pe.add_argument("--source-dir", default=None, help="source train dir (with --step)")
    pe.add_argument("--step", type=int, default=None)
    pe.add_argument("--out-dir", required=True, help="new derived checkpoint dir (must not exist)")
    pe.add_argument("--head-refit", required=True)
    pe.add_argument("--weights", required=True, choices=["raw", "ema"])
    pe.add_argument("--cfg", type=float, default=None,
                    help="serving cfg for valid_for (default: fit receipt valid_for.cfg)")
    pe.add_argument("--checkpoint-sha256", default=None, help="expected source sha256 (checked)")
    pe.add_argument("--fit-receipt", default=None, help="REQUIRED (head/cfg/sha binding)")
    pe.add_argument("--validate-receipt", default=None, help="REQUIRED, pass=True (unless override below)")
    pe.add_argument("--diagnose-receipt", default=None,
                    help="if given, verdict must be EOS_PATHOLOGY (pipeline always supplies one)")
    pe.add_argument("--allow-inconclusive-candidate", action="store_true",
                    help="export an INCONCLUSIVE (hard-fail-free, head-proven) validate as "
                         "CANDIDATE_FROM_INCONCLUSIVE_PENDING_CONFIRM")
    pe.add_argument("--closed-language-scope", action="append", default=[], metavar="LANG",
                    help="declare a closed language allowlist (repeatable); required to export "
                         "when the held-out guardrail failed")
    pe.add_argument("--override-validate-fail", action="store_true",
                    help="explicit coordinator override to export despite a non-pass validate "
                         "receipt; stamped into valid_for.validate_override")
    pe.add_argument("--eos-next-dir", default=None)
    pe.set_defaults(fn=_cmd_export)

    pp = sub.add_parser("pipeline", help="diagnose -> label? -> fit -> validate -> export (fail-closed)")
    _add_regime_args(pp)
    pp.add_argument("--items", default=None, help="labelled items; if missing, the label stage runs")
    pp.add_argument("--label-out", default=None, help="labelled items output (default <out-dir>/items.jsonl)")
    pp.add_argument("--label-script", default=None)
    pp.add_argument("--head", default=None, help="original head file; else extracted from --checkpoint")
    pp.add_argument("--checkpoint", default=None)
    pp.add_argument("--source-dir", default=None)
    pp.add_argument("--step", type=int, default=None)
    pp.add_argument("--weights", choices=["raw", "ema"], default=None)
    pp.add_argument("--out-dir", required=True, help="new pipeline work dir (must not exist)")
    pp.add_argument("--fit-tool", default=None)
    pp.add_argument("--l2", default=DEFAULT_L2)
    pp.add_argument("--head-set", choices=["raw", "ema"], default=None)
    pp.add_argument("--allow-unjudged-regime", action="store_true")
    _add_threshold_args(pp)
    pp.set_defaults(fn=_cmd_pipeline)

    pl = sub.add_parser("label", help="subprocess wrapper for eos_label_dump.py")
    pl.add_argument("--dump", action="append", required=True, metavar="DIR",
                    help="dump dir(s), repeatable or comma list")
    pl.add_argument("--out", required=True, help="items.jsonl output (must not exist)")
    pl.add_argument("--script", default=_default_next_file("eos_label_dump.py"))
    pl.add_argument("--method", default="ctc_prefix", choices=["ctc_prefix", "greedy"])
    pl.add_argument("--max-phone-error", type=float, default=0.3)
    pl.add_argument("--dry-run", action="store_true", help="print the command JSON, run nothing")
    pl.set_defaults(fn=_cmd_label)

    pdu = sub.add_parser("dump", help="optional command builder for eos_dump.py (GPU; coordinator normally queues)")
    pdu.add_argument("--evaluator", required=True)
    pdu.add_argument("--checkpoint", required=True)
    pdu.add_argument("--panel", default=None, help="evaluator manifest/panel jsonl")
    pdu.add_argument("--manifest", default=None, help="alias of --panel")
    pdu.add_argument("--out", required=True, help="dump out dir (must not exist)")
    pdu.add_argument("--cfg", required=True, help="single guidance value")
    pdu.add_argument("--seed", required=True, help="single seed")
    pdu.add_argument("--lang-mode", required=True, help="single language mode")
    pdu.add_argument("--cpe-root", required=True)
    pdu.add_argument("--weights", default=None)
    pdu.add_argument("--model-dir", default=None)
    pdu.add_argument("--pocket-root", required=True)
    pdu.add_argument("--phoneme-root", required=True)
    pdu.add_argument("--unknown-language", default="null")
    pdu.add_argument("--min-seconds", type=float, default=0)
    pdu.add_argument("--max-seconds", type=float, default=30)
    pdu.add_argument("--eos-countdown", type=int, default=1)
    pdu.add_argument("--dump-script", default=_default_next_file("eos_dump.py"))
    pdu.add_argument("--python", default=sys.executable)
    pdu.add_argument("--dry-run", action="store_true", help="print the command JSON, run nothing")
    pdu.set_defaults(fn=_cmd_dump)

    px = sub.add_parser("extract-head", help="extract one weight set's EOS head to a head file")
    px.add_argument("--checkpoint", required=True)
    px.add_argument("--weights", required=True, choices=["raw", "ema"])
    px.add_argument("--out", required=True, help="head file (must not exist)")
    px.set_defaults(fn=_cmd_extract_head)
    return p


def main(argv=None) -> int:
    parser = _build_parser()
    a = parser.parse_args(argv)
    try:
        return int(a.fn(a))
    except FileExistsError as e:
        print(f"REFUSED: {e}", file=sys.stderr)
        return 6
    except (ValueError, FileNotFoundError) as e:
        print(f"REFUSED: {e}", file=sys.stderr)
        return 4


if __name__ == "__main__":
    raise SystemExit(main())
