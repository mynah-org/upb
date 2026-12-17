# UPB - Neon High implementation+science review #6 (2026-12-17, read-only)

You are an independent reviewer, NOT an approver. Read actual source/tests. Read-only: no edits/commands/launches/GO. First line: confirm END OF INPUT marker + file count (3 files). Classify MEASURED vs HYPOTHESIS. Verdict per question.

Context: D1 EOS-head refit screen on UPB-native (details in FILE 3 report): B3@500 multi-regime refit eliminates PV caps (0 vs 10 calibrated) with FR PER preserved (+0.0035); PT refit eliminates PV caps (0 vs 12) but breaks unseen-language FR (+0.13 PER, premature stops); DE healthy control refit HARMS (+0.04 PER, early stops). Tool eos_repair.py (FILE 1) formalizes diagnose/fit/validate/export with fail-closed gates. Its validate mode FAILS our B3 fit2 head on per-regime early-rate >0.02 (1/29, 1/26) though pooled replay early=2/83 and free-running FR/PV both passed.

QUESTIONS
Q1 (implementation defects): silent wrong-number risks in eos_repair.py (presentation equivalence, split filtering, gate denominators, bias selection leakage, export bit-exactness proof scope). Does the zc=zu presentation at fit --cfg 1 provably reproduce served-head logits (adapter proof <=2e-3) and what breaks if serving cfg != 2?
Q2 (gate design): per-regime early<=0.02 with judged n~26-29 is statistically harsh (1 early = fail). Propose principled gate: pooled vs per-regime, min judged, CI-based early bound, good-rate improvement margin vs served and vs bias-only. Apply to fit2 numbers: PASS or FAIL under your gate?
Q3 (regime coverage): fit panels must cover every served regime/language/length. What minimal coverage contract should the tool enforce before export (e.g. held-out-language spot check mandatory? length-stratified replay minimums?) given PT->FR blowup and DE-control harm?
Q4 (repeatability): repair after subsequent acquisitions (head refit again on new backbone) - accumulation risks and required re-validation scope. Tool receipt/valid_for adequacy?
Q5 (verdict): SHIP-WITH-FIXES (blocking list) / SHIP as Experimental / DO-NOT-SHIP per file.

END OF INPUT MARKER AT THE VERY END. Confirm in line 1.

===== FILE 1 eos_repair.py: experiments/prosody/eos_repair.py =====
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
diagnose   Offline replay of the ORIGINAL (dumped) head per regime/language.
           EOS_HEALTHY (exit 0, recommendation SKIP-REPAIR) iff in EVERY
           regime the judged never-rate <= 1% and early-rate <= 2%;
           EOS_PATHOLOGY (exit 3) otherwise; EOS_INCONCLUSIVE (exit 4) when
           a regime has no judged items or the head proof fails.  The
           caps-equivalent rate (never+late)/judged is reported per regime
           and language but is not the healthy gate.
fit        Present + prove + fit (see above).  Outputs ``head_refit.pt``
           and ``fit_receipt.json`` in a new ``--out-dir``: items per
           split/language, crossing-text drops, labelled share per language
           (selection-bias report), proof maxima, screen, phase timings.
validate   `eos_replay.screen` of refit vs served per regime, read on the
           replay split with screen judged denominators.  PASS (exit 0)
           requires per regime: judged >= 20, refit good-rate > served
           good-rate, refit early-rate <= 0.02, refit never-rate == 0, and
           refit good-rate > bias-only good-rate when a bias-only shift
           qualified on the fit split.  A regime with < 20 judged fails
           INCONCLUSIVE unless ``--allow-unjudged-regime`` is explicitly
           recorded.  Exit 4 on FAIL/INCONCLUSIVE.
export     Derived checkpoint (one weight set) via the derive logic:
           every non-EOS tensor proved bit-exact against the source
           (optimiser key carried verbatim), source sha256 before/after,
           HEAD ``valid_for {checkpoint_sha256, weights, cfg}`` recorded,
           ``never_a_training_parent``.  Refuses source == out and any
           existing output; the source is never overwritten.  Writes the
           derived dir (checkpoint + config + index + derivation.json +
           receipt.json with parent->repaired lineage, gate results,
           hashes, phase costs, tool sha256).
pipeline   diagnose -> (skip if healthy) -> label (if items missing) ->
           fit -> validate -> export, fail-closed at the first failed gate.
label      Command builder + subprocess for `eos_label_dump.py`.
dump       Optional command builder + subprocess for `eos_dump.py`
           (single-valued --cfg/--seed/--lang-mode, --eos-threshold
           1000000000, --cpe-root required).  The coordinator normally
           queues dump entries itself; `--dry-run` only prints the command.
extract-head  Extract one weight set's EOS head to a head file (fit format).

Exit codes: 0 ok/PASS/HEALTHY, 2 usage, 3 EOS_PATHOLOGY (diagnose only),
4 gate/integrity failure, 6 output already exists.  All outputs refuse to
overwrite and are written atomically (tmp + fsync + replace); receipts
carry streamed sha256 of inputs/outputs and this tool.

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
  as caps-equivalent).  Validate likewise gates never == 0 exactly.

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
import os
import statistics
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
DEFAULT_SHIFTS = [-3.0, -2.5, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0]
VALID_SPLITS = ("fit", "replay", "confirm")

# diagnose healthy gates
DIAG_MAX_NEVER_RATE = 0.01
DIAG_MAX_EARLY_RATE = 0.02
# validate gates (per regime, replay split)
VAL_MIN_JUDGED = 20
VAL_MAX_EARLY_RATE = 0.02

_HEAD_KEYS = {
    "raw": ("model", "flow_lm.out_eos.weight", "flow_lm.out_eos.bias"),
    "ema": ("ema", "model.flow_lm.out_eos.weight", "model.flow_lm.out_eos.bias"),
}

_REPO_ROOT = Path(__file__).resolve().parents[2]
_MODULE_CACHE: dict = {}

__all__ = [
    "SCHEMA_DIAGNOSE", "SCHEMA_FIT", "SCHEMA_VALIDATE", "SCHEMA_EXPORT",
    "SCHEMA_PIPELINE", "PROVE_TOLERANCE", "DEFAULT_L2", "FIT_CFG",
    "DEFAULT_SHIFTS", "VALID_SPLITS",
    "sha256_streamed", "write_json_atomic", "ensure_absent", "load_jsonl",
    "parse_regime_args", "text_key_for", "crossing_filter", "filter_items_crossing",
    "filter_pairs_crossing", "labelled_share_by_language", "counts_by_split_language",
    "presented_arrays", "cfg_features", "prove_max_abs",
    "evaluate_diagnose", "evaluate_validate", "empty_table_row",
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
    -> (kept_items, report).  Pure."""
    fn = item_id_fn or _mirror_item_id
    by_id = {}
    for r in index_rows:
        try:
            by_id[fn(r)] = r
        except Exception:
            continue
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

def _caps_equivalent_rate(row: dict):
    judged = row.get("judged") or 0
    if not judged:
        return None
    return round(((row.get("never") or 0) + (row.get("late") or 0)) / judged, 4)


def evaluate_diagnose(per_regime_tables: dict) -> dict:
    """Pure healthy/pathology gate over per-regime replay tables
    {regime: {"all": row, "by_language": {...}}} (eos_replay.table rows).
    HEALTHY iff every regime has judged > 0, never_rate <= 1% and
    early_rate <= 2% (regime level; per-language rows are reported, not
    gated).  A regime with no judged items makes the verdict
    EOS_INCONCLUSIVE, never healthy."""
    regimes: dict = {}
    any_unjudged = False
    all_healthy = True
    for name, tab in (per_regime_tables or {}).items():
        row = tab.get("all") or {}
        judged = row.get("judged") or 0
        never_r, early_r = row.get("never_rate"), row.get("early_rate")
        reasons = []
        if not judged:
            reasons.append("no_judged_items")
            any_unjudged = True
            healthy = False
        else:
            if never_r is None or never_r > DIAG_MAX_NEVER_RATE:
                reasons.append(f"never_rate {never_r} > {DIAG_MAX_NEVER_RATE}")
            if early_r is None or early_r > DIAG_MAX_EARLY_RATE:
                reasons.append(f"early_rate {early_r} > {DIAG_MAX_EARLY_RATE}")
            healthy = not reasons
        all_healthy = all_healthy and healthy
        regimes[name] = {
            "judged": judged,
            "never_rate": never_r,
            "early_rate": early_r,
            "late_rate": row.get("late_rate"),
            "good_rate": row.get("good_rate"),
            "caps_equivalent_rate": _caps_equivalent_rate(row),
            "healthy": bool(healthy),
            "reasons": reasons,
        }
    if not regimes or any_unjudged:
        verdict, rec = "EOS_INCONCLUSIVE", "NO_DECISION"
    elif all_healthy:
        verdict, rec = "EOS_HEALTHY", "SKIP-REPAIR"
    else:
        verdict, rec = "EOS_PATHOLOGY", "PROCEED-TO-REPAIR"
    return {
        "verdict": verdict,
        "recommendation": rec,
        "healthy": verdict == "EOS_HEALTHY",
        "gates": {"max_never_rate": DIAG_MAX_NEVER_RATE, "max_early_rate": DIAG_MAX_EARLY_RATE,
                  "scope": "per regime (judged denominators); per-language rows reported, not gated"},
        "regimes": regimes,
    }


def evaluate_validate(per_regime_screens: dict, allow_unjudged_regime: bool = False) -> dict:
    """Pure validate gates over {regime: eos_replay.screen dict} outputs,
    read on the REPLAY split.  Per regime: judged >= 20 (else INCONCLUSIVE
    fail, unless explicitly allowed/skipped), refit good-rate > served
    good-rate, refit early-rate <= 0.02, refit never == 0, and refit
    good-rate > bias-only good-rate when a bias-only candidate exists."""
    regimes: dict = {}
    overall_pass = True
    any_decided = False
    for name, screen in (per_regime_screens or {}).items():
        cands = (screen or {}).get("candidates") or {}
        refit = (((cands.get("refit") or {}).get("replay") or {}).get("all")) or {}
        served = (((cands.get("served") or {}).get("replay") or {}).get("all")) or {}
        bias = (((cands.get("bias_only") or {}).get("replay") or {}).get("all")) if "bias_only" in cands else None
        chosen = ((screen or {}).get("bias_selection") or {}).get("chosen")
        judged = refit.get("judged") or 0
        checks: dict = {}
        reasons = []
        if judged < VAL_MIN_JUDGED:
            if allow_unjudged_regime:
                status = "SKIPPED_ALLOW_UNJUDGED"
            else:
                status = "INCONCLUSIVE"
                reasons.append(f"judged {judged} < {VAL_MIN_JUDGED}")
        else:
            status = "FAIL"
            any_decided = True
            rg, sg = refit.get("good_rate"), served.get("good_rate")
            checks["good_rate_improves"] = bool(rg is not None and sg is not None and rg > sg)
            if not checks["good_rate_improves"]:
                reasons.append(f"refit good_rate {rg} not > served good_rate {sg}")
            er = refit.get("early_rate")
            checks["early_rate_le_0.02"] = bool(er is not None and er <= VAL_MAX_EARLY_RATE)
            if not checks["early_rate_le_0.02"]:
                reasons.append(f"refit early_rate {er} > {VAL_MAX_EARLY_RATE}")
            checks["never_zero"] = bool((refit.get("never") or 0) == 0 and refit.get("never_rate") == 0)
            if not checks["never_zero"]:
                reasons.append(f"refit never {refit.get('never')} (never_rate {refit.get('never_rate')}) != 0")
            if bias is not None:
                bg, rg2 = bias.get("good_rate"), refit.get("good_rate")
                checks["beats_bias_only"] = bool(rg2 is not None and bg is not None and rg2 > bg)
                if not checks["beats_bias_only"]:
                    reasons.append(f"refit good_rate {rg2} not > bias_only good_rate {bg}")
            else:
                checks["beats_bias_only"] = None  # no qualifying shift on the fit split: not applicable
            if not reasons:
                status = "PASS"
        if status != "PASS" and status != "SKIPPED_ALLOW_UNJUDGED":
            overall_pass = False
        regimes[name] = {
            "status": status,
            "judged": judged,
            "refit": refit,
            "served": served,
            "bias_only": bias,
            "bias_chosen_shift": chosen,
            "bias_gate": ("NOT_APPLICABLE_NO_QUALIFYING_SHIFT" if bias is None and judged >= VAL_MIN_JUDGED
                          else ("SKIPPED" if bias is None else "APPLIED")),
            "checks": checks,
            "reasons": reasons,
        }
    if not regimes or not any_decided:
        # an all-skipped or empty validate carries no evidence: never PASS
        if regimes and all(r["status"] == "SKIPPED_ALLOW_UNJUDGED" for r in regimes.values()):
            verdict = "INCONCLUSIVE"
        elif not regimes:
            verdict = "INCONCLUSIVE"
        else:
            verdict = "FAIL" if any(r["status"] == "FAIL" for r in regimes.values()) else "INCONCLUSIVE"
        overall_pass = False
    else:
        verdict = "PASS" if overall_pass else "FAIL"
    recommendation = None
    for r in regimes.values():
        if r.get("checks", {}).get("beats_bias_only") is False:
            recommendation = "BIAS_ONLY_AT_LEAST_AS_GOOD_AS_REFIT"
            break
    return {
        "verdict": verdict,
        "pass": verdict == "PASS",
        "allow_unjudged_regime": bool(allow_unjudged_regime),
        "gates": {"min_judged_per_regime": VAL_MIN_JUDGED, "max_early_rate": VAL_MAX_EARLY_RATE,
                  "never_must_be_zero": True, "good_rate_must_exceed_served": True,
                  "good_rate_must_exceed_bias_only_when_present": True,
                  "split": "replay", "denominators": "eos_replay.screen judged"},
        "regimes": regimes,
        "recommendation": recommendation,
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


def _prepare(regime_specs_list, items_path, next_dir):
    """Load regimes + items, apply crossing/invalid-split filtering once over
    the merged index universe, and join per regime (subset-tolerant:
    trajectories without a kept item are counted, never invented)."""
    adapter = _adapter_ns(next_dir)
    items = load_jsonl(items_path)
    dumps = [load_dump_dir(d, name) for name, d in regime_specs_list]
    index_all = [r for d in dumps for r in d["rows"]]
    kept_items, filter_report = filter_items_crossing(index_all, items, adapter.item_id)
    by_id = {it.get("id"): it for it in kept_items}
    regimes = []
    for d in dumps:
        pairs, missing = [], 0
        for row in d["rows"]:
            it = by_id.get(adapter.item_id(row))
            if it is None:
                missing += 1
            else:
                pairs.append((row, it))
        regimes.append({**d, "pairs": pairs, "n_missing_label": missing})
    return {"adapter": adapter, "items": items, "kept_items": kept_items,
            "filter_report": filter_report, "regimes": regimes, "index_all": index_all}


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
        ws = weights or "raw"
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
    os.replace(tmp, out_path)
    return {"checkpoint": str(checkpoint), "checkpoint_sha256": sha256_streamed(checkpoint),
            "weights": weights, "head": str(out_path), "head_sha256": sha256_streamed(out_path),
            "dim": int(state[kw].numel())}


# ------------------------------------------------------------------- diagnose

def run_diagnose(regime_specs_list, items_path, head_path=None, out_path=None,
                 threshold: float = -1.0, countdown: int = 1, next_dir=None):
    """-> (receipt, exit_code).  Exit is written into the receipt; when
    out_path is given the receipt is written atomically (refuse overwrite)."""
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
    for rc in ctx["regimes"]:
        screen_items = []
        worst, failures = (None, [])
        for row, it in rc["pairs"]:
            z, logit = load_trajectory(row)
            if head_w is not None:
                c = prove_max_abs(head_w, head_b, z, logit)
                if c is None or c > PROVE_TOLERANCE:
                    failures.append(f"{it.get('id')}: head does not reproduce dumped logits (max diff {c})")
                else:
                    worst = c if worst is None else max(worst, c)
            screen_items.append(_screen_item(it, row, logit, rc["regime"]))
        if failures:
            integrity_failures += [f"{rc['regime']}:{f}" for f in failures]
        if screen_items:
            rule = lambda it: replay.replay(it, threshold, countdown)  # noqa: E731
            all_row = replay.table(screen_items, rule).get("all") or empty_table_row()
            tab = replay.table(screen_items, rule, key=lambda it: str(it.get("language")))
        else:
            tab, all_row = {}, empty_table_row()
        per_regime_tables[rc["regime"]] = {"all": all_row, "by_language": tab}
        regime_receipts[rc["regime"]] = {
            "dump_dir": rc["dir"], "index_sha256": rc["index_sha256"],
            "meta_sha256": rc["meta_sha256"],
            "n_rows": len(rc["rows"]), "n_joined": len(rc["pairs"]),
            "n_missing_label": rc["n_missing_label"],
            "prove_status": ("not_proven_no_head" if head_w is None
                             else "FAILED" if failures else "PROVEN"),
            "prove_max_abs_diff": worst,
            "prove_failures_first": failures[:5],
            "table": {"all": all_row, "by_language": tab},
            "labelled_share_by_language": labelled_share_by_language([it for _, it in rc["pairs"]]),
        }
    gates = evaluate_diagnose(per_regime_tables)
    if integrity_failures:
        verdict, recommendation, code = "INTEGRITY_FAILED", "DO_NOT_PROCEED", 4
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
        "adapter_source": ctx["adapter"].source,
        "regimes": regime_receipts,
        "gates": gates,
        "verdict": verdict, "recommendation": recommendation,
        "integrity_failures_first": integrity_failures[:10],
        "phase_costs_s": {"diagnose_s": _timing(t0)},
    })
    if out_path:
        receipt["receipt_sha256_of_body"] = None  # placeholder removed below
        del receipt["receipt_sha256_of_body"]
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
        try:
            rid = adapter.item_id(r)
        except Exception:
            rid = None
        if rid not in dropped_ids:
            index_kept.append(r)
    filter_report = {**filter_report, "n_index_rows_dropped_with_items": len(index_all) - len(index_kept),
                     "n_index_rows_after_filter": len(index_kept)}
    pairs, problems = adapter.join(index_kept, kept_items, verify_split=True)
    if problems:
        raise ValueError("REFUSED join: " + "; ".join(problems[:6]))

    t_prove = time.monotonic()
    w0, b0, head_info = load_head_arrays(head_orig_path)
    worst, failures = _prove_pairs(pairs, w0, b0)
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
    with open(lab_p, "w", encoding="utf-8") as f:
        json.dump({"items": labels}, f, ensure_ascii=False, sort_keys=True)
        f.flush()
        os.fsync(f.fileno())
    (out_dir / "d1" / "stems.json").write_text(
        json.dumps(stems, ensure_ascii=False, indent=1, sort_keys=True), encoding="utf-8")
    present_s = _timing(t_present)

    receipt = _base_receipt(SCHEMA_FIT)
    receipt.update({
        "status": "FAILED",
        "items": str(items_path), "items_sha256": sha256_streamed(items_path),
        "items_filter": filter_report,
        "items_per_split_language_all": counts_by_split_language(items),
        "items_per_split_language_kept": counts_by_split_language(kept_items),
        "labelled_share_by_language_all": labelled_share_by_language(items),
        "labelled_share_by_language_kept": labelled_share_by_language(kept_items),
        "adapter_source": adapter.source,
        "head_original": head_info,
        "valid_for": vf,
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
    (out_dir / "fit_tool.log").write_text(run.stdout + "\n--- stderr ---\n" + run.stderr,
                                         encoding="utf-8")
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

def run_validate(regime_specs_list, items_path, head_refit_path, head_orig_path=None,
                 out_path=None, allow_unjudged_regime: bool = False,
                 threshold: float = -1.0, countdown: int = 1, next_dir=None):
    """-> (receipt, exit_code) 0 PASS / 4 FAIL-or-INCONCLUSIVE."""
    t0 = time.monotonic()
    if out_path:
        ensure_absent(out_path, "validate receipt")
    resolved_next = find_next_dir(next_dir)
    replay = _replay_mod(resolved_next)
    ctx = _prepare(regime_specs_list, items_path, resolved_next)
    adapter = ctx["adapter"]

    w1, b1, refit_info = load_head_arrays(head_refit_path)
    receipt_head_orig = None
    integrity_failures: list = []
    if head_orig_path:
        w0, b0, receipt_head_orig = load_head_arrays(head_orig_path)
        for rc in ctx["regimes"]:
            _, failures = _prove_pairs(rc["pairs"], w0, b0)
            integrity_failures += [f"{rc['regime']}:{f}" for f in failures[:3]]

    per_regime_screens: dict = {}
    regime_receipts: dict = {}
    for rc in ctx["regimes"]:
        screen_items, per_new = [], {}
        for row, it in rc["pairs"]:
            if it["split"] == "confirm":
                continue  # reserved for free-running confirmation; validate reads fit/replay
            z, logit = load_trajectory(row)
            screen_items.append(_screen_item(it, row, logit, rc["regime"]))
            per_new[it["id"]] = adapter.apply_head(np.asarray(z, dtype=np.float64), w1, b1)
        if screen_items:
            screen = replay.screen(screen_items, float(threshold), int(countdown),
                                   list(DEFAULT_SHIFTS), heads={"refit": per_new})
        else:
            screen = {"schema": "upb-eos-replay-screen/1", "threshold": threshold,
                      "countdown": countdown,
                      "bias_selection": {"chosen": None, "grid": []},
                      "rejection_audit": {"fit": {}, "replay": {}},
                      "candidates": {"served": {"fit": {"all": empty_table_row()},
                                                 "replay": {"all": empty_table_row()}},
                                     "refit": {"fit": {"all": empty_table_row()},
                                               "replay": {"all": empty_table_row()}}}}
        per_regime_screens[rc["regime"]] = screen
        regime_receipts[rc["regime"]] = {
            "dump_dir": rc["dir"], "index_sha256": rc["index_sha256"],
            "meta_sha256": rc["meta_sha256"],
            "n_rows": len(rc["rows"]), "n_joined": len(rc["pairs"]),
            "n_missing_label": rc["n_missing_label"],
            "n_screen_items": len(screen_items),
            "screen": screen,
        }
    gates = evaluate_validate(per_regime_screens, allow_unjudged_regime=allow_unjudged_regime)
    if integrity_failures:
        verdict, code = "INTEGRITY_FAILED", 4
    else:
        verdict, code = gates["verdict"], (0 if gates["pass"] else 4)
    receipt = _base_receipt(SCHEMA_VALIDATE)
    receipt.update({
        "status": verdict,
        "pass": bool(gates["pass"] and not integrity_failures),
        "items": str(items_path), "items_sha256": sha256_streamed(items_path),
        "items_filter": ctx["filter_report"],
        "head_refit": {**refit_info, "sha256": sha256_streamed(head_refit_path)},
        "head_original": receipt_head_orig,
        "prove_status": ("not_proven_no_head" if not head_orig_path
                         else "FAILED" if integrity_failures else "PROVEN"),
        "integrity_failures_first": integrity_failures[:10],
        "threshold": threshold, "countdown": countdown,
        "adapter_source": adapter.source,
        "regimes": regime_receipts,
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
               next_dir=None, checkpoint_file=None):
    """Derived checkpoint via derive_eos_ckpt logic (imported).  -> (receipt, code).
    Writes <out_dir>/receipt.json always once the out dir is created."""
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

    source_sha = sha256_streamed(ckpt_path)
    if checkpoint_sha256 and checkpoint_sha256 != source_sha:
        raise ValueError(f"checkpoint sha256 mismatch: expected {checkpoint_sha256}, source is {source_sha}")
    fit_receipt = _load_json_or_none(fit_receipt_path) if fit_receipt_path else None
    vf_fit = (fit_receipt or {}).get("valid_for") or {}
    cfg_value = cfg if cfg is not None else vf_fit.get("cfg")
    if cfg_value is None:
        raise ValueError("export requires the serving cfg (--cfg or a fit receipt with valid_for.cfg)")
    if vf_fit.get("checkpoint_sha256") and vf_fit["checkpoint_sha256"] != source_sha:
        raise ValueError("fit receipt valid_for.checkpoint_sha256 does not match the source checkpoint")
    if vf_fit.get("weights") and vf_fit["weights"] != weights:
        raise ValueError(f"fit receipt valid_for.weights {vf_fit['weights']!r} != --weights {weights!r}")
    valid_for = {"checkpoint_sha256": source_sha, "weights": weights, "cfg": cfg_value,
                 "never_a_training_parent": True}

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
    a = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    b = torch.load(unverified, map_location="cpu", weights_only=False)
    group, kw, kb = keys_map[weights]
    diff = derive.tree_diff(a, b, {(group, kw), (group, kb)})
    replaced_ok = torch.equal(b[group][kw], ck[group][kw]) and torch.equal(b[group][kb], ck[group][kb]) \
        and b[group][kw].dtype == a[group][kw].dtype
    after = sha256_streamed(ckpt_path)
    ok = not diff and replaced_ok and after == source_sha
    final_path = derive.publish(unverified, str(out_ckpt), ok)
    derived_sha = sha256_streamed(final_path)

    derivation = {"schema": SCHEMA_DERIVATION,
                  "source": str(ckpt_path), "source_sha256": source_sha,
                  "source_sha256_after": after,
                  "derived": final_path, "derived_sha256": derived_sha,
                  "head": str(head_path), "head_sha256": sha256_streamed(head_path),
                  "head_valid_for_weights": weights, "head_valid_for": valid_for,
                  "replaced": rep, "differences_outside_the_head": diff[:50],
                  "n_differences": len(diff), "head_written_as_given": bool(replaced_ok),
                  "top_level_keys": sorted(str(k) for k in a),
                  "status": "COMPLETE" if ok else "FAILED"}
    with open(out_dir / "derivation.json", "w", encoding="utf-8") as f:
        json.dump(derivation, f, ensure_ascii=False, indent=1, sort_keys=True)
        f.flush()
        os.fsync(f.fileno())

    receipt = _base_receipt(SCHEMA_EXPORT)
    receipt.update({
        "status": derivation["status"],
        "lineage": {
            "parent": {"checkpoint": str(ckpt_path), "sha256": source_sha, "step": int(step),
                       "weights": weights},
            "repaired": {"dir": str(out_dir), "checkpoint": final_path, "sha256": derived_sha,
                         "step": int(step), "weights": weights},
            "head": {"path": str(head_path), "sha256": sha256_streamed(head_path),
                     "valid_for": valid_for},
        },
        "valid_for": valid_for,
        "derivation": derivation,
        "gates": {"diagnose": _gate_summary(diagnose_receipt_path),
                  "validate": _gate_summary(validate_receipt_path),
                  "fit": _gate_summary(fit_receipt_path)},
        "optimizer": "carried verbatim from the source checkpoint (proved by the whole-checkpoint "
                     "tree diff); stale for the replaced EOS head -- never a training parent",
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
    with open(out_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(cfg_train, f, ensure_ascii=False, indent=1, sort_keys=True)
        f.flush()
        os.fsync(f.fileno())
    receipt["config_origin"] = config_origin

    index_src = src_dir / f"checkpoint_{int(step):06d}.json"
    if index_src.exists():
        index = json.loads(index_src.read_text(encoding="utf-8"))
        index.update({"full": final_path, "full_sha256": derived_sha,
                      "derived_from": {"path": str(ckpt_path), "sha256": source_sha,
                                       "mode": "eos_head", "head_valid_for_weights": weights,
                                       "head_valid_for": valid_for}})
        with open(out_dir / index_src.name, "w", encoding="utf-8") as f:
            json.dump(index, f, ensure_ascii=False, indent=1, sort_keys=True)
            f.flush()
            os.fsync(f.fileno())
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
    """diagnose -> (skip if healthy) -> label (if items missing) -> fit ->
    validate -> export, fail-closed.  Labelled first when items are missing
    (diagnose needs them).  -> (receipt, exit_code)."""
    t0 = time.monotonic()
    work = Path(out_dir)
    ensure_absent(work, "pipeline work dir")
    resolved_next = find_next_dir(next_dir)
    work.mkdir(parents=True)
    receipt = _base_receipt(SCHEMA_PIPELINE)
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
        if weights not in ("raw", "ema"):
            stages["head"] = {"status": "FAILED", "reason": "--weights raw|ema is required to extract the head / export"}
            return finish(4)
        try:
            info = extract_head_to(ckpt, weights, work / "head_orig.pt")
            head_path = str(work / "head_orig.pt")
            stages["head"] = {"status": "COMPLETE", **info}
        except Exception as e:  # noqa: BLE001
            stages["head"] = {"status": "FAILED", "reason": str(e)}
            return finish(4)

    # label (only when items are missing)
    items = items_path
    if not items or not Path(items).exists():
        lab_out = label_out_path or str(work / "items.jsonl")
        script = label_script or str(_REPO_ROOT / "experiments" / "r9" / "next" / "eos_label_dump.py")
        dump_dirs = [d for _, d in regime_specs_list]
        cmd = build_label_command(script, dump_dirs, lab_out, python=python)
        t_lab = time.monotonic()
        run = subprocess.run(cmd, capture_output=True, text=True)
        (work / "label.log").write_text(run.stdout + "\n--- stderr ---\n" + run.stderr,
                                        encoding="utf-8")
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

    # fit
    fit_receipt, fit_code = run_fit(regime_specs_list, items, head_path,
                                    str(work / "fit"), fit_tool, l2=str(l2),
                                    head_set=head_set or weights,
                                    threshold=threshold, countdown=countdown,
                                    next_dir=resolved_next, python=python)
    stages["fit"] = {"status": fit_receipt.get("status"), "exit_code": fit_code,
                     "receipt": str(work / "fit" / "fit_receipt.json")}
    if fit_code != 0:
        return finish(fit_code)
    head_refit = str(work / "fit" / "head_refit.pt")

    # validate
    val_receipt, val_code = run_validate(regime_specs_list, items, head_refit,
                                         head_orig_path=head_path,
                                         out_path=str(work / "validate.json"),
                                         allow_unjudged_regime=allow_unjudged_regime,
                                         threshold=threshold, countdown=countdown,
                                         next_dir=resolved_next)
    stages["validate"] = {"verdict": val_receipt.get("verdict"), "exit_code": val_code,
                          "receipt": str(work / "validate.json")}
    if val_code != 0:
        return finish(val_code)

    # export
    if weights not in ("raw", "ema"):
        stages["export"] = {"status": "FAILED", "reason": "--weights raw|ema is required for export"}
        return finish(4)
    exp_receipt, exp_code = run_export(source_dir=source_dir, step=step,
                                       checkpoint_file=checkpoint_file,
                                       out_dir=str(work / "export"),
                                       head_path=head_refit, weights=weights,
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
    receipt, code = run_validate(specs, a.items, a.head_refit, head_orig_path=a.head_orig,
                                 out_path=a.out,
                                 allow_unjudged_regime=a.allow_unjudged_regime,
                                 threshold=a.threshold, countdown=a.countdown,
                                 next_dir=a.eos_next_dir)
    print(json.dumps({"verdict": receipt["verdict"], "pass": receipt["pass"], "out": a.out,
                      "regimes": {k: {"status": v["status"], "judged": v["judged"],
                                      "reasons": v["reasons"]}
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
                               next_dir=a.eos_next_dir)
    print(json.dumps({"status": receipt.get("status"), "out_dir": a.out_dir,
                      "derived": receipt.get("lineage", {}).get("repaired", {}).get("checkpoint"),
                      "valid_for": receipt.get("valid_for")}, sort_keys=True))
    return code


def _cmd_pipeline(a) -> int:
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
    pv.add_argument("--head-orig", default=None, help="original head; proves dumped logits when given")
    pv.add_argument("--out", required=True, help="validate receipt JSON (must not exist)")
    pv.add_argument("--allow-unjudged-regime", action="store_true",
                    help="explicitly record skipping regimes with <20 judged (default: INCONCLUSIVE fail)")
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
    pe.add_argument("--fit-receipt", default=None)
    pe.add_argument("--validate-receipt", default=None)
    pe.add_argument("--diagnose-receipt", default=None)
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

===== FILE 2 tool report: reviews/20261217_eosrepair_tool/REPORT.md =====
# `eos_repair.py` — gated D1 EOS repair tool: build + smoke report

**Date:** 2026-12-17 · **Status:** Experimental (pure core tested, worker CPU
smokes run; **not** independently/Neon reviewed — promotion of any result
from this tool waits for that review per `docs/REVIEW_POLICY.md`).
**Ownership honoured:** only `experiments/prosody/eos_repair.py` (new),
`tests/test_eos_repair.py` (new), one appended section (§30) in
`docs/RESEARCH_TOOLS.md`, and this report. No GPU entries queued, no worker
trees modified (one staging copy on dgx, below).

## 1. What was built

`experiments/prosody/eos_repair.py` — the official post-training EOS repair
tool implementing the D1 mechanism (refit ONLY the linear EOS head on the
checkpoint's own free-running states) as a gated pipeline:
`diagnose → (skip if healthy) → label → fit → validate → export`.

| mode | contract (detail in the module docstring + RESEARCH_TOOLS §30) |
|---|---|
| `diagnose` | Offline replay of the original head per regime/language (`eos_replay.table`/`replay`); `EOS_HEALTHY` exit 0 / SKIP-REPAIR iff every regime judged never-rate ≤ 1% and early ≤ 2%; `EOS_PATHOLOGY` exit 3 otherwise; no-judged/head-proof failure exit 4 |
| `fit` | Present+prove+fit via the unchanged `tools/eos/eos_head_refit.py` subprocess (`--branch cfg --cfg 1 --l2 1e-3 --neg-rejected`); speaker-disjoint splits (`eos_fit_adapter.split_of`/`join`) plus text-disjoint drops; outputs `head_refit.pt` + `fit_receipt.json` |
| `validate` | `eos_replay.screen` refit vs served per regime on the replay split: judged ≥ 20, good-rate >, early ≤ 0.02, never == 0, beats bias-only when present; exit 0 PASS / 4 FAIL |
| `export` | Derived checkpoint via imported `derive_eos_ckpt` logic (one weight set, whole-checkpoint bit-exact proof incl. optimiser, `valid_for {checkpoint_sha256, weights, cfg}`); standalone dir + `receipt.json` lineage |
| `pipeline` | All of the above, label stage when items missing, head extracted from `--checkpoint` when `--head` absent; fail-closed, healthy ⇒ skip exit 0 |
| `label` / `dump` / `extract-head` | Command builders + subprocess wrappers (dump is optional; coordinator queues GPU dumps) |

Cross-cutting: refuse-overwrite everywhere (exit 6), atomic writes
(tmp+fsync+replace), streamed sha256 receipts, phase timings. Pure core
(filtering, gates, presented-array builder, command builders, receipt
assembly) imports numpy+stdlib only; torch is lazy inside head-load /
extract / export / fit-proof IO. Fit maths is **not** reimplemented — the
historical fit tool, `eos_replay`, `eos_fit_adapter` helpers and
`derive_eos_ckpt` are reused by import/subprocess (located via
`--eos-next-dir` / `$UPB_EOS_NEXT_DIR` / repo `experiments/r9/next`; small
pure mirrors of the adapter helpers are the fallback for a staged
single-file copy, pinned by tests against the real module).

## 2. Design decisions and deviations from `eos_fit_adapter.py`

1. **Presentation fix (required, 2026-12-17 staging discovery).** Repo
   `eos_fit_adapter.py` still writes presented npz with only `zc`, which
   the fit tool rejects (`_load` reads `zc`,`zu`,`cfg`). The dgx staging
   copy (`~/upb-runtime/staging-night3/eos/eos_fit_adapter.py`) patched it
   to `zc=zu=z, cfg=2.0` + `--neg-rejected` (sha256 `9ce9589f…` vs repo
   `54b8775a…`). This tool always presents `zc` AND `zu` AND `cfg`
   (`zu=zc=z`, `cfg` = serving cfg stored for provenance) and **proves it
   explicitly** twice: original head vs dumped logits for every joined
   pair, and original head on presented `zc` vs dumped logits for every
   presented item (both ≤ 2e-3, recorded). At fit `--cfg 1`,
   `features = zu + 1·(zc−zu) = zc` for any `zu`, so `zu=zc` is inert —
   tested directly (`cfg_features` identity, incl. with a random `zu`).
2. **`--neg-rejected` always passed.** Repo adapter does not pass it; the
   staged copy does. Labels are never converted to positives here. Honest
   limit, recorded in docs: the fit tool's `negative_bound` only fires for
   `why="ends_disagree"` + CER<0.5 labels, which the current labeller
   (`eos_label_dump.py`) does not emit — fit2/smoke both got
   `n_neg_only_items=0`. The flag is wired and recorded, not claimed
   effective.
3. **Text-disjoint filtering drops dump rows with items (bug found by smoke,
   then fixed).** First fit smoke on dgx refused: dropping crossing-text
   *items* left their trajectories in the index, failing the adapter's
   strict join ("dumped trajectories have no labelled item"). Fix: the
   dropped ids' index rows are dropped too (`n_index_rows_dropped_with_items`
   in the fit receipt) — the tool now does itself what the coordinator did
   manually with `*_filt` dump dirs / `items3.jsonl` exclusions. Regression
   test `test_fit_cli_drops_crossing_text_rows_and_items` pins it.
4. **Per-regime subset joins for diagnose/validate** (adapter `join` is
   strict-equality over one merged index). Diagnose/validate join each
   regime's rows to the kept items and count missing labels; fit keeps the
   adapter's strict join over the merged, row-filtered index (fail-closed
   on universe mismatches — demonstrated by the first smoke refusal:
   items_merged vs only s11r+fr dumps → exit 4, nothing written).
5. **Diagnose gate uses the never-rate** (≤1%), with late+never reported as
   caps-equivalent but not gated — per the task spec's "caps-proxy
   (never)". A late-but-always-stopping checkpoint reads HEALTHY; this is
   documented as a limit, not hidden. No-judged regimes give
   `EOS_INCONCLUSIVE` exit 4 (repo fail-closed convention), not pathology.
6. **Validate bias-only gate is vacuous when no shift qualifies.** If
   `eos_replay.screen`'s fit-split selection chooses no shift (e.g. fit2:
   `chosen=None`), there is no bias-only candidate to beat; the gate is
   recorded `NOT_APPLICABLE_NO_QUALIFYING_SHIFT` instead of failing the
   refit for the baseline's refusal. When a candidate exists, refit must
   beat its replay good-rate (else `BIAS_ONLY_AT_LEAST_AS_GOOD_AS_REFIT`
   is recorded). All-skipped regimes (allow-unjudged) never PASS.
7. **Export replicates `derive_eos_ckpt`'s publish/config/index steps with
   its imported `replace_head`/`tree_diff`** rather than shelling to its
   CLI, because export must additionally record `valid_for {sha,weights,cfg}`
   (checked against source sha and fit receipt), embed gate summaries, and
   write our `receipt.json`. The derivation proof itself is the imported
   code path, unchanged.

## 3. Tests (dev machine)

`python3 -m pytest -q tests/test_eos_repair.py` → **28 passed** (12.5 s):
import-without-torch; CLI help for all 8 subcommands; adapter
import/mirror agreement (split_of/item_id/d1_label/valid_for/join);
crossing-text + invalid-split filtering (both occurrences dropped,
dump-index IPA precedence, null/'' texts kept); labelled-share/counts;
presented-npz cfg-1 identity for arbitrary `zu` + proof math (incl.
non-finite ⇒ None); diagnose gates (healthy/pathology per regime,
inconclusive on unjudged, per-language rows reported-not-gated);
validate gates (pass, bias-beats-refit, good/early/never failures,
unjudged + allow-unjudged semantics); command builders (label/fit/dump,
single-valued cfg/seed/lang-mode, threshold 1e9); refuse-overwrite
(receipt + diagnose CLI exit 6); synthetic end-to-end diagnose
(healthy/pathology/wrong-head), pipeline healthy-skip, validate PASS,
fit (presented keys, proof maxima, receipt schema), fit crossing
regression, export (ema-only replacement, optimiser carried, source sha
unchanged, cfg/sha refusals). One bug was caught by these tests during
development (`eos_replay.table` with a language key has no `"all"` row —
diagnose now calls `table` twice exactly as `screen` does).

## 4. Worker CPU smokes (dgx, via `~/fable-upb-staging/cpu.sh`, staging copy only)

Staged copy: `~/upb-runtime/staging-eosrepair/eos_repair.py`
(final sha256 `652611d1…`, identical local/staged/receipt-recorded).
No deployed tree was modified; `--eos-next-dir ~/upb-runtime/staging-night3/eos`
(read-only) supplied `eos_replay`/`eos_fit_adapter`. Artifacts:
`~/upb-runtime/staging-eosrepair/{diagnose.json,validate.json,fit_smoke/,head_orig.pt,items_all.jsonl}`.

- **`extract-head`** on `B3DONOR25-11/train/checkpoint_000500.pt` ema →
  sha256 `3e6a7ff9…` (matches dump metas), head sha `08d62279…`.
- **`diagnose`** (s11r + s29r + fr11 dumps, union items 504 = `items.jsonl`
  + `items_fr.jsonl`): filter dropped the 2 crossing texts / 8 items
  (en×2, yo×2 across seeds — the same 8 the coordinator marked `excluded`
  in `items3.jsonl`). **Verdict `EOS_PATHOLOGY`, exit 3**:
  s11r judged 79, never 0.0886, early 0.038, caps-equivalent 0.7468;
  s29r judged 82, never 0.122, early 0.0122, caps-eq 0.7927;
  fr judged 88, never 0.0114, early 0.0455, caps-eq 0.4318.
  Head proof ≤ 2.8e-6 in all regimes. Per-language tables in the receipt
  (e.g. s11r cs late 13/15, yo never 1/2 judged, hi labelled 2/30).
- **`fit`** (same universe): first attempt refused correctly (exit 4,
  mismatched items/dumps — §2.4); after the row-drop fix,
  **COMPLETE exit 0, exactly reproducing the coordinator's `fit2`**:
  161 presented items, 82 labelled fit items, 19,181 frames / 12,686 pos,
  cosine-to-original 0.64468 (fit2: 0.64467), bias −0.2942 → 1.9313
  (fit2: 1.9306), `n_neg_only_items=0`, phase costs prove 0.9 s +
  present 0.9 s + fit 7.0 s + screen 0.2 s. Replay screen identical to
  fit2's: served good 33/83 (never 7) → refit good 76/83 (never 0,
  early 2/83). Labelled shares (kept): fr 0.88, it 0.89, cs 0.65, en 0.54,
  sw 0.57, rw 0.60, yo 0.16, hi 0.05, xh 0.05.
- **`validate`** of `fit2/head_refit.pt` per regime (s11r + fr11,
  `items_merged.jsonl`, head proof PROVEN): **FAIL, exit 4** —
  refit early-rate 1/29 (s11r) and 1/26 (fr) both > 0.02, while
  good-rate improves (0.24→0.90, 0.73→0.96), never == 0 both regimes,
  bias gate not-applicable (`chosen=None`). So under the pre-registered
  gates this particular refit must **not** be exported without a
  coordinator decision (e.g. wider per-regime panels, an `allow` recorded
  with reasons, or a different fit universe) — the tool's job is to say so
  fail-closed, which it does. (Denominators are smaller than fit2's pooled
  83 because validate here used s11r+fr only, per regime.)

## 5. Coordinator commands for a full pipeline run on a fresh checkpoint

Deploy first (symmetric, hash-verified per AGENTS rule 11): this script +
`tools/eos/eos_head_refit.py` + `experiments/r9/next/{eos_dump,eos_label_dump,eos_fit_adapter,eos_replay,derive_eos_ckpt}.py`
at the same sha256 on both workers; record fingerprints. Then, per regime
panel (GPU dump entries — one entry first, read its `eos_dump.json`):

```bash
# GPU dump (per seed/panel; --cfg/--seed/--lang-mode single-valued, head silenced)
python3 eos_repair.py dump --dry-run --evaluator <EVAL> --checkpoint <CKPT> \
  --panel <PANEL.jsonl> --out <DUMP_DIR> --cfg 2 --seed 11 --lang-mode true \
  --cpe-root <CPE> --weights ema --model-dir <M> --pocket-root <P> --phoneme-root <PH>
# (drop --dry-run to actually run it as the queued entry's command)
```

CPU stages (worker, `cpu.sh`, after dumps COMPLETE):

```bash
STAGE_OUT=~/upb-runtime/exp/nc1/EOSREPAIR-<ARM>
# one-shot (diagnose exit 3 = pathology = proceed; healthy exits 0 with SKIP-REPAIR):
~/fable-upb-staging/cpu.sh eos_repair.py pipeline \
  --dump <DUMP_S11> --regime fr=<DUMP_FR> \
  --checkpoint <CKPT> --weights ema --out-dir $STAGE_OUT
# staged equivalents (each exit code is the gate):
~/fable-upb-staging/cpu.sh eos_repair.py diagnose --dump <DUMP_S11> --regime fr=<DUMP_FR> \
  --items $STAGE_OUT/items.jsonl --head head_orig.pt --out $STAGE_OUT/diagnose.json   # 0 healthy / 3 pathology
~/fable-upb-staging/cpu.sh eos_repair.py fit --dump <DUMP_S11> --regime fr=<DUMP_FR> \
  --items $STAGE_OUT/items.jsonl --head head_orig.pt --out-dir $STAGE_OUT/fit --l2 1e-3
~/fable-upb-staging/cpu.sh eos_repair.py validate --dump <DUMP_S11> --regime fr=<DUMP_FR> \
  --items $STAGE_OUT/items.jsonl --head-refit $STAGE_OUT/fit/head_refit.pt \
  --head-orig head_orig.pt --out $STAGE_OUT/validate.json                              # 0 PASS only
~/fable-upb-staging/cpu.sh eos_repair.py export --checkpoint <CKPT> --out-dir $STAGE_OUT/export \
  --head-refit $STAGE_OUT/fit/head_refit.pt --weights ema --cfg 2 \
  --fit-receipt $STAGE_OUT/fit/fit_receipt.json --validate-receipt $STAGE_OUT/validate.json \
  --diagnose-receipt $STAGE_OUT/diagnose.json
```

Exported dirs are inference-only (`valid_for` recorded; evaluate with the
recorded `--weights`); free-running confirmation generations on the derived
checkpoint remain a separate coordinator-queued step before any release.

## 6. NOT verified

- Independent/Neon review of this tool (Experimental until then); the
  `pipeline` label stage and `dump` subprocess path were **not** executed
  on a worker (label needs the recogniser env + dumped wavs; dump is GPU) —
  only their command builders + `dump --dry-run` were tested.
- `export` on a real worker checkpoint (tested on synthetic checkpoints on
  the dev machine + via the imported derive proof; the dgx smokes stopped
  at validate FAIL, correctly).
- `fit`/`validate`/`diagnose` on dgx2 (only dgx staged); symmetric
  deployment hashes are the coordinator's step.
- Whether `--neg-rejected` can ever fire with the current labeller's reject
  vocabulary (smoke: 0 negative-only items — the hard-negative path is
  wired but effectively inert until labeller/tool vocabularies meet; needs
  a labeller-side decision, not a silent mapping invented here).
- Any scientific claim about a specific checkpoint: the smokes reproduce
  `fit2`'s screen and diagnose B3500's pathology; free-running behaviour of
  a refit head was not measured here.

===== FILE 3 RESEARCH_TOOLS sec30: docs/RESEARCH_TOOLS.md (sec30) =====
## 30. `eos_repair.py` — gated post-training EOS (D1) repair — Experimental

**Problem / scientific basis.** A checkpoint can run to the frame cap with
long trailing silence even though its backbone states still separate
"speaking" from "done": training moved the backbone, so the linear EOS
head (`flow_lm.out_eos`) is calibrated to states the model no longer
produces free-running. The historical **D1** repair refits ONLY that head
(item-balanced logistic regression, L2 towards the original head, bias set
on the fit split at early ≤ 2%) on the checkpoint's own head-silenced
free-running states and swaps the two tensors into a copy — no acoustic
weight changes (`reviews/20261217_eosrepair/REPORT.md` §§2–3, §7 mapping;
November R2h: caps AFR 15–20% → 0, wasted 2.5–3.5 s/item → 0.01–0.02 s).
December multi-regime screens (`reviews/20261217_night3/RECEIPT.md`;
EOSDUMP-B3500/DEACQ worker artifacts) showed the refit is regime-specific
and can harm a healthy checkpoint (DE control), so this tool is gated:
`diagnose → (skip if healthy) → label → fit → validate → export`,
fail-closed at the first failed gate. **Experimental until independent
(Neon) review** — pure core tested and worker CPU smokes run (§Example);
no GPU path is run by this tool except via optional `dump`/`label`
subprocesses (coordinator-queued entries).

**How (reuse, no reimplemented fit maths).** Dumps:
`experiments/r9/next/eos_dump.py` (head silenced at threshold 1e9, states
via forward hook). Labels: `eos_label_dump.py` (`ctc_prefix` content ends;
rejected items stay in denominators). Fit: the unchanged historical
`tools/eos/eos_head_refit.py fit --branch cfg --cfg 1 --l2 1e-3
--neg-rejected` as a subprocess — bias selection inside that tool on the
fit split only. Replay/screen: `eos_replay.py` (`replay`/`table`/`screen`).
Splits: speaker-disjoint `eos_fit_adapter.split_of` (join-verified) PLUS
text-disjoint filtering here (a text appearing in >1 split drops ALL its
items and their dump rows, reported). Presentation follows
`eos_fit_adapter.py` with the 2026-12-17 staging fix: presented `.npz`
carry `zc` AND `zu` AND `cfg` with `zu = zc = z`; at fit `--cfg 1`,
`features = zu+1·(zc−zu) = zc` for any `zu`, so `zu=zc` is inert but
required by the fit tool. Presentation is proved: the original head on
presented `zc` must reproduce dumped logits within 2e-3. `--neg-rejected`
is always passed (continue-only frames; rejected items are never made
positives — note the current labeller's reject vocabulary rarely triggers
negative-only items: fit2 smoke below had 0). Export reuses
`derive_eos_ckpt.py` (`replace_head`/`tree_diff`): whole-checkpoint
bit-exact proof outside the two EOS tensors (optimiser carried verbatim),
source sha256 before/after. Adapter/replay/derive modules are located via
`--eos-next-dir` / `$UPB_EOS_NEXT_DIR` / repo `experiments/r9/next`
(small pure mirrors of the adapter helpers are the single-file fallback;
replay and derive are required, never reimplemented).

**Usage (verified by `--help` + the smokes below; CPU via worker `cpu.sh`,
dumps are coordinator-queued GPU entries).**

```bash
# 0) optional: build a dump entry command (or use --dry-run to print it)
eos_repair.py dump --evaluator EVAL.py --checkpoint CKPT --panel PANEL.jsonl \
  --out DUMP_DIR --cfg 2 --seed 11 --lang-mode true --cpe-root CPE \
  --weights ema --model-dir M --pocket-root P --phoneme-root PH [--dry-run]
# 1) diagnose the served head (exit 0 HEALTHY/SKIP-REPAIR, 3 PATHOLOGY, 4 inconclusive/integrity)
eos_repair.py diagnose --dump DUMP_S11 --regime fr=DUMP_FR --items ITEMS.jsonl \
  --head head_orig.pt --out diagnose.json
# 2) label dumped items if missing (eos_label_dump subprocess)
eos_repair.py label --dump DUMP_S11 --dump DUMP_FR --out ITEMS.jsonl
# 3) fit (new --out-dir; head_refit.pt + fit_receipt.json)
eos_repair.py fit --dump DUMP_S11 --regime fr=DUMP_FR --items ITEMS.jsonl \
  --head head_orig.pt --out-dir FIT_DIR --l2 1e-3
# 4) validate refit vs served per regime on the replay split (exit 0 PASS / 4 FAIL)
eos_repair.py validate --dump DUMP_S11 --regime fr=DUMP_FR --items ITEMS.jsonl \
  --head-refit FIT_DIR/head_refit.pt --head-orig head_orig.pt --out validate.json
# 5) export the derived checkpoint (new dir; source never overwritten)
eos_repair.py export --checkpoint CKPT --out-dir DERIVED_DIR --head-refit FIT_DIR/head_refit.pt \
  --weights ema --cfg 2 --fit-receipt FIT_DIR/fit_receipt.json \
  --validate-receipt validate.json --diagnose-receipt diagnose.json
# or all of it: pipeline (label stage only when --items is missing/absent;
# head extracted from --checkpoint --weights when --head is absent)
eos_repair.py pipeline --dump DUMP_S11 --regime fr=DUMP_FR --items ITEMS.jsonl \
  --checkpoint CKPT --weights ema --out-dir WORK
```

**I/O.** All outputs refuse to overwrite (exit 6) and are written atomically
(tmp + fsync + replace); receipts carry streamed sha256 of inputs/outputs
and of this tool. `diagnose` → `upb-eos-repair-diagnose/1` (per-regime
dump/index/meta hashes, head proof max-diff, tables all/by-language,
labelled share, items-filter drops, gates, verdict/recommendation).
`fit` → `FIT_DIR/{head_refit.pt, fit_receipt.json (upb-eos-repair-fit/1:
valid_for, l2, items per split/language before+after filtering, crossing
drops, labelled shares, prove maxima for dumped and presented states,
fit-tool command/log/meta, head cosine/biases, replay screen, phase
costs), d1/{dump,labels_fit.json,stems.json}, fit_tool.log}`.
`validate` → `upb-eos-repair-validate/1` (per-regime screen verbatim +
gate checks). `export` → derived dir `{checkpoint_NNNNNN.pt, config.json,
checkpoint_NNNNNN.json, derivation.json (upb-eos-head-derivation/2),
receipt.json (upb-eos-repair-export/1: parent→repaired lineage, valid_for,
gate summaries with receipt hashes, phase costs)}`. `pipeline` →
`WORK/{pipeline_receipt.json, diagnose.json, items.jsonl?, head_orig.pt?,
fit/, validate.json, export/}`.

**Gates.**

| mode | gate (all thresholds pre-registered here, not tuned per run) | pass | fail |
|---|---|---|---|
| diagnose | every regime: judged > 0 AND never-rate ≤ 0.01 AND early-rate ≤ 0.02 (caps-equivalent never+late reported, not gated) | `EOS_HEALTHY` exit 0, SKIP-REPAIR | `EOS_PATHOLOGY` exit 3; no judged / head-proof fail → `EOS_INCONCLUSIVE`/`INTEGRITY_FAILED` exit 4 |
| fit | join clean (speaker+text disjoint after drops), original head reproduces dumped AND presented logits ≤ 2e-3, fit tool rc 0 with finite non-zero head; `--l2` fixed before the run (default 1e-3, recorded) | `COMPLETE` exit 0 | exit 4, receipt `FAILED` (failed-fit head moved aside, never left usable) |
| validate | per regime on replay split: judged ≥ 20, refit good-rate > served, early-rate ≤ 0.02, never == 0, refit good > bias-only good when a bias shift qualified | `PASS` exit 0 | exit 4 (`FAIL`/`INCONCLUSIVE`); <20 judged fails unless `--allow-unjudged-regime` recorded; all-skipped never passes |
| export | whole-checkpoint diff outside the EOS tensors empty, head written as given, source sha unchanged; `valid_for {checkpoint_sha256, weights, cfg}` must match source + fit receipt | `COMPLETE` exit 0 | exit 4, derivation `FAILED`, no config/index published |

**Limits.** A refitted head is valid for ONE checkpoint sha256, ONE weight
set, ONE serving cfg — recorded in `valid_for`, `never_a_training_parent`;
regenerating it needs a new fit per checkpoint/weights/regime. **Fit-regime
coverage is required**: unseen-language, long-form or other prompt/guidance
regimes are covered only if present in the fit dumps or explicitly
validated per regime (validate cannot pass a regime it was not given).
Labeller selection bias is real (labelled share per language is in every
receipt; e.g. hi/xh ≈ 5% in the smoke below — those languages' judged rows
are thin and must be read as such). Offline replay is a screen, not a
result: free-running confirmation on served generations remains a separate
coordinator step (November discipline). Diagnose gates on the never-rate,
so a checkpoint that stops late-but-always reads HEALTHY while wasting
trailing time (caps-equivalent reported beside it). Export's proof covers
the checkpoint file; wrappers must still evaluate the derived dir with the
recorded `--weights` (the pinned evaluator does not read `valid_for`).

**Costs.** Dump (GPU, coordinator entry): historical Mixed23 rate
≈70 GPU-min per 1,242 trajectories (≈3.4 GPU-s/item, 30 s cap items);
measure per entry duration on current workers. Label: CPU recogniser pass
over dumped wavs (minutes per panel on `cpu.sh`). Fit+validate+export:
CPU seconds-to-minutes (smoke: prove 0.9 s + present 0.9 s + fit 7.0 s +
screen 0.2 s for 504 trajectories / 161 fit items).

**Tests.** `python3 -m pytest -q tests/test_eos_repair.py` (28: import
without torch; CLI help; adapter import/mirror agreement; crossing-text
and invalid-split filtering incl. dump-row drops; presented-npz cfg-1
identity + proof math; diagnose/validate gate truth tables incl. HEALTHY
skip and per-regime early failures; command builders; refuse-overwrite;
synthetic diagnose/validate/fit/export/pipeline end-to-end; fit
crossing-text regression from the worker smoke).

**Example (worker CPU smokes, 2026-12-17, dgx; `reviews/20261217_eosrepair_tool/REPORT.md`).**
`extract-head` on B3DONOR25-11@500 ema (sha matches the dump metas).
`diagnose` on EOSDUMP-B3500 s11r+s29r+fr11 with the union items (504 →
496 after dropping the 2 crossing texts / 8 items — the coordinator's
manual `items3` exclusions): **EOS_PATHOLOGY exit 3** (s11r never 8.9%,
caps-equivalent 74.7%; s29r never 12.2%; fr early 4.5%), head proof
≤ 2.8e-6. `fit` on the same universe reproduced the coordinator's `fit2`
exactly (161 presented items, 19,181 frames, cosine 0.64468 vs 0.64467,
identical replay screen: served good 33/83 → refit 76/83, early 2/83).
`validate` of that refit per regime (s11r+fr): **FAIL exit 4** — refit
early-rate 1/29 and 1/26 > 0.02 per regime even though good-rate,
never==0 and (absent) bias gates pass; the head is therefore NOT
exportable under the pre-registered gates without a coordinator decision.
**Place:** the sanctioned end-of-training EOS repair for a promoted
checkpoint candidate, after ordinary generation readouts and before any
release export; never a training parent, never a substitute for
free-running confirmation.

## Developer guide

**Pure vs torch.** Dev-machine pure: §§1–4, core of 5–7, 9–11 paired (needs `stit.paired`
importable), pure cores of 8–9. Worker/queue: `cfg_tomography` GPU loop,
`split_loss_eval._run_gpu`, real-checkpoint torch loading in 5, all `run.sh` work.
Run tests by file (`docs/testing.md`, never bare pytest on dev):

```bash
python3 -m pytest -q tests/test_phonetic_coverage.py tests/test_dataset_profile.py \
  tests/test_dataset_selection.py tests/test_dataset_registry.py tests/test_weight_delta.py \
  tests/test_retention_curves.py tests/test_eos_offline_roc.py tests/test_cfg_tomography.py \
  tests/test_split_loss_eval.py tests/test_stage0_audio.py tests/test_nc1_paired_recognition.py \
  tests/test_capability_atlas.py tests/test_transfer_matrix.py tests/test_acquisition_cost.py \
  tests/test_exposure_replay.py tests/test_exposure_audit2.py tests/test_challenge_generator.py \
  tests/test_eos_temporal_stress.py tests/test_artifact_index.py tests/test_activation_analysis.py
```

**Conventions.** Docstring-first (contract, formulas, deviations, unverified list
in docstring+`--help`; update here in same commit). Deterministic sorted output,
no timestamps/host paths; fail closed (reason codes, `null`≠0, INCONCLUSIVE≠pass).
Reuse: sibling coverage segmentation, STIT paired core, `objective3` loss, pinned
evaluator monkeypatched never edited. Synthetic fixtures first (`.npz`, fake
loss/STIT, tiny manifests/WAVs); real weights/audio on workers only via queues.

**Deploy.** Symmetric deployment + hash/fingerprint verification + idle-tree rule:
AGENTS.md §11/`docs/STANDALONE.md` (linked, not restated). Versioned specs live in
`reviews/<date>_.../`; first worker run of any wrapper = ONE entry, read outputs.

**Change a tool:** docstring contract → code → tests failing on defective form →
verify flags by `--help`, examples by running → update this file (label, how,
usage, schemas, limits, tests, quoted receipt example, place) in same commit.
Plans elsewhere (`PLAN.md`/`STATE.md`); substantive trainer/evaluator/selection
changes need independent source-reading review (`docs/REVIEW_POLICY.md`).


END OF INPUT
