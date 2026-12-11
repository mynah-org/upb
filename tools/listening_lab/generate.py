"""Audio for the laboratory. Two ways, both recorded in the cell's metadata:

ingest    take a recording that an evaluator readout ALREADY produced, after checking its provenance: the readout
          finished (status COMPLETE, every contract check PASS), it read the checkpoint the model registry names
          (sha256) with the weights the registry names, and the record is this case's file / seed / condition. A
          readout that fails any of these is not used, and the reason is returned.
plan      for cells that are still missing: evaluator manifest rows (explicit prompt, text, IPA) and the command of
          the pinned evaluator, to be queued on a GPU lane. The tool never runs a model itself.
"""
from __future__ import annotations

import json
import os

CHECKS = ("parent_identity", "training_source_identity", "encoder_identity", "prompt_contract", "backbone_identity", "generation_parity")


def load_readout(gen_dir: str, intervened: bool = False) -> tuple[dict | None, str]:
    """A standard readout (results.json), or, only when the column DECLARES it, the quarantined output of an
    intervened run (results.intervened.json: the encoder input was edited at inference, so it is not a model's
    readout). The two never stand in for each other: a standard name in an intervened directory, or the reverse, is
    'no results'. The contract checked for an intervened run is the evaluator's contract of the unintervened sources."""
    name = "results.intervened.json" if intervened else "results.json"
    p = os.path.join(gen_dir, name)
    if not os.path.exists(p):
        return None, f"no {name}"
    g = json.load(open(p, encoding="utf-8"))
    if intervened:
        iv = g.get("intervention") or {}
        if g.get("schema") != "upb-native-eval-intervened/1" or not iv.get("specification"):
            return None, "not an intervened evaluator output"
        if not iv.get("specification_sha256"):
            import hashlib
            iv["specification_sha256"] = hashlib.sha256(json.dumps(iv["specification"], sort_keys=True, ensure_ascii=False).encode()).hexdigest()
        g = {**g, "intervention": iv, "contract": g.get("evaluator_contract_of_unintervened_sources") or {}}
    if g.get("status") != "COMPLETE":
        return None, f"readout status {g.get('status')}"
    ch = (g.get("contract") or {}).get("checks") or {}
    bad = [k for k in CHECKS if ch.get(k) != "PASS"]
    if bad:
        return None, f"contract checks not PASS: {bad}"
    return g, ""


def ingest_cell(case: dict, model: dict, gen_dir: str, seed: int, condition: str, intervened: bool = False) -> tuple[dict | None, str]:
    """-> ({wav, meta}, "") or (None, reason)."""
    if model.get("provenance") == "legacy_generation":
        return (None, "an intervened readout of a legacy generation is not defined") if intervened else ingest_legacy(case, model, gen_dir, seed, condition)
    g, why = load_readout(gen_dir, intervened)
    if g is None:
        return None, why
    ck = (g["contract"].get("checkpoint") or {})
    if ck.get("sha256") != model["identity"]:
        return None, "the readout read another checkpoint than the registry's identity"
    if ck.get("weights", "raw") != model.get("weights", "raw"):
        return None, f"the readout used {ck.get('weights')} weights, the registry says {model.get('weights', 'raw')}"
    fn = (case.get("source") or {}).get("filename")
    rec = next((r for r in g.get("records") or [] if r["filename"] == fn and r["seed"] == seed and r["condition"] == condition), None)
    if rec is None:
        return None, "the readout has no record of this case"
    if str(rec.get("ipa", "")).strip() != str(case["ipa"]).strip():
        return None, "the readout's IPA differs from the case's"
    wav = os.path.join(gen_dir, rec["wav_file"])
    if not os.path.isfile(wav):
        return None, "audio file missing"
    eff = g.get("effective_config") or {}
    meta = {"origin": "intervened_readout" if intervened else "ingested_readout",
            **({"intervention": {"name": g["intervention"]["specification"].get("name"), "specification_sha256": g["intervention"]["specification_sha256"],
                                 "note": "the encoder input was edited at inference: not a model's output"}} if intervened else {}), "readout": gen_dir, "checkpoint_sha256": ck["sha256"], "weights": ck.get("weights", "raw"), "step": ck.get("step"),
            "arm": ck.get("arm"), "seed": seed, "condition": condition, "prompt_policy": rec.get("prompt_policy"),
            "settings": {k: eff.get(k) for k in ("cfg", "temp", "eos_threshold", "eos_countdown", "max_frames", "voice_sec")},
            "frames": rec.get("frames"), "duration_s": rec.get("duration_s"), "duration_ratio": rec.get("duration_ratio"), "hit_max_frames": bool(rec.get("hit_max_frames")),
            "unknown_atomic_segments": rec.get("unknown_atomic_segments"),
            "rtf": None, "rtf_note": "not measured per item by the readout",
            "evaluator_sha256": ((g["contract"].get("sources") or {}).get("eval_upb_native.py"))}
    return {"wav": wav, "meta": meta}, ""


def ingest_legacy(case: dict, model: dict, gen_dir: str, seed: int, condition: str) -> tuple[dict | None, str]:
    """A generation made outside the pinned evaluator (e.g. the released baseline through its own tokenizer): there
    is no contract to check, so the cell is LABELLED as legacy provenance and the registry's identity is taken as
    declared. Only the record's file, seed and condition are matched."""
    p = os.path.join(gen_dir, "results.json")
    if not os.path.exists(p):
        return None, "no results.json"
    g = json.load(open(p, encoding="utf-8"))
    fn = (case.get("source") or {}).get("filename")
    rec = next((r for r in g.get("records") or [] if r["filename"] == fn and r.get("seed", seed) == seed and r.get("condition", condition) == (model.get("condition") or condition)), None)
    if rec is None:
        return None, "the legacy generation has no record of this case"
    wav = os.path.join(gen_dir, rec["wav_file"])
    if not os.path.isfile(wav):
        return None, "audio file missing"
    meta = {"origin": "legacy_generation", "provenance_note": "generated outside the pinned evaluator: no contract; identity as declared in the registry", "readout": gen_dir,
            "checkpoint_sha256": model["identity"], "weights": model.get("weights", "released"), "seed": seed, "condition": rec.get("condition"), "settings": {"cfg": rec.get("cfg")},
            "frames": rec.get("frames"), "duration_s": rec.get("duration_s"), "hit_max_frames": bool(rec.get("hit_max_frames")), "rtf": None}
    return {"wav": wav, "meta": meta}, ""


def plan_rows(cases: list[dict]) -> list[dict]:
    """Evaluator manifest rows for cases that carry a recording and an explicit independent prompt."""
    rows = []
    for c in cases:
        src, pr = c.get("source") or {}, c.get("prompt") or {}
        if not (src.get("audio") and pr.get("audio")):
            continue                                   # free text without a recording: needs an evaluator path that is not validated yet
        rows.append({"filename": src["filename"], "language": c["language"], "speaker": src.get("speaker", "lab"), "ipa": c["ipa"], "text": c.get("text", ""),
                     "audio": src["audio"], "duration": src.get("duration"), "prompt_audio": pr["audio"], "prompt_ipa": pr.get("ipa", "")})
    return rows
