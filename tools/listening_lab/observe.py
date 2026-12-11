"""Observations on stored audio, each with its evidential status:

  VALIDATED     a probe cell calibrated on real speech for this contrast (Kabyle probe export, cells "validated"),
                or the phone recogniser on a language where it is calibrated (the readout's valid_languages)
  EXPLORATORY   the same measurement where the cell / language is not calibrated: shown, never a conclusion
  UNSUPPORTED   no measurement exists for this case
"""
from __future__ import annotations

import json
import os


def probe_index(eval_dir: str, intervened: bool = False) -> dict:
    """{filename: {"file": rec, "tokens": [...]}} of the SYSTEM (not the reference) + cell calibration, from a probe export."""
    out, cal = {}, {}
    pj = os.path.join(eval_dir, "kab_probe.intervened.json" if intervened else "kab_probe.json")
    if os.path.exists(pj):
        for v in (json.load(open(pj, encoding="utf-8")).get("cells") or {}).values():
            if v.get("position") == "*" and v.get("novelty") == "all":
                cal[v["pair"]] = v.get("calibration")
    tj = os.path.join(eval_dir, "kab_tokens.intervened.jsonl" if intervened else "kab_tokens.jsonl")
    if os.path.exists(tj):
        for line in open(tj, encoding="utf-8"):
            if not line.strip():
                continue
            d = json.loads(line)
            if d.get("role") == "reference" or "rec" not in d:
                continue
            o = out.setdefault(d["filename"], {"file": None, "tokens": []})
            if d["rec"] == "file":
                o["file"] = d
            elif d["rec"] == "token":
                o["tokens"].append(d)
    return {"files": out, "calibration": cal}


def probe_observation(idx: dict, filename: str, pair: str | None) -> dict:
    f = idx["files"].get(filename)
    if f is None or f["file"] is None:
        return {"status": "UNSUPPORTED", "note": "no probe export for this recording"}
    o = {"alignment": f["file"].get("status"), "tail": (f["file"].get("tail") or {}).get("verdict")}
    if not pair:
        return {"status": "EXPLORATORY", **o}
    marked = pair.split("|")[0]
    toks = [t for t in f["tokens"] if pair in (t.get("scores") or {}) or (t.get("sym", "").startswith(marked) and t.get("status") != "ok")]
    want = [t for t in toks if str(t.get("sym", "")).startswith(marked)]
    scored = [t for t in want if t.get("status") == "ok" and pair in (t.get("scores") or {})]
    o.update({"pair": pair, "marked_tokens": len(want), "scored": len(scored), "judged_marked": sum(t["scores"][pair] > 0 for t in scored),
              "status": "VALIDATED" if idx["calibration"].get(pair) == "validated" else "EXPLORATORY", "calibration": idx["calibration"].get(pair)})
    return o


def recognition_index(recognition_json: str) -> dict:
    if not os.path.exists(recognition_json):
        return {"items": {}, "valid": []}
    r = json.load(open(recognition_json, encoding="utf-8"))
    return {"items": {(i["condition"], i["filename"], i["seed"]): i for i in r.get("items") or []}, "valid": list(r.get("valid_languages") or [])}


def recognition_observation(idx: dict, condition: str, filename: str, seed: int, language: str) -> dict:
    it = idx["items"].get((condition, filename, seed))
    if it is None:
        return {"status": "UNSUPPORTED", "note": "no recogniser transcript for this recording"}
    ref, hyp = it.get("ref") or [], it.get("hyp") or []
    return {"status": "VALIDATED" if language in idx["valid"] else "EXPLORATORY", "transcript": " ".join(hyp), "edits": it.get("edits"), "ref_len": len(ref),
            "per": round(it["edits"] / len(ref), 3) if ref and it.get("edits") is not None else None, "length_ratio": round(len(hyp) / len(ref), 2) if ref else None}
