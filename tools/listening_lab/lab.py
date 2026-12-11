#!/usr/bin/env python3
"""UPB Listening Laboratory. usage:
  lab.py build SPEC.json OUT_DIR        ingest valid existing generations, attach observations, place references, render
  lab.py plan  SPEC.json OUT.jsonl      evaluator manifest rows for the cells that `build` reported missing
SPEC: {"title", "note", "cases": [JSONL paths], "models": MODELS.json, "seed": 11, "condition": "upb_true_cfg2",
       "listening_candidate": COLUMN (the ONE model of the simple view, chosen explicitly), "compare_model": COLUMN?, "candidate_note",
       "columns": [{"label", "model", "description", "readouts": {PANEL: {"gen": DIR, "probe": DIR?, "recognition": FILE?, "intervened": true?}}}],
       "coverage": [{"language", "status", "phenomena", "note"}]}
A case names its panel (`panel`); a column's readout of that panel is where its cell is looked for. Pure standard library."""
from __future__ import annotations

import json
import os
import shutil
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import generate, labcore, observe, references, render, render_simple  # noqa: E402,E401


def build(spec_path: str, out: str) -> dict:
    spec = json.load(open(spec_path, encoding="utf-8"))
    cases = labcore.read_cases(spec["cases"])
    models = labcore.read_models(spec["models"])
    store = labcore.Store(os.path.join(out, "store"))
    os.makedirs(os.path.join(out, "audio"), exist_ok=True)
    seed, cond = spec.get("seed", 11), spec.get("condition", "upb_true_cfg2")
    cols, idx_cache, stats = [], {}, {"cells": 0, "ingested": 0, "cached": 0, "missing": 0}
    for col in spec["columns"]:
        cols.append({**col, "model": models[col["model"]]})
    for c in cases:
        c["_reference"] = references.place(c, out)
        pr = c.get("prompt") or {}
        if pr.get("audio") and os.path.isfile(pr["audio"]):
            os.makedirs(os.path.join(out, "prompts"), exist_ok=True)
            name = f"{c['id']}__prompt.wav"; shutil.copyfile(pr["audio"], os.path.join(out, "prompts", name)); c["_prompt"] = {"file": f"prompts/{name}"}
        c["_cells"] = {}
        for col in cols:
            stats["cells"] += 1
            m, ro = col["model"], (col.get("readouts") or {}).get(c.get("panel"))
            if ro is None:
                c["_cells"][col["label"]] = {"reason": f"this model has no readout of panel {c.get('panel')}"}; stats["missing"] += 1
                continue
            iv = bool(ro.get("intervened"))
            if iv and "intervened" not in col["label"].lower():
                c["_cells"][col["label"]] = {"reason": "an intervened readout must sit in a column whose label says 'intervened'"}; stats["missing"] += 1
                continue
            g, why = (None, "") if m.get("provenance") == "legacy_generation" else generate.load_readout(ro["gen"], iv)
            if iv and g is None:                      # without the specification there is no key that tells it from the model's own cell
                c["_cells"][col["label"]] = {"reason": why or "no intervened readout"}; stats["missing"] += 1
                continue
            settings = {"seed": seed, "condition": cond, **({k: (g.get("effective_config") or {}).get(k) for k in ("cfg", "temp", "eos_threshold", "max_frames")} if g else {}),
                        **({"intervention": g["intervention"]["specification_sha256"]} if iv else {})}
            key = labcore.cell_key(c, m, settings)
            meta = store.get(key)
            if meta is None:
                got, why = generate.ingest_cell(c, m, ro["gen"], seed, cond, iv)
                if got is None:
                    c["_cells"][col["label"]] = {"reason": why}; stats["missing"] += 1
                    continue
                meta = store.put(key, got["wav"], {**got["meta"], "case": c["id"], "case_version": c["version"], "model_label": col["label"]}); stats["ingested"] += 1
            else:
                stats["cached"] += 1
            obs = []
            if ro.get("probe"):
                pi = idx_cache.setdefault(("p", ro["probe"], iv), observe.probe_index(ro["probe"], iv))
                obs.append({"kind": "probe", **observe.probe_observation(pi, c["source"]["filename"], (c.get("target") or {}).get("pair"))})
            if ro.get("recognition"):
                ri = idx_cache.setdefault(("r", ro["recognition"]), observe.recognition_index(ro["recognition"]))
                obs.append({"kind": "recognition", **observe.recognition_observation(ri, cond, c["source"]["filename"], seed, c["language"])})
            if not obs:
                obs.append({"kind": "probe", "status": "UNSUPPORTED"})
            name = f"{key}.wav"
            if not os.path.exists(os.path.join(out, "audio", name)):
                shutil.copyfile(store.path(key, "wav"), os.path.join(out, "audio", name))
            c["_cells"][col["label"]] = {"file": f"audio/{name}", "meta": meta, "observations": obs}
    record = {"schema": "upb-lab-build/1", "title": spec["title"], "note": spec.get("note", ""), "built_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "spec": os.path.abspath(spec_path),
              "spec_sha256": labcore.sha256_file(spec_path), "cases": cases, "columns": cols, "coverage": spec.get("coverage") or [], "stats": stats}
    record["candidate_note"] = spec.get("candidate_note", "")
    primary = spec.get("listening_candidate")
    with open(os.path.join(out, "research.html"), "w", encoding="utf-8") as f:      # the detailed multi-model matrix (Advanced / Research view)
        f.write(render.page(record))
    with open(os.path.join(out, "index.html"), "w", encoding="utf-8") as f:         # default: the Simple / Listening view when a candidate is named
        f.write(render_simple.page(record, primary, spec.get("compare_model")) if primary else render.page(record))
    with open(os.path.join(out, "build.json"), "w", encoding="utf-8") as f:
        json.dump(record, f, ensure_ascii=False, indent=1)
    print(json.dumps(stats))
    return record


def plan(spec_path: str, out: str) -> int:
    spec = json.load(open(spec_path, encoding="utf-8"))
    rows = generate.plan_rows(labcore.read_cases(spec["cases"]))
    with open(out, "w", encoding="utf-8") as f:
        f.write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    print(json.dumps({"rows": len(rows)}))
    return 0


if __name__ == "__main__":
    if len(sys.argv) < 4 or sys.argv[1] not in ("build", "plan"):
        raise SystemExit(__doc__)
    raise SystemExit(0 if (build(sys.argv[2], sys.argv[3]) if sys.argv[1] == "build" else plan(sys.argv[2], sys.argv[3]) == 0) else 1)
