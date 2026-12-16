#!/usr/bin/env python3
"""Embed a speaker-leakage path manifest with speaker_leakage.py's embedder plumbing.

Writes a precomputed embeddings JSONL (the tool's `--embeddings` input) so the
tool itself, the calibration pairs and any sensitivity re-runs share ONE set of
vectors (no re-embedding per run). The `path` field is dropped from the output
rows (keys link back to manifest.jsonl); embeddings are rounded to 6 decimals
in the file, and the tool is always run on this exact file, so the copied
embeddings are the ones the verdicts were computed from.

Embedder default: builtin:rawnet3 (speaker_leakage.make_rawnet3_embedder:
VERSA speaker_model_setup, espnet/voxcelebs12_rawnet3@15324019..., 16 kHz
linear-interp resample, embedding = model output squeezed, 192-dim).
Environment note (dgx2, measured 2026-12-16): under $UPB_STAGE/cpu.sh the
builtin adapter FAILS with ImportError (no espnet in the cpu.sh interpreter);
it works when PYTHONPATH also carries the VERSA checkout src and its venv
site-packages (espnet/espnet2 live there). Command used:

  cd ~/upb && . standalone/env.sh
  PYTHONPATH="$HOME/frankenstein-lab/phon/versa_proto/src/versa:$HOME/frankenstein-lab/phon/versa_proto/venv/lib/python3.12/site-packages" \
    $UPB_STAGE/cpu.sh embed_manifest.py --manifest manifest.jsonl --out embeddings.jsonl

Usage: embed_manifest.py --manifest ROWS.jsonl --out EMB.jsonl
       [--embedder builtin:rawnet3|module:fn] [--limit N] [--speaker-leakage-dir DIR]
Rows are validated with speaker_leakage.validate_rows before writing (fail
closed). A <out>.summary.json records embedder identity, dimension, counts,
row order hash and library versions actually imported.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--manifest", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--embedder", default="builtin:rawnet3")
    ap.add_argument("--limit", type=int, default=None, help="embed only the first N rows (smoke)")
    ap.add_argument("--speaker-leakage-dir", type=Path,
                    default=Path("/home/gabriele/upb/experiments/prosody"))
    a = ap.parse_args()
    if a.out.exists():
        print(f"embed_manifest: REFUSING: output exists: {a.out}", file=sys.stderr)
        return 6

    sys.path.insert(0, str(a.speaker_leakage_dir))
    import speaker_leakage as sl  # noqa: E402  (deployed copy on the worker)

    raw_rows = sl.load_manifest(a.manifest)
    if a.limit is not None:
        raw_rows = raw_rows[: a.limit]
    t0 = time.time()
    embed_fn, identity = sl.resolve_embedder(a.embedder)
    print(f"embedder identity: {identity}", flush=True)

    done = {"n": 0}

    def counting_embed(path: str):
        vec = embed_fn(path)
        done["n"] += 1
        if done["n"] % 100 == 0:
            print(f"embedded {done['n']}/{len(raw_rows)} elapsed_s={time.time() - t0:.1f}", flush=True)
        return vec

    embedded = sl.embed_manifest_rows(raw_rows, counting_embed, identity)
    # Fail closed on the full schema before writing anything.
    sl.validate_rows(embedded, embedder_identity=identity)

    keep = ("key", "role", "speaker", "pool", "condition", "prompt_key",
            "prompt_speaker", "target_speaker", "item", "embedder")
    out_rows = []
    for r in embedded:
        row = {k: r[k] for k in keep if r.get(k) not in (None, "")}
        row["embedding"] = [round(float(x), 6) for x in r["embedding"]]
        out_rows.append(row)
    text = "".join(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n" for r in out_rows)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = a.out.with_suffix(a.out.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(a.out)

    versions = {}
    for name in ("torch", "numpy", "soundfile", "espnet", "versa"):
        try:
            m = __import__(name)
            versions[name] = getattr(m, "__version__", "?")
        except Exception as e:  # recorded, not fatal: identity already proves what ran
            versions[name] = f"unavailable ({type(e).__name__})"
    summary = {
        "embedder_spec": a.embedder, "embedder_identity": identity,
        "rows": len(out_rows), "dimension": len(out_rows[0]["embedding"]) if out_rows else None,
        "elapsed_s": round(time.time() - t0, 1), "python": sys.executable,
        "versions": versions,
        "embeddings_file": a.out.name,
        "embeddings_sha256": hashlib.sha256(text.encode()).hexdigest(),
        "speaker_leakage_sha256": hashlib.sha256(
            (a.speaker_leakage_dir / "speaker_leakage.py").read_bytes()).hexdigest(),
    }
    a.out.with_suffix(a.out.suffix + ".summary.json").write_text(
        json.dumps(summary, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, sort_keys=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
