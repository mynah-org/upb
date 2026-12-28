#!/usr/bin/env python3
"""Fixed-Tv voice-prefix permutation generation (2026-12-28 night).

Loads the pinned evaluator unmodified except PhonemeBatchTTS.voice_latents:
the returned Mimi latents [Tv, C] are permuted along time (Tv and the frame
multiset exactly preserved) per --tv-mode consumed by this wrapper:
  identity | shuffle | reverse | swap2 | chunk10
--tv-seed N seeds the permutation (default 777). A tv_receipt.jsonl in
TV_OUT_DIR records per-call Tv, mode, seed and multiset checksum
(sha256 of sorted frame-hash), so cells are auditable after the fact.
usage: fixedtv_gen.py EVALUATOR TV_OUT_DIR [evaluator args...] [--tv-mode M] [--tv-seed N]
"""
import hashlib
import importlib.util
import json
import sys
from pathlib import Path


def permute(lat, mode, seed):
    import torch
    Tv = lat.shape[0]
    if mode == "identity" or Tv < 2:
        return lat
    g = torch.Generator().manual_seed(int(seed))
    if mode == "reverse":
        idx = torch.arange(Tv - 1, -1, -1)
    elif mode == "swap2":
        h = Tv // 2
        idx = torch.cat([torch.arange(h, Tv), torch.arange(0, h)])
    elif mode == "chunk10":
        bounds = [round(i * Tv / 10) for i in range(11)]
        order = torch.randperm(10, generator=g).tolist()
        idx = torch.cat([torch.arange(bounds[j], bounds[j + 1]) for j in order])
    elif mode == "shuffle":
        idx = torch.randperm(Tv, generator=g)
    else:
        raise SystemExit(f"unknown --tv-mode {mode!r}")
    return lat[idx.to(lat.device)]


def frame_multiset_sha(lat):
    import torch
    h = hashlib.sha256()
    rows = lat.detach().float().cpu().numpy()
    sums = np_sort_sums(rows)
    h.update(sums)
    return h.hexdigest()


def np_sort_sums(rows):
    # Exact per-row byte hashes, sorted: invariant to frame order AND to
    # memory layout. (The previous sorted-row-sums hash broke on the
    # worker: a non-contiguous codec output and its contiguous permuted
    # copy sum in different SIMD order, changing low-order bits --
    # TV-shuffle/reverse/swap2 FAILED at this assert, 2026-12-28.)
    import numpy as np
    rows = np.ascontiguousarray(rows, dtype=np.float32)
    row_hashes = [hashlib.sha256(rows[i].tobytes()).digest() for i in range(rows.shape[0])]
    return b"".join(sorted(row_hashes))


def main() -> int:
    evaluator = Path(sys.argv[1]).resolve()
    tv_out = Path(sys.argv[2])
    argv = sys.argv[3:]
    mode, seed = "identity", 777
    rest = []
    i = 0
    while i < len(argv):
        a = argv[i]
        if a == "--tv-mode":
            mode = argv[i + 1]
            i += 2
        elif a.startswith("--tv-mode="):
            mode = a.split("=", 1)[1]
            i += 1
        elif a == "--tv-seed":
            seed = int(argv[i + 1])
            i += 2
        elif a.startswith("--tv-seed="):
            seed = int(a.split("=", 1)[1])
            i += 1
        else:
            rest.append(a)
            i += 1
    tv_out.mkdir(parents=True, exist_ok=True)
    receipt_path = tv_out / "tv_receipt.jsonl"

    def opt(name, default=None):
        return rest[rest.index(name) + 1] if name in rest else default

    spec = importlib.util.spec_from_file_location("eval_upb_native", evaluator)
    ev = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ev)
    sys.path.insert(0, str(evaluator.parent))
    sys.path.insert(0, str(opt("--cpe-root", ev.DEFAULT_CPE_ROOT)))
    sys.path.insert(0, str(opt("--phoneme-root")))
    sys.path.insert(0, str(opt("--pocket-root")))
    from hybrid.tts.phonemes import batch as serving

    original = serving.PhonemeBatchTTS.voice_latents
    calls = {"n": 0}

    def voice_latents(self, path, *a, **k):
        lat = original(self, path, *a, **k)
        out = permute(lat, mode, seed + calls["n"])
        assert out.shape == lat.shape, (out.shape, lat.shape)
        assert frame_multiset_sha(out) == frame_multiset_sha(lat)
        calls["n"] += 1
        with receipt_path.open("a") as f:
            f.write(json.dumps({"call": calls["n"], "prompt": str(path),
                                "Tv": int(lat.shape[0]), "dim": int(lat.shape[-1]),
                                "mode": mode, "seed": seed + calls["n"] - 1,
                                "multiset_sha256": frame_multiset_sha(lat)}) + "\n")
        return out

    serving.PhonemeBatchTTS.voice_latents = voice_latents
    (tv_out / "instrument.json").write_text(json.dumps({
        "evaluator": str(evaluator),
        "evaluator_sha256": hashlib.sha256(evaluator.read_bytes()).hexdigest(),
        "wrapper_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "tv_mode": mode, "tv_seed": seed}, indent=1) + "\n")
    sys.argv = [str(evaluator)] + rest
    return int(ev.main() or 0)


if __name__ == "__main__":
    raise SystemExit(main())
