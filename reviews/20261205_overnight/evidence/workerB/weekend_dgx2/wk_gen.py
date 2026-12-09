"""[weekend DGX2 copy of regression/u7_redundancy/u7_gen.py; ONLY change: optional per-system six-frame EOS floor F via env
WK_FLOOR="name:6,..." (MinEOS of release_upb/local_short_safe/prompt_guard.py / ER_FLOOR of eos_repair/er_gen.py: the EOS logit is
pushed to -1e4 for the first k decoder steps of each utterance of that system; noise draws do not depend on it), recorded per
record and in results.json. Everything else is unchanged.]
U7 generation (GPU; table path = serving PhonemeBatchTTS.generate, exactly as p4_acquisition/generate_acquisition.py and
the H1KV-x table branch). One backbone at a time: Mixed23 ("base") or Mixed23 + an arm delta (applied in memory; the
original parameters are restored from a snapshot, no +/- drift). Why a new script: generate_acquisition.py refuses
deltas whose plan sha differs from its --plan, and the U7 arms have one plan each; h1kvx_gen.py hard-codes its systems.
Input ITEMS.json: {"items": [{"id", "ipa", "language", "role", "voices": {cond: prompt_path}, ...}]}.
Every record carries both the generate_acquisition fields (condition = "<model>@<role>", model, role, filename, ...;
consumed by bin/score_recognition.py / preservation.py) and the H1 fields (system, condition_h1, text_id; h1_score.py).
usage: u7_gen.py ITEMS.json OUT_DIR DEVICE --system NAME=DELTA|base ... --cond host [--cond kab ...] --seed 11 [--seed 12]
       [--max-items N] [--only-roles r1,r2] [--cond-roles kab=role1,role2]   (env MAX_FRAMES for smoke; JOB_T0 / GEN_BUDGET_S)"""
import json
import os
import sys
import time
from pathlib import Path

S = Path.home() / "fable-upb-staging"; E = Path.home() / "upb-remote-evacuation-20261129"
sys.path[:0] = [str(E / "upb-remote"), str(E / "upb-pocket-tts"), str(S / "fable-experiments")]
import numpy as np  # noqa: E402
import safetensors.torch  # noqa: E402
import soundfile as sf  # noqa: E402
import torch  # noqa: E402

torch.set_grad_enabled(False)
from hybrid.tts.phonemes import batch as serving  # noqa: E402


def multi(flag):
    return [sys.argv[i + 1] for i, a in enumerate(sys.argv) if a == flag]


def main():
    items_p, out, dev = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
    systems = [s.split("=", 1) for s in multi("--system")]
    conds = multi("--cond") or ["host"]
    seeds = [int(x) for x in multi("--seed")] or [11]
    maxi = int(multi("--max-items")[0]) if multi("--max-items") else 0
    only = set(multi("--only-roles")[0].split(",")) if multi("--only-roles") else None
    cond_roles = {}
    for spec in multi("--cond-roles"):
        c, rs = spec.split("=", 1)
        cond_roles[c] = set(rs.split(","))
    maxf = int(os.environ.get("MAX_FRAMES", "0"))
    T0 = float(os.environ.get("JOB_T0", time.time()))
    budget = float(os.environ.get("GEN_BUDGET_S", "1e9"))
    if (out / "results.json").exists():
        sys.exit(f"refusing to overwrite {out}/results.json")
    (out / "wav").mkdir(parents=True, exist_ok=True)
    spec = json.loads(items_p.read_text(encoding="utf-8"))
    items = [it for it in spec["items"] if only is None or it["role"] in only]
    if maxi:
        by_role = {}
        for it in items:
            by_role.setdefault(it["role"], []).append(it)
        items = [it for rs in by_role.values() for it in rs[:maxi]]
    kw = {"max_frames": maxf} if maxf else {}
    M = E / "upb-remote/hf_v3"
    tts = serving.PhonemeBatchTTS.load(M, device=dev, tokenizer=str(M / "tokenizer.json"), n_bins=4006, **kw)
    FLOOR = {a: int(b) for a, _, b in (x.partition(":") for x in os.environ.get("WK_FLOOR", "").split(",") if x.strip())}
    for k in FLOOR:
        assert k in [n for n, _ in systems], f"WK_FLOOR names an unknown system {k}"

    class Floor(torch.nn.Module):
        def __init__(self, inner):
            super().__init__(); self.inner, self.n, self.t = inner, 0, 0

        def forward(self, z):
            y = self.inner(z); self.t += 1
            return torch.full_like(y, -1e4) if self.t <= self.n else y
    tap = Floor(tts.flow.out_eos); tts.flow.out_eos = tap
    effective = {k: getattr(tts, k) for k in ("temp", "cfg", "eos_threshold", "eos_countdown", "n_steps", "max_frames", "voice_sec")}
    params = dict(tts.flow.named_parameters())
    deltas = {}
    for name, path in systems:
        if path == "base":
            deltas[name] = None
            continue
        d = safetensors.torch.load_file(path)
        assert all(n in params and params[n].shape == t.shape for n, t in d.items()), f"{name}: delta does not match the backbone"
        meta = json.loads(Path(path).with_suffix(".json").read_text(encoding="utf-8"))
        assert meta["base_model_sha256"].startswith("08d0698a"), f"{name}: delta of another base model"
        deltas[name] = (d, {"path": path, "step": meta["step"], "plan_sha256": meta["plan_sha256"], "arm": meta["arm"]})
    touched = sorted({n for v in deltas.values() if v for n in v[0]})
    orig = {n: params[n].detach().clone() for n in touched}
    vcache, records, not_done, stopped = {}, [], [], None
    t0 = time.time()
    for name, _ in systems:
        for n in touched:
            params[n].copy_(orig[n])
        if deltas[name] is not None:
            for n, t in deltas[name][0].items():
                params[n].add_(t.to(params[n].device, params[n].dtype))
        for cond in conds:
            todo = [it for it in items if cond in it["voices"] and (cond not in cond_roles or it["role"] in cond_roles[cond])]
            done = 0
            for it in todo:
                if time.time() - T0 > budget:
                    stopped = "generation budget reached"
                    not_done.append({"system": name, "cond": cond, "n_items": len(todo) - done}); break
                vp = it["voices"][cond]
                if vp not in vcache:
                    vcache[vp] = tts.voice_latents(str(vp))
                for seed in seeds:
                    st = time.time()
                    tap.n, tap.t = FLOOR.get(name, 0), 0
                    wave = tts.generate([(it["ipa"], vcache[vp])], seed=seed)[0]
                    x = np.asarray(wave.detach().cpu() if hasattr(wave, "detach") else wave, dtype="float32").reshape(-1)
                    rel = f"wav/{name}__{cond}__{it['id']}__s{seed}.wav"
                    sf.write(out / rel, x, tts.sr)
                    frames = int(round(len(x) / tts.samples_per_frame))
                    rec = {"condition": f"{name}@{it['role']}" if cond == "host" else f"{name}@{it['role']}~{cond}", "model": name, "role": it["role"],
                           "filename": it.get("filename", it["id"]), "language": it["language"], "speaker": it.get("speaker", ""),
                           "ipa": it["ipa"], "seed": seed, "file": rel, "frames": frames, "hit_max_frames": frames >= tts.max_frames,
                           "duration_s": len(x) / tts.sr, "elapsed_s": round(time.time() - st, 3),
                           "system": f"{name}+table", "condition_h1": cond, "text_id": it["id"], "voice": str(vp), "tag": None, "voice_cond": cond, "eos_floor": FLOOR.get(name, 0)}
                    if "target" in it:
                        rec["target"] = it["target"]
                    records.append(rec)
                done += 1
                if len(records) % 100 == 0:
                    print(name, cond, done, len(todo), "records", len(records), "s", round(time.time() - t0), flush=True)
            print("phase done", name, cond, done, "/", len(todo), round(time.time() - t0), flush=True)
            if stopped:
                break
        if stopped:
            break
    for n in touched:
        params[n].copy_(orig[n])
    refs = {}
    for it in items:
        if it.get("audio"):
            refs[it.get("filename", it["id"])] = {"filename": it.get("filename", it["id"]), "language": it["language"], "ipa": it["ipa"], "audio": it["audio"],
                                                  **({"target": it["target"]} if "target" in it else {})}
    res = {"status": "COMPLETE" if not stopped else "INCOMPLETE", "schema": "upb-acquisition-free-running/1+u7", "effective_config": effective,
           "serving_defaults": dict(serving.DEFAULTS), "base_model_sha256": "08d0698a0efceeceef8d2563b42d1f01b7c16438d358624cb2de9e7550840d7e",
           "items": str(items_p), "models": {n: (None if v is None else v[1]) for n, v in deltas.items()}, "seeds": seeds, "conds": conds,
           "eos_floor": FLOOR, "generator": "regression/weekend_dgx2/wk_gen.py (u7_gen.py + WK_FLOOR)", "stopped": stopped, "not_generated": not_done, "generation_s": round(time.time() - t0, 1), "references": list(refs.values()), "records": records}
    (out / "results.json").write_text(json.dumps(res, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("DONE", len(records), "stopped", stopped, "s", round(time.time() - t0))


if __name__ == "__main__":
    main()
