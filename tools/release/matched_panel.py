#!/usr/bin/env python3
"""Matched comparison of the release candidate with the earlier models on ONE panel (GPU, generation only).

The same items, IPA strings, voice prompts, seeds, guidance and frame cap go through three systems:
  mixed23   the published Mixed23 backbone reading the IPA through its own tokenizer
  g0        the published UPB generation 0: encoder `upb-23` driving the frozen Mixed23 backbone
  g1        the release candidate through the STANDALONE loader (inference/upb_tts.py)
Items and prompts are taken from an evaluator generation directory of the panel (its eval_manifest.jsonl and the
seeds of its records). Each system gets OUT/<system>/ with results.json, eval_manifest.jsonl and wav/ in the
evaluator's layout, so the campaign's recognition stage scores the three directories the same way. Wall time per
system is recorded. Known limit (independent review, 2026-12-13): the systems share one process, so modules a
baseline imported first (its Pocket TTS code) are the ones the third system uses too; the loader's own parity with
the evaluator is tested separately by inference/parity_check.py in a process of its own. Peak GPU memory per system
is only meaningful since the models of the previous system are released before the next is loaded. The baselines use the pinned phoneme serving tree (--phoneme-root) as their published scripts
do; g1 uses only the loader.
usage: matched_panel.py ITEMS_GEN_DIR MIXED23_DIR G0_RELEASE_DIR RELEASE FOUNDATION OUT --phoneme-root DIR --pocket-deps DIR [--systems a,b] [--max-frames 240]"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch


def main() -> int:
    ap = argparse.ArgumentParser()
    for n in ("items", "mixed23", "g0_release", "release", "foundation", "out"):
        ap.add_argument(n, type=Path)
    ap.add_argument("--phoneme-root", type=Path, required=True); ap.add_argument("--pocket-deps", type=Path, required=True)
    ap.add_argument("--systems", default="mixed23,g0,g1"); ap.add_argument("--max-frames", type=int, default=240)
    ap.add_argument("--cfg", type=float, default=2.0); ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)                    # a system whose results exist is kept, never regenerated
    rows = [json.loads(x) for x in (a.items / "eval_manifest.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    src = json.loads((a.items / "results.json").read_text())
    seeds = sorted({int(r["seed"]) for r in src["records"]})
    if a.limit:
        rows = rows[:a.limit]
    sys.path[:0] = [str(a.pocket_deps)]
    import importlib.util                                       # by path: generation 0's release holds a script of the same name
    _spec = importlib.util.spec_from_file_location("upb_g1_loader", str(Path(__file__).resolve().parents[2] / "inference" / "upb_tts.py"))
    _loader = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(_loader)
    torch.set_grad_enabled(False)
    report = {"schema": "upb-matched-panel/1", "items": len(rows), "seeds": seeds, "cfg": a.cfg, "max_frames": a.max_frames, "systems": {}}
    kw = dict(temp=0.3, cfg=a.cfg, eos_threshold=-1.0, eos_countdown=1, n_steps=1, max_frames=a.max_frames, voice_sec=5.0)
    import gc
    tts = base = cpe = None
    for name in a.systems.split(","):
        tts = base = cpe = None                                # the previous system's models must leave the GPU before the
        gc.collect(); torch.cuda.empty_cache()                 # next one is measured (locals().pop() does nothing in a function)
        d = a.out / name
        if (d / "results.json").exists():
            print(json.dumps({name: "kept (results exist)"}), flush=True); continue
        (d / "wav").mkdir(parents=True, exist_ok=True)
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        if name == "g1":
            tts = _loader.UPBTTS.load(a.release, a.foundation, device="cuda")
            known = set(tts.languages)

            def gen(row, seed):
                lang = row["language"] if row["language"] in known else None
                w, info = tts.synthesize(row["ipa"], tts.voice(row["prompt_audio"]), lang, cfg=a.cfg, seed=seed, max_frames=a.max_frames)
                return w, info["hit_max_frames"], lang
            sr = tts.sr
        else:
            sys.path[:0] = [str(a.phoneme_root), str(a.g0_release)]
            from hybrid.tts.phonemes import batch as serving
            base = serving.PhonemeBatchTTS.load(a.mixed23, device="cuda", tokenizer=str(a.mixed23 / "tokenizer.json"), n_bins=4006, **kw)
            sr = base.sr
            if name == "mixed23":
                def gen(row, seed):
                    w = base.generate([(row["ipa"], base.voice_latents(row["prompt_audio"]))], seed=seed)[0]
                    return w, int(round(len(w) / base.samples_per_frame)) >= a.max_frames, row["language"]
            elif name == "g0":
                import safetensors.torch
                from upb_encoder.encoder import CPEConfig, ContextualPhoneticEncoder
                from upb_encoder.serving_bridge import generate_with_cpe
                enc_dir = a.g0_release / "encoders" / "upb-23"
                ccfg = CPEConfig.from_json(json.loads((enc_dir / "cpe_config.json").read_text(encoding="utf-8")))
                cpe = ContextualPhoneticEncoder.from_export(ccfg, safetensors.torch.load_file(str(enc_dir / "cpe_checkpoint.safetensors"))).to("cuda").eval()
                g0_langs = set(ccfg.languages)

                def gen(row, seed):
                    lang = row["language"] if row["language"] in g0_langs else None
                    o = generate_with_cpe(base.flow, cpe, row["ipa"], base.voice_latents(row["prompt_audio"]), language=lang, mimi=base.mimi, cfg=a.cfg, temp=0.3,
                                          eos_threshold=-1.0, eos_countdown=1, n_steps=1, max_frames=a.max_frames, seed=seed)
                    return o["waveform"], bool(o["hit_max_frames"]), lang
            else:
                print(f"unknown system {name}", file=sys.stderr); return 2
        records, t0, audio_s = [], time.perf_counter(), 0.0
        for row in rows:
            for seed in seeds:
                w, capped, lang = gen(row, seed)
                rel = f"wav/upb_true_cfg{a.cfg:g}__{row['filename']}__s{seed}.wav"
                sf.write(d / rel, np.asarray(w, dtype="float32"), sr)
                dur = len(w) / sr; audio_s += dur
                records.append({"condition": f"upb_true_cfg{a.cfg:g}", "filename": row["filename"], "language": row["language"], "speaker": None if row.get("speaker") is None else str(row["speaker"]), "ipa": row["ipa"],
                                "seed": seed, "wav_file": rel, "frames": int(round(dur * 12.5)), "duration_s": dur, "duration_ratio": (dur / float(row["duration"])) if row.get("duration") else None,
                                "hit_max_frames": bool(capped), "prompt_policy": row.get("prompt_policy"), "requested_lang": lang, "system": name})
        wall = time.perf_counter() - t0
        (d / "eval_manifest.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        (d / "results.json").write_text(json.dumps({"status": "COMPLETE", "system": name, "effective_config": {"cfg": [a.cfg], "seeds": seeds, "temp": 0.3, "eos_threshold": -1.0,
                                        "eos_countdown": 1, "max_frames": a.max_frames, "voice_sec": 5.0, "n_steps": 1}, "records": records}, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        report["systems"][name] = {"generations": len(records), "at_the_cap": sum(r["hit_max_frames"] for r in records), "audio_seconds": audio_s, "wall_seconds": wall,
                                   "real_time_factor_incl_voice_encoding": wall / audio_s if audio_s else None, "peak_gpu_memory_gib": torch.cuda.max_memory_allocated() / 2 ** 30}
        print(json.dumps({name: report["systems"][name]}), flush=True)
    report["status"] = "COMPLETE"
    (a.out / f"matched_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}.json").write_text(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
