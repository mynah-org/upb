#!/usr/bin/env python3
"""Free-running generation through the serving decoder (hybrid.tts.phonemes.batch.PhonemeBatchTTS).

Conditions (each row x seed is generated once per condition with the same seed and prompt):
  base_original     pretrained model, tokenizer ids                    the reference
  init_compact      pretrained model + the *initialised* interface, compact ids   zero-training reference
  student_original  trained interface, tokenizer ids                   retention of the old interface
  student_compact   trained interface, compact ids                     the migration result

``init_compact`` needs ``--init-checkpoint`` (step_000000 of a run with the same contract);
the student conditions need ``--checkpoint``. Without either, only ``base_original`` runs.

The decoder configuration is taken from the serving defaults unless a flag overrides it, and the
values actually in effect are read back from the sampler and written to the manifest.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from upb_iface import torch_core as tc  # noqa: E402
from upb_iface.data import assign_prompts, file_sha256, read_manifest  # noqa: E402
from upb_iface.vocab import ContractError, InterfaceVocab  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--pocket-root", type=Path, required=True)
    ap.add_argument("--phoneme-root", type=Path, required=True, help="repository root that contains hybrid/tts/phonemes")
    ap.add_argument("--manifest", type=Path, required=True, help="held-out rows (speakers unseen in training)")
    ap.add_argument("--path-map", action="append", default=[])
    ap.add_argument("--contract", type=Path, required=True)
    ap.add_argument("--checkpoint", type=Path)
    ap.add_argument("--init-checkpoint", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seed", type=int, action="append")
    ap.add_argument("--lang-token", action="store_true")
    ap.add_argument("--wrong-language", action="append", default=[], help="A=B: give rows of language A the token of B")
    ap.add_argument("--n-bins", type=int, default=0, help="0: take it from the contract")
    for name in ("temp", "cfg", "eos_threshold"):
        ap.add_argument(f"--{name.replace('_', '-')}", type=float)
    for name in ("eos_countdown", "n_steps", "max_frames"):
        ap.add_argument(f"--{name.replace('_', '-')}", type=int)
    ap.add_argument("--voice-sec", type=float)
    args = ap.parse_args()
    seeds = args.seed or [11, 29, 47]
    path_map = [tuple(x.split("=", 1)) for x in args.path_map]
    wrong = dict(x.split("=", 1) for x in args.wrong_language)

    sys.path.insert(0, str(args.phoneme_root))
    sys.path.insert(0, str(args.pocket_root))
    from hybrid.tts.phonemes import batch as serving

    vocab = InterfaceVocab.from_json(json.loads(args.contract.read_text(encoding="utf-8")))
    if args.lang_token and not vocab.lang_tokens:
        raise ContractError("--lang-token needs a contract with language tokens")
    model_sha = file_sha256(args.model_dir / "model.safetensors")
    overrides = {k: getattr(args, k) for k in ("temp", "cfg", "eos_threshold", "eos_countdown", "n_steps",
                                               "max_frames", "voice_sec") if getattr(args, k) is not None}

    def load(checkpoint: Path | None):
        tts = serving.PhonemeBatchTTS.load(args.model_dir, device="cuda", tokenizer=str(args.model_dir / "tokenizer.json"),
                                           n_bins=args.n_bins or vocab.n_bins, **overrides)
        meta = None
        if checkpoint is not None:
            state, meta = tc.load_checkpoint(checkpoint, vocab, model_sha)
            if meta["lang_token"] != args.lang_token:
                raise ContractError(f"checkpoint lang_token={meta['lang_token']} but --lang-token={args.lang_token}")
            tc.install_state(tts.flow, state, vocab, meta["train_layers"])
        return tts, meta

    models = {"base": load(None)}
    if args.init_checkpoint:
        models["init"] = load(args.init_checkpoint)
        if models["init"][1]["step"] != 0:
            raise ContractError("--init-checkpoint must be a step-0 checkpoint")
    if args.checkpoint:
        models["student"] = load(args.checkpoint)
    tok = models["base"][0].flow.conditioner.tokenizer.tokenizer
    vocab.validate(tok)
    effective = {k: getattr(models["base"][0], k) for k in ("temp", "cfg", "eos_threshold", "eos_countdown",
                                                           "n_steps", "max_frames", "voice_sec")}
    conditions = [("base_original", "base", "original")]
    if "init" in models:
        conditions.append(("init_compact", "init", "compact"))
    if "student" in models:
        conditions.append(("student_compact", "student", "compact"))
        conditions.append(("student_original", "student", "original"))

    rows = read_manifest(args.manifest, args.limit, path_map)
    rows, dropped = assign_prompts(rows, rows, 20261201)
    if not rows:
        raise ContractError("no row has a same-speaker prompt from another utterance")
    for r in rows:
        vocab.compact_ids(r["ipa"])  # fail before generating anything

    def ids_for(row: dict, coding: str) -> torch.Tensor:
        ids = vocab.compact_ids(row["ipa"]) if coding == "compact" else [int(i) for i in tok.encode(row["ipa"]).ids]
        if args.lang_token and coding == "compact":
            lang = wrong.get(row["language"], row["language"])
            ids = vocab.with_language(ids, lang)
        return torch.tensor(ids, dtype=torch.long)

    wav_root = args.out / "wav"
    wav_root.mkdir(parents=True, exist_ok=True)
    import soundfile as sf
    records = []
    for name, key, coding in conditions:
        tts, _ = models[key]
        for row in rows:
            voice = tts.voice_latents(str(row["prompt_audio"]))
            ids = ids_for(row, coding)
            tts.tokens = lambda _ipa, _ids=ids: _ids  # the sampler calls self.tokens(ipa)
            for seed in seeds:
                started = time.time()
                wave = tts.generate([(row["ipa"], voice)], seed=int(seed))[0]
                frames = int(round(len(wave) / tts.samples_per_frame))
                rel = f"wav/{name}__{row['filename']}__s{seed}.wav"
                sf.write(args.out / rel, np.asarray(wave, dtype="float32"), tts.sr)
                records.append({"condition": name, "coding": coding, "filename": row["filename"],
                                "language": row["language"], "speaker": str(row["speaker"]), "ipa": row["ipa"],
                                "prompt_filename": row["prompt_filename"], "seed": int(seed), "file": rel,
                                "token_length": int(ids.numel()), "frames": frames,
                                "duration_s": len(wave) / tts.sr, "hit_max_frames": frames >= tts.max_frames,
                                "elapsed_s": time.time() - started})
        del tts.tokens  # restore the class method
    result = {
        "status": "COMPLETE", "schema": "upb-free-running/1", "decoder": "hybrid.tts.phonemes.batch.PhonemeBatchTTS",
        "effective_config": effective, "config_overrides": overrides, "serving_defaults": dict(serving.DEFAULTS),
        "matches_serving_defaults": all(effective[k] == v for k, v in serving.DEFAULTS.items()),
        "base_model_sha256": model_sha, "contract_sha256": vocab.to_json()["contract_sha256"],
        "checkpoint": str(args.checkpoint) if args.checkpoint else None,
        "checkpoint_meta": {k: models["student"][1][k] for k in ("arm", "embedding", "p_compact", "train_layers", "step")}
        if "student" in models else None,
        "lang_token": args.lang_token, "wrong_language": wrong, "seeds": seeds, "rows": len(rows),
        "dropped_no_prompt": dropped, "conditions": [c[0] for c in conditions],
        "references": [{"filename": r["filename"], "language": r["language"], "ipa": r["ipa"], "audio": r["audio"]}
                       for r in rows],
        "records": records,
    }
    (args.out / "results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": "COMPLETE", "records": len(records), "conditions": result["conditions"],
                      "effective_config": effective}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
