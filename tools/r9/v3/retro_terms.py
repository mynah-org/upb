#!/usr/bin/env python3
"""Retrospective dev losses of existing checkpoints under ONE fixed loss weight, matched examples and common
random numbers (evaluation only; no checkpoint is modified).

Why: the losses logged by the revision-2 trainers include a learned weight that drifts with the number of
joint-scope steps, so they cannot be compared across runs. Here every checkpoint is scored with the constant
reference weight (objective3.REFERENCE_LOGVAR), on the same rows, with the same noise, flow times and (eval mode)
no dropout: per-dimension flow_diag and flow_distill errors and the EOS loss, for the donor dev rows and for the
replay dev rows by language. The donor language id is used when the checkpoint knows it, the null language
otherwise (recorded per row group).

These are teacher-forced losses: they describe the fit of the objective, not free-running quality. They do not
replace recognition, probe or listening results.

usage: retro_terms.py OUT.json --donor-dev M.jsonl --replay-dev M.jsonl --model-dir D --pocket-root P
                      LABEL=CHECKPOINT[@raw|@ema] [...]"""
from __future__ import annotations

import argparse
import json
import sys
from functools import partial
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from upbn import objective3 as O  # noqa: E402
from upbn import train as T  # noqa: E402
from upbn.acquire3 import eval_terms  # noqa: E402
from upbn.encoder import build_encoder  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--donor-dev", type=Path, required=True)
    p.add_argument("--donor-language", default="kab")
    p.add_argument("--replay-dev", type=Path, required=True)
    p.add_argument("--replay-languages", default="en,it,hi,xh,yo,sw,cs")
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument("--pocket-root", type=Path, required=True)
    p.add_argument("--max-donor-rows", type=int, default=200)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--seed", type=int, default=20261209)
    p.add_argument("--eval-seed", type=int, default=424242)
    p.add_argument("--device", default="cuda")
    p.add_argument("checkpoints", nargs="+")
    a = p.parse_args()
    if a.out.exists():
        raise SystemExit(f"refusing to overwrite {a.out}")
    device = torch.device(a.device)
    sys.path.insert(0, str(T.CPE_ROOT / "bin")); sys.path.insert(0, str(T.CPE_ROOT))
    from train_cpe_distill import assign_independent_prompts, cache_audio_rows, read_manifest

    model, mimi = T.make_model(a.model_dir, a.pocket_root, a.batch_size, device)
    base_sha = T.sha256(a.model_dir / "model.safetensors")
    from pocket_tts.data.audio_utils import convert_audio
    cache = partial(cache_audio_rows, mimi=mimi, tokenizer=model.flow_lm.conditioner.tokenizer, convert_audio=convert_audio,
                    device=device, max_s=20.0, prompt_s=5.0)
    langs = {x.strip() for x in a.replay_languages.split(",") if x.strip()}
    donor_raw = [r for r in read_manifest(a.donor_dev, 0, []) if str(r.get("language")) == a.donor_language]
    replay_raw = T.filtered(read_manifest(a.replay_dev, 0, []), langs)
    donor_raw, _ = assign_independent_prompts(donor_raw, donor_raw, a.seed + 1)     # the acquisition trainer's seeds
    replay_raw, _ = assign_independent_prompts(replay_raw, replay_raw, a.seed + 3)
    donor, _ = cache(donor_raw[:a.max_donor_rows])
    replay, _ = cache(replay_raw)
    groups = {"donor": donor, "replay": replay}
    for lg in sorted({str(r.get("language")) for r in replay}):
        groups[f"replay:{lg}"] = [r for r in replay if str(r.get("language")) == lg]

    results = {}
    for spec in a.checkpoints:
        label, _, rest = spec.partition("=")
        path, _, weights = rest.partition("@")
        weights = weights or "raw"
        if weights not in ("raw", "ema"):
            raise SystemExit(f"{label}: weights must be raw or ema, got {weights!r}")
        ck = torch.load(path, map_location="cpu", weights_only=False)
        if ck["config"].get("model_sha256") != base_sha:
            raise SystemExit(f"{label}: different base model")
        model_state, cpe_state = dict(ck["model"]), dict(ck["cpe"])
        if weights == "ema":
            if not ck.get("ema"):
                raise SystemExit(f"{label}: the checkpoint has no EMA")
            for k, t in ck["ema"].items():
                group, name = k.split(".", 1)
                tgt = model_state if group == "model" else cpe_state
                tgt[name] = t.detach().cpu().to(tgt[name].dtype)
        stored = max(float(v.abs().max()) for k, v in model_state.items() if ".w_s_t." in k or k.startswith("flow.w_s_t."))
        model.load_state_dict(model_state, strict=True)       # the fixed-weight module keeps the same keys
        O.fix_flow_weight(model)
        enc = build_encoder(ck["cpe_config"], cpe_state).to(device)
        known = a.donor_language in enc.cfg.languages
        unknown_rows = 0
        for it in donor + replay:
            pk = enc.featurize_texts([it["ipa"]], [it.get("language")], device=torch.device("cpu"), unknown_language="null")
            n = int(pk["lengths"][0])
            unknown_rows += int(pk["stats"]["unknown_language_rows"])
            it["pack"] = {"features": pk["features"][0, :n], "seg_ids": pk["seg_ids"][0, :n], "lang_id": int(pk["lang_ids"][0])}
        rec = {"checkpoint": path, "sha256": T.sha256(Path(path)), "weights": weights, "step": int(ck["step"]),
               "arm": ck["cpe_config"]["arm"], "donor_language_known": known, "rows_with_null_language": unknown_rows,
               "stored_loss_weight_abs_max": stored, "reference_logvar": O.REFERENCE_LOGVAR, "terms": {}}
        for i, (name, items) in enumerate(groups.items()):
            rec["terms"][name] = eval_terms(model, enc, items, a.batch_size, device, a.eval_seed + i)
        results[label] = rec
        print(label, weights, "stored weight", round(stored, 4), {g: {k: round(v, 4) for k, v in t.items() if k in ("flow_diag", "flow_distill", "eos")}
                                                               for g, t in rec["terms"].items() if g in ("donor", "replay")}, flush=True)
        del ck, enc
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps({"schema": "upb-retro-terms/1", "status": "COMPLETE", "base_model_sha256": base_sha,
                                 "config": {k: str(v) for k, v in vars(a).items() if k != "checkpoints"},
                                 "results": results}, ensure_ascii=False, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
