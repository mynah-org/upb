#!/usr/bin/env python3
"""Tamil near-empty outputs after adaptation: EOS calibration or acoustic failure? (worker B, 2026-12-04)

Generation through the SAME serving decoder and the same item / prompt / seed construction as
p4_acquisition/generate_acquisition.py (its modules are imported; the item loop is the same code), with one change:
the EOS head `flow_lm.out_eos` is wrapped by a tap that (a) records the head's logit at every decoder step and
(b) for the first N steps of an utterance replaces it by -1e4 (no stop possible). The noise draws do not depend on
the EOS decision, so an utterance whose head does not fire in the first N steps is bit-identical to N = 0 (harness
check). The head weights are NOT changed. Fact established on CPU before this run: the adapter deltas (B9 / B11
lora) do not contain `out_eos` (trainer freezes every non-LoRA, non-table parameter), so "original Mixed23 head vs
adapted head" is the same head; that arm is not run.

Conditions: base N0; lora4000 (B11 4000) N0 / N10; lora1500 (B9 1500) N0 / N10 on all items; on the short subset
(failing + short Tamil controls) also lora4000 N5 / N20, lora1500 N5, lora500 N0 / N10, replay1500 N0 / N10.
Recogniser scoring follows in the job (bin/score_recognition.py, reference model base); Tamil probes are scored
afterwards on CPU (regression/ssl_probe_score.py, probes regression/ta_acq/ssl_probe_v2).

PRE-REGISTERED READING RULE (written before any run of this script; analysis in analyse.py implements it):
  Primary set F = (item, seed, model) triples with model in {lora1500, lora4000} that were EMPTY (no recognised phone)
  in the original B9 / B11 evaluation AND are reproduced empty at N0 here (unreproduced triples are dropped and
  counted; if fewer than 4 reproduce -> INCONCLUSIVE).
  Threshold T = 90th percentile of the PER of the SAME model at N0 on its non-empty short Tamil control pairs
  (group short_ctl, <= 16 reference phones), pooled over lora1500 / lora4000; floor 0.35, ceiling 0.80.
  A triple is RECOVERED at N = 10 if its hypothesis is non-empty, it kept >= 6 frames and PER <= T.
  It is GARBAGE / SILENCE at N = 10 if the hypothesis is empty or PER > 0.80.
  Harness validity: >= 95 % of the control pairs (all groups except failing) whose N0 output is longer than 10
  frames must have identical frame counts at N0 and N10 for the same model; N0 frames of base / lora4000 must match
  the original B11 records on >= 95 % of pairs. If not -> INCONCLUSIVE (harness).
  AMENDMENT (before any full run, after a 2-generation CPU smoke only): the test runs on CPU (cpu.sh, 6 threads) because
  the worker-B GPU queue is blocked for hours; CPU numerics may diverge from the GPU evaluation, so the B11-parity
  criterion is REPORTED, not required. Harness validity on CPU = the N10-vs-N0 identity criterion above AND at
  least 4 triples of F reproduce empty at N0 (both were already required).
  Verdict:
    EOS_CALIBRATION if >= 70 % of F is RECOVERED at N = 10 (and harness valid);
    ACOUSTIC        if <= 30 % of F is RECOVERED at N = 10 and >= 50 % of F is GARBAGE / SILENCE;
    INCONCLUSIVE    otherwise.
  N = 5 / 20, lora500 and replay1500 are secondary (reported, never decide). Tamil recogniser and probes are
  uncalibrated for this purpose -> every content statement is EXPLORATORY; contrast check (probe rate on recovered
  twin pairs vs the same model's other twin pairs) is reported, not part of the verdict. No listening.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

S = Path.home() / "fable-upb-staging"
sys.path.insert(0, str(S / "fable-experiments"))

import numpy as np  # noqa: E402

from upb_iface import acq, edits  # noqa: E402
from upb_iface.data import assign_prompts, file_sha256, read_manifest  # noqa: E402
from p4_acquisition import generate_acquisition as ga  # noqa: E402,F401  (reused: ROLES and module contract)

RUNS = Path.home() / "upb-remote-evacuation-20261129/worker-runtime/dgx2/runs"
DELTAS = {"lora4000": RUNS / "B11-ta3-lora4000-20261204T031320Z/train/delta_004000.safetensors",
          "lora1500": RUNS / "B9-ta3-lora-20261203T214514Z/train/delta_001500.safetensors",
          "lora500": RUNS / "B9-ta3-lora-20261203T214514Z/train/delta_000500.safetensors",
          "replay1500": RUNS / "B9-ta3-replay_only-20261203T220001Z/train/delta_001500.safetensors"}
ALL, SHORT = "all", "short"
CONDITIONS = [("base", 0, ALL), ("lora4000", 0, ALL), ("lora4000", 10, ALL), ("lora4000", 5, SHORT),
              ("lora4000", 20, SHORT), ("lora1500", 0, ALL), ("lora1500", 10, ALL), ("lora1500", 5, SHORT),
              ("lora500", 0, SHORT), ("lora500", 10, SHORT), ("replay1500", 0, SHORT), ("replay1500", 10, SHORT)]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--pocket-root", type=Path, required=True)
    ap.add_argument("--phoneme-root", type=Path, required=True)
    ap.add_argument("--plan", type=Path, required=True)
    ap.add_argument("--eval-manifest", type=Path, required=True)
    ap.add_argument("--items", type=Path, required=True)
    ap.add_argument("--n-bins", type=int, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--preflight", action="store_true", help="one failing pair, base + lora4000 N0 only")
    args = ap.parse_args()
    sys.path.insert(0, str(args.phoneme_root)); sys.path.insert(0, str(args.pocket_root))
    import torch
    from hybrid.tts.phonemes import batch as serving
    import safetensors.torch
    import soundfile as sf

    sel = json.loads(args.items.read_text())
    want = {(i["role"], i["filename"]): i for i in sel["items"]}
    seeds = sel["seeds"]
    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    plan_sha, model_sha = file_sha256(args.plan), file_sha256(args.model_dir / "model.safetensors")
    tts = serving.PhonemeBatchTTS.load(args.model_dir, device=args.device, tokenizer=str(args.model_dir / "tokenizer.json"),
                                       n_bins=args.n_bins)
    effective = {k: getattr(tts, k) for k in ("temp", "cfg", "eos_threshold", "eos_countdown", "n_steps", "max_frames", "voice_sec")}
    rows = read_manifest(args.eval_manifest, 0, [])
    rows, _ = assign_prompts(rows, rows, 20261201)
    by_name = {r["filename"]: r for r in rows}

    # items: identical construction to generate_acquisition.py (role order, target fields, prompts)
    items = []
    for role in ga.ROLES:
        for it in plan["roles"].get(role, []):
            if (role, it["filename"]) not in want:
                continue
            row = by_name.get(it["filename"])
            if row is None:
                continue
            item = {"role": role, "filename": it["filename"], "language": it["language"], "speaker": it["speaker"],
                    "ipa": it["text"], "prompt_audio": row["prompt_audio"], "audio": row["audio"],
                    "group": want[(role, it["filename"])]["group"]}
            if role != "eval_replay" and it.get("phone_index") is not None:
                w = edits.base_phone(it["true_symbol"])
                other = plan["spec"]["twin"] if it["true_symbol"] == plan["spec"]["target"] else plan["spec"]["target"]
                av = edits.base_phone(other)
                if w and av and w != av:
                    item["target"] = {"ref_index": it["phone_index"], "want": w, "avoid": av}
            items.append(item)
    missing = len(want) - len(items)
    conditions = CONDITIONS
    if args.preflight:
        items = [x for x in items if x["filename"] == "taf_06796_00019711287"][:1]
        conditions = [("base", 0, ALL), ("lora4000", 0, ALL)]
        seeds = [12]

    fl = tts.flow
    orig_head = fl.out_eos

    class Tap(torch.nn.Module):
        def __init__(self, head):
            super().__init__()
            self.head, self.n, self.t, self.log = head, 0, 0, []

        def forward(self, z):
            logit = self.head(z)
            self.log.append(float(logit.reshape(-1)[0]))
            if self.t < self.n:
                logit = torch.full_like(logit, -1e4)
            self.t += 1
            return logit

    tap = Tap(orig_head)
    head_sha = {k: float(v.double().sum()) for k, v in orig_head.state_dict().items()}
    fl.out_eos = tap
    wav_root = args.out / "wav"; wav_root.mkdir(parents=True, exist_ok=True)
    records, logits = [], []
    t0 = time.time()
    loaded = {}
    try:
        for name in dict.fromkeys(c[0] for c in conditions):
            delta = None
            if name != "base":
                p = DELTAS[name]
                meta = json.loads(p.with_suffix(".json").read_text())
                if meta["base_model_sha256"] != model_sha or meta["plan_sha256"] != plan_sha:
                    raise SystemExit(f"delta {name} belongs to another base model or plan")
                delta = safetensors.torch.load_file(str(p))
                if any("out_eos" in k for k in delta):
                    raise SystemExit("delta contains out_eos: the 'same head' premise is false, stop")
                acq.apply_delta(fl, delta, +1.0)
                loaded[name] = {"path": str(p), "arm": meta["arm"], "step": meta["step"]}
            try:
                for (cname, N, subset) in [c for c in conditions if c[0] == name]:
                    tag = cname if N == 0 else f"{cname}_n{N}"
                    for it in items:
                        if subset == SHORT and it["group"] not in ("failing", "short_ctl"):
                            continue
                        voice = tts.voice_latents(str(it["prompt_audio"]))
                        for seed in seeds:
                            tap.n, tap.t, tap.log = N, 0, []
                            started = time.time()
                            wave = tts.generate([(it["ipa"], voice)], seed=int(seed))[0]
                            frames = int(round(len(wave) / tts.samples_per_frame))
                            rel = f"wav/{tag}__{it['role']}__{it['filename']}__s{seed}.wav"
                            sf.write(args.out / rel, np.asarray(wave, dtype="float32"), tts.sr)
                            rec = {"condition": f"{tag}@{it['role']}", "model": tag, "base_model": cname, "suppress_n": N,
                                   "role": it["role"], "filename": it["filename"], "language": it["language"],
                                   "speaker": it["speaker"], "ipa": it["ipa"], "seed": int(seed), "file": rel,
                                   "frames": frames, "hit_max_frames": frames >= tts.max_frames,
                                   "duration_s": len(wave) / tts.sr, "elapsed_s": time.time() - started, "group": it["group"]}
                            if "target" in it:
                                rec["target"] = it["target"]
                            records.append(rec)
                            logits.append({"model": tag, "role": it["role"], "filename": it["filename"], "seed": int(seed),
                                           "frames": frames, "logits": [round(x, 4) for x in tap.log[:60]],
                                           "first_fire": next((i for i, x in enumerate(tap.log) if x > tts.eos_threshold), None)})
            finally:
                if delta is not None:
                    acq.apply_delta(fl, delta, -1.0)
    finally:
        fl.out_eos = orig_head
    refs = {it["filename"]: {"filename": it["filename"], "language": it["language"], "ipa": it["ipa"], "audio": it["audio"],
                             **({"target": it["target"]} if "target" in it else {})} for it in items}
    out = {"status": "COMPLETE", "schema": "upb-acquisition-free-running/1", "effective_config": effective,
           "serving_defaults": dict(serving.DEFAULTS), "base_model_sha256": model_sha, "plan_sha256": plan_sha,
           "models": {"base": {}, **loaded}, "seeds": seeds, "references": list(refs.values()), "records": records,
           "eos_head_param_sums": head_sha, "items_missing": missing, "gen_seconds": time.time() - t0}
    (args.out / "results.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    with open(args.out / "eos_logits.jsonl", "w") as f:
        for x in logits:
            f.write(json.dumps(x) + "\n")
    print(json.dumps({"status": "COMPLETE", "records": len(records), "items": len(items), "missing": missing,
                      "gen_seconds": round(time.time() - t0, 1)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
