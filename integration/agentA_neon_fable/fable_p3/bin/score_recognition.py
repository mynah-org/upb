#!/usr/bin/env python3
"""Free phone recognition of generated audio: phone error rate against the requested IPA.

No forced alignment and no duration measure. A CTC phone recogniser (wav2vec2 with an espeak
phone vocabulary) transcribes each file greedily; reference and hypothesis are both reduced to
base-phone strings (``upb_iface.ipa.phone_string``) and compared by edit distance.

Validity gate: the same recogniser is run on the real recordings of the same rows. If its error
rate on real speech exceeds ``--max-real-per`` for a language, the scores of that language are
reported as INVALID, not as model results.

Works on the manifest of generate_free_running.py and of contrastive_guidance.py.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from upb_iface.ipa import phone_string  # noqa: E402
from upb_iface.metrics import align, bootstrap_ci, edit_distance, error_rate, paired_bootstrap_delta, realised_at  # noqa: E402


def focus_recall(items: list[dict], focus: set[str]) -> dict:
    """How often a reference phone is recognised as itself, for the focus phones and for all others."""
    hit = {"focus": 0, "other": 0}
    total = {"focus": 0, "other": 0}
    for s in items:
        for r, h in align(s["ref"], s["hyp"]):
            if r is None or r == "ː":
                continue
            kind = "focus" if r in focus else "other"
            total[kind] += 1
            hit[kind] += r == h
    return {f"{k}_recall": (hit[k] / total[k] if total[k] else None) for k in hit} | {"focus_tokens": total["focus"]}


def load_recogniser(model_dir: Path, device: str):
    import torch
    from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2ForCTC

    extractor = Wav2Vec2FeatureExtractor.from_pretrained(model_dir)
    vocab = json.loads((model_dir / "vocab.json").read_text(encoding="utf-8"))
    id_to_token = {int(v): k for k, v in vocab.items()}
    blank = int(vocab["<pad>"])
    model = Wav2Vec2ForCTC.from_pretrained(model_dir).to(device).eval()

    def transcribe(path: Path) -> list[str]:
        import soundfile as sf
        from scipy.signal import resample_poly
        x, sr = sf.read(str(path), dtype="float32", always_2d=True)
        x = x.mean(1)
        if sr != 16000:
            x = resample_poly(x, 16000, sr).astype("float32")
        if x.size < 400:
            return []
        with torch.no_grad():
            inp = extractor(x, sampling_rate=16000, return_tensors="pt").input_values.to(device)
            ids = model(inp).logits[0].argmax(-1).tolist()
        out, prev = [], blank
        for i in ids:
            if i != prev and i != blank:
                token = id_to_token[i]
                if not token.startswith("<") and token != "|":
                    out.append(token)
            prev = i
        return phone_string("".join(out))

    return transcribe


def summarise(pairs: list[tuple[list[str], list[str]]]) -> dict:
    per_utt = [edit_distance(r, h) / max(1, len(r)) for r, h in pairs]
    lo, hi = bootstrap_ci(per_utt)
    return {"per": error_rate(pairs), "mean_utterance_per": sum(per_utt) / max(1, len(per_utt)),
            "ci95_utterance_per": [lo, hi], "utterances": len(pairs)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, required=True, help="results.json of a generation run")
    ap.add_argument("--ctc-model-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--max-real-per", type=float, default=0.25)
    ap.add_argument("--reference-condition", default="base_original")
    ap.add_argument("--focus", action="append", default=[], help="base phone to report separately, e.g. ɡ (repeatable)")
    args = ap.parse_args()
    run = json.loads(args.results.read_text(encoding="utf-8"))
    root = args.results.parent
    transcribe = load_recogniser(args.ctc_model_dir, args.device)

    real: dict[str, list] = defaultdict(list)
    for ref in run.get("references", []):
        real[ref["language"]].append((phone_string(ref["ipa"]), transcribe(Path(ref["audio"]))))
    floor = {lang: summarise(pairs) for lang, pairs in real.items()}
    valid = {lang: s["per"] <= args.max_real_per for lang, s in floor.items()}

    scored = []
    for rec in run["records"]:
        hyp = transcribe(root / rec["file"])
        ref = phone_string(rec["ipa"])
        item = {**{k: rec[k] for k in ("condition", "filename", "language", "seed")},
                "ref": ref, "hyp": hyp, "edits": edit_distance(ref, hyp), "ref_len": len(ref),
                "frames": rec.get("frames"), "hit_max_frames": rec.get("hit_max_frames", False)}
        target = rec.get("target")  # {"ref_index": int, "want": str, "avoid": str} from contrast experiments
        if target:
            got = realised_at(ref, hyp, target["ref_index"])
            item.update(target=target, realised=got, realised_want=got == target["want"],
                        realised_avoid=got == target.get("avoid"))
        scored.append(item)

    groups: dict[tuple, list] = defaultdict(list)
    for s in scored:
        groups[(s["condition"], s["language"])].append(s)
    table = {}
    for (cond, lang), items in sorted(groups.items()):
        entry = summarise([(s["ref"], s["hyp"]) for s in items])
        entry["hit_max_frames_rate"] = sum(s["hit_max_frames"] for s in items) / len(items)
        entry["valid"] = valid.get(lang, False)
        if args.focus:
            entry.update(focus_recall(items, set(args.focus)))
        with_target = [s for s in items if "target" in s]
        if with_target:
            entry["target_realised_rate"] = sum(s["realised_want"] for s in with_target) / len(with_target)
            entry["target_avoid_rate"] = sum(s["realised_avoid"] for s in with_target) / len(with_target)
            entry["target_items"] = len(with_target)
        table[f"{cond}|{lang}"] = entry

    # paired deltas against the reference condition, per (filename, seed)
    index = {(s["condition"], s["filename"], s["seed"]): s["edits"] / max(1, s["ref_len"]) for s in scored}
    deltas = {}
    for cond in sorted({s["condition"] for s in scored} - {args.reference_condition}):
        a, b = [], []
        for (c, fn, seed), v in index.items():
            if c == cond and (args.reference_condition, fn, seed) in index:
                a.append(v)
                b.append(index[(args.reference_condition, fn, seed)])
        if a:
            deltas[f"{cond} - {args.reference_condition}"] = paired_bootstrap_delta(a, b)

    out = {"status": "COMPLETE" if all(valid.values()) and valid else "INVALID_EVALUATOR",
           "recogniser": str(args.ctc_model_dir), "real_speech_floor": floor, "max_real_per": args.max_real_per,
           "valid_languages": valid, "by_condition_language": table, "paired_per_delta": deltas,
           "effective_config": run.get("effective_config"), "source": str(args.results), "items": scored,
           "interpretation": "Phone error rate from free recognition. It measures whether the requested phone "
                             "sequence is recoverable, not naturalness, timing or voice similarity."}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("status", "real_speech_floor", "valid_languages", "by_condition_language",
                                          "paired_per_delta")}, ensure_ascii=False, indent=2))
    return 0 if out["status"] == "COMPLETE" else 3


if __name__ == "__main__":
    raise SystemExit(main())
