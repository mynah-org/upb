#!/usr/bin/env python3
"""P3a - Teacher-forced counterfactual conditioning: the pretrained model as a phonetic classifier.

For a real utterance whose transcript contains segment A, compare the model under the true
transcript and under the same transcript with that one occurrence replaced by B (and, on
utterances that contain B, the reverse). No sampling, no recogniser, no alignment tool.

Per item
  profile   d[t] = mean_dim (z_true[t] - z_edit[t])^2      where the model distinguishes the two
  locality  share of sum(d) in the best window of --window frames, against the flat-profile chance
  delta     LSD loss(edit) - LSD loss(true) on that window and on the whole utterance,
            with identical noise and time draws for both transcripts, averaged over --draws

Reading
  delta > 0 in both directions  the model reads A and B as different sounds in this language
  delta ~ 0 in both             the two symbols are read alike (label collapse or no knowledge)
  opposite signs                a bias towards one symbol whatever the audio (symbol conflict)

A ``control`` contrast (any gross edit, e.g. a/i) should give large, local, positive values; if it
does not, the run is invalid.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import defaultdict
from functools import partial
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402

from upb_iface import edits  # noqa: E402
from upb_iface import torch_core as tc  # noqa: E402
from upb_iface.data import assign_prompts, file_sha256, read_manifest  # noqa: E402
from upb_iface.ipa import SegmentationConfig  # noqa: E402
from upb_iface.metrics import sign_test_p, window_concentration  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--pocket-root", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, required=True, help="real speech with same-speaker partners")
    ap.add_argument("--path-map", action="append", default=[])
    ap.add_argument("--contrasts", type=Path, required=True,
                    help='JSON list: {"name", "a", "b", "languages": [...], "control": bool}')
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-items", type=int, default=60, help="per contrast, language and direction")
    ap.add_argument("--window", type=int, default=6, help="frames (80 ms each)")
    ap.add_argument("--draws", type=int, default=8)
    ap.add_argument("--max-seconds", type=float, default=20.0)
    ap.add_argument("--prompt-seconds", type=float, default=5.0)
    ap.add_argument("--seed", type=int, default=20261201)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    cfg = SegmentationConfig()
    device = torch.device(args.device)
    contrasts = json.loads(args.contrasts.read_text(encoding="utf-8"))
    rows = read_manifest(args.manifest, 0, [tuple(x.split("=", 1)) for x in args.path_map])
    rows, _ = assign_prompts(rows, rows, args.seed)
    model, mimi, _teacher = tc.build_trainable(args.model_dir, args.pocket_root, 1, device)
    del _teacher
    fl = model.flow_lm
    tok = fl.conditioner.tokenizer.tokenizer
    model.flow.eval()  # both LSD terms on every call

    def z_of(normalized, text, voice):
        ids = [torch.tensor(tok.encode(text).ids, dtype=torch.long)]
        with torch.no_grad():
            return model.backbone_z(fl, normalized, ids, voice, torch.tensor([voice.shape[1]]), cfg_dropout=False)[0]

    def frame_loss(z, target, draw):
        torch.manual_seed(args.seed + draw)  # same noise and same (s, t) draws for both transcripts
        noise = torch.randn_like(target)
        vec, _, _ = model.flow.loss(partial(fl.flow_net, z), noise, target)
        return vec.detach()

    cache: dict[str, tuple] = {}

    def audio_of(row):
        if row["filename"] not in cache:
            wav = tc.read_audio(row["audio"], 24000, args.max_seconds, None)
            if wav is None:
                cache[row["filename"]] = None
            else:
                lat = tc.encode_latents(mimi, wav, device).to(device)
                voice = tc.encode_latents(mimi, tc.read_audio(row["prompt_audio"], 24000, None, args.prompt_seconds),
                                          device).to(device)
                cache[row["filename"]] = (((lat - fl.emb_mean) / fl.emb_std)[None], voice[None])
        return cache[row["filename"]]

    items = []
    for c in contrasts:
        for true_seg, edit_seg, direction in ((c["a"], c["b"], "a_true"), (c["b"], c["a"], "b_true")):
            per_lang: dict[str, int] = defaultdict(int)
            for row in rows:
                lang = row["language"]
                if c.get("languages") and lang not in c["languages"]:
                    continue
                if per_lang[lang] >= args.max_items:
                    continue
                occ = edits.occurrences(row["ipa"], cfg, true_seg)
                if not occ:
                    continue
                data = audio_of(row)
                if data is None:
                    continue
                normalized, voice = data
                pos = occ[len(occ) // 2]  # one occurrence per utterance, away from the edges when possible
                true_text = edits.canonical(row["ipa"], cfg)
                edit_text = edits.substitute(row["ipa"], cfg, pos, edit_seg)
                z_true, z_edit = z_of(normalized, true_text, voice), z_of(normalized, edit_text, voice)
                profile = (z_true - z_edit).square().mean(-1)
                loc = window_concentration(profile.tolist(), args.window)
                if loc["start"] is None:
                    continue
                target = normalized[0]
                d = torch.stack([frame_loss(z_edit, target, k) - frame_loss(z_true, target, k)
                                 for k in range(args.draws)]).mean(0)
                w = slice(loc["start"], loc["start"] + args.window)
                frames = profile.shape[0]
                items.append({
                    "contrast": c["name"], "control": bool(c.get("control")), "direction": direction,
                    "true": true_seg, "edit": edit_seg, "language": lang, "filename": row["filename"],
                    "speaker": str(row["speaker"]), "frames": frames, "canonical_equals_raw": true_text == row["ipa"],
                    "locality_share": loc["share"], "locality_chance": loc["chance"],
                    "window_centre_fraction": (loc["start"] + args.window / 2) / frames,
                    "text_position_fraction": edits.position_fraction(row["ipa"], cfg, pos),
                    "delta_window": float(d[w].mean()), "delta_utterance": float(d.mean()),
                    "z_distance_total": float(profile.sum()),
                })
                per_lang[lang] += 1

    groups: dict[tuple, list] = defaultdict(list)
    for it in items:
        groups[(it["contrast"], it["language"], it["direction"])].append(it)
    summary = {}
    for (name, lang, direction), g in sorted(groups.items()):
        pos = sum(it["delta_window"] > 0 for it in g)
        speakers = defaultdict(list)
        for it in g:
            speakers[it["speaker"]].append(it["delta_window"])
        spk_pos = sum(statistics.mean(v) > 0 for v in speakers.values())
        summary[f"{name}|{lang}|{direction}"] = {
            "items": len(g), "speakers": len(speakers), "control": g[0]["control"],
            "prefers_true_rate": pos / len(g), "sign_test_p_items": sign_test_p(pos, len(g)),
            "prefers_true_rate_by_speaker": spk_pos / len(speakers),
            "sign_test_p_speakers": sign_test_p(spk_pos, len(speakers)),
            "median_delta_window": statistics.median(it["delta_window"] for it in g),
            "median_delta_utterance": statistics.median(it["delta_utterance"] for it in g),
            "median_locality_share": statistics.median(it["locality_share"] for it in g),
            "median_locality_chance": statistics.median(it["locality_chance"] for it in g),
            "median_abs_position_error": statistics.median(
                abs(it["window_centre_fraction"] - it["text_position_fraction"]) for it in g),
        }
    controls = [v for v in summary.values() if v["control"]]
    control_ok = bool(controls) and all(v["prefers_true_rate"] >= 0.8 for v in controls)
    out = {"status": "COMPLETE" if control_ok else "INVALID_CONTROL", "schema": "upb-tf-counterfactual/1",
           "base_model_sha256": file_sha256(args.model_dir / "model.safetensors"),
           "manifest_sha256": file_sha256(args.manifest), "window_frames": args.window, "draws": args.draws,
           "contrasts": contrasts, "summary": summary, "items": items,
           "interpretation": "Teacher-forced evidence about how the model reads two symbols on real audio. "
                             "It is not free-running realisation and not a duration measurement. The speaker-level "
                             "sign test is the one to quote; items within a speaker are not independent."}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": out["status"], "summary": summary}, ensure_ascii=False, indent=2))
    return 0 if control_ok else 3


if __name__ == "__main__":
    raise SystemExit(main())
