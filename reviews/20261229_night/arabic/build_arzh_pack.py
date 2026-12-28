#!/usr/bin/env python3
"""Build ARZH gallery candidate manifest + identity from worker artifacts.

Joins panel_ar_powered.jsonl rows with ARZH3 seed11 generations and the
battery_v3eb_ar readout rows. Writes MANIFEST_OUT and IDENTITY_OUT.
usage (worker): build_arzh_pack.py PANEL GEN_WAV_DIR BATTERY_JSON RESULTS_JSON MANIFEST_OUT IDENTITY_OUT
"""
import json
import sys
from pathlib import Path

panel_p, wav_dir, bat_p, res_p, man_out, id_out = sys.argv[1:7]
panel = [json.loads(l) for l in open(panel_p) if l.strip()]
bat = json.load(open(bat_p))["arms"]["ARZH3"]["rows"]
by_key = {(r["filename"], r["seed"]): r for r in bat}
res = json.load(open(res_p))
rows = []
for r in panel:
    fn = str(r.get("filename") or "")
    hits = [w for w in sorted(Path(wav_dir).glob("*.wav")) if fn in w.name and "__s11" in w.name]
    gen = str(hits[0]) if hits else None
    b = by_key.get((fn, 11)) or {}
    rows.append({
        "id": f"arzh__{fn}",
        "language": "ar",
        "capability": "cloning",
        "category": "natural_sentence",
        "demo_group": fn, "demo_title": "Arabic powered readout (heldout, pool IPA)",
        "variant_label": fn, "voice_label": "UPB voice — original prompt",
        "text": r.get("text"), "target_text": r.get("text"),
        "used_ipa": r.get("ipa"), "prompt_ipa": None,
        "speaker": r.get("speaker"),
        "reference_wav": r.get("audio"), "prompt_wav": r.get("prompt_audio"),
        "generated_wav": gen,
        "reference_source": {"dataset": "Common Voice CV17 ar donor pool (heldout)",
                             "license": "CC0-1.0",
                             "attribution": "Mozilla Common Voice (CC0-1.0)"},
        "prompt_licence": "CC0-1.0", "prompt_rights": "redistributable",
        "prompt_attribution": "Mozilla Common Voice (CC0-1.0)",
        "prompt_policy": "explicit_independent",
        "generation_era": "current", "seed": 11,
        "selection_note": "night28 powered readout; pool IPA ar_g2p_v2; not a benchmark selection",
        "measures": {"trail_s": b.get("trail_s"), "duration_s": b.get("duration_s"),
                     "dur_ratio": b.get("dur_ratio"), "capped": b.get("capped_trace"),
                     "source": "STIT speech_bounds via analyze_battery (night28)"},
    })
missing = [r["id"] for r in rows if not r["generated_wav"] or not r["reference_wav"]]
print("rows:", len(rows), "missing gen/ref:", missing)
with open(man_out, "w") as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
eff = res.get("effective_config") or {}
contract = res.get("contract") or {}
ident = {
    "name": "UPB night28 Arabic powered readout",
    "label": "UPB D3b@3000-R1 — Arabic powered heldout readout (internal, not for release)",
    "status_label": "Internal diagnostic pack",
    "subtitle": "Arabic heldout rows with pool IPA (ar_g2p_v2), D3b@3000-R1 EMA seed 11. "
                "Emphatic fidelity is not measurable by current recognisers; listen for accent/emphasis. "
                "Terminal-silence measures per row are in Research/Advanced.",
    "checkpoint_sha256": "ee831b2b9434078de1de587ae74e11d959a6a435c8120b9cd12cef1d8e069ed1",
    "checkpoint_path": "SEQSTEP5D3BAR-S23R1/train/checkpoint_003000.pt",
    "weights": "ema", "step": 3000,
    "frontend_id": "pool IPA ar_g2p_v2 (connected mode), per-row used_ipa on each card",
    "generation_config": {
        "cfg": eff.get("cfg", 2.0), "temperature": eff.get("temperature", 0.3),
        "seed": 11, "max_frames": eff.get("max_frames"),
        "eos_threshold": eff.get("eos_threshold"), "eos_countdown": eff.get("eos_countdown"),
        "n_steps": eff.get("n_steps"), "voice_sec": 5.0,
        "contract_weights": contract.get("weights"),
    },
    "licences": {
        "weights": "research candidate — coordinator release record",
        "reference_audio": "Per-row reference_source records (Common Voice CC0-1.0).",
    },
}
json.dump(ident, open(id_out, "w"), indent=1, ensure_ascii=False)
print("wrote", man_out, id_out)
