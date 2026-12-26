#!/usr/bin/env python3
"""Audit step 6: frame-share divergence, repetition factor, duration quantiles.

usage: frame_check.py CONFIG VULN OUT_JSON POOL.jsonl [POOL.jsonl ...]

Per pool, per capability and per language: row_share = holders/|P|,
frame_share = sum(duration of holder rows)/sum(duration of P),
divergence = frame_share - row_share (the row-uniform sampler sees row
shares; gradient frames see duration-weighted shares). Repetition factor
= expected passes per row = D/|P|. Duration quantiles p10/p50/p90.
If `duration` is missing/non-positive on >1% of a pool's rows, frame
numbers for that pool are null with reason `duration_field_missing`
(never imputed). All exposure here is EXPECTED under the row-uniform law.
"""
import importlib.util
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
spec = importlib.util.spec_from_file_location(
    "replay_allocator_for_frame", ROOT / "experiments/prosody/replay_allocator.py")
ra = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ra)
ea = ra.load_exposure_audit2()
er = ra.load_exposure_replay()


def quantiles(vals):
    if not vals:
        return {"p10": None, "p50": None, "p90": None}
    s = sorted(vals)

    def q(p):
        return s[min(len(s) - 1, max(0, int(round(p * (len(s) - 1)))))]

    return {"p10": q(0.10), "p50": q(0.50), "p90": q(0.90)}


def main(argv):
    cfg_path, vuln_path, out_path, pool_paths = argv[1], argv[2], argv[3], argv[4:]
    config = json.loads(Path(cfg_path).read_text(encoding="utf-8"))
    vuln = ra.load_vulnerability(vuln_path)
    caps = sorted(vuln)
    steps = int(er.config_field(config, "steps"))
    batch = int(er.config_field(config, "batch_size"))
    share = float(er.config_field(config, "donor_share"))
    draws = steps * (batch - round(batch * share))
    pools = {}
    for pp in pool_paths:
        rows = [json.loads(x) for x in Path(pp).read_text(encoding="utf-8").splitlines() if x.strip()]
        n = len(rows)
        durs, dur_ok = [], 0
        for r in rows:
            d = r.get("duration")
            if isinstance(d, (int, float)) and d > 0:
                durs.append(float(d))
                dur_ok += 1
        frame_ok = n > 0 and dur_ok >= 0.99 * n
        total_dur = sum(durs) if frame_ok else None
        per_cap, holder_dur, holders = {}, Counter(), Counter()
        lang_rows, lang_dur = Counter(), Counter()
        for r in rows:
            lang = er.language_value(r)
            lang_rows[lang] += 1
            d = r.get("duration")
            if frame_ok and isinstance(d, (int, float)):
                lang_dur[lang] += float(d)
            h = ea.scan_row(r, caps, {})
            for c in caps:
                if int(h.get(c, 0)):
                    holders[c] += 1
                    if frame_ok and isinstance(d, (int, float)):
                        holder_dur[c] += float(d)
        for c in caps:
            row_share = (holders[c] / n) if n else 0.0
            frame_share = (holder_dur[c] / total_dur) if frame_ok and total_dur else None
            per_cap[c] = {
                "holders": holders[c],
                "row_share": row_share,
                "frame_share": frame_share,
                "divergence_frame_minus_row": (frame_share - row_share) if frame_share is not None else None,
            }
        per_lang = {}
        for lang in sorted(lang_rows, key=lambda x: str(x)):
            rs = lang_rows[lang] / n if n else 0.0
            fs = (lang_dur[lang] / total_dur) if frame_ok and total_dur else None
            per_lang[str(lang)] = {
                "rows": lang_rows[lang],
                "row_share": rs,
                "frame_share": fs,
                "divergence_frame_minus_row": (fs - rs) if fs is not None else None,
                "expected_draws": (draws * lang_rows[lang] / n) if n else 0.0,
            }
        pools[Path(pp).name] = {
            "path": pp,
            "pool_rows": n,
            "draws_D": draws,
            "repetition_factor_expected_passes_per_row": (draws / n) if n else None,
            "duration_ok": frame_ok,
            "duration_field_missing_fraction": (1 - dur_ok / n) if n else None,
            "duration_quantiles": quantiles(durs if frame_ok else []),
            "per_capability": per_cap,
            "per_language": per_lang,
            "max_abs_divergence_capability": (
                max((abs(v["divergence_frame_minus_row"]) for v in per_cap.values()
                     if v["divergence_frame_minus_row"] is not None), default=None)),
            "languages_present": sorted(str(x) for x in lang_rows),
        }
    rec = {"draws_D": draws, "pools": pools,
           "note": "EXPECTED row-uniform law; frame share uses manifest duration verbatim (post-crop durations unknown)."}
    Path(out_path).write_text(json.dumps(rec, ensure_ascii=False, indent=1, sort_keys=True) + "\n",
                              encoding="utf-8")
    for name, p in pools.items():
        print(f"{name}: rows={p['pool_rows']} epochs/row={p['repetition_factor_expected_passes_per_row']} "
              f"max|div|={p['max_abs_divergence_capability']} duration_ok={p['duration_ok']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
