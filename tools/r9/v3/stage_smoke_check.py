#!/usr/bin/env python3
"""Verdict of a stage smoke: a few training steps of each NEW option combination of a campaign stage on the real
model, before the stage is released (audit ledger: a path that the preflight never executed is not validated).
Reuses the checks of smoke_check.py (fixed-weight identity, exact non-zero gradient groups).

Each case: NAME=TRAIN_DIR:EXPECT[,EXPECT...] with EXPECT in
  anchor      anchor terms logged on every step, 0 at step 1 (student = parent), positive at the last step
  noanchor    no anchor term logged
  twin        margin terms logged on every step, twin_scale = p_equal, twin_frames = 1 unless `local`
  local       margin on a strict subset of the frames (0 < twin_frames < 0.5)
  notwin      no margin term logged, no donor pass
  joint       every transformer layer, flow head, EOS head, input projection and encoder trainable
  head        selective scope: flow head + EOS head + encoder only (no transformer layer)
  nohead      joint scope with the flow head frozen
  nospk       joint scope with the voice projection frozen
  histnoise   history noise configured > 0
  sympairs    the twin pairs hold both directions of every pair (q:k and k:q, ...)
  knownlang   continuation of a parent that already has the donor language (no language added)
  dvd         donor voice dropout differs from the replay rows' and voices were dropped in the contrast pass
  excluded    donor rows with an excluded segment were removed and the segment is in no twin pair
  atomicext   (revision 5) atomic encoder: vocabulary rows were added for the donor segments used and for no excluded one
  twinnoise   (revision 4) the margin pass ran on a noised history: measured level within 0.5-1.5 of the option
  twinclean   (revision 4) the margin pass ran on the clean history (measured level exactly 0)
A case may name a reference case after `@`: NAME=DIR:EXPECT,...@REF. Then `noisechanges` (in EXPECT) requires that
the case's step-1 flow_diag differs from the reference's (same seed, same data: the only difference is the history
noise, so the noise really reaches the model) while both runs logged the same rows.
usage: stage_smoke_check.py OUT.json STEPS CASE [CASE ...]   exit 0 / 4"""
from __future__ import annotations

import importlib.util
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("smoke_check", os.path.join(HERE, "smoke_check.py"))
sc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sc)
LAYERS = {f"layer_{i:02d}" for i in range(24)}


def judge_case(tel: list[dict], cfg: dict, expect: set[str], steps: int, p_equal: float = 0.75, distill_weight: float = 1.0,
               ref: tuple[list[dict], dict] | None = None) -> list[str]:
    problems = []
    if [t.get("step") for t in tel] != list(range(1, steps + 1)):
        return [f"telemetry steps {[t.get('step') for t in tel]}, expected 1..{steps}"]
    if cfg.get("recipe_revision") != 3:
        problems.append("not a revision-3 run")
    if sc.flow_identity_error(tel, p_equal, distill_weight) >= 1e-5:
        problems.append("fixed-weight identity violated")
    if not sc.gradient_groups_ok(tel, cfg):
        problems.append("gradient groups are not exactly the trainable groups, or one is zero")
    groups = set(cfg["trainable_by_group"])
    has_anchor = all("anchor_z" in t and "anchor_eos" in t for t in tel)
    has_twin = all(t.get("twin") is not None for t in tel)
    checks = {
        "anchor": has_anchor and tel[0]["anchor_z"] == 0.0 and tel[0]["anchor_eos"] == 0.0 and tel[-1]["anchor_z"] > 0 and tel[-1]["anchor_eos"] > 0,
        "noanchor": not any("anchor_z" in t for t in tel),
        "twin": has_twin and all(t.get("twin_scale") == p_equal for t in tel) and ("local" in expect or all(t.get("twin_frames") == 1.0 for t in tel)),
        "local": has_twin and all(0.0 < t.get("twin_frames", 0) < 0.5 for t in tel),
        "notwin": not any("twin" in t for t in tel) and all(t.get("donor_passes") == 0 for t in tel) and cfg.get("donor_rows_per_step") == 0,
        "joint": LAYERS <= groups and {"flow_net", "out_eos", "input_linear", "upb_encoder"} <= groups,
        "head": groups == {"flow_net", "out_eos", "upb_encoder"},
        "nohead": LAYERS <= groups and "flow_net" not in groups and "upb_encoder" in groups,
        "nospk": LAYERS <= groups and "flow_net" in groups and "speaker_proj_weight" not in groups,
        "histnoise": cfg.get("history_noise", 0) > 0,
        "sympairs": bool(cfg.get("twin_pairs")) and all(cfg["twin_pairs"].get(v) == k for k, v in cfg["twin_pairs"].items()),
        "knownlang": (cfg.get("parent") or {}).get("mode") == "continuation_known_language" and bool(cfg.get("allow_existing_language")),
        "dvd": cfg.get("donor_voice_dropout_effective") not in (None, cfg.get("voice_dropout")) and sum(t.get("twin_dropped_voice", 0) for t in tel) > 0,
        "excluded": bool(cfg.get("excluded_segments")) and cfg.get("donor_rows_removed_excluded", 0) > 0
                    and not any(seg in (cfg.get("twin_pairs") or {}) for seg in cfg.get("excluded_segments", [])),
        # revision 4 (ledger NA-I03): the contrast pass reports the measured level of the noise on ITS history
        "twinnoise": has_twin and cfg.get("history_noise", 0) > 0
                     and all(0.5 * cfg["history_noise"] < (t.get("twin_history_rms") or 0.0) < 1.5 * cfg["history_noise"] for t in tel),
        "twinclean": has_twin and all(t.get("twin_history_rms") == 0.0 for t in tel),
        # revision 5 (ledger OWN-28): the atomic vocabulary was extended with the donor segments used, never with an excluded one
        "atomicext": bool(cfg.get("atomic_segments_added")) and not any(seg in cfg["atomic_segments_added"] for seg in cfg.get("excluded_segments", []))
                     and cfg.get("atomic_vocab_size", 0) > len(cfg["atomic_segments_added"]),
        "noisechanges": ref is not None and cfg.get("history_noise", 0) > 0 and (ref[1].get("history_noise") or 0) == 0
                        and tel[0]["flow_diag"] != ref[0][0]["flow_diag"]
                        and [t.get("dropped_text") for t in tel] == [t.get("dropped_text") for t in ref[0]],
    }
    for e in sorted(expect):
        if e not in checks:
            problems.append(f"unknown expectation {e}")
        elif not checks[e]:
            problems.append(f"expectation {e} not met")
    return problems


def main(argv: list[str]) -> int:
    out, steps, cases = argv[0], int(argv[1]), argv[2:]
    import time
    res = {"schema": "upb-stage-smoke/2", "steps": steps, "cases": {}, "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    sources = None
    loaded = {}
    for case in cases:
        name, rest = case.split("=", 1)
        d, expect = rest.rsplit(":", 1)
        expect, _, refname = expect.partition("@")
        try:
            tel = [json.loads(line) for line in open(f"{d}/train_telemetry.jsonl")]
            cfg = json.load(open(f"{d}/config.json"))
            loaded[name] = (tel, cfg)
            if refname and refname not in loaded:
                raise ValueError(f"reference case {refname} must be listed before {name}")
            problems = judge_case(tel, cfg, set(expect.split(",")), steps, ref=loaded.get(refname) if refname else None)
            cfg = dict(cfg)
            sources = sources or cfg.get("sources")
            if cfg.get("sources") != sources:
                problems.append("cases were run with different sources")
        except Exception as exc:
            problems = [f"{type(exc).__name__}: {exc}"]
        res["cases"][name] = {"dir": d, "expect": sorted(expect.split(",")), "problems": problems}
    res["sources"] = sources
    res["status"] = "COMPLETE" if cases and not any(c["problems"] for c in res["cases"].values()) else "FAILED"
    tmp = out + ".tmp"
    with open(tmp, "w") as f:
        json.dump(res, f, indent=1)
        f.flush(); os.fsync(f.fileno())
    os.replace(tmp, out)
    print(json.dumps(res, indent=1))
    return 0 if res["status"] == "COMPLETE" else 4


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
