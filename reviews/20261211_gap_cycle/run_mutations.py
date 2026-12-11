#!/usr/bin/env python3
"""Mutation run for experiments/r9/next (pure modules). Each mutation is applied to a COPY of the tree in a temporary
directory, the module's test file is run there, and the mutation counts as killed when the tests fail. A mutation
whose text is not found exactly once is an error of this file. Writes MUTATIONS.json next to this script.
usage: run_mutations.py   (from research/upb)"""
import json
import os
import shutil
import subprocess
import sys
import tempfile

N = "experiments/r9/next/"
M = [
    ("intervene:ignore_length_selects_everything", N + "intervene.py", 'key.replace("ː", "") in select["segments"]', 'True', "test_intervene_spec.py"),
    ("intervene:gate_range_unchecked", N + "intervene.py", 'if k == "gate" and not 0.0 <= v <= 1.0:', 'if False:', "test_intervene_spec.py"),
    ("intervene:unknown_keys_accepted", N + "intervene.py", "    if unknown:\n        raise SpecError(f\"unknown keys {unknown}\")", "    if False:\n        raise SpecError('x')", "test_intervene_spec.py"),
    ("intervene:out_patch_counts_as_null", N + "intervene.py", 'if "out_patch" in spec or "language" in spec:\n        return False', 'if False:\n        return False', "test_intervene_spec.py"),
    ("intervene:substitution_resubstitutes", N + "intervene.py", "out.append(substitute[k]); i += len(k)\n                break", "text = text[:i] + substitute[k] + text[i + len(k):]\n                break", "test_intervene_spec.py"),
    ("intervene:other_token_change_accepted", N + "intervene.py", "            if a != k:\n                raise ValueError(f\"segment {k!r} was changed to {a!r} by the substitution\")", "            if False:\n                raise ValueError('x')", "test_intervene_spec.py"),
    ("intervene:neighbours_include_target", N + "intervene.py", "return [not t and any(abs(i - j) <= radius for j in hit) for i, t in enumerate(target)]", "return [any(abs(i - j) <= radius for j in hit) for i, t in enumerate(target)]", "test_intervene_spec.py"),
    ("intervene:guard_ignores_marker", N + "intervene.py", "if os.path.exists(os.path.join(directory, MARKER)) or", "if", "test_intervene_spec.py"),
    ("eos:fires_at_or_above_threshold", N + "eos_replay.py", "if v > threshold and cd < 0:", "if v >= threshold and cd < 0:", "test_eos_replay.py"),
    ("eos:triggering_frame_kept", N + "eos_replay.py", "            return t, True, amb", "            return t + 1, True, amb", "test_eos_replay.py"),
    ("eos:countdown_restarts", N + "eos_replay.py", "if v > threshold and cd < 0:\n            cd = int(countdown)", "if v > threshold:\n            cd = int(countdown)", "test_eos_replay.py"),
    ("eos:censored_read_as_never", N + "eos_replay.py", 'return {"frames": None, "fired": False, "status": "censored"}', 'return {"frames": frames, "fired": False, "status": "ok"}', "test_eos_replay.py"),
    ("eos:empty_counted_good", N + "eos_replay.py", '    if frames == 0:\n        return "empty"', '    if False:\n        return "empty"', "test_eos_replay.py"),
    ("eos:rejected_counted_judged", N + "eos_replay.py", 'if it.get("reject") or it.get("end_min") is None:\n            row["rejected"] += 1\n            continue', 'if False:\n            continue', "test_eos_replay.py"),
    ("eos:selection_ignores_early_limit", N + "eos_replay.py", 'ok = [g for g in grid if g.get("judged") and g["early_or_empty"] <= max_early]', 'ok = [g for g in grid if g.get("judged")]', "test_eos_replay.py"),
    ("eos:selected_on_replay_split", N + "eos_replay.py", 'fit = [it for it in items if it.get("split") == "fit"]', 'fit = [it for it in items if it.get("split") == "replay"]', "test_eos_replay.py"),
    ("eos:energy_gap_not_checked", N + "eos_replay.py", "if energy_end_s < last_phone_end_s - max_energy_gap_s:", "if False:", "test_eos_replay.py"),
    ("eos:stop_frames_uncapped", N + "eos_replay.py", "elif start >= end_max + after_s and stops < max_stop_frames:", "elif start >= end_max + after_s:", "test_eos_replay.py"),
    ("dump:log_cut_from_the_start", N + "eos_dump.py", "pos, out = len(logits) - need, []", "pos, out = 0, []", "test_eos_replay.py"),
    ("dump:mismatch_not_checked", N + "eos_dump.py", "        if bad is not None:\n            raise ValueError(f\"trace {n}: frame {bad} recorded {seg[bad]!r}, evaluator wrote {t[bad]!r}\")", "        if False:\n            raise ValueError('x')", "test_eos_replay.py"),
    ("identity:window_ignores_neighbours", N + "identity.py", "lo = c - half if prev is None else max(c - half, (prev + c) // 2 + 1)", "lo = c - half", "test_identity.py"),
    ("identity:decode_reading_ignored", N + "identity.py", '"identity": bool(w_ok and d_ok)', '"identity": bool(w_ok)', "test_identity.py"),
    ("identity:rival_not_compared", N + "identity.py", "w_ok = sc[target] >= tau and (rival is None or sc[target] > sc[rival])", "w_ok = sc[target] >= tau", "test_identity.py"),
    ("identity:unvalidated_rule_used", N + "identity.py", 'if calibration.get("status") != "validated":', 'if False:', "test_identity.py"),
    ("identity:missing_condition_ignored", N + "identity.py", '            reasons.append(f"{cond}: {len(pos)} target / {len(neg)} distractor tokens < {min_tokens}")\n', '', "test_identity.py"),
    ("identity:unread_tokens_dropped_from_recall", N + "identity.py", "    n = len(tokens)\n    marked =", '    n = len(tokens) - out["unread"]\n    marked =', "test_identity.py"),
    ("identity:substitution_preferred_over_match", N + "identity.py", "if k > 0 and same(ref[i - 1], hyp[k - 1]) and d[i][k] == d[i - 1][k - 1]:", "if False:", "test_identity.py"),
    ("holdouts:twin_may_be_held_out", N + "holdouts.py", "    if pair[1] in entry[\"held_out\"]:", "    if False:", "test_holdouts.py"),
    ("holdouts:probe_position_assumed", N + "holdouts.py", '        if st != "validated":\n            out.append(f"probe {pair} position {p}: {st}")', '        if st == "rejected":\n            out.append(f"probe {pair} position {p}: {st}")', "test_holdouts.py"),
    ("holdouts:unsearched_segment_passes", N + "holdouts.py", "            if s not in (rec.get(\"hits\") or {}):\n                out.append(f\"exposure audit of {c} did not search {s}\")\n            elif rec[\"hits\"][s]:", "            if (rec.get(\"hits\") or {}).get(s):", "test_holdouts.py"),
    ("holdouts:twin_tokens_not_required", N + "holdouts.py", 'if (twin.get("plain_tokens") or 0) < e["min_twin_tokens"]:', 'if False:', "test_holdouts.py"),
    ("holdouts:missing_mdd_passes", N + "holdouts.py", 'if m is None or m > e["max_mdd"]:', 'if m is not None and m > e["max_mdd"]:', "test_holdouts.py"),
    ("holdouts:identity_not_required", N + "holdouts.py", 'if ident.get("status") != "validated":', 'if ident.get("status") == "rejected" and False:', "test_holdouts.py"),
    ("twin:marked_rows_kept", N + "build_twin_panel.py", "        if any(x in ipa for x in exclude):\n            continue", "        if False:\n            continue", "test_holdouts.py"),
    ("twin:word_stratum_is_sentence", N + "build_twin_panel.py", '"emphatic_in_token_word": any(plain in w and EMPHASIS in w for w in words)', '"emphatic_in_token_word": EMPHASIS in ipa', "test_holdouts.py"),
]


def main() -> int:
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.getcwd()
    out, bad = [], 0
    for name, path, old, new, test in M:
        with tempfile.TemporaryDirectory() as tmp:
            for d in ("experiments/r9/next", "experiments/r9/acq/xz", "tests"):
                shutil.copytree(os.path.join(root, d), os.path.join(tmp, d), ignore=shutil.ignore_patterns("__pycache__"))
            src = open(os.path.join(tmp, path), encoding="utf-8").read()
            if src.count(old) != 1:
                out.append({"mutation": name, "result": "ERROR", "detail": f"text found {src.count(old)} times"}); bad += 1
                continue
            open(os.path.join(tmp, path), "w", encoding="utf-8").write(src.replace(old, new))
            try:
                r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider", os.path.join("tests", test)], cwd=tmp, capture_output=True, text=True, timeout=60)
                killed = r.returncode != 0
                failing = [ln.split(" ")[1] for ln in r.stdout.splitlines() if ln.startswith("FAILED ")][:2]
            except subprocess.TimeoutExpired:                       # a mutation that makes the code loop for ever is detected (the suite does not pass)
                killed, failing = True, ["timeout 60 s"]
            out.append({"mutation": name, "file": path, "result": "KILLED" if killed else "SURVIVED", "by": failing})
            bad += not killed
    json.dump({"schema": "upb-mutation-run/1", "mutations": len(M), "killed": sum(o["result"] == "KILLED" for o in out), "results": out},
              open(os.path.join(here, "MUTATIONS.json"), "w"), ensure_ascii=False, indent=1)
    for o in out:
        print(o["result"], o["mutation"], o.get("by") or o.get("detail") or "")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
