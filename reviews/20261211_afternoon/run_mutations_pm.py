#!/usr/bin/env python3
"""Mutation run for the code written or corrected on the afternoon of 2026-12-11 (pure parts). Same method as
../20261211_gap_cycle/run_mutations.py: each mutation is applied to a copy of the tree, the named test file is run
there, and the mutation is killed when the tests fail. Writes MUTATIONS_PM.json. usage: run_mutations_pm.py (from research/upb)"""
import json
import os
import shutil
import subprocess
import sys
import tempfile

N, A = "experiments/r9/next/", "experiments/r9/acq/"
RS, TP, EA, IV, FA, UD = N + "relational_shuffle.py", N + "train_parent_map.py", N + "exposure_audit2.py", N + "intervene.py", N + "eos_fit_adapter.py", N + "unk_drift.py"
T = {"rs": "test_relational_shuffle.py", "ea": "test_exposure_audit2.py", "iv": "test_intervene_spec.py", "vc": "test_validation_compare.py", "fa": "test_eos_fit_adapter.py", "ud": "test_unk_drift.py", "rt": "test_reuse_table.py"}
M = [
    ("shuffle:relational_drops_the_modifiers", RS, 'unicodedata.normalize("NFC", pre + image.get(c, c) + suf) for k, (pre, c, suf) in parts.items()}', 'image.get(c, c) for k, (pre, c, suf) in parts.items()}', T["rs"]),
    ("shuffle:any_image_admissible", RS, "adj = {u: [v for v in items if admissible(u, v)] for u in items}", "adj = {u: [v for v in items if u != v] for u in items}", T["rs"]),
    ("shuffle:marks_may_change_meaning_on_the_image", RS, '                if carried(fi, lane_of) != car or lane(fi, lane_of, "core") != core_l(v):', "                if False:", T["rs"]),
    ("shuffle:tone_not_carried", RS, 'CARRIED = ("modifier", "tone")', 'CARRIED = ("modifier",)', T["rs"]),
    ("shuffle:derangement_accepts_same_vector", RS, "if all(differ(items[i], items[j]) for i, j in enumerate(order)):", "if True:", T["rs"]),
    ("shuffle:true_vector_not_a_problem", RS, "    if [k for k in true_vector if k not in excused]:", "    if False:", T["rs"]),
    ("shuffle:merged_segments_not_a_problem", RS, "    if new_collisions:", "    if False:", T["rs"]),
    ("shuffle:full_keeps_a_relation", RS, 'for x in pr if "problem" not in x and x["relation_kept"]]', "for x in []]", T["rs"]),
    ("shuffle:relational_modifier_lane_unchecked", RS, "        if mod_changed:", "        if False:", T["rs"]),
    ("shuffle:relational_pair_relation_unchecked", RS, 'for x in pr if "problem" not in x and not x["relation_kept"]]', "for x in []]", T["rs"]),
    ("shuffle:truth_identical_units_split", RS, "                image[u] = image[members[0]]", "                pass", T["rs"]),
    ("shuffle:precomposed_symbols_ignored", RS, "        parts = precomposed(parts, modifier_chars, features, lane_of)", "        pass", T["rs"]),
    ("shuffle:classes_mixed", RS, 'groups.setdefault(st if stratified or st == "other" else "all", [])', 'groups.setdefault(st if st == "other" else "all", [])', T["rs"]),
    ("shuffle:undeclared_pair_accepted", RS, '    if any("problem" in x for x in pr):', "    if False:", T["rs"]),
    ("parent:uncovered_corpus_key_accepted", TP, "        if missing:\n            raise SystemExit(f\"declared map does not cover", "        if False:\n            raise SystemExit(f\"declared map does not cover", T["rs"]),
    ("parent:any_arm", TP, 'if targs.get("--arm") != "hybrid_v3_shuffled":', "if False:", T["rs"]),
    ("parent:resume_accepted", TP, '    if any(k.startswith(("--res", "--init")) for k in targs):', "    if False:", T["rs"]),
    ("parent:existing_output_accepted", TP, '    elif out_exists(targs["--out"]):', "    elif False:", T["rs"]),
    ("parent:checkpoint_map_compared_by_keys", TP, "    if got != mapping:", "    if set(got or {}) != set(mapping):", T["rs"]),
    ("parent:incomplete_report_loaded", TP, 'if rep.get("status") != "COMPLETE" or rep.get("schema") != "upb-shuffle-map/3":', "if False:", T["rs"]),
    ("parent:report_of_another_map", TP, '    if rep.get("segments") != len(mapping):', "    if False:", T["rs"]),
    ("parent:map_restricted_to_the_corpus", TP, "        return dict(mapping)", "        return {k: mapping[k] for k in segments}", T["rs"]),
    ("exposure:first_field_only", EA, "    for f in PHONE_FIELDS:\n        if not row.get(f):\n            continue\n        raw", "    for f in [x for x in PHONE_FIELDS if row.get(x)][:1]:\n        if not row.get(f):\n            continue\n        raw", T["ea"]),
    ('exposure:spellings_ignored', EA, '                add(name, raw.count(sp))', '                pass', T['ea']),
    ('exposure:orthography_ignored', EA, 'add(f"{s} in orthography", sum(txt.count(c.lower()) for c in unicodedata.normalize("NFC", chars) if not unicodedata.combining(c)))', 'pass', T['ea']),
    ('exposure:substring_counting', EA, '            n = ks.count(s)', '            n = raw.count(s)', T['ea']),
    ('exposure:unread_corpus_complete', EA, '"complete": bool(out) and not not_audited and all(', '"complete": bool(out) and all(', T['ea']),
    ("exposure:rows_without_phones_complete", EA, 'v["rows"] > 0 and v["rows_without_phone_field"] == 0 for v in out.values())', 'v["rows"] > 0 for v in out.values())', T["ea"]),
    ("exposure:gate_ignores_unsearched_rows", N + "holdouts.py", '        if rec.get("rows_without_phone_field"):', "        if False:", T["ea"]),
    ("intervene:parent_text_control_accepted", IV, '    if "--base-text-control" in rest:', "    if False:", T["iv"]),
    ("intervene:override_under_several_modes", IV, '    if "language" in spec and len(modes) != 1:', "    if False:", T["iv"]),
    ("intervene:null_tag_not_an_override", IV, '    if "language" in spec and len(modes) != 1:', '    if spec.get("language") is not None and len(modes) != 1:', T["iv"]),
    ("intervene:equals_form_of_lang_mode_missed", IV, ' + [a.split("=", 1)[1] for a in rest if a.startswith("--lang-mode=")]', "", T["iv"]),
    ("intervene:quarantine_keeps_the_schema", IV, 'body = {"schema": "upb-quarantined-evaluator-output/1", ', 'body = {"schema": json.loads(raw.decode("utf-8")).get("schema"), ', T["iv"]),
    ("intervene:quarantine_leaves_the_result", IV, "    os.replace(dest + \".tmp\", dest)\n    os.remove(res)", "    os.replace(dest + \".tmp\", dest)", T["iv"]),
    ("intervene:guard_ignores_the_dump", IV, 'names = (MARKER, "results.intervened.json", "EOS_DUMP.json", "eos_dump.json", QUARANTINE)', 'names = (MARKER, "results.intervened.json", QUARANTINE)', T["iv"]),
    ("intervene:length_mark_under_ignore_length", IV, '        if match == "ignore_length" and any("ː" in x for x in segs):', "        if False:", T["iv"]),
    ("intervene:keys_not_normalised", IV, '        segs = [unicodedata.normalize("NFC", x) for x in segs]', "        segs = list(segs)", T["iv"]),
    ("compare:touched_may_stay_identical", N + "validation/iv_compare.py", "    if all_touched_change and unchanged_selected:", "    if False:", T["vc"]),
    ("compare:saved_states_unchecked", N + "validation/eos_dump_check.py", '            if rows != len(lg) or cols < 1 or not finite or dump[k].get("frames") != len(lg):', "            if False:", T["vc"]),
    ("compare:extra_dump_records", N + "validation/eos_dump_check.py", "    if extra:", "    if False:", T["vc"]),
    ("compare:repeated_index_rows", N + "validation/eos_dump_check.py", "    if len(dump) != len(index):", "    if False:", T["vc"]),
    ('refit:fit_and_replay_share_texts', FA, '    if shared:', '    if False:', T['fa']),
    ("refit:head_of_the_other_weight_set", FA, '    if ck["weights"] != head_set:', "    if False:", T["fa"]),
    ("refit:several_guidance_values", FA, "len(cfgs) != 1 or cfgs[0] is None or ", "", T["fa"]),
    ("refit:unlabelled_trajectories", FA, "    if unlabelled:", "    if False:", T["fa"]),
    ("refit:items_missing_from_the_dump", FA, "    if missing:", "    if False:", T["fa"]),
    ('refit:length_mismatch_is_consistent', FA, '    if not recomputed or len(recomputed) != len(dumped) or any(', '    if not recomputed or any(', T['fa']),
    ("refit:rejected_item_labelled_ok", FA, '    ok = not it.get("reject")', "    ok = True", T["fa"]),
    ("refit:speaker_in_two_splits", FA, '    if speakers("fit") & (speakers("replay") | speakers("confirm")) or speakers("replay") & speakers("confirm"):', "    if False:", T["fa"]),
    ("refit:empty_split_accepted", FA, '        if not any(it.get("split") == split and not it.get("reject") for it in items):', "        if False:", T["fa"]),
    ("shuffle:plain_twin_may_carry_the_modifier", RS, 'for x in pr if "problem" not in x and not x["plain_free_of_it"]]', "for x in []]", T["rs"]),
    ("shuffle:undeclared_marked_keeps_modifier", RS, "        if kept:", "        if False:", T["rs"]),
    ("parent:map_sha_unchecked", TP, '    if rep.get("map_sha256") != sha(path):', "    if False:", T["rs"]),
    ("refit:non_finite_values_consistent", FA, ' or any(v != v or abs(v) == float("inf") for v in list(recomputed) + list(dumped))', "", T["fa"]),
    ("exposure:donor_rows_not_filtered_as_the_trainer", EA, "    keep = [r for r in rows if not (set(keys(r.get(\"ipa\") or \"\")) & ex)]", "    keep = list(rows)", T["ea"]),
    ("exposure:gate_ignores_an_unaudited_required_corpus", N + "holdouts.py", 'for c in required_corpora if c in (audit.get("not_audited") or [])]', "for c in []]", T["ea"]),
    ("unk:no_typical_row_accepted", UD, "    if len(shared) < min_shared or not med:", "    if False:", T["ud"]),
    ("partial:report_not_required", N + "derive_shuffle_ckpt.py", '    return [] if rep.get("map") == new else ["the map is not the one its report describes"]', "    return []", "test_unshared_modifier.py"),
    ('shuffle:core_pair_not_refused', RS, '    if bad:                                                  # e.g. q|k', '    if False:                                                # e.g. q|k', T['rs']),
    ('shuffle:non_nfc_key_accepted', RS, '    if odd:                                                  # the encoder', '    if False:                                                # the encoder', T['rs']),
    ('exposure:upper_case_counted_twice', EA, 'add(s + " (upper case)", max(0, kl.count(s) - n))', 'add(s + " (upper case)", kl.count(s))', T['ea']),
    ('exposure:old_record_accepted_by_the_gate', N + 'holdouts.py', '        if "rows_without_phone_field" not in rec:', '        if False:', T['ea']),
    ('exposure:cli_passes_unsearchable_rows', EA, '    return 0 if readable else 4', '    return 0', T['ea']),
    ('refit:split_not_checked_against_the_speaker', FA, '        if wrong:', '        if False:', T['fa']),
    ('refit:missing_speaker_accepted', FA, '    if any(by_id[i].get("speaker") is None for i in ids if i in by_id):', '    if False:', T['fa']),
    ('unshared:non_modifier_feature_accepted', N + 'unshared_modifier.py', '    if lane_of(feature) != "modifier" if feature in {f for k in inventory for f in features(k)} else True:', '    if False:', 'test_unshared_modifier.py'),
    ('tonight:later_cells_not_waiting_for_the_core', N + 'make_tonight_entries.py', '        if "UNSH" in e["id"] and e["id"].endswith(("-TRAIN", "-GATE")):', '        if False:', 'test_tonight_entries.py'),
    ('unk:held_out_row_accepted', UD, 'for h in held for k in sorted(av) if bare(k) == bare(h)]', 'for h in [] for k in sorted(av)]', T['ud']),
    ("unk:direction_reversed", UD, "        direction = at[av[m]] - at[av[p]]", "        direction = at[av[p]] - at[av[m]]", T["ud"]),
    ("unk:smallest_move_as_typical", UD, "    med = moves[len(moves) // 2] if moves else None", "    med = moves[0] if moves else None", T["ud"]),
    ("unk:other_arm_accepted", UD, '    if cfg.get("arm") != "atomic_fixed":', "    if False:", T["ud"]),
    ("unk:table_size_unchecked", UD, "    if table.shape[0] != len(vocab) + 2:", "    if False:", T["ud"]),
    ("reuse:capped_items_averaged", A + "reuse/reuse_table.py", "        if names is not None and item_name(it) in names:", "        if False:", T["rt"]),
    ("reuse:unfiltered_mean_under_filtered_title", A + "reuse/reuse_table.py", "    if names is not None and own and any(item_name(it) is None for it in own):", "    if False:", T["rt"]),
]


def main() -> int:
    here, root = os.path.dirname(os.path.abspath(__file__)), os.getcwd()
    out, bad = [], 0
    for name, path, old, new, test in M:
        with tempfile.TemporaryDirectory() as tmp:
            for d in ("experiments/r9/next", "experiments/r9/acq", "tests", "upbn"):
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
            except subprocess.TimeoutExpired:
                killed, failing = True, ["timeout 60 s"]
            out.append({"mutation": name, "file": path, "result": "KILLED" if killed else "SURVIVED", "by": failing})
            bad += not killed
    json.dump({"schema": "upb-mutation-run/1", "mutations": len(M), "killed": sum(o["result"] == "KILLED" for o in out), "results": out},
              open(os.path.join(here, "MUTATIONS_PM.json"), "w"), ensure_ascii=False, indent=1)
    for o in out:
        if o["result"] != "KILLED":
            print(o["result"], o["mutation"], o.get("by") or o.get("detail") or "")
    print(sum(o["result"] == "KILLED" for o in out), "of", len(M), "killed")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
