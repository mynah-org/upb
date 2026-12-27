#!/usr/bin/env python3
"""Emit queue entries for one instantiated regression battery (worker side).

Design + gates: REGRESSION_BATTERY.md / battery_spec.json in this directory.
This builder clones EXISTING entry shapes only, following the proven
builders it consolidates — it invents no new entry shape:

* ``plain_eval`` legs clone a live-queue eval template by string
  substitution (checkpoint / manifest / out-dir / --languages), exactly
  as ``reviews/20261225_phonetic/ka_ret_dees_entries.py:40-55`` and
  ``ka_ret_pt2_entries.py:35-48`` do (one combined GEN+SCORE entry,
  ``expect`` on ``<out>/results.json``, timeout 3600).
* ``gen_score`` legs clone a live-queue GEN entry and a SCORE entry,
  strip run-state fields, wire GEN -> (optional train entry),
  SCORE -> GEN, exactly as
  ``reviews/20261226_night/plast_readout_entries.py:27-33,71-75`` and
  ``reviews/20261226_night/ta_prep/ta_screen_entries.py:100-144`` do
  (GEN gpu_h 0.3 precedent, SCORE gpu_h 0.0 CPU).
* ``cpu_only`` legs emit NOTHING: their commands run over outputs that
  do not exist yet at emit time (EOS traces, cost joins). REGRESSION_
  BATTERY.md gives their exact command templates; they are listed in
  the printed ``skipped_cpu_legs`` so nothing is silently dropped.

Fail-closed (by design, mirrors the consolidated precedents):
an unresolved ``<...>`` placeholder, a missing template/id, an old
string that does not occur in its template, a duplicate entry id, a
dependency outside (live queue + emitted set), or a failed replay
census (Gate 0: manifest languages must be a superset of the spec's
critical languages, each with >0 rows — the S74-01 lesson) all abort
with exit 2 and write no entries file. This script NEVER writes the
queue: it writes an OUT_ENTRIES.json for the coordinator to dry-run
(qdryrun) and add (qadd), like ka_ret_*_entries.py and
ta_screen_entries.py. Queueing remains the coordinator's step.

Usage (on the worker, from the checkout):
  battery_entries.py check-replay MANIFEST lang1,lang2,...
  battery_entries.py SPEC.json QUEUE.json OUT.json
      [--replay-manifest PATH] [--tier SCREEN|FULL|ALL]
      [--check-panels] [--skip-replay-check]

--skip-replay-check exists only for Mac-side dry runs of the builder
itself; a queueing run must pass --replay-manifest and let Gate 0 bite.
"""
import copy
import json
import os
import sys
from collections import Counter

STATE_FIELDS = ["started_at", "finished_at", "run_id", "result_sha256",
                "returncode", "raw_status", "taxonomy", "artifact_state",
                "verified", "verify_report", "worker_host", "blocked_at",
                "blocked_by", "blocked_kind", "blocked_origin",
                "blocked_reason"]


def fail(msg):
    print("BATTERY-BUILDER ABORT:", msg, file=sys.stderr)
    raise SystemExit(2)


# ---------------------------------------------------------------- Gate 0
def replay_census(manifest_path):
    """Language Counter over a JSONL replay manifest (stdlib only)."""
    counts = Counter()
    n_bad = 0
    with open(manifest_path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except ValueError:
                n_bad += 1
                continue
            if isinstance(row, dict):
                counts[str(row.get("language"))] += 1
            else:
                n_bad += 1
    return counts, n_bad


def assert_replay_superset(manifest_path, critical):
    """Gate 0: every critical language present with >0 rows. Returns receipt."""
    if not os.path.isfile(manifest_path):
        fail(f"replay manifest not readable: {manifest_path}")
    counts, n_bad = replay_census(manifest_path)
    missing = [c for c in critical if counts.get(c, 0) <= 0]
    receipt = {"manifest": manifest_path, "rows_by_language": dict(sorted(counts.items())),
               "malformed_rows": n_bad, "critical_languages": list(critical),
               "missing_or_zero": missing}
    if missing:
        fail("Gate 0 replay census FAIL: critical languages absent/zero in replay "
             f"manifest: {missing} (receipt: {json.dumps(receipt, sort_keys=True)})")
    return receipt


def cmd_check_replay(argv):
    if len(argv) != 2:
        fail("usage: battery_entries.py check-replay MANIFEST lang1,lang2,...")
    critical = [c for c in argv[1].split(",") if c]
    receipt = assert_replay_superset(argv[0], critical)
    print(json.dumps(receipt, sort_keys=True))
    print("Gate 0 PASS: replay languages superset of critical set")
    return 0


# ---------------------------------------------------------------- spec
def find_placeholders(obj, path="$"):
    bad = []
    if isinstance(obj, str):
        if "<" in obj and ">" in obj:
            bad.append((path, obj))
    elif isinstance(obj, dict):
        for k, v in obj.items():
            bad += find_placeholders(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            bad += find_placeholders(v, f"{path}[{i}]")
    return bad


def ckpt_of(arm, step=None):
    if step is not None and arm.get("checkpoint_template"):
        return arm["checkpoint_template"].format(step=step)
    if arm.get("checkpoint"):
        return arm["checkpoint"]
    fail(f"arm {arm.get('tag')!r} has neither checkpoint nor checkpoint_template")


def fresh(tmpl, new_id):
    e = copy.deepcopy(tmpl)
    e["id"] = new_id
    e["status"] = "PENDING"
    for f in STATE_FIELDS:
        e.pop(f, None)
    return e


def subst_all(text, pairs, what):
    for old, new in pairs:
        if old not in text:
            fail(f"{what}: old string not in template: {old!r}")
        text = text.replace(old, new)
    return text


def subst_across(texts, pairs, what, require="all"):
    """Apply pairs across a dict of texts (command + expect blob).

    PLAST precedent: some paths live only in `expect` (gen_dir), others
    only in `command`. GEN templates: every pair must land SOMEWHERE
    (require="all") — a pair absent from all texts means the cloned
    template is not the shape the spec assumed (the historical fr-clone
    bug). SCORE templates: require="any" — at least one pair must land,
    the rest apply where present (a SCORE command legitimately lacks
    GEN-only strings such as the generation-tag argument).
    """
    seen = [False] * len(pairs)
    out = {}
    for name, text in texts.items():
        for i, (old, new) in enumerate(pairs):
            if old in text:
                seen[i] = True
                text = text.replace(old, new)
        out[name] = text
    if require == "all":
        for i, (old, _new) in enumerate(pairs):
            if not seen[i]:
                fail(f"{what}: old string in neither command nor expect: {old!r}")
    elif not any(seen):
        fail(f"{what}: no substitution landed in command nor expect "
             f"(template shape mismatch; first old={pairs[0][0]!r})" if pairs else f"{what}: no pairs")
    return out


def emit_plain_eval(leg, arm, step, ckpt, tmpl_cmd, tmpl_spec, prefix):
    manifest = leg["panel"]["manifest_by_reference"]
    lang = leg.get("languages") or fail(f"{leg['id']}: plain_eval leg needs 'languages'")
    outdir = leg["out_dir_template"].format(leg=leg["id"], arm=arm["tag"],
                                            step=step or 0, lang=lang)
    pairs = []
    if ckpt != tmpl_spec["old_parent_checkpoint"]:
        pairs.append((tmpl_spec["old_parent_checkpoint"], ckpt))
    pairs += [(tmpl_spec["old_manifest"], manifest),
              (tmpl_spec["old_out_dir"], outdir),
              (tmpl_spec["old_languages_flag"], f"--languages {lang}")]
    cmd = subst_all(tmpl_cmd, pairs, f"{leg['id']}/{arm['tag']}")
    for needle in (ckpt, manifest, outdir, f"--languages {lang}"):
        if needle not in cmd:
            fail(f"{leg['id']}/{arm['tag']}: {needle!r} missing after substitution")
    if tmpl_spec["old_manifest"] != manifest and tmpl_spec["old_manifest"] in cmd:
        fail(f"{leg['id']}/{arm['tag']}: template manifest still present after substitution")
    eid = f"{prefix}-{leg['id']}-{arm['tag']}" + (f"-S{step}" if step else "")
    entry = {"id": eid, "status": "PENDING", "command": cmd,
             "expect": {"version": 1, "stages": [
                 {"name": "ev", "nonempty": [outdir + "/results.json"]}]},
             "depends": list(leg.get("depends_on") or []),
             "pass_statuses": ["COMPLETE"],
             "result_file": "{run_dir}/results.json",
             "timeout_s": int(leg.get("timeout_s", 3600)),
             "note": f"regression battery leg {leg['id']} (plain-eval clone); "
                     f"measurer_calibrated={leg.get('measurer_calibrated')!r} — "
                     f"uncalibrated legs read INCONCLUSIVE-by-construction"}
    if leg.get("gpu_h_per_entry") is not None:
        entry["gpu_h"] = leg["gpu_h_per_entry"]
    return entry


def emit_gen_score(leg, arm, step, ckpt, gen_tmpl, score_tmpl, extra_subs, prefix):
    manifest = leg["panel"]["manifest_by_reference"]
    lang = leg.get("languages") or ""
    outdir = leg.get("out_dir_template", "").format(
        leg=leg["id"], arm=arm["tag"], step=step or 0, lang=lang)
    fmt = {"ckpt": ckpt, "manifest": manifest, "out": outdir, "lang": lang,
           "step": step or 0, "arm": arm["tag"], "leg": leg["id"]}
    gen_id = f"{prefix}-{leg['id']}-{arm['tag']}-S{step}-GEN" if step \
        else f"{prefix}-{leg['id']}-{arm['tag']}-GEN"
    pairs = [(old, new.format(**fmt)) for old, new in extra_subs]
    gen = fresh(gen_tmpl, gen_id)
    gen_texts = {"command": gen["command"]}
    if gen.get("expect"):
        gen_texts["expect"] = json.dumps(gen["expect"])
    gen_texts = subst_across(gen_texts, pairs, gen_id)
    gen["command"] = gen_texts["command"]
    if gen.get("expect"):
        gen["expect"] = json.loads(gen_texts["expect"])
    depends = []
    if leg.get("train_entry_id"):
        depends.append(leg["train_entry_id"])
    gen["depends"] = depends
    gen["timeout_s"] = int(leg.get("timeout_s_gen", 7200))
    gen["gpu_h"] = leg.get("gpu_h_gen", 0.3)
    entries = [gen]
    if score_tmpl is not None:
        score_id = (gen_id[:-4] + "-SCORE") if gen_id.endswith("-GEN") else gen_id + "-SCORE"
        score = fresh(score_tmpl, score_id)
        score_texts = {"command": score["command"]}
        if score.get("expect"):
            score_texts["expect"] = json.dumps(score["expect"])
        score_texts = subst_across(score_texts, pairs, score_id, require="any")
        score["command"] = score_texts["command"]
        if score.get("expect"):
            score["expect"] = json.loads(score_texts["expect"])
        score["depends"] = [gen_id]
        score["timeout_s"] = int(leg.get("timeout_s_score", 3600))
        score["gpu_h"] = 0.0
        entries.append(score)
    else:
        print(f"NOTE {leg['id']}: no score_template_id — GEN only; "
              f"SCORE shape must come from the leg command_template (MD templates)", file=sys.stderr)
    return entries


def load_queue(path):
    with open(path, encoding="utf-8") as fh:
        q = json.load(fh)
    entries = q["entries"] if isinstance(q, dict) else q
    return {e["id"]: e for e in entries if isinstance(e, dict) and e.get("id")}


def cmd_emit(argv):
    # battery_entries.py SPEC QUEUE OUT [flags]
    if len(argv) < 3:
        fail("usage: battery_entries.py SPEC.json QUEUE.json OUT.json "
             "[--replay-manifest P] [--tier SCREEN|FULL|ALL] [--check-panels] [--skip-replay-check]")
    spec_p, queue_p, out_p = argv[0], argv[1], argv[2]
    opts = argv[3:]
    tier = "ALL"
    replay_manifest = None
    skip_replay = False
    check_panels = False
    i = 0
    while i < len(opts):
        if opts[i] == "--tier" and i + 1 < len(opts):
            tier, i = opts[i + 1], i + 2
        elif opts[i] == "--replay-manifest" and i + 1 < len(opts):
            replay_manifest, i = opts[i + 1], i + 2
        elif opts[i] == "--skip-replay-check":
            skip_replay, i = True, i + 1
        elif opts[i] == "--check-panels":
            check_panels, i = True, i + 1
        else:
            fail(f"unknown/malformed option: {opts[i]!r}")

    spec = json.load(open(spec_p, encoding="utf-8"))
    bad = find_placeholders(spec)
    # placeholders inside cpu_only legs / notes are expected in a template;
    # blockers only bite on fields the builder itself consumes: any leg we
    # would emit from, templates, and arm checkpoints.
    emit_bad = []
    for path, val in bad:
        if ".mode" in path or "entry_templates" in path or "checkpoint" in path \
                or "manifest_by_reference" in path or "entry_id_prefix" in path:
            emit_bad.append((path, val))
    if emit_bad:
        fail("unresolved <...> placeholders in builder-consumed fields "
             "(instantiate the spec first): " + "; ".join(f"{p}={v!r}" for p, v in emit_bad[:8]))

    critical = (spec.get("replay") or {}).get("critical_languages") or \
        (spec.get("lineage") or {}).get("critical_languages") or []
    if critical and not skip_replay:
        if not replay_manifest:
            fail("Gate 0: spec declares critical languages but no --replay-manifest "
                 "given; pass the as-run replay manifest (worker) — refusing to emit unchecked")
        receipt = assert_replay_superset(replay_manifest, critical)
        print("Gate 0 PASS:", json.dumps(receipt, sort_keys=True))
    elif skip_replay:
        print("WARNING: Gate 0 replay check SKIPPED (--skip-replay-check) — "
              "dry-run only, never queue from this output", file=sys.stderr)

    by_id = load_queue(queue_p)
    prefix = spec.get("entry_id_prefix") or fail("spec.entry_id_prefix missing")
    if not prefix.startswith("SA-"):
        fail(f"entry_id_prefix {prefix!r} must start with 'SA-' "
             "(standalone/budget.py refuses standalone queues holding non-SA entries)")
    tmpl_spec = spec.get("entry_templates") or {}
    plain_tmpl_cmd = None
    if tmpl_spec.get("plain_eval", {}).get("template_id"):
        tid = tmpl_spec["plain_eval"]["template_id"]
        if tid not in by_id:
            fail(f"plain_eval template {tid!r} not in live queue {queue_p} (BLOCKED: pin it first)")
        plain_tmpl_cmd = by_id[tid]["command"]
    gen_tmpl = score_tmpl = None
    gs = tmpl_spec.get("gen_score") or {}
    if gs.get("gen_template_id"):
        if gs["gen_template_id"] not in by_id:
            fail(f"gen_score GEN template {gs['gen_template_id']!r} not in live queue (BLOCKED)")
        gen_tmpl = by_id[gs["gen_template_id"]]
    if gs.get("score_template_id"):
        if gs["score_template_id"] not in by_id:
            fail(f"gen_score SCORE template {gs['score_template_id']!r} not in live queue (BLOCKED)")
        score_tmpl = by_id[gs["score_template_id"]]

    if check_panels:
        check_panels_on_worker(spec)

    out, skipped_cpu = [], []
    for leg in spec.get("legs") or []:
        if tier != "ALL" and leg.get("tier") != tier:
            continue
        mode = leg.get("mode")
        if mode == "cpu_only":
            skipped_cpu.append(leg["id"])
            continue
        if mode not in ("plain_eval", "gen_score"):
            fail(f"leg {leg.get('id')}: mode {mode!r} is not plain_eval/gen_score — "
                 f"instantiate it (cpu_only legs emit nothing by design)")
        for arm in leg.get("arms") or []:
            steps = arm.get("steps") or [None]
            for step in steps:
                ckpt = ckpt_of(arm, step)
                if mode == "plain_eval":
                    if plain_tmpl_cmd is None:
                        fail(f"leg {leg['id']}: plain_eval but no template configured")
                    out.append(emit_plain_eval(leg, arm, step, ckpt,
                                               plain_tmpl_cmd, tmpl_spec["plain_eval"], prefix))
                else:
                    if gen_tmpl is None:
                        fail(f"leg {leg['id']}: gen_score but no GEN template configured")
                    out += emit_gen_score(leg, arm, step, ckpt, gen_tmpl, score_tmpl,
                                          gs.get("extra_substitutions") or [], prefix)

    ids = [e["id"] for e in out]
    if len(ids) != len(set(ids)):
        fail(f"duplicate entry ids: {[x for x in ids if ids.count(x) > 1]}")
    known = set(by_id) | set(ids)
    for e in out:
        for d in e.get("depends") or []:
            if d not in known:
                fail(f"{e['id']}: dependency {d!r} in neither live queue nor emitted set")
    with open(out_p, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    print("built", len(out), "entries ->", out_p)
    for e in out:
        print(e["id"], "depends", e.get("depends"))
    print("skipped_cpu_legs (command templates in REGRESSION_BATTERY.md):", skipped_cpu)
    return 0


def check_panels_on_worker(spec):
    """Optional Gate: run the existing panel_validate over every leg panel."""
    repo = os.path.dirname(os.path.dirname(os.path.dirname(
        os.path.dirname(os.path.abspath(__file__)))))
    pv = os.path.join(repo, "experiments", "r9", "next", "panel_validate.py")
    if not os.path.isfile(pv):
        fail(f"--check-panels: panel_validate.py not found at {pv}")
    import importlib.util
    s = importlib.util.spec_from_file_location("upb_panel_validate", pv)
    mod = importlib.util.module_from_spec(s)
    s.loader.exec_module(mod)
    for leg in spec.get("legs") or []:
        man = (leg.get("panel") or {}).get("manifest_by_reference")
        if not man:
            continue
        violations, warnings, n = mod.validate_panel(man)
        print(f"panel_validate {leg.get('id')}: rows={n} violations={len(violations)} warnings={len(warnings)}")
        if violations:
            fail(f"panel_validate FAIL for leg {leg.get('id')} ({man}): {violations[:5]}")


def main(argv):
    if argv and argv[0] == "check-replay":
        return cmd_check_replay(argv[1:])
    return cmd_emit(argv)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
