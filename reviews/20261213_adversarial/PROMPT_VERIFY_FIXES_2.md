You are an independent reviewer (role: Neon, high effort). SECOND verification: the corrections made after your first verification, whose summary rows are quoted below (A verdict tool NO-GO, B transfer helper NO-GO, C launcher GO WITH CHANGES, D trainer branch NO-GO, E runtime repository GO WITH CHANGES and blocked on a caller). Assume each correction is wrong until the code shows otherwise.

Note on E: you were right about the caller — the talker reports an empty list for a folder that declares no languages, so the first correction would have refused every legacy folder. Declared and undeclared are now told apart (`languages_declared` in the talker's info, `declared_languages()` before the check).
Note on D: the exclusion syntax was redesigned. Every item states its lengths: `X*` = the segment at every length; a length-marked item (`Xː`, `Xˑ`, extra-short) = exactly it; `X!` = exactly the short one; a BARE item is refused, because up to revision 6 it meant "every length" and reading it as "exactly X" would silently readmit the geminates of an old holdout. An item must be exactly one segment by the trainer's own segmenter.

For each of your rows: CLOSED / PARTLY / OPEN with the code location; then new defects of these corrections; then, for D, whether the exclusion now meets "exact phonetic segment exclusion including phonemic length and gemination, without collapsing meaningful length distinctions" (consider gemination written as a doubled segment across a boundary, a length mark inside an affricate or after a secondary articulation, and whether `keys_of` on the item equals the per-token key used on the rows); then mutations the tests let live; then a verdict per part (GO / GO WITH CHANGES / NO-GO) for: A, B, C merging/deploying; D becoming a pinned trainer revision AFTER its remaining items (stop-loss logging, source pin of the data-preparation code) — say what else you require; E merging to the runtime repository's main.
Give a table (part, item, status, severity, concrete input, minimal fix).

===== YOUR FIRST VERIFICATION: SUMMARY ROWS =====
| A | `twin_decoded_twin > twin_read` unchecked | Open (new) | High | `twin_read=24, twin_decoded_twin=25` | Add `above("twin_decoded_twin", "twin_read", ...)` in `counts()` |
| A | `absent_arm` not coverage-gated in `evaluator_status` | Open (new) | High | `absent_arm` `B` has `target_read=150, target_scored=1, marked_and_identity=0` | Require `absent_arm` to pass `coverage_min` (target & twin) in `evaluator_status()` |
| A | Vacuous gate thresholds accepted | Open (new) | Medium | Plan with `coverage_min=0, twin_false_alarm_max=1, twin_preserved_min=0` | Enforce `coverage_min > 0`, `twin_preserved_min > 0`, `twin_false_alarm_max < 1` |
| A | `legacy_count_only` schema collision & mislabeling | Open (new) | High | `judge(gated_plan, tables, legacy_count_only=True)` | Distinct schema `upb-cycle-verdicts/2-legacy-count-only`; don't run `twin_gates` (or refuse gated plan) in legacy mode |
| A | `TWIN_DAMAGED` vs `ABSENT` / `PRESENT_WITHOUT_ITS_ROWS` | Open (new) | Medium | `B` (`has:["B"]`) with `marked_and_identity=5, twin_marked=24, twin_decoded_twin=0` → `"ABSENT"` | Surface twin damage on `ABSENT`/`FORGOTTEN`/`NOT_ACQUIRED`; don't mask `PRESENT_WITHOUT_ITS_ROWS` |
| A | Surviving denominator/boundary mutations | Test gap | Medium | `twin_read=100, twin_scored=90, twin_decoded_twin=70, twin_marked=14` | Test `twin_scored != twin_read`, `cov_w=0.9`, negative/`>1` gates |
| B | `UPBSUM-END` sentinel passes `upb_fetch_missing` | Open (new) | High | `$man` containing `UPBSUM-END\n` (11 B) with corrupted `a.wav` | Strip `UPBSUM-END` from `sums_l`; validate `$man` format and presence of `./results.json` |
| B | `here`-no-manifest skips `odd`/`esc`/`^[0-9a-f]` checks | Open (new) | High | Peer & local contain `./a\b.wav` or local symlink `./extra` | Apply same symlink/special/escape/hex-prefix checks as fresh fetch |
| B | `$man.pending.$$` subshell race | Open (new) | Medium | `( upb_fetch A g ) & ( upb_fetch A g ) &` | Use `mktemp` for pending manifest and remove on `mv` failure |
| B | Missing tests for peer-has-more-files, `-F`, `-x` | Test gap | Medium | Matching `results.json` + missing `a.wav`; filename `a+b[0].wav` | Add tests for subset-of-peer, regex/prefix filenames, corrupt `$man` |
| C | `full` not `local` in `upb_guard_args` | Minor (new) | Low | Any `upb_guard_args` call | Declare `local a name f full` in [guards.sh](standalone/guards.sh#L106) |
| C | `--resume=` / `--recipe --resume` sets `RESUME=1` | Minor (new) | Low | `run_train.sh RUN P --resume=` | Require non-empty value on `--resume=*` and option-position parsing |
| C | Untested default copy, `kab` lang, full `--resume` | Test gap | Low | `kab_default.json` with `"language": "ar"` | Add unit tests for all three; verify `kab_default.json` hashes on workers |
| D | `atomic_extension_problems` strips `"ː"` | Open (U-17) | Critical | `--exclude-donor-segments aː` with `"aː"` in `atomic_fixed` vocab | Pass `excl_sets` and check `AC.is_excluded([base_key(k)], excl_sets)` in [acquire3.py](upbn/acquire3.py#L298) |
| D | Exclusion collapses short/long; misses `ˑ`/`\u0306`; accepts `tt`/`a:`/`a꞉` | Open (U-17) | Critical | `--exclude-donor-segments tt`, `a:`, `a꞉`, `zˤ` vs `zˤˑ`, or wanting short `a` without `aː` | Validate each item via `v2.segment_utterance` (must be 1 token, or explicit geminate handling); handle `ˑ`/`\u0306`; make exact match default or provide explicit length-wildcard syntax |
| D | Old-format `manifest_problem` allows role swap & breaks shared paths | Open (U-18) | High | Rev-6 ckpt resumed with `--donor-manifest` & `--donor-dev-manifest` swapped | Resolve roles from `ck["config"][role]` into `stored[path]`; guard non-dict `stored` |
| D | `parse_pairs` accepts whitespace-only pairs | Open (U-20) | Medium | `--twin-pairs " :  "` | Strip `parts[0]` and `parts[1]` before emptiness/equality checks |
| D | `upbn/argcheck.py` missing from `config["sources"]` | Open (new) | Medium | Any rev-7 run | Add `"argcheck.py"` to `config["sources"]` in [acquire3.py](upbn/acquire3.py#L643) |
| E | Broken symlink `manifest.json` treated as absent | Open (M-01) | High | `manifest.json -> /nonexistent` | Check `if not m.is_symlink() and not m.exists(): return {}` |
| E | `--keep-stress` short-circuits `manifest_keep_stress` | Open (M-01) | Medium | `--keep-stress` with `{"keep_stress": "yes"}` | Call `m_ks = manifest_keep_stress(a.model); keep_stress = a.keep_stress or m_ks` |
| E | `batch.py` caller of `check_manifest` unverified | Unverified (M-08) | High | Legacy folder where `batch.py` sets `tts.info["languages"] = []` | Inspect `batch.py` & all callers; ensure absent key → `None` (and reject explicit `"languages": null`) |
| E | `words_of` maps `""`/`0`/`False` to `"v1"` | Open (M-10) | Low | `words_of("a/b", "sw", "")` | Use `DEFAULT_G2P_TABLES if g2p_tables is None else g2p_tables` (after checking callers) |
| E | Test gaps (`OSError`, `manifest_g2p_tables` absent, `keep_stress` effect, `ˌstr`) | Test gap | Medium | Unreadable `manifest.json`; `{"keep_stress": 1}`; `"ˌstr"` | Add targeted regression tests in `test_g2p_versions.py` |

===== A: experiments/nc1/verdicts.py (full) =====
#!/usr/bin/env python3
"""Verdicts of an acquisition / retention cycle from its joint tables, by rules given as data (pure Python).

Why a tool: the verdicts of cycle NC1 were first worked out by hand from the tables. The rules below are the ones
written before the readouts (docs/NEXT_CYCLE.md); encoding them makes three mistakes impossible:
- a capability whose evaluator FAILED ITS OWN CONTROL (the arm that never saw it is not "absent") gets no verdict:
  every statement about it is UNSUPPORTED (fail-closed), whatever its numbers look like;
- a retention or acquisition verdict needs the JOINT count (marked AND identity); a table that holds only the
  marking is INCONCLUSIVE, never a success;
- a deleted or unread token is never counted as marked or identified: the counts are taken from the table's own
  fields and must not exceed the tokens read.

Since 2026-12-13 (schema upb-cycle-verdicts/2; independent adversarial review, finding U-06) a JOINT capability
also needs three gates, given in the plan and checked for every arm — a count alone was a verdict before, so an arm
that marked every plain twin, or one whose probe scored two thirds of its tokens, could read ACQUIRED:
- "coverage_min": target_scored / target_read AND twin_scored / twin_read must reach it, else INCONCLUSIVE
  (whatever the count says, absent included: too little was measured);
- "twin_false_alarm_max": twin_marked / twin_scored must not exceed it;
- "twin_preserved_min": twin_decoded_twin / twin_read must reach it;
  a count that would read ACQUIRED, RETAINED, PARTIAL or PRESENT_WITHOUT_ITS_ROWS with a twin gate failed reads
  TWIN_DAMAGED (the count verdict is kept beside it as "count_verdict"); twin counts missing = INCONCLUSIVE.
  Every joint entry also carries "twin": OK / DAMAGED / NOT_MEASURED, printed beside the verdict, so that an arm
  that is ABSENT, NOT_ACQUIRED, FORGOTTEN or PRESENT_WITHOUT_ITS_ROWS with a damaged twin shows it under its own name.
  The control arm (absent_arm) must pass the coverage gate too, or the evaluator is UNSUPPORTED. The gates must be
  able to refuse: coverage_min > 0, twin_preserved_min > 0, twin_false_alarm_max < 1.
A plan without the three gates is refused. The verdicts of cycle NC1 were computed before the gates existed: they
are reproduced only with legacy_count_only=True (command line: --legacy-count-only), and the output then says
"scope": "COUNT ONLY" under its own schema (upb-cycle-verdicts/2-legacy-count-only) — it must not be used for a new
readout, and it refuses a plan that has gates.
Every threshold of a plan must be a finite number (not a boolean); margins lie in [-1, 1], shares in [0, 1].

Tables are the JSON files written by experiments/r9/next/joint_table.py (systems -> contrast -> counts).
Plan (JSON):
  {"capabilities": {
     "A": {"table": "zx", "contrast": "zˤ|z", "kind": "joint", "acquired_min": 100, "spread": 18,
           "coverage_min": 0.9, "twin_false_alarm_max": 0.15, "twin_preserved_min": 0.75,
           "absent_arm": "B", "parent": "parent"},
     "B": {"table": "hx", "contrast": "ħ|h|ħ", "kind": "margin", "acquired_min": 0.60, "absent_max": 0.40,
           "control_arm": "A"}},
   "arms": {"A": {"has": ["A"]}, "B": {"has": ["B"]}, "AB": {"has": ["A", "B"], "retains": "A"}, ...}}
usage: verdicts.py [--legacy-count-only] PLAN.json OUT.json NAME=TABLE.json [NAME=TABLE.json ...]"""
import json
import math
import sys

COUNT_KEYS = ("target_read", "target_scored", "marked", "decoded_identity", "marked_and_identity", "twin_read", "twin_scored", "twin_marked", "twin_decoded_twin")

UNSUPPORTED, INCONCLUSIVE, TWIN_DAMAGED = "UNSUPPORTED", "INCONCLUSIVE", "TWIN_DAMAGED"
GATES = ("coverage_min", "twin_false_alarm_max", "twin_preserved_min")


def _num(cap: dict, key: str, lo=None, hi=None, strict_lo=False):
    """A plan threshold: present, a finite number that is not a boolean, inside its range. Else ValueError."""
    v = cap.get(key)
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        raise ValueError(f"plan threshold {key} = {v!r} is not a finite number")
    if (lo is not None and (v <= lo if strict_lo else v < lo)) or (hi is not None and v > hi):
        raise ValueError(f"plan threshold {key} = {v!r} is outside its range")
    return v


def check_capability(cap: dict, legacy_count_only: bool = False) -> None:
    """Refuse a capability whose rules are not usable numbers (pure)."""
    if cap.get("kind") not in ("joint", "margin"):
        raise ValueError(f"unknown capability kind {cap.get('kind')!r} (joint, margin)")
    if cap["kind"] == "joint":
        _num(cap, "spread", lo=0)
        _num(cap, "acquired_min", lo=0, strict_lo=True)
        missing = [g for g in GATES if g not in cap]
        if missing and not legacy_count_only:
            raise ValueError(f"a joint capability needs {missing}: a joint count alone is not a verdict")
        if legacy_count_only and not missing:
            raise ValueError("count-only mode is for the historical plan WITHOUT gates: a plan that has them is judged with them")
        if not missing:                                 # a gate that cannot refuse anything is not a gate
            _num(cap, "coverage_min", lo=0, hi=1, strict_lo=True)
            _num(cap, "twin_preserved_min", lo=0, hi=1, strict_lo=True)
            if not _num(cap, "twin_false_alarm_max", lo=0, hi=1) < 1:
                raise ValueError("plan threshold twin_false_alarm_max must be below 1")
    else:
        a, b = _num(cap, "absent_max", lo=-1, hi=1), _num(cap, "acquired_min", lo=-1, hi=1)
        if not a < b:
            raise ValueError("a margin capability needs absent_max < acquired_min")


def twin_gates(cap: dict, row: dict):
    """-> (state, detail) for a joint capability's row: "ok", "inconclusive" (too little measured, or the twin not
    measured) or "damaged" (false alarm above the ceiling, or the plain twin not preserved). Pure."""
    def share(a, b):
        return None if not row.get(b) or row.get(a) is None else row[a] / row[b]
    cov_t, cov_w = share("target_scored", "target_read"), share("twin_scored", "twin_read")
    fa, kept = share("twin_marked", "twin_scored"), share("twin_decoded_twin", "twin_read")
    detail = {"target_coverage": cov_t, "twin_coverage": cov_w, "twin_false_alarm": fa, "twin_preserved": kept}
    detail = {k: (None if v is None else round(v, 4)) for k, v in detail.items()}
    if cov_t is None or cov_t < cap["coverage_min"]:
        return "inconclusive", {**detail, "reason": "alignment coverage of the target under the floor"}
    if cov_w is None or fa is None or kept is None:
        return "inconclusive", {**detail, "reason": "the plain twin was not measured"}
    if cov_w < cap["coverage_min"]:
        return "inconclusive", {**detail, "reason": "alignment coverage of the twin under the floor"}
    if fa > cap["twin_false_alarm_max"]:
        return "damaged", {**detail, "reason": "the plain twin is judged marked above the ceiling"}
    if kept < cap["twin_preserved_min"]:
        return "damaged", {**detail, "reason": "the plain twin is not decoded as itself often enough"}
    return "ok", detail


def counts(table: dict, arm: str, contrast: str):
    """The contrast's counts for one arm, or None. Refuses counts that cannot be right (pure)."""
    row = ((table.get("systems") or {}).get(arm) or {}).get(contrast)
    if row is None:
        return None
    def above(a, b, what):
        if row.get(a) is not None and row.get(b) is not None and row[a] > row[b]:
            raise ValueError(f"{arm} {contrast}: {a} = {row[a]} exceeds {b} = {row[b]} ({what})")

    for k in COUNT_KEYS:                           # the COUNTS only: other fields of a row may be any number
        v = row.get(k)
        if v is None:
            continue
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0:
            raise ValueError(f"{arm} {contrast}: {k} = {v!r} is not a count")
    above("target_scored", "target_read", "the probe cannot score more tokens than were read")
    above("marked", "target_scored", "marked tokens are scored tokens")
    above("marked_and_identity", "target_scored", "joint tokens are scored tokens")
    above("marked_and_identity", "marked", "joint tokens are marked tokens")
    above("marked_and_identity", "decoded_identity", "joint tokens are identified tokens")
    above("decoded_identity", "target_read", "identified tokens are read tokens")
    above("twin_scored", "twin_read", "the probe cannot score more twin tokens than were read")
    above("twin_marked", "twin_scored", "marked twin tokens are scored twin tokens")
    above("twin_decoded_twin", "twin_read", "twin tokens decoded as the twin are read twin tokens")
    return row


def margin(row: dict):
    """Marked recall minus the twin's false-alarm rate, or None when either denominator is empty (pure)."""
    if not row or not row.get("target_scored") or not row.get("twin_scored") or row.get("marked") is None or row.get("twin_marked") is None:
        return None
    return row["marked"] / row["target_scored"] - row["twin_marked"] / row["twin_scored"]


def evaluator_status(cap: dict, tables: dict) -> dict:
    """Is the capability's measure usable? A 'margin' capability must show its control arm (never trained on it)
    BELOW the absence ceiling; a 'joint' capability must have joint counts in the table for its absent arm."""
    t = tables.get(cap["table"])
    if t is None:
        return {"status": UNSUPPORTED, "reason": f"table {cap['table']} not given"}
    if cap["kind"] == "margin":
        ctrl = cap.get("control_arm")
        m = margin(counts(t, ctrl, cap["contrast"])) if ctrl else None
        if m is None:
            return {"status": UNSUPPORTED, "reason": "no control arm measured: the measure was never shown to read 'absent'"}
        if m > cap["absent_max"]:
            return {"status": UNSUPPORTED, "control_arm": ctrl, "control_margin": round(m, 4),
                    "reason": f"the control arm, which never trained the capability, reads {m:.2f} (ceiling for 'absent': {cap['absent_max']})"}
        return {"status": "SUPPORTED", "control_arm": ctrl, "control_margin": round(m, 4)}
    row = counts(t, cap.get("absent_arm"), cap["contrast"]) if cap.get("absent_arm") else None
    v = value(cap, row)
    if v is None:
        return {"status": UNSUPPORTED, "reason": "no joint count (or no scored token) for the arm that never trained the capability"}
    if all(g in cap for g in GATES):                   # the control arm is a measurement too: unmeasured is not "absent"
        state, detail = twin_gates(cap, row)
        if state == "inconclusive":
            return {"status": UNSUPPORTED, "absent_arm": cap["absent_arm"], "absent_level": v, "gates": detail,
                    "reason": f"the arm that never trained the capability was not measured enough ({detail['reason']})"}
    if v + cap["spread"] >= cap["acquired_min"]:      # the control must read ABSENT, as for a margin capability
        return {"status": UNSUPPORTED, "absent_arm": cap["absent_arm"], "absent_level": v,
                "reason": f"the arm that never trained the capability reads {v}, within {cap['spread']} of the acquisition threshold {cap['acquired_min']}"}
    return {"status": "SUPPORTED", "absent_arm": cap["absent_arm"], "absent_level": v}


def value(cap: dict, row: dict):
    if row is None:
        return None
    if cap["kind"] == "margin":
        return margin(row)
    if not row.get("target_read") or not row.get("target_scored"):
        return None                                # nothing read or scored: no measurement, never a zero
    return row.get("marked_and_identity")          # joint only: marking alone is not a value of this capability


def judge(plan: dict, tables: dict, legacy_count_only: bool = False) -> dict:
    out = {"schema": "upb-cycle-verdicts/2-legacy-count-only" if legacy_count_only else "upb-cycle-verdicts/2", "evaluators": {}, "arms": {},
           "scope": "COUNT ONLY: twin false alarm, twin preservation and coverage are NOT gated (historical plan)" if legacy_count_only
           else "joint verdicts gated on coverage, twin false alarm and twin preservation"}
    for name, cap in plan["capabilities"].items():
        check_capability(cap, legacy_count_only)
        out["evaluators"][name] = evaluator_status(cap, tables)
    for arm, spec in plan["arms"].items():
        res = {}
        for name, cap in plan["capabilities"].items():
            ev = out["evaluators"][name]
            t = tables.get(cap["table"])
            row = counts(t, arm, cap["contrast"]) if t else None
            v = value(cap, row)
            entry = {"value": None if v is None else round(v, 4)}
            if row is not None and cap["kind"] == "joint":
                entry["marked"] = row.get("marked")
            if ev["status"] != "SUPPORTED":
                entry["verdict"] = UNSUPPORTED
            elif v is None:
                entry["verdict"] = INCONCLUSIVE
                entry["reason"] = "arm not in the table" if row is None else \
                    ("no token scored on one side of the pair" if cap["kind"] == "margin" else "no joint count or no scored token (marking alone is not a verdict)")
            elif cap["kind"] == "joint":
                absent = ev["absent_level"]
                if spec.get("retains") == name:
                    entry["verdict"] = "RETAINED" if v >= cap["acquired_min"] else "FORGOTTEN" if v <= absent + cap["spread"] else "PARTIAL"
                elif name in spec.get("has", ()):
                    entry["verdict"] = "ACQUIRED" if v >= cap["acquired_min"] else "NOT_ACQUIRED" if v <= absent + cap["spread"] else "PARTIAL"
                else:
                    entry["verdict"] = "ABSENT" if v <= absent + cap["spread"] else "PRESENT_WITHOUT_ITS_ROWS"
                if all(g in cap for g in GATES):                # absent only under legacy_count_only (checked above)
                    state, detail = twin_gates(cap, row)
                    entry["gates"] = detail
                    entry["twin"] = {"ok": "OK", "damaged": "DAMAGED", "inconclusive": "NOT_MEASURED"}[state]
                    if state == "inconclusive":
                        entry["count_verdict"], entry["verdict"] = entry["verdict"], INCONCLUSIVE
                    elif state == "damaged" and entry["verdict"] in ("ACQUIRED", "RETAINED", "PARTIAL"):
                        entry["count_verdict"], entry["verdict"] = entry["verdict"], TWIN_DAMAGED
                    # ABSENT / NOT_ACQUIRED / FORGOTTEN / PRESENT_WITHOUT_ITS_ROWS keep their name (a leak must stay a
                    # leak, an absence an absence): the twin's state is in "twin" and is printed beside every verdict
            else:
                if name in spec.get("has", ()) or spec.get("retains") == name:
                    entry["verdict"] = ("RETAINED" if spec.get("retains") == name else "ACQUIRED") if v >= cap["acquired_min"] else \
                        ("FORGOTTEN" if spec.get("retains") == name else "NOT_ACQUIRED") if v <= cap["absent_max"] else "PARTIAL"
                else:
                    entry["verdict"] = "ABSENT" if v <= cap["absent_max"] else "PRESENT_WITHOUT_ITS_ROWS"
            res[name] = entry
        out["arms"][arm] = res
    return out


def main(argv):
    legacy = "--legacy-count-only" in argv
    argv = [x for x in argv if x != "--legacy-count-only"]
    if len(argv) < 3:
        print(__doc__, file=sys.stderr); return 2
    plan = json.load(open(argv[0], encoding="utf-8"))
    tables = {x.split("=", 1)[0]: json.load(open(x.split("=", 1)[1], encoding="utf-8")) for x in argv[2:]}
    out = judge(plan, tables, legacy_count_only=legacy)
    print(f"scope: {out['scope']}")
    json.dump(out, open(argv[1], "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    for name, ev in out["evaluators"].items():
        print(f"evaluator of {name}: {ev['status']}" + (f" — {ev['reason']}" if ev.get("reason") else ""))
    for arm, res in out["arms"].items():
        print(f"{arm:10} " + "   ".join(f"{k}: {v['verdict']} ({v['value']})" + (f" twin {v['twin']}" if "twin" in v else "") for k, v in res.items()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

===== A: new tests (diff) =====
diff --git a/tests/test_nc1_verdicts.py b/tests/test_nc1_verdicts.py
index cd2d7a3..46d4eaf 100644
--- a/tests/test_nc1_verdicts.py
+++ b/tests/test_nc1_verdicts.py
@@ -90,7 +90,7 @@ def test_stored_tables_of_cycle_nc1_reproduce_the_readout():
     with pytest.raises(ValueError):                              # the historical plan has no gates: refused for a new readout
         V.judge(p, t)
     out = V.judge(p, t, legacy_count_only=True)
-    assert out["scope"].startswith("COUNT ONLY") and out["schema"] == "upb-cycle-verdicts/2"
+    assert out["scope"].startswith("COUNT ONLY") and out["schema"] == "upb-cycle-verdicts/2-legacy-count-only"
     assert out["evaluators"]["B"]["status"] == V.UNSUPPORTED and out["evaluators"]["B"]["control_margin"] == pytest.approx(0.7047, abs=1e-3)
     a = {arm: (v["A"]["verdict"], v["A"]["value"]) for arm, v in out["arms"].items() if v["A"]["value"] is not None}
     assert a["A"] == ("ACQUIRED", 110) and a["B"] == ("ABSENT", 5) and a["AB"] == ("PARTIAL", 89)
@@ -202,7 +202,7 @@ def test_case_each_gate_decides_at_its_threshold_and_missing_twin_counts_are_inc
         assert verdict(**{missing: None}) == V.INCONCLUSIVE, missing
     assert verdict(twin_read=0, twin_scored=0, twin_marked=0, twin_decoded_twin=0) == V.INCONCLUSIVE
     assert verdict(marked_and_identity=60, marked=60, twin_marked=40) == V.TWIN_DAMAGED     # a PARTIAL count with a damaged twin
-    assert verdict(marked_and_identity=5, marked=5, twin_marked=40) == "NOT_ACQUIRED"       # nothing acquired: the twin gate does not rename a failure
+    assert verdict(marked_and_identity=5, marked=5, twin_marked=40) == "NOT_ACQUIRED"       # nothing acquired: the name stays, the twin's state is beside it
     assert verdict(marked_and_identity=5, marked=5, target_scored=100) == V.INCONCLUSIVE    # but too little measured is never ABSENT / NOT_ACQUIRED
 
 
@@ -220,3 +220,59 @@ def test_case_a_plan_without_gates_or_with_unusable_thresholds_is_refused():
     p = plan(); p["capabilities"]["B"].update(absent_max=0.6, acquired_min=0.6)
     with pytest.raises(ValueError):
         V.judge(p, tables())
+
+
+# --- verification review of the fixes above (2026-12-13) -----------------------------------------------------------------
+def gated(**change):
+    r = {"target_read": 150, "target_scored": 150, "marked": 120, "decoded_identity": 130, "marked_and_identity": 110,
+         "twin_read": 100, "twin_scored": 100, "twin_marked": 5, "twin_decoded_twin": 90}
+    r.update(change)
+    return r
+
+
+def test_case_the_control_arm_must_be_measured_or_the_evaluator_is_unsupported():
+    t = tables(); t["zx"]["systems"]["B"]["zˤ|z"] = gated(target_scored=1, marked=0, decoded_identity=0, marked_and_identity=0, twin_scored=1, twin_marked=0, twin_decoded_twin=1)
+    out = V.judge(plan(), t)
+    assert out["evaluators"]["A"]["status"] == V.UNSUPPORTED and "not measured enough" in out["evaluators"]["A"]["reason"]
+    assert all(v["A"]["verdict"] == V.UNSUPPORTED for v in out["arms"].values())
+    t["zx"]["systems"]["B"]["zˤ|z"] = gated(marked=5, decoded_identity=121, marked_and_identity=5, twin_scored=None)   # the control's twin not measured
+    assert V.judge(plan(), t)["evaluators"]["A"]["status"] == V.UNSUPPORTED
+
+
+def test_case_gates_that_cannot_refuse_are_refused_and_count_only_mode_is_its_own_schema():
+    for key, bad in (("coverage_min", 0), ("coverage_min", 0.0), ("twin_preserved_min", 0), ("twin_false_alarm_max", 1), ("twin_false_alarm_max", 1.0), ("coverage_min", -0.1)):
+        p = plan(); p["capabilities"]["A"][key] = bad
+        with pytest.raises(ValueError):
+            V.judge(p, tables())
+    with pytest.raises(ValueError):                                # a plan WITH gates is never judged count-only
+        V.judge(plan(), tables(), legacy_count_only=True)
+    assert V.judge(plan(), tables())["schema"] == "upb-cycle-verdicts/2"
+
+
+def test_case_a_damaged_twin_shows_under_every_verdict_name_and_a_leak_stays_a_leak():
+    t = tables()
+    t["zx"]["systems"]["B"]["zˤ|z"] = gated(marked=5, decoded_identity=121, marked_and_identity=5)                    # the control: absent, twin fine
+    t["zx"]["systems"]["A"]["zˤ|z"] = gated(marked=5, decoded_identity=100, marked_and_identity=5, twin_marked=100, twin_decoded_twin=0)
+    t["zx"]["systems"]["BA"]["zˤ|z"] = gated(twin_marked=60)
+    p = plan(); p["arms"]["X"] = {"has": ["B"]}                                                                     # an arm that should NOT have capability A
+    t["zx"]["systems"]["X"] = {"zˤ|z": gated(marked=90, decoded_identity=120, marked_and_identity=80, twin_marked=60)}
+    t["hx"]["systems"]["X"] = t["hx"]["systems"]["B"]
+    a = V.judge(p, t)["arms"]
+    assert (a["A"]["A"]["verdict"], a["A"]["A"]["twin"]) == ("NOT_ACQUIRED", "DAMAGED")                              # nothing acquired AND the twin destroyed: both visible
+    assert (a["X"]["A"]["verdict"], a["X"]["A"]["twin"]) == ("PRESENT_WITHOUT_ITS_ROWS", "DAMAGED")                  # a leak is not renamed
+    assert (a["BA"]["A"]["verdict"], a["BA"]["A"]["count_verdict"], a["BA"]["A"]["twin"]) == (V.TWIN_DAMAGED, "ACQUIRED", "DAMAGED")
+    assert a["B"]["A"]["verdict"] == "ABSENT" and a["B"]["A"]["twin"] == "OK"
+
+
+def test_case_twin_rates_use_their_own_denominators():
+    """twin false alarm over SCORED twins, twin preservation over READ twins, twin coverage scored / read."""
+    def v(**c):
+        t = tables(); t["zx"]["systems"]["A"]["zˤ|z"] = gated(**c)
+        e = V.judge(plan(), t)["arms"]["A"]["A"]
+        return e["verdict"], e["gates"]
+    verdict, g = v(twin_read=100, twin_scored=90, twin_marked=13, twin_decoded_twin=75)
+    assert verdict == "ACQUIRED" and g["twin_coverage"] == 0.9 and g["twin_false_alarm"] == pytest.approx(13 / 90, abs=1e-4) and g["twin_preserved"] == 0.75
+    assert v(twin_read=100, twin_scored=90, twin_marked=14, twin_decoded_twin=75)[0] == V.TWIN_DAMAGED       # 14 / 90 > 0.15 although 14 / 100 is not
+    assert v(twin_read=100, twin_scored=89, twin_marked=5, twin_decoded_twin=80)[0] == V.INCONCLUSIVE
+    with pytest.raises(ValueError):
+        v(twin_read=24, twin_scored=24, twin_decoded_twin=25)

===== B: experiments/nc1/fetch.sh (full) =====
# Sourced by collect.sh and preserve_score.sh (needs X = the cycle's runtime directory and UPB_PEER_SSH).
# upb_fetch ARM NAME   bring $X/ARM/NAME (a finished generation directory: it holds results.json) from the peer.
#   returns 0 = present here (already, or fetched now), 1 = the peer does not have it (yet), 2 = error
# The transfer goes into a temporary directory beside the destination and is moved into place only when (a) both
# ends of the pipe succeeded, (b) the tree holds regular files and directories only, and (c) the list of files with
# the SHA-256 of each one equals the list computed on the peer. The verified list is kept beside the directory
# (NAME.fetch_manifest.sha256). Anything else is an error: the partial directory is set aside as
# .fetch_failed_NAME.<time>.<pid>.<id> and nothing is published. A peer that cannot be reached is an error, not
# "not ready".
# Third review (2026-12-13): the earlier byte total went through awk's default number format, and under `set -e` a
# failed pipe ended the caller before the partial directory was set aside. Fourth review: two calls for the same
# directory could nest one copy inside the other (the move is now a rename(2), which fails on an existing
# non-empty directory; the copy that lost is kept as .fetch_duplicate_*); links and special files were neither
# compared nor safe (refused); a file name sha256sum has to escape (backslash, newline) is refused, not skipped.
# Adversarial review of 2026-12-13: a directory already here with a results.json was taken as verified. It now is
# only if it still equals its verified list; without a list the peer is asked (generated here = the peer lacks it).
# No step can end a caller that runs with errexit, nounset or pipefail: every command that may fail is the
# condition of an `if` or the left side of `||`, and no variable is read unset.
upb_fetch_sums() {            # DIR -> sorted "sha256  ./path" lines of every file under DIR, then a marker line
  ( cd "$1" && bash -o pipefail -c 'find . -type f -print0 | LC_ALL=C sort -z | xargs -0 -r sha256sum' && echo UPBSUM-END )
}
upb_fetch_missing() {         # LIST_FILE SUMS_TEXT -> 0 every line of the list is among the sums; 1 some are not (first three printed); 2 error
  local out rc=0
  out=$(grep -aFxv -f <(printf '%s\n' "$2") "$1") || rc=$?      # grep: 0 = lines selected (missing ones), 1 = none, 2 = error
  if [[ "$rc" == 1 ]]; then return 0; fi
  if [[ "$rc" == 0 ]]; then printf '%s\n' "$out" | head -3 | tr '\n' ' '; return 1; fi
  return 2
}
upb_fetch_list_ok() {         # LIST_TEXT -> 0 when it is a usable checksum list: only "sha256  ./path" lines, results.json among them
  local t=$1
  [[ -n "$t" ]] || return 1
  if printf '%s\n' "$t" | grep -aqvE '^[0-9a-f]{64}  \./.+$'; then return 1; fi
  printf '%s\n' "$t" | grep -aqE '^[0-9a-f]{64}  \./results\.json$'
}
upb_fetch_tree_problem() {    # DIR -> prints why a tree is not transferable (links, special files, escaped names), nothing when fine
  local odd esc
  odd=$(find "$1" -mindepth 1 ! -type f ! -type d -print 2> /dev/null | head -3 | tr '\n' ' ') || odd="(the tree could not be listed)"
  esc=$(find "$1" -mindepth 1 \( -name '*\\*' -o -name '*
*' \) -print 2> /dev/null | head -c 200) || esc="(the tree could not be listed)"
  if [[ -n "$odd" ]]; then printf '%s' "links or special files: $odd"; elif [[ -n "$esc" ]]; then printf '%s' "a file name with a backslash or a newline"; fi
}
upb_fetch() {
  local arm=${1:-} name=${2:-} dst tmp rc ps sums_r sums_l why so odd esc nl nr stamp
  if [[ -z "${X:-}" || -z "${UPB_PEER_SSH:-}" ]]; then echo "fetch error: X and UPB_PEER_SSH must be set" >&2; return 2; fi
  local LC_ALL=C
  so=(-o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=15 -o ServerAliveCountMax=4)
  # names start with a letter or a digit: "..", "." and a leading "-" (an option for tar) are not names
  if ! [[ "$arm" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ && "$name" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]]; then echo "refused: '$arm' / '$name' is not a plain name" >&2; return 2; fi
  dst="$X/$arm/$name"
  local man="$X/$arm/$name.fetch_manifest.sha256" here=0 miss
  if [[ -s "$dst/results.json" ]]; then here=1; fi
  if (( here )) && [[ -s "$man" ]]; then
    # fetched and verified before: every file of its list must still be here with the same checksum (files added
    # here later, e.g. by the scorer, are not part of the transfer)
    sums_l=$(upb_fetch_sums "$dst") || sums_l=""
    if [[ "$sums_l" != *$'\n'UPBSUM-END ]] || ! upb_fetch_list_ok "$(cat "$man")"; then
      echo "fetch error: $arm/$name: its verified list $man is not a usable list, or the directory could not be read" >&2; return 2
    fi
    sums_l=${sums_l%$'\n'UPBSUM-END}                      # the marker is not a file: it must never match a line of the list
    rc=0; miss=$(upb_fetch_missing "$man" "$sums_l") || rc=$?
    if [[ "$rc" == 0 ]]; then return 0; fi
    echo "fetch error: $arm/$name no longer equals its verified list $man (first differences: $miss)" >&2; return 2
  fi
  rc=0; ssh "${so[@]}" "$UPB_PEER_SSH" "test -s ~/upb-runtime/exp/nc1/$arm/$name/results.json" || rc=$?
  if (( here )); then
    # here without a verified list: generated here (the peer does not have it), or a transfer from before the lists
    # existed, or an interrupted one. Only the peer can tell; an unreachable peer is not a yes.
    if [[ "$rc" == 1 ]]; then return 0; fi
    if [[ "$rc" != 0 ]]; then echo "fetch error: $arm/$name is here without a verified list and the peer cannot be asked (ssh exit $rc)" >&2; return 2; fi
    sums_r=$(ssh "${so[@]}" "$UPB_PEER_SSH" "cd ~/upb-runtime/exp/nc1/$arm/$name && bash -o pipefail -c 'find . -type f -print0 | LC_ALL=C sort -z | xargs -0 -r sha256sum' && echo UPBSUM-END") || sums_r=""
    sums_r=$(printf '%s\n' "$sums_r" | grep -aE '^(.?[0-9a-f]{64}  .+|UPBSUM-END)$') || sums_r=""
    sums_l=$(upb_fetch_sums "$dst") || sums_l=""
    if [[ "$sums_r" != *$'\n'UPBSUM-END || "$sums_l" != *$'\n'UPBSUM-END ]]; then echo "fetch error: $arm/$name: the list of checksums could not be computed on one side" >&2; return 2; fi
    sums_r=${sums_r%$'\n'UPBSUM-END}; sums_l=${sums_l%$'\n'UPBSUM-END}
    why=$(upb_fetch_tree_problem "$dst") || true          # the same refusals as for a fresh transfer
    if [[ -n "$why" ]] || ! upb_fetch_list_ok "$sums_r"; then
      echo "fetch error: $arm/$name is here without a verified list and cannot get one (${why:-the list of the peer has a line that is not a plain checksum of a file})" >&2; return 2
    fi
    local pend; if ! pend=$(mktemp "$man.pending.XXXXXX") || ! printf '%s\n' "$sums_r" > "$pend"; then rm -f "${pend:-}"; echo "fetch error: $arm/$name: its list could not be written" >&2; return 2; fi
    rc=0; miss=$(upb_fetch_missing "$pend" "$sums_l") || rc=$?
    if [[ "$rc" != 0 ]]; then rm -f "$pend"; echo "fetch error: $arm/$name is here but differs from the peer's (first differences: $(printf '%s' "$miss" | tr '\n' ' ')); it is left in place: set it aside by hand and fetch again" >&2; return 2; fi
    if ! mv "$pend" "$man"; then rm -f "$pend"; echo "fetch error: $arm/$name equals the peer's but its list could not be written" >&2; return 2; fi
    return 0
  fi
  if [[ "$rc" == 1 ]]; then return 1; fi
  if [[ "$rc" != 0 ]]; then echo "fetch error: the peer could not be asked about $arm/$name (ssh exit $rc)" >&2; return 2; fi
  if ! mkdir -p "$X/$arm" || ! tmp=$(mktemp -d "$X/$arm/.fetch_$name.XXXXXX"); then echo "fetch error: no temporary directory under $X/$arm" >&2; return 2; fi
  stamp="$(date -u +%Y%m%dT%H%M%SZ).$$.${tmp##*.}"; why=""; nl="?"; nr="?"
  if ssh "${so[@]}" "$UPB_PEER_SSH" "cd ~/upb-runtime/exp/nc1/$arm && tar cf - -- $name" | tar xf - -C "$tmp"; then ps=("${PIPESTATUS[@]}"); else ps=("${PIPESTATUS[@]}"); fi
  odd=$(find "$tmp" -mindepth 1 ! -type f ! -type d -print 2> /dev/null | head -3 | tr '\n' ' ') || odd="(the transferred tree could not be listed)"
  esc=$(find "$tmp" -mindepth 1 \( -name '*\\*' -o -name '*
*' \) -print 2> /dev/null | head -c 200) || esc="(the transferred tree could not be listed)"
  if [[ "${ps[0]}" != 0 || "${ps[1]}" != 0 ]]; then why="the transfer did not complete (ssh exit ${ps[0]}, tar exit ${ps[1]})"
  elif [[ -n "$odd" ]]; then why="links or special files are not transferable: $odd"
  elif [[ -n "$esc" ]]; then why="a file name with a backslash or a newline is not transferable"
  elif [[ ! -s "$tmp/$name/results.json" ]]; then why="the transferred directory has no results.json"
  else
    sums_r=$(ssh "${so[@]}" "$UPB_PEER_SSH" "cd ~/upb-runtime/exp/nc1/$arm/$name && bash -o pipefail -c 'find . -type f -print0 | LC_ALL=C sort -z | xargs -0 -r sha256sum' && echo UPBSUM-END") || sums_r=""
    sums_l=$(upb_fetch_sums "$tmp/$name") || sums_l=""
    # only checksum lines and the marker count (a login banner is not part of the list); the marker proves the list is whole
    sums_r=$(printf '%s\n' "$sums_r" | grep -aE '^(.?[0-9a-f]{64}  .+|UPBSUM-END)$') || sums_r=""
    nl=$(printf '%s\n' "$sums_l" | grep -ac '^[0-9a-f]') || true
    nr=$(printf '%s\n' "$sums_r" | grep -ac '^[0-9a-f]') || true
    if [[ "$sums_r" != *$'\n'UPBSUM-END || "$sums_l" != *$'\n'UPBSUM-END ]]; then why="the list of checksums could not be computed on one side"
    elif printf '%s\n' "$sums_l" "$sums_r" | grep -aqv -e '^[0-9a-f]' -e '^UPBSUM-END$'; then why="a file name that sha256sum has to escape (backslash, newline) is not transferable"
    elif [[ "$sums_r" != "$sums_l" ]]; then why="files or checksums differ from the peer's (${nl:-?} files here, ${nr:-?} on the peer)"
    fi
  fi
  if [[ -z "$why" ]]; then
    if [[ -s "$dst/results.json" ]]; then                     # another call published it meanwhile: this copy is kept aside, never merged
      mv "$tmp" "$X/$arm/.fetch_duplicate_$name.$stamp" || true; return 0
    fi
    if [[ -e "$dst" || -L "$dst" ]] && ! mv "$dst" "$dst.partial_$stamp"; then why="an unfinished $dst could not be set aside"
    elif ! printf '%s\n' "$sums_l" | grep -av '^UPBSUM-END$' > "$X/$arm/$name.fetch_manifest.sha256.pending.$stamp"; then why="the manifest could not be written"
    # rename(2) fails when the destination exists and is not empty: a concurrent call is never nested inside it
    elif ! "${UPB_PY:-python3}" -c 'import os, sys; os.rename(sys.argv[1], sys.argv[2])' "$tmp/$name" "$dst" 2> /dev/null; then
      rm -f "$X/$arm/$name.fetch_manifest.sha256.pending.$stamp" || true
      if [[ -s "$dst/results.json" ]]; then mv "$tmp" "$X/$arm/.fetch_duplicate_$name.$stamp" || true; return 0; fi
      why="the verified directory could not be moved into place"
    elif ! mv "$X/$arm/$name.fetch_manifest.sha256.pending.$stamp" "$X/$arm/$name.fetch_manifest.sha256"; then
      echo "fetch error: $arm/$name is in place but its manifest could not be written" >&2; rmdir "$tmp" || true; return 2
    else
      rmdir "$tmp" || true
      echo "fetched $arm $name (${nl:-?} files, checksums equal to the peer's)" || true
      return 0
    fi
  fi
  echo "fetch error: $arm/$name: $why" >&2 || true
  mv "$tmp" "$X/$arm/.fetch_failed_$name.$stamp" || true
  return 2
}

===== B: new tests (diff) =====
diff --git a/tests/test_nc1_fetch.py b/tests/test_nc1_fetch.py
index 80719dc..4035e2f 100644
--- a/tests/test_nc1_fetch.py
+++ b/tests/test_nc1_fetch.py
@@ -207,3 +207,49 @@ def test_a_fetched_directory_that_changed_afterwards_is_refused(tmp_path):
     assert "RC=2" in r.stdout and "no longer equals its verified list" in r.stderr
     (x / "A/g/a.wav").unlink()
     assert "RC=2" in fetch(tmp_path)[0].stdout
+
+
+# --- verification review of the fixes above (2026-12-13) -----------------------------------------------------------------
+def test_case_a_list_that_holds_only_the_end_marker_or_is_not_a_list_verifies_nothing(tmp_path):
+    """A list holding the marker line alone matched the marker of the local sums: a corrupted file passed."""
+    r, x = fetch(tmp_path)
+    assert "RC=0" in r.stdout
+    (x / "A/g/a.wav").write_bytes(b"corrupted")
+    good = (x / "A/g.fetch_manifest.sha256").read_text()
+    for bad in ("UPBSUM-END\n", "", "not a list\n", good.splitlines()[0] + "\n" if "results.json" not in good.splitlines()[0] else good.splitlines()[1] + "\n", good + "UPBSUM-END\n"):
+        (x / "A/g.fetch_manifest.sha256").write_text(bad)
+        r, _ = fetch(tmp_path, mode="unreachable")
+        assert "RC=2" in r.stdout, (bad[:40], r.stdout, r.stderr)
+    (x / "A/g.fetch_manifest.sha256").write_text(good)
+    assert "RC=2" in fetch(tmp_path, mode="unreachable")[0].stdout          # the right list still sees the corrupted file
+
+
+def test_case_a_directory_here_that_holds_only_part_of_the_peers_files_is_refused(tmp_path):
+    peer, x, _ = world(tmp_path)
+    (x / "A/g").mkdir(parents=True)
+    (x / "A/g/results.json").write_text((peer / "upb-runtime/exp/nc1/A/g/results.json").read_text())   # the same results file, the audio missing
+    r, x = fetch(tmp_path)
+    assert "RC=2" in r.stdout and "differs from the peer" in r.stderr and not (x / "A/g.fetch_manifest.sha256").exists()
+    assert not [p for p in (x / "A").iterdir() if ".pending." in p.name]
+
+
+def test_file_names_with_pattern_characters_are_compared_literally(tmp_path):
+    import shutil
+    peer, x, _ = world(tmp_path)
+    g = peer / "upb-runtime/exp/nc1/A/g"
+    (g / "a+b[0].wav").write_bytes(b"one"); (g / "a.b.wav").write_bytes(b"two")
+    shutil.copytree(g, x / "A/g")
+    assert "RC=0" in fetch(tmp_path)[0].stdout                              # a legacy copy equal to the peer's gets its list
+    (x / "A/g/a+b[0].wav").write_bytes(b"ONE")
+    assert "RC=2" in fetch(tmp_path, mode="unreachable")[0].stdout
+    (x / "A/g/a+b[0].wav").write_bytes(b"one"); (x / "A/g/axb.wav").write_bytes(b"two"); (x / "A/g/a.b.wav").unlink()   # "a.b" must not match "axb"
+    assert "RC=2" in fetch(tmp_path, mode="unreachable")[0].stdout
+
+
+def test_case_a_directory_here_without_a_list_is_refused_when_it_holds_a_link(tmp_path):
+    import shutil
+    peer, x, _ = world(tmp_path)
+    shutil.copytree(peer / "upb-runtime/exp/nc1/A/g", x / "A/g")
+    os.symlink("/nonexistent", x / "A/g/extra")
+    r, x = fetch(tmp_path)
+    assert "RC=2" in r.stdout and "links or special files" in r.stderr and not (x / "A/g.fetch_manifest.sha256").exists()

===== C: diff =====
diff --git a/standalone/guards.sh b/standalone/guards.sh
index bc9be79..4c4eb28 100644
--- a/standalone/guards.sh
+++ b/standalone/guards.sh
@@ -103,7 +103,7 @@ PY
 # accepts unambiguous abbreviations), so a trailing --donor-manifest, --out or --step 1000 would pass every guard and
 # then train something else (independent review, 2026-12-13). usage: upb_guard_args "$@"   (the trainer options)
 upb_guard_args() {
-  local a name f; local forbidden=(--parent --model-dir --pocket-root --donor-manifest --donor-dev-manifest --donor-language --replay-manifest --replay-dev-manifest --out)
+  local a name f full; local forbidden=(--parent --model-dir --pocket-root --donor-manifest --donor-dev-manifest --donor-language --replay-manifest --replay-dev-manifest --out)
   for a in "$@"; do
     [[ "$a" == --* ]] || continue
     name=${a%%=*}
diff --git a/standalone/run_train.sh b/standalone/run_train.sh
index 105a2b1..7192925 100755
--- a/standalone/run_train.sh
+++ b/standalone/run_train.sh
@@ -19,6 +19,7 @@ for ((i = 0; i < ${#args[@]}; i++)); do
   case "${args[i]}" in --steps) STEPS=${args[i+1]:-} ;; --steps=*) STEPS=${args[i]#--steps=} ;; --save-every|--save-every=*) HAS_SAVE=1 ;; esac
 done
 RESUME=0; for x in "$@"; do [[ "$x" == --resume || "$x" == --resume=* ]] && RESUME=1; done
+for x in "$@"; do if [[ "$x" == --resume= ]]; then echo "refused: --resume= has no checkpoint" >&2; exit 4; fi; done
 # without --resume a directory that already holds a result is never written again (a stopped run also writes one):
 # checked BEFORE the guards, which write their records into the run directory
 if (( ! RESUME )) && [[ -e "$RUN/train/results.json" ]]; then echo "$RUN/train holds a finished or stopped run (use --resume to continue it)" >&2; exit 6; fi
diff --git a/tests/test_standalone_guards.py b/tests/test_standalone_guards.py
index ed362f9..b095a96 100644
--- a/tests/test_standalone_guards.py
+++ b/tests/test_standalone_guards.py
@@ -305,3 +305,18 @@ def test_case_abbreviations_of_options_the_launcher_reads_are_refused(tmp_path):
         assert rc == 4 and f"abbreviates {full}" in err, (args, err)
     rc, err = launcher(tmp_path, "--steps", "6", "--save-every", "3", env={"UPB_STAGE_ESTIMATE_H": "0.05"})   # the full spelling is not refused by this guard
     assert "abbreviates" not in err
+
+
+# --- verification review of the fixes above (2026-12-13) -----------------------------------------------------------------
+def test_case_the_default_receipt_must_be_for_kabyle_and_is_the_record_copied_into_the_run(tmp_path):
+    rc, err = launcher(tmp_path, "--steps", "1000")                           # builds the fixture
+    rec = tmp_path / "checkout" / "standalone" / "receipts" / "kab_default.json"
+    good = json.loads(rec.read_text())
+    rec.write_text(json.dumps({**good, "language": "ar"}))
+    rc, err = launcher(tmp_path, "--steps", "6", env={"UPB_STAGE_ESTIMATE_H": "0.05"})
+    assert rc == 4 and "language" in err
+    rec.write_text(json.dumps(good))
+    rc, err = launcher(tmp_path, "--steps", "6", "--resume=")
+    assert rc == 4 and "has no checkpoint" in err
+    src = open(os.path.join(ROOT, "standalone", "run_train.sh")).read()       # the copied record is the verified receipt, not the legacy one
+    assert 'cp "${UPB_DONOR_RECEIPT:-$UPB_REPO/standalone/receipts/kab_default.json}" "$RUN/DONOR_RECEIPT.json"' in src

===== D: upbn/argcheck.py on the branch (full) =====
"""Pure checks of the acquisition trainer's arguments (no torch): finite numbers, exact segment exclusion, and the
manifest record a resume must match. Trainer revision 7 (independent adversarial review of 2026-12-13: U-08, U-18,
U-20, N-5). Kept apart from the trainer so that they are tested on any machine."""
from __future__ import annotations

import math

LENGTH_MARKS = "ːˑ\u0306"          # long, half-long, extra-short: a segment's quantity
MANIFEST_ROLES = ("donor_manifest", "donor_dev_manifest", "replay_manifest", "replay_dev_manifest")


def strip_length(key: str) -> str:
    return "".join(c for c in key if c not in LENGTH_MARKS)


def non_finite(namespace) -> list:
    """Names of float arguments that are NaN or infinite. `x < 0` and `x > 0` are both false for NaN, so a NaN
    weight passed every range check and silently switched its term off."""
    return sorted(k for k, v in vars(namespace).items() if isinstance(v, float) and not math.isfinite(v))


def exclusion_sets(spec: str, keys_of) -> tuple:
    """--exclude-donor-segments as two sets. Every item says WHICH quantities it excludes — nothing is implied:
      X*    the segment X at every length (X, Xː, Xˑ, ...): what a holdout of a segment together with its geminates
            needs, and what every holdout before revision 7 did with a bare X;
      Xː    exactly the long segment (likewise Xˑ, X̆): the others stay — a quantity holdout;
      X!    exactly the short segment: Xː stays.
    A BARE item (X) is refused: up to revision 6 it meant "every length", and reading it as "exactly X" now would
    silently let the geminates of an old holdout back into the training rows. `keys_of(text)` = the trainer's own
    segmentation of an item into base keys (length kept): an item must be exactly one segment, so "tt" (two
    segments), "a:" (an ASCII colon is not a length mark) and anything the segmenter does not read as one segment
    are refused. -> (any_length, exact): keys with length stripped / full keys."""
    any_length, exact = set(), set()
    for item in (s.strip() for s in spec.split(",")):
        if not item:
            continue
        mode, body = ("any", item[:-1]) if item.endswith("*") else ("short", item[:-1]) if item.endswith("!") else ("as_written", item)
        keys = list(keys_of(body)) if body else []
        if len(keys) != 1 or not strip_length(keys[0]):
            raise ValueError(f"--exclude-donor-segments: {item!r} is not exactly one segment (the segmenter reads {keys})")
        k = keys[0]
        has_length = k != strip_length(k)
        if mode == "any":
            if has_length:
                raise ValueError(f"--exclude-donor-segments: {item!r}: every length of a segment is written without a length mark (X*)")
            any_length.add(k)
        elif mode == "short":
            if has_length:
                raise ValueError(f"--exclude-donor-segments: {item!r}: the short segment is written without a length mark (X!)")
            exact.add(k)
        elif has_length:
            exact.add(k)
        else:
            raise ValueError(f"--exclude-donor-segments: {item!r} does not say which lengths it excludes: write {item}* (every length, "
                             f"as a bare item meant up to revision 6) or {item}! (the short segment only)")
    return any_length, exact


def is_excluded(token_keys, sets) -> bool:
    """Does a row with these segment keys (length marks kept) contain an excluded segment?"""
    any_length, exact = sets
    return any(k in exact or strip_length(k) in any_length for k in token_keys)


def manifest_problem(stored, current: dict) -> str | None:
    """Why a resume must be refused, or None. `current` = {role: (path, sha256)} of the four manifests given now;
    `stored` = what the run being continued recorded: {"by_role": {role: sha256}} since revision 7, or the record of
    revision 6 and before, {path: sha256} written in the order of MANIFEST_ROLES (JSON keeps it) — its roles are read
    from that order. An old record with fewer than four paths (two roles shared one file) names no roles: refused."""
    if not isinstance(stored, dict) or not stored:
        return "--resume: the run being continued recorded no manifest hashes; it cannot be shown to use the same data"
    if isinstance(stored.get("by_role"), dict):
        by_role = stored["by_role"]
    else:
        old = [(k, v) for k, v in stored.items() if k != "by_role"]
        if len(old) != len(MANIFEST_ROLES) or not all(isinstance(v, str) for _, v in old):
            return ("--resume: the run being continued recorded its manifests without their roles and two of them shared a "
                    "path: the same data in the same roles cannot be shown")
        by_role = {r: v for r, (_, v) in zip(MANIFEST_ROLES, old)}
    diff = [r for r in MANIFEST_ROLES if by_role.get(r) != current[r][1]]
    return f"--resume: manifests differ from the run being continued: {diff}" if diff else None

----- tests/test_argcheck.py -----
"""Pure argument checks of the acquisition trainer (upbn/argcheck.py; trainer revision 7)."""
import argparse
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from upbn import argcheck as AC  # noqa: E402

MARKS = "ˤʼʰʷʲːˑ̆"


def keys_of(text):
    """Stands for the trainer's segmenter: one key per base letter with the marks that follow it (stress removed,
    length KEPT); an ASCII colon is its own token, as anything that is not part of a segment."""
    out = []
    for ch in text.replace("ˈ", ""):
        if ch in MARKS and out:
            out[-1] += ch
        else:
            out.append(ch)
    return out


def sets(spec):
    return AC.exclusion_sets(spec, keys_of)


def test_case_a_long_segment_is_excluded_exactly_and_the_short_one_stays():
    """The reviewer's probe: excluding "aː" excluded nothing (length was stripped from the rows, not from the item)."""
    s = sets("aː")
    assert s == (set(), {"aː"})
    assert AC.is_excluded(["b", "aː", "b", "a"], s) and not AC.is_excluded(["b", "a", "b", "a"], s) and not AC.is_excluded(["aˑ"], s)


def test_every_length_is_asked_for_explicitly_and_covers_the_geminates_of_a_holdout():
    s = sets("zˤ*, sˤ*")
    assert s == ({"zˤ", "sˤ"}, set())
    for k in ("zˤ", "zˤː", "zˤˑ", "sˤː"):
        assert AC.is_excluded(["a", k], s), k
    assert not AC.is_excluded(["z", "s", "zː", "a"], s)                     # the plain twins and their geminates stay


def test_the_short_segment_alone_can_be_held_out_and_long_and_short_do_not_collapse():
    s = sets("a!,tː,d*")
    assert s == ({"d"}, {"a", "tː"})
    assert AC.is_excluded(["a"], s) and not AC.is_excluded(["aː"], s)        # short a out, long a in
    assert AC.is_excluded(["tː"], s) and not AC.is_excluded(["t"], s)        # long t out, short t in
    assert AC.is_excluded(["d"], s) and AC.is_excluded(["dː"], s)
    assert sets("") == (set(), set()) and not AC.is_excluded(["a"], (set(), set()))


def test_case_a_bare_item_is_refused_because_its_meaning_changed():
    """Up to revision 6 a bare item excluded every length; read as "exactly this" it would let the geminates of an old
    holdout back in without a word. It must be rewritten as X* or X!."""
    for spec in ("zˤ", "ðˤ,tˤ,rˤ,zˤ,sˤ", "a"):
        with pytest.raises(ValueError) as e:
            sets(spec)
        assert "*" in str(e.value) and "!" in str(e.value)


def test_case_items_that_are_not_exactly_one_segment_or_contradict_their_suffix_are_refused():
    for spec in ("tt*", "tt!", "ttː", "a:", "a:*", "ː", "*", "!", "ˈ*", "aː*", "aː!", "za*"):
        with pytest.raises(ValueError):
            sets(spec)
    assert sets("aˑ") == (set(), {"aˑ"}) and sets("ă") == (set(), {"ă"})    # half-long and extra-short are quantities too


def test_case_nan_and_infinite_arguments_are_named():
    a = argparse.Namespace(twin_keep_weight=float("nan"), ema_decay=float("nan"), twin_weight=1.0, history_noise=float("inf"), clip=-float("inf"), steps=1000, twin_pairs="q:k", lr=None)
    assert AC.non_finite(a) == ["clip", "ema_decay", "history_noise", "twin_keep_weight"]
    assert AC.non_finite(argparse.Namespace(x=0.0, y=-1.5, n=3, s="nan")) == []


def test_case_a_resume_must_use_the_manifests_the_run_started_with_in_the_same_roles():
    now = {r: (f"/data/{r}.jsonl", f"{i}" * 64) for i, r in enumerate(AC.MANIFEST_ROLES)}
    by_role = {"by_role": {r: sha for r, (_, sha) in now.items()}}
    assert AC.manifest_problem(by_role, now) is None
    swapped = {**now, "donor_manifest": ("/data/other.jsonl", "9" * 64)}
    assert "donor_manifest" in AC.manifest_problem(by_role, swapped)
    roles_swapped = {**now, "donor_manifest": now["donor_dev_manifest"], "donor_dev_manifest": now["donor_manifest"]}
    assert "donor_manifest" in AC.manifest_problem(by_role, roles_swapped)
    old = {p: sha for p, sha in now.values()}                                # a record of revision 6: path -> hash, in role order
    assert AC.manifest_problem(old, now) is None
    assert AC.manifest_problem(old, {r: (p + ".moved", sha) for r, (p, sha) in now.items()}) is None   # moved, same contents, same roles
    assert AC.manifest_problem(old, swapped) is not None
    assert "donor_manifest" in AC.manifest_problem(old, roles_swapped)       # the old record sees a swap of roles too
    shared = dict(list(old.items())[:3])                                     # two roles shared a path: three keys, no roles
    assert "roles" in AC.manifest_problem(shared, now)
    for bad in (None, {}, [], "x", {"by_role": {}}):
        assert AC.manifest_problem(bad, now) is not None

----- diff of upbn/acquire3.py and tests/test_objective3.py against main -----
diff --git a/tests/test_objective3.py b/tests/test_objective3.py
index ecd1bd1..4e2034b 100644
--- a/tests/test_objective3.py
+++ b/tests/test_objective3.py
@@ -657,7 +657,7 @@ def test_atomic_extension_is_checked_before_training_and_on_resume():
     """Neon review of revision 5, findings 1 and 2: a resume without the option left the teacher with the parent's
     vocabulary; a resume with it compared the checkpoint with itself."""
     key = lambda k: k                                             # noqa: E731
-    P = lambda **k: A3.atomic_extension_problems(k.get("flag", True), k.get("resume", False), k.get("stored"), k.get("vocab", {"a", "q", "sˤ"}), k.get("donor", ["a", "q", "sˤ"]), k.get("excl", {"zˤ"}), key)  # noqa: E731
+    P = lambda **k: A3.atomic_extension_problems(k.get("flag", True), k.get("resume", False), k.get("stored"), k.get("vocab", {"a", "q", "sˤ"}), k.get("donor", ["a", "q", "sˤ"]), k.get("excl", ({"zˤ"}, set())), key)  # noqa: E731   (the two sets of argcheck.exclusion_sets: zˤ at every length)
     assert P() == []
     assert P(vocab={"a", "q"}) != []                              # a donor segment without a row
     assert P(vocab={"a", "q", "sˤ", "zˤ"}) != [] and P(vocab={"a", "q", "sˤ", "zˤː"}) != []     # the held-out segment (or its geminate) has a row
@@ -667,3 +667,5 @@ def test_atomic_extension_is_checked_before_training_and_on_resume():
     assert P(resume=True, stored={}, flag=True) != []             # the option on a run that never extended
     assert P(resume=True, stored=stored, donor=["a", "q"]) != []  # finding 2: the recorded rows are not this command's donor segments
     assert P(flag=False, vocab={"a"}, donor=["a", "q"]) == []     # without the option nothing is required (revision 4 behaviour)
+    long_only = (set(), {"zˤː"})                                  # revision 7: exactly the long segment is held out
+    assert P(vocab={"a", "q", "sˤ", "zˤː"}, excl=long_only) != [] and P(vocab={"a", "q", "sˤ", "zˤ"}, excl=long_only) == []
diff --git a/upbn/acquire3.py b/upbn/acquire3.py
index 5db4086..a20b5c1 100644
--- a/upbn/acquire3.py
+++ b/upbn/acquire3.py
@@ -40,6 +40,7 @@ import torch
 HERE = Path(__file__).resolve().parent
 sys.path.insert(0, str(HERE.parent))
 
+from upbn import argcheck as AC  # noqa: E402
 from upbn import objective3 as O  # noqa: E402
 from upbn import phonetics_v2 as v2  # noqa: E402
 from upbn import schema_v3 as v3  # noqa: E402
@@ -295,7 +296,7 @@ def atomic_extension_problems(flag: bool, resume: bool, stored_config: dict | No
     missing = [k for k in donor_keys if k not in vocab_keys]
     if missing:
         problems.append(f"donor segments without a vocabulary row: {missing[:5]}")
-    held = sorted(k for k in vocab_keys if base_key(k).replace("ː", "") in excluded)
+    held = sorted(k for k in vocab_keys if AC.is_excluded([base_key(k)], excluded))    # `excluded` = the two sets of argcheck.exclusion_sets
     if held:
         problems.append(f"an excluded segment has a vocabulary row: {held[:5]}")
     if resume and stored and not set(stored) <= set(donor_keys):
@@ -343,6 +344,7 @@ def parse_pairs(spec: str, what: str) -> dict:
         if not x:
             continue
         parts = x.split(":")
+        parts = [q.strip() for q in parts]                     # " : " is not a pair
         if len(parts) != 2 or not parts[0] or not parts[1] or parts[0] == parts[1] or parts[0] in out:
             raise SystemExit(f"{what}: malformed, repeated or self-mapping pair {x!r}")
         out[parts[0]] = parts[1]
@@ -377,8 +379,13 @@ def fresh_encoder(cfg_json: dict, state: dict | None = None):
 def main(argv=None) -> int:
     a = parse(argv)
     device = torch.device(a.device)
+    bad = AC.non_finite(a)
+    if bad:                                                    # NaN passes `< 0` and `> 0` alike: it switched a term off without a word
+        raise SystemExit(f"arguments that are not finite numbers: {bad}")
     if a.history_noise < 0:
         raise SystemExit("--history-noise must be >= 0")
+    if a.twin_pairs.strip():
+        parse_pairs(a.twin_pairs, "--twin-pairs")              # always, not only with a retention term
     if not a.resume and a.out.exists() and any(a.out.iterdir()):
         # a finished run, or the partial output of a run that died: a fresh start there would append to its logs and
         # keep its checkpoints next to the new ones. Continue it with --resume or use a new directory.
@@ -437,6 +444,7 @@ def main(argv=None) -> int:
     if ck.get("schema") != T.CHECKPOINT_SCHEMA:
         raise SystemExit(f"{src} is not a {T.CHECKPOINT_SCHEMA} checkpoint")
     parent_sha = T.sha256(a.parent)
+    manifests_now = {r: (getattr(a, r), T.sha256(getattr(a, r))) for r in AC.MANIFEST_ROLES}
     if a.resume:
         was = ck.get("parent") or {}
         if was.get("sha256") != parent_sha or was.get("weights") != a.parent_weights:
@@ -450,6 +458,9 @@ def main(argv=None) -> int:
             raise SystemExit(f"--resume: options differ from the run being continued (stored, given): {diff}")
         if contrast_history_problem(ck["config"], a):
             raise SystemExit(contrast_history_problem(ck["config"], a))
+        mp = AC.manifest_problem(ck["config"].get("manifests_sha256"), manifests_now)
+        if mp:                                                 # the data of a resumed run is the data it started with
+            raise SystemExit(mp)
         if int(ck["step"]) > last_step:
             raise SystemExit(f"--resume: the checkpoint is at step {ck['step']}, beyond the last step {last_step}")
     model, mimi = T.make_model(a.model_dir, a.pocket_root, a.batch_size, device)
@@ -464,11 +475,14 @@ def main(argv=None) -> int:
 
     donor_raw = [r for r in read_manifest(a.donor_manifest, 0, []) if str(r.get("language")) == a.donor_language]
     donor_dev_raw = [r for r in read_manifest(a.donor_dev_manifest, 0, []) if str(r.get("language")) == a.donor_language]
-    excl = {v2.base_segment_key(v2.normalize_ipa(s.strip(), seg_cfg)) for s in a.exclude_donor_segments.split(",") if s.strip()}
+    try:
+        excl_sets = AC.exclusion_sets(a.exclude_donor_segments, lambda body: [v2.base_segment_key(t.text) for t in v2.segment_utterance(body, seg_cfg)])
+    except ValueError as exc:
+        raise SystemExit(str(exc))
+    excl = sorted({k + "*" for k in excl_sets[0]} | excl_sets[1])     # as recorded: X* = every length, a full key = exactly it
     removed = 0
     if excl:
-        keep_rows = [r for r in donor_raw if not any(v2.base_segment_key(t.text).replace("ː", "") in excl
-                                                    for t in v2.segment_utterance(r["ipa"], seg_cfg))]
+        keep_rows = [r for r in donor_raw if not AC.is_excluded([v2.base_segment_key(t.text) for t in v2.segment_utterance(r["ipa"], seg_cfg)], excl_sets)]
         removed, donor_raw = len(donor_raw) - len(keep_rows), keep_rows
     order_key = lambda r: hashlib.sha256(str(r["filename"]).encode()).hexdigest()  # noqa: E731
     if a.max_donor_rows:
@@ -523,7 +537,7 @@ def main(argv=None) -> int:
             if not atomic_added:
                 raise SystemExit("--atomic-add-donor-segments: the parent's vocabulary already holds every donor segment; nothing to add")
     if enc.arm == "atomic_fixed":
-        bad = atomic_extension_problems(a.atomic_add_donor_segments, bool(a.resume), ck["config"] if a.resume else None, set(enc.seg_to_id), donor_keys, excl, v2.base_segment_key)
+        bad = atomic_extension_problems(a.atomic_add_donor_segments, bool(a.resume), ck["config"] if a.resume else None, set(enc.seg_to_id), donor_keys, excl_sets, v2.base_segment_key)
         if bad:
             raise SystemExit("atomic vocabulary: " + "; ".join(bad))
 
@@ -556,7 +570,7 @@ def main(argv=None) -> int:
     donor_dev, _ = cache(donor_dev_raw[:a.max_dev_rows or 200])
     replay, _ = cache(replay_raw)
     replay_dev, _ = cache(replay_dev_raw[:a.max_dev_rows] if a.max_dev_rows else replay_dev_raw)
-    pairs = dict(x.split(":") for x in a.twin_pairs.split(",") if x.strip())
+    pairs = parse_pairs(a.twin_pairs, "--twin-pairs") if a.twin_pairs.strip() else {}
     feat = {"segments": 0, "unknown_symbol": 0, "atomic_unknown": 0, "atomic_fallback_base": 0, "unknown_language_rows": 0}
 
     def pack_of(ipa: str, lang: str | None) -> dict:
@@ -640,7 +654,7 @@ def main(argv=None) -> int:
         "options": locked_options(a), "parent": parent, "model_sha256": model_sha, "tokenizer_sha256": tok_sha, "contract_revision": 2,
         "recipe_revision": O.RECIPE_REVISION, "contrast_history": CONTRAST_HISTORY, "flow_weight": flow_weight, "donor_voice_dropout_effective": contrast_vd,
         "feature_version": parent_cfg.get("feature_version"), "kind": "donor_admission",
-        "sources": {f"upbn/{n}": T.sha256(HERE / n) for n in ("acquire3.py", "objective3.py", "acquire.py", "train.py",
+        "sources": {f"upbn/{n}": T.sha256(HERE / n) for n in ("acquire3.py", "argcheck.py", "objective3.py", "acquire.py", "train.py",
                                                              "encoder.py", "schema_v3.py", "phonetics_v2.py")},
         **({"atomic_segments_added": atomic_added, "atomic_vocab_size": len(enc.cfg.atomic_vocab)} if atomic_added else {}),
         "donor_rows": len(donor), "donor_seconds": float(sum(float(r.get("duration") or 0) for r in donor)),
@@ -658,7 +672,7 @@ def main(argv=None) -> int:
         "trainable_encoder_parameters": sum(p.numel() for p in encoder_params), "featurization": feat,
         "languages": list(enc.cfg.languages), "twin_pairs": pairs,
         **({"retain_pairs_parsed": retain_pairs, "retain_rows": len(retain_rows)} if a.retain_weight > 0 else {}),
-        "manifests_sha256": {str(p): T.sha256(p) for p in (a.donor_manifest, a.donor_dev_manifest, a.replay_manifest, a.replay_dev_manifest)},
+        "manifests_sha256": {**{str(p): sha for p, sha in manifests_now.values()}, "by_role": {r: sha for r, (p, sha) in manifests_now.items()}},
     })
     write_json(a.out / "config.json", config)
     t0 = time.time()

===== E: runtime repository, diff of the last commit (legacy folders, broken link, stress flag, default version) =====
diff --git a/hybrid/tests/test_g2p_versions.py b/hybrid/tests/test_g2p_versions.py
index 9fb038f..d2a120b 100644
--- a/hybrid/tests/test_g2p_versions.py
+++ b/hybrid/tests/test_g2p_versions.py
@@ -278,3 +278,47 @@ def test_case_words_of_refuses_an_unknown_table_version_like_the_backends_do():
 def test_case_a_word_without_a_syllable_loses_the_stress_marks_it_came_with():
     assert IW.swahili_penultimate_stress("ˈstr") == "str"
     assert "ˈ" in IW.swahili_penultimate_stress("mtoto") and IW.swahili_penultimate_stress("mtoto").replace("ˈ", "") == "mtoto"
+
+
+# --- verification review of the fixes above (2026-12-13) -----------------------------------------------------------------
+def test_case_a_legacy_folder_without_a_language_list_is_still_served_and_a_declared_empty_one_is_not(tmp_path):
+    """The talker reports [] for a folder that declares no languages; that [] must not be read as a declared empty list."""
+    from hybrid.tts.phonemes.batch import manifest_languages, manifest_languages_declared
+    from hybrid.tts.phonemes.server import check_manifest, declared_languages
+    assert manifest_languages_declared(tmp_path) is None and manifest_languages(tmp_path) == []        # no manifest
+    info = {"languages": manifest_languages(tmp_path), "languages_declared": manifest_languages_declared(tmp_path) is not None}
+    check_manifest(["it", "zu"], declared_languages(info))                                               # served as before
+    (tmp_path / "manifest.json").write_text(json.dumps({"keep_stress": True}))                           # a manifest without the key
+    assert manifest_languages_declared(tmp_path) is None
+    (tmp_path / "manifest.json").write_text(json.dumps({"languages": ["zu"]}))
+    info = {"languages": manifest_languages(tmp_path), "languages_declared": True}
+    check_manifest(["zu"], declared_languages(info))
+    with pytest.raises(ValueError):
+        check_manifest(["it"], declared_languages(info))
+    with pytest.raises(ValueError):
+        check_manifest(["it"], declared_languages({"languages": [], "languages_declared": True}))
+    assert declared_languages({}) is None and declared_languages(None) is None and declared_languages({"languages": ["a"]}) == ["a"]
+    for bad in ('{"languages": null}', '{"languages": "zu"}', '{"languages": [1]}', "[1]", "{broken"):
+        (tmp_path / "manifest.json").write_text(bad)
+        with pytest.raises(ValueError):
+            manifest_languages_declared(tmp_path)
+
+
+def test_case_a_manifest_link_that_points_nowhere_is_a_broken_manifest(tmp_path):
+    import os
+    from hybrid.tts.phonemes.batch import manifest_languages_declared
+    from hybrid.tts.phonemes.server import manifest_g2p_tables, manifest_keep_stress
+    os.symlink(str(tmp_path / "nowhere.json"), tmp_path / "manifest.json")
+    for fn in (manifest_g2p_tables, manifest_keep_stress):
+        with pytest.raises(ValueError):
+            fn(str(tmp_path))
+    with pytest.raises(OSError):
+        manifest_languages_declared(tmp_path)
+
+
+def test_case_only_a_version_that_is_not_given_is_the_default_and_secondary_stress_is_stripped_too():
+    for bad in ("", 0, False, "v99"):
+        with pytest.raises(ValueError):
+            IW.words_of("a/b", "sw", bad)
+    assert IW.swahili_penultimate_stress("ˌstr") == "str"
+    assert IW.words_of("a/b", "sw") == ["a/b"]
diff --git a/hybrid/tts/phonemes/batch.py b/hybrid/tts/phonemes/batch.py
index c1e5225..c6241cf 100644
--- a/hybrid/tts/phonemes/batch.py
+++ b/hybrid/tts/phonemes/batch.py
@@ -74,11 +74,26 @@ def n_bins_of(smoke: dict | None, explicit: int = 0) -> int:
     return int(ov.get("flow_lm.lookup_table.n_bins", 4000))
 
 
-def manifest_languages(folder: Path) -> list:
+def manifest_languages_declared(folder: Path):
+    """The language list a model folder DECLARES, or None when it declares none (no manifest, or a manifest without
+    the key: folders from before the list existed). A manifest that is there but cannot be read, is not an object,
+    or whose list is not a list is an error — never an empty list, which used to mean "no restriction"."""
     p = Path(folder) / "manifest.json"
-    if not p.exists():
-        return []
-    return list(json.loads(p.read_text()).get("languages") or [])
+    if not p.exists() and not p.is_symlink():
+        return None
+    data = json.loads(p.read_text(encoding="utf-8"))            # unreadable or not JSON: the error is the caller's start error
+    if not isinstance(data, dict):
+        raise ValueError(f"{p} is not a JSON object")
+    if "languages" not in data:
+        return None
+    if not isinstance(data["languages"], list) or not all(isinstance(x, str) for x in data["languages"]):
+        raise ValueError(f"{p}: languages must be a list of language codes")
+    return list(data["languages"])
+
+
+def manifest_languages(folder: Path) -> list:
+    """The declared languages as a list ([] when none is declared): what the ready message has always carried."""
+    return manifest_languages_declared(folder) or []
 
 
 def right_align(widths: list) -> tuple:
@@ -201,7 +216,8 @@ class PhonemeBatchTTS:  # pragma: no cover - torch / weights
         model.to(torch.device(device)).eval()
         self = cls(model, **kw)
         self.info = {"model": folder.name, "tokenizer": Path(tok).name, "n_bins": n_bins_of(smoke, n_bins),
-                     "languages": manifest_languages(folder)}
+                     "languages": manifest_languages(folder),
+                     "languages_declared": manifest_languages_declared(folder) is not None}
         return self
 
     @property
diff --git a/hybrid/tts/phonemes/inproc_build.py b/hybrid/tts/phonemes/inproc_build.py
index 73c998c..734f5c1 100644
--- a/hybrid/tts/phonemes/inproc_build.py
+++ b/hybrid/tts/phonemes/inproc_build.py
@@ -37,7 +37,7 @@ def start_phoneme_talker(a, sched, mode: str):  # pragma: no cover - torch / wei
     from hybrid.tts.phonemes import frontend as PF
     from hybrid.tts.phonemes.batch import DEFAULTS, PhonemeBatchTTS
     from hybrid.tts.phonemes.inproc import InProcPhonemeTalker
-    from hybrid.tts.phonemes.server import (check_manifest, manifest_g2p_tables, manifest_keep_stress, parse_voices,
+    from hybrid.tts.phonemes.server import (check_manifest, declared_languages, manifest_g2p_tables, manifest_keep_stress, parse_voices,
                                             resolve_voice)
     model = a.phoneme_model or os.environ.get(PHONEME_ENV[mode], "")
     if not model:
@@ -61,7 +61,8 @@ def start_phoneme_talker(a, sched, mode: str):  # pragma: no cover - torch / wei
             front_g2p[lang] = key
         else:
             front_g2p[lang] = name
-    keep_stress = bool(getattr(a, "phoneme_keep_stress", False)) or manifest_keep_stress(model)
+    manifest_stress = manifest_keep_stress(model)          # read first: a broken manifest is an error also when the flag is given
+    keep_stress = bool(getattr(a, "phoneme_keep_stress", False)) or manifest_stress
     front = PF.PhonemeFrontend(front_g2p, backends=backends, keep_stress=keep_stress, g2p_tables=g2p_tables)
     for c in langs:
         front.backend(c)                                  # every table read now: a broken one fails at start
@@ -70,7 +71,7 @@ def start_phoneme_talker(a, sched, mode: str):  # pragma: no cover - torch / wei
                                cfg=a.phoneme_cfg, eos_threshold=a.phoneme_eos_threshold,
                                eos_countdown=DEFAULTS["eos_countdown"], max_frames=DEFAULTS["max_frames"],
                                voice_sec=DEFAULTS["voice_sec"], emit_frames=emit_frames)
-    check_manifest(langs, getattr(tts, "info", {}).get("languages"))   # an untrained language fails the start
+    check_manifest(langs, declared_languages(getattr(tts, "info", {})))   # an untrained language fails the start
     voices = parse_voices(phoneme_voices(a, mode))
     t = InProcPhonemeTalker(sched, tts, front, langs, voices, resolve_voice, slots=a.phoneme_batch_size,
                             capacity=getattr(a, "phoneme_kv_capacity", 768), graphs=getattr(a, "phoneme_graphs", "on") == "on",
diff --git a/hybrid/tts/phonemes/server.py b/hybrid/tts/phonemes/server.py
index 108cc26..a7be1ae 100644
--- a/hybrid/tts/phonemes/server.py
+++ b/hybrid/tts/phonemes/server.py
@@ -71,6 +71,16 @@ def rss_gb(key="VmRSS"):
     return -1.0
 
 
+def declared_languages(info: dict):
+    """What check_manifest is given: the model's language list when it declares one, None when it declares none.
+    A talker whose info says the list is not declared (a folder without it) carries [] in the ready message: that
+    [] must not reach the check, where an empty DECLARED list is an error (pure)."""
+    info = info or {}
+    if info.get("languages_declared") is False:
+        return None
+    return info.get("languages")
+
+
 def check_manifest(langs, trained) -> None:
     """A served language the model was not trained on is a start error, never a warning (it would be read as noise).
     ``trained`` is the manifest's language list. None = the model declares none (a folder from before manifests
@@ -93,7 +103,7 @@ def read_manifest(model_dir: str) -> dict:
     "v1 tables, no stress" (or to crash with an AttributeError on a JSON list), which serves a v2 or stressed model
     with the wrong front end without a word."""
     m = _P(model_dir) / "manifest.json"
-    if not m.exists():
+    if not m.exists() and not m.is_symlink():          # a link that points nowhere is a broken manifest, not an absent one
         return {}
     try:
         data = json.loads(m.read_text(encoding="utf-8"))
@@ -173,7 +183,8 @@ def main():  # pragma: no cover - model process
         if "espeak" in g2p.values():
             from hybrid.tts.phonemes.frontend import setup_espeak
             espeak = setup_espeak(require=not a.espeak_any)
-        keep_stress = a.keep_stress or manifest_keep_stress(a.model)
+        manifest_stress = manifest_keep_stress(a.model)       # read FIRST: a broken manifest is an error also when the flag is given
+        keep_stress = a.keep_stress or manifest_stress
         g2p_tables = manifest_g2p_tables(a.model)
         front = PhonemeFrontend(g2p, keep_stress=keep_stress, g2p_tables=g2p_tables)
         for c in langs:                                   # load every G2P now: a missing package fails at start
@@ -191,7 +202,7 @@ def main():  # pragma: no cover - model process
                                    eos_countdown=a.eos_countdown, max_frames=a.max_frames, voice_sec=a.voice_sec,
                                    emit_frames=emit_frames)
         sr = tts.sr or sr_probe
-        check_manifest(langs, tts.info.get("languages"))
+        check_manifest(langs, declared_languages(tts.info))
     except Exception as e:  # noqa: BLE001 - a clean startup error, never a hung wait_ready
         emit({"ev": "error", "op": "load", "error": f"{type(e).__name__}: {str(e)[:400]}"})
         return
diff --git a/labs/phoneme_tts/ipa_words.py b/labs/phoneme_tts/ipa_words.py
index 0afa598..f978e32 100644
--- a/labs/phoneme_tts/ipa_words.py
+++ b/labs/phoneme_tts/ipa_words.py
@@ -229,7 +229,7 @@ def words_of(text: str, lang: str | None = None, g2p_tables: str | None = None)
     v1 (default): exactly the split the released models were trained with. v2: boundaries resolved before the G2P
     (split_token_v2: punctuation inside a token separates words, quotes are quotes, Hausa 'y kept)."""
     import unicodedata
-    version = g2p_tables or DEFAULT_G2P_TABLES
+    version = DEFAULT_G2P_TABLES if g2p_tables is None else g2p_tables     # only "not given" is the default: "" or 0 is an unknown version
     if version not in G2P_TABLES:                      # as RuleG2P does: an unknown version is never read as v1
         raise ValueError(f"unknown G2P table version {version!r}; known: {list(G2P_TABLES)}")
     if version == "v2":

===== E: hybrid/tts/phonemes/server.py lines of the manifest readers and callers (after) =====
    return -1.0


def declared_languages(info: dict):
    """What check_manifest is given: the model's language list when it declares one, None when it declares none.
    A talker whose info says the list is not declared (a folder without it) carries [] in the ready message: that
    [] must not reach the check, where an empty DECLARED list is an error (pure)."""
    info = info or {}
    if info.get("languages_declared") is False:
        return None
    return info.get("languages")


def check_manifest(langs, trained) -> None:
    """A served language the model was not trained on is a start error, never a warning (it would be read as noise).
    ``trained`` is the manifest's language list. None = the model declares none (a folder from before manifests
    listed languages): nothing can be checked and nothing is refused, as before. A list that is PRESENT but empty
    is a broken manifest, not a licence to serve every language (it used to be read as one)."""
    if trained is None:
        return
    if isinstance(trained, (str, bytes)) or not isinstance(trained, (list, tuple, set, frozenset)) or not trained:
        raise ValueError(f"the phoneme model's manifest lists no usable languages ({trained!r}): it cannot be served")
    trained = set(trained)
    extra = sorted(set(langs) - trained)
    if extra:
        raise ValueError(f"languages {extra} are not in the phoneme model's manifest {sorted(trained)}: "
                         "drop them from --phoneme-langs")


def read_manifest(model_dir: str) -> dict:
    """A frozen model's manifest.json. An ABSENT file is {} (folders from before manifests: the released defaults
    apply). A file that is there but unreadable, not JSON or not an object is an ERROR: it used to be read as
    "v1 tables, no stress" (or to crash with an AttributeError on a JSON list), which serves a v2 or stressed model
    with the wrong front end without a word."""
    m = _P(model_dir) / "manifest.json"
    if not m.exists() and not m.is_symlink():          # a link that points nowhere is a broken manifest, not an absent one
        return {}
    try:
        data = json.loads(m.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"{m} cannot be read as JSON ({type(exc).__name__}): the model's front end is unknown") from exc
    if not isinstance(data, dict):
        raise ValueError(f"{m} is not a JSON object: the model's front end is unknown")
    return data


def manifest_keep_stress(model_dir: str) -> bool:
    """Whether a frozen model was trained on IPA with word stress (its manifest.json "keep_stress", default no)."""
    v = read_manifest(model_dir).get("keep_stress", False)
    if not isinstance(v, bool):
        raise ValueError(f"manifest.json: keep_stress must be true or false, not {v!r}")
    return v


def manifest_g2p_tables(model_dir: str) -> str:
    """The rule-table version a frozen model was trained on (its manifest.json "g2p_tables"; v1 when the key or the
    whole file is absent, as for every released model). A manifest that cannot be read, or a version this engine
    does not know, is an error (a model is never served with other tables than its own)."""
    from hybrid.tts.phonemes.frontend import g2p_tables_of
    return g2p_tables_of(read_manifest(model_dir))


def main():  # pragma: no cover - model process
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="frozen model folder (model.safetensors, model.yaml, manifest.json)")
    ap.add_argument("--profile", default="eu", choices=["eu", "africa"])
    ap.add_argument("--tokenizer", default="", help="IPA tokenizer (default: in the folder or named by smoke.yaml)")
    ap.add_argument("--n-bins", type=int, default=0)
    ap.add_argument("--device", default="cuda", choices=["cpu", "cuda"])
    ap.add_argument("--langs", default="", help="served codes (default: every language of the profile)")
    ap.add_argument("--g2p", default="", help="LANG=espeak|rules|<registered> overrides, comma-separated")
    ap.add_argument("--voice", action="append", default=[], help="LANG=reference.wav or default=reference.wav")
    ap.add_argument("--temperature", type=float, default=DEFAULTS["temp"])
    ap.add_argument("--cfg", type=float, default=DEFAULTS["cfg"], help="classifier-free guidance (1 = off)")
    ap.add_argument("--eos-threshold", type=float, default=DEFAULTS["eos_threshold"])
    ap.add_argument("--eos-countdown", type=int, default=DEFAULTS["eos_countdown"])
    ap.add_argument("--max-frames", type=int, default=DEFAULTS["max_frames"])
    ap.add_argument("--voice-sec", type=float, default=DEFAULTS["voice_sec"])
    ap.add_argument("--batch-size", type=int, default=8, help="slots (rows that speak at once)")
    ap.add_argument("--batching", default="continuous", choices=["continuous", "batch"])
    ap.add_argument("--kv-capacity", type=int, default=768, help="continuous: FlowLM positions held (rebased when full)")
    ap.add_argument("--graphs", default="on", choices=["on", "off"], help="continuous: the decode step as a CUDA graph")
    ap.add_argument("--precision", default="w4", choices=["w4", "w8", "bf16", "fp32"],
                    help="continuous: transformer weights int4 (w4, default) / int8 (w8) with bf16 activations and KV, "
                         "or bf16, or fp32 as trained")
    ap.add_argument("--batch-wait-ms", type=float, default=12.0)
    ap.add_argument("--emit-ms", type=float, default=160.0)
    ap.add_argument("--lead-s", type=float, default=2.0,
                    help="continuous: pause stepping while every live row has this much audio ahead of real time "
                         "(the GPU is shared with the ears and the LLM; 0 = always step)")
    ap.add_argument("--espeak-require", action="store_true", help=argparse.SUPPRESS)   # the default now; kept for old command lines
    ap.add_argument("--espeak-any", action="store_true",
                    help="start with another espeak-ng than the training one (1.51): its IPA may differ (warns)")
    ap.add_argument("--keep-stress", action="store_true",
                    help="IPA with word stress (ˈ ˌ); default: the model folder's manifest.json \"keep_stress\"")
    ap.add_argument("--threads", type=int, default=0)
    a = ap.parse_args()
    out = os.fdopen(os.dup(sys.stdout.fileno()), "w", buffering=1)
    sys.stdout = sys.stderr
    lock = threading.Lock()

    def emit(o):
        with lock:
            out.write(json.dumps(o, ensure_ascii=False) + "\n")
            out.flush()

    try:
        g2p = parse_g2p(a.g2p, a.profile)
        langs = served(a.langs, g2p)
        g2p = {c: g2p[c] for c in langs}
        voices = parse_voices(a.voice)
        espeak = {}
        if "espeak" in g2p.values():
            from hybrid.tts.phonemes.frontend import setup_espeak
            espeak = setup_espeak(require=not a.espeak_any)
        manifest_stress = manifest_keep_stress(a.model)       # read FIRST: a broken manifest is an error also when the flag is given
        keep_stress = a.keep_stress or manifest_stress
        g2p_tables = manifest_g2p_tables(a.model)
        front = PhonemeFrontend(g2p, keep_stress=keep_stress, g2p_tables=g2p_tables)
        for c in langs:                                   # load every G2P now: a missing package fails at start
            front.backend(c)
        import numpy as np
        import torch
        from hybrid.tts.phonemes.batch import PhonemeBatchTTS
        if a.threads:
            torch.set_num_threads(a.threads)
        dev = a.device if (a.device == "cpu" or torch.cuda.is_available()) else "cpu"
        sr_probe = 24000
        emit_frames = max(1, int(round(a.emit_ms / 1000 * 12.5)))
        tts = PhonemeBatchTTS.load(a.model, device=dev, tokenizer=a.tokenizer, n_bins=a.n_bins,
                                   temp=a.temperature, cfg=a.cfg, eos_threshold=a.eos_threshold,
                                   eos_countdown=a.eos_countdown, max_frames=a.max_frames, voice_sec=a.voice_sec,
                                   emit_frames=emit_frames)
        sr = tts.sr or sr_probe
        check_manifest(langs, declared_languages(tts.info))
    except Exception as e:  # noqa: BLE001 - a clean startup error, never a hung wait_ready
        emit({"ev": "error", "op": "load", "error": f"{type(e).__name__}: {str(e)[:400]}"})
        return

    def mem():
        d = {"rss_gb": rss_gb(), "rss_peak_gb": rss_gb("VmHWM"), "tensor_batch": True, "batch_size": a.batch_size}
        if dev != "cpu":
            d.update(cuda_allocated_gb=round(torch.cuda.memory_allocated() / 2 ** 30, 3),
                     cuda_reserved_gb=round(torch.cuda.memory_reserved() / 2 ** 30, 3),
                     cuda_peak_gb=round(torch.cuda.max_memory_allocated() / 2 ** 30, 3))

END-OF-BUNDLE-MARKER-7Q4: confirm in your first line that you can see this marker.