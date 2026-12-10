#!/usr/bin/env python3
"""Verdict of "a later revision with its new option OFF is the earlier revision" from two finished CPU runs of the
same command (run A on the earlier revision, run B on the later one) and their payload comparisons.

Required: the checkpoints of every compared step are bit-identical on the whole payload (model, encoder, EMA,
optimiser, every generator, sampler; configuration apart from the named keys), the evaluation records (progress)
are equal, and the telemetry is equal line by line apart from the fields the later revision ADDS by design, which
must be named here and must hold the given neutral value on every line (and must be absent from run A).
payload_compare.py reports `identical: false` for any telemetry difference; the first verdict of revision 4 required
that flag and failed on the one field the revision adds (ledger OWN-36): this tool states the declared difference
instead of ignoring the telemetry.

usage: revision_equivalence.py OUT.json RUN_A_TRAIN RUN_B_TRAIN SOURCES_A.sha256 SOURCES_B.sha256 CHANGED_FILES(comma) NEW_FIELD=NEUTRAL[,..] COMPARE_STEP.json [...]
       exit 0 COMPLETE / 4 FAILED"""
import hashlib
import json
import os
import sys
import time


def verdict(tel_a, tel_b, cfg_a, cfg_b, compares, changed_expected, new_fields):
    problems = []
    strip = lambda t: {k: v for k, v in t.items() if k not in new_fields and k != "elapsed_s"}  # noqa: E731
    if not tel_a or len(tel_a) != len(tel_b):
        problems.append(f"telemetry lengths {len(tel_a)} / {len(tel_b)}")
    elif [strip(t) for t in tel_a] != [strip(t) for t in tel_b]:
        problems.append("telemetry differs beyond the declared new fields")
    for k, neutral in new_fields.items():
        if any(k in t for t in tel_a):
            problems.append(f"field {k} is not new: the earlier revision logs it")
        if not all(t.get(k) == neutral for t in tel_b if "twin" in t or k in t) or not any(k in t for t in tel_b):
            problems.append(f"field {k} is not {neutral!r} on every line of the later revision")
    for name, c in compares.items():
        ck = c.get("checkpoint") or {}
        if ck.get("bit_identical") is not True or ck.get("config_differences") or ck.get("payload_keys_not_compared"):
            problems.append(f"{name}: checkpoint payload not bit-identical")
        if c.get("progress_equal") is not True:
            problems.append(f"{name}: evaluation records differ")
    if not compares:
        problems.append("no payload comparison given")
    sa, sb = cfg_a.get("sources") or {}, cfg_b.get("sources") or {}
    changed = sorted(k for k in set(sa) | set(sb) if sa.get(k) != sb.get(k))
    if changed != sorted(changed_expected):
        problems.append(f"files changed between the revisions: {changed}, expected {sorted(changed_expected)}")
    return problems, changed


def main(argv):
    out, a, b, src_a, src_b, changed, fields = argv[:7]
    new_fields = {k: json.loads(v) for k, v in (x.split("=", 1) for x in fields.split(",") if x)}
    load = lambda p: [json.loads(x) for x in open(p) if x.strip()]  # noqa: E731
    try:
        cfg_a, cfg_b = json.load(open(f"{a}/config.json")), json.load(open(f"{b}/config.json"))
        compares = {os.path.basename(p): json.load(open(p)) for p in argv[7:]}
        problems, found = verdict(load(f"{a}/train_telemetry.jsonl"), load(f"{b}/train_telemetry.jsonl"), cfg_a, cfg_b, compares, [x for x in changed.split(",") if x], new_fields)
    except Exception as exc:
        problems, found, cfg_b = [f"{type(exc).__name__}: {exc}"], None, {}
    d = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()  # noqa: E731
    res = {"schema": "upb-revision-equivalence/2", "status": "COMPLETE" if not problems else "FAILED", "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "claim": "with its new option off, the later revision is the earlier one: bit-identical checkpoints and evaluation records, telemetry equal apart from the declared new fields at their neutral value",
           "run_earlier": a, "run_later": b, "declared_new_telemetry_fields": new_fields, "files_changed_between_revisions": found, "problems": problems,
           "sources_digest": d(src_b), "sources_digest_earlier": d(src_a), "sources": cfg_b.get("sources")}
    with open(out + ".tmp", "w") as f:
        json.dump(res, f, indent=1); f.flush(); os.fsync(f.fileno())
    os.replace(out + ".tmp", out)
    print(json.dumps({k: v for k, v in res.items() if k != "sources"}, indent=1))
    return 0 if not problems else 4


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
