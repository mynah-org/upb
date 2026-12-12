#!/usr/bin/env python3
"""Queue entries of the standalone validation (JSON on stdout; add them to the standalone queue with qadd).
usage: make_entries.py TAG PARENT_CHECKPOINT EXISTING_CHECKPOINT PREVIOUS_GENERATION_DIR CFG [FROM_STEP ID_SUFFIX]
Steps, each depending on the one before (standalone/validation/run.sh): CPU tests of the checkout; a 6-step GPU
acquisition from a real parent (trainer initialisation, training, two saves); the same stopped at step 3 and resumed
to 6; their comparison; the pinned evaluator on an existing checkpoint for the first 12 rows of a panel that a
previous run generated, and the comparison of the audio with that run's; a snapshot of the smoke's final checkpoint
with its identity proof and a generation from the snapshot that must equal one from the full checkpoint byte for
byte; removal of the smoke's weight files."""
import json
import os
import sys

tag, parent, existing, prev, cfg = sys.argv[1:6]
start, suffix = (int(sys.argv[6]), sys.argv[7]) if len(sys.argv) > 7 else (1, "")      # re-queue from a step after a harness fix: FROM SUFFIX
run = os.path.join(os.path.dirname(os.path.abspath(__file__)), "run.sh")
steps = [("cpu-tests", 5400, False), ("train-straight", 3600, True), ("train-resume", 3600, True), ("check-smoke", 1800, False),
         ("eval-existing", 3600, True), ("parity", 900, False), ("snapshot", 3600, True), ("cleanup", 600, False)]
if suffix.startswith("contract"):                      # the execution-contract set: FROM_STEP 1, ID_SUFFIX contract[...]
    steps = [("guards-refuse", 1800, False), ("train-default", 3600, True), ("retain", 3600, True), ("score", 5400, True), ("cleanup", 600, False)]
if suffix.startswith("gated"):                         # a training beyond the smoke bound with a real ledger gate: FROM_STEP 1, ID_SUFFIX gated[...]
    steps = [("train-gated", 3600, True), ("cleanup", 600, False)]
out, prev_id = [], None
for i, (name, timeout, gpu) in enumerate(steps, 1):
    if i < start:
        continue
    e = {"id": f"SA-{tag}-{i:02d}-{name.upper()}{suffix}", "command": f"bash {run} {name} {tag} {{run_dir}}/results.json {parent} {existing} {prev} {cfg}",
         "result_file": "{run_dir}/results.json", "pass_statuses": ["COMPLETE"], "fail_statuses": ["FAILED"], "timeout_s": timeout, "status": "PENDING",
         "hypothesis": "Standalone validation: an experiment launched from the UPB checkout with configured paths only."}
    if prev_id:
        e["depends"], e["allow_dependency_status"] = [prev_id], ["PASS"]
    out.append(e); prev_id = e["id"]
print(json.dumps(out, indent=1, ensure_ascii=False))
