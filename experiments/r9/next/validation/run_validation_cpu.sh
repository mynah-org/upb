#!/usr/bin/env bash
# CPU validation of the gap-cycle code on a worker (2026-12-11). No GPU, no queue entry, nothing written outside
# $G/runs/CPU (must not exist: one run = one directory; a second run takes another name with RUN=...).
# Every step writes its own log and verdict; a failed step does not stop the others; SUMMARY.json lists all.
# The code under test is the copy staged in $G (stage.sh), never the campaign's R9 tree.
# usage: run_validation_cpu.sh            (on the worker; RUN=CPU2 for a second run)
set -uo pipefail
STAGE=/home/gabriele/fable-upb-staging
G=$STAGE/gap_cycle_20261211; R9=$STAGE/regression/upb_native_r9; N=$G/experiments/r9/next; V=$N/validation
O=$G/runs/${RUN:-CPU}
PY=/home/gabriele/mynah-s2s/.venv-v2/bin/python
test -d "$N" || { echo "stage the code first (stage.sh)"; exit 2; }
test ! -e "$O" || { echo "$O exists"; exit 6; }
mkdir -p "$O"
HYB=$R9/runs/R10-HYBRID-XZ/train/checkpoint_001000.pt
FLAT=$R9/runs/R10-FLAT-A4K/train/checkpoint_001000.pt
SHUFP=$R9/runs/FROM-PEER/W2-SHUF/checkpoint_008000.pt          # the shuffled parent was trained on worker 2; this is its verified copy
SHUFA=$R9/runs/FROM-PEER/R10-SHUF-XZ/checkpoint_001000.pt
PANEL=$R9/panels/acq_xz/kab_zx2.jsonl
step() { local name=$1; shift; echo "== $name"; ( "$@" ) > "$O/$name.log" 2>&1; local rc=$?; echo "{\"step\": \"$name\", \"rc\": $rc}" >> "$O/steps.jsonl"; echo "   rc=$rc"; }

# 1. unit tests, the tensor tests included (random-weight encoders, CPU)
step tests "$STAGE/cpu.sh" "$V/run_pytest.py" "$G/tests"
# 2. shuffled control: maps of the parent and of an acquisition arm, inventories, audit, corrected maps
step shuf_export_parent "$STAGE/cpu.sh" "$N/derive_shuffle_ckpt.py" export "$SHUFP" "$O/shuffle_map_parent.json"
step shuf_export_arm "$STAGE/cpu.sh" "$N/derive_shuffle_ckpt.py" export "$SHUFA" "$O/shuffle_map_arm.json"
step shuf_maps_equal cmp "$O/shuffle_map_parent.json" "$O/shuffle_map_arm.json"
step inventory_eval env PYTHONPATH="$G" python3 "$V/inventory.py" "$O/inventory_kab_eval.json" "$R9/panels/acq/kab_eval.jsonl" --language kab
step inventory_train env PYTHONPATH="$G" python3 "$V/inventory.py" "$O/inventory_kab_train.json" "$STAGE/run/kab1b/kab_train.jsonl" --language kab
PAIRS="zˤ|z sˤ|s tˤ|t ðˤ|ð rˤ|r q|k ħ|h ħ|χ ʕ|ħ ʕ|ʁ"
step shuf_audit_eval env PYTHONPATH="$G" python3 "$N/shuffle_audit.py" audit "$O/shuffle_map_parent.json" "$O/inventory_kab_eval.json" "$O/shuffle_audit_eval.json" $PAIRS
step shuf_audit_train env PYTHONPATH="$G" python3 "$N/shuffle_audit.py" audit "$O/shuffle_map_parent.json" "$O/inventory_kab_train.json" "$O/shuffle_audit_train.json" $PAIRS
# the extension covers every corpus an arm would see (training AND evaluation); a map with collisions is written
# only with the explicit flag and its report says so (rc 3 without the flag is a finding to read, not a tool failure)
INVS="$O/inventory_kab_train.json,$O/inventory_kab_eval.json"
step shuf_extend_consistent env PYTHONPATH="$G" python3 "$N/shuffle_audit.py" extend "$O/shuffle_map_parent.json" "$INVS" consistent 20261211 "$O/shuffle_map_consistent.json" --allow-collisions
step shuf_extend_scrambled env PYTHONPATH="$G" python3 "$N/shuffle_audit.py" extend "$O/shuffle_map_parent.json" "$INVS" scrambled 20261211 "$O/shuffle_map_scrambled.json" --allow-collisions
# 3. real checkpoints: the interventions install, select and stay local (encoder only)
SPECS=$(ls "$V"/specs/*.json)
TEXTS="$PANEL,$R9/panels/acq/kab_eval.jsonl,$R9/panels/acq_xz/kab_sx2.jsonl"                             # zˤ rows and ordinary rows (plain z among them)
step compat_hybrid "$STAGE/cpu.sh" "$V/ckpt_compat.py" "$R9/v2" "$HYB" "$TEXTS" "$O/compat_hybrid.json" $SPECS
step compat_flat "$STAGE/cpu.sh" "$V/ckpt_compat.py" "$R9/v2" "$FLAT" "$TEXTS" "$O/compat_flat.json" $SPECS
step compat_shuffled "$STAGE/cpu.sh" "$V/ckpt_compat.py" "$R9/v2" "$SHUFA" "$TEXTS" "$O/compat_shuffled.json" "$V/specs/null.json"
# 4. derivation tools on a real checkpoint: a head that DIFFERS from the checkpoint's (bias + 1) must be written as
#    given, with every other entry of the checkpoint proved equal
step head_extract "$STAGE/cpu.sh" "$V/extract_head.py" "$HYB" raw "$O/head_raw_bias_plus1.pt" 1.0
step derive_eos_selftest "$STAGE/cpu.sh" "$N/derive_eos_ckpt.py" "$(dirname "$HYB")" 1000 "$O/derive_eos_selftest/train" "$O/head_raw_bias_plus1.pt" raw
step derive_eos_bias_changed python3 -c "import json,sys; d=json.load(open(sys.argv[1])); r=d['replaced']; sys.exit(0 if d['status']=='COMPLETE' and d['head_written_as_given'] and abs(r['bias_new']-r['bias_old']-1.0)<1e-4 else 4)" "$O/derive_eos_selftest/train/derivation.json"
step derive_shuffle_selftest "$STAGE/cpu.sh" "$N/derive_shuffle_ckpt.py" derive "$(dirname "$SHUFP")" 8000 "$O/derive_shuffle_consistent/train" "$O/shuffle_map_consistent.json"
# 5. recogniser-side identity features on an existing readout (generated tokens; the real-speech calibration is a later step)
step identity_extract "$STAGE/cpu.sh" "$N/identity_extract.py" "$R9/runs/XZ2/HYBRID-XZ/kab_tokens.jsonl" "$R9/runs/XZ2/HYBRID-XZ/kab/wav" "$O/identity_tokens_hybrid_xz.jsonl" --condition generated --model HYBRID-XZ
python3 - "$O" <<'PY'
import json, sys
o = sys.argv[1]
steps = [json.loads(x) for x in open(f"{o}/steps.jsonl")]
body = {"schema": "upb-gap-validation-cpu/1", "status": "COMPLETE" if all(s["rc"] == 0 for s in steps) else "FAILED", "steps": steps}
json.dump(body, open(f"{o}/SUMMARY.json", "w"), indent=1)
print(json.dumps(body))
PY
