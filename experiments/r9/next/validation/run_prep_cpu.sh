#!/usr/bin/env bash
# CPU preparation of the next experiments on a worker (written 2026-12-11 afternoon, off the worker; NOT YET RUN).
# Run AFTER run_validation_cpu.sh passed. No GPU, no queue entry; writes only under $G/runs/PREP (must not exist;
# RUN=PREP2 for a second run). A failed step does not stop the others; SUMMARY.json lists all. Steps whose inputs
# cannot be found fail by name: read the log, set the variable named there, run again under another RUN.
# What it produces (inputs of make_tonight_entries.py's HELD entries):
#   inventories of the pretraining corpus and of the acquisition language (training + evaluation)
#   exposure audits (second version) of zˤ, of {zˤ, ðˤ} and of q in the parents' corpus and in the kept donor rows
#   the unshared-modifier map and the derived parent W2-HYBRID-UNSH (every tensor proved equal to W2-HYBRID)
#   the relational and the full shuffled-parent maps, two seeds each (no parent is trained here)
#   panels: plain-twin z (false alarms on enough tokens), held-out q (prompts without q)
#   reading aids: modifier path sizes on the hybrid held-out arm, <unk> drift of the atomic arms
set -uo pipefail
STAGE=/home/gabriele/fable-upb-staging
G=$STAGE/gap_cycle_20261211; R9=$STAGE/regression/upb_native_r9; N=$G/experiments/r9/next; V=$N/validation
RUN=${RUN:-PREP}; [[ "$RUN" =~ ^[A-Za-z0-9._-]+$ && "$RUN" != .* ]] || { echo "RUN must be a plain directory name"; exit 2; }
O=$G/runs/$RUN
test -d "$N" || { echo "stage the code first (stage.sh)"; exit 2; }
test ! -e "$O" || { echo "$O exists"; exit 6; }
mkdir -p "$O"
HYBP_DIR=${HYBP_DIR:-$R9/runs/W2-HYBRID/train}
HYB=${HYB:-$R9/runs/R10-HYBRID-XZ/train/checkpoint_001000.pt}
KTRAIN=${KTRAIN:-$STAGE/run/kab1b/kab_train.jsonl}; KEVAL=${KEVAL:-$R9/panels/acq/kab_eval.jsonl}
PARENT_MANIFEST=${PARENT_MANIFEST:-$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['train_manifest'])" "$HYBP_DIR/config.json" 2>/dev/null || true)}
ATOMP=${ATOMP:-$R9/runs/W2-ATOMIC/train/checkpoint_008000.pt}; ATOMA=${ATOMA:-$R9/runs/R10-ATOM-XZ/train/checkpoint_001000.pt}
step() { local name=$1; shift; echo "== $name"; ( "$@" ) > "$O/$name.log" 2>&1; local rc=$?; echo "{\"step\": \"$name\", \"rc\": $rc}" >> "$O/steps.jsonl"; echo "   rc=$rc"; }
need() { for f in "$@"; do test -s "$f" || { echo "missing input: $f"; return 4; }; done; }
P() { env PYTHONPATH="$G" python3 "$@"; }
EMPH="zˤ|z sˤ|s tˤ|t ðˤ|ð rˤ|r"; PAIRARGS=""; for p in $EMPH; do PAIRARGS="$PAIRARGS --pair $p"; done

step inputs need "$HYBP_DIR/checkpoint_008000.pt" "$HYB" "$KTRAIN" "$KEVAL" "$PARENT_MANIFEST"
step tests_new "$STAGE/cpu.sh" "$V/run_pytest.py" "$G/tests"
step inv_parent P "$V/inventory.py" "$O/inventory_parent.json" "$PARENT_MANIFEST"
step inv_kab_train P "$V/inventory.py" "$O/inventory_kab_train.json" "$KTRAIN" --language kab
step inv_kab_eval P "$V/inventory.py" "$O/inventory_kab_eval.json" "$KEVAL" --language kab
INVS="$O/inventory_parent.json,$O/inventory_kab_train.json,$O/inventory_kab_eval.json"
# exposure: the parents' corpus whole, and the donor rows AS THE TRAINER KEEPS THEM with the segments held out
# (--kept: rows holding an audited segment are dropped by the trainer's own rule); a hit in what remains is another
# spelling, another phone field or the orthography
step expo_zx P "$N/exposure_audit2.py" "zˤ" "$O/exposure_zx.json" --orth "zˤ=ẓ" --not-audited "base model pretraining data" "parent_training=$PARENT_MANIFEST" --kept acquisition_kept "acquisition_kept=$KTRAIN"
step expo_zx_dx P "$N/exposure_audit2.py" "zˤ,ðˤ" "$O/exposure_zx_dx.json" --orth "zˤ=ẓ" --orth "ðˤ=ḍ" --not-audited "base model pretraining data" "parent_training=$PARENT_MANIFEST" --kept acquisition_kept "acquisition_kept=$KTRAIN"
step expo_q P "$N/exposure_audit2.py" "q" "$O/exposure_q.json" --orth "q=q" --not-audited "base model pretraining data" "parent_training=$PARENT_MANIFEST" --kept acquisition_kept "acquisition_kept=$KTRAIN"
# unshared-modifier control: map, then the derived parent (tensors proved equal, arm label and map only)
step unshared_map P "$N/unshared_modifier.py" mod_pharyngealized "$INVS" "$O/unshared_map.json"
step unshared_parent "$STAGE/cpu.sh" "$N/derive_shuffle_ckpt.py" from-hybrid "$HYBP_DIR" 8000 "$O/W2-HYBRID-UNSH/train" "$O/unshared_map.json"
# corrected shuffled-parent maps over the whole inventory (two seeds each: one map is one draw). Refusals are findings.
# relational: one unconstrained draw and one whose pair bases stay about as close as in truth (a tight bound would
# send coronals to coronals and leak phonetic truth: read pair_bases_core_distance and the images in both reports)
step map_relational_free P "$N/relational_shuffle.py" relational 20261211 "$INVS" "$O/map_relational_free.json" $PAIRARGS
step map_relational_bounded P "$N/relational_shuffle.py" relational 20261212 "$INVS" "$O/map_relational_bounded.json" $PAIRARGS --max-base-stretch 0.25 --tries 2000
for s in 20261211 20261212; do
  step "map_full_$s" P "$N/relational_shuffle.py" full $s "$INVS" "$O/map_full_$s.json" $PAIRARGS --tries 2000
done
# panels (model-independent selections; refuse to overwrite)
step panel_twin_z P "$N/build_twin_panel.py" "$KEVAL" z "zˤ,sˤ,tˤ,ðˤ,rˤ" "$O/kab_ztwin.jsonl" 200
step panel_q P "$G/experiments/r9/acq/xz/build_xz_panel2.py" "$KEVAL" q "$O/kab_qx2.jsonl"
# reading aids
step mod_norms "$STAGE/cpu.sh" "$V/mod_norms.py" "$R9/v2" "$HYB" "$O/mod_norms_hybrid_xz.json" "zˤ|z" "sˤ|s" "tˤ|t" "ðˤ|ð" "rˤ|r" --also mod_labialized --language kab
step unk_drift_raw "$STAGE/cpu.sh" "$N/unk_drift.py" "$ATOMP" "$ATOMA" "$O/unk_drift_atom_xz.json" "zˤ" "sˤ|s" "tˤ|t" "ðˤ|ð" "rˤ|r"
python3 - "$O" <<'PY'
import json, sys
o = sys.argv[1]
steps = [json.loads(x) for x in open(f"{o}/steps.jsonl")]
body = {"schema": "upb-next-prep-cpu/1", "status": "COMPLETE" if all(s["rc"] == 0 for s in steps) else "FAILED", "steps": steps}
import os
json.dump(body, open(f"{o}/SUMMARY.json.tmp", "w"), indent=1)
os.replace(f"{o}/SUMMARY.json.tmp", f"{o}/SUMMARY.json")
print(json.dumps(body))
sys.exit(0 if body["status"] == "COMPLETE" else 4)
PY
