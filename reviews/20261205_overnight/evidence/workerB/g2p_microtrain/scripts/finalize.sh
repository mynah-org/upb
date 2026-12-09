#!/usr/bin/env bash
# One CPU chain from a code snapshot to training-ready arms (no GPU; never overwrites; stops at the first failure):
#   relabel_v2.py -> manifests/mixed23_data_N_v2_<commit>/{OLD,NEW} (+ SHA256SUMS) -> twin_check x3 -> label_checks
#   -> heldout_check -> eval_ipa_map (eval_inputs/ipa_map_NEW.json) -> mk_arms.py -> prep_arms.sh --copy-parent
#   -> arms/PREP_PASS (read by the g2pmt-T-* jobs).
# usage: finalize.sh CODE_SNAPSHOT_DIR [FLAGS_TOOLS_DIR] [EXCLUDE_FLAGS]
set -euo pipefail
G=$HOME/fable-upb-staging/regression/g2p_microtrain; CODE=$(cd "$1" && pwd); FLAGS=${2:-}; XF=${3:-}
SHA=$(cat $CODE/COMMIT); M=$G/manifests/mixed23_data_N_v2_$SHA; A=$G/arms; LANGS=zu,xh,sn,yo,ha,lg,rw,sw,am
CPU=$HOME/fable-upb-staging/cpu.sh; SRC=$HOME/frankenstein-lab/phon/pilot_xhsn/data_N
test ! -e $M && test ! -e $A || { echo "$M or $A exists: never overwritten"; exit 1; }
$CPU $G/scripts/relabel_v2.py --src $SRC --code $CODE --upb $G/tools --out $M ${FLAGS:+--flags $FLAGS} ${XF:+--exclude-flags $XF}
for a in OLD NEW; do (cd $M/$a && chmod a-w *.jsonl && sha256sum train_ipa.jsonl train_ipa_latents.jsonl valid_ipa.jsonl > SHA256SUMS); done
for f in train_ipa train_ipa_latents valid_ipa; do
  $CPU $G/scripts/twin_check.py $M/OLD/$f.jsonl $M/NEW/$f.jsonl --langs $LANGS --out $M/twin_$f.json | head -1
done
$CPU $G/scripts/label_checks.py --old $M/OLD/train_ipa.jsonl --new $M/NEW/train_ipa.jsonl --code $CODE --upb $G/tools \
  --tokenizer $HOME/frankenstein-lab/phon/v3_060/ipa_sp4000_v3.json --langs $LANGS --out $M/label_checks.json | tail -5
$CPU $G/scripts/heldout_check.py --manifest $M/NEW/train_ipa.jsonl --texts $G/eval_inputs/texts_af.json \
  --texts $G/eval_inputs/texts_xhsn_synth.json --texts $G/eval_inputs/texts_eu.json --out $M/heldout.json
test ! -e $G/eval_inputs/ipa_map_NEW.json || { echo "ipa_map_NEW.json exists"; exit 1; }
chmod u+w $G/eval_inputs
$CPU $G/scripts/eval_ipa_map.py --code $CODE --texts $G/eval_inputs/texts_af.json --texts $G/eval_inputs/texts_xhsn_synth.json \
  --langs $LANGS --out $G/eval_inputs/ipa_map_NEW.json
(cd $G/eval_inputs && sha256sum texts_af.json texts_xhsn_synth.json texts_eu.json ipa_map_NEW.json ipa_map_NEW_EXCLUDED.json > SHA256SUMS)
$HOME/frankenstein-lab/envs/f2/bin/python $G/scripts/mk_arms.py --manifests $M --arms $A
bash $G/scripts/prep_arms.sh $A --copy-parent | tee $A/PREP.log
grep -q "^REPLAY_MATCHED PASS" $A/PREP.log && ! grep -qE "^(GATE|VERIFY|PARENT|PRE|E4CHK) .* rc=[1-9]|STIT_PREFLIGHT .* rc=[12]" $A/PREP.log \
  || { echo "PREP NOT PASSED: see $A/PREP.log"; exit 1; }
date -Is > $A/PREP_PASS; echo "FINALIZE_PASS $M $A"
