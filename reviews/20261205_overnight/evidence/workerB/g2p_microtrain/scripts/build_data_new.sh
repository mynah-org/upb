#!/usr/bin/env bash
# The NEW arm's data directory (CPU, no GPU, never overwrites): the relabelled manifests (copies, read-only), the
# ORIGINAL latents store and its meta (labels do not change the audio or its Mimi latents: same latents_file paths,
# same mimi_hash, so the trainer never re-encodes), the balanced validation rows relabelled, SHA256SUMS; then the
# twin checks against the OLD arm's files.
# usage: build_data_new.sh [RELABEL_DIR]   (default: the relabel of the reviewed tables, g2p_mit_relabel)
set -euo pipefail
G=$HOME/fable-upb-staging/regression/g2p_microtrain
X=$HOME/frankenstein-lab/phon/pilot_xhsn; O=$X/data_N; OV=$X/arms/N/valid_ipa.jsonl
M=${1:-$HOME/fable-upb-staging/regression/g2p_mit_relabel/mixed23_data_N_mit}
D=$G/data_NEW; LANGS=zu,xh,sn,yo,ha,lg,rw,sw,am
test ! -e $D || { echo "$D exists: a data directory is never rebuilt in place (new name)"; exit 1; }
(cd $O && sha256sum -c --quiet SHA256SUMS) || { echo "ORIGINAL MANIFEST DIFFERS"; exit 1; }
mkdir -p $D
cp $M/train_ipa.jsonl $M/train_ipa_latents.jsonl $M/RELABEL_REPORT.json $D/
cp $O/train_ipa_latents.meta.json $D/
for l in latents_afr latents_eu latents_xhsn; do ln -s "$(readlink -f $O/$l)" $D/$l; done
$HOME/fable-upb-staging/cpu.sh $G/scripts/mk_valid_twin.py $OV $M/valid_ipa.jsonl $D/valid_ipa.jsonl
chmod a-w $D/train_ipa.jsonl $D/train_ipa_latents.jsonl $D/train_ipa_latents.meta.json $D/valid_ipa.jsonl
(cd $D && sha256sum train_ipa.jsonl train_ipa_latents.jsonl train_ipa_latents.meta.json valid_ipa.jsonl > SHA256SUMS)
echo "SOURCE $M" > $D/SOURCE.txt; sha256sum $M/train_ipa.jsonl $M/train_ipa_latents.jsonl $M/valid_ipa.jsonl >> $D/SOURCE.txt
T=$G/scripts/twin_check.py; C=$G/checks
for p in "train_ipa.jsonl $O/train_ipa.jsonl" "train_ipa_latents.jsonl $O/train_ipa_latents.jsonl" "valid_ipa.jsonl $OV"; do
  set -- $p
  $HOME/fable-upb-staging/cpu.sh $T $2 $D/$1 --langs $LANGS --out $C/twin_data_NEW_${1%.jsonl}.json | head -1
done
cmp -s $O/train_ipa_latents.meta.json $D/train_ipa_latents.meta.json && echo "META identical (no re-encode)"
echo BUILD_DATA_NEW_DONE
