#!/bin/bash
# STIT-first layer-2 runs for the donor atlas (CPU only, read-only on data; outputs only in this directory).
set -u
D=$HOME/fable-upb-staging/regression/donor_atlas; C=$HOME/fable-upb-staging/cpu.sh; S=$HOME/stit-integration/stit_cli.py
M=/home/gabriele/frankenstein-lab/phon/pilot_xhsn/data_N/train_ipa.jsonl
P=/home/gabriele/frankenstein-lab/phon/allophant/pylib/allophant/package_data/allophoible.csv
OLD=$HOME/fable-upb-staging/regression/atlas/mixed23_exposure.json
ISO=am=amh,cs=ces,de=deu,en=eng,es=spa,et=ekk,fr=fra,ha=hau,hi=hin,it=ita,ko=kor,lg=lug,nl=nld,pl=pol,pt=por,ru=rus,rw=kin,sn=sna,sw=swh,tr=tur,xh=xho,yo=yor,zu=zul
G="--lang-field lang,language --lang-regex /data/([a-z]{2,3})(?:\.[a-z0-9_]+)?/ --lang-regex /mls_([a-z]{2})"
cd $D
# 1. the 78-vs-201 discrepancy: old extractor segmenter vs the contract, on the old exposure table
$C $S segmenter-check --segmenter upb_iface.ipa:phone_string --segmenter-path $HOME/fable-upb-staging/fable-experiments \
   --atlas $OLD --vs-contract --out segcheck_old_extractor.json --format text > segcheck_old_extractor.txt 2>&1 &
# 2. unique-audio atlas (each path counted once) under stit.ipa-seg/1
$C $S atlas $M $G --unique --reference $OLD --out atlas_mixed23_unique.json --format text > atlas_mixed23_unique.txt 2>&1 &
# 3. weighted atlas re-run with the same contract (the existing one is kept untouched)
$C $S atlas $M $G --reference $OLD --out atlas_mixed23_weighted.json --format text > atlas_mixed23_weighted.txt 2>&1 &
# 4. label-vs-PHOIBLE-style inventory discrepancy audit (layer 1 vs layer 2)
$C $S inventory $M $G --phoible $P --iso $ISO --out inventory_phoible.json --format text > inventory_phoible.txt 2>&1 &
wait
echo STIT_DONE > STIT_DONE
