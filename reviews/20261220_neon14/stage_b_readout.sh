#!/bin/bash
# §59 B-arm readout staging (run parts on dgx after B1/B2 gens+scores PASS).
# B1 recognition files are dgx-native; B2 files are relayed dgx2->Mac->dgx
# by the coordinator with per-hop SHA-256 (inter-worker scp fails, see
# step5 REPORT §4). This script (dgx side) copies B1 natives + parent/arfs0
# into /tmp/step9read/b1 and B2 relays (already placed by coordinator in
# /tmp/step9read/b2_in/) into /tmp/step9read/b2, then lists hashes.
set -eu
mkdir -p /tmp/step9read/b1 /tmp/step9read/b2
cd ~/upb-runtime/exp/nc1
for pair in "SEQSTEP5B1AR-S23DE-EMA step4_de" "SEQSTEP5B1AR-S23ES-EMA step4_es" "SEQSTEP5B1AR-S23PT-EMA step4_pt" "SEQSTEP5B1AR-S23AR-EMA step4_ar" "SEQSTEP5B1AR-S23PV500-EMA step4_pv500" "SEQSTEP5B1AR-S23PV47-EMA step4_pv47"; do
  set -- $pair
  cp $1/${1}_preserve/recognition.json /tmp/step9read/b1/$2.json
done
for f in step4_de step4_es step4_pt step4_ar step4_pv500 step4_pv47; do
  cp /tmp/step9read/b2_in/$f.json /tmp/step9read/b2/$f.json
done
for arm in b1 b2; do
  for f in parent_de parent_es parent_pt parent_pv500 arfs0; do
    cp /tmp/step4read/files/$f.json /tmp/step9read/$arm/$f.json
  done
done
sha256sum /tmp/step9read/b1/*.json /tmp/step9read/b2/*.json | sort -k2
echo STAGED
