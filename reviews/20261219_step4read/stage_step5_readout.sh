#!/bin/bash
# §58 readout staging (run on dgx after both arms' gens PASS).
# Copies A1 recognition files dgx2->dgx hash-verified into /tmp/step5read/a1
# with step4_* filenames; A2 files native-dgx into /tmp/step5read/a2.
# Parent/ARFS0 copies reused from /tmp/step4read/files (hashes re-verified
# against reviews/20261219_step4read/source_hashes_dgx2.txt).
set -eu
A1MAP="SEQSTEP5A1AR-S23DE-R2-EMA step4_de
SEQSTEP5A1AR-S23ES-R2-EMA step4_es
SEQSTEP5A1AR-S23PT-R2-EMA step4_pt
SEQSTEP5A1AR-S23AR-R2-EMA step4_ar
SEQSTEP5A1AR-S23PV500-R2-EMA step4_pv500
SEQSTEP5A1AR-S23PV47-R2-EMA step4_pv47
SEQSTEP3TRIM25PS23-ARFS0-EMA arfs0"
mkdir -p /tmp/step5read/a1 /tmp/step5read/a2 /tmp/step5read/parent
echo "$A1MAP" | while read -r src dst; do
  scp -q dgx2:upb-runtime/exp/nc1/$src/${src}_preserve/recognition.json /tmp/step5read/a1/$dst.json
done
A2MAP="SEQSTEP5A2AR-S23DE-EMA step4_de
SEQSTEP5A2AR-S23ES-EMA step4_es
SEQSTEP5A2AR-S23PT-EMA step4_pt
SEQSTEP5A2AR-S23AR-R2-EMA step4_ar
SEQSTEP5A2AR-S23PV500-EMA step4_pv500
SEQSTEP5A2AR-S23PV47-EMA step4_pv47"
echo "$A2MAP" | while read -r src dst; do
  cp ~/upb-runtime/exp/nc1/$src/${src}_preserve/recognition.json /tmp/step5read/a2/$dst.json
done
for f in parent_de parent_es parent_pt parent_pv500; do
  cp /tmp/step4read/files/$f.json /tmp/step5read/a1/$f.json
  cp /tmp/step4read/files/$f.json /tmp/step5read/a2/$f.json
done
cp /tmp/step4read/files/arfs0.json /tmp/step5read/a1/arfs0.json
cp /tmp/step4read/files/arfs0.json /tmp/step5read/a2/arfs0.json
sha256sum /tmp/step5read/a1/*.json /tmp/step5read/a2/*.json | sort -k2
echo STAGED
