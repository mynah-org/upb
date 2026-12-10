set -euo pipefail
R9=$HOME/fable-upb-staging/regression/upb_native_r9; V4=$R9/v4; V5=$R9/v5; ST=$R9/staging_v5
test ! -e $V5 || { echo "$V5 exists"; exit 6; }
( cd $V4 && sha256sum -c SOURCES.sha256 --quiet )
mkdir $V5
( cd $V4 && cut -c67- SOURCES.sha256 | while read -r f; do mkdir -p "$V5/$(dirname "$f")"; cp -p "$f" "$V5/$f"; done )
cp -rp $V4/tests $V5/tests; rm -rf $V5/tests/__pycache__
for f in stage_smoke_check.py payload_compare.py run_acq3_stage_smoke.sh DONOR_RECEIPT.json; do cp -p $V4/$f $V5/$f; done
cp -p $ST/upbn/encoder.py $ST/upbn/acquire3.py $V5/upbn/; cp -p $ST/tests/test_objective3.py $ST/tests/test_stage_smoke.py $V5/tests/; cp -p $ST/run_audit_evidence.sh $ST/stage_smoke_check.py $ST/run_acq3_stage_smoke.sh $V5/
sed -i 's#/v3/#/v5/#g; s#\$R9/v3#$R9/v5#g; s#"\$R9"/v3#"$R9"/v5#g; s#/v4/#/v5/#g; s#\$R9/v4#$R9/v5#g; s#"\$R9"/v4#"$R9"/v5#g' $V5/*.sh
( cd $V5 && cut -c67- $V4/SOURCES.sha256 | xargs sha256sum > SOURCES.sha256 && sha256sum -c SOURCES.sha256 --quiet && sha256sum SOURCES.sha256 )
diff <(cat $V4/SOURCES.sha256) <(cat $V5/SOURCES.sha256) | grep '^>' | cut -c69- || true
