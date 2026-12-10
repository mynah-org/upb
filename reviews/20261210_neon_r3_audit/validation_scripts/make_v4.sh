set -euo pipefail
R9=$HOME/fable-upb-staging/regression/upb_native_r9; V3=$R9/v3; V4=$R9/v4; ST=$R9/staging_v4
test ! -e $V4 || { echo "$V4 exists"; exit 6; }
( cd $V3 && sha256sum -c SOURCES.sha256 --quiet )
mkdir $V4
# the files of the pinned list, the tests, the checkers and launchers that live beside them; nothing else (no pycache, no backups)
( cd $V3 && cut -c67- SOURCES.sha256 | while read -r f; do mkdir -p "$V4/$(dirname "$f")"; cp -p "$f" "$V4/$f"; done )
cp -rp $V3/tests $V4/tests; rm -rf $V4/tests/__pycache__
for f in stage_smoke_check.py payload_compare.py run_acq3_stage_smoke.sh DONOR_RECEIPT.json run_acq3_cpu_powercut.sh run_acq3_cpu_powercut_last.sh; do cp -p $V3/$f $V4/$f; done
cp -p $ST/upbn/objective3.py $ST/upbn/acquire3.py $V4/upbn/; cp -p $ST/tests/test_objective3.py $V4/tests/; cp -p $ST/run_audit_evidence.sh $V4/
cp -p $ST/tests/test_stage_smoke.py $V4/tests/; cp -p $ST/stage_smoke_check.py $ST/run_acq3_stage_smoke.sh $V4/
sed -i 's#/v3/#/v4/#g; s#\$R9/v3#$R9/v4#g; s#"\$R9"/v3#"$R9"/v4#g' $V4/*.sh
grep -n "v3" $V4/*.sh | grep -v "^.*:#" | head -20 || true
( cd $V4 && cut -c67- $V3/SOURCES.sha256 | xargs sha256sum > SOURCES.sha256 && sha256sum -c SOURCES.sha256 --quiet && sha256sum SOURCES.sha256 )
diff <(cd $V3 && cat SOURCES.sha256) <(cd $V4 && cat SOURCES.sha256) | grep '^>' | cut -c69-
