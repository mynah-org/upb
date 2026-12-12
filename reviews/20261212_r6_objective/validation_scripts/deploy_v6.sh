#!/usr/bin/env bash
# Deploy trainer revision 6 BESIDE revisions 3-5 in the campaign tree of this worker (additive: a new directory v6/,
# nothing existing is modified). v6 = the pinned v5 directory with the two changed trainer files, the new test file,
# the evidence script extended by the revision-6 mutations, and its own source list (same file names as v5's).
# usage: deploy_v6.sh SRC_DIR      SRC_DIR holds acquire3.py, objective3.py, test_objective6.py, r6_mutations.py
set -euo pipefail
SRC=${1:?}; R9=$HOME/fable-upb-staging/regression/upb_native_r9
test ! -e "$R9/v6"; ( cd "$R9/v5" && sha256sum -c SOURCES.sha256 --quiet )
mkdir "$R9/v6"; ( cd "$R9/v5" && tar cf - --exclude=__pycache__ . ) | ( cd "$R9/v6" && tar xf - )
cp "$SRC/acquire3.py" "$SRC/objective3.py" "$R9/v6/upbn/"; cp "$SRC/test_objective6.py" "$R9/v6/tests/"
sed -i 's#\$R9/v5/#$R9/v6/#g; s#"\$R9"/v5/#"$R9"/v6/#g; s#cd "\$R9/v5"#cd "$R9/v6"#g' "$R9"/v6/*.sh
python3 - "$R9/v6/run_audit_evidence.sh" "$SRC/r6_mutations.py" <<'PY'
import sys
p, block = sys.argv[1], open(sys.argv[2]).read()
s = open(p).read()
a = "tests/test_objective3.py tests/test_smoke_check.py"
assert s.count(a) == 1; s = s.replace(a, "tests/test_objective3.py tests/test_objective6.py tests/test_smoke_check.py")
b = "ok = rc == \"0\" and not failed and len(passed) > 0 and all(v == \"DETECTED\" for v in mut.values())"
assert s.count(b) == 1; s = s.replace(b, block + b)
open(p, "w").write(s)
PY
( cd "$R9/v6" && sha256sum $(awk '{print $2}' "$R9/v5/SOURCES.sha256") > SOURCES.sha256 && sha256sum -c SOURCES.sha256 --quiet )
grep -c "v5" "$R9"/v6/*.sh || true
echo "v6 deployed: digest $(sha256sum "$R9/v6/SOURCES.sha256" | cut -d' ' -f1)"
diff <(awk '{print $2}' "$R9/v5/SOURCES.sha256") <(awk '{print $2}' "$R9/v6/SOURCES.sha256") && echo "same file list"
join -j 2 <(sort -k2 "$R9/v5/SOURCES.sha256") <(sort -k2 "$R9/v6/SOURCES.sha256") | awk '$2 != $3 {print "changed:", $1}'
