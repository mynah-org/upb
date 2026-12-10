#!/usr/bin/env bash
# Block until every listed result file exists, is complete JSON and reports a passing status (results pulled from
# the peer worker by peer_sync.sh), or fail. Uses no GPU. Fail-closed: a result whose status is a failure ends the
# wait at once with exit 8 (the first version accepted any non-empty file, so a failed gate on the peer would have
# released the job: implementation audit 2026-12-10, D-04); an unreadable or status-less file counts as missing.
# usage: wait_files.sh TIMEOUT_S FILE [FILE...]     exit 0 all passed, 2 usage, 7 timeout, 8 a gate failed
set -uo pipefail
T=${1:?}; shift; t0=$(date +%s)
(( $# >= 1 )) || { echo "wait_files.sh: no file given" >&2; exit 2; }   # an empty list is not "all present"
state() { python3 - "$1" <<'PY'
import json, sys
try:
    d = json.load(open(sys.argv[1]))
except Exception:
    print("MISSING"); raise SystemExit
s = d.get("status") if isinstance(d, dict) else None
print("PASS" if s in ("COMPLETE", "PASS", "SMOKE_OK", "INTEGRITY_OK") else "MISSING" if s is None else f"FAILED:{s}")
PY
}
while true; do
  missing=0
  for f in "$@"; do
    s=MISSING; [[ -s "$f" ]] && s=$(state "$f")
    case "$s" in PASS) ;; MISSING) missing=$((missing + 1)) ;; *) echo "gate file $f: $s" >&2; exit 8 ;; esac
  done
  (( missing == 0 )) && exit 0
  left=$(( T - ($(date +%s) - t0) ))
  (( left <= 0 )) && { echo "timeout: $missing file(s) still missing" >&2; exit 7; }
  sleep $(( left < 300 ? left : 300 ))
done
