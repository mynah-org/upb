You are an independent reviewer (role: Neon, high effort). Yesterday you reviewed new tooling and reported defects. Below are the FIXES of the critical and high findings and their regression tests, as diffs against the code you reviewed, followed by the full current text of the two most safety-critical files. This is a focused follow-up: do not re-review everything.

For each fix answer: (1) does it close the finding completely, or is a bypass / wrong case left (give the concrete input)? (2) did the fix introduce a new defect (one already did: a tie-break requeue that never terminated on near-ties; it is corrected in the diff, check that correction too)? (3) would the regression test fail on the ORIGINAL defective code and pass only for a correct implementation, or can a wrong implementation still pass it (name the mutation)? (4) any remaining fail-open path in the launcher guards: think like an adversary who can pass any options and environment to run_train.sh but cannot edit files.
Give findings with severity, exact location, failing input and minimal fix. End with: the fixes you consider closed, the ones still open, and the single most important remaining risk.

Facts you can rely on: the trainer (acquire3.py) uses argparse with default abbreviation handling; the launcher appends its own options BEFORE the caller's "$@"; `upb_guard_gate` is called from run_train.sh with the step count parsed from "$@"; the evidence that the new tests fail on the original code: 9 tests of the launcher/verdict suites and 12 of the toolkit suites fail on the pre-fix sources and pass after.

=== DIFF 1: launcher guards, cycle runner, verdict tool and their tests (repository UPB) ===
diff --git a/experiments/nc1/fetch.sh b/experiments/nc1/fetch.sh
new file mode 100644
index 0000000..77d51e3
--- /dev/null
+++ b/experiments/nc1/fetch.sh
@@ -0,0 +1,29 @@
+# Sourced by collect.sh and preserve_score.sh (needs X = the cycle's runtime directory and UPB_PEER_SSH).
+# upb_fetch ARM NAME   bring $X/ARM/NAME (a finished generation directory: it holds results.json) from the peer.
+#   returns 0 = present here (already, or fetched now), 1 = the peer does not have it (yet), 2 = error
+# The transfer goes into a temporary directory and is moved into place only when the pipe succeeded AND the number of
+# files equals the peer's: an interrupted transfer used to leave results.json and part of the audio, and every later
+# run took the directory as complete (independent review, 2026-12-13). A peer that cannot be reached is an error, not
+# "not ready".
+upb_fetch() {
+  local arm=$1 name=$2 dst tmp rc n_remote n_local
+  if ! [[ "$arm" =~ ^[A-Za-z0-9._-]+$ && "$name" =~ ^[A-Za-z0-9._-]+$ ]]; then echo "refused: '$arm' / '$name' is not a plain name" >&2; return 2; fi
+  dst="$X/$arm/$name"
+  [[ -s "$dst/results.json" ]] && return 0
+  ssh -o BatchMode=yes -o ConnectTimeout=15 "$UPB_PEER_SSH" "test -s ~/upb-runtime/exp/nc1/$arm/$name/results.json"; rc=$?
+  if (( rc == 1 )); then return 1; fi
+  if (( rc != 0 )); then echo "fetch error: the peer could not be asked about $arm/$name (ssh exit $rc)" >&2; return 2; fi
+  mkdir -p "$X/$arm"; tmp="$X/$arm/.fetch_$name.$$"; mkdir -p "$tmp"
+  if ssh -o BatchMode=yes "$UPB_PEER_SSH" "cd ~/upb-runtime/exp/nc1/$arm && tar cf - $name" | tar xf - -C "$tmp" && [[ -s "$tmp/$name/results.json" ]]; then
+    n_remote=$(ssh -o BatchMode=yes "$UPB_PEER_SSH" "find ~/upb-runtime/exp/nc1/$arm/$name -type f | wc -l" | tr -dc 0-9)
+    n_local=$(find "$tmp/$name" -type f | wc -l | tr -dc 0-9)
+    if [[ -n "$n_remote" && "$n_remote" == "$n_local" ]]; then
+      [[ -e "$dst" ]] && mv "$dst" "$dst.partial_$(date -u +%Y%m%dT%H%M%SZ)"
+      mv "$tmp/$name" "$dst" && rmdir "$tmp" && echo "fetched $arm $name ($n_local files)" && return 0
+    fi
+    echo "fetch error: $arm/$name has $n_local files here, $n_remote on the peer" >&2
+  else
+    echo "fetch error: the transfer of $arm/$name did not complete" >&2
+  fi
+  mv "$tmp" "$X/$arm/.fetch_failed_$name.$(date -u +%Y%m%dT%H%M%SZ)"; return 2
+}
diff --git a/experiments/nc1/run.sh b/experiments/nc1/run.sh
index ba84aca..f8aa9dd 100644
--- a/experiments/nc1/run.sh
+++ b/experiments/nc1/run.sh
@@ -34,7 +34,7 @@ step() {
             test -s "$D/train/checkpoint_000006.pt"; "$UPB_PY" "$S/validation/cleanup.py" "$D" "$D/cleanup.json" ;;
     train)  ARM=$1; PARENT=$2; shift 2; D="$X/$ARM"; mkdir -p "$D"; STAGE=${UPB_GATE_STAGE:-NC1}; G="$D/gate_$STAGE.$(date -u +%Y%m%dT%H%M%SZ).json"
             "$UPB_PY" "$UPB_REPO/experiments/r9/v3/audit_ledger.py" gate "$UPB_LEDGER" "$STAGE" "$G" --evidence-root "$R9ROOT" ${UPB_GATE_WORKER:+--worker "$UPB_GATE_WORKER"} > /dev/null
-            UPB_STAGE_ESTIMATE_H=${UPB_STAGE_ESTIMATE_H:-0.35} UPB_GATE_RESULT="$G" bash "$S/run_train.sh" "$D" "$PARENT" "$@"
+            UPB_STAGE_ESTIMATE_H=${UPB_STAGE_ESTIMATE_H:-0.35} UPB_GATE_RESULT="$G" UPB_GATE_STAGE="$STAGE" bash "$S/run_train.sh" "$D" "$PARENT" "$@"
             "$UPB_PY" -c "import json,sys; sys.exit(0 if json.load(open(sys.argv[1])).get('status')=='COMPLETE' else 1)" "$D/train/results.json" ;;
     read|gen) ARM=$1; CK=$2; PN=$3; PAN=$4; REV=${5:-$(upb_commit)}; D="$X/$ARM/gen_$PN"
             if [[ ! -s "$D/results.json" ]]; then [[ -e "$D" ]] && mv "$D" "$D.failed_$(date -u +%Y%m%dT%H%M%SZ)"
@@ -43,7 +43,9 @@ step() {
     score)  ARM=$1; PN=$2; bash "$S/run_score.sh" "$X/$ARM/gen_$PN" "$ARM" "$CFG" ;;
     retain) ARM=$1; D="$X/$ARM"
             CUDA_VISIBLE_DEVICES="" "$UPB_PY" "$S/retain.py" "$D/train" "$UPB_RUNTIME/queues/standalone.json" "$UPB_CAMPAIGN_QUEUE" --remove-full
-            for g in "$D"/gen_*; do [[ -d "$g" && ! -e "$g/flac_manifest.json" ]] && "$UPB_PY" "$S/audio_to_flac.py" "$g" --remove-wav; done ;;
+            for g in "$D"/gen_*; do      # finished generations only (a directory set aside as .failed_* keeps its files); an `if`, so the loop's status is not a skipped directory's
+              if [[ -d "$g" && "$g" != *.failed_* && -s "$g/results.json" && ! -e "$g/flac_manifest.json" ]]; then "$UPB_PY" "$S/audio_to_flac.py" "$g" --remove-wav; fi
+            done ;;
     chimera) ARM=$1; BB=$2; ENC=$3; mkdir -p "$X/$ARM"    # diagnostic: backbone of one arm, encoder of another (CPU)
             CUDA_VISIBLE_DEVICES="" nice -n 10 "$UPB_PY" "$UPB_REPO/experiments/r9/next/derive_chimera.py" "$BB" "$ENC" "$X/$ARM/chimera.pt" ;;
     modscale) ARM=$1; CK=$2; ROW=$3; SC=$4; mkdir -p "$X/$ARM"   # diagnostic: one modifier vector scaled (CPU)
diff --git a/experiments/nc1/verdicts.py b/experiments/nc1/verdicts.py
index 7d68564..860bda8 100644
--- a/experiments/nc1/verdicts.py
+++ b/experiments/nc1/verdicts.py
@@ -30,20 +30,27 @@ def counts(table: dict, arm: str, contrast: str):
     row = ((table.get("systems") or {}).get(arm) or {}).get(contrast)
     if row is None:
         return None
-    n, scored = row.get("target_read"), row.get("target_scored")
-    for k in ("marked", "marked_and_identity"):
-        if row.get(k) is not None and scored is not None and row[k] > scored:
-            raise ValueError(f"{arm} {contrast}: {k} = {row[k]} exceeds the {scored} tokens the probe scored")
-    if row.get("decoded_identity") is not None and n is not None and row["decoded_identity"] > n:
-        raise ValueError(f"{arm} {contrast}: decoded_identity exceeds the tokens read")
-    if row.get("marked_and_identity") is not None and row.get("marked") is not None and row["marked_and_identity"] > row["marked"]:
-        raise ValueError(f"{arm} {contrast}: joint count above the marked count")
+    def above(a, b, what):
+        if row.get(a) is not None and row.get(b) is not None and row[a] > row[b]:
+            raise ValueError(f"{arm} {contrast}: {a} = {row[a]} exceeds {b} = {row[b]} ({what})")
+
+    for k, v in row.items():
+        if isinstance(v, (int, float)) and not isinstance(v, bool) and v < 0:
+            raise ValueError(f"{arm} {contrast}: negative count {k} = {v}")
+    above("target_scored", "target_read", "the probe cannot score more tokens than were read")
+    above("marked", "target_scored", "marked tokens are scored tokens")
+    above("marked_and_identity", "target_scored", "joint tokens are scored tokens")
+    above("marked_and_identity", "marked", "joint tokens are marked tokens")
+    above("marked_and_identity", "decoded_identity", "joint tokens are identified tokens")
+    above("decoded_identity", "target_read", "identified tokens are read tokens")
+    above("twin_scored", "twin_read", "the probe cannot score more twin tokens than were read")
+    above("twin_marked", "twin_scored", "marked twin tokens are scored twin tokens")
     return row
 
 
 def margin(row: dict):
     """Marked recall minus the twin's false-alarm rate, or None when either denominator is empty (pure)."""
-    if not row or not row.get("target_scored") or not row.get("twin_scored"):
+    if not row or not row.get("target_scored") or not row.get("twin_scored") or row.get("marked") is None or row.get("twin_marked") is None:
         return None
     return row["marked"] / row["target_scored"] - row["twin_marked"] / row["twin_scored"]
 
@@ -51,6 +58,8 @@ def margin(row: dict):
 def evaluator_status(cap: dict, tables: dict) -> dict:
     """Is the capability's measure usable? A 'margin' capability must show its control arm (never trained on it)
     BELOW the absence ceiling; a 'joint' capability must have joint counts in the table for its absent arm."""
+    if cap.get("kind") not in ("joint", "margin"):
+        raise ValueError(f"unknown capability kind {cap.get('kind')!r} (joint, margin)")
     t = tables.get(cap["table"])
     if t is None:
         return {"status": UNSUPPORTED, "reason": f"table {cap['table']} not given"}
@@ -64,9 +73,13 @@ def evaluator_status(cap: dict, tables: dict) -> dict:
                     "reason": f"the control arm, which never trained the capability, reads {m:.2f} (ceiling for 'absent': {cap['absent_max']})"}
         return {"status": "SUPPORTED", "control_arm": ctrl, "control_margin": round(m, 4)}
     row = counts(t, cap.get("absent_arm"), cap["contrast"]) if cap.get("absent_arm") else None
-    if row is None or row.get("marked_and_identity") is None:
-        return {"status": UNSUPPORTED, "reason": "no joint count for the arm that never trained the capability"}
-    return {"status": "SUPPORTED", "absent_arm": cap["absent_arm"], "absent_level": row["marked_and_identity"]}
+    v = value(cap, row)
+    if v is None:
+        return {"status": UNSUPPORTED, "reason": "no joint count (or no scored token) for the arm that never trained the capability"}
+    if v + cap["spread"] >= cap["acquired_min"]:      # the control must read ABSENT, as for a margin capability
+        return {"status": UNSUPPORTED, "absent_arm": cap["absent_arm"], "absent_level": v,
+                "reason": f"the arm that never trained the capability reads {v}, within {cap['spread']} of the acquisition threshold {cap['acquired_min']}"}
+    return {"status": "SUPPORTED", "absent_arm": cap["absent_arm"], "absent_level": v}
 
 
 def value(cap: dict, row: dict):
@@ -74,6 +87,8 @@ def value(cap: dict, row: dict):
         return None
     if cap["kind"] == "margin":
         return margin(row)
+    if not row.get("target_read") or not row.get("target_scored"):
+        return None                                # nothing read or scored: no measurement, never a zero
     return row.get("marked_and_identity")          # joint only: marking alone is not a value of this capability
 
 
@@ -95,15 +110,16 @@ def judge(plan: dict, tables: dict) -> dict:
                 entry["verdict"] = UNSUPPORTED
             elif v is None:
                 entry["verdict"] = INCONCLUSIVE
-                entry["reason"] = "no joint count (marking alone is not a verdict)" if row is not None else "arm not in the table"
+                entry["reason"] = "arm not in the table" if row is None else \
+                    ("no token scored on one side of the pair" if cap["kind"] == "margin" else "no joint count or no scored token (marking alone is not a verdict)")
             elif cap["kind"] == "joint":
                 absent = ev["absent_level"]
                 if spec.get("retains") == name:
-                    entry["verdict"] = "RETAINED" if v >= cap["acquired_min"] else "FORGOTTEN" if abs(v - absent) <= cap["spread"] else "PARTIAL"
+                    entry["verdict"] = "RETAINED" if v >= cap["acquired_min"] else "FORGOTTEN" if v <= absent + cap["spread"] else "PARTIAL"
                 elif name in spec.get("has", ()):
-                    entry["verdict"] = "ACQUIRED" if v >= cap["acquired_min"] else "NOT_ACQUIRED" if abs(v - absent) <= cap["spread"] else "PARTIAL"
+                    entry["verdict"] = "ACQUIRED" if v >= cap["acquired_min"] else "NOT_ACQUIRED" if v <= absent + cap["spread"] else "PARTIAL"
                 else:
-                    entry["verdict"] = "ABSENT" if v < cap["acquired_min"] and abs(v - absent) <= cap["spread"] else "PRESENT_WITHOUT_ITS_ROWS"
+                    entry["verdict"] = "ABSENT" if v <= absent + cap["spread"] else "PRESENT_WITHOUT_ITS_ROWS"
             else:
                 if name in spec.get("has", ()) or spec.get("retains") == name:
                     entry["verdict"] = ("RETAINED" if spec.get("retains") == name else "ACQUIRED") if v >= cap["acquired_min"] else \
diff --git a/standalone/guards.sh b/standalone/guards.sh
index e8fee50..133782d 100644
--- a/standalone/guards.sh
+++ b/standalone/guards.sh
@@ -12,12 +12,17 @@ upb_guard_budget() {
   "$UPB_PY" "$UPB_REPO/standalone/budget.py" "$UPB_STAGE_ESTIMATE_H" "$d/budget_guard.$(date -u +%Y%m%dT%H%M%SZ).json" > "$d/budget_guard.last.log" 2>&1 \
     || { echo "refused by the budget guard (see $d/budget_guard.last.log)" >&2; tail -5 "$d/budget_guard.last.log" >&2; return 4; }
 }
+# The step count of a bounded smoke is FIXED here (10): it is not read from the environment, so a caller cannot
+# raise it to skip the gate (independent review, 2026-12-13).
+UPB_SMOKE_CAP=10
 upb_guard_gate() {
-  local d="$1" steps="$2"; mkdir -p "$d"
-  if (( steps <= ${UPB_SMOKE_MAX_STEPS:-10} )); then echo "bounded smoke of $steps steps: no ledger gate required" > "$d/gate.txt"; return 0; fi
-  "$UPB_PY" - "${UPB_GATE_RESULT:-}" "${UPB_LEDGER:-}" "$d/gate.txt" "$UPB_REPO" <<'PY' || { echo "refused: a training of more than ${UPB_SMOKE_MAX_STEPS:-10} steps needs a passing ledger gate (UPB_GATE_RESULT, UPB_LEDGER)" >&2; return 4; }
-import calendar, hashlib, json, os, sys, time
-res, ledger, out, repo = sys.argv[1:5]
+  local d="$1" steps="$2" want="${3:-${UPB_GATE_STAGE:-}}"; mkdir -p "$d"
+  if ! [[ "$steps" =~ ^[1-9][0-9]*$ ]]; then echo "refused: the step count '$steps' is not a plain positive integer" >&2; return 4; fi
+  if (( 10#$steps <= UPB_SMOKE_CAP )); then echo "bounded smoke of $steps steps: no ledger gate required" > "$d/gate.txt"; return 0; fi
+  if [[ -z "$want" ]]; then echo "refused: a gated training must name its stage (UPB_GATE_STAGE): a gate of another stage is not accepted" >&2; return 4; fi
+  "$UPB_PY" - "${UPB_GATE_RESULT:-}" "${UPB_LEDGER:-}" "$d/gate.txt" "$UPB_REPO" "$want" <<'PY' || { echo "refused: a training of more than $UPB_SMOKE_CAP steps needs a passing ledger gate of its stage (UPB_GATE_RESULT, UPB_LEDGER, UPB_GATE_STAGE)" >&2; return 4; }
+import calendar, glob, hashlib, json, os, sys, time
+res, ledger, out, repo, want = sys.argv[1:6]
 try:
     r = json.load(open(res)); sha = hashlib.sha256(open(ledger, "rb").read()).hexdigest()
     age = time.time() - calendar.timegm(time.strptime(r["generated_at"], "%Y-%m-%dT%H:%M:%SZ"))
@@ -31,6 +36,8 @@ try:
     L = json.load(open(ledger)); stage = r.get("stage")
     if stage not in (L.get("stages") or []):
         raise ValueError(f"stage {stage} is not in the ledger")
+    if stage != want:
+        raise ValueError(f"the gate result is for stage {stage}, this training asks for stage {want}")
     rev = (L.get("stage_revision") or {}).get(stage)
     listed = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(ledger))), (L["revisions"][rev] if rev else L["final_revision"])["sources_file"])
     names, bad = 0, []
@@ -40,8 +47,10 @@ try:
             names += 1; f = os.path.join(repo, name)
             if not os.path.exists(f) or hashlib.sha256(open(f, "rb").read()).hexdigest() != h:
                 bad.append(name)
-    if not names or bad:
-        raise ValueError(f"the checkout's trainer is not revision {rev or 'final'} of stage {stage}: {bad or 'no trainer file listed'}")
+    listed_names = {line.split(None, 1)[1].strip().lstrip("*") for line in open(listed) if line.split(None, 1)[1].strip().lstrip("*").startswith("upbn/")}
+    extra = sorted({"upbn/" + os.path.basename(f) for f in glob.glob(os.path.join(repo, "upbn", "*.py"))} - listed_names)
+    if not names or bad or extra:      # a trainer file that the pinned list does not know is not that revision either
+        raise ValueError(f"the checkout's trainer is not revision {rev or 'final'} of stage {stage}: {bad or extra or 'no trainer file listed'}")
 except Exception as exc:
     print(f"gate result refused: {type(exc).__name__}: {exc}", file=sys.stderr); sys.exit(4)
 open(out, "w").write(f"ledger gate {res}: stage {stage}, trainer revision {rev or 'final'} ({names} files equal to {listed}), ledger {sha}, generated {r['generated_at']}\n")
@@ -70,3 +79,18 @@ if bad:
 open(out, "w").write(f"donor manifest {man} sha256 {sha}: {r['source']} | {r['licence']} | {r['licence_status']}\n")
 PY
 }
+
+# Options the launcher sets itself must not come again from the caller: the trainer takes the LAST occurrence (and
+# accepts unambiguous abbreviations), so a trailing --donor-manifest, --out or --step 1000 would pass every guard and
+# then train something else (independent review, 2026-12-13). usage: upb_guard_args "$@"   (the trainer options)
+upb_guard_args() {
+  local a name f; local forbidden=(--parent --model-dir --pocket-root --donor-manifest --donor-dev-manifest --donor-language --replay-manifest --replay-dev-manifest --out)
+  for a in "$@"; do
+    [[ "$a" == --* ]] || continue
+    name=${a%%=*}
+    for f in "${forbidden[@]}"; do
+      if [[ "$f" == "$name"* ]]; then echo "refused: the option $name is set by the launcher (or abbreviates $f)" >&2; return 4; fi
+    done
+    if [[ "--steps" == "$name"* && "$name" != --steps ]]; then echo "refused: $name abbreviates --steps (write it in full: the gate reads it)" >&2; return 4; fi
+  done
+}
diff --git a/standalone/run_train.sh b/standalone/run_train.sh
index 68000ed..2c8a40d 100755
--- a/standalone/run_train.sh
+++ b/standalone/run_train.sh
@@ -9,9 +9,10 @@ RUN=${1:?}; PARENT=${2:?}; shift 2
 . "$UPB_REPO/standalone/guards.sh"
 test -s "$PARENT"; upb_need_free 25
 # number of steps and checkpoint schedule of this call (the trainer's defaults: 1,000 steps, saves at 250, 500, 1000)
+upb_guard_args "$@" || exit 4                             # nothing the launcher sets may be overridden by the caller
 STEPS=1000; HAS_SAVE=0; args=("$@")
 for ((i = 0; i < ${#args[@]}; i++)); do
-  case "${args[i]}" in --steps) STEPS=${args[i+1]} ;; --steps=*) STEPS=${args[i]#--steps=} ;; --save-every|--save-every=*) HAS_SAVE=1 ;; esac
+  case "${args[i]}" in --steps) STEPS=${args[i+1]:-} ;; --steps=*) STEPS=${args[i]#--steps=} ;; --save-every|--save-every=*) HAS_SAVE=1 ;; esac
 done
 upb_guard_gate "$RUN/guards" "$STEPS" || exit 4          # more than a bounded smoke needs a passing ledger gate
 upb_guard_budget "$RUN/guards" || exit 4                 # every GPU stage goes through the budget guard
@@ -26,8 +27,8 @@ REPLAY=$UPB_STAGE/data/r9pool7s/train.jsonl
 # donor data: the Kabyle set of the campaign by default; another donor set (supervised track) through
 # UPB_DONOR_MANIFEST / UPB_DONOR_DEV_MANIFEST / UPB_DONOR_LANGUAGE, and then ONLY with its receipt (UPB_DONOR_RECEIPT)
 DONOR=${UPB_DONOR_MANIFEST:-$UPB_STAGE/run/kab1b/kab_train.jsonl}; DONOR_DEV=${UPB_DONOR_DEV_MANIFEST:-$UPB_STAGE/run/kab1b/kab_eval.jsonl}; DONOR_LANG=${UPB_DONOR_LANGUAGE:-kab}
-if [[ -n "${UPB_DONOR_MANIFEST:-}" ]]; then
-  [[ -n "${UPB_DONOR_DEV_MANIFEST:-}" && -n "${UPB_DONOR_LANGUAGE:-}" ]] || { echo "refused: UPB_DONOR_MANIFEST needs UPB_DONOR_DEV_MANIFEST and UPB_DONOR_LANGUAGE" >&2; exit 4; }
+if [[ -n "${UPB_DONOR_MANIFEST:-}${UPB_DONOR_DEV_MANIFEST:-}${UPB_DONOR_LANGUAGE:-}${UPB_DONOR_RECEIPT:-}" ]]; then      # all of them or none
+  [[ -n "${UPB_DONOR_MANIFEST:-}" && -n "${UPB_DONOR_DEV_MANIFEST:-}" && -n "${UPB_DONOR_LANGUAGE:-}" ]] || { echo "refused: UPB_DONOR_MANIFEST, UPB_DONOR_DEV_MANIFEST and UPB_DONOR_LANGUAGE go together (with UPB_DONOR_RECEIPT)" >&2; exit 4; }
   upb_guard_donor "$DONOR" "${UPB_DONOR_RECEIPT:-}" "$RUN/guards" || exit 4
 fi
 test -s "$DONOR"; test -s "$DONOR_DEV"
@@ -36,7 +37,8 @@ mkdir -p "$RUN"
 H="$RUN/source_hashes.sha256"; [[ -e "$H" ]] && H="$RUN/source_hashes.resume_$(date -u +%Y%m%dT%H%M%SZ).sha256"
 sha256sum "$UPB_REPO"/upbn/*.py "$UPB_CPE_ROOT"/neon_cpe/*.py "$UPB_CPE_ROOT"/bin/train_cpe_distill.py "$PARENT" "$DONOR" \
   "$DONOR_DEV" "$REPLAY" "$UPB_STAGE/data/mls23clean/dev.jsonl" "$UPB_FOUNDATION/model.safetensors" > "$H"
-{ echo "commit $(upb_commit)"; echo "clean $(upb_clean && echo yes || echo NO)"; echo "python $UPB_PY"; } > "$RUN/standalone_provenance.txt"
+PV="$RUN/standalone_provenance.txt"; [[ -e "$PV" ]] && PV="$RUN/standalone_provenance.resume_$(date -u +%Y%m%dT%H%M%SZ).txt"      # a resume never rewrites the first record
+{ echo "commit $(upb_commit)"; echo "clean $(upb_clean && echo yes || echo NO)"; echo "python $UPB_PY"; } > "$PV"
 [[ -e "$RUN/DONOR_RECEIPT.json" ]] || cp "${UPB_DONOR_RECEIPT:-$UPB_REPO/experiments/r9/v3/DONOR_RECEIPT.json}" "$RUN/DONOR_RECEIPT.json"
 exec "$UPB_PY" "$UPB_REPO/upbn/acquire3.py" --parent "$PARENT" --model-dir "$UPB_FOUNDATION" --pocket-root "$UPB_POCKET_ROOT" \
   --donor-manifest "$DONOR" --donor-dev-manifest "$DONOR_DEV" --donor-language "$DONOR_LANG" \
diff --git a/tests/test_nc1_verdicts.py b/tests/test_nc1_verdicts.py
index cf986f9..a7546ad 100644
--- a/tests/test_nc1_verdicts.py
+++ b/tests/test_nc1_verdicts.py
@@ -90,3 +90,44 @@ def test_stored_tables_of_cycle_nc1_reproduce_the_readout():
     a = {arm: (v["A"]["verdict"], v["A"]["value"]) for arm, v in out["arms"].items() if v["A"]["value"] is not None}
     assert a["A"] == ("ACQUIRED", 110) and a["B"] == ("ABSENT", 5) and a["AB"] == ("PARTIAL", 89)
     assert a["CA"] == ("RETAINED", 130) and a["AR"] == ("RETAINED", 107) and a["BA"] == ("ACQUIRED", 116)
+
+
+# --- regression cases from the independent code review of 2026-12-13 ------------------------------------------------
+def test_case_a_count_below_the_never_trained_arm_is_absent_not_partial():
+    """The rule was two-sided: with the never-trained arm at 25, an arm at 0 was 'PARTIAL' or 'present without its rows'."""
+    t = tables()
+    t["zx"]["systems"]["B"]["zˤ|z"].update({"marked": 30, "marked_and_identity": 25})      # the absent level is 25
+    t["zx"]["systems"]["AB"]["zˤ|z"].update({"marked": 2, "marked_and_identity": 0})
+    t["zx"]["systems"]["X"] = {"zˤ|z": row(marked=1, ident=100, both=0)}
+    p = plan(); p["arms"]["X"] = {"has": []}
+    out = V.judge(p, t)
+    assert out["arms"]["AB"]["A"]["verdict"] == "FORGOTTEN" and out["arms"]["X"]["A"]["verdict"] == "ABSENT"
+
+
+def test_case_a_joint_measure_whose_control_arm_reads_present_is_unsupported():
+    t = tables()
+    t["zx"]["systems"]["B"]["zˤ|z"].update({"marked": 120, "marked_and_identity": 95})     # the never-trained arm reads 95 of a 100 threshold
+    out = V.judge(plan(), t)
+    assert out["evaluators"]["A"]["status"] == V.UNSUPPORTED
+    assert {v["A"]["verdict"] for v in out["arms"].values()} == {V.UNSUPPORTED}
+
+
+def test_nothing_read_is_no_measurement_and_unknown_kinds_are_refused():
+    t = tables()
+    t["zx"]["systems"]["AB"]["zˤ|z"] = row(n=0, marked=0, ident=0, both=0)                 # scoring failed: zero tokens
+    out = V.judge(plan(), t)
+    assert out["arms"]["AB"]["A"]["verdict"] == V.INCONCLUSIVE and out["arms"]["AB"]["A"]["value"] is None
+    t["zx"]["systems"]["B"]["zˤ|z"] = row(n=0)                                              # ... and for the control arm
+    assert V.judge(plan(), t)["evaluators"]["A"]["status"] == V.UNSUPPORTED
+    p = plan(); p["capabilities"]["A"]["kind"] = "Joint"
+    with pytest.raises(ValueError):
+        V.judge(p, tables())
+
+
+def test_more_impossible_counts_are_refused_and_a_margin_without_counts_is_none():
+    for change in ({"twin_marked": 30}, {"marked": -1}, {"target_scored": 151}, {"marked": 100, "decoded_identity": 50, "marked_and_identity": 60}):
+        t = tables(); t["zx"]["systems"]["A"]["zˤ|z"].update(change)
+        with pytest.raises(ValueError):
+            V.judge(plan(), t)
+    r = row(n=72, marked=36, twin=31); r["twin_marked"] = None
+    assert V.margin(r) is None
diff --git a/tests/test_standalone_guards.py b/tests/test_standalone_guards.py
index 16796d8..cfe85b2 100644
--- a/tests/test_standalone_guards.py
+++ b/tests/test_standalone_guards.py
@@ -49,10 +49,11 @@ def world(tmp_path, trainer=b"print('trainer r6')\n", listed=None, stage="R6P",
     return repo, ledger, gate
 
 
-def run_gate(tmp_path, steps, repo=None, ledger=None, gate=None):
-    env = {**os.environ, "UPB_PY": sys.executable, "UPB_REPO": str(repo or tmp_path), "UPB_GATE_RESULT": str(gate or ""), "UPB_LEDGER": str(ledger or "")}
-    d = tmp_path / f"guards_{steps}_{time.time_ns()}"
-    r = subprocess.run(["bash", "-c", f'. "{ROOT}/standalone/guards.sh"; upb_guard_gate "{d}" {steps}'], env=env, capture_output=True, text=True)
+def run_gate(tmp_path, steps, repo=None, ledger=None, gate=None, want="R6P", extra_env=None):
+    env = {**os.environ, "UPB_PY": sys.executable, "UPB_REPO": str(repo or tmp_path), "UPB_GATE_RESULT": str(gate or ""), "UPB_LEDGER": str(ledger or ""),
+           "UPB_GATE_STAGE": want, **(extra_env or {})}
+    d = tmp_path / f"guards_{time.time_ns()}"
+    r = subprocess.run(["bash", "-c", f'. "{ROOT}/standalone/guards.sh"; upb_guard_gate "{d}" "{steps}"'], env=env, capture_output=True, text=True)
     return r.returncode, r.stderr, (d / "gate.txt").read_text() if (d / "gate.txt").exists() else ""
 
 
@@ -71,7 +72,7 @@ def test_a_valid_gate_of_the_checkouts_revision_is_accepted(tmp_path):
 
 
 @pytest.mark.parametrize("kw,why", [
-    ({"stage": "NC1"}, "is not revision r5"),                       # a gate of a stage bound to ANOTHER trainer revision (D12-11)
+    ({"stage": "NC1"}, "asks for stage R6P"),                       # a gate of ANOTHER stage, whatever its revision
     ({"listed": b"other bytes"}, "is not revision r6"),             # the checkout's trainer differs from the pinned list
     ({"age_s": 90000}, "gate result refused"),                      # older than 24 hours
     ({"age_s": -3600}, "gate result refused"),                      # dated in the future
@@ -117,3 +118,42 @@ def test_case_new_speech_without_a_licence_receipt_is_refused(tmp_path):
     man.write_text('{"filename": "fr__y"}\n')                                 # the manifest changed after the receipt was written
     rec.write_text(json.dumps(good))
     assert run_donor(tmp_path, man, rec)[0] != 0
+
+
+# --- regression cases from the independent code review of 2026-12-13 ------------------------------------------------
+def test_case_a_gate_of_another_stage_is_refused_even_with_the_same_trainer(tmp_path):
+    repo, ledger, gate = world(tmp_path)                       # a valid R6P gate
+    rc, err, _ = run_gate(tmp_path, 1000, repo, ledger, gate, want="NC1")
+    assert rc != 0 and "asks for stage NC1" in err
+    rc, err, _ = run_gate(tmp_path, 1000, repo, ledger, gate, want="")
+    assert rc != 0 and "must name its stage" in err
+
+
+def test_case_step_counts_that_bash_and_the_trainer_read_differently_are_refused(tmp_path):
+    """012 is ten in shell arithmetic and twelve for the trainer; an empty or non-numeric value was zero."""
+    for bad in ("012", "008", "", "foo", "1e3", "-5", "0"):
+        rc, err, txt = run_gate(tmp_path, bad)
+        assert rc != 0 and "not a plain positive integer" in err and not txt, bad
+    rc, _, txt = run_gate(tmp_path, 1000, extra_env={"UPB_SMOKE_MAX_STEPS": "100000"})      # the cap is not the caller's to raise
+    assert rc != 0 and not txt
+    assert run_gate(tmp_path, 10)[0] == 0 and run_gate(tmp_path, 11)[0] != 0
+
+
+def test_case_a_trainer_file_unknown_to_the_pinned_list_is_refused(tmp_path):
+    repo, ledger, gate = world(tmp_path)
+    (repo / "upbn" / "extra_objective.py").write_text("x = 1\n")
+    rc, err, _ = run_gate(tmp_path, 1000, repo, ledger, gate)
+    assert rc != 0 and "extra_objective.py" in err
+
+
+def run_args(*args):
+    r = subprocess.run(["bash", "-c", f'. "{ROOT}/standalone/guards.sh"; upb_guard_args "$@"', "x", *args], capture_output=True, text=True)
+    return r.returncode, r.stderr
+
+
+def test_case_options_the_launcher_sets_cannot_be_overridden_or_abbreviated():
+    assert run_args("--scope", "joint", "--steps", "1000", "--parent-weights", "ema", "--stop-at", "3", "--seed", "1")[0] == 0
+    for bad in (["--donor-manifest", "/x.jsonl"], ["--donor-manifest=/x.jsonl"], ["--out", "/elsewhere"], ["--o=/elsewhere"], ["--replay-manifest", "/r"],
+                ["--parent", "/p.pt"], ["--paren", "/p.pt"], ["--donor-lang", "de"], ["--step", "1000"], ["--ste=1000"], ["--model-dir", "/m"]):
+        rc, err = run_args("--scope", "joint", *bad)
+        assert rc != 0 and "refused" in err, bad

=== CURRENT FULL TEXT: standalone/run_train.sh ===
     1	#!/usr/bin/env bash
     2	# Acquisition training (acquisition trainer upbn/acquire3.py as it is in THIS checkout: revision 6 since 2026-12-12,
     3	# which reproduces revision 5 bit for bit when its added options are off) with the configured paths.
     4	# The same data, receipt and options contract as the campaign's run_acq3_train.sh; code and commit are recorded.
     5	# usage: run_train.sh RUN_DIR PARENT_CHECKPOINT [acquire3 options...]     (RUN_DIR must not hold a finished run)
     6	set -euo pipefail
     7	. "$(dirname "$0")/env.sh"
     8	RUN=${1:?}; PARENT=${2:?}; shift 2
     9	. "$UPB_REPO/standalone/guards.sh"
    10	test -s "$PARENT"; upb_need_free 25
    11	# number of steps and checkpoint schedule of this call (the trainer's defaults: 1,000 steps, saves at 250, 500, 1000)
    12	upb_guard_args "$@" || exit 4                             # nothing the launcher sets may be overridden by the caller
    13	STEPS=1000; HAS_SAVE=0; args=("$@")
    14	for ((i = 0; i < ${#args[@]}; i++)); do
    15	  case "${args[i]}" in --steps) STEPS=${args[i+1]:-} ;; --steps=*) STEPS=${args[i]#--steps=} ;; --save-every|--save-every=*) HAS_SAVE=1 ;; esac
    16	done
    17	upb_guard_gate "$RUN/guards" "$STEPS" || exit 4          # more than a bounded smoke needs a passing ledger gate
    18	upb_guard_budget "$RUN/guards" || exit 4                 # every GPU stage goes through the budget guard
    19	# bounded retention by default: ONE full checkpoint, the final one, and none at step 0, unless the caller asks for
    20	# a schedule (a long run that needs recovery points); after its evaluations the arm is reduced to a snapshot with
    21	# standalone/retain.py
    22	(( HAS_SAVE )) || set -- "$@" --save-every "$STEPS" --no-initial-save
    23	RESUME=0; for x in "$@"; do [[ "$x" == --resume || "$x" == --resume=* ]] && RESUME=1; done
    24	# without --resume a directory that already holds a result is never written again (a stopped run also writes one)
    25	if (( ! RESUME )) && [[ -e "$RUN/train/results.json" ]]; then echo "$RUN/train holds a finished or stopped run (use --resume to continue it)" >&2; exit 6; fi
    26	REPLAY=$UPB_STAGE/data/r9pool7s/train.jsonl
    27	# donor data: the Kabyle set of the campaign by default; another donor set (supervised track) through
    28	# UPB_DONOR_MANIFEST / UPB_DONOR_DEV_MANIFEST / UPB_DONOR_LANGUAGE, and then ONLY with its receipt (UPB_DONOR_RECEIPT)
    29	DONOR=${UPB_DONOR_MANIFEST:-$UPB_STAGE/run/kab1b/kab_train.jsonl}; DONOR_DEV=${UPB_DONOR_DEV_MANIFEST:-$UPB_STAGE/run/kab1b/kab_eval.jsonl}; DONOR_LANG=${UPB_DONOR_LANGUAGE:-kab}
    30	if [[ -n "${UPB_DONOR_MANIFEST:-}${UPB_DONOR_DEV_MANIFEST:-}${UPB_DONOR_LANGUAGE:-}${UPB_DONOR_RECEIPT:-}" ]]; then      # all of them or none
    31	  [[ -n "${UPB_DONOR_MANIFEST:-}" && -n "${UPB_DONOR_DEV_MANIFEST:-}" && -n "${UPB_DONOR_LANGUAGE:-}" ]] || { echo "refused: UPB_DONOR_MANIFEST, UPB_DONOR_DEV_MANIFEST and UPB_DONOR_LANGUAGE go together (with UPB_DONOR_RECEIPT)" >&2; exit 4; }
    32	  upb_guard_donor "$DONOR" "${UPB_DONOR_RECEIPT:-}" "$RUN/guards" || exit 4
    33	fi
    34	test -s "$DONOR"; test -s "$DONOR_DEV"
    35	"$UPB_PY" -c "import json,sys; sys.exit(0 if json.load(open(sys.argv[1]))['status']=='ADMITTED' else 1)" "$UPB_STAGE/data/r9pool7s/POOL_ADMISSION.json"
    36	mkdir -p "$RUN"
    37	H="$RUN/source_hashes.sha256"; [[ -e "$H" ]] && H="$RUN/source_hashes.resume_$(date -u +%Y%m%dT%H%M%SZ).sha256"
    38	sha256sum "$UPB_REPO"/upbn/*.py "$UPB_CPE_ROOT"/neon_cpe/*.py "$UPB_CPE_ROOT"/bin/train_cpe_distill.py "$PARENT" "$DONOR" \
    39	  "$DONOR_DEV" "$REPLAY" "$UPB_STAGE/data/mls23clean/dev.jsonl" "$UPB_FOUNDATION/model.safetensors" > "$H"
    40	PV="$RUN/standalone_provenance.txt"; [[ -e "$PV" ]] && PV="$RUN/standalone_provenance.resume_$(date -u +%Y%m%dT%H%M%SZ).txt"      # a resume never rewrites the first record
    41	{ echo "commit $(upb_commit)"; echo "clean $(upb_clean && echo yes || echo NO)"; echo "python $UPB_PY"; } > "$PV"
    42	[[ -e "$RUN/DONOR_RECEIPT.json" ]] || cp "${UPB_DONOR_RECEIPT:-$UPB_REPO/experiments/r9/v3/DONOR_RECEIPT.json}" "$RUN/DONOR_RECEIPT.json"
    43	exec "$UPB_PY" "$UPB_REPO/upbn/acquire3.py" --parent "$PARENT" --model-dir "$UPB_FOUNDATION" --pocket-root "$UPB_POCKET_ROOT" \
    44	  --donor-manifest "$DONOR" --donor-dev-manifest "$DONOR_DEV" --donor-language "$DONOR_LANG" \
    45	  --replay-manifest "$REPLAY" --replay-dev-manifest "$UPB_STAGE/data/mls23clean/dev.jsonl" --out "$RUN/train" "$@"

=== CURRENT FULL TEXT: standalone/guards.sh ===
     1	# Sourced by every standalone GPU launcher AFTER env.sh. A launcher cannot run without them:
     2	#   upb_guard_budget RECORD_DIR   needs UPB_STAGE_ESTIMATE_H (GPU-hours of the stage about to start); runs
     3	#                                 standalone/budget.py; a refusal stops the launcher (exit 4)
     4	#   upb_guard_gate RECORD_DIR STEPS   a training of more than UPB_SMOKE_MAX_STEPS (10) steps needs UPB_GATE_RESULT:
     5	#                                 the output of `audit_ledger.py gate` for its stage — status COMPLETE, made from the
     6	#                                 ledger file configured as UPB_LEDGER (same sha256), with evidence checked, at most
     7	#                                 24 hours old, and for a stage whose trainer revision (pinned source list) equals
     8	#                                 this checkout's upbn files. A bounded smoke needs no gate and is recorded as such.
     9	upb_guard_budget() {
    10	  local d="$1"; mkdir -p "$d"
    11	  if [[ -z "${UPB_STAGE_ESTIMATE_H:-}" ]]; then echo "refused: UPB_STAGE_ESTIMATE_H is not set (GPU-hours of this stage, for the budget guard)" >&2; return 4; fi
    12	  "$UPB_PY" "$UPB_REPO/standalone/budget.py" "$UPB_STAGE_ESTIMATE_H" "$d/budget_guard.$(date -u +%Y%m%dT%H%M%SZ).json" > "$d/budget_guard.last.log" 2>&1 \
    13	    || { echo "refused by the budget guard (see $d/budget_guard.last.log)" >&2; tail -5 "$d/budget_guard.last.log" >&2; return 4; }
    14	}
    15	# The step count of a bounded smoke is FIXED here (10): it is not read from the environment, so a caller cannot
    16	# raise it to skip the gate (independent review, 2026-12-13).
    17	UPB_SMOKE_CAP=10
    18	upb_guard_gate() {
    19	  local d="$1" steps="$2" want="${3:-${UPB_GATE_STAGE:-}}"; mkdir -p "$d"
    20	  if ! [[ "$steps" =~ ^[1-9][0-9]*$ ]]; then echo "refused: the step count '$steps' is not a plain positive integer" >&2; return 4; fi
    21	  if (( 10#$steps <= UPB_SMOKE_CAP )); then echo "bounded smoke of $steps steps: no ledger gate required" > "$d/gate.txt"; return 0; fi
    22	  if [[ -z "$want" ]]; then echo "refused: a gated training must name its stage (UPB_GATE_STAGE): a gate of another stage is not accepted" >&2; return 4; fi
    23	  "$UPB_PY" - "${UPB_GATE_RESULT:-}" "${UPB_LEDGER:-}" "$d/gate.txt" "$UPB_REPO" "$want" <<'PY' || { echo "refused: a training of more than $UPB_SMOKE_CAP steps needs a passing ledger gate of its stage (UPB_GATE_RESULT, UPB_LEDGER, UPB_GATE_STAGE)" >&2; return 4; }
    24	import calendar, glob, hashlib, json, os, sys, time
    25	res, ledger, out, repo, want = sys.argv[1:6]
    26	try:
    27	    r = json.load(open(res)); sha = hashlib.sha256(open(ledger, "rb").read()).hexdigest()
    28	    age = time.time() - calendar.timegm(time.strptime(r["generated_at"], "%Y-%m-%dT%H:%M:%SZ"))
    29	    ok = r.get("status") == "COMPLETE" and r.get("evidence_checked") is True and r.get("ledger_sha256") == sha and 0 <= age <= 86400
    30	except Exception as exc:
    31	    print(f"gate result not usable: {type(exc).__name__}: {exc}", file=sys.stderr); sys.exit(4)
    32	if not ok:
    33	    print(f"gate result refused: status {r.get('status')}, evidence_checked {r.get('evidence_checked')}, ledger match {r.get('ledger_sha256') == sha}, age {age:.0f} s", file=sys.stderr); sys.exit(4)
    34	# the gate speaks for ONE trainer revision (the stage's, else the ledger's final one): the trainer about to run must be it
    35	try:
    36	    L = json.load(open(ledger)); stage = r.get("stage")
    37	    if stage not in (L.get("stages") or []):
    38	        raise ValueError(f"stage {stage} is not in the ledger")
    39	    if stage != want:
    40	        raise ValueError(f"the gate result is for stage {stage}, this training asks for stage {want}")
    41	    rev = (L.get("stage_revision") or {}).get(stage)
    42	    listed = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(ledger))), (L["revisions"][rev] if rev else L["final_revision"])["sources_file"])
    43	    names, bad = 0, []
    44	    for line in open(listed):
    45	        h, name = line.split(None, 1); name = name.strip().lstrip("*")
    46	        if name.startswith("upbn/"):
    47	            names += 1; f = os.path.join(repo, name)
    48	            if not os.path.exists(f) or hashlib.sha256(open(f, "rb").read()).hexdigest() != h:
    49	                bad.append(name)
    50	    listed_names = {line.split(None, 1)[1].strip().lstrip("*") for line in open(listed) if line.split(None, 1)[1].strip().lstrip("*").startswith("upbn/")}
    51	    extra = sorted({"upbn/" + os.path.basename(f) for f in glob.glob(os.path.join(repo, "upbn", "*.py"))} - listed_names)
    52	    if not names or bad or extra:      # a trainer file that the pinned list does not know is not that revision either
    53	        raise ValueError(f"the checkout's trainer is not revision {rev or 'final'} of stage {stage}: {bad or extra or 'no trainer file listed'}")
    54	except Exception as exc:
    55	    print(f"gate result refused: {type(exc).__name__}: {exc}", file=sys.stderr); sys.exit(4)
    56	open(out, "w").write(f"ledger gate {res}: stage {stage}, trainer revision {rev or 'final'} ({names} files equal to {listed}), ledger {sha}, generated {r['generated_at']}\n")
    57	PY
    58	}
    59	
    60	# A donor set other than the default one needs its RECEIPT: a JSON file that names the manifest by sha256 and states
    61	# its source and licence (supervised track: no speech enters a shared checkpoint without a licence record).
    62	# usage: upb_guard_donor MANIFEST RECEIPT.json OUT_DIR
    63	upb_guard_donor() {
    64	  local man="$1" rec="$2" d="$3"; mkdir -p "$d"
    65	  "${UPB_PY:-python3}" - "$man" "$rec" "$d/donor_receipt.txt" <<'PY' || { echo "refused: the donor manifest has no valid receipt (UPB_DONOR_RECEIPT: manifest_sha256, source, licence)" >&2; return 4; }
    66	import hashlib, json, sys
    67	man, rec, out = sys.argv[1:4]
    68	try:
    69	    r = json.load(open(rec, encoding="utf-8")); sha = hashlib.sha256(open(man, "rb").read()).hexdigest()
    70	except Exception as exc:
    71	    print(f"donor receipt not usable: {type(exc).__name__}: {exc}", file=sys.stderr); sys.exit(4)
    72	bad = [k for k in ("source", "licence") if not str(r.get(k) or "").strip()]
    73	if r.get("manifest_sha256") != sha:
    74	    bad.append("manifest_sha256 (the receipt is for another file)")
    75	if str(r.get("licence_status", "")).upper() not in ("VERIFIED", "RECORDED"):
    76	    bad.append("licence_status (VERIFIED or RECORDED)")
    77	if bad:
    78	    print(f"donor receipt refused: {bad}", file=sys.stderr); sys.exit(4)
    79	open(out, "w").write(f"donor manifest {man} sha256 {sha}: {r['source']} | {r['licence']} | {r['licence_status']}\n")
    80	PY
    81	}
    82	
    83	# Options the launcher sets itself must not come again from the caller: the trainer takes the LAST occurrence (and
    84	# accepts unambiguous abbreviations), so a trailing --donor-manifest, --out or --step 1000 would pass every guard and
    85	# then train something else (independent review, 2026-12-13). usage: upb_guard_args "$@"   (the trainer options)
    86	upb_guard_args() {
    87	  local a name f; local forbidden=(--parent --model-dir --pocket-root --donor-manifest --donor-dev-manifest --donor-language --replay-manifest --replay-dev-manifest --out)
    88	  for a in "$@"; do
    89	    [[ "$a" == --* ]] || continue
    90	    name=${a%%=*}
    91	    for f in "${forbidden[@]}"; do
    92	      if [[ "$f" == "$name"* ]]; then echo "refused: the option $name is set by the launcher (or abbreviates $f)" >&2; return 4; fi
    93	    done
    94	    if [[ "--steps" == "$name"* && "$name" != --steps ]]; then echo "refused: $name abbreviates --steps (write it in full: the gate reads it)" >&2; return 4; fi
    95	  done
    96	}

=== DIFF 2: selector and identity rule and their tests (repository STIT) ===
diff --git a/src/stit/identity.py b/src/stit/identity.py
index e762d0a..d66e0b1 100644
--- a/src/stit/identity.py
+++ b/src/stit/identity.py
@@ -31,7 +31,7 @@ from __future__ import annotations
 import hashlib
 import math
 
-NAME, VERSION, SCHEMA = "identity", "1", "stit.identity/0"
+NAME, VERSION, SCHEMA = "identity", "2", "stit.identity/0"  # version 2: independent review of 2026-12-13
 MIN_PER_HALF, AUC_GATE, BACC_GATE, MAX_CONTROL_FA = 20, 0.90, 0.85, 0.05
 VALIDATED, REJECTED, NOT_TESTED, INCONCLUSIVE = "validated", "rejected", "not_tested", "INCONCLUSIVE"
 ONE_VS_REST, PAIR = "one_vs_rest", "pair"
@@ -44,7 +44,7 @@ def account(tokens: list) -> dict:
     for t in tokens:
         c = out.setdefault(str(t["target"]), {"n": 0, "correct": 0, "substituted": 0, "deleted": 0, "decoded": {}})
         c["n"] += 1
-        if t.get("op") == "del" or t.get("decoded") is None:
+        if t.get("op") == "del" or t.get("decoded") is None:  # the same tokens have no evidence (`deleted`)
             c["deleted"] += 1
             continue
         d = str(t["decoded"])
@@ -53,24 +53,46 @@ def account(tokens: list) -> dict:
     return out
 
 
+def _symbols(x, what: str) -> set:
+    """A collection of symbols; a bare string is refused (it would be split into its characters)."""
+    if isinstance(x, str):
+        raise TypeError(f"{what} must be a collection of symbols, not the string {x!r}")
+    return set(x)
+
+
+def deleted(token: dict) -> bool:
+    """The expected segment has no realisation: an alignment deletion, or a row that says nothing was decoded."""
+    return token.get("op") == "del" or ("decoded" in token and token["decoded"] is None)
+
+
 def evidence(token: dict, positive, mode: str = ONE_VS_REST, negative=()):
     """Log-odds that the token's window holds one of the `positive` symbols; None = no evidence (pure).
 
-    None when the segment was deleted, when the row has no posteriors, or when every positive symbol is below the
-    extraction floor: such a token must never be judged positive (it used to tie with the floor and pass any
-    threshold below zero)."""
+    None when the segment was deleted (by the alignment, or with nothing decoded: the same tokens `account` counts
+    as deleted), when the row has no posteriors, when a posterior is not a finite number, or when every positive
+    symbol is below the extraction floor: such a token must never be judged positive (it used to tie with the floor
+    and pass any threshold below zero)."""
+    pos = _symbols(positive, "positive")
     post = token.get("posterior")
-    if token.get("op") == "del" or not isinstance(post, dict):
+    if deleted(token) or not isinstance(post, dict):
+        return None
+    floor = token.get("floor")
+    floor = 0.001 if floor is None else float(floor)
+    if not floor > 0:
+        raise ValueError(f"the extraction floor must be positive, got {floor!r}")
+    vals = {k: float(v) for k, v in post.items()}
+    if any(not math.isfinite(v) for v in vals.values()):
         return None
-    floor = float(token.get("floor") or 0.001)
-    pos = set(positive)
-    p = max([float(post.get(s, 0.0)) for s in pos] + [0.0])
+    p = max([vals.get(s, 0.0) for s in pos] + [0.0])
     if p < floor:
         return None
     if mode == ONE_VS_REST:
-        rest = max([float(v) for k, v in post.items() if k not in pos] + [floor])
+        rest = max([v for k, v in vals.items() if k not in pos] + [floor])
     elif mode == PAIR:
-        rest = max([float(post.get(s, 0.0)) for s in negative] + [floor])
+        neg = _symbols(negative, "negative")
+        if not neg:
+            raise ValueError("the pair mode needs the negative symbols")
+        rest = max([vals.get(s, 0.0) for s in neg] + [floor])
     else:
         raise ValueError(f"unknown mode {mode!r}")
     return math.log(p) - math.log(rest)
@@ -81,17 +103,29 @@ def half(speaker: str) -> int:
     return int(hashlib.sha256(("identity-calib:" + str(speaker)).encode()).hexdigest(), 16) % 2
 
 
+def _is_pos(v, thr: float) -> bool:
+    """THE decision, used by the calibration, its rates, the controls and `judge`: no evidence is never positive."""
+    return v is not None and v >= thr
+
+
 def auc(pos: list, neg: list):
+    """P(positive > negative) with ties at one half; a value of None (no evidence) ranks below every number."""
     if not pos or not neg:
         return None
-    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
+    key = lambda v: -math.inf if v is None else v  # noqa: E731
+    wins = sum((key(p) > key(n)) + 0.5 * (key(p) == key(n)) for p in pos for n in neg)
     return wins / (len(pos) * len(neg))
 
 
-def _threshold(pos: list, neg: list) -> float:
-    best = (-1.0, 0.0)
-    for t in sorted(set(pos + neg)):
-        s = sum(v >= t for v in pos) / len(pos) + sum(v < t for v in neg) / len(neg)
+def _threshold(pos: list, neg: list):
+    """The threshold with the largest sensitivity + specificity on the fit half, misses included in the denominator
+    (a positive without evidence is a miss at every threshold). None when no positive has evidence."""
+    finite = sorted({v for v in pos + neg if v is not None})
+    if not any(v is not None for v in pos):
+        return None
+    best = (-1.0, math.inf)
+    for t in finite + [math.inf]:  # +inf = "nothing is positive": allowed to win
+        s = sum(_is_pos(v, t) for v in pos) / len(pos) + sum(not _is_pos(v, t) for v in neg) / len(neg)
         if s > best[0]:
             best = (s, t)
     return best[1]
@@ -115,16 +149,29 @@ def calibrate(
 
     positive_targets  expected segments whose tokens are the positive class (q; or z and zˤ for base identity z)
     negative_targets  the confusable class (k; s and sˤ)
-    control_targets   other consonant classes (negative controls): the validated rule must judge at most
-                      `max_control_fa` of their report-half tokens positive, each class with >= min_per_half tokens
-                      counted; a class with fewer is listed as not tested and does not validate anything.
-    Speakers are split by a stable hash; a token without a speaker is not used. A positive token WITHOUT evidence
-    counts as a miss (it is in the denominator), a negative one as a correct rejection."""
-    ptg, ntg, ctg = set(positive_targets), set(negative_targets), set(control_targets)
+    control_targets   other consonant classes (negative controls), REQUIRED for a validated cell: the rule must
+                      judge at most `max_control_fa` of each class's report-half tokens positive; a class with fewer
+                      than `min_per_half` tokens is listed as not tested, and without any tested class the cell is
+                      `not_tested` (a rule never shown to reject other sounds is not validated).
+    The pair mode (positive against its twin only) cannot be validated as an identity rule: it is blind to a third
+    sound; its cell is `rejected` with that reason and its rates are reported for comparison only.
+    Speakers are split by a stable hash: the threshold is fitted on one half, every rate is read on the other. A
+    token without a speaker is not used. A positive token WITHOUT evidence is a miss (in the denominator), a
+    negative one a correct rejection — in the fit, in the rates and in `judge` alike."""
+    psy, nsy = _symbols(positive_symbols, "positive_symbols"), _symbols(negative_symbols, "negative_symbols")
+    ptg, ntg, ctg = (
+        _symbols(x, w)
+        for x, w in (
+            (positive_targets, "positive_targets"),
+            (negative_targets, "negative_targets"),
+            (control_targets, "control_targets"),
+        )
+    )
+    if (ptg & ntg) or (ptg & ctg) or (ntg & ctg):
+        raise ValueError("positive, negative and control targets must be disjoint")
     data = {0: {"pos": [], "neg": []}, 1: {"pos": [], "neg": []}}
-    ctrl: dict = {}
+    ctrl: dict = {tg: {0: [], 1: []} for tg in ctg}
     no_speaker = no_evidence_pos = 0
-    low = -1e18  # stands for "no evidence" inside the rank statistics: below every real value
     for t in tokens:
         tg = str(t["target"])
         if tg not in ptg and tg not in ntg and tg not in ctg:
@@ -133,23 +180,23 @@ def calibrate(
         if sp is None or str(sp) in ("", "None"):
             no_speaker += 1
             continue
-        v = evidence(t, positive_symbols, mode, negative_symbols)
+        v = evidence(t, psy, mode, nsy)
         h = half(sp)
         if tg in ptg:
             no_evidence_pos += v is None
-            data[h]["pos"].append(low if v is None else v)
+            data[h]["pos"].append(v)
         elif tg in ntg:
-            data[h]["neg"].append(low if v is None else v)
+            data[h]["neg"].append(v)
         else:
-            ctrl.setdefault(tg, {0: [], 1: []})[h].append(low if v is None else v)
+            ctrl[tg][h].append(v)
     fit, rep = data[0], data[1]
     cell = {
         "schema": SCHEMA,
         "evaluator": {"name": NAME, "version": VERSION},
         "name": name,
         "mode": mode,
-        "positive_symbols": sorted(positive_symbols),
-        "negative_symbols": sorted(negative_symbols),
+        "positive_symbols": sorted(psy),
+        "negative_symbols": sorted(nsy),
         "positive_targets": sorted(ptg),
         "negative_targets": sorted(ntg),
         "control_targets": sorted(ctg),
@@ -166,26 +213,32 @@ def calibrate(
             "status": NOT_TESTED,
             "reasons": [f"fewer than {min_per_half} tokens of a class in a speaker half"],
         }
-    thr = _threshold([v for v in fit["pos"] if v > low] or fit["pos"], fit["neg"])
-    sens = sum(v >= thr for v in rep["pos"]) / len(rep["pos"])
-    spec = sum(v < thr for v in rep["neg"]) / len(rep["neg"])
+    thr = _threshold(fit["pos"], fit["neg"])
+    if thr is None:
+        return {
+            **cell,
+            "status": REJECTED,
+            "sensitivity": 0.0,
+            "specificity": 1.0,
+            "reasons": ["no positive token of the fit half has evidence for the positive symbols"],
+        }
+    sens = sum(_is_pos(v, thr) for v in rep["pos"]) / len(rep["pos"])
+    spec = sum(not _is_pos(v, thr) for v in rep["neg"]) / len(rep["neg"])
     a = auc(rep["pos"], rep["neg"])
     reasons = []
     if a < auc_gate or (sens + spec) / 2 < bacc_gate:
         reasons.append(f"AUC {a:.3f}, balanced accuracy {(sens + spec) / 2:.3f}")
     controls = {}
-    for tg, hv in sorted(ctrl.items()):
-        vals = hv[1]
+    for tg in sorted(ctg):
+        vals = ctrl[tg][1]
         if len(vals) < min_per_half:
             controls[tg] = {"status": NOT_TESTED, "n": len(vals)}
             continue
-        fa = sum(v >= thr for v in vals) / len(vals)
+        fa = sum(_is_pos(v, thr) for v in vals) / len(vals)
         controls[tg] = {"n": len(vals), "judged_positive": round(fa, 4)}
         if fa > max_control_fa:
             reasons.append(f"negative control {tg}: {fa:.3f} judged positive")
-    if ctg and not any("judged_positive" in c for c in controls.values()):
-        reasons.append("no negative control class had enough tokens")
-    return {
+    out = {
         **cell,
         "threshold": thr,
         "auc": round(a, 4),
@@ -193,25 +246,41 @@ def calibrate(
         "specificity": round(spec, 4),
         "balanced_accuracy": round((sens + spec) / 2, 4),
         "negative_controls": controls,
-        "status": REJECTED if reasons else VALIDATED,
-        "reasons": reasons,
     }
+    if mode == PAIR:
+        reasons.append("pair mode: a two-class rule cannot see a third sound and is never validated as identity")
+    if reasons:
+        return {**out, "status": REJECTED, "reasons": reasons}
+    if not any("judged_positive" in c for c in controls.values()):
+        return {
+            **out,
+            "status": NOT_TESTED,
+            "reasons": [
+                "no negative control class with enough tokens: the rule was never shown to reject other sounds"
+            ],
+        }
+    return {**out, "status": VALIDATED, "reasons": []}
 
 
 def judge(token: dict, cell: dict):
     """True / False for a VALIDATED cell (False without evidence); None when the cell may not be used (pure)."""
     if cell.get("status") != VALIDATED:
         return None
-    v = evidence(token, cell["positive_symbols"], cell["mode"], cell.get("negative_symbols") or ())
-    return v is not None and v >= cell["threshold"]
+    return _is_pos(
+        evidence(token, cell["positive_symbols"], cell["mode"], cell.get("negative_symbols") or ()), cell["threshold"]
+    )
 
 
 def joint(tokens: list, target: str, twin: str, cell: dict) -> dict:
     """Base identity AND modifier / contrast marking on the same token, with the twin's side (pure).
 
     `cell` judges the identity the TARGET should have (for a modified segment: its base consonant; for a segment
-    with its own symbol: that symbol). `marked` on a token is the pair / modifier probe's judgment. Without a
-    validated cell the reading is INCONCLUSIVE and holds only the accounting and the marking counts."""
+    with its own symbol: that symbol): the target must be one of the cell's positive targets. `marked` on a token is
+    the pair / modifier probe's judgment. Counts over all target tokens (`identity`) and over the tokens the probe
+    judged (`identity_on_probed`, the denominator of `marked` and of the joint count) are both given. Without a
+    validated cell, or without any target token, the reading is INCONCLUSIVE."""
+    if target == twin:
+        raise ValueError("target and twin are the same segment")
     tg = [t for t in tokens if str(t["target"]) == target]
     tw = [t for t in tokens if str(t["target"]) == twin]
     probed = [t for t in tg if t.get("marked") is not None]
@@ -227,24 +296,30 @@ def joint(tokens: list, target: str, twin: str, cell: dict) -> dict:
         "twin_probed": sum(t.get("marked") is not None for t in tw),
         "twin_false_alarm": sum(bool(t.get("marked")) for t in tw if t.get("marked") is not None),
     }
+
+    def inconclusive(reason):
+        return {**out, "status": INCONCLUSIVE, "reason": reason, "claim": claim({**out, "status": INCONCLUSIVE})}
+
     if cell.get("status") != VALIDATED:
-        return {
-            **out,
-            "status": INCONCLUSIVE,
-            "reason": f"identity cell {cell.get('name')!r} is {cell.get('status')}",
-            "claim": claim({**out, "status": INCONCLUSIVE}),
-        }
-    ident = [bool(judge(t, cell)) for t in tg]
-    no_ev = sum(
-        evidence(t, cell["positive_symbols"], cell["mode"], cell.get("negative_symbols") or ()) is None for t in tg
-    )
+        return inconclusive(f"identity cell {cell.get('name')!r} is {cell.get('status')}")
+    if target not in cell.get("positive_targets", ()):
+        raise ValueError(
+            f"the cell {cell.get('name')!r} was calibrated for {cell.get('positive_targets')}, not for {target!r}"
+        )
+    if not tg:
+        return inconclusive(f"no token of {target!r}")
+    ev = [evidence(t, cell["positive_symbols"], cell["mode"], cell.get("negative_symbols") or ()) for t in tg]
+    ident = [_is_pos(v, cell["threshold"]) for v in ev]
+    tw_ev = [evidence(t, cell["positive_symbols"], cell["mode"], cell.get("negative_symbols") or ()) for t in tw]
     out.update(
         {
             "status": "COMPLETE",
             "identity": sum(ident),
-            "without_evidence": no_ev,
-            "marked_and_identity": sum(i and bool(t.get("marked")) for i, t in zip(ident, tg)),
-            "twin_judged_positive": sum(bool(judge(t, cell)) for t in tw),
+            "without_evidence": sum(v is None for v in ev),
+            "identity_on_probed": sum(i for i, t in zip(ident, tg) if t.get("marked") is not None),
+            "marked_and_identity": sum(i and t.get("marked") is True for i, t in zip(ident, tg)),
+            "twin_judged_positive": sum(_is_pos(v, cell["threshold"]) for v in tw_ev),
+            "twin_without_evidence": sum(v is None for v in tw_ev),
         }
     )
     return {**out, "claim": claim(out)}
diff --git a/src/stit/select.py b/src/stit/select.py
index 26ccc46..2269f72 100644
--- a/src/stit/select.py
+++ b/src/stit/select.py
@@ -24,8 +24,9 @@ gives different subsets for different objectives.
     depth      a target number of examples per context (5), then almost nothing: exposure, not variety
     balanced   targets for phones (20) and contexts (3), with distinct speakers counted inside each target
     rare_floor every phone gets a minimum exposure (20) before anything else counts; contexts weigh little
-    retention  protect a given set of units (``protect``: a model's validated contrasts, plain twins, past
-               regressions): each gets ``target`` examples from distinct speakers; everything else weighs little
+    retention  protect a given set of units (``protect``, REQUIRED with this profile: a model's validated contrasts,
+               plain twins, past regressions): each gets ``target`` examples from distinct speakers; everything else
+               weighs ``other_weight`` (0.05 by default)
 Utility of a unit seen c times: "log" = log(1 + c); "target" = min(c, T) / T plus a small residual beyond T
 (``residual``), so the T-th example is worth as much as the first and the next ones almost nothing. ``speaker_bonus``
 adds, per unit, a gain for each NEW speaker up to ``speaker_target`` (diversity inside a target, not only over the
@@ -48,7 +49,7 @@ from collections import Counter
 
 from . import phonetics
 
-NAME, VERSION, SCHEMA = "select", "1", "stit.selection/0"
+NAME, VERSION, SCHEMA = "select", "3", "stit.selection/0"  # 3: tie requeue that could not terminate (2026-12-13)
 
 
 PROFILE_KEYS = {
@@ -82,7 +83,6 @@ PROFILES = {
         "weights": "uniform",
         "speaker_bonus": 1.0,
         "speaker_target": 5,
-        "other_weight": 0.05,
     },
 }
 
@@ -103,7 +103,11 @@ def admissible(rows: list, exclude: dict | None = None, min_s: float = 0.0, max_
     ``exclude`` = {"ids": [...], "speakers": [...], "texts": [...]}: held-out material never enters a training
     selection. A row without a positive duration or without labels is removed and counted."""
     ex = exclude or {}
-    ids, spk, txt = set(map(str, ex.get("ids", ()))), set(map(str, ex.get("speakers", ()))), set(ex.get("texts", ()))
+    bad = set(ex) - {"ids", "speakers", "texts"}
+    if bad:  # a misspelled key would silently exclude nothing
+        raise ValueError(f"unknown exclude keys {sorted(bad)} (ids, speakers, texts)")
+    ids, spk = set(map(str, ex.get("ids", ()))), set(map(str, ex.get("speakers", ())))
+    txt = {" ".join(str(t).lower().split()) for t in ex.get("texts", ())}  # the same normalisation as the rows'
     keep, why = [], Counter()
     for r in rows:
         d = float(r.get("duration") or 0.0)
@@ -159,6 +163,8 @@ def greedy(
     us = [units_of(r["ipa"], context) for r in pool]
     w = _weights(us, weights)
     protect = set(prof.get("protect") or ())
+    if profile == "retention" and not protect:
+        raise ValueError("the retention profile needs protect: pass {**PROFILES['retention'], 'protect': [...]}")
     if protect:  # a retention objective: the protected units carry the weight, the rest a little
         w = {u: (1.0 if u in protect else float(prof.get("other_weight", 0.05))) for u in w}
     cw = float(prof.get("context_weight", 1.0))
@@ -167,6 +173,14 @@ def greedy(
     utility, residual = prof.get("utility", "log"), float(prof.get("residual", 0.02))
     t_phone, t_ctx = prof.get("target", 5), prof.get("context_target", prof.get("target", 5))
     bonus, spk_target = float(prof.get("speaker_bonus", 0.0)), int(prof.get("speaker_target", 0))
+    if utility not in ("log", "target"):
+        raise ValueError(f"unknown utility {utility!r} (log, target)")
+    targets = [x for t in (t_phone, t_ctx) for x in (t.values() if isinstance(t, dict) else [t])]
+    if any(not x >= 1 for x in targets) or residual < 0 or bonus < 0 or spk_target < 0:
+        raise ValueError("targets must be >= 1; residual, speaker_bonus and speaker_target must be >= 0")
+    if "other_weight" in prof and not protect:
+        raise ValueError("other_weight without protect: a retention profile needs the units to protect")
+    us_counts = [sorted(Counter(u).items()) for u in us]  # (unit, occurrences in the row): repeats count as repeats
     cnt: Counter = Counter()
     per_spk: Counter = Counter()
     unit_spk: dict = {}
@@ -177,30 +191,43 @@ def greedy(
             return math.log(2 + c) - math.log(1 + c)
         t = t_ctx if "+" in u else t_phone
         t = t.get(u, 1) if isinstance(t, dict) else t
-        return 1.0 / t if c < t else residual * (math.log(2 + c - t) - math.log(1 + c - t))
+        if c < t:
+            return 1.0 / t
+        return min(1.0 / t, residual * (math.log(2 + c - t) - math.log(1 + c - t)))  # never above the pre-target step
 
     def gain(i: int) -> float:
         sp = str(pool[i].get("speaker"))
         g = 0.0
-        for u in set(us[i]) if bonus else us[i]:
-            n = us[i].count(u) if bonus else 1
+        for u, n in us_counts[i]:  # the k-th repeat of a unit inside the row is worth the k-th step, not the first
             g += w[u] * sum(step(u, cnt[u] + k) for k in range(n))
             if bonus and len(unit_spk.get(u, ())) < spk_target and sp not in unit_spk.get(u, ()):
                 g += w[u] * bonus
-        return g * float(pool[i].get("quality", 1.0)) / float(pool[i]["duration"])
+        q = pool[i].get("quality")
+        return g * (1.0 if q is None else float(q)) / float(pool[i]["duration"])
 
     heap = [(-gain(i), str(pool[i].get("id")), i) for i in range(len(pool))]
     heapq.heapify(heap)
     chosen, total = [], 0.0
+    pops, limit = 0, 50 * len(pool) + 1000  # a lazy greedy pops each row a few times; far beyond that is a defect
     while heap:
+        pops += 1
+        if pops > limit:
+            raise RuntimeError("selection does not terminate (internal error): refusing to loop")
         g, key, i = heapq.heappop(heap)
         d, sp = float(pool[i]["duration"]), str(pool[i].get("speaker"))
         if total + d > budget_s or (speaker_cap_s is not None and per_spk[sp] + d > speaker_cap_s):
             continue  # does not fit: dropped for good (totals only grow)
         fresh = -gain(i)
-        if heap and fresh > heap[0][0] + 1e-12:  # its gain went down since it was queued: requeue
+        # its gain went down since it was queued, or it now ties with a smaller id: requeue. A tie is requeued AT
+        # the other row's stored gain, so that the id decides the order: requeued at its own value, a gain smaller
+        # by rounding noise put the row back on top and the loop never ended (found by the consumer-side
+        # integration test, 2026-12-13).
+        if heap and fresh > heap[0][0] + 1e-12:
             heapq.heappush(heap, (fresh, key, i))
             continue
+        if heap and fresh >= heap[0][0] - 1e-12 and key > heap[0][1]:
+            heapq.heappush(heap, (max(fresh, heap[0][0]), key, i))
+            continue
         chosen.append(i)
         total += d
         per_spk[sp] += d
@@ -304,12 +331,12 @@ def describe(sel: list, pool: list, context: bool = True) -> dict:
     for r in sel:
         spk_s[str(r.get("speaker"))] += float(r["duration"])
     texts = Counter(_norm_text(r) for r in sel)
-    q = (lambda p: dur[min(len(dur) - 1, int(p * len(dur)))]) if dur else (lambda p: None)
+    q = (lambda p: dur[int(p * (len(dur) - 1))]) if dur else (lambda p: None)
     return {
         "rows": len(sel),
         "seconds": round(sum(dur), 3),
         "speakers": len(spk),
-        "largest_speaker_share": round(max(spk_s.values()) / sum(dur), 4) if dur else None,
+        "largest_speaker_share": round(max(spk_s.values()) / sum(dur), 4) if dur and sum(dur) > 0 else None,
         "phones": {
             "in_pool": len(ph_p),
             "covered": len(ph_s),
@@ -371,7 +398,8 @@ def curves(
         rnd = [brief(random_matched(rows, b, s, **kw)["coverage"]) for s in seeds]
         mean = {}
         for k in ("rows", "seconds", "speakers", "phones", "contexts", "token_share", "median_row_s"):
-            mean[k] = round(sum(r[k] for r in rnd) / len(rnd), 3)
+            vals = [r[k] for r in rnd if r[k] is not None]  # an empty selection has no median
+            mean[k] = round(sum(vals) / len(vals), 3) if vals else None
         for k in ("phones_at_least", "contexts_at_least"):
             mean[k] = {t: round(sum(r[k][t] for r in rnd) / len(rnd), 1) for t in rnd[0][k]}
         mean["contexts_min_max"] = [min(r["contexts"] for r in rnd), max(r["contexts"] for r in rnd)]
diff --git a/tests/test_identity.py b/tests/test_identity.py
index 77f3e93..a0555ec 100644
--- a/tests/test_identity.py
+++ b/tests/test_identity.py
@@ -1,7 +1,11 @@
-"""stit.identity: regression cases for evaluator defects found on a real project (synthetic tokens only)."""
+"""stit.identity: regression cases for evaluator defects found on a real project and by an independent review
+(synthetic tokens only)."""
 
+import math
 import random
 
+import pytest
+
 from stit import identity as I
 
 
@@ -60,37 +64,72 @@ def test_case_deleted_token_never_satisfies_identity():
     c = {**c, "threshold": -5.0}  # even a threshold far below zero
     deleted = tok("q", {}, op="del")
     absent = tok("q", {"s": 0.9})  # another sound entirely; q below the floor
-    assert I.evidence(deleted, ["q"]) is None and I.evidence(absent, ["q"]) is None
-    assert I.judge(deleted, c) is False and I.judge(absent, c) is False
+    undecoded = {"target": "q", "op": "miss", "decoded": None, "posterior": {"q": 0.9}, "floor": 0.001}
+    for t in (deleted, absent, undecoded):  # what `account` counts as deleted has no evidence either
+        assert I.evidence(t, ["q"]) is None and I.judge(t, c) is False
     j = I.joint([deleted, absent, tok("q", {"q": 0.9}, marked=True)], "q", "k", c)
     assert j["identity"] == 1 and j["without_evidence"] == 2
 
 
+def test_evidence_refuses_malformed_inputs():
+    good = tok("q", {"q": 0.8, "k": 0.1})
+    with pytest.raises(TypeError):
+        I.evidence(good, "zˤ")  # a bare string would be split into characters
+    with pytest.raises(ValueError):
+        I.evidence(good, ["q"], I.PAIR)  # the pair mode without its negative symbols
+    with pytest.raises(ValueError):
+        I.evidence({**good, "floor": 0.0}, ["q"])
+    assert I.evidence({**good, "posterior": {"q": float("nan")}}, ["q"]) is None
+    assert I.evidence({**good, "floor": None}, ["q"]) == pytest.approx(math.log(0.8) - math.log(0.1))
+
+
 def test_case_pair_rule_is_blind_to_a_third_sound():
     """Defect: "q rather than k" passed a q realised as p. One against the rest sees it; the pair mode is kept only
-    to show the difference."""
+    to show the difference, and a pair-mode cell is never VALIDATED."""
     as_p = tok("q", {"p": 0.85, "q": 0.05, "k": 0.002})
     assert I.evidence(as_p, ["q"], I.PAIR, ["k"]) > 0  # the two-class ratio says "q"
     assert I.evidence(as_p, ["q"], I.ONE_VS_REST) < 0  # against the rest: not q
     assert I.judge(as_p, cell()) is False
+    pair = I.calibrate(
+        real_speech(), "q", ["q"], ["q"], ["k"], control_targets=["p", "t"], mode=I.PAIR, negative_symbols=["k"]
+    )
+    assert pair["status"] == I.REJECTED and any("pair mode" in r for r in pair["reasons"])
 
 
 def test_case_pair_probe_marking_is_not_identity():
-    """A probe marks 10 of 10 targets; the identity rule finds the base in 3: the joint count is 3 and the claim
-    never says the segment was acquired."""
+    """The four combinations are all present and the four counts all differ, so a joint count computed as
+    min(marked, identity), or over other tokens, cannot pass."""
     c = cell()
-    toks = [tok("q", {"q": 0.8, "k": 0.05}, marked=True) for _ in range(3)] + [
-        tok("q", {"p": 0.7, "k": 0.1}, marked=True) for _ in range(7)
-    ]
+    q_ok, q_bad = {"q": 0.8, "k": 0.05}, {"p": 0.7, "k": 0.1}
+    toks = [tok("q", q_ok, marked=True) for _ in range(3)]  # identity AND marked
+    toks += [tok("q", q_bad, marked=True) for _ in range(7)]  # marked, not q
+    toks += [tok("q", q_ok, marked=False) for _ in range(5)]  # q, not marked
+    toks += [tok("q", q_ok, marked=None) for _ in range(2)]  # q, the probe did not judge it
     toks += [tok("k", {"ɡ": 0.8}, marked=False) for _ in range(4)] + [tok("k", {"k": 0.8}, marked=True)]
     j = I.joint(toks, "q", "k", c)
-    assert (j["marked"], j["identity"], j["marked_and_identity"]) == (10, 3, 3)
+    assert (j["n"], j["probed"], j["marked"], j["identity"], j["identity_on_probed"], j["marked_and_identity"]) == (
+        17,
+        15,
+        10,
+        10,
+        8,
+        3,
+    )
     assert j["twin_false_alarm"] == 1 and j["accounting"]["k"]["substituted"] == 4  # a damaged twin is visible
     assert "not an acquired segment" in j["claim"]
 
 
+def test_joint_refuses_wrong_cells_and_empty_targets():
+    c = cell()
+    with pytest.raises(ValueError):
+        I.joint([tok("q", {"q": 0.9})], "q", "q", c)
+    with pytest.raises(ValueError):
+        I.joint([tok("t", {"t": 0.9})], "t", "k", c)  # the cell was calibrated for q
+    assert I.joint([tok("k", {"k": 0.9})], "q", "k", c)["status"] == I.INCONCLUSIVE  # no q token at all
+
+
 def test_unvalidated_cell_makes_every_reading_inconclusive():
-    few = I.calibrate(real_speech(n_speakers=2, per=2), "q", ["q"], ["q"], ["k"])
+    few = I.calibrate(real_speech(n_speakers=2, per=2), "q", ["q"], ["q"], ["k"], control_targets=["p"])
     assert few["status"] == I.NOT_TESTED
     toks = [tok("q", {"q": 0.9}, marked=True)]
     assert I.judge(toks[0], few) is None
@@ -99,30 +138,79 @@ def test_unvalidated_cell_makes_every_reading_inconclusive():
     assert j["claim"].startswith("marking only")
 
 
-def test_calibration_is_speaker_disjoint_and_counts_missing_evidence_as_misses():
+def test_case_a_rule_without_negative_controls_is_not_validated():
+    """Review finding: with no control classes given the cell was VALIDATED. A rule never shown to reject other
+    sounds is not validated; a control class without tokens is listed, not dropped."""
+    none = I.calibrate(real_speech(), "q", ["q"], ["q"], ["k"])
+    assert none["status"] == I.NOT_TESTED and "never shown to reject" in none["reasons"][0]
+    absent = I.calibrate(real_speech(), "q", ["q"], ["q"], ["k"], control_targets=["p", "ʃ"])
+    assert absent["status"] == I.VALIDATED and absent["negative_controls"]["ʃ"] == {"status": I.NOT_TESTED, "n": 0}
+    with pytest.raises(ValueError):
+        I.calibrate(real_speech(), "q", ["q"], ["q"], ["k"], control_targets=["k"])  # overlapping classes
+
+
+def test_calibration_fits_on_one_speaker_half_and_reports_on_the_other():
+    """The fit half's values decide the threshold and nothing else; the report half's values decide the rates and
+    not the threshold. Built so that leaking either way changes the asserted numbers."""
+    spk = [f"spk{i}" for i in range(60)]
+    fit_s, rep_s = [s for s in spk if I.half(s) == 0], [s for s in spk if I.half(s) == 1]
+    assert len(fit_s) >= 20 and len(rep_s) >= 20
+
+    def build(fit_q, rep_q):
+        out = []
+        for group, qv in ((fit_s, fit_q), (rep_s, rep_q)):
+            for s in group:
+                for _ in range(2):
+                    out += [
+                        tok("q", {"q": qv, "k": 0.1}, s),
+                        tok("k", {"k": 0.8, "q": 0.01}, s),
+                        tok("p", {"p": 0.8}, s),
+                    ]
+        return out
+
+    a = I.calibrate(build(0.8, 0.8), "q", ["q"], ["q"], ["k"], control_targets=["p"])
+    b = I.calibrate(
+        build(0.8, 0.105), "q", ["q"], ["q"], ["k"], control_targets=["p"]
+    )  # only the REPORT half's q changed
+    assert a["threshold"] == b["threshold"]  # the threshold does not see the report half
+    assert a["sensitivity"] == 1.0 and b["sensitivity"] == 0.0  # the rates see only the report half
+    c = I.calibrate(build(0.105, 0.8), "q", ["q"], ["q"], ["k"], control_targets=["p"])  # only the FIT half's q changed
+    assert c["threshold"] != a["threshold"] and c["sensitivity"] == 1.0
+
+
+def test_case_missing_evidence_counts_as_a_miss_in_the_fit_the_rates_and_the_decision():
+    """Review finding: positives without evidence were dropped from the threshold fit and a sentinel made the
+    rates disagree with `judge`. One decision function serves all of them."""
     toks = real_speech()
-    c = I.calibrate(toks, "q", ["q"], ["q"], ["k"])
-    halves = {}
-    for t in toks:
-        halves.setdefault(t["speaker"], set()).add(I.half(t["speaker"]))
-    assert all(len(h) == 1 for h in halves.values())  # no speaker on both sides
-    assert c["tokens"]["fit"]["pos"] + c["tokens"]["report"]["pos"] == sum(t["target"] == "q" for t in toks)
-    worse = toks + [tok("q", {}, sp, op="del") for sp in halves for _ in range(6)]  # half of the real q tokens deleted
-    c2 = I.calibrate(worse, "q", ["q"], ["q"], ["k"])
-    assert c2["positive_tokens_without_evidence"] == 6 * len(halves)
-    assert c2["sensitivity"] < 0.6 and c2["status"] == I.REJECTED  # deletions are misses, not skipped
+    speakers = sorted({t["speaker"] for t in toks})
+    worse = toks + [
+        tok("q", {}, sp, op="del") for sp in speakers for _ in range(6)
+    ]  # half of the real q tokens deleted
+    c = I.calibrate(worse, "q", ["q"], ["q"], ["k"], control_targets=["p", "t"])
+    assert c["positive_tokens_without_evidence"] == 6 * len(speakers)
+    assert 0.45 <= c["sensitivity"] <= 0.55 and c["status"] == I.REJECTED  # deletions are misses, not skipped
+    report = [t for t in worse if t["target"] == "q" and I.half(t["speaker"]) == 1]
+    cv = {**c, "status": I.VALIDATED}
+    assert sum(bool(I.judge(t, cv)) for t in report) / len(report) == pytest.approx(c["sensitivity"], abs=1e-4)
+    gone = [t if t["target"] != "q" else tok("q", {}, t["speaker"], op="del") for t in toks]  # no positive has evidence
+    g = I.calibrate(gone, "q", ["q"], ["q"], ["k"], control_targets=["p", "t"])
+    assert g["status"] == I.REJECTED and g["sensitivity"] == 0.0 and g["specificity"] == 1.0
+    assert I._threshold([None, None], [1.0, 2.0]) is None  # no positive with evidence: no threshold at all
 
 
 def test_negative_controls_from_other_classes_can_reject_a_rule():
     ok, leaky = cell(), cell(control_leak=0.3)
     assert ok["status"] == I.VALIDATED and ok["negative_controls"]["p"]["judged_positive"] <= I.MAX_CONTROL_FA
     assert leaky["status"] == I.REJECTED and any("negative control" in r for r in leaky["reasons"])
-    none = I.calibrate(
-        [t for t in real_speech() if t["target"] in ("q", "k")], "q", ["q"], ["q"], ["k"], control_targets=["p"]
-    )
-    assert none["status"] == I.REJECTED and "no negative control class had enough tokens" in none["reasons"]
 
 
 def test_tokens_without_speaker_are_not_used():
-    toks = real_speech() + [{**tok("q", {"q": 0.9}), "speaker": None} for _ in range(5)]
-    assert I.calibrate(toks, "q", ["q"], ["q"], ["k"])["tokens_without_speaker"] == 5
+    base = I.calibrate(real_speech(), "q", ["q"], ["q"], ["k"], control_targets=["p", "t"])
+    extra = [{**tok("q", {}, op="del"), "speaker": None} for _ in range(200)]  # would wreck the sensitivity if used
+    c = I.calibrate(real_speech() + extra, "q", ["q"], ["q"], ["k"], control_targets=["p", "t"])
+    assert c["tokens_without_speaker"] == 200
+    assert (
+        c["tokens"] == base["tokens"]
+        and c["sensitivity"] == base["sensitivity"]
+        and c["threshold"] == base["threshold"]
+    )
diff --git a/tests/test_select.py b/tests/test_select.py
index 4d99a4e..834b862 100644
--- a/tests/test_select.py
+++ b/tests/test_select.py
@@ -182,7 +182,7 @@ def test_speaker_bonus_spreads_each_unit_over_speakers():
     spread = S.greedy(
         rows,
         10.0,
-        profile={"utility": "target", "target": 5, "weights": "uniform", "speaker_bonus": 1.0, "speaker_target": 4},
+        profile={"utility": "target", "target": 5, "weights": "uniform", "speaker_bonus": 1.0, "speaker_target": 5},
     )["rows"]
     assert len({r["speaker"] for r in plain}) == 1 and len({r["speaker"] for r in spread}) == 5
 
@@ -220,3 +220,124 @@ def test_curves_compare_profiles_with_the_random_baseline_at_each_budget():
         and r["contexts_min_max"][0] <= r["contexts"] <= r["contexts_min_max"][1]
     )
     assert out["methods"]["depth"]["240.0"]["contexts_at_least"]["5"] >= r["contexts_at_least_5_min_max"][0]
+
+
+# --- regression cases from the independent code review of 2026-12-13 ------------------------------------------------
+def test_case_repeats_inside_a_row_are_counted_as_repeats():
+    """Every occurrence of a unit in a row was scored as a first example, so a row repeating one phone beat a row
+    with two different phones."""
+    rows = [
+        {"id": "rep", "ipa": "p p p", "duration": 2.0, "speaker": "s0"},
+        {"id": "div", "ipa": "p t", "duration": 2.0, "speaker": "s1"},
+    ]
+    prof = {"utility": "target", "target": 1, "residual": 0.0, "weights": "uniform"}
+    assert [r["id"] for r in S.greedy(rows, 2.0, context=False, profile=prof)["rows"]] == ["div"]
+    rows = [
+        {"id": "rep", "ipa": "pa pa pa", "duration": 2.0, "speaker": "s0"},
+        {"id": "div", "ipa": "pa ti k", "duration": 2.0, "speaker": "s1"},
+    ]
+    assert [r["id"] for r in S.greedy(rows, 2.0, context=False, weights="uniform")["rows"]] == ["div"]
+
+
+def test_case_held_out_texts_are_matched_after_normalisation_and_exclude_keys_are_checked():
+    """Exclusion texts were compared raw against normalised rows, and a misspelled key excluded nothing."""
+    rows = [
+        {"id": "u1", "text": "Hello  World", "ipa": "x a", "duration": 2.0, "speaker": "s1"},
+        {"id": "u2", "text": "other", "ipa": "p a", "duration": 2.0, "speaker": "s2"},
+    ]
+    for held in (["Hello World"], ["hello  world"], ["HELLO WORLD"]):
+        keep, why = S.admissible(rows, {"texts": held})
+        assert [r["id"] for r in keep] == ["u2"] and why == {"excluded_text": 1}
+    for bad in ({"speaker": ["s1"]}, {"text": ["other"]}):
+        try:
+            S.admissible(rows, bad)
+            raise AssertionError("accepted a misspelled exclude key")
+        except ValueError:
+            pass
+
+
+def test_ties_go_to_the_smaller_id_even_after_a_requeue():
+    rows = [
+        {"id": "0", "ipa": "p k", "duration": 1.0, "speaker": "s"},
+        {"id": "b", "ipa": "p t", "duration": 1.0, "speaker": "s"},
+        {"id": "a", "ipa": "t", "duration": 1.0, "speaker": "s"},
+    ]
+    prof = {"utility": "target", "target": 1, "residual": 0.0, "weights": "uniform"}
+    assert [r["id"] for r in S.greedy(rows, 2.0, context=False, profile=prof)["rows"]] == ["0", "a"]
+
+
+def test_invalid_profiles_are_refused_and_edge_budgets_do_not_crash():
+    rows = corpus()
+    for bad in (
+        {"utility": "linear"},
+        {"utility": "target", "target": 0},
+        {"residual": -1},
+        {"other_weight": 0.1},
+        "retention",
+    ):
+        try:
+            S.greedy(rows, 60.0, profile=bad)
+            raise AssertionError(f"accepted {bad}")
+        except ValueError:
+            pass
+    out = S.curves(rows, [1.0], profiles=("breadth",), seeds=(1, 2))  # a budget below the shortest row
+    assert out["methods"]["random"]["1.0"]["rows"] == 0 and out["methods"]["random"]["1.0"]["median_row_s"] is None
+    assert S.greedy(rows, 60.0, profile={"utility": "target", "target": 100, "residual": 0.02})["coverage"]["rows"] > 0
+    two = [
+        {"id": "a", "ipa": "pa", "duration": 2.0, "speaker": "s"},
+        {"id": "b", "ipa": "pa", "duration": 4.0, "speaker": "s"},
+    ]
+    assert S.describe(two, [])["duration_s"]["q50"] == 2.0  # the median of two rows is not the maximum
+
+
+def test_target_utility_differs_from_the_log_utility_on_asymmetric_rows():
+    """With the target utility "pata" pays until its phones and contexts have five examples, then nothing, and the
+    selection switches; the log utility keeps taking it."""
+    prof = {"utility": "target", "target": 5, "context_target": 5, "weights": "uniform", "residual": 0.0}
+    rows = [{"id": f"a{i:02d}", "ipa": "pata", "duration": 2.0, "speaker": f"s{i}"} for i in range(30)]
+    rows += [{"id": f"b{i:02d}", "ipa": "ʃ", "duration": 2.0, "speaker": f"t{i}"} for i in range(30)]
+    order = [r["ipa"] for r in S.greedy(rows, 24.0, profile=prof)["rows"]]
+    assert order[:5] == ["pata"] * 5 and order[5:10] == ["ʃ"] * 5
+    log_order = [r["ipa"] for r in S.greedy(rows, 24.0, profile={"utility": "log", "weights": "uniform"})["rows"]]
+    assert log_order[:6] == ["pata"] * 6  # the log utility keeps paying for the sixth example; the target does not
+
+
+def test_quality_scales_the_gain_and_a_missing_score_is_neutral():
+    two = [
+        {"id": "a", "ipa": "ʃa", "duration": 2.0, "speaker": "s0", "quality": 0.01},
+        {"id": "b", "ipa": "pa", "duration": 2.0, "speaker": "s1"},
+    ]
+    assert [r["id"] for r in S.greedy(two, 2.0, weights="uniform")["rows"]] == ["b"]  # the low-quality row loses
+    assert [r["id"] for r in S.greedy([{**two[0], "quality": None}, two[1]], 2.0, weights="uniform")["rows"]] == ["a"]
+
+
+def test_rare_floor_reaches_every_phone_of_the_pool():
+    floor = S.greedy(
+        skewed(),
+        400.0,
+        profile={"utility": "target", "target": 6, "context_target": 2, "weights": "uniform", "context_weight": 0.2},
+    )
+    ph = floor["coverage"]["phones"]
+    assert ph["missing"] == [] and ph["with_at_least"]["5"] == ph["in_pool"]
+
+
+def test_case_ties_within_rounding_noise_terminate():
+    """Regression of the tie-break fix itself: a row whose recomputed gain tied with the next one within rounding
+    noise, but was smaller by that noise, was requeued on top of the heap for ever. Many equal rows with float
+    durations and weights make such ties."""
+    r = random.Random(1)
+    phones = ["pa", "ta", "ka", "ʃi", "ʒu", "ŋo", "ʁe", "θa", "ða", "mi", "nu", "lo"]
+    rows = [
+        {
+            "id": f"{1000 + k}_{i:06d}",
+            "ipa": " ".join(r.choice(phones) for _ in range(6)),
+            "duration": r.choice([6.0, 9.0, 12.0]),
+            "speaker": str(k),
+        }
+        for k in range(12)
+        for i in range(24)
+    ]
+    for weights in ("rare", "uniform"):
+        out = S.greedy(rows, 1800.0, speaker_cap_s=150.0, weights=weights)
+        assert 0 < out["coverage"]["seconds"] <= 1800.0
+    assert S.greedy(rows, 900.0, profile="depth")["coverage"]["rows"] > 0
