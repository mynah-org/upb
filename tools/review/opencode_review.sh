#!/usr/bin/env bash
# Read-only review through OpenCode (any model it serves). usage: opencode_review.sh WORKSPACE PROMPT.md OUT_PREFIX
# WORKSPACE: an exported copy of the files under review (never a live checkout). The deny rules below are written
# into it, and the workspace is hashed before and after: a changed tree makes the run fail.
set -uo pipefail
WS=${1:?}; PROMPT=${2:?}; OUT=${3:?}; MODEL=${REVIEW_MODEL:?set REVIEW_MODEL to provider/model#variant (see docs/agent-workflow.md)}
[[ -d "$WS" && ! -e "$WS/.git" ]] || { echo "workspace must be an exported copy, not a git checkout" >&2; exit 2; }
cat > "$WS/opencode.json" <<'J'
{"$schema": "https://opencode.ai/config.json", "share": "disabled",
 "permission": {"*": "deny", "read": "allow", "glob": "allow", "grep": "allow", "list": "allow", "edit": "deny", "write": "deny", "bash": "deny", "shell": "deny", "webfetch": "deny", "task": "deny", "external_directory": "deny"}}
J
h() { (cd "$WS" && find . -type f -print0 | sort -z | xargs -0 shasum -a 256 | shasum -a 256 | cut -d' ' -f1); }
B=$(h)
(cd "$WS" && opencode run --standalone --archived --format json --thinking --model "$MODEL" "$(cat "$PROMPT")") > "$OUT.jsonl" 2> "$OUT.err"; RC=$?
A=$(h)
python3 - "$OUT.jsonl" "$OUT.md" <<'P'
import json, sys
txt, tools = [], []
for l in open(sys.argv[1], errors="ignore"):
    try: d = json.loads(l)
    except Exception: continue
    p = d.get("part", {})
    if d.get("type") == "text": txt.append(p.get("text", ""))
    elif d.get("type") in ("tool_use", "tool"): tools.append(p.get("tool"))
open(sys.argv[2], "w").write("\n\n".join(txt))
bad = sorted({t for t in tools if t not in ("read", "glob", "grep", "list")})
print("tools used:", {t: tools.count(t) for t in set(tools)}, "| not read-only:", bad)
sys.exit(3 if bad else 0)
P
TR=$?
[[ "$A" == "$B" ]] || { echo "WORKSPACE CHANGED: review rejected" >&2; exit 4; }
echo "rc=$RC tools_rc=$TR workspace unchanged ($A)"; exit $(( RC ? RC : TR ))
