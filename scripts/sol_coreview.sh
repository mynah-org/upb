#!/bin/bash
# Focused independent co-research review by Codex Sol (read-only outside its dir, no network).
# usage: scripts/sol_coreview.sh REVIEW_DIR   (REVIEW_DIR must contain PROMPT.md and evidence/; outputs go there)
set -e
D=$(cd "$1" && pwd); [ -f "$D/PROMPT.md" ] || { echo "no PROMPT.md in $D"; exit 1; }
mkdir -p "$D/out"
cd "$D/out" && codex exec -m gpt-6.2-sol -c model_reasoning_effort="xhigh" -c sandbox_workspace_write.network_access=false \
  -s workspace-write -C "$D/out" --skip-git-repo-check -o "$D/out/LAST_MESSAGE.md" - < "$D/PROMPT.md" > "$D/out/codex_run.log" 2>&1
echo "exit=$?"
