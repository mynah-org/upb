#!/bin/bash
# contrast-validate every Kabyle probe pair on held-out speakers (tokens from kab_probe.py). CPU, read-only on data.
# usage: kab_validate.sh PROBE_DIR
set -u
D=${1:?probe dir}; O=$D/validate; mkdir -p "$O"
for f in "$D"/tokens_*.jsonl; do
  p=$(basename "$f" .jsonl); p=${p#tokens_}; pair=${p/_/|}
  "$HOME/fable-upb-staging/cpu.sh" "$HOME/stit-integration/stit_cli.py" contrast-validate "$f" \
    --evaluator kab_hidden_state_L12_W0 --measure lda_score --lang kab --feature "kab:$pair" \
    --config-selected-on prespecified --source "CV17 kab test split (held-out speakers and sentences)" \
    --registry-out "$O/registry_$p.json" --out "$O/report_$p.json" > "$O/report_$p.txt" 2>&1
  echo "$pair rc=$?"; tail -12 "$O/report_$p.txt"
done
