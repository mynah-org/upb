#!/usr/bin/env bash
# Copy the gap-cycle code to its OWN staging directory on a worker (never into the campaign's tree). From the Mac,
# in research/upb:  bash experiments/r9/next/validation/stage.sh dgx
# The directory must not exist (one staging = one revision; the commit is recorded in REVISION).
set -euo pipefail
h=${1:?worker}
G=fable-upb-staging/gap_cycle_20261211
ssh "$h" "test ! -e ~/$G" || { echo "~/$G exists on $h"; exit 6; }
git diff --quiet HEAD -- experiments/r9/next upbn tests || { echo "uncommitted changes in the staged paths"; exit 4; }
ssh "$h" "mkdir -p ~/$G/experiments/r9/next ~/$G/experiments/r9/acq/xz ~/$G/tests ~/$G/upbn"
rsync -a --exclude __pycache__ experiments/r9/next/ "${h}:$G/experiments/r9/next/"
rsync -a --exclude __pycache__ upbn/ "${h}:$G/upbn/"
rsync -a experiments/r9/acq/xz/build_xz_panel2.py "${h}:$G/experiments/r9/acq/xz/"
rsync -a tests/test_intervene_spec.py tests/test_intervene_torch.py tests/test_eos_replay.py tests/test_identity.py tests/test_holdouts.py \
  tests/test_access_gate.py tests/test_shuffle_audit.py tests/test_validation_compare.py tests/test_derive_proof.py \
  tests/test_relational_shuffle.py tests/test_exposure_audit2.py tests/test_unshared_modifier.py tests/test_eos_fit_adapter.py tests/test_unk_drift.py "${h}:$G/tests/"
git rev-parse HEAD | ssh "$h" "cat > ~/$G/REVISION"
ssh "$h" "cd ~/$G && find . -type f | sort | xargs sha256sum > SOURCES.sha256 && wc -l SOURCES.sha256 && cat REVISION"
