#!/bin/bash
# Record-verbatim preflight + exposure runs for SEQSTEP4AR draft (dgx2).
# Adapted from reviews/20261218_trim25prep/run_preflights.sh. Writes only
# under ~/upb-runtime/staging-step4/. All Python via ~/fable-upb-staging/cpu.sh.
set -u
cd "$HOME/upb-runtime/staging-step4prep2" || exit 9
DRAFT="$HOME/upb-runtime/staging-step4prep2/SEQSTEP4AR_ENTRIES_V2_20261219.json"
RUN_SHA=$(sha256sum "$HOME/upb/standalone/run_train.sh" | awk '{print $1}')
echo "run_train_sha256_from_worker_sha256sum=$RUN_SHA"

cp "$HOME/upb-runtime/queues/standalone.json" queue_snapshot.json
{
  echo "CMD: cp ~/upb-runtime/queues/standalone.json ~/upb-runtime/staging-step4prep2/queue_snapshot.json"
  date -u
  sha256sum queue_snapshot.json
} > queue_check.txt 2>&1
~/fable-upb-staging/cpu.sh "$HOME/upb-runtime/staging-step4prep2/queue_snapshot_stats.py" \
  "$HOME/upb-runtime/staging-step4prep2/queue_snapshot.json" "$DRAFT" \
  >> queue_check.txt 2>&1
echo "queue_check done"

{
  echo "CMD: ~/fable-upb-staging/cpu.sh ~/upb/experiments/nc1/entry_preflight.py $DRAFT --queue $HOME/upb-runtime/staging-step4prep2/queue_snapshot.json --home /home/gabriele"
  date -u
  ~/fable-upb-staging/cpu.sh ~/upb/experiments/nc1/entry_preflight.py "$DRAFT" \
    --queue "$HOME/upb-runtime/staging-step4prep2/queue_snapshot.json" --home /home/gabriele 2>&1
  echo "EXIT=$?"
} > preflight_plain.txt 2>&1
echo "plain done"

{
  echo "CMD: ~/fable-upb-staging/cpu.sh ~/upb/experiments/nc1/entry_preflight.py $DRAFT --queue $HOME/upb-runtime/staging-step4prep2/queue_snapshot.json --home /home/gabriele --acquire3 ~/upb/upbn/acquire3.py --run-train-script ~/upb/standalone/run_train.sh --expected-run-train-sha256 $RUN_SHA"
  date -u
  ~/fable-upb-staging/cpu.sh ~/upb/experiments/nc1/entry_preflight.py "$DRAFT" \
    --queue "$HOME/upb-runtime/staging-step4prep2/queue_snapshot.json" --home /home/gabriele \
    --acquire3 ~/upb/upbn/acquire3.py --run-train-script ~/upb/standalone/run_train.sh \
    --expected-run-train-sha256 "$RUN_SHA" 2>&1
  echo "EXIT=$?"
} > preflight_exposure.txt 2>&1
echo "exposure-wired done"

(
  . ~/upb/standalone/env.sh
  {
    echo "CMD: ~/fable-upb-staging/cpu.sh ~/upb/experiments/r9/exposure_contract.py --entry $DRAFT --acquire3 ~/upb/upbn/acquire3.py --run-train-script ~/upb/standalone/run_train.sh --expected-run-train-sha256 $RUN_SHA --stage $UPB_STAGE --home /home/gabriele"
    date -u
    ~/fable-upb-staging/cpu.sh ~/upb/experiments/r9/exposure_contract.py \
      --entry "$DRAFT" --acquire3 ~/upb/upbn/acquire3.py \
      --run-train-script ~/upb/standalone/run_train.sh \
      --expected-run-train-sha256 "$RUN_SHA" --stage "$UPB_STAGE" --home /home/gabriele 2>&1
    echo "EXIT=$?"
  } > exposure_cli.txt 2>&1
)
echo "exposure done"

sed 's#staging-step4/replay_pvdeespt_trim.jsonl#staging-step4/nope_missing.jsonl#' \
  "$DRAFT" > entries_negctrl.json
{
  echo "NEGATIVE CONTROL (exposure-wired preflight must FAIL on missing replay manifest)"
  echo "CMD: ~/fable-upb-staging/cpu.sh ~/upb/experiments/nc1/entry_preflight.py entries_negctrl.json --queue queue_snapshot.json --home /home/gabriele --acquire3 ~/upb/upbn/acquire3.py --run-train-script ~/upb/standalone/run_train.sh --expected-run-train-sha256 $RUN_SHA"
  date -u
  ~/fable-upb-staging/cpu.sh ~/upb/experiments/nc1/entry_preflight.py \
    "$HOME/upb-runtime/staging-step4prep2/entries_negctrl.json" \
    --queue "$HOME/upb-runtime/staging-step4prep2/queue_snapshot.json" --home /home/gabriele \
    --acquire3 ~/upb/upbn/acquire3.py --run-train-script ~/upb/standalone/run_train.sh \
    --expected-run-train-sha256 "$RUN_SHA" 2>&1
  echo "EXIT=$?"
} > preflight_negctrl.txt 2>&1
echo "negctrl done"
sha256sum queue_snapshot.json "$DRAFT"
echo "ALL_PREFLIGHTS_DONE"
