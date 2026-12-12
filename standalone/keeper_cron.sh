#!/bin/bash
# Cron entry of the keeper (standalone/keeper.py) for one queue. Everything cron does not give is set HERE, so the
# crontab needs no SHELL= or PATH= line (which would change the other jobs of the same crontab):
#   */10 * * * * /bin/bash /ABSOLUTE/PATH/TO/standalone/keeper_cron.sh [--dry-run] # upb-keeper-standalone
# All output, including a failure of env.sh itself, goes to <checkout>/../keeper_cron.<name>.log when the runtime
# is not known yet, and to <runtime>/worker/<name>/keeper_cron.log once it is. usage: keeper_cron.sh [--dry-run] [NAME=standalone]
export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin LANG=C.UTF-8
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
DRY=(); if [[ "${1:-}" == --dry-run ]]; then DRY=(--dry-run); shift; fi
NAME=${1:-standalone}
if ! . "$HERE/env.sh" >> "$HERE/../keeper_cron.$NAME.log" 2>&1; then echo "$(date -u +%FT%TZ) attention: env.sh failed" >> "$HERE/../keeper_cron.$NAME.log"; exit 0; fi
RT="$UPB_RUNTIME/worker/$NAME"
if [[ ! -d "$RT" ]]; then echo "$(date -u +%FT%TZ) attention: $RT does not exist" >> "$HERE/../keeper_cron.$NAME.log"; exit 0; fi
cd "$UPB_REPO" && "$UPB_PY" standalone/keeper.py --queue "$UPB_RUNTIME/queues/$NAME.json" --runtime "$RT" --name "$NAME" \
  --machine-stop "$UPB_RUNTIME/KEEPER_STOP" "${DRY[@]}" >> "$RT/keeper_cron.log" 2>&1
