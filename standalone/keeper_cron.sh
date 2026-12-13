#!/bin/bash
# Cron entry of the keeper (standalone/keeper.py) for one queue. Everything cron does not give is set HERE, so the
# crontab needs no SHELL= or PATH= line (which would change the other jobs of the same crontab):
#   */10 * * * * /bin/bash /ABSOLUTE/PATH/TO/standalone/keeper_cron.sh [--dry-run] [NAME] # upb-keeper-standalone
# usage: keeper_cron.sh [--dry-run] [NAME=standalone]     (--dry-run in any position; anything else is refused)
# Output: one dated line per round in <runtime>/worker/<NAME>/keeper_cron.log. When the wrapper itself cannot run
# (a bad argument, env.sh failing, no runtime directory) it writes the reason to the FALLBACK log
# ${TMPDIR:-/tmp}/upb-keeper-cron.<user>.<NAME>.log — outside the checkout, created only on such an error — and
# exits 1. The same when the keeper itself exits non-zero (it exits 0 whenever it reaches a decision): a keeper that
# cannot run must not be silent. Nothing is ever started on an error.
set -u
export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin LANG=C.UTF-8
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
DRY=(); NAME=""; BAD=""
for a in "$@"; do
  if [[ "$a" == --dry-run ]]; then DRY=(--dry-run)
  elif [[ -z "$NAME" && "$a" =~ ^[A-Za-z0-9][A-Za-z0-9_-]*$ ]]; then NAME=$a      # no dot: tmux reads it as window.pane in a target
  else BAD="$BAD '$a'"; fi
done
FALLBACK="${TMPDIR:-/tmp}/upb-keeper-cron.$(id -un).${NAME:-standalone}.log"
die() { echo "$(date -u +%FT%TZ) attention: $*" >> "$FALLBACK"; exit 1; }
[[ -z "$BAD" ]] || die "arguments not understood:$BAD (usage: keeper_cron.sh [--dry-run] [NAME])"
NAME=${NAME:-standalone}
ERR=$( { set +u; . "$HERE/env.sh"; } 2>&1 > /dev/null ) || die "env.sh failed: $ERR"
set +u; . "$HERE/env.sh" > /dev/null 2>&1 || die "env.sh failed"; set -u
RT="$UPB_RUNTIME/worker/$NAME"
[[ -d "$RT" ]] || die "$RT does not exist"
{ cd "$UPB_REPO" && "$UPB_PY" standalone/keeper.py --queue "$UPB_RUNTIME/queues/$NAME.json" --runtime "$RT" --name "$NAME" \
    --machine-stop "$UPB_RUNTIME/KEEPER_STOP" ${DRY[@]+"${DRY[@]}"}; } >> "$RT/keeper_cron.log" 2>&1 \
  || die "the keeper did not run to a decision (exit $?; python, checkout, queue file or log not usable): see $RT/keeper_cron.log"
