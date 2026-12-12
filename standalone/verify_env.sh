#!/usr/bin/env bash
# The UPB environment and foundation are hard links to files that another environment and a hub cache also name. A
# package upgrade there replaces files (new inodes) and does not touch UPB's; a write IN PLACE through the other name
# would. This check detects it: `record` hashes every file of the environment once; `check` recomputes and compares
# (about 6 GiB read), and verifies the foundation against its recorded hashes. Run `check` before a campaign and
# after anything was installed or changed in the environment the links came from.
# usage: verify_env.sh record|check
set -euo pipefail
. "$(dirname "$0")/env.sh"
ENVDIR=$(dirname "$(dirname "$UPB_PY")"); M="$ENVDIR/ENV_SHA256SUMS"
case ${1:?record or check} in
  record) test ! -e "$M"; ( cd "$ENVDIR" && find lib -type f ! -name '*.pyc' -print0 | sort -z | xargs -0 sha256sum > "$M.tmp" && mv "$M.tmp" "$M" ); echo "recorded $(wc -l < "$M") files" ;;
  check)  ( cd "$ENVDIR" && sha256sum -c --quiet "$M" ) && echo "environment: $(wc -l < "$M") files unchanged"
          ( cd "$UPB_FOUNDATION" && sha256sum -c --quiet SHA256SUMS ) && echo "foundation: unchanged" ;;
esac
