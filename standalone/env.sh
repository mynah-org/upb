# Source this file: it loads config/local.env and exports what the standalone launchers need. No default points
# into another project's workspace; a missing variable is an error, not a fallback.
UPB_REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
if [[ ! -f "$UPB_REPO/config/local.env" ]]; then echo "config/local.env is missing: copy config/standalone.env.example and edit it" >&2; return 2 2>/dev/null || exit 2; fi
set -a; . "$UPB_REPO/config/local.env"; set +a
for v in UPB_PY UPB_RUNTIME UPB_FOUNDATION UPB_HF_HOME UPB_POCKET_ROOT UPB_PHONEME_ROOT UPB_STAGE UPB_STIT_HISTORICAL UPB_MIN_FREE_GB; do
  if [[ -z "${!v:-}" ]]; then echo "config/local.env does not set $v" >&2; return 2 2>/dev/null || exit 2; fi
done
export UPB_REPO UPB_CPE_ROOT="$UPB_REPO/runtime/cpe" HF_HOME="$UPB_HF_HOME" PYTHONDONTWRITEBYTECODE=1
upb_need_free() { local free; free=$(df --output=avail -BG "$UPB_RUNTIME" | tail -1 | tr -dc 0-9)
  if (( free < UPB_MIN_FREE_GB + ${1:-0} )); then echo "free space ${free} GB is under the ${UPB_MIN_FREE_GB} GB line plus ${1:-0} GB needed" >&2; return 5; fi; }
upb_commit() { git -C "$UPB_REPO" rev-parse HEAD; }
upb_clean() { [[ -z "$(git -C "$UPB_REPO" status --porcelain --untracked-files=no)" ]]; }
