#!/usr/bin/env bash
# Generation with a pinned evaluator and encoder source. Historical R9/R10
# checkpoints use evaluator 0e369e6 and encoder source e58f996.
# usage: run_generate.sh OUT_DIR CHECKPOINT PANEL.jsonl CFG [evaluator options...]
set -euo pipefail
. "$(dirname "$0")/env.sh"
OUT=${1:?}; CKPT=${2:?}; PAN=${3:?}; CFG=${4:?}; shift 4
. "$UPB_REPO/standalone/guards.sh"
test -s "$CKPT"; test -s "$PAN"; test ! -e "$OUT/results.json"
upb_guard_budget "$(dirname "$OUT")/guards_$(basename "$OUT")" || exit 4

REV_REF=${UPB_EVAL_UPBN_REV:-e58f996}; EVAL_REF=${UPB_EVAL_NATIVE_REV:-0e369e6}
REV=$(git -C "$UPB_REPO" rev-parse --verify "${REV_REF}^{commit}")
EVAL_REV=$(git -C "$UPB_REPO" rev-parse --verify "${EVAL_REF}^{commit}")
DEFAULT_EVAL=$(git -C "$UPB_REPO" rev-parse --verify "0e369e6^{commit}")
EXPECTED_EVAL_SHA=${UPB_EVAL_NATIVE_SHA256:-e110835478202977f46a3df0de145ed0c021c6de0fe2dcd6cd17cccdbb4ed52f}
[[ "$EXPECTED_EVAL_SHA" =~ ^[0-9a-fA-F]{64}$ ]] || {
  echo "refused: UPB_EVAL_NATIVE_SHA256 must be a 64-digit hexadecimal SHA-256" >&2; exit 4;
}
[[ "$EVAL_REV" == "$DEFAULT_EVAL" || -n "${UPB_EVAL_NATIVE_SHA256:-}" ]] || {
  echo "refused: a non-default evaluator revision requires UPB_EVAL_NATIVE_SHA256" >&2; exit 4;
}
B="$UPB_RUNTIME/pinned/eval_${EVAL_REV}_upbn_$REV"; EVAL="$B/eval_upb_native.py"
UPBN_LIST=$(git -C "$UPB_REPO" ls-tree -r --name-only "$REV" -- upbn/ | LC_ALL=C sort | awk '$0 ~ /\.py$/ {print}')
[[ -n "$UPBN_LIST" ]] || { echo "refused: pinned revision contains no Python encoder files" >&2; exit 4; }
mapfile -t UPBN_FILES <<< "$UPBN_LIST"

bundle_file_set_valid() {
  local root=$1
  if (cd "$root" && find upbn -type l -name '*.py' -print -quit | grep -q .); then return 1; fi
  ( cd "$root" && awk '{print $2}' SHA256SUMS | LC_ALL=C sort ) |
    cmp -s - <(printf '%s\n' eval_upb_native.py "${UPBN_FILES[@]}" | LC_ALL=C sort) || return 1
  ( cd "$root" && find upbn -type f -name '*.py' -printf '%p\n' | LC_ALL=C sort ) |
    cmp -s - <(printf '%s\n' "${UPBN_FILES[@]}" | LC_ALL=C sort) || return 1
}
bundle_valid() {
  [[ -s "$B/.complete" && -s "$B/SHA256SUMS" ]] || return 1
  grep -Fqx "complete evaluator=$EVAL_REV upbn=$REV" "$B/.complete" || return 1
  printf '%s  %s\n' "$EXPECTED_EVAL_SHA" "$B/eval_upb_native.py" | sha256sum -c --quiet || return 1
  ( cd "$B" && sha256sum -c --quiet SHA256SUMS ) || return 1
  bundle_file_set_valid "$B"
}

bundle_content_valid() {
  local root=$1 f want got
  for f in "${UPBN_FILES[@]}"; do
    want=$(git -C "$UPB_REPO" show "$REV:$f" | sha256sum | awk '{print $1}')
    got=$(sha256sum "$root/$f" | awk '{print $1}')
    [[ "$want" == "$got" ]] || return 1
  done
}

command -v flock >/dev/null 2>&1 || { echo "refused: flock is required for pinned bundle materialisation" >&2; exit 4; }
mkdir -p "$(dirname "$B")"
exec {LOCK_FD}>"$B.lock"
flock "$LOCK_FD"
TMP=
cleanup_tmp() {
  if [[ -n "$TMP" && ( -e "$TMP" || -L "$TMP" ) ]]; then
    mv -T "$TMP" "${TMP}.failed.$(date -u +%Y%m%dT%H%M%SZ).$$.${RANDOM}" || true
  fi
}
on_signal() { local rc=$1; cleanup_tmp; exit "$rc"; }
trap cleanup_tmp EXIT
trap 'on_signal 130' INT
trap 'on_signal 143' TERM
if ! bundle_valid; then
  TMP="$B.tmp.$$.${RANDOM}"
  [[ ! -e "$TMP" && ! -L "$TMP" ]] || { echo "refused: temporary evaluator bundle already exists: $TMP" >&2; exit 4; }
  mkdir -p "$TMP/upbn"
  git -C "$UPB_REPO" show "$EVAL_REV:scripts/eval_upb_native.py" > "$TMP/eval_upb_native.py"
  printf '%s  %s\n' "$EXPECTED_EVAL_SHA" "$TMP/eval_upb_native.py" | sha256sum -c --quiet
  for f in "${UPBN_FILES[@]}"; do
    mkdir -p "$TMP/$(dirname "$f")"
    git -C "$UPB_REPO" show "$REV:$f" > "$TMP/$f"
  done
  (
    cd "$TMP"
    sha256sum eval_upb_native.py "${UPBN_FILES[@]}" > SHA256SUMS
    sha256sum -c --quiet SHA256SUMS
    printf 'complete evaluator=%s upbn=%s\n' "$EVAL_REV" "$REV" > .complete
  )
  bundle_file_set_valid "$TMP" && bundle_content_valid "$TMP" || { echo "refused: materialised evaluator bundle failed content verification" >&2; exit 4; }
  if [[ -e "$B" || -L "$B" ]]; then
    mv -T "$B" "${B}.invalid.$(date -u +%Y%m%dT%H%M%SZ).$$.${RANDOM}"
  fi
  mv -T "$TMP" "$B"
  TMP=
fi
bundle_valid && bundle_content_valid "$B" || { echo "refused: pinned evaluator bundle failed final verification" >&2; exit 4; }
flock -u "$LOCK_FD"
exec {LOCK_FD}>&-
trap - EXIT INT TERM

LANGS=${UPB_GENERATE_LANGUAGES-kab}; LANGS_RECORD=$LANGS
EVAL_ARGS=("$@"); LANG_OVERRIDE=0
for ((i=0; i<${#EVAL_ARGS[@]}; i++)); do
  case "${EVAL_ARGS[i]}" in
    --languages)
      ((i+1 < ${#EVAL_ARGS[@]})) || { echo "refused: --languages has no value" >&2; exit 4; }
      LANGS_RECORD=${EVAL_ARGS[i+1]}; LANG_OVERRIDE=1; i=$((i + 1)) ;;
    --languages=*) LANGS_RECORD=${EVAL_ARGS[i]#--languages=}; LANG_OVERRIDE=1 ;;
  esac
done
if (( ! LANG_OVERRIDE )); then EVAL_ARGS+=(--languages "$LANGS"); fi
[[ -n "$LANGS_RECORD" ]] || LANGS_RECORD='<all>'
mkdir -p "$OUT"

PROV_TMP="$OUT/standalone_provenance.txt.tmp.$$.${RANDOM}"
{
  printf 'commit %s\n' "$(upb_commit)"
  printf 'evaluator_rev %s (from %s)\n' "$EVAL_REV" "$EVAL_REF"
  printf 'upbn_rev %s (resolved %s)\n' "$REV_REF" "$REV"
  printf 'languages %s\n' "$LANGS_RECORD"
  sha256sum "$EVAL" "${UPBN_FILES[@]/#/$B/}" "$PAN" "$CKPT"
} > "$PROV_TMP"
mv -T "$PROV_TMP" "$OUT/standalone_provenance.txt"

"$UPB_PY" "$EVAL" --checkpoint "$CKPT" --model-dir "$UPB_FOUNDATION" --cpe-root "$UPB_CPE_ROOT" \
  --pocket-root "$UPB_POCKET_ROOT" --phoneme-root "$UPB_PHONEME_ROOT" --manifest "$PAN" --out "$OUT" \
  --seed 11 --cfg "$CFG" --lang-mode true --unknown-language null --min-seconds 0 --max-seconds 30 \
  --per-language 100000 "${EVAL_ARGS[@]}"
