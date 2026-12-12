# Sourced by collect.sh and preserve_score.sh (needs X = the cycle's runtime directory and UPB_PEER_SSH).
# upb_fetch ARM NAME   bring $X/ARM/NAME (a finished generation directory: it holds results.json) from the peer.
#   returns 0 = present here (already, or fetched now), 1 = the peer does not have it (yet), 2 = error
# The transfer goes into a temporary directory beside the destination and is moved into place only when (a) both
# ends of the pipe succeeded, (b) the tree holds regular files and directories only, and (c) the list of files with
# the SHA-256 of each one equals the list computed on the peer. The verified list is kept beside the directory
# (NAME.fetch_manifest.sha256). Anything else is an error: the partial directory is set aside as
# .fetch_failed_NAME.<time>.<pid>.<id> and nothing is published. A peer that cannot be reached is an error, not
# "not ready".
# Third review (2026-12-13): the earlier byte total went through awk's default number format, and under `set -e` a
# failed pipe ended the caller before the partial directory was set aside. Fourth review: two calls for the same
# directory could nest one copy inside the other (the move is now a rename(2), which fails on an existing
# non-empty directory; the copy that lost is kept as .fetch_duplicate_*); links and special files were neither
# compared nor safe (refused); a file name sha256sum has to escape (backslash, newline) is refused, not skipped.
# Adversarial review of 2026-12-13: a directory already here with a results.json was taken as verified. It now is
# only if it still equals its verified list; without a list the peer is asked (generated here = the peer lacks it).
# No step can end a caller that runs with errexit, nounset or pipefail: every command that may fail is the
# condition of an `if` or the left side of `||`, and no variable is read unset.
upb_fetch_sums() {            # DIR -> sorted "sha256  ./path" lines of every file under DIR, then a marker line
  ( cd "$1" && bash -o pipefail -c 'find . -type f -print0 | LC_ALL=C sort -z | xargs -0 -r sha256sum' && echo UPBSUM-END )
}
upb_fetch_missing() {         # LIST_FILE SUMS_TEXT -> 0 every line of the list is among the sums; 1 some are not (first three printed); 2 error
  local out rc=0
  out=$(grep -aFxv -f <(printf '%s\n' "$2") "$1") || rc=$?      # grep: 0 = lines selected (missing ones), 1 = none, 2 = error
  if [[ "$rc" == 1 ]]; then return 0; fi
  if [[ "$rc" == 0 ]]; then printf '%s\n' "$out" | head -3 | tr '\n' ' '; return 1; fi
  return 2
}
upb_fetch_list_ok() {         # LIST_TEXT -> 0 when it is a usable checksum list: only "sha256  ./path" lines, results.json among them
  local t=$1
  [[ -n "$t" ]] || return 1
  if printf '%s\n' "$t" | grep -aqvE '^[0-9a-f]{64}  \./.+$'; then return 1; fi
  printf '%s\n' "$t" | grep -aqE '^[0-9a-f]{64}  \./results\.json$'
}
upb_fetch_tree_problem() {    # DIR -> prints why a tree is not transferable (links, special files, escaped names), nothing when fine
  local odd esc
  if [[ -L "$1" ]]; then printf '%s' "the directory itself is a link"; return 0; fi      # find would not look inside it
  odd=$(find "$1" -mindepth 1 ! -type f ! -type d -print 2> /dev/null | head -3 | tr '\n' ' ') || odd="(the tree could not be listed)"
  esc=$(find "$1" -mindepth 1 \( -name '*\\*' -o -name '*
*' \) -print 2> /dev/null | head -c 200) || esc="(the tree could not be listed)"
  if [[ -n "$odd" ]]; then printf '%s' "links or special files: $odd"; elif [[ -n "$esc" ]]; then printf '%s' "a file name with a backslash or a newline"; fi
}
upb_fetch() {
  local arm=${1:-} name=${2:-} dst tmp rc ps sums_r sums_l why so odd esc nl nr stamp
  if [[ -z "${X:-}" || -z "${UPB_PEER_SSH:-}" ]]; then echo "fetch error: X and UPB_PEER_SSH must be set" >&2; return 2; fi
  local LC_ALL=C
  so=(-o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=15 -o ServerAliveCountMax=4)
  # names start with a letter or a digit: "..", "." and a leading "-" (an option for tar) are not names
  if ! [[ "$arm" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ && "$name" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]]; then echo "refused: '$arm' / '$name' is not a plain name" >&2; return 2; fi
  dst="$X/$arm/$name"
  local man="$X/$arm/$name.fetch_manifest.sha256" here=0 miss
  if [[ -s "$dst/results.json" ]]; then here=1; fi
  if (( here )) && [[ -s "$man" ]]; then
    # fetched and verified before: every file of its list must still be here with the same checksum (files added
    # here later, e.g. by the scorer, are not part of the transfer)
    sums_l=$(upb_fetch_sums "$dst") || sums_l=""
    if [[ "$sums_l" != *$'\n'UPBSUM-END ]] || ! upb_fetch_list_ok "$(cat "$man")"; then
      echo "fetch error: $arm/$name: its verified list $man is not a usable list, or the directory could not be read" >&2; return 2
    fi
    sums_l=${sums_l%$'\n'UPBSUM-END}                      # the marker is not a file: it must never match a line of the list
    rc=0; miss=$(upb_fetch_missing "$man" "$sums_l") || rc=$?
    if [[ "$rc" == 0 ]]; then return 0; fi
    echo "fetch error: $arm/$name no longer equals its verified list $man (first differences: $miss)" >&2; return 2
  fi
  rc=0; ssh "${so[@]}" "$UPB_PEER_SSH" "test -s ~/upb-runtime/exp/nc1/$arm/$name/results.json" || rc=$?
  if (( here )); then
    # here without a verified list: generated here (the peer does not have it), or a transfer from before the lists
    # existed, or an interrupted one. Only the peer can tell; an unreachable peer is not a yes.
    if [[ "$rc" == 1 ]]; then return 0; fi
    if [[ "$rc" != 0 ]]; then echo "fetch error: $arm/$name is here without a verified list and the peer cannot be asked (ssh exit $rc)" >&2; return 2; fi
    sums_r=$(ssh "${so[@]}" "$UPB_PEER_SSH" "cd ~/upb-runtime/exp/nc1/$arm/$name && bash -o pipefail -c 'find . -type f -print0 | LC_ALL=C sort -z | xargs -0 -r sha256sum' && echo UPBSUM-END") || sums_r=""
    sums_r=$(printf '%s\n' "$sums_r" | grep -aE '^(.?[0-9a-f]{64}  .+|UPBSUM-END)$') || sums_r=""
    sums_l=$(upb_fetch_sums "$dst") || sums_l=""
    if [[ "$sums_r" != *$'\n'UPBSUM-END || "$sums_l" != *$'\n'UPBSUM-END ]]; then echo "fetch error: $arm/$name: the list of checksums could not be computed on one side" >&2; return 2; fi
    sums_r=${sums_r%$'\n'UPBSUM-END}; sums_l=${sums_l%$'\n'UPBSUM-END}
    why=$(upb_fetch_tree_problem "$dst") || true          # the same refusals as for a fresh transfer
    if [[ -n "$why" ]] || ! upb_fetch_list_ok "$sums_r"; then
      echo "fetch error: $arm/$name is here without a verified list and cannot get one (${why:-the list of the peer has a line that is not a plain checksum of a file})" >&2; return 2
    fi
    local pend; if ! pend=$(mktemp "$man.pending.XXXXXX") || ! printf '%s\n' "$sums_r" > "$pend"; then rm -f "${pend:-}"; echo "fetch error: $arm/$name: its list could not be written" >&2; return 2; fi
    rc=0; miss=$(upb_fetch_missing "$pend" "$sums_l") || rc=$?
    if [[ "$rc" != 0 ]]; then rm -f "$pend" || true; echo "fetch error: $arm/$name is here but differs from the peer's (first differences: $(printf '%s' "$miss" | tr '\n' ' ')); it is left in place: set it aside by hand and fetch again" >&2; return 2; fi
    if ! mv "$pend" "$man"; then rm -f "$pend" || true; echo "fetch error: $arm/$name equals the peer's but its list could not be written" >&2; return 2; fi
    return 0
  fi
  if [[ "$rc" == 1 ]]; then return 1; fi
  if [[ "$rc" != 0 ]]; then echo "fetch error: the peer could not be asked about $arm/$name (ssh exit $rc)" >&2; return 2; fi
  if ! mkdir -p "$X/$arm" || ! tmp=$(mktemp -d "$X/$arm/.fetch_$name.XXXXXX"); then echo "fetch error: no temporary directory under $X/$arm" >&2; return 2; fi
  stamp="$(date -u +%Y%m%dT%H%M%SZ).$$.${tmp##*.}"; why=""; nl="?"; nr="?"
  if ssh "${so[@]}" "$UPB_PEER_SSH" "cd ~/upb-runtime/exp/nc1/$arm && tar cf - -- $name" | tar xf - -C "$tmp"; then ps=("${PIPESTATUS[@]}"); else ps=("${PIPESTATUS[@]}"); fi
  odd=$(find "$tmp" -mindepth 1 ! -type f ! -type d -print 2> /dev/null | head -3 | tr '\n' ' ') || odd="(the transferred tree could not be listed)"
  esc=$(find "$tmp" -mindepth 1 \( -name '*\\*' -o -name '*
*' \) -print 2> /dev/null | head -c 200) || esc="(the transferred tree could not be listed)"
  if [[ "${ps[0]}" != 0 || "${ps[1]}" != 0 ]]; then why="the transfer did not complete (ssh exit ${ps[0]}, tar exit ${ps[1]})"
  elif [[ -n "$odd" ]]; then why="links or special files are not transferable: $odd"
  elif [[ -n "$esc" ]]; then why="a file name with a backslash or a newline is not transferable"
  elif [[ ! -s "$tmp/$name/results.json" ]]; then why="the transferred directory has no results.json"
  else
    sums_r=$(ssh "${so[@]}" "$UPB_PEER_SSH" "cd ~/upb-runtime/exp/nc1/$arm/$name && bash -o pipefail -c 'find . -type f -print0 | LC_ALL=C sort -z | xargs -0 -r sha256sum' && echo UPBSUM-END") || sums_r=""
    sums_l=$(upb_fetch_sums "$tmp/$name") || sums_l=""
    # only checksum lines and the marker count (a login banner is not part of the list); the marker proves the list is whole
    sums_r=$(printf '%s\n' "$sums_r" | grep -aE '^(.?[0-9a-f]{64}  .+|UPBSUM-END)$') || sums_r=""
    nl=$(printf '%s\n' "$sums_l" | grep -ac '^[0-9a-f]') || true
    nr=$(printf '%s\n' "$sums_r" | grep -ac '^[0-9a-f]') || true
    if [[ "$sums_r" != *$'\n'UPBSUM-END || "$sums_l" != *$'\n'UPBSUM-END ]]; then why="the list of checksums could not be computed on one side"
    elif printf '%s\n' "$sums_l" "$sums_r" | grep -aqv -e '^[0-9a-f]' -e '^UPBSUM-END$'; then why="a file name that sha256sum has to escape (backslash, newline) is not transferable"
    elif [[ "$sums_r" != "$sums_l" ]]; then why="files or checksums differ from the peer's (${nl:-?} files here, ${nr:-?} on the peer)"
    fi
  fi
  if [[ -z "$why" ]]; then
    if [[ -s "$dst/results.json" ]]; then                     # another call published it meanwhile: this copy is kept aside, never merged
      mv "$tmp" "$X/$arm/.fetch_duplicate_$name.$stamp" || true; return 0
    fi
    if [[ -e "$dst" || -L "$dst" ]] && ! mv "$dst" "$dst.partial_$stamp"; then why="an unfinished $dst could not be set aside"
    elif ! printf '%s\n' "$sums_l" | grep -av '^UPBSUM-END$' > "$X/$arm/$name.fetch_manifest.sha256.pending.$stamp"; then why="the manifest could not be written"
    # rename(2) fails when the destination exists and is not empty: a concurrent call is never nested inside it
    elif ! "${UPB_PY:-python3}" -c 'import os, sys; os.rename(sys.argv[1], sys.argv[2])' "$tmp/$name" "$dst" 2> /dev/null; then
      rm -f "$X/$arm/$name.fetch_manifest.sha256.pending.$stamp" || true
      if [[ -s "$dst/results.json" ]]; then mv "$tmp" "$X/$arm/.fetch_duplicate_$name.$stamp" || true; return 0; fi
      why="the verified directory could not be moved into place"
    elif ! mv "$X/$arm/$name.fetch_manifest.sha256.pending.$stamp" "$X/$arm/$name.fetch_manifest.sha256"; then
      echo "fetch error: $arm/$name is in place but its manifest could not be written" >&2; rmdir "$tmp" || true; return 2
    else
      rmdir "$tmp" || true
      echo "fetched $arm $name (${nl:-?} files, checksums equal to the peer's)" || true
      return 0
    fi
  fi
  echo "fetch error: $arm/$name: $why" >&2 || true
  mv "$tmp" "$X/$arm/.fetch_failed_$name.$stamp" || true
  return 2
}
