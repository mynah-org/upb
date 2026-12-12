# Sourced by collect.sh and preserve_score.sh (needs X = the cycle's runtime directory and UPB_PEER_SSH).
# upb_fetch ARM NAME   bring $X/ARM/NAME (a finished generation directory: it holds results.json) from the peer.
#   returns 0 = present here (already, or fetched now), 1 = the peer does not have it (yet), 2 = error
# The transfer goes into a temporary directory beside the destination and is moved into place only when (a) both
# ends of the pipe succeeded and (b) the list of files with the SHA-256 of each one equals the list computed on the
# peer. The verified list is kept beside the directory (NAME.fetch_manifest.sha256). Anything else is an error: the
# partial directory is set aside as .fetch_failed_NAME.<time>.<pid> and nothing is published. A peer that cannot be
# reached is an error, not "not ready". Third independent review (2026-12-13): the earlier byte total went through
# awk's default number format (six significant digits on some awks), and under `set -e` a failed pipe ended the
# caller before the partial directory was set aside. No step below can end a caller that runs with errexit or
# pipefail: every command that may fail is the condition of an `if` or the left side of `||`.
upb_fetch_sums() {            # DIR -> sorted "sha256  ./path" lines of every file under DIR, then a marker line
  ( cd "$1" && bash -o pipefail -c 'find . -type f -print0 | LC_ALL=C sort -z | xargs -0 -r sha256sum' && echo UPBSUM-END )
}
upb_fetch() {
  local arm=$1 name=$2 dst tmp rc ps sums_r sums_l why so
  so=(-o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=15 -o ServerAliveCountMax=4)
  # names start with a letter or a digit: "..", "." and a leading "-" (an option for tar) are not names
  if ! [[ "$arm" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ && "$name" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]]; then echo "refused: '$arm' / '$name' is not a plain name" >&2; return 2; fi
  dst="$X/$arm/$name"
  if [[ -s "$dst/results.json" ]]; then return 0; fi
  rc=0; ssh "${so[@]}" "$UPB_PEER_SSH" "test -s ~/upb-runtime/exp/nc1/$arm/$name/results.json" || rc=$?
  if [[ "$rc" == 1 ]]; then return 1; fi
  if [[ "$rc" != 0 ]]; then echo "fetch error: the peer could not be asked about $arm/$name (ssh exit $rc)" >&2; return 2; fi
  if ! mkdir -p "$X/$arm" || ! tmp=$(mktemp -d "$X/$arm/.fetch_$name.XXXXXX"); then echo "fetch error: no temporary directory under $X/$arm" >&2; return 2; fi
  why=""
  if ssh "${so[@]}" "$UPB_PEER_SSH" "cd ~/upb-runtime/exp/nc1/$arm && tar cf - -- $name" | tar xf - -C "$tmp"; then ps=("${PIPESTATUS[@]}"); else ps=("${PIPESTATUS[@]}"); fi
  if [[ "${ps[0]}" != 0 || "${ps[1]}" != 0 ]]; then why="the transfer did not complete (ssh exit ${ps[0]}, tar exit ${ps[1]})"
  elif [[ ! -s "$tmp/$name/results.json" ]]; then why="the transferred directory has no results.json"
  else
    sums_r=$(ssh "${so[@]}" "$UPB_PEER_SSH" "cd ~/upb-runtime/exp/nc1/$arm/$name && bash -o pipefail -c 'find . -type f -print0 | LC_ALL=C sort -z | xargs -0 -r sha256sum' && echo UPBSUM-END") || sums_r=""
    sums_l=$(upb_fetch_sums "$tmp/$name") || sums_l=""
    # only checksum lines and the marker count (a login banner is not part of the list); the marker proves the list is whole
    sums_r=$(printf '%s\n' "$sums_r" | grep -E '^([0-9a-f]{64}  \./.+|UPBSUM-END)$') || sums_r=""
    if [[ "$sums_r" != *$'\n'UPBSUM-END || "$sums_l" != *$'\n'UPBSUM-END ]]; then why="the list of checksums could not be computed on one side"
    elif [[ "$sums_r" != "$sums_l" ]]; then why="files or checksums differ from the peer's ($(printf '%s\n' "$sums_l" | grep -c '^[0-9a-f]') files here, $(printf '%s\n' "$sums_r" | grep -c '^[0-9a-f]') on the peer)"
    fi
  fi
  if [[ -z "$why" ]]; then
    if [[ -e "$dst" ]] && ! mv "$dst" "$dst.partial_$(date -u +%Y%m%dT%H%M%SZ).$$"; then why="an unfinished $dst could not be set aside"
    elif ! printf '%s\n' "$sums_l" | grep -v '^UPBSUM-END$' > "$tmp/manifest.sha256"; then why="the manifest could not be written"
    elif ! mv "$tmp/$name" "$dst"; then why="the verified directory could not be moved into place"
    else
      mv "$tmp/manifest.sha256" "$X/$arm/$name.fetch_manifest.sha256" || true
      rmdir "$tmp" || true
      echo "fetched $arm $name ($(grep -c . "$X/$arm/$name.fetch_manifest.sha256" || true) files, checksums equal to the peer's)"; return 0
    fi
  fi
  echo "fetch error: $arm/$name: $why" >&2
  mv "$tmp" "$X/$arm/.fetch_failed_$name.$(date -u +%Y%m%dT%H%M%SZ).$$" || true
  return 2
}
