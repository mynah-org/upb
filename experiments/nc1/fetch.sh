# Sourced by collect.sh and preserve_score.sh (needs X = the cycle's runtime directory and UPB_PEER_SSH).
# upb_fetch ARM NAME   bring $X/ARM/NAME (a finished generation directory: it holds results.json) from the peer.
#   returns 0 = present here (already, or fetched now), 1 = the peer does not have it (yet), 2 = error
# The transfer goes into a temporary directory and is moved into place only when the pipe succeeded AND the number of
# files equals the peer's: an interrupted transfer used to leave results.json and part of the audio, and every later
# run took the directory as complete (independent review, 2026-12-13). A peer that cannot be reached is an error, not
# "not ready".
upb_fetch() {
  local arm=$1 name=$2 dst tmp rc n_remote n_local
  # names start with a letter or a digit: "..", "." and a leading "-" (an option for tar) are not names
  if ! [[ "$arm" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ && "$name" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]]; then echo "refused: '$arm' / '$name' is not a plain name" >&2; return 2; fi
  dst="$X/$arm/$name"
  [[ -s "$dst/results.json" ]] && return 0
  rc=0; ssh -o BatchMode=yes -o ConnectTimeout=15 "$UPB_PEER_SSH" "test -s ~/upb-runtime/exp/nc1/$arm/$name/results.json" || rc=$?      # (safe under set -e)
  if (( rc == 1 )); then return 1; fi
  if (( rc != 0 )); then echo "fetch error: the peer could not be asked about $arm/$name (ssh exit $rc)" >&2; return 2; fi
  mkdir -p "$X/$arm"; tmp=$(mktemp -d "$X/$arm/.fetch_$name.XXXXXX")
  local ok=0
  ssh -o BatchMode=yes -o ConnectTimeout=15 "$UPB_PEER_SSH" "cd ~/upb-runtime/exp/nc1/$arm && tar cf - -- $name" | tar xf - -C "$tmp"
  if [[ "${PIPESTATUS[0]}" == 0 && "${PIPESTATUS[1]}" == 0 && -s "$tmp/$name/results.json" ]]; then ok=1; fi
  if (( ok )); then
    # files AND bytes must equal the peer's (a truncated file keeps the count); the marker keeps a login banner out
    n_remote=$(ssh -o BatchMode=yes -o ConnectTimeout=15 "$UPB_PEER_SSH" "cd ~/upb-runtime/exp/nc1/$arm/$name && echo UPBSUM \$(find . -type f | wc -l) \$(find . -type f -printf '%s\n' | awk '{s+=\$1} END {print s+0}')" | awk '$1 == "UPBSUM" {print $2 "/" $3}')
    n_local="$(find "$tmp/$name" -type f | wc -l | tr -dc 0-9)/$(find "$tmp/$name" -type f -printf '%s\n' | awk '{s+=$1} END {print s+0}')"
    if [[ -n "$n_remote" && "$n_remote" == "$n_local" ]]; then
      [[ -e "$dst" ]] && mv "$dst" "$dst.partial_$(date -u +%Y%m%dT%H%M%SZ).$$"
      if [[ ! -e "$dst" ]] && mv "$tmp/$name" "$dst"; then rmdir "$tmp"; echo "fetched $arm $name (files/bytes $n_local)"; return 0; fi
    fi
    echo "fetch error: $arm/$name is $n_local (files/bytes) here, $n_remote on the peer" >&2
  else
    echo "fetch error: the transfer of $arm/$name did not complete" >&2
  fi
  mv "$tmp" "$X/$arm/.fetch_failed_$name.$(date -u +%Y%m%dT%H%M%SZ)"; return 2
}
