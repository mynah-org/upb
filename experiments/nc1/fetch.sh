# Sourced by collect.sh and preserve_score.sh (needs X = the cycle's runtime directory and UPB_PEER_SSH).
# upb_fetch ARM NAME   bring $X/ARM/NAME (a finished generation directory: it holds results.json) from the peer.
#   returns 0 = present here (already, or fetched now), 1 = the peer does not have it (yet), 2 = error
# The transfer goes into a temporary directory and is moved into place only when the pipe succeeded AND the number of
# files equals the peer's: an interrupted transfer used to leave results.json and part of the audio, and every later
# run took the directory as complete (independent review, 2026-12-13). A peer that cannot be reached is an error, not
# "not ready".
upb_fetch() {
  local arm=$1 name=$2 dst tmp rc n_remote n_local
  if ! [[ "$arm" =~ ^[A-Za-z0-9._-]+$ && "$name" =~ ^[A-Za-z0-9._-]+$ ]]; then echo "refused: '$arm' / '$name' is not a plain name" >&2; return 2; fi
  dst="$X/$arm/$name"
  [[ -s "$dst/results.json" ]] && return 0
  ssh -o BatchMode=yes -o ConnectTimeout=15 "$UPB_PEER_SSH" "test -s ~/upb-runtime/exp/nc1/$arm/$name/results.json"; rc=$?
  if (( rc == 1 )); then return 1; fi
  if (( rc != 0 )); then echo "fetch error: the peer could not be asked about $arm/$name (ssh exit $rc)" >&2; return 2; fi
  mkdir -p "$X/$arm"; tmp="$X/$arm/.fetch_$name.$$"; mkdir -p "$tmp"
  if ssh -o BatchMode=yes "$UPB_PEER_SSH" "cd ~/upb-runtime/exp/nc1/$arm && tar cf - $name" | tar xf - -C "$tmp" && [[ -s "$tmp/$name/results.json" ]]; then
    n_remote=$(ssh -o BatchMode=yes "$UPB_PEER_SSH" "find ~/upb-runtime/exp/nc1/$arm/$name -type f | wc -l" | tr -dc 0-9)
    n_local=$(find "$tmp/$name" -type f | wc -l | tr -dc 0-9)
    if [[ -n "$n_remote" && "$n_remote" == "$n_local" ]]; then
      [[ -e "$dst" ]] && mv "$dst" "$dst.partial_$(date -u +%Y%m%dT%H%M%SZ)"
      mv "$tmp/$name" "$dst" && rmdir "$tmp" && echo "fetched $arm $name ($n_local files)" && return 0
    fi
    echo "fetch error: $arm/$name has $n_local files here, $n_remote on the peer" >&2
  else
    echo "fetch error: the transfer of $arm/$name did not complete" >&2
  fi
  mv "$tmp" "$X/$arm/.fetch_failed_$name.$(date -u +%Y%m%dT%H%M%SZ)"; return 2
}
