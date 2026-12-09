#!/usr/bin/env bash
# GB10 unified memory: CUDA allocations fail when the page cache has taken the free memory (2026-12-09: two jobs
# died at model load with 60 GB cached, 2 GB free). Every 60 s, if free memory is under 12 GB while more than
# 20 GB is page cache, drop the clean page cache (non-destructive: `echo 1`). Logs each action. Runs 30 h.
LOG=/home/gabriele/fable-upb-staging/regression/upb_native_r9/cache_guard.log
END=$(( $(date +%s) + 108000 ))
while (( $(date +%s) < END )); do
  read -r free cached < <(awk '/^MemFree:/{f=$2} /^Cached:/{c=$2} END{print int(f/1048576), int(c/1048576)}' /proc/meminfo)
  if (( free < 12 && cached > 20 )); then
    sync; if sudo -n sh -c 'echo 1 > /proc/sys/vm/drop_caches'; then echo "$(date -u +%FT%TZ) dropped page cache: free ${free}G cached ${cached}G" >> "$LOG"
    else echo "$(date -u +%FT%TZ) cannot drop caches (sudo)" >> "$LOG"; fi
  fi
  sleep 60
done
