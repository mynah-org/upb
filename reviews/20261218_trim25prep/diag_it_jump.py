#!/usr/bin/env python3
"""Diagnostic: it-prefix effective-count curve (group arithmetic, no Random).

Shows whether effective==94 is attained by any sha256(filename) prefix of
the deduped it source, and the counts around the jump. Run on dgx via
$STAGE/cpu.sh. Read-only on the source manifest.
"""
import collections, hashlib, json
from pathlib import Path

SRC = Path("/home/gabriele/upb-runtime/staging-trim3/replay_dees_trim.jsonl")

def fn_sha(r): return hashlib.sha256(str(r["filename"]).encode()).hexdigest()

def load_dedup(p):
    rows, seen = [], set()
    for line in p.read_text(encoding="utf-8").splitlines():
        if not line.strip(): continue
        r = json.loads(line)
        if r["filename"] in seen: continue
        seen.add(r["filename"]); rows.append(r)
    return rows

def group_effective_count(rows):
    groups = collections.defaultdict(list)
    for r in rows: groups[(str(r["language"]), str(r["speaker"]))].append(r)
    n = 0
    for r in rows:
        if r.get("self_prompt") and r.get("prompt_audio"):
            n += 1
        elif len(groups[(str(r["language"]), str(r["speaker"]))]) >= 2:
            n += 1
    return n

source = load_dedup(SRC)
dedup_by = dict(sorted(collections.Counter(str(r["language"]) for r in source).items()))
print("deduped_by_language", dedup_by, "total", sum(dedup_by.values()))
it_rows = sorted([r for r in source if str(r["language"]) == "it"], key=fn_sha)
print("it_rows", len(it_rows))
attained = []
prev = 0
for k in range(1, len(it_rows) + 1):
    eff = group_effective_count(it_rows[:k])
    attained.append(eff)
    if 90 <= k <= 115 or eff in (93, 94, 95):
        r = it_rows[k - 1]
        print(f"k={k} eff={eff} jump={eff - prev} last={r['filename']} "
              f"speaker={r.get('speaker')} self_prompt={bool(r.get('self_prompt'))} "
              f"prompt_audio={bool(r.get('prompt_audio'))}")
    prev = eff
print("eff94_attained", 94 in attained)
print("first_k_eff93", attained.index(93) + 1 if 93 in attained else None)
print("first_k_eff95", attained.index(95) + 1 if 95 in attained else None)
print("monotonic_nondecreasing", all(b >= a for a, b in zip(attained, attained[1:])))
print("deduped_based_it_target", (len(it_rows) + 2) // 4)
print("effective_based_it_target_full373", (373 + 2) // 4)
