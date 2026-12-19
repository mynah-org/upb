#!/usr/bin/env python3
"""Independent audit of the TRIM25P pool (separate code path from the builder).

Effective counts are recomputed by pure group arithmetic, no Random picks:
in a (language, speaker) group, self-prompt-exempt rows are always kept;
non-self rows are kept iff the group has >= 2 rows (each then has a mate
with a different filename). Targets are re-derived independently from the
full-source simulated effective per-language counts (round-half-up of one
quarter) and must equal both the pinned targets below and the receipt's
targets; the deduped-count base is likewise re-derived, checked against
the receipt's recorded (unused) values, and its it94 target is proven
unattainable by any sha-prefix (full scan). Also checks:
uniqueness, subset-of-source with parsed-object equality, sha256(filename)
output order, required fields, audio existence, actual sf.info durations
<= 20 s, pool-kept rows subset of full-source kept rows, group-arithmetic
reproduction of the STEP3TRIM2 config counts, and (extra) that the TRIM25P
pool is a per-language superset of the TRIM17P pool filenames (same
sha-order prefix method at a larger target). Run on dgx via $STAGE/cpu.sh.
Prints PASS/FAIL lines and a JSON summary; exit 0 only if every check passes.
"""
import collections, hashlib, json, os, sys
from pathlib import Path

SRC = Path("/home/gabriele/upb-runtime/staging-trim3/replay_dees_trim.jsonl")
POOL = Path("/home/gabriele/upb-runtime/staging-trim25p/replay_dees_trim25p.jsonl")
RECEIPT = Path("/home/gabriele/upb-runtime/staging-trim25p/receipt.json")
CFG = Path("/home/gabriele/upb-runtime/exp/nc1/SEQSTEP3TRIM2-S11/train/config.json")
POOL17 = Path("/home/gabriele/upb-runtime/staging-trim17p/replay_dees_trim17p.jsonl")
TARGETS = {"cs":85,"de":121,"en":82,"es":60,"hi":71,"it":93,"sw":90,"xh":18,"yo":86}
EXPECTED_TOTAL_EFFECTIVE = 706

def fn_sha(r): return hashlib.sha256(str(r["filename"]).encode()).hexdigest()
def sha_file(p):
    h = hashlib.sha256()
    with open(p,"rb") as f:
        for c in iter(lambda: f.read(1<<20), b""): h.update(c)
    return h.hexdigest()

def load_dedup(p):
    rows, seen = [], set()
    for line in p.read_text(encoding="utf-8").splitlines():
        if not line.strip(): continue
        r = json.loads(line)
        if r["filename"] in seen: continue
        seen.add(r["filename"]); rows.append(r)
    return rows

def group_effective(rows):
    """Returns (kept_filenames, dropped_filenames) by group arithmetic."""
    groups = collections.defaultdict(list)
    for r in rows: groups[(str(r["language"]), str(r["speaker"]))].append(r)
    kept, dropped = set(), set()
    for r in rows:
        if r.get("self_prompt") and r.get("prompt_audio"):
            kept.add(r["filename"]); continue
        if len(groups[(str(r["language"]), str(r["speaker"]))]) >= 2:
            kept.add(r["filename"])
        else:
            dropped.add(r["filename"])
    return kept, dropped

fails = []
def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name} {detail}".strip())
    if not ok: fails.append(name)

receipt = json.loads(RECEIPT.read_text())
cfg = json.loads(CFG.read_text())
source = load_dedup(SRC)
src_by_fn = {r["filename"]: r for r in source}
pool_text = POOL.read_text(encoding="utf-8")
pool = [json.loads(l) for l in pool_text.splitlines() if l.strip()]

check("pool_trailing_newline", pool_text.endswith("\n") and not pool_text.endswith("\n\n"))
check("pool_unique_filenames", len({r['filename'] for r in pool}) == len(pool), f"n={len(pool)}")
check("pool_subset_of_source", all(r["filename"] in src_by_fn for r in pool))
check("pool_objects_equal_source", all(r == src_by_fn.get(r["filename"]) for r in pool))
shas = [fn_sha(r) for r in pool]
check("pool_sorted_by_sha256_filename", shas == sorted(shas))
check("pool_sha_matches_receipt", sha_file(POOL) == receipt["output"]["sha256"],
      receipt["output"]["sha256"])
# Targets re-derived independently. Effective base (used by the builder):
# full-source group arithmetic over dedup -> filter -> cap3000 (reused by
# the full_source_effective_reproduces_config check below).
dedup_by = dict(sorted(collections.Counter(str(r["language"]) for r in source).items()))
langs = {x.strip() for x in cfg["replay_languages"].split(",")}
filt = [r for r in source if str(r.get("language")) in langs]
capped = sorted(filt, key=fn_sha)[:cfg["max_replay_rows"]]
fkept, fdropped = group_effective(capped)
feff_by = dict(sorted(collections.Counter(str(r["language"]) for r in capped if r["filename"] in fkept).items()))
derived_eff = {lg: (n + 2) // 4 for lg, n in feff_by.items()}
derived_dedup = {lg: (n + 2) // 4 for lg, n in dedup_by.items()}
td = receipt["target_derivation"]
check("targets_derived_from_effective_counts_round_half_up_quarter",
      derived_eff == TARGETS and receipt["targets_effective"] == TARGETS
      and td["targets_effective"] == TARGETS
      and td["effective_by_language"] == feff_by
      and td["deduped_by_language"] == dedup_by,
      f"derived_eff={derived_eff} eff={feff_by}")
check("deduped_based_targets_recorded_not_used_it94_total707",
      derived_dedup == td["deduped_based_targets"] and derived_dedup["it"] == 94
      and sum(derived_dedup.values()) == 707 and TARGETS["it"] == 93
      and sum(TARGETS.values()) == 706,
      f"derived_dedup={derived_dedup}")
# The deduped-based it target 94 is attained by NO sha-prefix (full scan).
it_rows = sorted([r for r in source if str(r["language"]) == "it"], key=fn_sha)
attained = [len(group_effective(it_rows[:k])[0]) for k in range(1, len(it_rows) + 1)]
check("deduped_based_it94_unreachable_by_any_prefix",
      94 not in attained and attained[100] == 93 and attained[101] == 95
      and all(b >= a for a, b in zip(attained, attained[1:])),
      f"first93_at_k={attained.index(93) + 1 if 93 in attained else None} "
      f"first95_at_k={attained.index(95) + 1 if 95 in attained else None}")
# required fields / audio existence
missing_audio = [r["filename"] for r in pool if not r.get("audio") or not os.path.exists(str(r["audio"]))]
check("all_audio_paths_exist", not missing_audio, f"missing={missing_audio[:5]}")
no_ipa = [r["filename"] for r in pool if not str(r.get("ipa") or "").strip()]
check("all_ipa_nonempty", not no_ipa, f"n={len(no_ipa)}")
self_rows = [r for r in pool if r.get("self_prompt") and r.get("prompt_audio")]
bad_self_prompt = [r["filename"] for r in self_rows
                   if not os.path.exists(str(r["prompt_audio"]))
                   or os.path.realpath(str(r["prompt_audio"])) == os.path.realpath(str(r["audio"]))]
check("self_prompt_files_exist_and_differ_from_target", not bad_self_prompt,
      f"self_rows={len(self_rows)} bad={bad_self_prompt[:5]}")
# group-arithmetic effective counts vs targets and receipt
kept, dropped = group_effective(pool)
eff_by = dict(sorted(collections.Counter(str(src_by_fn[f]["language"]) for f in kept).items()))
pool_by = dict(sorted(collections.Counter(str(r["language"]) for r in pool).items()))
check("pool_counts_match_receipt", pool_by == receipt["output"]["pool_by_language"], str(pool_by))
check("effective_counts_equal_targets", eff_by == TARGETS, str(eff_by))
check("effective_total_706", len(kept) == EXPECTED_TOTAL_EFFECTIVE
      and len(dropped) == len(pool) - EXPECTED_TOTAL_EFFECTIVE,
      f"kept={len(kept)} dropped={len(dropped)} pool={len(pool)}")
rec_dropped = {lg: set(v["dropped_in_pool_filenames"]) for lg, v in receipt["per_language"].items()}
audit_dropped_by = collections.defaultdict(set)
for f in dropped: audit_dropped_by[str(src_by_fn[f]["language"])].add(f)
check("dropped_filenames_match_receipt_by_language",
      all(audit_dropped_by.get(lg, set()) == rec_dropped[lg] for lg in rec_dropped))
# full-source group arithmetic (computed above) reproduces STEP3TRIM2 config
check("full_source_effective_reproduces_config",
      feff_by == cfg["replay_rows_by_language"] and len(fkept) == cfg["replay_rows"]
      and len(fdropped) == cfg["dropped_prompt"][2],
      f"eff={len(fkept)} dropped={len(fdropped)}")
check("pool_kept_subset_of_full_kept", kept <= fkept,
      f"extra={sorted(kept - fkept)[:5]}")
# extra: TRIM25P pool is a per-language superset of the TRIM17P pool
pool17 = [json.loads(l) for l in POOL17.read_text(encoding="utf-8").splitlines() if l.strip()]
fns25 = {r["filename"] for r in pool}
missing17 = sorted({r["filename"] for r in pool17} - fns25)
check("trim17p_pool_subset_of_trim25p_pool", not missing17,
      f"n17={len(pool17)} missing={missing17[:5]}")
# actual durations (cache-stage risk)
try:
    import soundfile as sf
    durs = {}
    over = []
    for r in pool:
        d = sf.info(str(r["audio"])).duration
        durs[r["filename"]] = d
        if d > 20.0: over.append([r["filename"], d])
    mx = max(durs.values()) if durs else None
    check("actual_durations_all_le_20s", not over, f"max={mx} over={over[:5]}")
    dur_summary = {"max_actual_duration_s": mx, "n_over_20s": len(over), "over": over}
except Exception as e:
    check("actual_durations_all_le_20s", False, f"soundfile error: {e}")
    dur_summary = {"error": str(e)}

summary = {"verdict": "AUDIT_PASS" if not fails else "AUDIT_FAIL",
           "fails": fails, "pool_rows": len(pool), "pool_by_language": pool_by,
           "effective_by_language_group_arithmetic": eff_by,
           "effective_total": len(kept), "dropped_total": len(dropped),
           "deduped_by_language_source": dedup_by,
           "derived_targets_effective_base": derived_eff,
           "derived_targets_deduped_base_recorded_not_used": derived_dedup,
           "durations": dur_summary}
print("SUMMARY " + json.dumps(summary, sort_keys=True))
sys.exit(1 if fails else 0)
