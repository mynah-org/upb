#!/usr/bin/env python3
"""Independent audit of the TRIM17P pool (separate code path from the builder).

Effective counts are recomputed by pure group arithmetic, no Random picks:
in a (language, speaker) group, self-prompt-exempt rows are always kept;
non-self rows are kept iff the group has >= 2 rows (each then has a mate
with a different filename). Also checks: uniqueness, subset-of-source with
parsed-object equality, sha256(filename) output order, required fields,
audio existence, actual sf.info durations <= 20 s, pool-kept rows subset of
full-source kept rows, and group-arithmetic reproduction of the
STEP3TRIM2 config counts. Run on dgx via $STAGE/cpu.sh. Prints PASS/FAIL
lines and a JSON summary; exit 0 only if every check passes.
"""
import collections, hashlib, json, os, sys
from pathlib import Path

SRC = Path("/home/gabriele/upb-runtime/staging-trim3/replay_dees_trim.jsonl")
POOL = Path("/home/gabriele/upb-runtime/staging-trim17p/replay_dees_trim17p.jsonl")
RECEIPT = Path("/home/gabriele/upb-runtime/staging-trim17p/receipt.json")
CFG = Path("/home/gabriele/upb-runtime/exp/nc1/SEQSTEP3TRIM2-S11/train/config.json")
TARGETS = {"cs":58,"de":82,"en":56,"es":41,"hi":48,"it":64,"sw":61,"xh":12,"yo":59}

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
check("effective_total_481", len(kept) == 481 and len(dropped) == 30, f"kept={len(kept)} dropped={len(dropped)}")
rec_dropped = {lg: set(v["dropped_in_pool_filenames"]) for lg, v in receipt["per_language"].items()}
audit_dropped_by = collections.defaultdict(set)
for f in dropped: audit_dropped_by[str(src_by_fn[f]["language"])].add(f)
check("dropped_filenames_match_receipt_by_language",
      all(audit_dropped_by.get(lg, set()) == rec_dropped[lg] for lg in rec_dropped))
# full-source group arithmetic reproduces STEP3TRIM2 config (dedup -> filter -> cap3000)
langs = {x.strip() for x in cfg["replay_languages"].split(",")}
filt = [r for r in source if str(r.get("language")) in langs]
capped = sorted(filt, key=fn_sha)[:cfg["max_replay_rows"]]
fkept, fdropped = group_effective(capped)
feff_by = dict(sorted(collections.Counter(str(r["language"]) for r in capped if r["filename"] in fkept).items()))
check("full_source_effective_reproduces_config",
      feff_by == cfg["replay_rows_by_language"] and len(fkept) == cfg["replay_rows"]
      and len(fdropped) == cfg["dropped_prompt"][2],
      f"eff={len(fkept)} dropped={len(fdropped)}")
check("pool_kept_subset_of_full_kept", kept <= fkept,
      f"extra={sorted(kept - fkept)[:5]}")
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
           "durations": dur_summary}
print("SUMMARY " + json.dumps(summary, sort_keys=True))
sys.exit(1 if fails else 0)
