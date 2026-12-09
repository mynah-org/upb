"""A20 compositional holdout build (CPU, deterministic). Weekend plan 20261204 § A20; PREREG_A20.md.
Builds weekend/compose/{ceiling,held}/{plan.json,train.jsonl,target_only.jsonl,dev.jsonl} from the kab1b Kabyle training
pool (u7_common.kab_pool: cv17-train minus reserved novel words, 2-20 s) + the unchanged kab1b corrected replay rows.
- ceiling: rows in salted-hash order ("a20ceil"), per-speaker cap 300 s, until 2.69 h (the A10 dose); ðˤ rows kept.
- held:    ceiling minus every row carrying /ðˤ/ under ANY alias (segment ð+ˤ/ˁ/U+0334/ˠ with optional length/stress
           marks, or the orthographic ḍ / d+U+0323 that the Kabyle G2P maps to ðˤ), each removed row replaced by an unused
           alias-free row (same speaker preferred) matched on duration and on ð (+ the removed ðˤ count), zˤ, sˤ, tˤ, rˤ,
           q, ħ, ʕ tokens (= "matched plain / other emphatic carriers").
- prompts (both arms): another alias-free recording of the same speaker (seed 20261202), so no voice prompt carries ðˤ.
- replay: kab1b train_replay unchanged; audited for the alias (text + its prompt row) - must be zero.
- dev.jsonl: 120 alias rows of the pool never selected (diagnostic only, never trained).
Refuses to overwrite. usage: a20_build.py OUT_ROOT AUDIT.json"""
import collections
import copy
import hashlib
import json
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path.home() / "fable-upb-staging/regression/u7_redundancy"))
import u7_common as U  # noqa: E402

SEED = 20261202
TARGET_S = 2.69 * 3600
CAP_S = 300.0
ALIAS_RE = re.compile("ð[ːˑˈˌ]*[ˤˁ̴ˠ]")
ORTH = ("ḍ", "Ḍ", "ḍ", "Ḍ")
MATCH = ("ð", "zˤ", "sˤ", "tˤ", "rˤ", "q", "ħ", "ʕ")


def hh(s):
    return int(hashlib.sha256(s.encode()).hexdigest(), 16)


def alias(text_ipa, orth=""):
    if ALIAS_RE.search(text_ipa or ""):
        return "ipa"
    if any(ch in (orth or "") for ch in ORTH):
        return "orth"
    return None


def row_alias(r):
    return alias(r.get("ipa") or r.get("text", ""), (r.get("text") or "") + " " + (r.get("spelling") or ""))


def main():
    root, audit_p = Path(sys.argv[1]), Path(sys.argv[2])
    for a in ("ceiling", "held"):
        if (root / a).exists():
            sys.exit(f"refusing to overwrite {root / a}")
    pool, drop = U.kab_pool()
    for r in pool:
        r["_alias"] = row_alias(r)
        r["_c"]["ð"] = r["_c"].get("ð", 0)
        segs = U.segments(r["ipa"], U.EQUIV)
        r["_dh"] = sum(1 for s in segs if s.startswith("ð") and any(m in s for m in "ˤˁ̴ˠ"))
    by_spk = collections.defaultdict(list)
    for r in pool:
        by_spk[r["speaker"]].append(r)
    clean_by_spk = {s: [r for r in rs if not r["_alias"]] for s, rs in by_spk.items()}
    ok_spk = {s for s, rs in clean_by_spk.items() if len(rs) >= 2}  # every row needs an alias-free prompt of its speaker
    cand = [r for r in pool if r["speaker"] in ok_spk]
    order = sorted(cand, key=lambda r: hh(f"a20ceil|{r['filename']}"))
    ceil, spk_s, tot = [], collections.Counter(), 0.0
    for r in order:
        if tot >= TARGET_S:
            break
        if spk_s[r["speaker"]] + r["duration"] > CAP_S:
            continue
        ceil.append(r); spk_s[r["speaker"]] += r["duration"]; tot += r["duration"]
    used = {r["filename"] for r in ceil}
    removed = [r for r in ceil if r["_alias"]]
    held = [r for r in ceil if not r["_alias"]]
    hspk = collections.Counter()
    for r in held:
        hspk[r["speaker"]] += r["duration"]
    free = [r for r in order if r["filename"] not in used and not r["_alias"]]
    repl = []
    for r in removed:
        want = {f: r["_c"].get(f, 0) for f in MATCH}
        want["ð"] += r["_dh"]

        def cost(c):
            return abs(c["duration"] - r["duration"]) / r["duration"] + .2 * sum(abs(c["_c"].get(f, 0) - want[f]) for f in MATCH) + (0 if c["speaker"] == r["speaker"] else .5)
        best = None
        for c in free:
            if c["filename"] in used or hspk[c["speaker"]] + c["duration"] > CAP_S:
                continue
            v = cost(c)
            if best is None or v < best[0]:
                best = (v, c)
                if v < .02:
                    break
        assert best, f"no replacement for {r['filename']}"
        c = best[1]
        used.add(c["filename"]); hspk[c["speaker"]] += c["duration"]
        repl.append({"removed": r["filename"], "replacement": c["filename"], "cost": round(best[0], 3), "same_speaker": c["speaker"] == r["speaker"]})
        held.append(c)
    # prompts: alias-free same-speaker recordings, deterministic per (seed, filename)
    def prompt(r):
        mates = sorted((m for m in clean_by_spk[r["speaker"]] if m["filename"] != r["filename"]), key=lambda m: m["filename"])
        return mates[random.Random(f"{SEED}:{r['filename']}").randrange(len(mates))]
    plan0 = json.load(open(U.KAB_PLAN, encoding="utf-8"))
    full = {json.loads(l)["filename"]: json.loads(l) for l in open(U.KAB_FULL, encoding="utf-8")}
    replay = [full[n] for n in dict.fromkeys(it["filename"] for it in plan0["roles"]["train_replay"])]
    audio2row = {r["audio"]: r for r in list(full.values()) + pool}
    rep_alias = [r["filename"] for r in replay if row_alias(r)]
    rep_prompt_alias, rep_prompt_unknown = [], []
    for r in replay:
        pa = r.get("prompt_audio")
        if pa:
            pr = audio2row.get(pa)
            if pr is None:
                rep_prompt_unknown.append(r["filename"])
            elif row_alias(pr):
                rep_prompt_alias.append(r["filename"])
    assert not rep_alias and not rep_prompt_alias, (rep_alias[:5], rep_prompt_alias[:5])
    KEEP = ("filename", "audio", "ipa", "language", "speaker", "duration", "ipa_g2p", "spelling", "ipa_flags", "sample_rate", "source", "text")
    audit = {"schema": "a20-holdout-audit/1", "alias_rule": {"ipa_regex": ALIAS_RE.pattern, "orth": list(ORTH)}, "pool_rows": len(pool), "pool_drop": drop,
             "pool_alias_rows": collections.Counter(r["_alias"] for r in pool if r["_alias"]), "speakers_with_clean_prompt": len(ok_spk),
             "replay_rows": len(replay), "replay_alias_rows": len(rep_alias), "replay_prompt_alias": len(rep_prompt_alias),
             "replay_prompt_unresolved": len(rep_prompt_unknown), "replacements": repl, "arms": {}}
    for arm, rows in (("ceiling", ceil), ("held", held)):
        out = root / arm
        out.mkdir(parents=True)
        recs = []
        for r in sorted(rows, key=lambda r: hh(f"a20order|{r['filename']}")):
            p = prompt(r)
            assert not p["_alias"] and p["filename"] != r["filename"]
            recs.append({**{k: r[k] for k in KEEP if k in r}, "prompt_audio": p["audio"], "prompt_filename": p["filename"],
                         "prompt_relation": "independent_same_speaker", "prompt_speaker": r["speaker"]})
        with open(out / "train.jsonl", "w", encoding="utf-8") as f:
            for r in recs + replay:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        with open(out / "target_only.jsonl", "w", encoding="utf-8") as f:
            for r in recs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        dev = [r for r in sorted(pool, key=lambda r: hh(f"a20dev|{r['filename']}")) if r["_alias"] and r["filename"] not in {x["filename"] for x in ceil}][:120]
        with open(out / "dev.jsonl", "w", encoding="utf-8") as f:
            for r in dev:
                f.write(json.dumps({k: r[k] for k in KEEP if k in r}, ensure_ascii=False) + "\n")
        plan = copy.deepcopy(plan0)
        plan["spec"] = {**plan["spec"], "name": f"a20_{arm}"}
        plan["roles"]["train_target"] = [{"filename": r["filename"], "language": r["language"], "speaker": r["speaker"], "text": r["ipa"]} for r in recs]
        plan["roles"]["train_twin"] = []
        plan["roles"]["train_donor"] = []
        tok = collections.Counter()
        for r in rows:
            tok.update(r["_c"])
        ar = {"rows": len(rows), "seconds": round(sum(r["duration"] for r in rows), 1), "speakers": len({r["speaker"] for r in rows}),
              "alias_rows": sum(bool(r["_alias"]) for r in rows), "dh_tokens": sum(r["_dh"] for r in rows),
              "prompt_alias_rows": 0, "tokens": {f: tok.get(f, 0) for f in U.FEATS}}
        plan["a20"] = {"arm": arm, "build": "a20_build.py", **ar}
        plan["audit"] = {**plan.get("audit", {}), "a20_note": "train_target replaced by the A20 rows; eval roles, novel words and replay are those of kab1b"}
        (out / "plan.json").write_text(json.dumps(plan, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        audit["arms"][arm] = ar
        print(arm, json.dumps(ar, ensure_ascii=False))
    assert audit["arms"]["held"]["alias_rows"] == 0 and audit["arms"]["held"]["dh_tokens"] == 0
    audit_p.write_text(json.dumps(audit, ensure_ascii=False, indent=1, default=dict) + "\n", encoding="utf-8")
    print("removed", len(removed), "same-speaker replacements", sum(x["same_speaker"] for x in repl), "replay alias", len(rep_alias),
          "replay prompt unresolved", len(rep_prompt_unknown))
    print("A20_BUILD_DONE")


if __name__ == "__main__":
    main()
