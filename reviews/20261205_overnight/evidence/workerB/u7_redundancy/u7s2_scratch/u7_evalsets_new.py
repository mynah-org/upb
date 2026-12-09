"""U7 evaluation item sets (CPU, deterministic; built before any U7 generation). Writes eval_items.json for u7_gen.py:
  kab_q        Kabyle held-out speakers (run/kab1b/kab_eval.jsonl, cv17-test, speaker-disjoint from every arm), rows with
               >= 1 unflagged q, one row per speaker, salted-hash order; prompt = another recording of the same speaker
               (upb_iface assign_prompts over kab_eval, seed 20261201). In-donor q|k competence (+ ħ|χ, ʕ|ħ, zˤ|z, ðˤ|ð).
  ar_q         Arabic held-out speakers (ar_eval.jsonl, 200 speakers never in any arm), rows with >= 1 q, one per speaker;
               prompt = the row's independent same-speaker prompt. In-language Arabic test.
  eval_replay  the kab1b plan's eval_replay rows (first 120), prompts as generate_acquisition assigns them; preservation
               (frozen preserve gate, reference = base).
  h1_qk/h1_zz  the U7 reuse panel (items_u7.json): texts with voices host / kab / ar; h1_qk_held = held-out-source q|k
               texts (sentinel host panel).
usage: u7_evalsets.py ITEMS_U7.json OUT.json
       u7_evalsets.py --u7s2 OUT.json      U7S2 fresh panel (PREREG_U7S2.md), see build_u7s2()"""
import collections
import hashlib
import json
import sys
from pathlib import Path

S = Path.home() / "fable-upb-staging"
sys.path[:0] = [str(S / "fable-experiments"), str(S / "regression/reuse_h1"), str(S / "regression/kab_acq")]
from upb_iface.data import assign_prompts  # noqa: E402
import h1_core as C  # noqa: E402
from kab_probe import OK_FLAGS, RULE_TWINS  # noqa: E402

AR_EVAL = Path.home() / "disk/ft-audio/ar_donor_20261204/manifests/ar_eval.jsonl"


def h(s):
    return int(hashlib.sha256(s.encode()).hexdigest(), 16)


def n_unflagged(r, sym):
    n = 0
    for wi, w in enumerate(r["ipa"].split()):
        ph = C.expected_phones(w)
        fl = r["ipa_flags"][wi] if r.get("ipa_flags") and len(r["ipa_flags"][wi]) == len(ph) else None
        for j, p in enumerate(ph):
            if p.replace("ː", "") == sym and fl is not None and (fl[j] in OK_FLAGS or (fl[j] == "spirant_rule" and sym in RULE_TWINS)):
                n += 1
    return n


def one_per_speaker(rows, salt, need):
    out, seen = [], set()
    for r in sorted(rows, key=lambda r: h(f"{salt}|{r['filename']}")):
        if r["speaker"] in seen or n_unflagged(r, "q") < 1 or not (2.0 <= r["duration"] <= 15.0):
            continue
        seen.add(r["speaker"]); out.append(r)
        if len(out) >= need:
            break
    return out


def tokens(r, sym):
    """unflagged tokens of sym: [(word position init/med/fin, left neighbour, right neighbour)] (length marks dropped, '#' =
    word edge)"""
    out = []
    for wi, w in enumerate(r["ipa"].split()):
        ph = C.expected_phones(w)
        fl = r["ipa_flags"][wi] if r.get("ipa_flags") and len(r["ipa_flags"][wi]) == len(ph) else None
        for j, p in enumerate(ph):
            if p.replace("ː", "") == sym and fl is not None and (fl[j] in OK_FLAGS or (fl[j] == "spirant_rule" and sym in RULE_TWINS)):
                pos = "init" if j == 0 else "fin" if j == len(ph) - 1 else "med"
                out.append((pos, ph[j - 1].replace("ː", "") if j > 0 else "#", ph[j + 1].replace("ː", "") if j + 1 < len(ph) else "#"))
    return out


def any_q(r):
    return any(p.replace("ː", "") == "q" for w in r["ipa"].split() for p in C.expected_phones(w))


def build_u7s2(out):
    """U7S2 fresh Kabyle panel (rules frozen in PREREG_U7S2.md before any generation). Pool = kab_eval.jsonl (cv17-test)
    rows 2-15 s of speakers absent from eval_items.json (any role), from every U7 arm / core (selection_frozen.json) and
    from kab1b train.jsonl. ONE item per speaker over the whole panel (independent units). Row classes:
      marked  >= 1 unflagged q;   plain-only  >= 1 unflagged k and no q segment at all (flagged or not).
    same-context: a plain-only row with >= 1 unflagged k whose (word position, left neighbour, right neighbour) key occurs among the
    unflagged q tokens of the pool's marked rows (pool-level key set, fixed before selection).
    Allocation (salted hash order "u7s2spk"): speakers with only a marked row -> marked; only plain rows -> plain; both ->
    whichever role is further below its quota ratio (marked 60, plain 40), ties -> plain. Row choice inside a speaker:
    salted hash order "u7s2row"; plain prefers a same-context row. Roles: kab2_q (marked), kab2_kctx (plain, same
    context), kab2_k (plain, other context). Prompt = upb_iface assign_prompts over the whole kab_eval, seed 20261201
    (another recording of the same speaker, as u7_evalsets kab_q)."""
    U = S / "regression/u7_redundancy"
    kab = [json.loads(l) for l in open(S / "run/kab1b/kab_eval.jsonl", encoding="utf-8")]
    kp, _ = assign_prompts(kab, kab, 20261201)
    ev = json.load(open(U / "eval_items.json", encoding="utf-8"))["items"]
    ex_eval = {i["speaker"] for i in ev if i.get("speaker")}
    acc = set()

    def walk(x):
        if isinstance(x, dict):
            for v in x.values():
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)
        elif isinstance(x, str) and x.startswith(("kab-", "ar-")):
            acc.add(x)
    walk(json.load(open(U / "selection_frozen.json", encoding="utf-8")))
    ex_train = {json.loads(l)["speaker"] for l in open(S / "run/kab1b/train.jsonl", encoding="utf-8")}
    pool = [r for r in kp if r["speaker"] not in ex_eval | acc | ex_train and 2.0 <= r["duration"] <= 15.0]
    qctx = {t for r in pool if tokens(r, "q") for t in tokens(r, "q")}
    by = collections.defaultdict(list)
    for r in pool:
        by[r["speaker"]].append(r)
    cls = {}
    for s, rs in by.items():
        m = [r for r in rs if tokens(r, "q")]
        p = [r for r in rs if not any_q(r) and tokens(r, "k")]
        cls[s] = (sorted(m, key=lambda r: h(f"u7s2row|{r['filename']}")),
                  sorted(p, key=lambda r: (not any(t in qctx for t in tokens(r, "k")), h(f"u7s2row|{r['filename']}"))))
    quota = {"marked": 60, "plain": 40}
    n = {"marked": 0, "plain": 0}
    items = []
    for s in sorted(cls, key=lambda s: h(f"u7s2spk|{s}")):
        m, p = cls[s]
        if not m and not p:
            continue
        role = "marked" if not p else "plain" if not m else ("marked" if n["marked"] / quota["marked"] < n["plain"] / quota["plain"] else "plain")
        r = (m if role == "marked" else p)[0]
        n[role] += 1
        assert r["prompt_audio"] != r["audio"] and r["speaker"] == s
        ctx = any(t in qctx for t in tokens(r, "k"))
        rl = "kab2_q" if role == "marked" else ("kab2_kctx" if ctx else "kab2_k")
        items.append({"id": f"{rl}__{r['filename']}", "filename": r["filename"], "role": rl, "language": "kab", "speaker": s,
                      "ipa": r["ipa"], "ipa_flags": r["ipa_flags"], "audio": r["audio"], "voices": {"host": r["prompt_audio"]},
                      "prompt_filename": r["prompt_filename"], "n_q": len(tokens(r, "q")), "n_k": len(tokens(r, "k")),
                      "n_k_same_context": sum(t in qctx for t in tokens(r, "k"))})
    used = {i["audio"] for i in items}
    assert not used & {i["voices"]["host"] for i in items}, "a prompt is also a target item"
    assert len({i["speaker"] for i in items}) == len(items)
    rep = {"schema": "u7s2-eval-items/1", "rules": build_u7s2.__doc__, "exclusions": {"eval_items_speakers": len(ex_eval),
           "selection_frozen_speakers": len(acc), "kab1b_train_speakers": len(ex_train)},
           "pool": {"rows": len(pool), "speakers": len(by), "speakers_with_marked": sum(bool(v[0]) for v in cls.values()),
                    "speakers_with_plain_only": sum(bool(v[1]) for v in cls.values()),
                    "speakers_with_same_context_plain": sum(any(any(t in qctx for t in tokens(r, "k")) for r in v[1]) for v in cls.values())},
           "q_context_keys": sorted(map(list, qctx)), "quota": quota,
           "counts": dict(collections.Counter(i["role"] for i in items)),
           "tokens": {rl: {"q": sum(i["n_q"] for i in items if i["role"] == rl), "k": sum(i["n_k"] for i in items if i["role"] == rl),
                           "k_same_context": sum(i["n_k_same_context"] for i in items if i["role"] == rl)} for rl in ("kab2_q", "kab2_kctx", "kab2_k")},
           "items": items}
    Path(out).write_text(json.dumps(rep, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: rep[k] for k in ("exclusions", "pool", "counts", "tokens")}, ensure_ascii=False))


def main():
    if sys.argv[1] == "--u7s2":
        return build_u7s2(sys.argv[2])
    items_u7, out = Path(sys.argv[1]), Path(sys.argv[2])
    items = []
    kab = [json.loads(l) for l in open(S / "run/kab1b/kab_eval.jsonl", encoding="utf-8")]
    kp, _ = assign_prompts(kab, kab, 20261201)
    for r in one_per_speaker(kp, "u7kabq", 150):
        items.append({"id": f"kabq__{r['filename']}", "filename": r["filename"], "role": "kab_q", "language": "kab", "speaker": r["speaker"],
                      "ipa": r["ipa"], "ipa_flags": r["ipa_flags"], "audio": r["audio"], "voices": {"host": r["prompt_audio"]}})
    ar = [json.loads(l) for l in open(AR_EVAL, encoding="utf-8")]
    for r in one_per_speaker(ar, "u7arq", 150):
        items.append({"id": f"arq__{r['filename']}", "filename": r["filename"], "role": "ar_q", "language": "ar", "speaker": r["speaker"],
                      "ipa": r["ipa"], "ipa_flags": r["ipa_flags"], "audio": r["audio"], "voices": {"host": r["prompt_audio"]}})
    plan = json.load(open(S / "run/kab1b/plan.json", encoding="utf-8"))
    ev = [json.loads(l) for l in open(S / "run/kab1b/eval.jsonl", encoding="utf-8")]
    ev, _ = assign_prompts(ev, ev, 20261201)
    by = {r["filename"]: r for r in ev}
    n = 0
    for it in plan["roles"]["eval_replay"]:
        r = by.get(it["filename"])
        if r is None or n >= 120:
            continue
        n += 1
        items.append({"id": f"rep__{it['filename']}", "filename": it["filename"], "role": "eval_replay", "language": it["language"], "speaker": it["speaker"],
                      "ipa": it["text"], "audio": r["audio"], "voices": {"host": r["prompt_audio"]}})
    u = json.load(open(items_u7, encoding="utf-8"))
    contr = collections.defaultdict(set)
    for p in u["pairs"]:
        for k in (p["control"], p["edited"]):
            contr[k].add(p["contrast"])
    for t in u["texts"]:
        cs = contr[t["text_id"]]
        role = "h1_qk_held" if ("q|k" in cs and t["x_source"] == "heldout") else "h1_qk" if "q|k" in cs else "h1_zz"
        items.append({"id": t["text_id"], "filename": t["text_id"], "role": role, "language": t["language"], "ipa": t["ipa"],
                      "speaker": "", "voices": {"host": t["prompt_audio"], "kab": t["kab_voice"], "ar": t["ar_voice"]}})
    rep = {"schema": "u7-eval-items/1", "items_u7": str(items_u7), "items_u7_sha256": hashlib.sha256(items_u7.read_bytes()).hexdigest(),
           "counts": dict(collections.Counter(i["role"] for i in items)), "items": items}
    out.write_text(json.dumps(rep, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(rep["counts"])


if __name__ == "__main__":
    main()
