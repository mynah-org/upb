"""U7 reuse items (CPU, deterministic; built BEFORE any U7 generation). Same builder logic as reuse_h1/h1_build.py
(imports its edits_of_word and h1_core): a window of <= 8 words, a single plain -> marked edit at a word-medial phone of
a non-edge word, verified with stit expected_phones; control = the unedited window. Contrasts: q|k in the six
calibrated hosts, zˤ|z only where the host cell is usable on real host speech (realcal: de fr it). ONE slot per
contrast per sentence (units = sentences, to maximise independent units).
Sources, in this order of priority:
  heldout  data/eval_clean/clean/test.jsonl (condition clean) + data/mls23clean/dev.jsonl  (= the H1 / H1KV-x pool;
           same text ids, so the 96 H1KV-x pairs are a subset)
  xtrain   data/mls23clean/train.jsonl minus every filename used as U7 / K1 replay (the kab1b replay rows). These texts
           were seen by Mixed23 in its own training (flag x_source = mls23clean_train): shared by every arm and the floor;
           a held-out-only sensitivity analysis is pre-registered.
Voices per unit (one sentence -> one voice per condition, so a control shared by two contrasts keeps one voice):
  host     the row's own clean prompt (host tag is irrelevant on the table path); MLS xtrain rows (de es fr it) have no
           stored prompt: another recording of the same speaker (upb_iface assign_prompts, seed 20261201)
  kab      H1KV-x kab_voice where the pair exists there; otherwise kab_eval speakers cycled in h1_build hash order
  ar       ar_eval held-out speakers (one row per speaker, hash order), cycled; prompt = that row's own audio
usage: u7_items.py OUT.json [--units N]"""
import collections
import hashlib
import json
import sys
from pathlib import Path

S = Path.home() / "fable-upb-staging"
sys.path.insert(0, str(S / "regression/reuse_h1"))
import h1_build as B  # noqa: E402
import h1_core as C  # noqa: E402

CAL = ["cs", "de", "en", "es", "fr", "it"]
KEYS = ["q|k", "zˤ|z"]


def h(s):
    return int(hashlib.sha256(s.encode()).hexdigest(), 16)


def main():
    out = Path(sys.argv[1])
    n_units = int(sys.argv[sys.argv.index("--units") + 1]) if "--units" in sys.argv else 200
    rc = json.load(open(S / "regression/reuse_h1/realcal.json", encoding="utf-8"))["cells"]
    usable = lambda lg, key: bool(rc.get(f"{lg}|{key}|medial", {}).get("usable"))
    kx = json.load(open(S / "regression/reuse_h1kv/items_x.json", encoding="utf-8"))
    kx_voice = {p["unit"]: p["kab_voice"] for p in kx["pairs"] if p.get("sub2x2")}
    replay = {json.loads(l)["filename"] for l in open(S / "run/kab1b/train.jsonl", encoding="utf-8") if json.loads(l)["language"] != "kab"}
    held = [json.loads(l) for l in open(S / "data/eval_clean/clean/test.jsonl", encoding="utf-8")]
    held = [r for r in held if r.get("recovery", {}).get("condition") == "clean"]
    for l in open(S / "data/mls23clean/dev.jsonl", encoding="utf-8"):
        r = json.loads(l); r["recovery"] = {"condition": "clean", "kind": "continuation(mls23clean/dev)"}; held.append(r)
    xtr = []
    allx = [json.loads(l) for l in open(S / "data/mls23clean/train.jsonl", encoding="utf-8")]
    need = [r for r in allx if not r.get("prompt_audio")]  # MLS rows (de es fr it): real speakers, no stored prompt
    sys.path.insert(0, str(S / "fable-experiments"))
    from upb_iface.data import assign_prompts
    given, _ = assign_prompts(need, allx, 20261201)  # another recording of the same speaker, as the trainer does
    given = {r["filename"]: r["prompt_audio"] for r in given}
    for r in allx:
        if r["filename"] in replay:
            continue
        if r.get("prompt_audio"):
            r["recovery"] = {"condition": "clean", "kind": "continuation(mls23clean/train)"}
        elif r["filename"] in given:
            r["prompt_audio"] = given[r["filename"]]
            r["recovery"] = {"condition": "clean", "kind": "independent_same_speaker(mls23clean/train)"}
        else:
            continue
        xtr.append(r)
    names_held = {r["filename"] for r in held}
    xtr = [r for r in xtr if r["filename"] not in names_held]
    pairs, texts, units = [], {}, []
    for src, rows in (("heldout", held), ("xtrain", xtr)):
        rows = [r for r in rows if r.get("prompt_audio") and r["prompt_audio"] != r["audio"] and r["language"] in CAL]
        rows.sort(key=lambda r: h("h1|" + r["filename"]))
        cand = collections.defaultdict(list)
        for r in rows:
            words = r["ipa"].split()
            slots = [(wi, *e) for wi, w in enumerate(words) for e in B.edits_of_word(w)]
            slots = [s for s in slots if s[1] in KEYS and usable(r["language"], s[1])]
            best = None
            for a in range(0, max(1, len(words) - B.W + 1)):
                b = min(len(words), a + B.W)
                inside = [s for s in slots if a < s[0] < b - 1]
                sc = (len({s[1] for s in inside}), len(inside), -a)
                if best is None or sc > best[0]:
                    best = (sc, a, b, inside)
            _, a, b, inside = best
            if not inside:
                continue
            cen = (a + b - 1) / 2
            chosen = {}
            for s in sorted(inside, key=lambda s: (abs(s[0] - cen), s[0], s[2])):
                chosen.setdefault(s[1], s)
            cand[r["language"]].append((r, a, b, chosen))
        # round-robin over languages (held-out: take all; xtrain: until n_units in total)
        k = 0
        while any(cand.values()):
            if src == "xtrain" and len(units) >= n_units:
                break
            lg = CAL[k % len(CAL)]; k += 1
            if not cand[lg]:
                continue
            r, a, b, chosen = cand[lg].pop(0)
            units.append(r["filename"])
            words = r["ipa"].split()[a:b]
            cid = f"ctl__{r['filename']}"
            base = {"language": r["language"], "prompt_audio": r["prompt_audio"], "real_audio": r["audio"], "prompt_kind": r["recovery"]["kind"], "x_source": src}
            texts[cid] = {"text_id": cid, "kind": "control", "ipa": " ".join(words), **base}
            for key, (wi, _k, ci, j, ew) in sorted(chosen.items()):
                ewords = list(words); ewords[wi - a] = ew
                ph_c, meta = C.phones_of(words)
                ph_e, _ = C.phones_of(ewords)
                gj = next(n for n, m in enumerate(meta) if m[0] == wi - a and m[1] == j)
                assert ph_c[gj] == C.PAIRS[key][1] and ph_e[gj] == C.PAIRS[key][0] and len(ph_c) == len(ph_e) and sum(x != y for x, y in zip(ph_c, ph_e)) == 1
                eid = f"ed__{key}__{r['filename']}"
                texts[eid] = {"text_id": eid, "kind": "edited", "ipa": " ".join(ewords), **base}
                pairs.append({"pair_id": f"cal__{key}__{r['filename']}", "unit": r["filename"], "pool": "cal", "contrast": key, "language": r["language"],
                              "row": r["filename"], "control": cid, "edited": eid, "phone_index": gj, "word_index": wi - a, "edited_word": ew,
                              "control_word": words[wi - a], "x_source": src, "in_h1kvx": r["filename"] in kx_voice})
    # voices
    kab_rows = [json.loads(l) for l in open(S / "run/kab1b/kab_eval.jsonl", encoding="utf-8")]
    by_spk = collections.OrderedDict()
    for r in sorted(kab_rows, key=lambda r: h("kabvoice|" + r["filename"])):
        by_spk.setdefault(r["speaker"], r)
    kab_voices = [r["audio"] for r in by_spk.values()]
    ar_rows = [json.loads(l) for l in open(Path.home() / "disk/ft-audio/ar_donor_20261204/manifests/ar_eval.jsonl", encoding="utf-8")]
    ar_by = collections.OrderedDict()
    for r in sorted(ar_rows, key=lambda r: h("arvoice|" + r["filename"])):
        if 3.0 <= r["duration"] <= 12.0:
            ar_by.setdefault(r["speaker"], r)
    ar_voices = [r["audio"] for r in ar_by.values()]
    voice_of, ki = {}, 0
    for i, u in enumerate(units):
        if u in kx_voice:
            kv = kx_voice[u]
        else:
            kv = kab_voices[ki % len(kab_voices)]; ki += 1
        voice_of[u] = {"kab": kv, "ar": ar_voices[i % len(ar_voices)]}
    for p in pairs:
        p["kab_voice"] = voice_of[p["unit"]]["kab"]
        p["ar_voice"] = voice_of[p["unit"]]["ar"]
    for t in texts.values():
        u = t["text_id"].split("__", 2)[-1] if t["kind"] == "edited" else t["text_id"][len("ctl__"):]
        t["kab_voice"], t["ar_voice"] = voice_of[u]["kab"], voice_of[u]["ar"]
    counts = collections.Counter((p["x_source"], p["contrast"], p["language"]) for p in pairs)
    rep = {"schema": "u7-items/1", "builder": "regression/u7_redundancy/u7_items.py (h1_build logic)", "n_units": len(units),
           "n_pairs": len(pairs), "n_texts": len(texts), "units_by_source": dict(collections.Counter(texts[f"ctl__{u}"]["x_source"] for u in units)),
           "pairs_by_contrast": dict(collections.Counter(p["contrast"] for p in pairs)),
           "pairs_in_h1kvx": sum(p["in_h1kvx"] for p in pairs), "n_kab_voices": len({v["kab"] for v in voice_of.values()}),
           "n_ar_voices": len({v["ar"] for v in voice_of.values()}), "n_host_voices": len({t["prompt_audio"] for t in texts.values()}),
           "counts": {"|".join(k): n for k, n in sorted(counts.items())}, "pairs": pairs, "texts": list(texts.values())}
    out.write_text(json.dumps(rep, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in rep.items() if k not in ("pairs", "texts")}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
