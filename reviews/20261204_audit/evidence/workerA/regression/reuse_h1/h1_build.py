"""H1 item builder (CPU, deterministic, no audio generated). Writes regression/reuse_h1/items.json.
(1) Host pairs from data/eval_clean/clean/test.jsonl (condition clean) + data/mls23clean/dev.jsonl (clean continuation splits; prompt != target): for each sentence a window of
    <= W words; edit slots = a PLAIN phone (k, z, ð, h, ʁ) at a WORD-MEDIAL phone position of a word that is neither the
    first nor the last of the window; the edit replaces that one phone with its Kabyle marked member (q, zˤ, ðˤ, ħ, ʕ)
    and is verified with stit expected_phones (the phone lists differ at exactly that index). One slot per contrast per
    sentence (the one closest to the window centre); pairs per contrast and pool capped, languages taken round-robin.
    Control = the same window unedited (shared by the sentence's edits). Host voice = the row's clean prompt, host tag.
(2) Nonce frames: VCV word-medial (and CV- initial for zˤ, -VC final for q / ðˤ) with host vowels, choosing vowel
    contexts that do NOT occur with the phone in the Kabyle rows of run/kab1b/train.jsonl (trigram / bigrams), inserted
    after the 2nd word of a 5-word host carrier; control = the same frame with the plain phone.
(3) 2x2 sub-sample: pairs of the listed contrasts, with a Kabyle voice prompt (kab_eval rows, cycled).
Also the token-interface finding: hf_v3 tokenizer pieces of control vs edited text, and whether the pieces carrying the
marked phone are table rows changed by the Kabyle delta.
usage: h1_build.py OUT.json [--cap-cal N] [--cap-exp N] [--sub2x2 q|k,zˤ|z] [--n2x2 40] [--realcal realcal.json]"""
import collections
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import h1_core as C  # noqa: E402

CAL = ["cs", "de", "en", "es", "fr", "it"]
EXP = ["nl", "pl", "pt", "ru"]
W = 8
VOWELS = {"it": "i e ɛ a o ɔ u", "es": "i e a o u", "fr": "i e ɛ a o ɔ u y ø", "de": "i e ɛ a o ɔ u y ø"}


def arg(name, default):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


def h(s):
    return int(hashlib.sha256(s.encode()).hexdigest(), 16)


def edits_of_word(w):
    """all single-phone edits plain->marked at a word-medial phone index, verified with expected_phones."""
    ctl = C.expected_phones(w)
    out = []
    for ci, ch in enumerate(w):
        if ch not in C.PLAIN_TO_PAIR:
            continue
        key = C.PLAIN_TO_PAIR[ch]
        mk = C.PAIRS[key][0]
        ew = w[:ci] + mk + w[ci + 1:]
        ed = C.expected_phones(ew)
        if len(ed) != len(ctl):
            continue
        diff = [j for j in range(len(ctl)) if ctl[j] != ed[j]]
        if len(diff) != 1 or ctl[diff[0]] != ch or ed[diff[0]] != mk:
            continue
        j = diff[0]
        if C.position(j, len(ctl)) != "medial":
            continue
        out.append((key, ci, j, ew))
    return out


def main():
    out = Path(sys.argv[1])
    cap = {"cal": int(arg("--cap-cal", 60)), "exp": int(arg("--cap-exp", 24))}
    sub_keys = arg("--sub2x2", "q|k,zˤ|z").split(",")
    n2x2 = int(arg("--n2x2", 40))
    rcal = json.load(open(arg("--realcal", ""), encoding="utf-8"))["cells"] if "--realcal" in sys.argv else None  # 2x2 only from usable host cells
    # ---- Kabyle seen contexts (all kab rows of run/kab1b/train.jsonl; length marks stripped)
    tri, big_l, big_r, init_b, fin_b = set(), set(), set(), set(), set()
    nkab = 0
    for line in open(C.S / "run/kab1b/train.jsonl", encoding="utf-8"):
        r = json.loads(line)
        if r["language"] != "kab":
            continue
        nkab += 1
        for w in r["ipa"].split():
            ph = [p.replace("ː", "") for p in C.expected_phones(w)]
            for j, p in enumerate(ph):
                L = ph[j - 1] if j > 0 else "#"
                R = ph[j + 1] if j + 1 < len(ph) else "#"
                tri.add((L, p, R))
                big_l.add((L, p))
                big_r.add((p, R))
    # ---- host sentences
    rows = [json.loads(l) for l in open(C.S / "data/eval_clean/clean/test.jsonl", encoding="utf-8")]
    rows = [r for r in rows if r.get("recovery", {}).get("condition") == "clean"]
    for line in open(C.S / "data/mls23clean/dev.jsonl", encoding="utf-8"):  # clean continuation splits (prompt = start, target = rest)
        r = json.loads(line)
        r["recovery"] = {"condition": "clean", "kind": "continuation(mls23clean/dev)"}
        rows.append(r)
    rows = [r for r in rows if r.get("prompt_audio") and r["prompt_audio"] != r["audio"] and r["language"] in CAL + EXP]
    assert len({r["filename"] for r in rows}) == len(rows), "duplicate filenames across sources"
    rows.sort(key=lambda r: h("h1|" + r["filename"]))
    sent = []
    for r in rows:
        words = r["ipa"].split()
        slots = [(wi, *e) for wi, w in enumerate(words) for e in edits_of_word(w)]
        best = None
        for a in range(0, max(1, len(words) - W + 1)):
            b = min(len(words), a + W)
            inside = [s for s in slots if a < s[0] < b - 1]
            sc = (len({s[1] for s in inside}), len(inside), -a)
            if best is None or sc > best[0]:
                best = (sc, a, b, inside)
        _, a, b, inside = best
        if not inside:
            continue
        cen = (a + b - 1) / 2
        chosen = {}  # contrast -> up to 2 slots in distinct words (the 2nd is used only after every sentence's 1st)
        for s in sorted(inside, key=lambda s: (abs(s[0] - cen), s[0], s[2])):
            lst = chosen.setdefault(s[1], [])
            if len(lst) < 2 and all(x[0] != s[0] for x in lst):
                lst.append(s)
        sent.append((r, a, b, chosen))
    pools = {"cal": CAL, "exp": EXP}
    pairs, texts = [], {}
    for pool, langs in pools.items():
        for key in C.PAIRS:
            cand = {lg: [(r, a, b, ch[key][k], k) for k in (0, 1) for (r, a, b, ch) in sent if r["language"] == lg and len(ch.get(key, [])) > k] for lg in langs}
            picked, k = [], 0
            while len(picked) < cap[pool] and any(cand.values()):
                lg = langs[k % len(langs)]
                k += 1
                if cand[lg]:
                    picked.append(cand[lg].pop(0))
            for r, a, b, (wi, _k, ci, j, ew), slot in picked:
                words = r["ipa"].split()[a:b]
                ewords = list(words)
                ewords[wi - a] = ew
                ph_c, meta = C.phones_of(words)
                ph_e, _ = C.phones_of(ewords)
                gj = next(n for n, m in enumerate(meta) if m[0] == wi - a and m[1] == j)
                assert ph_c[gj] == C.PAIRS[key][1] and ph_e[gj] == C.PAIRS[key][0] and sum(x != y for x, y in zip(ph_c, ph_e)) == 1 and len(ph_c) == len(ph_e)
                cid = f"ctl__{r['filename']}"
                eid = f"ed__{key}__{r['filename']}" + (f"__w{wi - a}" if slot else "")
                base = {"language": r["language"], "prompt_audio": r["prompt_audio"], "real_audio": r["audio"], "prompt_kind": r["recovery"]["kind"]}
                texts.setdefault(cid, {"text_id": cid, "kind": "control", "ipa": " ".join(words), **base})
                texts[eid] = {"text_id": eid, "kind": "edited", "ipa": " ".join(ewords), **base}
                pc = [p.replace("ː", "") for p in ph_c]
                L = pc[gj - 1] if meta[gj][1] > 0 else "#"
                R = pc[gj + 1] if gj + 1 < len(pc) and meta[gj + 1][0] == meta[gj][0] else "#"
                mk = C.PAIRS[key][0]
                pairs.append({"pair_id": f"{pool}__{key}__{r['filename']}" + (f"__w{wi - a}" if slot else ""), "slot": slot, "unit": r["filename"], "pool": pool, "contrast": key, "language": r["language"], "row": r["filename"],
                              "control": cid, "edited": eid, "phone_index": gj, "word_index": wi - a, "edited_word": ew, "control_word": words[wi - a],
                              "kab_context_seen": {"trigram": (L, mk, R) in tri, "left": (L, mk) in big_l, "right": (mk, R) in big_r}})
    # ---- nonce frames
    car_rows = {lg: [r for r in rows if r["language"] == lg and len(r["ipa"].split()) >= 5] for lg in VOWELS}
    nonce_specs = []
    for key, (mk, pl) in C.PAIRS.items():
        cands = []
        for lg, vs in VOWELS.items():
            for v1 in vs.split():
                for v2 in vs.split():
                    lvl = 2 if ((v1, mk) not in big_l and (mk, v2) not in big_r) else 1 if (v1, mk, v2) not in tri else 0
                    if lvl:
                        cands.append((lvl, "medial", lg, v1, v2))
            if key == "zˤ|z":
                for v1 in vs.split():
                    if ("#", mk) not in big_l or (mk, v1) not in big_r or ("#", mk, v1) not in tri:
                        lvl = 2 if (mk, v1) not in big_r else 1
                        cands.append((lvl, "initial", lg, v1, ""))
            if key in ("q|k", "ðˤ|ð"):
                for v1 in vs.split():
                    if (v1, mk, "#") not in tri:
                        lvl = 2 if (v1, mk) not in big_l else 1
                        cands.append((lvl, "final", lg, v1, ""))
        NN = {"q|k": (16, 0, 6), "zˤ|z": (16, 6, 0), "ʕ|ʁ": (16, 0, 0), "ðˤ|ð": (4, 0, 0), "ħ|h": (4, 0, 0)}[key]  # probe-unusable contrasts: descriptive only
        for posk, n in zip(("medial", "initial", "final"), NN):
            if n == 0:
                continue
            cs = sorted([c for c in cands if c[1] == posk], key=lambda c: (-c[0], h(f"nonce|{key}|{c}")))
            used_v, pick = set(), []
            for c in cs:  # spread over vowel pairs and host languages
                sig = (c[3], c[4])
                if sig in used_v:
                    continue
                used_v.add(sig)
                pick.append(c)
                if len(pick) >= n:
                    break
            nonce_specs += [(key, mk, pl) + c for c in pick]
    lang_counter = collections.Counter()
    for (key, mk, pl, lvl, posk, lg, v1, v2) in nonce_specs:
        def word(cons):
            if posk == "medial":
                return f"lˈ{v1}{cons}{v2}"
            if posk == "initial":
                return f"ˈ{cons}{v1}la"
            return f"lˈ{v1}{cons}"
        cr = car_rows[lg][lang_counter[lg] % len(car_rows[lg])]
        lang_counter[lg] += 1
        cw = cr["ipa"].split()[:5]
        nid = f"{key}__{posk}__{v1}{v2}__{lg}"
        we, wc = word(mk), word(pl)
        ewords, cwords = cw[:2] + [we] + cw[2:], cw[:2] + [wc] + cw[2:]
        ph_c, meta = C.phones_of(cwords)
        ph_e, _ = C.phones_of(ewords)
        gj = next(n for n, m in enumerate(meta) if m[0] == 2 and C.phones_of([wc])[0][m[1]] == pl)
        assert ph_e[gj] == mk and ph_c[gj] == pl and len(ph_c) == len(ph_e) and sum(x != y for x, y in zip(ph_c, ph_e)) == 1, (nid, ph_c, ph_e)
        base = {"language": lg, "prompt_audio": cr["prompt_audio"], "real_audio": cr["audio"], "prompt_kind": cr["recovery"]["kind"]}
        texts[f"nctl__{nid}"] = {"text_id": f"nctl__{nid}", "kind": "nonce_control", "ipa": " ".join(cwords), **base}
        texts[f"ned__{nid}"] = {"text_id": f"ned__{nid}", "kind": "nonce_edited", "ipa": " ".join(ewords), **base}
        pairs.append({"pair_id": f"nonce__{nid}", "pool": "nonce", "contrast": key, "language": lg, "row": cr["filename"], "control": f"nctl__{nid}",
                      "edited": f"ned__{nid}", "slot": 0, "unit": f"nonce__{nid}", "phone_index": gj, "word_index": 2, "edited_word": we, "control_word": wc, "nonce_position": posk,
                      "kab_novelty_level": lvl, "kab_novelty": "both bigrams unseen" if lvl == 2 else "trigram unseen"})
    # ---- 2x2 sub-sample (calibrated pool, listed contrasts, hash order, balanced)
    kab_rows = [json.loads(l) for l in open(C.S / "run/kab1b/kab_eval.jsonl", encoding="utf-8")]
    by_spk = collections.OrderedDict()
    for r in sorted(kab_rows, key=lambda r: h("kabvoice|" + r["filename"])):
        by_spk.setdefault(r["speaker"], r)
    kab_voices = [r["audio"] for r in by_spk.values()]
    sub = []
    for key in sub_keys:
        cs = sorted([p for p in pairs if p["pool"] == "cal" and p["contrast"] == key and (rcal is None or rcal.get(f"{p['language']}|{key}|medial", {}).get("usable"))],
                    key=lambda p: h("2x2|" + p["pair_id"]))
        sub += cs[: n2x2 // len(sub_keys)]
    for i, p in enumerate(sub):
        p["sub2x2"] = True
        p["kab_voice"] = kab_voices[i % len(kab_voices)]
    # ---- token interface (hf_v3 tokenizer; rows changed by the Kabyle delta's table tensor)
    from tokenizers import Tokenizer
    from safetensors import safe_open
    tok = Tokenizer.from_file(str(C.E / "upb-remote/hf_v3/tokenizer.json"))
    f = safe_open(str(C.S / "checkpoints/kab1b_deltas/lora/delta_004000.safetensors"), "pt")
    emb = f.get_tensor("conditioner.embed.weight")
    changed = set((emb.abs().sum(1) > 0).nonzero().flatten().tolist())
    unk = tok.token_to_id("<unk>")
    for p in pairs:
        ce, ee = tok.encode(texts[p["control"]]["ipa"]), tok.encode(texts[p["edited"]]["ipa"])
        wc, we = tok.encode(p["control_word"]), tok.encode(p["edited_word"])
        mk = C.PAIRS[p["contrast"]][0]
        mark_pieces = [t for t in we.tokens if any(ch in t for ch in mk if ch not in "ˤ") or (mk.endswith("ˤ") and "ˤ" in t)]
        mark_ids = [tok.token_to_id(t) for t in mark_pieces]
        p["tokens"] = {"control_word": wc.tokens, "edited_word": we.tokens, "marked_pieces": mark_pieces,
                       "marked_pieces_rows_changed_by_delta": [i in changed for i in mark_ids],
                       "neighbour_segmentation_changed": len(wc.tokens) != len(we.tokens) or sum(a != b for a, b in zip(wc.tokens, we.tokens)) > 1,
                       "unk_in_edited": unk is not None and unk in ee.ids, "n_tokens_control": len(ce.ids), "n_tokens_edited": len(ee.ids)}
    # ---- write
    counts = collections.Counter((p["pool"], p["contrast"]) for p in pairs)
    by_lang = collections.Counter((p["pool"], p["contrast"], p["language"]) for p in pairs)
    rep = {"schema": "h1-items/1", "window_words": W, "kab_rows_for_seen_contexts": nkab, "caps": cap, "sub2x2_contrasts": sub_keys,
           "counts": {f"{a}|{b}": n for (a, b), n in sorted(counts.items())},
           "counts_by_language": {f"{a}|{b}|{c}": n for (a, b, c), n in sorted(by_lang.items())},
           "n_texts": len(texts), "n_texts_by_kind": dict(collections.Counter(t["kind"] for t in texts.values())),
           "n_sub2x2_pairs": len(sub), "table_rows_changed_by_delta": len(changed), "pairs": pairs, "texts": list(texts.values())}
    out.write_text(json.dumps(rep, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: rep[k] for k in ("counts", "n_texts", "n_texts_by_kind", "n_sub2x2_pairs", "table_rows_changed_by_delta", "kab_rows_for_seen_contexts")}, ensure_ascii=False, indent=1))
    print(json.dumps(rep["counts_by_language"], ensure_ascii=False))


if __name__ == "__main__":
    main()
