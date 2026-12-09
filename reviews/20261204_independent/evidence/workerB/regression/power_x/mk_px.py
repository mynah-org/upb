#!/usr/bin/env python3
"""Extended independent evaluation sets (power follow-up, 2026-12-04). CPU. New files only.

Builds run/kab1c_x, run/kab1b_x, run/ta3_x. Each extended plan is a byte-for-byte copy of the source plan's
schema / spec / segmentation / seed / novel_words / every TRAIN role; only the eval roles change:
  eval roles = ALL rows of the source plan's eval roles (the first 120 per role were evaluated before; the rest were
  planned evaluation rows never generated) + NEW rows appended at the end of eval_twin (fields filename, language,
  speaker, text only: no phone_index -> no recogniser target; probes are the readout).
NEW rows (never in any manifest of run/kab1*, run/ta*, run/cum_tk*; never a training row; speaker not a training
speaker):
  Kabyle: Common Voice 17 TEST split clips (shard kab_test_0) not in run/kab1 manifests, sentence (normalised spelling)
    absent from the full CV train.tsv and from every existing Kabyle eval sentence, with >= 1 UNFLAGGED plain h token;
    words with a Latin digraph spelling (ch sh ph th gh kh) are rejected (the 'chafaa' G2P error); <= 3 items per
    speaker, speakers that are not existing eval speakers first; each speaker also contributes >= 1 non-item prompt clip.
  Tamil: OpenSLR line_index clips of the ta3 EVAL speakers (none is a training speaker) not in any Tamil manifest, 2-12 s,
    espeak-ng G2P + the mk_ta2 alveolar-geminate fix; SHORT = <= 16 recogniser phones (phone_string); LONG = > 16; all
    short clips, and per speaker as many long clips as short ones (stable hash order).
Prompt isolation: new rows carry speaker "<speaker>#px" so assign_prompts draws their prompt only among new rows of the
same real speaker (independent same-speaker recordings, never overlapping the target) and the ORIGINAL items keep exactly
the prompts of the original evaluations (their mate pools are unchanged). The real speaker is kept in "speaker_real".
usage: mk_px.py [--list-only]
"""
import collections, hashlib, json, sys, io, tarfile
from pathlib import Path

S = Path.home() / "fable-upb-staging"; R = S / "run"; O = S / "regression/power_x"
sys.path[:0] = [str(S / "regression/kab_acq"), str(S / "fable-experiments")]
LIST_ONLY = "--list-only" in sys.argv
h = lambda s: int(hashlib.sha256(s.encode()).hexdigest()[:8], 16)
J = lambda p: json.loads(Path(p).read_text(encoding="utf-8"))
def rows(p): return [json.loads(l) for l in open(p, encoding="utf-8")]
def wj(p, x): Path(p).write_text(json.dumps(x, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
def wl(p, xs): Path(p).write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in xs), encoding="utf-8")
from upb_iface.ipa import phone_string  # noqa: E402

audit = {"built": __import__("time").strftime("%Y-%m-%dT%H:%M:%S")}
# ------------------------------------------------------------------ every manifest row ever used (exclusion set)
used_files, used_spk_train = set(), set()
for d in list(R.glob("kab1*")) + list(R.glob("ta*")) + list(R.glob("cum_tk*")):
    for f in list(d.glob("*.jsonl")) + list(d.glob("*/*.jsonl")):
        if d.name.endswith("_x"): continue
        try:
            for r in rows(f): used_files.add(r["filename"])
        except Exception: pass
for f in (R / "kab1c/train.jsonl", R / "kab1b/train.jsonl", R / "ta3/train.jsonl", R / "kab1/kab_train.jsonl"):
    for r in rows(f): used_spk_train.add(r["speaker"])
audit["excluded_filenames"] = len(used_files)

# ------------------------------------------------------------------ Kabyle
import kab_build, kab_g2p, prepare_cv  # noqa: E402
dur = prepare_cv.durations((kab_build.TSV / "clip_durations.tsv").read_text(encoding="utf-8"))
allowed = set(kab_build.members(kab_build.TARS["test"][0], R / "kab1/members_kab_test_0.json"))
sk = collections.Counter()
te = kab_build.candidates("test", dur, allowed, sk)
train_clients = set(); full_train_txt = set()
for r in prepare_cv.rows_of((kab_build.TSV / "train.tsv").read_text(encoding="utf-8"), dur, 10 ** 9):
    train_clients.add(r["speaker"]); full_train_txt.add(" ".join(kab_g2p.words_of(r["text"])))
kev = rows(R / "kab1/kab_eval.jsonl"); ev_spell = {r["spelling"] for r in kev}; ev_spk = {r["speaker"] for r in kev}
DIG = ("ch", "sh", "ph", "th", "gh", "kh")
def h_tokens(r):
    n = 0
    for sw, fl in zip(r["spelling"].split(), r["flags"]):
        ph, _ = kab_g2p.word(sw)
        if any(d in sw for d in DIG): continue
        n += sum(1 for p, f in zip(ph, fl) if p == "h" and not f)
    return n
pool = []
for r in te:
    spk = "kab-" + r["speaker"][:12]; fn = Path(r["clip"]).stem
    if fn in used_files: sk["k_used_file"] += 1; continue
    if r["speaker"] in train_clients or spk in used_spk_train: sk["k_train_speaker"] += 1; continue
    if r["spelling"] in full_train_txt: sk["k_train_sentence"] += 1; continue
    if r["spelling"] in ev_spell: sk["k_eval_sentence"] += 1; continue
    pool.append({**r, "spk": spk, "fn": fn, "nh": h_tokens(r)})
seen_sent = set(); pool2 = []
for r in sorted(pool, key=lambda r: h(r["fn"])):
    if r["spelling"] in seen_sent: sk["k_dup_sentence"] += 1; continue
    seen_sent.add(r["spelling"]); pool2.append(r)
by = collections.defaultdict(list)
for r in pool2: by[r["spk"]].append(r)
order = sorted(by, key=lambda s: (s in ev_spk, h(s)))
items, prompts = [], []
MAXH, CAP = 240, 3
for s in order:
    hs = [r for r in by[s] if r["nh"] > 0][:CAP]; rest = [r for r in by[s] if r["nh"] == 0]
    if not hs: continue
    if not rest and len(hs) < 2: continue  # needs a same-speaker mate
    if len(items) + len(hs) > MAXH: hs = hs[: MAXH - len(items)]
    if not hs: break
    items += hs; prompts += rest[:1]
    if len(items) >= MAXH: break
audit["kab"] = {"skipped": dict(sk), "pool_sentences": len(pool2), "pool_h_sentences": sum(r["nh"] > 0 for r in pool2),
                "pool_h_speakers": len({r["spk"] for r in pool2 if r["nh"] > 0}),
                "items": len(items), "item_h_tokens": sum(r["nh"] for r in items), "items_speakers": len({r["spk"] for r in items}),
                "items_speakers_also_existing_eval": len({r["spk"] for r in items} & ev_spk), "prompt_only_rows": len(prompts)}
# ------------------------------------------------------------------ Tamil
from r1_newlang import espeak_g2p  # noqa: E402
import soundfile as sf  # noqa: E402
def fix(text, ipa):
    tw, iw = text.split(), ipa.split()
    if len(tw) != len(iw): return ipa
    out = []
    for t, i in zip(tw, iw):
        extra = i.count("ʈ") + i.count("ɖ") - t.count("ட")
        while extra > 0 and "ʈr" in i: i = i.replace("ʈr", "tr", 1); extra -= 1
        out.append(i)
    return " ".join(out)
espeak_g2p.set_voice("ta")
ta3 = J(R / "ta3/plan.json"); ta_ev = rows(R / "ta3/eval.jsonl"); ta_tr = rows(R / "ta3/train.jsonl")
ev_spk_ta = {r["speaker"] for r in ta_ev if r["language"] == "ta"}; tr_spk_ta = {r["speaker"] for r in ta_tr if r["language"] == "ta"}
assert not ev_spk_ta & tr_spk_ta
tr_text = {r.get("text") for r in ta_tr if r["language"] == "ta"}; ev_text = {r.get("text") for r in ta_ev if r["language"] == "ta"}
tk = collections.Counter(); tpool = collections.defaultdict(list)
for g in ("female", "male"):
    for line in open(S / f"data/ta_raw/line_index_{g}.tsv", encoding="utf-8"):
        name, _, text = line.rstrip("\n").partition("\t"); name = name.strip(); text = text.strip()
        pre, sp = name.split("_")[:2]; spk = f"ta-{pre}{sp}"
        if name in used_files: tk["t_used_file"] += 1; continue
        if spk not in ev_spk_ta and spk not in tr_spk_ta: tk["t_unknown_speaker"] += 1; continue
        wav = S / f"data/ta_raw/wav/{name}.wav"
        if not wav.exists(): tk["t_no_audio"] += 1; continue
        inf = sf.info(str(wav)); d = inf.frames / inf.samplerate
        if not 2.0 <= d <= 12.0: tk["t_duration"] += 1; continue
        ipa = espeak_g2p.text_ipa(text)
        if not ipa or "(" in ipa: tk["t_g2p"] += 1; continue
        ipa = fix(text, ipa); n = len(phone_string(ipa))
        tpool[spk].append({"filename": name, "audio": str(wav), "ipa": ipa, "language": "ta", "speaker": spk + "#px",
                           "speaker_real": spk, "duration": round(d, 3), "text": text, "ipa_g2p": ipa, "n_phones": n,
                           "sentence_in_training": text in tr_text, "sentence_in_eval": text in ev_text, "source": "slr-ta-px"})
titems, tprompt = [], []
tr_by_spk = collections.defaultdict(list)
for r in ta_tr:
    if r["language"] == "ta": tr_by_spk[r["speaker"]].append(r)
for spk in sorted(tpool):
    rs = sorted(tpool[spk], key=lambda r: h(r["filename"]))
    sh = [r for r in rs if r["n_phones"] <= 16]; lo_all = [r for r in rs if r["n_phones"] > 16]
    if spk in ev_spk_ta:
        # eval speakers: every short clip; long clips matched in number to the short ones, or 10 if the speaker has none
        lo = lo_all[: len(sh)] if sh else lo_all[:10]
        for r in sh: r["px_class"] = "short"
        for r in lo: r["px_class"] = "long" if sh else "long_other_speaker"
        its = sh + lo
        rest = [r for r in rs if r not in its]
        if len(its) + len(rest[:1]) < 2: continue
        titems += its; tprompt += rest[:1]
    else:
        # training speakers (speaker overlap, row-disjoint): short clips only; prompt = one of the speaker's TRAINING clips
        # (prompt only, never a target), added to the manifest under the #px key
        if not sh: continue
        for r in sh: r["px_class"] = "short_training_speaker"
        mate = sorted(tr_by_spk[spk], key=lambda r: h(r["filename"]))[:1]
        pr = [r for r in rs if r not in sh][:1] or [{**m, "speaker": spk + "#px", "speaker_real": spk, "prompt_only_training_row": True} for m in mate]
        if len(sh) + len(pr) < 2: continue
        titems += sh; tprompt += pr
audit["ta"] = {"skipped": dict(tk), "pool": sum(len(v) for v in tpool.values()), "pool_speakers": len(tpool),
               "items": len(titems), "by_class": dict(collections.Counter(r["px_class"] for r in titems)),
               "speakers_by_class": {c: len({r["speaker_real"] for r in titems if r["px_class"] == c}) for c in {r["px_class"] for r in titems}},
               "short_speakers": len({r["speaker_real"] for r in titems if r["px_class"] == "short"}),
               "items_speakers": len({r["speaker_real"] for r in titems}),
               "short_sentence_in_training": sum(r["sentence_in_training"] for r in titems if r["px_class"] == "short"),
               "items_sentence_in_training": sum(r["sentence_in_training"] for r in titems),
               "short_per_speaker": dict(collections.Counter(r["speaker_real"] for r in titems if r["px_class"] == "short")),
               "prompt_only_rows": len(tprompt)}
print(json.dumps(audit, ensure_ascii=False, indent=1))
if LIST_ONLY:
    sys.exit(0)

# ------------------------------------------------------------------ Kabyle audio + rows
W = S / "data/kab_raw/wav_px"; W.mkdir(parents=True, exist_ok=True)
got = kab_build.extract((str(kab_build.TARS["test"][0]), {r["clip"] for r in items + prompts}, str(W)))
def krow(r):
    p, d, sr = got[r["clip"]]
    return {"filename": r["fn"], "audio": p, "ipa": r["ipa"], "language": "kab", "speaker": r["spk"] + "#px",
            "speaker_real": r["spk"], "duration": d, "text": r["text"], "ipa_g2p": r["ipa"], "spelling": r["spelling"],
            "ipa_flags": r["flags"], "sample_rate": sr, "source": "cv17-test-px", "h_tokens_unflagged": r["nh"]}
k_items = [krow(r) for r in items if r["clip"] in got]; k_prompts = [krow(r) for r in prompts if r["clip"] in got]
audit["kab"]["items_with_audio"] = len(k_items); audit["kab"]["prompt_rows_with_audio"] = len(k_prompts)
newrole = lambda rs: [{"filename": r["filename"], "language": r["language"], "speaker": r["speaker"], "text": r["ipa"],
                       "px_new": True, **({"px_class": r["px_class"]} if "px_class" in r else {})} for r in rs]

def build(src, dst, new_items, new_manifest_rows, eval_filter=None, extra_files=()):
    P = J(R / src / "plan.json"); D = R / dst; D.mkdir(parents=True, exist_ok=False)
    Q = json.loads(json.dumps(P))
    for k in list(Q["roles"]):
        if k.startswith("eval") and eval_filter is not None:
            Q["roles"][k] = [it for i, it in enumerate(P["roles"][k]) if eval_filter(k, i, it)]
    Q["roles"]["eval_twin"] = Q["roles"].get("eval_twin", []) + newrole(new_items)
    Q.setdefault("audit", {})["power_x_extension"] = {"source_plan": f"run/{src}/plan.json",
        "source_plan_sha256": hashlib.sha256((R / src / "plan.json").read_bytes()).hexdigest(),
        "new_eval_rows": len(new_items), "eval_role_sizes": {k: len(v) for k, v in Q["roles"].items() if k.startswith("eval")},
        "builder": "regression/power_x/mk_px.py"}
    for k in Q:  # contract: everything except eval roles / audit identical
        if k not in ("roles", "audit"): assert Q[k] == P[k], k
    for k in P["roles"]:
        if not k.startswith("eval"): assert Q["roles"][k] == P["roles"][k], k
    trf = {it["filename"] for k, v in Q["roles"].items() if not k.startswith("eval") for it in v}
    trs = {it["speaker"] for k, v in Q["roles"].items() if not k.startswith("eval") for it in v}
    for k, v in Q["roles"].items():
        if k.startswith("eval"):
            for it in v:
                assert it["filename"] not in trf, it["filename"]
                if it.get("px_new"):
                    assert it["filename"] not in used_files
                    assert it.get("px_class") == "short_training_speaker" or it["speaker"].split("#")[0] not in trs
    wj(D / "plan.json", Q)
    ev = rows(R / src / "eval.jsonl"); names = {r["filename"] for r in ev}
    assert not names & {r["filename"] for r in new_manifest_rows}
    wl(D / "eval.jsonl", ev + new_manifest_rows)
    for f in ("train.jsonl", "spec.json") + tuple(extra_files):
        if (R / src / f).exists(): (D / f).write_bytes((R / src / f).read_bytes())
    return {k: len(v) for k, v in Q["roles"].items() if k.startswith("eval")}

kman = k_items + k_prompts
audit["plans"] = {}
audit["plans"]["kab1c_x"] = build("kab1c", "kab1c_x", k_items, kman, None, ("kab_train.jsonl",))
(R / "kab1c_x/kab_eval.jsonl").write_text((R / "kab1c/kab_eval.jsonl").read_text(encoding="utf-8")
                                          + "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in kman), encoding="utf-8")
# K1 reference (kab1b): original first-120 per role + every h-bearing Kabyle eval row + the new items
kb_ev = {r["filename"]: r for r in rows(R / "kab1b/eval.jsonl")}
def hb(it): return "h" in kb_ev.get(it["filename"], {}).get("ipa", "").replace("ħ", "")
pb, pc = J(R / "kab1b/plan.json"), J(R / "kab1c/plan.json")
for k in pb["roles"]:
    if k.startswith("eval"): assert pb["roles"][k] == pc["roles"][k], k
audit["plans"]["kab1b_x"] = build("kab1b", "kab1b_x", k_items, kman, lambda k, i, it: i < 120 or (k != "eval_replay" and hb(it)), ("kab_train.jsonl",))
(R / "kab1b_x/kab_eval.jsonl").write_text((R / "kab1b/kab_eval.jsonl").read_text(encoding="utf-8")
                                          + "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in kman), encoding="utf-8")
audit["plans"]["ta3_x"] = build("ta3", "ta3_x", titems, titems + tprompt, None, ("replay_split_audit.json",))
wj(O / "mk_px_audit.json", audit)
print(json.dumps(audit["plans"], indent=1)); print("MK_PX_DONE")
