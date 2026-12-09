"""U7 shared helpers (CPU, stdlib + STIT segmentation): pools, feature token counts.
Segmentation = STIT stit.ipa-seg/1 (copy stit_06ba2d8 used by the Arabic donor audit) with the declared equivalence
ignore_length (a geminate counts once). NEVER upb_iface.ipa.phone_string (merges emphatics)."""
import collections
import json
import sys
from pathlib import Path

S = Path.home() / "fable-upb-staging"
STIT_SRC = S / "regression/ar_donor/stit_06ba2d8/src"
sys.path.insert(0, str(STIT_SRC))
from stit.segmentation import segments, contract_header  # noqa: E402

EQUIV = ("ignore_length",)
MARKED = ["q", "ħ", "ʕ", "sˤ", "tˤ", "zˤ", "ðˤ"]
TWINS = ["k", "h", "s", "t", "z", "ð"]
REPORT = ["dˤ", "χ", "ʁ", "rˤ", "lˤ"]
POS = [f"{p}@{w}" for p in ("q", "k") for w in ("init", "med", "fin")]
FEATS = MARKED + TWINS + REPORT + POS
SUPRA = set("ˈˌ˥˦˧˨˩")
KAB_PLAN = S / "run/kab1b/plan.json"
KAB_TRAIN = S / "run/kab1b/kab_train.jsonl"
KAB_FULL = S / "run/kab1b/train.jsonl"
AR_DIR = Path.home() / "disk/ft-audio/ar_donor_20261204/manifests"
AR_FULL = AR_DIR / "ar_train_full.jsonl"
MIN_S, MAX_S = 2.0, 20.0
HARD_FLAGS = {"near_silent", "clipped", "low_snr", "silent"}


def counts(ipa):
    c = collections.Counter(segments(ipa, EQUIV))
    for w in ipa.split():  # word position of q / k (stress and tone items ignored)
        seg = [x for x in segments(w, EQUIV) if x not in SUPRA]
        for j, x in enumerate(seg):
            if x in ("q", "k"):
                c[f"{x}@{'init' if j == 0 else 'fin' if j == len(seg) - 1 else 'med'}"] += 1
    return {f: c.get(f, 0) for f in FEATS}


def read(p):
    return [json.loads(l) for l in open(p, encoding="utf-8")]


def kab_pool():
    """Kabyle training rows of kab1b (cv17-train), minus rows carrying a reserved novel word (keeps the in-language
    novel-word evaluation novel for every arm), minus rows outside 2-20 s."""
    plan = json.load(open(KAB_PLAN, encoding="utf-8"))
    novel = set(plan["novel_words"])
    out, drop = [], collections.Counter()
    for r in read(KAB_TRAIN):
        if novel & set(r["ipa"].split()):
            drop["novel_word"] += 1; continue
        if not (MIN_S <= r["duration"] <= MAX_S):
            drop["length"] += 1; continue
        out.append({**r, "_c": counts(r["ipa"])})
    return out, dict(drop)


def ar_pool():
    """Arabic CV17 donor rows with every vowel written (coordinator decision), 2-20 s, no scan flag."""
    out, drop = [], collections.Counter()
    for r in read(AR_FULL):
        if r.get("vowels") != "written":
            drop["vowels_guessed"] += 1; continue
        if not (MIN_S <= r["duration"] <= MAX_S):
            drop["length"] += 1; continue
        if set(r.get("scan_flags") or []) & HARD_FLAGS:  # same rule as Kabyle (kab_quality.py): hard flags only
            drop["scan_flag"] += 1; continue
        out.append({**r, "_c": counts(r["ipa"])})
    return out, dict(drop)


def by_speaker(rows):
    d = collections.defaultdict(list)
    for r in rows:
        d[r["speaker"]].append(r)
    return d


def summarise(rows):
    tok = collections.Counter()
    for r in rows:
        tok.update(r["_c"])
    spk = collections.Counter()
    for r in rows:
        spk[r["speaker"]] += r["duration"]
    h = sum(r["duration"] for r in rows) / 3600
    return {"rows": len(rows), "hours": round(h, 3), "speakers": len(spk),
            "max_speaker_share": round(max(spk.values()) / 3600 / h, 4) if rows else None,
            "tokens": {f: tok.get(f, 0) for f in FEATS},
            "langs": dict(collections.Counter(r["language"] for r in rows))}
