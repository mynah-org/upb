"""R-RETRO token adapter (CPU; PLAN_PDOSE_REPLICATION.md, PREREG_PDOSE_RRETRO.md). Converts the Tamil SSL probe token
export (ssl_probe_score.py with env PROBE_TOKENS_OUT: one line per probed phone, p = probability of the retroflex member)
into the token schema pdose_an.py reads (kab_probe_score.py --tokens-out): a "file" line per scored record and a "token"
line per probed phone with j = index in phone_string(ipa) (the scorer's index), sym, word position (initial / medial /
final from the IPA words, the scorer's own word mapping), status ok / not_located and scores {pair: logit(p)} (so
judged = score > 0 <=> p > .5, the frozen Tamil rule). Phones that are part of a tied affricate (d͡ʒ, t͡ʃ) are dropped:
the encoder segments them as one non-probed segment, so keeping them would break the ordinal pairing.
usage: pdose_ta_tokens.py GEN_RESULTS.json RAW_TOKENS.jsonl OUT_TOKENS.jsonl"""
import collections
import json
import math
import sys
import unicodedata
from pathlib import Path

S = Path.home() / "fable-upb-staging"
sys.path.insert(0, str(S / "fable-experiments"))
from upb_iface.ipa import BASES, phone_string  # noqa: E402

TIE = "͡"


def tied_flags(text):
    """phone_string(text) with, per output phone, whether a tie bar joins it to the next base (same loop as phone_string)."""
    out, flags, after_tie = [], [], False
    for ch in unicodedata.normalize("NFD", text):
        if ch == "g":
            ch = "ɡ"
        if ch in BASES:
            out.append(ch); flags.append(after_tie); after_tie = False
        elif ch == "ː" and out:
            out.append("ː"); flags.append(False)
        elif ch == TIE and flags:
            flags[-1] = True; after_tie = True
    return out, flags


def positions(ipa):
    pos = []
    for w in ipa.split():
        ph = phone_string(w)
        base_idx = [k for k, x in enumerate(ph) if x != "ː"]
        for k, x in enumerate(ph):
            if x == "ː":
                pos.append(None); continue
            if len(base_idx) == 1:
                pos.append("initial")
            elif k == base_idx[0]:
                pos.append("initial")
            elif k == base_idx[-1]:
                pos.append("final")
            else:
                pos.append("medial")
    return pos


def main():
    g = json.load(open(sys.argv[1], encoding="utf-8"))
    raw = collections.defaultdict(list)
    for line in open(sys.argv[2], encoding="utf-8"):
        r = json.loads(line)
        raw[(r["model"], r["filename"])].append(r)
    n_files = n_tok = n_drop = n_posfail = 0
    with open(sys.argv[3], "w", encoding="utf-8") as f:
        for rec in g["records"]:
            key = (rec["model"], rec["filename"])
            ph, tied = tied_flags(rec["ipa"])
            assert ph == phone_string(rec["ipa"]), rec["filename"]
            pos = positions(rec["ipa"])
            if len(pos) != len(ph):
                pos = [None] * len(ph); n_posfail += 1
            toks = raw.get(key, [])
            f.write(json.dumps({"rec": "file", "model": rec["model"], "filename": rec["filename"], "status": "ok" if toks else "no_probed_tokens",
                                "phones": ph}, ensure_ascii=False) + "\n"); n_files += 1
            for t in sorted(toks, key=lambda t: t["tok"]):
                j = int(t["tok"])
                if tied[j]:
                    n_drop += 1; continue
                p = t["p"]
                sc = None if p is None else math.log(max(p, 1e-6) / max(1 - p, 1e-6))
                f.write(json.dumps({"rec": "token", "model": rec["model"], "filename": rec["filename"], "j": j, "sym": t["phone"],
                                    "position": pos[j], "status": "ok" if p is not None else "not_located",
                                    "scores": {} if sc is None else {t["pair"]: round(sc, 5)}}, ensure_ascii=False) + "\n"); n_tok += 1
    print(json.dumps({"files": n_files, "tokens": n_tok, "dropped_affricate_tokens": n_drop, "position_map_failed_files": n_posfail}))
    print("PDOSE_TA_TOKENS_DONE")


if __name__ == "__main__":
    main()
