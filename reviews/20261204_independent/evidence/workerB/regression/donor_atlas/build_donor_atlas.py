"""Donor-language phonetic atlas (UPB), six layers kept apart, one segmenter (stit.ipa-seg/1). CPU only, text only.

Row = contrast (marked|plain) x position (initial / medial / final, word level) x following-neighbour class (V / C / #).
Layers:
 1 theory      PHOIBLE-format inventories (allophoible.csv, read in place) + a curated stress / tone note   DOCUMENTED
 2 labels      token counts in the Mixed23 manifest and in the donor manifests on worker B, segmented with
               stit.segmentation.segment_word (stit.ipa-seg/1); weighted (every manifest row) and unique (path once)
                                                                                                             MEASURED
 3 real-speech instrument   validated calibration cells (registries cited)          MEASURED / DOCUMENTED / NO INSTRUMENT
 4 demonstrated by the backbone (generated speech, calibrated test)                 MEASURED or NOT MEASURED
 5 encoder accessibility (released UPB-23 vs realigned vs table)                    MEASURED or NOT MEASURED
 6 cross-lingual reuse (H1 / H1KV / H1KV-x)                                         MEASURED or NOT MEASURED
Layers 3-6 are transcribed from the cited result files (values copied, not recomputed); every entry carries its source.
Then a greedy set-cover over testable contrasts (instrument constraint, >= 2 independent languages) vs a conventional
selection at the same language count.

usage: build_donor_atlas.py OUT_DIR
"""
import collections
import csv
import json
import os
import re
import sys
import unicodedata
from pathlib import Path

HOME = Path.home()
sys.path.insert(0, str(HOME / "stit-integration" / "src"))
from stit.segmentation import CONTRACT, segment_word  # noqa: E402

MANIFEST = "/home/gabriele/frankenstein-lab/phon/pilot_xhsn/data_N/train_ipa.jsonl"
PHOIBLE = "/home/gabriele/frankenstein-lab/phon/allophant/pylib/allophant/package_data/allophoible.csv"
DONOR_MANIFESTS = {  # language -> (manifest, ipa field, language field, accepted values)
    "kab": (str(HOME / "fable-upb-staging/run/kab1b/kab_train.jsonl"), "ipa", "language", {"kab"}),
    "ta": (str(HOME / "fable-upb-staging/run/ta3/train.jsonl"), "ipa", "language", {"ta"}),
}
ARABIC_META = str(HOME / "disk/ft-audio/ar_a1/data.json")
OUT = Path(sys.argv[1] if len(sys.argv) > 1 else ".")

# ---------------------------------------------------------------- segment keys (declared equivalences)
DROP = {"͡", "͜", "̠", "̪", "̟", "̘", "̙", "̝", "̞", "̹", "̜",
        "̩"}  # tie bars, retraction / advancement, dental, syllabicity: ignored for matching (declared)
LENGTH = {"ː", "ˑ"}
EQUIV = ["ascii_g", "untie", "ignore_dental", "ignore_retraction", "ignore_syllabic", "breathy_diaeresis=ʱ",
         "ignore_length (except quantity rows)"]


def key(s, keep_length=False):
    s = unicodedata.normalize("NFD", s).replace("g", "ɡ").replace("̤", "ʱ").replace("'", "ʼ")
    s = "".join(ch for ch in s if ch not in DROP and (keep_length or ch not in LENGTH))
    return unicodedata.normalize("NFC", s)


VOWELS = set("aeiouyøœɛɔəɐɑɒæɨʉɯɪʊʏɤɵɘɜɞʌɶɚɝ")
SUPRA = set("ˈˌ˥˦˧˨˩ꜜꜛ")
TONE = set("˥˦˧˨˩ꜜꜛ")


def is_vowel(seg):
    b = unicodedata.normalize("NFD", seg)
    return bool(b) and b[0] in VOWELS


# ---------------------------------------------------------------- contrasts (marked | plain), by feature class
def C(cls, marked, plain, quantity=False, note=""):
    m = [marked] if isinstance(marked, str) else list(marked)
    p = [plain] if isinstance(plain, str) else list(plain)
    return {"id": f"{m[0]}|{p[0]}", "class": cls, "marked": m, "plain": p, "quantity": quantity, "note": note}


CONTRASTS = [
    # vowel quality
    C("vowel_quality", "y", "i"), C("vowel_quality", "ø", "e"), C("vowel_quality", "œ", "ɛ"),
    C("vowel_quality", "ɛ", "e"), C("vowel_quality", "ɔ", "o"), C("vowel_quality", "ɨ", "i"),
    C("vowel_quality", "ã", "a", note="nasal vowel"), C("vowel_quality", "ɛ̃", "ɛ", note="nasal vowel"),
    C("vowel_quality", "ɔ̃", "ɔ", note="nasal vowel"),
    # quantity
    C("quantity", "aː", "a", True), C("quantity", "iː", "i", True), C("quantity", "uː", "u", True),
    C("quantity", "eː", "e", True), C("quantity", "oː", "o", True),
    C("quantity", "tː", "t", True, "geminate"), C("quantity", "kː", "k", True, "geminate"),
    C("quantity", "sː", "s", True, "geminate"), C("quantity", "lː", "l", True, "geminate"),
    C("quantity", "nː", "n", True, "geminate"), C("quantity", "mː", "m", True, "geminate"),
    # retroflex
    C("retroflex", "ʈ", "t"), C("retroflex", "ɖ", "d"), C("retroflex", "ɳ", "n"), C("retroflex", "ɭ", "l"),
    C("retroflex", "ɻ", ["r", "ɹ", "ɾ"]), C("retroflex", "ʂ", ["ʃ", "s"]), C("retroflex", "ʐ", ["ʒ", "z"]),
    C("retroflex", "ɽ", "ɾ"),
    # uvular
    C("uvular", "q", "k"), C("uvular", "ɢ", "ɡ"), C("uvular", "χ", "x"), C("uvular", "ʁ", "ɣ"),
    # pharyngeal / emphatic
    C("pharyngeal_emphatic", "ħ", "h"), C("pharyngeal_emphatic", "ħ", "χ"), C("pharyngeal_emphatic", "ʕ", "ʔ"),
    C("pharyngeal_emphatic", "ʕ", "ħ"), C("pharyngeal_emphatic", "ʕ", "ʁ"),
    C("pharyngeal_emphatic", ["sˤ", "sˠ"], "s"), C("pharyngeal_emphatic", ["tˤ", "tˠ"], "t"),
    C("pharyngeal_emphatic", ["dˤ", "dˠ"], "d"), C("pharyngeal_emphatic", ["ðˤ", "ðˠ"], "ð"),
    C("pharyngeal_emphatic", ["zˤ", "zˠ"], "z"),
    # aspiration / phonation / voicing
    C("laryngeal", "pʰ", "p"), C("laryngeal", "tʰ", "t"), C("laryngeal", "kʰ", "k"), C("laryngeal", "t͡ʃʰ", "t͡ʃ"),
    C("laryngeal", "bʱ", "b", note="breathy"), C("laryngeal", "dʱ", "d", note="breathy"),
    C("laryngeal", "ɡʱ", "ɡ", note="breathy"),
    C("laryngeal", ["p͈", "pˀ"], "p", note="tense / fortis"), C("laryngeal", ["t͈", "tˀ"], "t", note="tense / fortis"),
    C("laryngeal", ["k͈", "kˀ"], "k", note="tense / fortis"),
    C("laryngeal", "b", "p", note="voicing (baseline)"), C("laryngeal", "d", "t", note="voicing (baseline)"),
    C("laryngeal", "ɡ", "k", note="voicing (baseline)"),
    # ejective / implosive / click
    C("ejective", "pʼ", "p"), C("ejective", "tʼ", "t"), C("ejective", "kʼ", "k"), C("ejective", "t͡sʼ", "t͡s"),
    C("ejective", "t͡ʃʼ", "t͡ʃ"), C("ejective", "sʼ", "s"), C("ejective", "qʼ", "q"),
    C("implosive", "ɓ", "b"), C("implosive", "ɗ", "d"), C("implosive", "ʄ", "ɟ"), C("implosive", "ɠ", "ɡ"),
    C("click", "ǀ", "k"), C("click", "ǃ", "k"), C("click", "ǁ", "k"), C("click", "ǂ", "k"),
    C("click", "ǃ", "ǀ", note="click place"),
    # secondary articulation
    C("secondary", "tʲ", "t"), C("secondary", "sʲ", "s"), C("secondary", "lʲ", "l"), C("secondary", "rʲ", "r"),
    C("secondary", "pʲ", "p"), C("secondary", "kʷ", "k"), C("secondary", "ɡʷ", "ɡ"), C("secondary", "sʷ", "s"),
    C("secondary", "zʷ", "z"), C("secondary", ["ɫ", "lˠ"], "l", note="velarised"),
    C("secondary", "k͡p", "k", note="labial-velar"), C("secondary", "ɡ͡b", "ɡ", note="labial-velar"),
    # lateral fricatives
    C("lateral_fricative", "ɬ", "l"), C("lateral_fricative", "ɬ", "s"), C("lateral_fricative", "ɮ", "l"),
    # meaningful combinations
    C("combination", "ʈʰ", "ʈ", note="retroflex x aspiration"), C("combination", "ɖʱ", "ɖ", note="retroflex x breathy"),
    C("combination", "kʷʼ", "kʼ", note="labialisation x ejective"), C("combination", "qʷ", "q", note="labialised uvular"),
    C("combination", "ǃʰ", "ǃ", note="click x aspiration"), C("combination", "ǃʱ", "ǃ", note="click x breathy"),
    C("combination", "ᵑǃ", "ǃ", note="click x nasal"), C("combination", "t͡sʷ", "t͡s", note="affricate x labialisation"),
    C("combination", "ʈ͡ʂ", "t͡s", note="retroflex affricate"), C("combination", "ʈ͡ʂʰ", "ʈ͡ʂ", note="retroflex affricate x aspiration"),
    C("combination", ["tˤː", "tˠː"], "tˤ", True, "emphatic x length"),
]
for c in CONTRASTS:
    c["mk"] = {key(x, c["quantity"]) for x in c["marked"]}
    c["pk"] = {key(x, c["quantity"]) for x in c["plain"]}
CLASS_ORDER = ["vowel_quality", "quantity", "stress_tone", "retroflex", "uvular", "pharyngeal_emphatic", "laryngeal",
               "ejective", "implosive", "click", "secondary", "lateral_fricative", "combination"]

# ---------------------------------------------------------------- languages
MIXED23 = ["am", "cs", "de", "en", "es", "et", "fr", "ha", "hi", "it", "ko", "lg", "nl", "pl", "pt", "ru", "rw", "sn",
           "sw", "tr", "xh", "yo", "zu"]
ISO = {"am": ["amh"], "cs": ["ces"], "de": ["deu"], "en": ["eng"], "es": ["spa"], "et": ["ekk"], "fr": ["fra"],
       "ha": ["hau"], "hi": ["hin"], "it": ["ita"], "ko": ["kor"], "lg": ["lug"], "nl": ["nld"], "pl": ["pol"],
       "pt": ["por"], "ru": ["rus"], "rw": ["kin"], "sn": ["sna"], "sw": ["swh"], "tr": ["tur"], "xh": ["xho"],
       "yo": ["yor"], "zu": ["zul"],
       # candidate donors (not in Mixed23)
       "ar": ["arb", "arz", "ary"], "kab": ["kab"], "ta": ["tam"], "ml": ["mal"], "pa": ["pan"], "te": ["tel"],
       "bn": ["ben"], "ur": ["urd"], "cmn": ["cmn"], "yue": ["yue"], "vi": ["vie"], "th": ["tha"], "ka": ["kat"],
       "he": ["heb"], "ig": ["ibo"], "wo": ["wol"], "sd": ["snd"], "lt": ["lit"], "om": ["gaz", "hae", "orm"]}
CANDIDATES = [k for k in ISO if k not in MIXED23]
# languages whose redundancy does not count as independent of each other (same cluster counts once)
CLUSTER = {"hi": "hindustani", "ur": "hindustani", "zu": "nguni", "xh": "nguni"}
# stress / tone typology: curated from standard phonological descriptions (DOCUMENTED-curated, not machine-checked)
STRESS = {"en": "lexical", "de": "lexical", "nl": "lexical", "it": "lexical", "es": "lexical", "pt": "lexical",
          "ru": "lexical", "he": "lexical", "lt": "lexical+pitch accent", "tr": "mostly final, lexical exceptions",
          "cs": "fixed initial", "et": "fixed initial", "pl": "fixed penultimate", "fr": "phrase-final (not lexical)",
          "ko": "none lexical", "hi": "weight-based (not contrastive)", "ur": "weight-based (not contrastive)",
          "ar": "weight-based", "kab": "not contrastive (documented weakly)", "ta": "initial (not contrastive)",
          "ml": "initial", "te": "initial", "bn": "initial", "ka": "not contrastive", "sw": "penultimate",
          "am": "not contrastive", "wo": "initial", "sd": "not contrastive", "om": "pitch accent", "pa": "tone (lexical)"}
TONE_LANG = {"yo": "register (3)", "ha": "register (2) + falling", "zu": "register + depressors", "xh": "register",
             "sn": "register (2)", "lg": "register (2)", "rw": "register (2)", "cmn": "contour (4)", "yue": "contour (6)",
             "vi": "contour + phonation (6)", "th": "contour (5)", "pa": "tone (3, from lost breathy voice)",
             "ig": "register (2) + downstep", "lt": "pitch accent", "om": "pitch accent"}


# ---------------------------------------------------------------- layer 1 corrections (declared, with reasons)
# Inventories whose variety is not the one available corpora record (counting them would credit a donor with phonemes
# its training speech will not contain).
EXCLUDE_INV = {"heb": {"2189": "Oriental (Mizrahi) dialect keeps ħ / ʕ; Modern Israeli Hebrew in public read-speech "
                               "corpora merges them (χ / ʔ): excluded"}}
# Curated additions where the only PHOIBLE-format inventory is incomplete for the variety (DOCUMENTED-curated).
CURATED_ADD = {"kab": {"phonemes": ["tˤ", "ðˤ", "zˤ", "sˤ", "rˤ", "ʕ", "ʁ", "ħ", "q", "χ", "ð", "θ", "tː", "kː", "sː",
                                    "lː", "nː", "mː", "tˤː"],
                       "why": "the single PHOIBLE-format Kabyle inventory omits the emphatics, ʕ and the spirantised "
                              "stops; standard descriptions of Kabyle and the audited orthography rules "
                              "(regression/kab_acq/kab_orthography_rules.json) list them"}}


# ---------------------------------------------------------------- layer 1: PHOIBLE-format inventories
def layer1():
    inv = collections.defaultdict(lambda: collections.defaultdict(set))  # iso -> inventory -> keys (phonemes)
    allo = collections.defaultdict(set)
    tones = collections.defaultdict(lambda: collections.defaultdict(int))
    names = {}
    with open(PHOIBLE, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            iso = r["ISO6393"]
            ph = r["Phoneme"]
            if r["InventoryID"] in EXCLUDE_INV.get(iso, {}):
                continue
            inv[iso][r["InventoryID"]].add(key(ph))
            inv[iso][r["InventoryID"]].add(key(ph, True))
            names[iso] = r["LanguageName"]
            if r["SegmentClass"] == "tone":
                tones[iso][r["InventoryID"]] += 1
            for a in (r.get("Allophones") or "").split():
                allo[iso].add(key(a))
                allo[iso].add(key(a, True))
    out = {}
    for iso, add in CURATED_ADD.items():
        for i in list(inv.get(iso, {})):
            inv[iso][i] |= {key(p) for p in add["phonemes"]} | {key(p, True) for p in add["phonemes"]}
    for lg, isos in ISO.items():
        invs = {f"{iso}:{i}": s for iso in isos for i, s in inv.get(iso, {}).items()}
        rows = {}
        for c in CONTRASTS:
            both = [n for n, s in invs.items() if (c["mk"] & s) and (c["pk"] & s)]
            mk_any = [n for n, s in invs.items() if c["mk"] & s]
            allo_only = any(c["mk"] & allo[iso] for iso in isos) and not mk_any
            status = ("DOCUMENTED" if both else "ALLOPHONIC_ONLY" if allo_only else
                      "MARKED_ONLY" if mk_any else "ABSENT" if invs else "NO_SOURCE")
            rows[c["id"]] = {"status": status, "inventories_with_both": len(both), "inventories": len(invs)}
        ntone = max([v for iso in isos for v in tones.get(iso, {}).values()] or [0])
        out[lg] = {"iso": isos, "names": sorted({names.get(i, "") for i in isos if i in names}),
                   "n_inventories": len(invs), "contrasts": rows,
                   "tone_segments_max": ntone, "tone_curated": TONE_LANG.get(lg), "stress_curated": STRESS.get(lg),
                   "excluded_inventories": {iso: EXCLUDE_INV[iso] for iso in isos if iso in EXCLUDE_INV},
                   "curated_additions": {iso: CURATED_ADD[iso] for iso in isos if iso in CURATED_ADD},
                   "evidence": "DOCUMENTED (PHOIBLE-format inventories, allophoible.csv read in place; stress / tone "
                               "typology curated from standard descriptions)" if invs else "NO_SOURCE"}
    return out


# ---------------------------------------------------------------- layer 2: label counts through stit.ipa-seg/1
LANG_RE = [re.compile(r"/data/([a-z]{2,3})(?:\.[a-z0-9_]+)?/"), re.compile(r"/mls_([a-z]{2})")]
MLS_SPK = re.compile(r"/mls_[a-z]{2,3}/audio/(\d+)_\d+_\d+\.")


def lang_of(r):
    lg = r.get("lang") or r.get("language")
    if lg:
        return lg
    for rx in LANG_RE:
        m = rx.search(r.get("path", ""))
        if m:
            return m.group(1)
    return None


def new_counter():
    return {"rows": 0, "rows_u": 0, "sec": 0.0, "sec_u": 0.0, "spk": set(), "spk_src": collections.Counter(),
            "seg": collections.Counter(), "seg_u": collections.Counter(),          # (key, pos, nb)
            "segL": collections.Counter(), "segL_u": collections.Counter(),        # length-kept key, (key, pos, nb)
            "stress": 0, "stress_u": 0, "tone": 0, "tone_u": 0}


def count_text(L, text, uniq):
    for w in (text or "").split():
        segs = segment_word(w)
        core = [s for s in segs if not (len(s) == 1 and s in SUPRA)]
        nst = sum(1 for s in segs if s in ("ˈ", "ˌ"))
        nto = sum(1 for s in segs if len(s) == 1 and s in TONE)
        L["stress"] += nst
        L["tone"] += nto
        if uniq:
            L["stress_u"] += nst
            L["tone_u"] += nto
        n = len(core)
        for i, s in enumerate(core):
            pos = "initial" if i == 0 else "final" if i == n - 1 else "medial"
            nb = "#" if i == n - 1 else ("V" if is_vowel(core[i + 1]) else "C")
            k, kl = key(s), key(s, True)
            L["seg"][(k, pos, nb)] += 1
            L["segL"][(kl, pos, nb)] += 1
            if uniq:
                L["seg_u"][(k, pos, nb)] += 1
                L["segL_u"][(kl, pos, nb)] += 1


def layer2_manifest():
    Ls = collections.defaultdict(new_counter)
    seen = set()
    with open(MANIFEST, encoding="utf-8") as f:
        for n, line in enumerate(f):
            r = json.loads(line)
            lg = lang_of(r)
            if lg is None:
                continue
            L = Ls[lg]
            p = r["path"]
            uniq = p not in seen
            seen.add(p)
            d = float(r.get("duration", 0))
            L["rows"] += 1
            L["sec"] += d
            if uniq:
                L["rows_u"] += 1
                L["sec_u"] += d
                m = MLS_SPK.search(p)
                if m:
                    L["spk"].add(m.group(1))
                    L["spk_src"]["mls_filename"] += 1
                else:
                    L["spk_src"]["unknown"] += 1
            count_text(L, r.get("transcript"), uniq)
            if n % 100000 == 0:
                print("manifest", n, flush=True)
    return Ls


def layer2_donors():
    Ls = {}
    for lg, (path, f_ipa, f_lang, ok) in DONOR_MANIFESTS.items():
        L = new_counter()
        seen = set()
        if not os.path.exists(path):
            continue
        with open(path, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                if r.get(f_lang) not in ok:
                    continue
                a = r.get("audio") or r.get("path")
                uniq = a not in seen
                seen.add(a)
                d = float(r.get("duration", 0))
                L["rows"] += 1
                L["sec"] += d
                if uniq:
                    L["rows_u"] += 1
                    L["sec_u"] += d
                    if r.get("speaker"):
                        L["spk"].add(r["speaker"])
                        L["spk_src"]["speaker_field"] += 1
                count_text(L, r.get(f_ipa), uniq)
        L["source"] = path
        Ls[lg] = L
    return Ls


def contrast_counts(L, c):
    """tokens of the marked and the plain member, weighted (w) and unique (u), by position x neighbour."""
    segw, segu = (L["segL"], L["segL_u"]) if c["quantity"] else (L["seg"], L["seg_u"])
    cells = collections.defaultdict(lambda: {"m_w": 0, "p_w": 0, "m_u": 0, "p_u": 0})
    for (k, pos, nb), v in segw.items():
        if k in c["mk"]:
            cells[(pos, nb)]["m_w"] += v
        elif k in c["pk"]:
            cells[(pos, nb)]["p_w"] += v
    for (k, pos, nb), v in segu.items():
        if k in c["mk"]:
            cells[(pos, nb)]["m_u"] += v
        elif k in c["pk"]:
            cells[(pos, nb)]["p_u"] += v
    tot = {x: sum(cl[x] for cl in cells.values()) for x in ("m_w", "p_w", "m_u", "p_u")}
    by_pos = collections.defaultdict(lambda: {"m_u": 0, "p_u": 0})
    for (pos, nb), cl in cells.items():
        by_pos[pos]["m_u"] += cl["m_u"]
        by_pos[pos]["p_u"] += cl["p_u"]
    return tot, {f"{pos}|{nb}": v for (pos, nb), v in sorted(cells.items())}, dict(by_pos)


LABEL_MIN_U = 50          # unique tokens of EACH member for a language to count as label support of a contrast
LABEL_DEFECTS = {("q|k", "ko"): "Korean 'q' labels: real-speech uvular posterior .0024 vs .68 Kabyle "
                                "(regression/stit_integration/q_check/q_posterior.json): excluded from support"}

# ---------------------------------------------------------------- layers 3-6: transcribed evidence (sources cited)
EB = "worker B regression/"
EA = "worker A regression/"
KAB_REG = EB + "kab_acq/probe_L12/validate/registry_{}.json"
TA_REG = EB + "stit_integration/ta_probe/validate_v2_L12/registry_{}.json"
# layer 3: instrument on real recordings (hidden-state L12 probes; status per context; AUC on held-out real speech)
L3 = {
    ("ħ|h", "kab"): ("validated: pooled .973, medial .982 (initial / final not tested)", KAB_REG.format("ħ_h")),
    ("ħ|χ", "kab"): ("validated: pooled 1.0, initial 1.0, medial 1.0", KAB_REG.format("ħ_χ")),
    ("ʕ|ħ", "kab"): ("validated: pooled .999, initial .998, medial .999", KAB_REG.format("ʕ_ħ")),
    ("ʕ|ʁ", "kab"): ("validated initial .996 / medial .995; pooled REJECTED", KAB_REG.format("ʕ_ʁ")),
    ("q|k", "kab"): ("validated: pooled 1.0, medial 1.0, final .996 (initial not tested)", KAB_REG.format("q_k")),
    ("zˤ|z", "kab"): ("validated: pooled .976, initial .978, medial .975", KAB_REG.format("zˤ_z")),
    ("sˤ|s", "kab"): ("validated: pooled .928, medial .931 (57 marked tokens)", KAB_REG.format("sˤ_s")),
    ("ðˤ|ð", "kab"): ("validated medial .953 / final .952; pooled REJECTED", KAB_REG.format("ðˤ_ð")),
    ("tˤ|t", "kab"): ("REJECTED (pooled; contexts not tested) -> NO VALID INSTRUMENT", KAB_REG.format("tˤ_t")),
    ("ɻ|r", "ta"): ("validated: pooled .999, medial .999; unseen-word / cross-corpus pass", TA_REG.format("ɻ_r")),
    ("ɖ|d", "ta"): ("validated: pooled 1.0, medial 1.0", TA_REG.format("ɖ_d")),
    ("ʈ|t", "ta"): ("validated medial .991; pooled REJECTED", TA_REG.format("ʈ_t")),
    ("ɭ|l", "ta"): ("validated pooled .93, final .986; medial REJECTED", TA_REG.format("ɭ_l")),
    ("ɳ|n", "ta"): ("REJECTED (pooled .90, medial .889) -> NO VALID INSTRUMENT", TA_REG.format("ɳ_n")),
    ("q|k", "ko"): ("LABEL DEFECT: recogniser uvular posterior on real Korean q-labelled onsets .0024 (n 259) vs "
                    "Kabyle q .68 (n 51); diagnostic, not a calibrated cell", EB + "stit_integration/q_check/q_posterior.json"),
    ("ǃ|k", "zu"): ("DEVELOPMENT (old lab, 2026-11-27, not re-verified): click PRESENCE detector, word level AUC .839; "
                    "type not separable (.53-.70)", ".work/atlas/PILOT_DESIGN.md §6.3"),
    ("ǃ|k", "xh"): ("DEVELOPMENT (old lab, not re-verified): click presence, word level AUC .892; presence only",
                    ".work/atlas/PILOT_DESIGN.md §6.3a"),
    ("zʷ|z", "sn"): ("DEVELOPMENT (old lab, not re-verified): centroid cue AUC .815, contexts a / i only",
                     ".work/atlas/PILOT_DESIGN.md §6.4a"),
}
L3_CLASS = {  # instrument status per class (what exists anywhere; what would be needed)
    "vowel_quality": ("PARTIAL", "phone recogniser realised-phone rates in the 6 content-calibrated languages (cs de en es fr it); "
                      "no per-contrast vowel cell", "F1/F2(/F3) formant cue or hidden-state probe per contrast, calibrated on real speech"),
    "quantity": ("NONE", "no valid length instrument (Beja / lg label-induced)", "duration measure on class-blind forced alignment, calibrated"),
    "stress_tone": ("NONE", "stress rejected (it AUC .642); Yoruba H/L AUC .767 group-level only, not validated",
                    "F0-contour classifier (tone), F0 + duration + intensity (stress), calibrated on real speech"),
    "retroflex": ("VALIDATED (ta)", "Tamil L12 probes: ɻ, ɖ, ʈ (medial), ɭ (pooled/final); ɳ rejected", "same recipe on Hindi real speech (U4) for redundancy"),
    "uvular": ("VALIDATED (kab q|k)", "Kabyle L12 q|k; ʁ only as ʕ|ʁ twin", "q|k probe validated on a second language (Arabic) and on non-Kabyle voices (U6)"),
    "pharyngeal_emphatic": ("VALIDATED (kab)", "Kabyle L12: ħ|h ħ|χ ʕ|ħ ʕ|ʁ zˤ|z sˤ|s ðˤ|ð; tˤ|t rejected", "cross-speaker / cross-language validation (U6, Arabic)"),
    "laryngeal": ("NONE", "aspiration / breathy / tense not measured anywhere", "VOT + following-vowel F0 (aspiration, tense), H1-H2 / CPP (breathy)"),
    "ejective": ("NONE", "ha ejective cue .64 not valid (old lab)", "burst / closure + glottal-release detector (VOT-like), calibrated"),
    "implosive": ("NONE", "ha implosive cue .61 not valid (old lab)", "voicing-during-closure / larynx-lowering amplitude contour"),
    "click": ("DEVELOPMENT (zu, xh presence)", "presence detector only; recogniser cannot emit clicks", "click-type (place) classifier; accompaniment cues"),
    "secondary": ("DEVELOPMENT (sn zʷ|z)", "Shona zʷ|z centroid cue (a / i contexts)", "F2-transition cue (palatalisation / velarisation), lip-rounding cue"),
    "lateral_fricative": ("NONE", "recogniser recall .00-.06 on ɬ (rejected)", "frication spectrum + laterality cue or probe"),
    "combination": ("NONE", "no combination cell anywhere", "joint cells of the component instruments"),
}
# layer 4: demonstrated by the backbone (generated speech, probes on held-out speakers; hit rate judged marked)
L4 = {
    ("ɻ|r", "ta"): ("base Mixed23 .10 -> adapter (B9 lora1500) .81, (B3 lora4000) .93; table-only 4000 .56: ACQUIRED (needs backbone)",
                    EB + "night/acquisition_costs.txt"),
    ("ɖ|d", "ta"): ("base .61 -> adapter .93; table-only .91: PRESENT via donor (Hindi) labels, reached by table alone (INFERRED donor reuse)",
                    EB + "night/acquisition_costs.txt"),
    ("ʈ|t", "ta"): ("base .65 -> adapter .88; table-only .88: as ɖ", EB + "night/acquisition_costs.txt"),
    ("ɭ|l", "ta"): ("base .66, adapter .80, real .73-.77: near real ceiling, does not discriminate", EB + "night/acquisition_costs.txt"),
    ("ħ|h", "kab"): ("base .37 -> K1 lora4000 .98 BUT twin h judged ħ .57 (FAIL); KC margin recipe h judged ħ .062",
                     EB + "night/acquisition_costs.txt; adapt_gate_KC-kab1c-twin-eval-*.txt"),
    ("q|k", "kab"): ("base .16 -> K1 .72 (fa .00): ACQUIRED", EB + "night/acquisition_costs.txt; " + EA + "night/KR4_kab_realign.txt"),
    ("zˤ|z", "kab"): ("base .16 -> K1 .95: ACQUIRED", EB + "night/acquisition_costs.txt"),
    ("ðˤ|ð", "kab"): ("base .06 -> K1 .95: ACQUIRED", EB + "night/acquisition_costs.txt"),
    ("sˤ|s", "kab"): ("base .00 -> K1 .55: PARTIAL", EB + "night/acquisition_costs.txt"),
    ("ʕ|ħ", "kab"): ("base .90 hit with fa .64-.74 (not discriminative) -> K1 1.00 / fa .01", EA + "night/KR4_kab_realign.txt"),
    ("ħ|χ", "kab"): ("base table .66 / fa .86 -> K1 .98 / fa .03", EA + "night/KR4_kab_realign.txt"),
    ("ʕ|ʁ", "kab"): ("base table .39 -> K1 .95 (medial cell)", EA + "night/KR4_kab_realign.txt"),
}
# layer 5: encoder accessibility
L5 = {
    ("ɻ|r", "ta"): ("adapted backbone: table .88 / released UPB-23 .18 / realigned (B5b, 800 steps) .92 / replay-only realign .11",
                    "NEXT.md B5, B5b; " + EA + "ta_acq/B5b_L12.json"),
    ("ɖ|d", "ta"): ("released encoder .95 = table .96 = real: reachable with no encoder training", "NEXT.md B5"),
    ("ʈ|t", "ta"): ("released .92 = table .92", "NEXT.md B5"),
    ("ɭ|l", "ta"): ("unmodified Mixed23 + released encoder .71 with no ɭ token (composition of known place + manner)", "NEXT.md B5"),
    ("q|k", "kab"): ("adapted: table .71 / released .23 / realigned (KR2) .78 / replay-realign .25", EA + "night/KR4_kab_realign.txt"),
    ("zˤ|z", "kab"): ("adapted: table .96 / released .00 / realigned .96", EA + "night/KR4_kab_realign.txt"),
    ("ðˤ|ð", "kab"): ("adapted: table .96 / released .00 / realigned .96 (realignment rows contained the phone: not composition)",
                      EA + "night/KR4_kab_realign.txt"),
    ("ħ|h", "kab"): ("adapted: table .99 / released .62 / realigned .99", EA + "night/KR4_kab_realign.txt"),
    ("ʕ|ʁ", "kab"): ("adapted: table .95 / released .52 / realigned .92", EA + "night/KR4_kab_realign.txt"),
}
L5_GLOBAL = ("strict holdouts on unmodified Mixed23 (phones withheld from encoder training): ɡ .856 vs shuffled .017; "
             "ʒ gap +.848; ɲ +.524 (composition over EXISTING capabilities)", EA + "night/Rx_summary.txt")
# layer 6: cross-lingual reuse (host = cs de en es fr it; candidate kab+realign; floor base+upb)
L6 = {
    ("q|k", "kab"): ("H1: host d .10 [.03,.18] vs Kabyle d .72 -> BOUND (60 pairs, 6 hosts). H1KV-x (96 pairs q|k+zˤ|z): host-voice d .146, "
                     "Kabyle-voice d .417, DID vs floor +.313 [.18,.44] -> V1 (voice-gated) supported",
                     EA + "night/H1_reuse.txt; H1KVX.txt"),
    ("zˤ|z", "kab"): ("H1: host d .21 [.08,.33] vs Kabyle .87 -> PARTIAL (38 pairs, de fr it usable). H1KV-x as above",
                      EA + "night/H1_reuse.txt; H1KVX.txt"),
    ("ħ|h", "kab"): ("H1: INCONCLUSIVE (no usable host cell; Kabyle in-language d only .40)", EA + "night/H1_reuse.txt"),
    ("ðˤ|ð", "kab"): ("H1: INCONCLUSIVE (no usable host cell)", EA + "night/H1_reuse.txt"),
    ("ʈ|t", "ta"): ("indirect: Tamil stops reached by a new table row on the frozen backbone (.88) where Hindi is the only "
                    "labelled donor -> INFERRED reuse of a Hindi-taught capability; no Hindi-ablation control", EB + "night/acquisition_costs.txt"),
    ("ɖ|d", "ta"): ("indirect, as ʈ|t (table-only .91)", EB + "night/acquisition_costs.txt"),
}

# ---------------------------------------------------------------- testability weight (instrument constraint)
PROBE_CLASSES = {"retroflex", "uvular", "pharyngeal_emphatic", "secondary", "lateral_fricative", "ejective", "implosive",
                 "laryngeal", "vowel_quality"}


def testability(c):
    """1.0 = a validated real-speech cell exists for this exact contrast somewhere; 0.5 = segmental contrast whose class
    has no validated cell but the hidden-state-probe recipe is portable (needs calibration on the donor's real speech:
    INSTRUMENT DEBT); 0.25 = development cue only; 0 = suprasegmental / quantity / combination (no instrument recipe)."""
    if any(cid == c["id"] and v[0].startswith("validated") for (cid, _), v in L3.items()):
        return 1.0
    if any(cid == c["id"] and v[0].startswith("DEVELOPMENT") for (cid, _), v in L3.items()):
        return 0.25
    if c["class"] in ("retroflex", "uvular", "pharyngeal_emphatic"):
        return 0.5
    if c["class"] in PROBE_CLASSES and not c["quantity"]:
        return 0.5
    return 0.0


# ---------------------------------------------------------------- donor data facts (for the set-cover)
DATA = {  # on-worker availability and what is known; anything else must be downloaded (owner decision)
    "kab": {"on_worker": True, "unique_h": None, "speakers": None, "source": "Common Voice kab (CC0), run/kab1b/kab_train.jsonl"},
    "ta": {"on_worker": True, "unique_h": None, "speakers": None, "source": "run/ta3/train.jsonl (two corpora, speaker field)"},
    "ar": {"on_worker": True, "unique_h": None, "speakers": None,
           "source": "~/disk/ft-audio/ar_a1 (CV17 ar CC0 + FLEURS ar_eg CC-BY-4.0) and ar_a2/masc; prepared by another agent"},
}
# conventional ranking: approximate first+second-language speaker population (standard references; rank only, DOCUMENTED)
POPULARITY = ["cmn", "ar", "bn", "ur", "pa", "te", "vi", "ta", "yue", "th", "ml", "ig", "om", "sd", "ka", "lt", "he",
              "kab", "wo"]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for c in CONTRASTS:
        c["testability"] = testability(c)
    L1 = layer1()
    print("layer1 done", flush=True)
    M = layer2_manifest()
    D = layer2_donors()
    print("layer2 done", flush=True)
    langs2 = {**{k: v for k, v in M.items()}, **D}
    lang_meta = {}
    for lg, L in langs2.items():
        lang_meta[lg] = {"rows_weighted": L["rows"], "rows_unique": L["rows_u"], "hours_weighted": round(L["sec"] / 3600, 2),
                         "hours_unique": round(L["sec_u"] / 3600, 2), "repeat_factor": round(L["sec"] / L["sec_u"], 2) if L["sec_u"] else None,
                         "speakers_identified": len(L["spk"]), "speaker_id_source": dict(L["spk_src"]),
                         "stress_marks_unique": L["stress_u"], "tone_letters_unique": L["tone_u"],
                         "source": L.get("source", MANIFEST)}
    if os.path.exists(ARABIC_META):
        lang_meta["ar"] = {"metadata_only": json.load(open(ARABIC_META)), "note": "no IPA manifest yet (another agent)"}
    rows = []
    support = collections.defaultdict(set)  # contrast -> languages with label support (layer 2)
    for c in CONTRASTS:
        r = {"contrast": c["id"], "class": c["class"], "marked": c["marked"], "plain": c["plain"], "note": c["note"],
             "testability": testability(c), "layer1": {}, "layer2": {}, "layer3": {}, "layer4": {}, "layer5": {}, "layer6": {}}
        for lg in list(ISO):
            r["layer1"][lg] = L1[lg]["contrasts"][c["id"]]
        for lg, L in langs2.items():
            tot, cells, by_pos = contrast_counts(L, c)
            if tot["m_w"] == 0 and tot["m_u"] == 0:
                continue
            ok = tot["m_u"] >= LABEL_MIN_U and tot["p_u"] >= LABEL_MIN_U
            defect = LABEL_DEFECTS.get((c["id"], lg))
            r["layer2"][lg] = {"marked_w": tot["m_w"], "plain_w": tot["p_w"], "marked_u": tot["m_u"], "plain_u": tot["p_u"],
                               "by_position_u": by_pos, "cells_u": {k: (v["m_u"], v["p_u"]) for k, v in cells.items()},
                               "label_support": bool(ok and not defect), "defect": defect}
            if ok and not defect and lg in MIXED23:
                support[c["id"]].add(lg)
        for layer, src in (("layer3", L3), ("layer4", L4), ("layer5", L5), ("layer6", L6)):
            for (cid, lg), (txt, path) in src.items():
                if cid == c["id"]:
                    r[layer][lg] = {"value": txt, "source": path}
        r["layer3_class"] = dict(zip(("status", "what_exists", "needed"), L3_CLASS[c["class"]]))
        rows.append(r)

    # stress / tone row (suprasegmental; label counts only)
    st = {"contrast": "stress|tone", "class": "stress_tone", "layer1": {lg: {"stress": L1[lg]["stress_curated"], "tone": L1[lg]["tone_curated"],
          "phoible_tone_segments": L1[lg]["tone_segments_max"]} for lg in ISO},
          "layer2": {lg: {"stress_marks_unique": m["stress_marks_unique"], "tone_letters_unique": m["tone_letters_unique"]}
                     for lg, m in lang_meta.items() if "stress_marks_unique" in m},
          "layer3_class": dict(zip(("status", "what_exists", "needed"), L3_CLASS["stress_tone"])), "testability": 0.0}

    # ------------------------------------------------------------ set-cover
    def clusters(langs):
        return {CLUSTER.get(x, x) for x in langs}

    def covers(lg, c):
        return L1[lg]["contrasts"][c["id"]]["status"] == "DOCUMENTED"

    base = {c["id"]: clusters(support[c["id"]]) for c in CONTRASTS}

    def gain(sel_cov, lg, c):
        if not covers(lg, c):
            return 0.0
        have = sel_cov[c["id"]]
        if CLUSTER.get(lg, lg) in have:
            return 0.0
        return c["testability"] * (min(2, len(have) + 1) - min(2, len(have)))

    def evaluate(order):
        cov = {k: set(v) for k, v in base.items()}
        steps = []
        for lg in order:
            g = sum(gain(cov, lg, c) for c in CONTRASTS)
            newly = [c["id"] for c in CONTRASTS if gain(cov, lg, c) > 0]
            for c in CONTRASTS:
                if covers(lg, c):
                    cov[c["id"]].add(CLUSTER.get(lg, lg))
            steps.append({"lang": lg, "marginal_testable_gain": round(g, 2), "contrasts_reaching_redundancy": newly})
        summ = {}
        for w, name in ((1.0, "validated_now"), (0.5, "probe_recipe_portable"), (0.25, "development_cue"), (0.0, "no_instrument")):
            cs = [c for c in CONTRASTS if c["testability"] == w]
            summ[name] = {"contrasts": len(cs), "with_2plus_independent_languages_documented":
                          sum(1 for c in cs if len(cov[c["id"]]) >= 2),
                          "baseline_mixed23_labels": sum(1 for c in cs if len(base[c["id"]]) >= 2)}
        classes_touched = sorted({c["class"] for c in CONTRASTS for s in steps if c["id"] in s["contrasts_reaching_redundancy"]})
        return {"order": order, "steps": steps, "summary": summ, "classes_gaining_redundancy": classes_touched,
                "weighted_score": round(sum(s["marginal_testable_gain"] for s in steps), 2)}

    def greedy(pool, k):
        cov = {kk: set(v) for kk, v in base.items()}
        order = []
        for _ in range(k):
            best = max(pool, key=lambda lg: (sum(gain(cov, lg, c) for c in CONTRASTS), DATA.get(lg, {}).get("on_worker", False), -POPULARITY.index(lg) if lg in POPULARITY else -99))
            if sum(gain(cov, best, c) for c in CONTRASTS) <= 0:
                break
            order.append(best)
            pool = [x for x in pool if x != best]
            for c in CONTRASTS:
                if covers(best, c):
                    cov[c["id"]].add(CLUSTER.get(best, best))
        return order

    pool = [x for x in CANDIDATES if L1[x]["n_inventories"] > 0]
    K = 6
    cover = greedy(pool, K)
    conv = [x for x in POPULARITY if x in pool][:len(cover)]
    on_worker = greedy([x for x in pool if DATA.get(x, {}).get("on_worker")], 3)
    # pilot variants: Tamil and Kabyle reserved as held-out onboarding probes (excluded from both arms)
    reserved = ["ta", "kab"]
    pool_r = [x for x in pool if x not in reserved]
    pilot = {}
    for k in (3, 4):
        cv = greedy(list(pool_r), k)
        cn = [x for x in POPULARITY if x in pool_r][:k]
        pilot[f"K{k}"] = {"coverage": evaluate(cv), "conventional": evaluate(cn)}
    setcover = {"pilot_reserved_ta_kab": pilot, "K": len(cover), "rule": "greedy: maximise sum over contrasts of testability weight x (new independent-language "
                "support up to 2), a language counting only if its PHOIBLE-format inventory documents BOTH members; "
                "baseline support = Mixed23 languages with >= %d unique label tokens of each member (Korean q excluded); "
                "zu/xh and hi/ur count as one cluster each" % LABEL_MIN_U,
                "coverage_optimised": evaluate(cover), "conventional_popularity": evaluate(conv),
                "on_worker_only": evaluate(on_worker), "pool": pool}
    out = {"schema": "upb-donor-atlas/1", "segmentation": CONTRACT, "equivalences": EQUIV, "manifest": MANIFEST,
           "phoible_source": PHOIBLE, "label_min_unique": LABEL_MIN_U, "languages": lang_meta,
           "layer1_languages": {lg: {k: v for k, v in L1[lg].items() if k != "contrasts"} for lg in L1},
           "rows": rows, "stress_tone": st, "layer5_global": L5_GLOBAL, "setcover": setcover,
           "evidence_labels": "layer1 DOCUMENTED; layer2 MEASURED (labels, not sound); layers 3-6 MEASURED where a source is cited, "
                              "otherwise NOT MEASURED / NO INSTRUMENT"}
    json.dump(out, open(OUT / "donor_atlas.json", "w"), ensure_ascii=False, indent=1)
    print(json.dumps(setcover, ensure_ascii=False, indent=1)[:6000])
    print("DONOR_ATLAS_DONE")


if __name__ == "__main__":
    main()
