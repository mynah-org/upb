"""Tokenizer coverage of the Kabyle target symbols: own token or byte fallback; and the training segmenter view."""
import json, sys
from pathlib import Path
S = Path.home() / "fable-upb-staging"; sys.path[:0] = [str(S / "fable-experiments")]
from tokenizers import Tokenizer
from upb_iface.ipa import phone_string
tok = Tokenizer.from_file(str(Path.home() / "upb-remote-evacuation-20261129/upb-remote/hf_v3/tokenizer.json"))
out = {}
for s in ["ħ", "ʕ", "tˤ", "dˤ", "sˤ", "zˤ", "q", "χ", "ʁ", "ɣ", "x", "ʔ", "h", "t", "d", "s", "z", "k", "ʃ", "ʒ", "β", "ð", "θ", "ə", "tː", "tˤː", "aħa", "aʕa", "atˤa", "aqa", "aχa", "θaqbajlitθ"]:
    e = tok.encode(s); out[s] = {"tokens": e.tokens, "byte_fallback": any(t.startswith("<0x") for t in e.tokens), "segmenter": phone_string(s)}
    print(repr(s), e.tokens, phone_string(s))
json.dump(out, open(S / "regression/kab_acq/tokenizer_coverage.json", "w"), ensure_ascii=False, indent=1)
