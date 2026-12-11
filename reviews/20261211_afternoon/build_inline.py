"""Build one inlined, sanitised review prompt: build_inline.py PROMPT.md OUT.md FILE[=LABEL] ...
Refuses a bundle above the size at which the headless reviewer truncated its input (see the ledger, NFR-15)."""
import re, sys
from pathlib import Path
LIMIT = 150_000
def clean(s):
    s = re.sub(r"/home/[a-z]+", "/home/user", s)
    s = re.sub(r"/Users/[A-Za-z]+", "/home/user", s)
    s = re.sub(r"\b192\.168\.\d+\.\d+\b", "10.0.0.X", s)
    s = re.sub(r"(?i)gabriele\w*|mastrapasqua", "owner", s)
    return s
def main(a):
    out = [clean(Path(a[0]).read_text())]
    names = []
    for spec in a[2:]:
        p, _, label = spec.partition("=")
        names.append(label or p)
        out.append(f"\n\n===== FILE: {label or p} =====\n" + clean(Path(p).read_text()))
    out.append("\n\n===== END OF INPUT. Files inlined above, in order: " + "; ".join(names) + " =====\n"
               "First line of your answer: state whether you can see this END OF INPUT marker and the file count (%d)." % len(names))
    text = "".join(out)
    if len(text.encode()) > LIMIT:
        raise SystemExit(f"bundle {len(text.encode())} bytes > {LIMIT}: split it")
    Path(a[1]).write_text(text)
    print(a[1], len(text.encode()), "bytes", len(names), "files")
main(sys.argv[1:])
