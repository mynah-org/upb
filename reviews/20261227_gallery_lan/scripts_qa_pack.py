#!/usr/bin/env python3
"""Gallery27 pack QA (Mac/local, no model): semantic + structural checks.

usage: scripts_qa_pack.py PACK_DIR [--expect-sha256 SHA] [--out QA.json]
Checks: verify_pack()==[]; uniform checkpoint identity; per-row
text/IPA/generated association fields present; prompt SHA groups
(same-voice pairs share SHA, different-voice groups do not);
all manifest players decode; no external refs; no private paths
(/home/, /Users/) in shipped text files; held_out only where True
is proven (report list); recognised measures belong to their row
(recognised_source present iff recognised_ipa present).
Writes QA.json next to the pack copy used for QA (receipt evidence).
"""
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def main():
    pack = Path(sys.argv[1]).resolve()
    expect_sha = None
    out = None
    args = sys.argv[2:]
    if "--expect-sha256" in args:
        expect_sha = args[args.index("--expect-sha256") + 1]
    if "--out" in args:
        out = Path(args[args.index("--out") + 1])
    qa = {"pack": str(pack), "checks": {}, "problems": []}

    from experiments.prosody.listening_gallery import verify_pack
    errs = verify_pack(pack)
    qa["checks"]["verify_pack"] = errs
    if errs:
        qa["problems"].extend(errs)

    man = json.loads((pack / "manifest.json").read_text(encoding="utf-8"))
    ident = man.get("identity") or {}
    qa["identity"] = {k: ident.get(k) for k in
                      ("name", "label", "checkpoint_path", "checkpoint_sha256", "weights", "step")}
    if expect_sha and ident.get("checkpoint_sha256") != expect_sha:
        qa["problems"].append(f"identity sha {ident.get('checkpoint_sha256')} != expected {expect_sha}")
    rows = man.get("rows") or []
    qa["checks"]["rows"] = len(rows)
    qa["checks"]["languages"] = dict(sorted(Counter(r.get("language") for r in rows).items()))

    # association + measures belonging
    for r in rows:
        if not r.get("used_ipa"):
            qa["problems"].append(f"missing used_ipa: {r.get('id')}")
        if bool(r.get("recognised_ipa")) != bool(r.get("recognised_source")):
            qa["problems"].append(f"recognised/source mismatch: {r.get('id')}")
        for role in ("reference", "prompt", "generated"):
            audio = ((r.get(role) or {}).get("audio")) or {}
            if not audio.get("player"):
                # The generator fail-closes a QC-FAIL role out of the players
                # (e.g. a near-silent xh prompt, row dispositioned challenge);
                # only unexplained absence is a pack defect.
                verdict = (((r.get(role) or {}).get("qc") or {}).get("verdict"))
                if verdict != "FAIL":
                    qa["problems"].append(f"missing {role} player: {r.get('id')}")
    # same-text groups: prompt SHAs distinct within group (different voices)
    groups = defaultdict(list)
    for r in rows:
        if r.get("demo_title") == "Same text, different voices":
            groups[(r.get("language"), r.get("demo_group"))].append(r)
    diff_voice_ok = 0
    for key, grp in groups.items():
        shas = [((g.get("prompt") or {}).get("audio") or {}).get("raw", {}).get("sha256") for g in grp]
        if len(set(shas)) == len(shas):
            diff_voice_ok += 1
        else:
            qa["problems"].append(f"same-text group has duplicate prompt SHA: {key}")
    qa["checks"]["same_text_groups_distinct_prompts"] = f"{diff_voice_ok}/{len(groups)}"
    # same-voice SHA pairs across rows
    by_sha = defaultdict(list)
    for r in rows:
        sha = ((r.get("prompt") or {}).get("audio") or {}).get("raw", {}).get("sha256")
        if sha:
            by_sha[sha].append(r["id"])
    qa["checks"]["shared_prompt_sha_groups"] = {k[:12]: v for k, v in by_sha.items() if len(v) > 1}
    # held_out True list (provenance recorded in receipt)
    qa["checks"]["held_out_true"] = [r["id"] for r in rows if r.get("held_out") is True]
    # private paths in shipped text (exclude audio/)
    priv = []
    for p in pack.rglob("*"):
        if p.is_file() and "audio" not in p.parts and p.suffix in (".md", ".json", ".html", ".txt"):
            txt = p.read_text(encoding="utf-8", errors="ignore")
            if re.search(r"/home/[a-z]+/|/Users/[^/\s]+/", txt):
                priv.append(str(p.relative_to(pack)))
    qa["checks"]["text_files_with_private_paths"] = priv
    if priv:
        qa["problems"].append(f"private paths in shipped text files: {priv}")
    # external refs
    html = (pack / "index.html").read_text(encoding="utf-8")
    ext = re.findall(r'(?:src|href)="(https?:)?//[^"]+"', html)
    qa["checks"]["external_refs"] = ext
    if ext:
        qa["problems"].append(f"external refs: {ext[:5]}")
    qa["checks"]["problems_n"] = len(qa["problems"])
    qa["ALL_OK"] = not qa["problems"]
    text = json.dumps(qa, ensure_ascii=False, indent=1)
    print(text[-3000:])
    if out:
        out.write_text(text + "\n", encoding="utf-8")
    return 0 if qa["ALL_OK"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
