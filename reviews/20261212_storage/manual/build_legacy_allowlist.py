#!/usr/bin/env python3
"""Allowlist for retiring LEGACY final checkpoints (owner's approval of 2026-12-12; roadmap section 7). Read-only.

usage: build_legacy_allowlist.py FAMILY_MANIFEST.json QUEUES_DIR OUT_DIR

Legacy families: the EU14, AFR7 and Mixed lines, the pilots, the language-embedding experiments, the Xhosa / Shona
pilot, diagnostics, G2P micro-training, the frozen stage pairs. Candidates are their training payloads
(`checkpoint_N.pt`, `optim_N.pt`, `best_checkpoint*.pt`, `optimizer_last.pt`) — including LAST and BEST ones.
KEPT, whatever else holds:
- every exported inference model (`*.safetensors`) and every weight file of another kind;
- every file with more than one name (the hardlinked milestones and candidates: Mixed R2@13000 with its optimizer,
  B2@10000, the archived candidates);
- the published finals as full resumable pairs: EU14 s9@15000 and AFR7 a6@11000 with their optimizers, and their
  frozen pairs; the frozen Mixed references; every step-14250 file (training state of the published Mixed23
  N@14250); everything under candidates*, full_B2_10000*, ema_eval_R2_13000_B2_10000, hf*, release_v2,
  ext_models_w, refs;
- everything under a moved_aside directory (standing rule);
- a file that a record of the CURRENT work names (campaign tree, gap cycle, standalone runtime, the UPB checkout) or
  that another project's jobs / scripts name, and a file named by a pending, running or held queue entry;
- a file that changed since the manifest."""
import glob
import json
import os
import re
import sys

LEGACY = re.compile(r"PHON-(recipe_eu|recipe_africa|v3_060|langemb_exp|pilot_[a-z0-9_]+|smoke_it_003|diag_t123|frozen)$|STAGING-g2p_microtrain$")
PAYLOAD = re.compile(r"(checkpoint_\d+|optim_\d+|best_checkpoint[A-Za-z0-9_]*|optimizer_last)\.pt")
KEEP_DIR = re.compile(r"/(candidates[^/]*|full_B2_10000[^/]*|ema_eval_R2_13000_B2_10000|hf[^/]*|release_v2|ext_models_w|refs)/|/frozen/(eu14-s9-15000|africa-a6-11000|mixed[^/]*)/"
                      r"|_00014250\.pt$")      # frozen Mixed references (unpublished) and every step-14250 file: the training state of the published Mixed23 N@14250
KEEP_END = ("recipe_eu/s9/run/checkpoint_00015000.pt", "recipe_eu/s9/run/optim_00015000.pt", "recipe_africa/a6/run/checkpoint_00011000.pt", "recipe_africa/a6/run/optim_00011000.pt")
CURRENT = ("/fable-upb-staging/regression/upb_native_r9/", "/fable-upb-staging/gap_cycle_", "/upb-runtime/", "/upb/", "/mynah-s2s/jobs/", "/mynah-s2s/scripts/", "/mynah-s2s/labs/")
WAITING = {"PENDING", "RUNNING", "HELD", "queued"}


def tail(p, n=3):
    return "/".join(p.split("/")[-n:])


def main(a):
    man_p, qdir, out = a
    os.makedirs(out, exist_ok=False)
    man = json.load(open(man_p))
    waiting = "\n".join(json.dumps(e) for q in sorted(glob.glob(os.path.join(qdir, "*.json"))) for e in json.load(open(q)) if isinstance(e, dict) and e.get("status") in WAITING)
    ok, kept, seen = [], [], set()
    for name, fam in sorted(man["families"].items()):
        if not LEGACY.search(name):
            continue
        for f in fam["files"]:
            p = f["path"]; base = os.path.basename(p)
            try:
                st = os.lstat(p)
            except OSError:
                continue
            if (st.st_dev, st.st_ino) in seen:
                continue
            seen.add((st.st_dev, st.st_ino))
            why = None
            if not PAYLOAD.fullmatch(base):
                why = "an exported model or a weight file of another kind"
            elif os.path.islink(p) or not os.path.isfile(p) or os.path.realpath(p) != os.path.normpath(p):
                why = "not an ordinary file"
            elif st.st_nlink != 1:
                why = f"has {st.st_nlink} names (a hardlinked milestone or candidate)"
            elif [st.st_dev, st.st_ino] != list(f["inode"]) or st.st_size != f["bytes"] or st.st_mtime_ns != f["mtime_ns"]:
                why = "changed since the manifest"
            elif "moved_aside" in p:
                why = "under a moved_aside directory"
            elif KEEP_DIR.search(p) or p.endswith(KEEP_END):
                why = "a kept reference: published final pair, candidate, export or reference directory"
            elif any(c in r for r in (f.get("named_by") or []) for c in CURRENT):
                why = "named by a record of the current work or of another project's jobs"
            elif p in waiting or tail(p) in waiting:
                why = "named by a pending, running or held queue entry"
            elif open(p, "rb").read(2) != b"PK":
                why = "not a torch archive"
            if why:
                kept.append((name, p, why)); continue
            ok.append((name, f"legacy_{f['decision'].lower()}_{f['reason']}", p, st.st_size, st.st_blocks * 512, st.st_dev, st.st_ino, st.st_mtime_ns))
    # large records the manifest did not read: a name of the CURRENT work inside them would be a dependency; they are
    # dataset lists of the legacy campaigns themselves, searched here for completeness
    hit = {}
    tails = {tail(r[2]): r[2] for r in ok}
    for u in [u for u in man.get("records_too_large_or_unreadable", []) if os.path.isfile(u) and any(c in u for c in CURRENT)]:
        with open(u, encoding="utf-8", errors="ignore") as fh:
            for line in fh:
                if "checkpoint_" in line or "optim_" in line:
                    for t, p in tails.items():
                        if t in line:
                            hit[p] = u
    final = [r for r in ok if r[2] not in hit]
    kept += [(r[0], r[2], f"named by {hit[r[2]]}") for r in ok if r[2] in hit]
    with open(os.path.join(out, "allowlist.tsv"), "x") as fh:
        fh.writelines("\t".join(str(x) for x in r) + "\n" for r in final)
    with open(os.path.join(out, "skipped.tsv"), "x") as fh:
        fh.writelines("\t".join(r) + "\n" for r in kept)
    by, kb = {}, {}
    for r in final:
        by[r[0]] = (by.get(r[0], (0, 0))[0] + 1, by.get(r[0], (0, 0))[1] + r[4])
    for n, p, w in kept:
        kb[w.split(" (")[0]] = kb.get(w.split(" (")[0], 0) + 1
    for k, (n, b) in sorted(by.items(), key=lambda x: -x[1][1]):
        print(f"{k:28} {n:4d} files {b / 2**30:8.1f} GiB")
    print(f"TOTAL {len(final)} files {sum(r[4] for r in final) / 2**30:.1f} GiB")
    for k, n in sorted(kb.items(), key=lambda x: -x[1]):
        print(f"  kept {n:4d}: {k}")


if __name__ == "__main__":
    main(sys.argv[1:])
