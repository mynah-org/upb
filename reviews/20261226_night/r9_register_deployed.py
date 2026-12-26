#!/usr/bin/env python3
"""Surgically register revision r9 + stage PLAST9 + finding S72-12 into the
DEPLOYED ledger on dgx1, preserving final_revision byte-identical.

Why not deploy the rebuilt repo ledger wholesale: build_ledger.py recomputes
final_revision.repo_tree_digest from the current tree (79cc46fa...), which
invalidates the deployed TESTS-REPO evidence (bound to the deployed ledger's
64cbbf6e...). Regenerating that evidence is a separate task. The repo-side
registration in build_ledger.py is the source of truth; this script applies
exactly its additions to the deployed copy. Backup taken by the caller.
Usage: r9_register_deployed.py LEDGER_PATH
"""
import copy
import json
import sys

DIGEST9 = "aa4c2458332410ae45b7185ffeab804621df8a08dbe5bbdb5a22c2b70f5b53d5"
S72_12 = {
    "id": "S72-12",
    "source": "Ledger trainer-revision pins stale vs checkout, found live 2026-12-26 (reviews/20261226_night/NIGHT_NOTES.md)",
    "source_ref": "registration",
    "severity": "MEDIUM",
    "class": "trainer",
    "description": ("Trainer revision pins r7 (stage ANCHOR28) and r8 (stage VELDIST8) photograph the "
                    "e58f996-era trainer (upbn/encoder.py e01aa348...); the committed checkout has since "
                    "changed upbn/encoder.py, upbn/schema_v3.py and upbn/train.py and added "
                    "upbn/grad_probe3.py, so every gated training on a current checkout is refused "
                    "fail-closed (observed twice live on PLAST clones, 2026-12-26; nothing trained under a "
                    "mismatched trainer). The pins describe no deployable checkout until refreshed."),
    "status": "PATCHED",
    "blocks": [],
    "verification": ("Revision r9 registered 2026-12-26 pinning the current checkout trainer exactly "
                     "(v9/SOURCES.sha256, 20 files incl. grad_probe3.py, digest aa4c2458...; deployed on "
                     "dgx1 regression tree, dgx2 mirror in a safe window) with stage PLAST9 (includes "
                     "R10/LATER, no stage evidence). Registration changes no trainer behaviour; r7/r8 "
                     "pins and stages left intact for historical entries. Verification: first "
                     "PLAST9-gated training to run on dgx1."),
    "patch": "v9/SOURCES.sha256 digest aa4c2458...; PLAST9 stage in this ledger",
    "regression_tests": [],
    "mutation_tests": [],
    "execution_evidence": [],
    "overlaps": [],
    "regression_of": [],
    "rationale": "",
    "mitigation": "",
    "auto_verify": [],
}


def main():
    path = sys.argv[1]
    L = json.load(open(path))
    before_final = copy.deepcopy(L["final_revision"])
    assert "r9" not in (L.get("revisions") or {}), "r9 already registered"
    assert "PLAST9" not in (L.get("stages") or []), "PLAST9 already registered"
    assert all(f["id"] != "S72-12" for f in L["findings"]), "S72-12 present"
    L.setdefault("revisions", {})["r9"] = {
        "sources_digest": DIGEST9, "sources_file": "v9/SOURCES.sha256"}
    L["stages"] = list(L["stages"]) + ["PLAST9"]
    vel_inc = (L.get("stage_includes") or {})["VELDIST8"]
    assert all(s in L["stages"] for s in vel_inc), vel_inc
    L.setdefault("stage_includes", {})["PLAST9"] = list(vel_inc)
    L.setdefault("stage_revision", {})["PLAST9"] = "r9"
    L.setdefault("stage_evidence", {})["PLAST9"] = []
    L["findings"] = list(L["findings"]) + [S72_12]
    assert L["final_revision"] == before_final
    with open(path, "w") as fh:
        json.dump(L, fh, indent=1, ensure_ascii=False)
        fh.write("\n")
    print("registered r9/PLAST9/S72-12; findings", len(L["findings"]),
          "final_revision preserved", before_final["repo_tree_digest"][:12])


if __name__ == "__main__":
    main()
