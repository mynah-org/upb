#!/usr/bin/env python3
"""Audit ledger of the revision-3 trainer: validation, rendering and the machine-readable release gate.

The ledger (reviews/20261210_neon_r3_audit/AUDIT_LEDGER.json) is the single list of every finding of the external
reviews and of our own discoveries, each with a stable id. This tool is the only judge of "may stage X start":

  check   LEDGER                      schema and consistency; exit 0 / 2
  render  LEDGER OUT.md               human-readable ledger
  gate    LEDGER STAGE OUT.json [--evidence-root R9] [--worker NAME] [--now ISO]
                                      release gate for STAGE (a value of the findings' `blocks` field, e.g.
                                      R10_RELEASE). Writes OUT.json with status COMPLETE or FAILED; exit 0 / 4.

Status of a finding (exactly one):
  OPEN       reported, not yet examined          CONFIRMED  examined and real, not yet corrected
  PATCHED    a correction exists                 VERIFIED   the correction is validated on the FINAL revision
  REJECTED   examined and not a defect (rationale required)
  DEFERRED   real, deliberately not resolved now (rationale AND mitigation required; never for a blocking finding)
PATCHED is not VERIFIED. A finding is VERIFIED only with a verification text and, on the ledger's final revision,
at least one of: regression test, mutation test, execution evidence; every test and evidence it names must be
present and passing in the evidence of that revision.

The gate refuses STAGE when: the ledger is inconsistent; a finding that blocks STAGE is not VERIFIED or REJECTED;
with --evidence-root, the deployed sources are not the ledger's final revision, an evidence file named by a
relevant finding is missing, not passing or produced by other sources, or a named test is not in the passed list.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time

STATUSES = ("OPEN", "CONFIRMED", "PATCHED", "VERIFIED", "REJECTED", "DEFERRED")
REQUIRED = ("id", "source", "source_ref", "severity", "class", "description", "status", "blocks")
PASSING = ("COMPLETE", "PASS", "SMOKE_OK", "INTEGRITY_OK")


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def tree_digest(root: str, paths: list[str]) -> str:
    """Digest of the git-tracked files under `paths` (names and contents): what the repository-side tests ran on."""
    import subprocess
    names = sorted(set(subprocess.run(["git", "ls-files", "--", *paths], cwd=root, capture_output=True, text=True, check=True).stdout.split("\n")) - {""})
    h = hashlib.sha256()
    for n in names:
        h.update(n.encode() + b"\0" + sha256(os.path.join(root, n)).encode() + b"\n")
    return h.hexdigest()


def check(ledger: dict) -> list[str]:
    """Consistency problems of the ledger itself (no file access)."""
    problems, ids = [], set()
    final = ledger.get("final_revision") or {}
    if not final.get("sources_digest"):
        problems.append("final_revision.sources_digest missing")
    evidence = ledger.get("evidence") or {}
    stages = set(ledger.get("stages") or [])
    for f in ledger.get("findings", []):
        i = f.get("id", "?")
        for k in REQUIRED:
            if f.get(k) in (None, ""):
                problems.append(f"{i}: field {k} missing")
        if i in ids:
            problems.append(f"{i}: duplicate id")
        ids.add(i)
        if f.get("status") not in STATUSES:
            problems.append(f"{i}: unknown status {f.get('status')}")
        bad = [b for b in f.get("blocks", []) if b not in stages]
        if bad or not isinstance(f.get("blocks"), list):
            problems.append(f"{i}: blocks must be a list of known stages, got {f.get('blocks')}")
        st = f.get("status")
        if st in ("CONFIRMED", "PATCHED", "VERIFIED", "REJECTED", "DEFERRED") and not f.get("verification"):
            problems.append(f"{i}: status {st} needs a verification text")
        if st in ("PATCHED", "VERIFIED") and not f.get("patch"):
            problems.append(f"{i}: status {st} needs the patch commit(s) (or 'none: <why>')")
        if st == "VERIFIED":
            if not (f.get("regression_tests") or f.get("mutation_tests") or f.get("execution_evidence")):
                problems.append(f"{i}: VERIFIED needs a regression test, a mutation test or execution evidence")
            if f.get("validated_revision") != final.get("sources_digest"):
                # a finding corrected in a later revision deployed beside the final one counts only for the stages that
                # train with that revision: every stage it blocks must be bound to it
                later = {r["sources_digest"]: name for name, r in (ledger.get("revisions") or {}).items()}
                name = later.get(f.get("validated_revision"))
                if name is None:
                    problems.append(f"{i}: VERIFIED on revision {str(f.get('validated_revision'))[:12]}, not on the final revision")
                elif not f.get("blocks") or any((ledger.get("stage_revision") or {}).get(b) != name for b in f.get("blocks", [])):
                    problems.append(f"{i}: VERIFIED on revision {name}, but it blocks a stage that does not train with that revision")
        if st == "REJECTED" and not f.get("rationale"):
            problems.append(f"{i}: REJECTED needs a rationale")
        if st == "DEFERRED":
            if not (f.get("rationale") and f.get("mitigation")):
                problems.append(f"{i}: DEFERRED needs a rationale and a mitigation")
        if f.get("auto_verify") and st != "PATCHED":
            problems.append(f"{i}: auto_verify is only for PATCHED findings")
        for e in f.get("execution_evidence", []) + f.get("auto_verify", []):
            if e not in evidence:
                problems.append(f"{i}: unknown evidence id {e}")
        for t in f.get("regression_tests", []) + f.get("mutation_tests", []):
            if "::" not in t and not t.startswith("mutation:"):
                problems.append(f"{i}: test id {t!r} must be a pytest node id (file::test) or mutation:<name>")
    for s, name in (ledger.get("stage_revision") or {}).items():
        if s not in stages or name not in (ledger.get("revisions") or {}):
            problems.append(f"stage_revision of {s} names an unknown stage or revision")
    for e, spec in evidence.items():
        if spec.get("revision") and spec["revision"] not in (ledger.get("revisions") or {}):
            problems.append(f"evidence {e} names an unknown revision {spec['revision']}")
        if spec.get("revision") and spec.get("kind") == "tests" and spec.get("where") == "repo":
            # repository tests are bound to the ledger's own commit and tree (final_revision.repo_*), never to a worker
            # revision: such an entry would be checked against the wrong commit (review of 2026-12-10, finding 5)
            problems.append(f"evidence {e}: repository test evidence cannot be bound to a worker revision")
    for s, inc in (ledger.get("stage_includes") or {}).items():
        if s not in stages or any(x not in stages for x in inc):
            problems.append(f"stage_includes of {s} names an unknown stage")
        bound = ledger.get("stage_revision") or {}
        for x in inc:                                         # an included stage of another revision would bring findings verified on sources this stage does not train with
            if x in bound and bound.get(x) != bound.get(s):
                problems.append(f"stage_includes of {s}: {x} trains with revision {bound[x]}, {s} does not")
    for s, ev in (ledger.get("stage_evidence") or {}).items():
        if s not in stages or any(e not in evidence for e in ev):
            problems.append(f"stage_evidence of {s} names an unknown stage or evidence id")
    for f in ledger.get("findings", []):
        for k in ("overlaps", "regression_of"):
            refs = f.get(k) or []
            for r in ([refs] if isinstance(refs, str) else refs):
                if r not in ids:
                    problems.append(f"{f.get('id')}: {k} refers to unknown id {r}")
    return problems


def stages_of(ledger: dict, stage: str) -> set[str]:
    """The stage and every stage it includes (`stage_includes`: a later stage inherits the blocking findings and the
    required evidence of the stages it builds on), transitively."""
    out, todo = set(), [stage]
    while todo:
        s = todo.pop()
        if s not in out:
            out.add(s)
            todo += (ledger.get("stage_includes") or {}).get(s, [])
    return out


def blocks_stage(ledger: dict, finding: dict, stage: str) -> bool:
    return bool(stages_of(ledger, stage) & set(finding.get("blocks", [])))


def unresolved(ledger: dict, stage: str) -> list[dict]:
    """Findings that block `stage` (or a stage it includes) and are neither VERIFIED nor REJECTED."""
    return [f for f in ledger["findings"] if blocks_stage(ledger, f, stage) and f["status"] not in ("VERIFIED", "REJECTED")
            and not (f["status"] == "PATCHED" and f.get("auto_verify"))]


def by_evidence(ledger: dict, stage: str) -> list[dict]:
    """PATCHED findings that block `stage` and name `auto_verify` evidence: the correction exists, its execution-path
    validation is produced by the stage's own preflight (a stage smoke) on the worker, possibly with nobody
    watching. They stay PATCHED in the ledger; the gate lets the stage start only if every named evidence passes on
    the final revision, and reports them so that they are promoted (or not) by hand afterwards."""
    return [f for f in ledger["findings"] if blocks_stage(ledger, f, stage) and f["status"] == "PATCHED" and f.get("auto_verify")]


def evidence_problems(ledger: dict, stage: str, root: str, worker: str | None = None) -> list[str]:
    """Evidence on disk for the VERIFIED findings that block `stage` (and the stage's required evidence). `worker`
    selects the path overrides of `evidence_by_worker`: the same evidence lives under other paths on the other
    machine (its own runs are local there, the first machine's arrive under peer/)."""
    problems = []
    override = (ledger.get("evidence_by_worker") or {}).get(worker, {}) if worker else {}
    if worker and worker not in (ledger.get("evidence_by_worker") or {}):
        return [f"no evidence paths defined for worker {worker}"]
    final = ledger["final_revision"]
    # A later revision deployed BESIDE the final one (`revisions`: name -> sources digest and file; `stage_revision`:
    # the stages that train with it). Evidence that names a `revision` is checked against that revision's sources;
    # everything else, as before, against the final revision, which must stay deployed and intact.
    revisions = {None: final, **(ledger.get("revisions") or {})}
    stage_rev = (ledger.get("stage_revision") or {}).get(stage)

    def deployed(rev):
        spec = revisions[rev]
        src = os.path.join(root, spec.get("sources_file", "v3/SOURCES.sha256"))
        label = "the final revision" if rev is None else f"revision {rev}"
        if not os.path.exists(src) or sha256(src) != spec["sources_digest"]:
            return None, [f"deployed sources ({src}) are not {label} {spec['sources_digest'][:12]}"]
        files, bad = {}, []
        for line in open(src):
            digest, name = line.split(None, 1)
            files[name.strip()] = digest
        for name, digest in files.items():
            p = os.path.join(os.path.dirname(src), name)
            if not os.path.exists(p) or sha256(p) != digest:
                bad.append(f"deployed file {name} differs from {label}")
        return files, bad

    listed_by, digest_by = {}, {}
    for rev in [None] + ([stage_rev] if stage_rev else []):
        if rev not in revisions:
            return [f"stage {stage} names an unknown revision {rev}"]
        files, bad = deployed(rev)
        problems += bad
        if files is None:
            return problems
        listed_by[rev], digest_by[rev] = files, revisions[rev]["sources_digest"]
    relevant = [f for f in ledger["findings"] if blocks_stage(ledger, f, stage) and f["status"] == "VERIFIED"]
    need = {e for f in relevant for e in f.get("execution_evidence", [])} | {e for f in by_evidence(ledger, stage) for e in f["auto_verify"]}
    for s in stages_of(ledger, stage):
        need |= set((ledger.get("stage_evidence") or {}).get(s, []))
    tests = {t for f in relevant for t in f.get("regression_tests", []) + f.get("mutation_tests", [])}
    loaded = {}
    for eid in sorted(need | {e for e, spec in ledger["evidence"].items() if spec.get("kind") == "tests" and spec.get("revision") in (None, stage_rev) and not spec.get("on_demand")}):
        spec = {**ledger["evidence"][eid], **override.get(eid, {})}
        rev = spec.get("revision")
        if rev not in listed_by:
            problems.append(f"evidence {eid}: bound to revision {rev}, which is not the revision of stage {stage}")
            continue
        listed, final_digest = listed_by[rev], digest_by[rev]
        path = os.path.join(root, spec["path"])
        try:
            data = json.load(open(path))
        except Exception as exc:
            if eid in need or spec.get("kind") == "tests":
                problems.append(f"evidence {eid}: {path} unreadable ({type(exc).__name__})")
            continue
        loaded[eid] = data
        if data.get("status") not in PASSING:
            problems.append(f"evidence {eid}: status {data.get('status')}")
        kind = spec.get("kind")
        if kind == "tests":
            if spec.get("where") == "worker" and data.get("sources_digest") != final_digest:
                problems.append(f"evidence {eid}: produced on sources {str(data.get('sources_digest'))[:12]}, not the final revision")
            if spec.get("where") == "repo" and (data.get("git_commit") != final.get("repo_commit") or not data.get("tree_digest")
                                                or data.get("tree_digest") != final.get("repo_tree_digest")):
                problems.append(f"evidence {eid}: produced on commit {data.get('git_commit')} / tree {str(data.get('tree_digest'))[:12]}, "
                                f"not on the ledger's {final.get('repo_commit')} / {str(final.get('repo_tree_digest'))[:12]}")
        elif kind == "run":
            cfg_path = os.path.join(root, spec["config"])
            try:
                sources = json.load(open(cfg_path))["sources"]
            except Exception as exc:
                problems.append(f"evidence {eid}: {cfg_path} unreadable ({type(exc).__name__})"); continue
            for name, digest in sources.items():
                if listed.get(name) != digest:
                    problems.append(f"evidence {eid}: produced with another {name} than the final revision")
        elif kind == "record":
            # a recorded fact: it must say when it was produced, and, when it depends on the code revision, on which
            if not data.get("generated_at"):
                problems.append(f"evidence {eid}: no generation time")
            if spec.get("sources_bound") and data.get("sources_digest") != final_digest:
                problems.append(f"evidence {eid}: produced on sources {str(data.get('sources_digest'))[:12]}, not the final revision")
        elif kind == "peer_run":
            if data.get("sources") is not None:
                for name, digest in data["sources"].items():
                    if listed.get(name) != digest:
                        problems.append(f"evidence {eid}: produced with another {name} than the final revision")
            elif spec.get("sources_digest_recorded") != final_digest:
                problems.append(f"evidence {eid}: no source record, and the ledger does not vouch for the final revision")
    passed = set()
    for eid, data in loaded.items():
        if ledger["evidence"][eid].get("kind") == "tests":
            passed |= set(data.get("passed", []))
            passed |= {f"mutation:{k}" for k, v in (data.get("mutations") or {}).items() if v == "DETECTED"}
    for t in sorted(tests):
        # a parametrised test is named without its parameters: every instance ran and passed (a failed instance makes
        # the evidence file FAILED as a whole, which is reported above)
        if t not in passed and not any(p.startswith(t + "[") for p in passed):
            problems.append(f"test {t} is not in the passed list of the final revision")
    return problems


def gate(ledger: dict, stage: str, root: str | None, ledger_sha: str, now: str, worker: str | None = None) -> dict:
    problems = check(ledger)
    if stage not in (ledger.get("stages") or []):
        problems.append(f"unknown stage {stage}")
    blocking = unresolved(ledger, stage) if not problems else []
    ev = evidence_problems(ledger, stage, root, worker) if root and not problems else []
    counts = {s: sum(f["status"] == s for f in ledger.get("findings", [])) for s in STATUSES}
    deferred = [{"id": f["id"], "rationale": f["rationale"], "mitigation": f["mitigation"]} for f in ledger.get("findings", []) if f.get("status") == "DEFERRED" and not problems]
    ok = not problems and not blocking and not ev and root is not None
    return {"schema": "upb-audit-release-gate/1", "stage": stage, "worker": worker, "status": "COMPLETE" if ok else "FAILED", "generated_at": now,
            "ledger_sha256": ledger_sha, "final_revision": ledger.get("final_revision"), "evidence_checked": root is not None,
            "ledger_problems": problems, "blocking_unresolved": [{"id": f["id"], "status": f["status"], "description": f["description"]} for f in blocking],
            "evidence_problems": ev, "resolved_by_evidence_only": [f["id"] for f in by_evidence(ledger, stage)] if not problems else [], "counts": counts, "findings": len(ledger.get("findings", [])), "deferred_non_blocking": deferred}


def render(ledger: dict) -> str:
    out = ["# Audit ledger — revision-3 trainer", "",
           "Generated from `AUDIT_LEDGER.json` by `experiments/r9/v3/audit_ledger.py render`. Do not edit by hand.", "",
           f"Final revision: sources digest `{ledger['final_revision']['sources_digest']}`, repository commit `{ledger['final_revision'].get('repo_commit')}`.", ""]
    counts = {s: sum(f["status"] == s for f in ledger["findings"]) for s in STATUSES}
    out += ["Status counts: " + ", ".join(f"{s} {n}" for s, n in counts.items()) + f" (total {len(ledger['findings'])}).", ""]
    for stage in ledger["stages"]:
        u = unresolved(ledger, stage)
        inc = sorted(stages_of(ledger, stage) - {stage})
        out.append(f"- Stage `{stage}`" + (f" (includes {', '.join(inc)})" if inc else "") + f": {len([f for f in ledger['findings'] if blocks_stage(ledger, f, stage)])} blocking findings, {len(u)} unresolved" + (": " + ", ".join(f["id"] for f in u) if u else "."))
    out += ["", "## Findings", "", "| id | source (severity) | class | description | status | blocks | patch | tests / evidence | notes |", "|---|---|---|---|---|---|---|---|---|"]
    esc = lambda s: str(s or "").replace("|", "\\|").replace("\n", " ")  # noqa: E731
    for f in ledger["findings"]:
        proof = "; ".join(filter(None, [", ".join(t.split("::")[-1] for t in f.get("regression_tests", [])),
                                        ", ".join(f.get("mutation_tests", [])), ", ".join(f.get("execution_evidence", []))]))
        notes = " ".join(filter(None, [f.get("verification"), ("Rationale: " + f["rationale"]) if f.get("rationale") else "",
                                       ("Mitigation: " + f["mitigation"]) if f.get("mitigation") else "",
                                       ("Overlaps: " + ", ".join(f["overlaps"])) if f.get("overlaps") else "",
                                       ("Regression of: " + ", ".join(f["regression_of"] if isinstance(f["regression_of"], list) else [f["regression_of"]])) if f.get("regression_of") else ""]))
        out.append(f"| {f['id']} | {esc(f['source'])} {esc(f['source_ref'])} ({esc(f['severity'])}) | {esc(f['class'])} | {esc(f['description'])} | **{f['status']}** | "
                   f"{', '.join(f['blocks']) or '—'} | {esc(f.get('patch'))} | {esc(proof)} | {esc(notes)} |")
    out += ["", "## Evidence", "", "| id | kind | path |", "|---|---|---|"]
    out += [f"| {k} | {v.get('kind')} | `{v.get('path')}` |" for k, v in ledger["evidence"].items()]
    return "\n".join(out) + "\n"


def main(argv: list[str]) -> int:
    if len(argv) < 2 or argv[0] not in ("check", "render", "gate"):
        print(__doc__); return 2
    ledger = json.load(open(argv[1], encoding="utf-8"))
    if argv[0] == "check":
        problems = check(ledger)
        print("\n".join(problems) if problems else f"ledger consistent: {len(ledger['findings'])} findings")
        return 2 if problems else 0
    if argv[0] == "render":
        open(argv[2], "w", encoding="utf-8").write(render(ledger))
        return 0
    stage, out = argv[2], argv[3]
    root = argv[argv.index("--evidence-root") + 1] if "--evidence-root" in argv else None
    now = argv[argv.index("--now") + 1] if "--now" in argv else time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    worker = argv[argv.index("--worker") + 1] if "--worker" in argv else None
    res = gate(ledger, stage, root, sha256(argv[1]), now, worker)
    tmp = out + ".tmp"
    with open(tmp, "w") as f:
        json.dump(res, f, indent=1, ensure_ascii=False)
        f.flush(); os.fsync(f.fileno())
    os.replace(tmp, out)
    print(json.dumps({k: res[k] for k in ("stage", "status", "ledger_problems", "blocking_unresolved", "evidence_problems", "counts")}, indent=1, ensure_ascii=False))
    return 0 if res["status"] == "COMPLETE" else 4


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
