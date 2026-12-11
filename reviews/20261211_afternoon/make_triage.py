#!/usr/bin/env python3
"""Triage of every ledger finding that is not VERIFIED or REJECTED: where it can be resolved. Regenerates
LEDGER_TRIAGE.md from AUDIT_LEDGER.json and the table below (a finding absent from the table gets its class default,
so a new finding is never silently missing). usage: make_triage.py"""
import json
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
L = json.load(open(HERE.parent / "20261210_neon_r3_audit" / "AUDIT_LEDGER.json"))
B = {"TODAY": "resolved or corrected locally today (pure tests); worker evidence still needed where noted",
     "CPU": "needs the worker, CPU only (tonight's CPU validation step)",
     "GPU": "needs a GPU smoke or an experiment",
     "OWNER": "needs an owner decision (acceptance criterion, budget, key handling)",
     "DEPLOY": "queue / operations hardening: belongs to the next installation of the queue safeguards, not to the science",
     "PINNED": "in a pinned trainer revision: corrected only in the next trainer revision",
     "RULE": "a reading rule or a record, not code: applied in every report"}
T = {
 # corrected or advanced this afternoon
 "NCR-06": ("TODAY", "exposure_audit2.py: encoder segments, every phone field, equivalent spellings, declared orthography, manifest hashes, unread rows block the holdout gate. Real manifests: CPU tonight. Base-model data: never auditable here."),
 "NQ-F02": ("TODAY", "content column of --no-capped now leaves capped recordings out by name, or says it cannot; test added."),
 "LU-P02": ("TODAY", "same correction as NQ-F02."), "LU-P24": ("TODAY", "content filtering corrected (NQ-F02); the unit / pair weighting of d is NQ-F24b (RULE)."),
 "NQ-F32": ("TODAY", "request validated before anything is read or written; torch file, test on the worker."), "LU-P32": ("TODAY", "same correction as NQ-F32."),
 "NDR-01": ("OWNER", "corrected controls PREPARED (relational_shuffle.py, train_parent_map.py): each needs a new 8,000-step parent. Maps on the real inventories: CPU tonight."),
 "OWN-27": ("OWNER", "same as NDR-01."), "LIR-12": ("OWNER", "same as NDR-01."),
 "NFR-04": ("TODAY", "the two map extensions are replaced as controls by maps built over the whole inventory before pretraining; the extensions stay diagnostics."),
 "NDR-06": ("GPU", "specification set completed (injection without interaction and its control, lane + interaction removal, random seeds, flat on a trained emphatic); mod_norms.py for path sizes (CPU)."),
 "NDR-07": ("GPU", "eos_fit_adapter.py records what a head is valid for (checkpoint, weight set, guidance) and reuses the D1 fit tool; needs the dump (GPU) and a free-running confirmation."),
 "NDR-03": ("GPU", "joint holdout {zˤ, ðˤ} declared in the next-stage entries; needs the audit on the real manifests (CPU) and the arms (GPU)."),
 "NDR-04": ("CPU", "plain-twin panel builder exists; the panel is built on the worker and read with the standard wrapper (GPU, small)."),
 "NDR-02": ("CPU", "identity rule written; calibration on real and copy-synthesised speech not done."),
 "NDR-08": ("CPU", "probe validity under voice shift on real speech + speaker similarity: not measured; access_gate.py refuses a verdict without them."),
 "NDR-10": ("RULE", "edited texts change the comparable token set: every intervened readout reports the unread rate."),
 "NFR-14": ("RULE", "interventions are read with the identity cells; the causal table is not produced before the identity calibration."),
 "NFR-15": ("TODAY", "the truncated part of the final review was completed on a size-checked bundle (NEON_FINAL_PART2.md, findings NP2-*)."),
 "NR5-04": ("CPU", "unk_drift.py written: the <unk> row's move against the parent and towards the emphatics, from the checkpoints. Run on the two atomic arms tonight."),
 "NR5-07": ("CPU", "read with unk_drift.py (new rows, held-out rows absent) and the evaluator's count of unknown segments."),
 "OWN-32": ("OWNER", "survivorship: coverage, common-sample differences and missing-token bounds are reported; an abstention limit is an acceptance criterion."),
 "OWN-33": ("RULE", "caps are read per seed against the same seed's control."),
 "OWN-41": ("CPU", "one scorer version on both workers: compare and install with the next ledger installation."),
 "OWN-43": ("GPU", "stage smokes for new option values: required by the next-stage entries before their gates."),
 "NCR-04": ("GPU", "alternative explanations of the held-out result: identity cells, causal table, joint holdout, corrected controls."),
 "NCR-05": ("CPU", "binding the scoring files to the generation needs the scorer to record audio hashes: scorer change, with OWN-41."),
 "NEL-03": ("CPU", "wrapper lists revision-3 files whatever the import root: corrected with the next wrapper revision; the evaluator's own contract is authoritative."),
 "NEL-06": ("CPU", "import precedence preconditions are checked by the smoke; intervene.upbn_root now follows the evaluator's resolved path."),
 "NEL-09": ("DEPLOY", ""), "NEL-10": ("DEPLOY", ""),
 "NFQ-15": ("PINNED", ""), "NA-D06": ("PINNED", "revision-2 trainer (train3.py) is not used by the campaign."), "NQ-F04": ("PINNED", ""), "NQ-F07": ("PINNED", ""), "NQ-F15": ("PINNED", ""), "NQ-F29": ("PINNED", ""),
 "RV-06": ("OWNER", "invariance term: design question, see the research assessment (NEON_RESEARCH_ASSESSMENT.md)."),
 "NDR-09": ("OWNER", "same as RV-06; REPA only against an independent speech encoder with a bit-identical zero-weight baseline."),
 "RV-10": ("GPU", "zero-weight REPA baseline must be bit-identical before any REPA arm is read."),
 "RV-07": ("GPU", "trimmed-target parent exists for flat only (W2T-FLAT)."),
 "NQ-F24b": ("RULE", "conclusions use d and its unit bootstrap; edited / control are descriptive."),
 "NFQ-17": ("CPU", "revision_equivalence.py: verdicts must be recomputed if the tool changes."),
 "L3-18": ("OWNER", "signed authorisation file: key handling on the workers."),
 "OWN-12": ("GPU", ""), "OWN-14": ("GPU", ""), "OWN-17": ("CPU", ""), "OWN-19": ("RULE", ""), "NA-I05": ("CPU", ""), "NA-I09b": ("PINNED", ""),
}
DEFAULT = {"queue / ops": "DEPLOY", "process": "DEPLOY", "check": "CPU", "trainer": "GPU", "readout": "CPU", "telemetry": "PINNED"}
GAP = ("LIR-", "NFR-", "OWN-45", "NP2-")


def bucket(f):
    if f["id"] in T:
        return T[f["id"]]
    if f["id"].startswith(GAP):
        return ("GPU" if f["class"] in ("intervention", "validation", "EOS", "checkpoint derivation") else "CPU",
                "gap-cycle code: pure tests and mutations pass locally; VERIFIED only with the worker validation (runbook).")
    for k, b in DEFAULT.items():
        if f["class"].startswith(k):
            return (b, "")
    return ("CPU", "")


def main():
    rows = [(f, *bucket(f)) for f in L["findings"] if f["status"] not in ("VERIFIED", "REJECTED")]
    out = ["# Ledger triage, 2026-12-11 afternoon (generated by make_triage.py; the ledger itself is the record)", "",
           f"{len(L['findings'])} findings: " + ", ".join(f"{n} {s}" for s, n in sorted(Counter(f['status'] for f in L['findings']).items())) + ".",
           f"{len(rows)} are neither VERIFIED nor REJECTED. Where each can be resolved:", ""]
    out += [f"- **{k}** ({sum(1 for r in rows if r[1] == k)}): {v}" for k, v in B.items()] + [""]
    for k in B:
        sel = [r for r in rows if r[1] == k]
        if not sel:
            continue
        out += [f"## {k}", "", "| id | status | severity | class | finding (short) | note |", "|---|---|---|---|---|---|"]
        for f, _, note in sorted(sel, key=lambda r: (r[0]["status"], r[0]["id"])):
            out.append(f"| {f['id']} | {f['status']} | {f['severity']} | {f['class']} | {f['description'][:150].replace('|', '/')} | {note} |")
        out.append("")
    (HERE / "LEDGER_TRIAGE.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    print({k: sum(1 for r in rows if r[1] == k) for k in B})


main()
