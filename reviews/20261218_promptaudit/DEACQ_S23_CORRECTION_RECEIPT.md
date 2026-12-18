# DEACQ-S23 provenance correction receipt (append-only, 2026-12-18)

Finding (prompt audit item 6, reviews/20261218_promptaudit/REPORT.md):
DEACQ-S23 DE E500 GEN entry was labelled INCONCLUSIVE and its SCORE
entry BLOCKED, despite complete artifacts. Root cause: the entry's
`expect` spec points at nonexistent `gen_fr500e/` paths (template
copy-paste bug, same family as SEQ46 template issue); verify reported
MISMATCH on raw COMPLETE/rc=0 generations, so the dependent SCORE
never ran via queue. Scoring was performed manually afterwards with
the same wrapper.

Verified intact: gen results COMPLETE, 100 wavs, checkpoint sha
657efc17… matches gen provenance and file hash, recognition COMPLETE
100 items sha 676f0a0d… (bit-identical to prior readouts), 3/3
source_hashes verify, input-hash chain intact. Same expect bug also
affects DEACQ-S11 E500 and DEACQ-S23 E100/E250 entries; PV500 s23 is a
normal queue PASS.

Disposition: DEACQ-S23 DE baselines are TRUSTWORTHY; queue labels are
wrong. No history rewrite, no queue edits — this receipt is the
correction record. s23-lineage cumulative results citing DEACQ-S23 DE
recognition (hash 676f0a0d…) stand.
