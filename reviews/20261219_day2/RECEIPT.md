# Day-2 receipt — 2026-12-18→19 autonomous session (index)

Single-pointer summary; authoritative detail lives in the cited reports,
STATE.md (day-2 entry), FINDINGS.md (night-6 + day-2 blocks) and
SUPERVISED_TRACK §§44–56. Budget at close: 175.287/380 GPU-h used,
204.713 remaining (worker guards, identical both). Disk free: dgx 647G,
dgx2 708G. Queues drained; deployed hashes symmetric (eos_repair
759e3e8c, exposure_contract a30a5962, run_train 84dcd9bf, r8 trainer
2750ad38/9dc709db); ledger gate VELDIST8 COMPLETE both workers.

## Completed this session
- Exposure contract fail-closed (experiments/r9/exposure_contract.py):
  built, FIX-FIRST review, fix pass, APPROVE re-review; deployed.
- Retrospective SEQ46 sweep (122 arms): defects confined (ledger
  SEQ46-01/02/03; TRIM-S23 confounded, §44 inconclusive).
- TRIM manifests built (measured semantics); SEQTRIM step-2 PASS
  ×3 seeds (caps 0/2/0); STEP3TRIM/16-PERCENT variants read out
  (17% fails step-3 legs per seed; 25% passes s23+s47, s11 ES-abs
  only); multiseed caps measurement (seed11 always 0).
- Scalable replay: PROP25 PASS step2; PROP10 fail → PROP10P DE
  rescued/PV fail; PROP17P PASS step2 both seeds; COV25 no better
  than proportional (duration confound); anchors-off at 25% fails
  PV macro (distillation marginal resolved under compression).
- EXP ç: s11+s23 replication PASS (locked codec rule); TRIM25P
  lineage EXP retention confirmed (ΔFA 0 tokens paired).
- EOS tool: fix pass #2 + confirm review APPROVE-FOR-EXPERIMENTAL,
  deployed symmetric. D1-on-SEQDIST FAIL stands.
- PT nasal probes: independently reviewed — representation quotable
  (incl. codec for ɐ̃ marking), causal control untested (patching
  design in reviews/20261218_ptreview §4).
- Arabic: floor PASS expanded (n=193, clustered CI≤0.30, subset
  bias stated); probes ʕ|ħ quotable incl codec, q|k provisional
  codec, ħ|h codec REJECTED, sˤ rejected; dgx2 sync DONE
  (W∪F198, hashes verified); step-4 entries drafted exposure-PASS.

## Pending / blocked (exact)
- **Step-4 GPU**: held ONLY on CC0 licence-text capture (owner
  commands: reviews/20261219_arprobe §4.2; donor guard refuses
  TRAIN mechanically until licence_status is RECORDED/VERIFIED).
  On capture: queue reviews/20261215_research/SEQSTEP4AR_ENTRIES_20261218.json
  worktree copy (draft in reviews/20261219_step4entries), re-preflight
  vs fresh snapshot, run exposure check with FULL pinned sha.
- **M1 labelling**: owner pack ~/Downloads/UPB_M1_LABELLING_20261218
  (procedure sent in chat; do not read m1 REPORT before labelling).
- Independent reviews owed: TRIM builders (PROVISIONAL), PT-nasal
  probe scripts re-review after codec tier (done — arcodec scripts
  PROVISIONAL), exposure scanner CI semantics (--fail-on-signature
  adoption decision).

## NOT verified
Listening anywhere; EXP-scale ç FA on TRIM25P-S11 (only s23 lineage
pair run); PT floor receipt re-derivation; per-row draw counts
(expectations only); generated-vs-codec domain gap for probes.
