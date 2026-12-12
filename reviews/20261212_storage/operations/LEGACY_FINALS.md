# Legacy final checkpoints retired, 2026-12-12 10:17-10:24 UTC (owner's approval of that day; both machines idle)

| machine | files removed | GiB removed | free before | free after |
|---|---|---|---|---|
| 1 | 92 of 94 listed | 215.5 | 771.0 | **986.5** |
| 2 | 123 of 125 listed | 287.3 | 843.6 | **1,130.9** |

Two listed files per machine were NOT removed and are left as they are: `frozen/eu14-s7-12000/checkpoint_00012000.pt`
and `frozen/eu8-s5-8000/checkpoint_00008000.pt` sit in directories made read-only when they were frozen (permission
denied). A frozen directory is not unlocked by this procedure.

Removed (per run: `legacy_finals_machine*/allowlist.tsv`): training payloads — final, best and remaining
intermediate checkpoints and optimizer files — of the EU14 and AFR7 stage runs, the Mixed runs that are not
references, the pilots of 20 November, the language-embedding arms, the Xhosa / Shona pilot, diagnostics and the G2P
micro-training arms.

Kept, verified present after the removal:
- every exported inference model (`*.safetensors`) of every run;
- EU14 s9@15000: training checkpoint and optimizer (machine 1) and its frozen pair; published file verified against
  the hub;
- AFR7 a6@11000: training checkpoint (machine 2) and its frozen pair. **Correction of earlier records**: no
  optimizer file of a6@11000 exists on machine 2 and none is in any manifest of today — it was listed as a documented
  milestone but was never on this machine; nothing was removed;
- Mixed references on BOTH machines: `candidates_20261126/R2_13000` (checkpoint + optimizer), `B2_10000`
  (checkpoint + optimizer), the EMA / head variants beside them, the frozen Mixed references, every hardlinked
  milestone;
- the training state of the published Mixed23 N@14250 (every step-14250 file);
- everything under a `moved_aside` directory; 54 payload-named files on machine 2 that are not torch archives
  (unknown kind: protected); any file a record of the current work names (none was found).

Procedure: `../manual/build_legacy_allowlist.py` then `../manual/remove_allowlist.py --execute`; sha256 of every
removed file in `removal_manifest.jsonl`, written before its removal.

## Day total (measured free space)
| | start of day | now |
|---|---|---|
| machine 1 | 118.6 GiB | **986.5 GiB** |
| machine 2 | 290.1 GiB | **1,130.9 GiB** |
