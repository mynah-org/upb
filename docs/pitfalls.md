# Known pitfalls (each cost time once)

- **A reviewer saw a truncated input and did not say so at first**: inline bundles over ~190 KB are cut. Check the
  first lines of every review for what it could not see; record it in the ledger.
- **A control that was not a control**: the shuffled map left the acquisition language's new segments with true
  vectors. Audit what a control really does to the inputs before reading its result (`next/shuffle_audit.py`).
- **A pair that is not a modifier pair** (q|k) declared to a tool that checks modifier relations: refused on every
  seed. Declare only pairs that differ by a modifier.
- **Logged losses of a trainer with a learned loss weight** drifted and were read as progress. Read free-running
  outputs.
- **A panel passed as the evaluator's whole manifest** generated a third of its rows; a retry reused a stale
  generation. Readout directories are new, checked against panel and checkpoint hashes.
- **Marks written in front of a base** (prenasalised stops, nasal clicks), tone marks and precomposed letters are not
  "suffix modifiers": decompose on feature vectors, not on character lists.
- **A capital letter in a phone string** doubled an exposure count; **rows without a phone field** were silently
  unsearched. An audit must say what it could not read.
- **Survivorship**: files the scorer cannot align vanish from every rate. Report coverage.
- **Exit code 0 is not success**: the parent trainer exits 0 when stopped early; a wrapper wrote COMPLETE after a
  failed step; a non-null intervention that touched nothing looked like "no effect".
- **Refitted EOS head**: belongs to one checkpoint, one weight set (raw or EMA) and one guidance value; never a
  training parent; a fit and its confirmation must not share speakers.
- **zsh**: `"$h:path"` expands a modifier; write `"${h}:path"`. **Waiter loops**: `ls a b` in an until-loop never
  exits; use `grep -q`. **`pkill -f`** is forbidden: exact PID only.
- **Unified-memory machines** freeze on large page-cache loads: use the CPU wrapper and the cache guard.
- **importorskip("torch")** does not skip where torch is installed: on the development machine name the pure test
  files explicitly.
- **Disk, not budget, ended a night once**: an arm wrote 13 GB of checkpoints; save the final checkpoint only.
- **A status file written with the development machine's home path** pointed at nothing on the workers: no absolute
  home paths in anything that is copied between machines.
