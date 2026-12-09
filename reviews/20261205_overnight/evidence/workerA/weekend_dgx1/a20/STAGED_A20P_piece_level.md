# A20P (STAGED, NOT RUN; needs Saturday review) — piece-level composition on the table path
Observation (A20, exploratory, not a decision endpoint): held backbone TABLE path ðˤ|ð d .131 [.038, .224] vs released-encoder floor .000;
ceiling table .649. The Mixed23 tokenizer splits ðˤ -> "ð" + "ˤ" and zˤ -> "z" + "ˤ" (verified 00:35 UTC), so the "ˤ" piece is trained by
zˤ/sˤ/tˤ/rˤ in the held arm while ðˤ never occurs. Open question: is the table-path signal composition of trained pieces, or leakage?
Proposed test (no new trainer, existing checkpoints only, CPU + ~15 GPU-min): on the SAME held backbone, generate the 300 KR4 items
with (i) the normal pieces, (ii) "ˤ" replaced by an untrained neutral piece of equal length (control), (iii) ð+ˤ for /ð/ items that are plain
in the reference (false-alarm control); score with kab_probe_score; decision rule to be written before any generation.
Also open: shuffled-feature control (held+shuf d .169) above the factorized arm (.046) — inspect the derangement (ðˤ -> mʲ) and
whether the shuffled column assignment happens to map a pharyngealised neighbour onto ð; CPU-only analysis first.
