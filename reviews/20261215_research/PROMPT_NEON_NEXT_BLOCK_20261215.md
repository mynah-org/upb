# Neon High co-investigator review — next UPB research block

Read the supplied plan context, prosody results, MIT comparison, and the new
CPU audit. This is a scientific design review, not authorization to train,
queue, upload, or change the budget.

UPB's non-negotiable objective is one universal, shared, controllable and
compositional phonetic backbone that acquires from few representative
languages, retains capabilities, composes unseen feature combinations, and
generalizes to unseen phones, contexts, languages and speakers. Do not replace
this with coverage or a many-language baseline.

Give an independent diagnosis and propose one cumulative next block, with
parallel DGX allocation, costs, controls, preregistered decision tree and
failure interpretation. Separate three levels: exploration, confirmation and
publishable evidence. No new training is authorized yet.

Address all three tracks:

1. Prosody/EOS: cap traces never cross the -1 threshold at seeds 29/47, while
   seed 11 has no caps. Explain what this rules out and what remains between
   stop-head instability, decoder stochasticity, prompt-rate/channel effects,
   and target/data defects. Choose the smallest next CPU or generation-only
   probe that can discriminate them and does not rely on artificial silence.
2. MIT G1.1: assess whether the 612 unsafe rows are mostly deterministic
   orthography/Unicode repairs, what can be repaired without changing the
   phonetic sequence, and how to handle the two Yoruba word-count mismatches.
   Propose fail-closed adjudication strata and a minimal acoustic adjudication
   before any training.
3. Main UPB science: choose the highest-information next generation-only or
   CPU test for causal feature control/composition, especially the gap between
   the promising held-out pharyngealisation result and the unresolved fast
   core-feature case. Keep G-ctl/geodesic contracts and codec/recognizer gates
   explicit; do not promote the old C1 greedy counts.

Then propose a single future training block for owner GO only. It must compare
matched controls, preserve G1-original, state the total GPU-hour ceiling,
assign jobs to both DGX, list the model/data/checkpoint lineage, specify gates,
and give a decision tree that stops or branches after the first readout. Favor
the smallest mechanism-discriminating block; do not add architecture merely
because a hypothesis is interesting.

Return sections: MEASURED, DIAGNOSIS, CPU/GENERATION BLOCK, TRAINING BLOCK FOR
GO, DECISION TREE, RISKS, and NOT VERIFIED. Confirm the END OF INPUT marker and
file count in the first line.
