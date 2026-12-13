# Pre-queue review of the night's two blocks (13 December) — reconciliation

Reviewer: Neon, high effort, read-only, from the pre-registrations and the specifications (`PROMPT.md`,
`NEON.md`). Verdict: both blocks GO WITH FIXES. Every fix was applied BEFORE anything was queued.

| finding | class | done |
|---|---|---|
| F2 rule 1: a save inside a 4,000-step run is not a rerun of a 1,000-step run; its threshold clause pointed at thresholds that do not exist | CONFIRMED | rule 1 is descriptive only; no threshold depends on it |
| F2 rules 2 and 4 not decidable: SUSTAINED defined jointly but used per step; a branch approved 2,000 steps when parents were already lost there; no branch for "both steps fine", for DEGRADES, for a seed split; interval unit unstated | CONFIRMED | definitions per step, 95 % interval over the 100 sentences, a five-row table tried in order, the split takes the smaller step count |
| F2 rule 3: caps compared with the anchor's RAW panel although the run starts from its EMA weights; pooled caps; no guard on French's own cap rate | CONFIRMED | per calibrated language against the anchor's EMA counts (+2); French guard (more than 20 of 200 at the cap) |
| F2 measures French under more exposure than a consolidated run | CONFIRMED (scope) | stated in "What it is not" |
| F2 specification: no evaluator pin on the parent-language and French generations | CONFIRMED | pin `c89b99e` added to the 14 generation entries (the pin of the day's other generations) |
| both specifications chain the second seed's training onto a secondary EMA entry | CONFIRMED | the second training depends on the first training only |
| C1: a gate failure in seeds 3-4 would have left a passing two-seed result standing (asymmetric) | CONFIRMED | the four-seed reading is the verdict; a VERIFIED run failing a gate makes it not readable, whichever seed; infrastructure failures are re-run |
| C1: "both seeds" unmapped; C1 strength could differ between seeds | CONFIRMED | "all four seeds"; one strength for all |
| C1: a four-seed C2 had "a third seed" as follow-up | CONFIRMED | follow-up written by cause |
| the PXZS4 half of the specification was not shown to the reviewer | checked here | 24 entries, no stray name of the third seed except the training dependency, seed 20261212, EMA variable on the EMA entry, the same exclusion |
| optional: EMA parent panels at 2,000 steps for a paired 2,000 / 4,000 EMA line | NOT TAKEN | the EMA line decides nothing in this block; it can be generated later from the saved checkpoints |
| worker imbalance (1 seed on worker 1, 3 on worker 2) | NOTE | stated as a limit in the amendment |
