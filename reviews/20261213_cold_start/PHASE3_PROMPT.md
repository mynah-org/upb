You are the coordinating agent taking over this research campaign tomorrow morning. The previous coordinator is gone; you have this repository and nothing else (no conversation, no notes). Work READ-ONLY: do not modify any file, do not contact any machine, do not run anything that writes.

Start exactly as the repository tells a new agent to start (AGENTS.md, then STATE.md, then PLAN.md) and follow their pointers as far as you need.

Write a handover-readiness report with these sections:
1. UNDERSTANDING (15 lines at most): the project, the two tracks, what is public, what is staged for release and what blocks it, what is running on each worker tonight, the budget rule.
2. FIRST DAY PLAN: the first twelve actions you would take, in order. For each: the exact command(s) you would run (quote the file and line the command comes from), on which machine, what output tells you it worked, and what you would do if it did not. Mark each action READY (the repository gives everything) or BLOCKED (say exactly what is missing: a path, a host alias, a credential, a rule, a threshold, a script).
3. ONE READOUT END TO END: take the readout of the plain joint holdout's seeds 3 and 4 (the four-seed verdict). Write the full procedure you would follow from "the marker file exists" to "the verdict is recorded": files to open, rules to apply (cite the section), the registered versus the amended gate, the audit to run first, where each number goes, which document rows you would update. Mark every step where the repository leaves you guessing.
4. ONE IMPLEMENTATION TASK END TO END: wiring the checks of branch `trainer-rev8a` into the trainer. From the documents alone, list the changes you would make, the tests you would add, the review you would request and how, and what would have to be true before deployment. Mark what is underspecified.
5. CONTRADICTIONS AND STALE STATEMENTS: every pair of statements that disagree (file:line for both), most damaging first.
6. DECISIONS THAT ARE NOT YOURS: every pending decision that belongs to the owner, with where it is recorded.
7. RISKS IN THE FIRST 24 HOURS: what could go wrong unattended tonight (queues draining, a reboot, a full disk, a keeper latch, a budget refusal), and whether the repository tells you how to detect and recover from each.
8. TOP TEN DOCUMENTATION FIXES, most important first, each as a concrete edit (file, what to add or change).
Cite file:line throughout. Be blunt about gaps; do not fill them with assumptions.
