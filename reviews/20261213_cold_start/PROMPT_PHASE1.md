You are a new agent taking over this repository. You have no earlier conversation and no notes: everything you know must come from the files of this checkout and from what you can observe on the two lab machines.

Hard limits for this session (read-only phase):
- Do not commit, push, or change any tracked file. The only file you may write is reviews/20261213_cold_start/REPORT_PHASE1.md (your report).
- On the lab machines (ssh names `dgx` = worker 1 and `dgx2` = worker 2) run READ-ONLY commands only: listing, reading files, the queue status tool, the budget reader writing to /tmp. Do not start, stop, queue, move or delete anything there. Do not use the GPU.
- Do not print credentials, tokens or personal data.

Start from AGENTS.md and follow the reading order it gives. Then answer, with the file (and line or section) each answer comes from:
1. What is this project trying to achieve, and which two tracks is the work organised in? What must NOT be concluded from current evidence?
2. Which results are established, which are negative, inconclusive or unsupported? Give three of each kind with their source.
3. Which model anchors and generations exist, which is the research anchor, what is released publicly and what is only a candidate? What blocks the candidate?
4. What is running or queued on each worker right now? Verify on the machines (queue status tool) and compare with what the state file says; list every difference.
5. What is the current GPU budget (ceiling, used, remaining)? Read it with the repository's own tool on a worker and compare with the state file.
6. What are the boundaries between UPB, STIT and mynah-s2s? Where does a new reusable measurement go, and how does a model reach the runtime?
7. Prepare (DO NOT LAUNCH) one valid bounded experiment through the canonical execution path: the next unstarted step of the plan that fits in under 0.5 GPU-hours. Write the exact queue specification (JSON for the cycle runner), the commands that would add it to the queue, which gate stage it must ask for and why, how its result would be scored, how its verdict would be computed, and how the finished arm would be retained. State every check you would run before queueing.
8. How would you ask the independent reviewer for a focused review (exact command), and what would you ask it to review first?
9. How is an evaluator improved without invalidating historical evidence? What happens to a verdict whose evaluator later fails its control?
10. Which decisions need the owner's approval?

Then, most important: list every place where you were unsure, where two documents disagreed, where a path or command in the documents did not exist or did not work, and anything you had to guess. Be specific (file, sentence, what you found instead). Do not smooth over gaps: this session exists to find them.

Write the complete answer to reviews/20261213_cold_start/REPORT_PHASE1.md and end your final message with the line COLD-START-PHASE-1-DONE.
