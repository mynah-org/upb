Onboarding check, read-only. You have never seen this project. Using ONLY this repository's documentation and files (no outside context), write a report with these numbered sections, each short and with the file paths you took the information from:

1. The scientific objective of UPB in your own words (what it is, and what it is NOT).
2. The current architecture (backbone, encoder arms, feature schema, how a capability is acquired).
3. What is demonstrated, what was measured once, and the unresolved scientific questions. Name the limits concerning: modifier detection versus phonetic identity; the shuffled control; cross-voice access; stopping (EOS); GPU-dependent code never run.
4. The current experiment and lab-machine state, and what you would have to re-verify before trusting it.
5. The outstanding implementation validation: exactly which steps, in which order, with which files.
6. The audit ledger: how many findings, how statuses work, how to rebuild it, three findings you consider most important for tonight and why.
7. The single highest-value next research task and its decision rule.
8. How you would invoke an independent reviewer on a change (commands, size limits, what must be sanitised).
9. Documentation defects: anything missing, ambiguous, contradictory, outdated or that sent you to a file that does not exist. Be specific (file, line or heading, what is wrong, what you needed instead). Also say roughly how many files you had to open to answer 1-8 and which were unnecessary.

Do not modify any file. Do not run anything that imports torch. You may run `python3 reviews/20261210_neon_r3_audit/build_ledger.py` ONLY if it writes nothing new (it rewrites generated files: prefer reading AUDIT_LEDGER.md).
