# Block E1 (cool-down) and a provenance question: the review of 13 December and what was done

`PROMPT.md`, `NEON.md` (Neon, effort extra high). Part A verdict: NO-GO as written. Part B: not a blocker, three checks.
| point | class | what was done |
|---|---|---|
| A: premature — the mixes of 14.2 and other existing-file readings come first | CONFIRMED | E1 is not queued; section 14.3 carries the refusal; 14.2b pre-registers the two eval-only readings asked for (the line raw → EMA; a plain mean of raw checkpoints) |
| A: the cosine to a tenth cuts the learning-rate integral by about 45 % and cools both groups | CONFIRMED (0.55 mean factor after warm-up, from `lr_factor`) | the redesign must preserve the integral and separate the groups |
| A: predicted outcomes without a decision branch; thresholds on a mean moved by a few generations at the cap | CONFIRMED | to be fixed in the redesign; 14.2b gives cap counts and cap-free means beside every number |
| A: "the `K0Le` entry has a stray positional 0" | REJECTED WITH EVIDENCE | the bundle's listing was cut at 170 characters inside `--max-donor-rows 3000`; the specification's arguments are right (read back) |
| A: read the stop-logit traces directly (`eos_traces.jsonl`), aligned to the measured end of speech | CONFIRMED, OPEN | CPU work owed; not done yet |
| A: ranking for tonight — step-2,000 panels and eval-only probes first; a second seed of the plain chain second; E1 third; the all-rows arm last | ADOPTED | the step-2,000 panels are queued (worker 2) or wait for their weight comparison (worker 1); the probes of 14.2b are queued |
| B: the trainer-file difference in three raw partners | CLOSED by the audit's second pass | both sides' evaluator contracts declare and hash the sources they loaded; they are equal (`reviews/20261213_audit/AUDIT.md`, section 3). Section 14.1's sentence is corrected |
| B: raw sides were scored inside the generation entry, EMA sides by the collection script | CONFIRMED, then CLOSED | one raw panel of 12 December re-scored today on a copy: 856 of 856 token records identical (`reviews/20261213_audit/AUDIT.md`, section 3) |
