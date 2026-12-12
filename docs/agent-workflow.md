# Agent workflow and independent reviews

## Roles (any capable agent can hold any role; what matters is independence)
- implementer: writes code and tests, runs mutation tests, updates the ledger;
- design / methodology reviewer: reads the plan BEFORE implementation;
- implementation reviewer: reads the actual source and tests AFTER implementation;
- the implementer verifies every finding against the code before changing anything, records accepted AND rejected
  points with reasons, and never marks a finding VERIFIED because a reviewer agreed with a patch.
Do not repeat a broad review when neither code nor science changed.

## Calling a reviewer from the command line
- Codex: `codex exec -m <model> -c model_reasoning_effort="max" -s read-only --skip-git-repo-check -o OUT.md
  "Read REVIEW_PROMPT.md in the current directory and carry out the review it describes in full. Read-only." < /dev/null`
  run inside a COPY of the relevant tree that keeps the repository's paths (a partial copy produces false
  "missing file" findings). Its sandbox may not be able to run pytest: ask for read-only probes.
- Antigravity (Neon): `agy -p "$(cat PROMPT_INLINE.md)" --effort high`; tool use is unavailable headless, so every
  file is inlined. **Inputs above about 190 KB are silently truncated**: keep a bundle under 150 KB, put the most
  important files first, end with a marker the reviewer must confirm, split otherwise
  (`reviews/20261211_afternoon/build_inline.py` enforces this).
- Sanitise every bundle: no home paths, addresses, user names, client or person names, credentials, provenance
  archives or unrelated files. Save prompt and answer side by side under `reviews/<date>_<topic>/`.

## The audit ledger
- Source: `reviews/20261210_neon_r3_audit/build_ledger.py`; `add(id, source, ref, severity, class, description,
  status, blocks, verification, patch, tests, mutations, evidence, ...)`, `amend_pm(id, status, note, ...)`.
  Run it: it writes `AUDIT_LEDGER.json|md` and must print `ledger consistent`.
- Ids are stable and never reused. Statuses: OPEN, CONFIRMED, PATCHED, VERIFIED, REJECTED (rationale), DEFERRED
  (rationale and mitigation; never for a blocking finding). Keep failed verdicts; append corrections.
- A stage of the campaign is released by the ledger gate on the worker; a finding that blocks a stage must be
  VERIFIED or REJECTED there, with evidence produced on the deployed revision.

## Session procedure
Start and end: `../AGENTS.md`. After any interruption, context loss or handoff: reload the ledger and `STATE.md`
before deciding anything. Dated detail goes under `reviews/<date>_<topic>/`; `STATE.md` stays compact.

## Two agents, two clones
A second agent (a cold-start test, a reviewer with tools, another provider) works in ITS OWN clone of the
repository, never in the checkout a coordinator is writing to: files changing under a session and generated outputs
(the ledger) that no longer match the commit make its observations unreliable (cold-start phase 2, gap 7).
