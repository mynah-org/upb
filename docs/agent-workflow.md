# Agent workflow and independent reviews

## Roles (any capable agent can hold any role; what matters is independence)
- implementer: writes code and tests, runs mutation tests, updates the ledger;
- design / methodology reviewer: reads the plan BEFORE implementation;
- implementation reviewer: reads the actual source and tests AFTER implementation;
- the implementer verifies every finding against the code before changing anything, records accepted AND rejected
  points with reasons, and never marks a finding VERIFIED because a reviewer agreed with a patch.
Do not repeat a broad review when neither code nor science changed.

## Permanent arrangement from 14 December 2026 (owner's decision)
- **Main agent: Codex, model `gpt-5.6-luna`, reasoning effort `xhigh`** — research lead and implementer: it reads
  results, chooses branches by the written rules (`PLAN.md` 10.2, 12.3, 13.5), writes pre-registrations, runs
  measures, implementation and scheduling.
- **Independent scientific reviewer: Neon, effort high** — for every pre-registration, every reading of a result
  before a branch is taken, and as a CO-INVESTIGATOR: it is asked for its own diagnosis and alternatives, not
  only for approval (the three rounds of 13 December in `reviews/20261213_research/` are the model: an open
  question with the evidence inline, then a confrontation of the two accounts, then one focused question).
- **Implementation reviewer (read-only): an OpenCode model** as below, for code before it is validated at run time.
- **Optional, for the hardest problems only: Astra Ultra** — an independent audit of the whole campaign or of one
  contested conclusion (its review of 13 December is in `reviews/20261213_astra_63_upb_review/`); never routine.
- What the main agent may NOT decide alone: any training, deployment, upload or budget change (owner's GO); a
  change of `PLAN.md` section 0; re-basing a frozen rule after its table is seen. Before applying a frozen rule it
  writes what the raw table shows in plain terms and stops if the rule's outcome contradicts it
  (`reviews/20261214_measures/EVALUATION.md`).
- When the main agent's quota runs out in the middle of a run (it happened on 13 December), the work order and
  the evidence paths in `STATE.md` are what the next session resumes from: write them BEFORE starting a long run.

## Calling a reviewer from the command line
- Codex: `codex exec -m <model> -c model_reasoning_effort="max" -s read-only --skip-git-repo-check -o OUT.md
  "Read REVIEW_PROMPT.md in the current directory and carry out the review it describes in full. Read-only." < /dev/null`
  run inside a COPY of the relevant tree that keeps the repository's paths (a partial copy produces false
  "missing file" findings). Its sandbox may not be able to run pytest: ask for read-only probes.
- Antigravity (Neon): `agy -p "$(cat PROMPT_INLINE.md)" --effort high`; tool use is unavailable headless, so every
  file is inlined. **Inputs above about 190 KB are silently truncated**: keep a bundle under 150 KB, put the most
  important files first, end with a marker the reviewer must confirm, split otherwise
  (`reviews/20261211_afternoon/build_inline.py` enforces this).
- OpenCode (any model it serves; used since 2026-12-13 with a free hosted model, `opencode/muse-ember-1.1-free#max`
  — availability and price of a model are NOT guaranteed, nothing may depend on it):
  `REVIEW_MODEL='provider/model#variant' tools/review/opencode_review.sh WORKSPACE PROMPT.md OUT_PREFIX`.
  Provider setup is the user's (`opencode auth`); no credential is written in this repository.
  **Read-only contract, enforced and checked, not asked for**: (1) the WORKSPACE is an exported copy
  (`git archive COMMIT | tar -x -C WORKSPACE`, plus the files of an uncommitted change), never a live checkout —
  the script refuses a directory with `.git`; (2) the script writes an `opencode.json` there that denies every
  tool except read / glob / grep / list (edit, write, shell, web, sub-agents, other directories), and runs
  `opencode run --standalone` WITHOUT `--auto`; (3) the workspace is hashed before and after, and the tool calls of
  the session are listed: a changed tree or a tool outside the four makes the run fail. Why this is needed,
  measured on 2026-12-13 with a canary directory: a deny list passed through the `OPENCODE_CONFIG` variable to the
  background service was NOT applied (the model created a file and ran a shell command); the project-level file
  with a private server was (both refused, files absent). Repeat the canary after an OpenCode upgrade.
  A reviewer of this kind reads; it does not modify repositories, start jobs, touch worker state or decide a
  promotion. Structured output (`OUT_PREFIX.jsonl`) and the extracted report (`.md`) stay OUTSIDE the source tree
  until sanitised and reconciled.
- Reviewers are interchangeable: a review is defined by its prompt, the exact commit and the scope, not by the
  tool. Use whichever of Codex, Neon or an OpenCode model is available; for a high-risk change use two that do not
  share a session, and give each a fresh session.
- **Reconciliation** (one file per review, `RECONCILIATION.md` beside it): every substantive finding is classified
  as ALREADY KNOWN / ALREADY FIXED / CONFIRMED NEW / PARTIALLY CORRECT / REJECTED WITH EVIDENCE / UNVERIFIED
  HYPOTHESIS. A critical finding is reproduced where practical and gets a test that fails before the fix and
  passes after. A scientific hypothesis needs its experiment: two reviewers agreeing is not evidence. No second
  review round for a low-impact change.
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
