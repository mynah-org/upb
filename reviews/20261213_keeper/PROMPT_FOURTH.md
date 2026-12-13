You are an independent reviewer. READ ONLY. Focused review, owed before a cron-driven "keeper" switches from
--dry-run to live on two GPU workers. Earlier rounds reviewed standalone/keeper.py (all items closed; dry-run GO;
live "GO WITH CHANGES": four defects of the cron wrapper, since corrected but NOT re-reviewed). Your scope:
1. standalone/keeper_cron.sh as corrected, and its tests (in tests/test_keeper.py, the wrapper tests): any
   remaining defect that could (a) start a second queue worker, (b) start a worker against a stop file or gate,
   (c) fail silently so that nobody learns the keeper is dead, (d) write inside the checkout, (e) behave
   differently under cron's environment (no PATH, no HOME quirks, no TTY, /bin/sh as cron shell but the line calls
   /bin/bash explicitly), (f) mis-handle arguments.
2. The dry-run night, summarised below, against the conditions the previous reviewer wrote for going live. Is the
   evidence sufficient? What does a dry run NOT exercise (the actual start path through start_worker.sh / tmux
   from cron) and what minimal supervised check closes that before unattended use tonight?
3. Is it safe to run live from the LIVE checkout (~/upb, which `git pull` changes) rather than from the isolated
   validation copy the dry run used? Which is preferable and why?
4. Exactly what must be true before the crontab line drops --dry-run. Verdict: GO LIVE / GO LIVE WITH CONDITIONS
   (list; say which can be met today in one supervised step) / NO-GO. Brief, concrete, file:line.

Dry-run evidence (both workers, cron every 10 minutes from 2026-12-12 21:49:55 UTC, isolated copy of the checkout):
- worker 1: 57 rounds so far, no gap: 46 "healthy: a queue worker holds the worker lock" while the worker ran
  (it reached its 8-hour runtime limit about 05:07 UTC with an empty queue), then 11 "idle: no admissible entry".
- worker 2: 57 rounds, no gap: 47 healthy, then 10 idle (worker ended about 05:10 UTC, queue empty).
- no undated line, no traceback, no fallback log under /tmp, no "attention", no "start(dry-run)", no "wait",
  no keeper_state.json, no KEEPER_ATTENTION, no KEEPER_STOP file.
- NOT exercised by the night: the decision "start" (the queue was empty when the worker expired), an orphan, a
  stale lock, a failed start, the start budget. These are covered by tests only (34 tests incl. 3 with a real
  queue worker on Linux), and by the earlier manual tick under `env -i`.
- At 06:53 UTC a worker was started BY HAND on each machine with new entries (about 4 GPU-hours queued each;
  more will be queued later, beyond the worker's 8-hour limit at about 14:53 UTC). Tonight nobody watches.

