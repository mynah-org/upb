# Operating the workers: generations of layout, and the incidents behind the rules

Current operating rules are in `docs/dgx.md`, `docs/STANDALONE.md`, `docs/storage.md` and `STATE.md`; current
traps in `docs/pitfalls.md`. This file adds what those do not explain: why the worker file systems look the way
they do, and the incidents of November that produced rules still in force. RECORDED unless marked; directory
listings VERIFIED 2026-12-14.

## 1. The machines

Two ARM64 workers of equal standing with one GPU each and **unified memory (about 121 GB shared by CPU and
GPU)**. Each has a 3.7 TB disk; worker 2 was at 77 % on 14 December. They are on the owner's local network;
no cloud is involved except a few hours of one rented GPU on 29 November for exploratory probes.

Consequences of unified memory, each learned once:
- A loader written for a machine with separate RAM can exceed the total: a checkpoint loaded twice during the
  move to the GPU, or a no-cache inference path with quadratic history, froze a worker (network up, shell dead)
  until it was killed by hand.
- Page cache counts: large copies fill it (73 GB seen) and the next model load dies with an out-of-memory
  error at placement. The page-cache guard and `cpu.sh` wrapper exist for this.
- No heavy CPU analysis (more than about 5 GB) beside a queue that may start a GPU job.

## 2. Directory generations on a worker (home-relative)

| tree | period | what it is | touch? |
|---|---|---|---|
| `~/frankenstein-lab/phon/` | November | the phoneme line: `recipe_eu/`, `recipe_africa/` (per-language data and stage runs s*, a*), `v3_prep_058/059/` (frontend-2 group manifests), `v3_060/` (Mixed21 arms, candidates, `data_*` manifests), `pilot_xhsn/` (Mixed23 pilot, `data_N`), `frozen/` (published exports), `release_v2/`, `langemb_exp/`, `mls_*` extractions | data sources of the G1 pool live here: never move or clean without the allowlist procedure |
| `~/frankenstein-lab/envs/`, `africa_tts*/`, `code-*` | November | environment and pinned code copies of the legacy trainer and labs (`code-px-<commit>`) | legacy |
| `~/mynah-s2s/queue/`, `~/gpu.lock`, `~/frankenstein-lab/gpu_budget_*.tsv` | November | first queue generation (`jobq`): job files declaring need, budget file and cap; one runner in a terminal multiplexer session | legacy; `~/gpu.lock` is still honoured |
| `~/upb-remote-evacuation-20261129/` | from 29 November | the tree evacuated from the rented GPU; holds the coordinator with the persistent queues (second generation) and, from 9 December, the campaign queues `campaign_20261209_*` | live queues were here through campaign R9 / R10 |
| `~/fable-upb-staging/` (`$STAGE`) | from 30 November | staging root: `data/` (pools), `regression/` (every dated experiment; `regression/upb_native_r9` = `$R9`, the hash-pinned campaign tree with `runs/`), `release/`, `checkpoints/`, `cpu.sh` | `$R9` is never edited in place |
| `~/upb-runtime/` | from 12 December | standalone runtime: the foundation (hard links to the hub cache), audit and keeper state | current |
| `~/upb/` | from 12 December (worker 2 seen 14 December) | a checkout of this repository for standalone launches | follow `docs/STANDALONE.md` |
| `~/stit-integration/`, `~/stit-backends/`, `~/stit-sandbox/` | December | pinned STIT copy; isolated optional recogniser back ends (own environments and caches, CPU) | see file 07 |
| `~/research-provenance-20261206/` | 6 December | source backups made for the provenance addendum | protected |

Many other directories in a worker's home belong to OTHER projects of the owner (speech recognition, a
duplex speech engine, music, quantisation experiments). They are not UPB's: never clean them on UPB's
initiative. A directory the owner names for deletion still needs the interpreter check of section 4.

## 3. Queue generations

1. **`jobq`** (November): one job file = one GPU job; lock file; per-experiment budget ledger; process-tree
   cleanup with a "stragglers" verdict.
2. **Persistent queues** (29 November): JSON queues with a worker loop per lane, written so research continues
   without the development machine.
3. **Campaign queues** (9 December): entries `PENDING` / `HELD`, gate entries that release training stages
   (budget guard, arm-command check, ledger gate), tools `qadd`, `qstat`, `qrelease`, `qhold`, `qretry`,
   `qrecover`, `qdryrun`; a keeper restarted by cron.
4. **Standalone runner** (12 December): `standalone/` in this repository; see `docs/STANDALONE.md`.

On 13 December the held entries of the old campaign were left HELD with the reason in the queue, and the
`@reboot` recovery line was commented out with a backup of the crontab (`STATE.md`).

## 4. Incidents and the rule each left

| date | incident | rule |
|---|---|---|
| 10-11 Nov | a 42 GB checkpoint loaded twice; a no-cache inference path; a float64 ridge fit beside the queue: out of memory, one frozen machine | estimate peak = CPU copies + GPU copy + page cache before a large load; memory guard on every large job |
| 11 Nov | a job derived by text substitution kept the old output path and overwrote a previous run; stale files were then deleted | every output path of a derived job is checked as new; nothing under results is deleted, only moved aside |
| 24 Nov | the agent began designing a new loader and trainer wrappers although the project's own pipeline already did the job | reuse the existing pipeline first; report existing entry points and minimal deltas |
| **25 Nov** | **the "mixed" run trained on half the data**: latents copied, original audio not; the legacy loader re-reads original audio for the window after the prompt cut and silently skips unreadable rows, logging once per 1,000 failures; the loss curve looked normal | data gate on every row through the real loader; count what the loop consumes; stop at the first skipped row; a green loss curve is not evidence a language was trained |
| 25 Nov | a run started with the wrong validation file; one validation recording existed only on the other machine | the gate also covers the validation file (hash of the parent's) and every local path of the resolved configuration |
| 25 Nov | an aborted attempt's consumption file would have been counted as exposure | aborted attempts are moved out, renamed `EXCLUDED_…`, with a note |
| 28 Nov | a smoke run wrote into another arm's directory because a copied configuration kept its `run_dir` | an arm never writes into another arm's directory; enforced before the trainer starts |
| 28 Nov | validation raised inside the trainer and the exit handler waited on loader children that ignore SIGTERM: hang until timeout; a later hard exit orphaned five loader processes | kill children explicitly; a job is judged also on leftover processes |
| 28 Nov | a stale consumption record from a previous attempt blocked a rerun; a preflight was redesigned after failing | never relax a failed gate to pass: keep the result, state the discrepancy, justify the new criterion |
| 28 Nov | experiment arms queued before a complete preflight | the full production lifecycle (resume, validation, save, shutdown, export, serve) is exercised before a matched experiment trains |
| 28 Nov | one manifest row's text printed to the development machine | never print dataset rows or text off the workers; aggregates only |
| 28-29 Nov | the lab decoder dropped clips shorter than 8 frames: 142 of 208 attempts vanished from an evaluation | report attempted-item denominators; a missing output is scored, not dropped |
| 1 Dec | near-silent outputs traced by ear to near-silent voice prompts; a recogniser blind to some phones | prompt quality is audited; evaluator validity is a dimension of every result (origin of the STIT-first policy) |
| 1 Dec | a worker saturated by a runaway CPU process | the owner killed it; CPU work goes through the wrapper |
| 3 Dec | prompt = head of the target recording in every self-prompt row (generation 0 data) | prompt contract measured by STIT; self-prompt rows are split |
| 4 Dec | "no instrument exists" declared for voicing, aspiration, labialisation, length — earlier work already measured them | inventory STIT and earlier work before declaring an instrument missing; say UNAVAILABLE or EXISTS_UNCALIBRATED |
| 9 Dec | power cut on worker 1 (cause unknown, no UPS) | recovery made machine-local; origin of the recovery-checkpoint work |
| 9 Dec | an authorised directory removal took a virtual environment's base interpreter with it; every new job failed for six minutes | before deleting a tree: read every `pyvenv.cfg` `home` line and list symlinks into it, untruncated. On worker 2 the path `~/omni-pub/uvpython/cpython-3.12-linux-aarch64-gnu` is now a link to the system interpreter: do not remove it |
| 9 Dec | first pool build pointed every row at one recording (stale loop variable) | assertions on unique sources in the builder; the invalid directory is kept, named as such |
| 10 Dec | patch → smoke → wait → context loss cycles; fixes that introduced defects; a stage released before all findings were reconciled | one audit ledger; PATCHED is not VERIFIED; a regression of a fix is a new finding; stages released only through the ledger gate |
| 11 Dec | an inlined review prompt of 247 KB was silently cut at about 190 KB | keep an inlined review under about 150 KB; read the reviewer's first lines for a truncation note |
| 12 Dec | nine review rounds of an automatic pruner recovered no disk space | storage is recovered by a manual allowlist of individual files with hashes in a removal manifest, on an idle machine |
| 13 Dec | a read-only reviewer configured through an environment variable was not read-only (a canary wrote a file) | reviewer isolation is enforced by a configuration file in an exported workspace and verified by hashing the workspace before and after |
| 14 Dec | a metadata recovery joined the pool to neighbouring manifests instead of the one named in the pool's receipt | read the receipt; join by full path (file 03) |

## 5. Small practical facts

- Shell on the development machine is zsh: `"$h:path"` applies a modifier — write `"${h}:path"`; a here-document
  over ssh can run lines locally — write the script locally and pipe or copy it.
- `pgrep -f` over ssh matches its own command line; killing by pattern is forbidden anyway: exact process id.
- An `until ls a b` loop never exits when one file is missing; test with `grep -q`.
- `importorskip("torch")` does not skip on the development machine (torch is installed there): name the
  pure-Python test files explicitly; model tests run on a worker.
- A status file written with one machine's home path points at nothing on another: no absolute home paths in
  anything copied between machines.
- Read the time with `date -u` on the worker; verify the queue before saying something is running.
- Waiting: one background waiter with checks at least five to ten minutes apart; never a polling loop.
- Driver-level GPU accounting was disabled on both workers in November: GPU minutes of that period are
  wall-time upper bounds.
- Listening packs: the listening laboratory (`tools/listening_lab/`) builds packs on worker 1; a copy served on
  the local network was used by the owner; packs the owner asks for may be copied to the development machine.
