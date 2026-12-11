# U7 — donor redundancy: build, smoke and queue (2026-12-04, worker A build → worker B main lane)

Status: arms built, matched and audited on CPU; pre-registration frozen; queued on worker B's main lane
(`persistent_dgx2.json`). **No U7 result exists yet.** Evidence labels: MEASURED (computed here), NOT VERIFIED.

Question: does teaching q (and ħ, ʕ, emphatics) from two independent languages make the capability reusable outside the
donor's voice, beyond what more speakers or more data alone do?

## 1. Design as queued (Stage A amended by the coordinator's co-review corrections BEFORE any queue entry)

The first build (v0: 3 h Kabyle-40 / 1.5 + 1.5 h Kabyle+Arabic / 3 h Kabyle-120, pool-token matching) was replaced
before anything was queued. It is moved aside in `run/u7_superseded_v0/` and `regression/u7_redundancy/superseded_v0/`
on worker A. The v1 changes follow COREVIEW §4 / V6:

1. **Shared Kabyle core.** Every arm = the same 1.344 h Kabyle core (20 speakers, 1,151 rows; 20 of the 40 Kabyle
   speakers with most pool audio, salted hash `core1`) + a matched 1.35 h replacement half.
2. **q|k is the deciding contrast.**
   - ħ|χ and ʕ|ħ are secondary.
   - zˤ is driven to 0 in every half, so zˤ exposure comes only from the core (Kabyle retention).
   - ðˤ is secondary. sˤ, tˤ and dˤ have no instrument.
3. **Realised exposure is matched, not just pool counts.**
   - Rows are matched (±2 %) as well as hours and tokens, because the trainer samples rows uniformly.
   - The exact trainer data path and sampler were replayed on CPU. Each arm's plan row order was then chosen among 48
     deterministic orders so that fed tokens sit at the cross-arm expectation.
4. **Sentinel screen first.** 4 arms × 1500 steps, then the readout with a GO rule. The full runs resume each sentinel
   checkpoint to 4000 steps (same plan, optimizer state kept), so the sentinel compute is not wasted.
5. **Primary endpoint** = unseen-voice (host) q|k d, arm b against the best single-donor arm.
   - Conditions: comparable donor d, and no plain false-alarm increase.
   - Also measured: Arabic held-out speakers in-language, and an Arabic-voice prompt condition.
   - Table path first. Confirming the winner on matched CPE is a later step.
6. **Optional control d is included.** Arabic rows without q, with the q dose matched by Kabyle q-carrier rows.

Three caveats on this design:
- **Halves are 1.35 h, not 1.5 h.** At 1.4–1.5 h the a-half (20 speakers with about 5 min each, zˤ rows excluded) cannot
  reach the hours while matching. Those searches FAILED and are kept in `sel/`.
- **The core was not rotated.** One core draw only. The rotated core (`--core-salt core2`) is pre-registered as the
  seed-2 replicate.
- **The sentinel uses the full matched arms**, not smaller subsets, and resumes them.

## 2. Arm tables (MEASURED; `run/u7_{a,b,c,d}/build.json`, segmentation stit.ipa-seg/1 + ignore_length)

| arm | rows | h (kab / ar) | speakers (kab / ar) | s per speaker min / median / max | median length s |
|---|---|---|---|---|---|
| a kab-40 | 2,334 | 2.693 (2.693 / 0) | 40 / 0 | 215 / 242 / 291 | 3.94 |
| b kab+ar-40 | 2,341 | 2.690 (1.344 / 1.346) | 20 / 20 | 128 / 242 / 364 | 3.82 |
| c kab-120 | 2,339 | 2.694 (2.694 / 0) | 120 / 0 | 25 / 54 / 243 | 3.84 |
| d kab+ar-q0 | 2,340 | 2.693 (1.769 / 0.924) | 40 / 20 | 38 / 147 / 306 | 3.89 |

Label tokens per arm (core + half):

| arm | q (init / med / fin) | q from ar | ħ | ʕ | ðˤ | zˤ | sˤ | tˤ | dˤ | k | h |
|---|---|---|---|---|---|---|---|---|---|---|---|
| a | 774 (64 / 615 / 95) | 0 | 750 | 683 | 495 | 105 | 97 | 300 | 0 | 410 | 185 |
| b | 774 (64 / 615 / 95) | 391 | 757 | 696 | 488 | 105 | 98 | 300 | 150 | 495 | 1,022 |
| c | 774 (64 / 615 / 95) | 0 | 753 | 691 | 491 | 105 | 98 | 301 | 0 | 474 | 385 |
| d | 773 (64 / 614 / 95) | 0 | 755 | 695 | 489 | 105 | 98 | 301 | 119 | 486 | 927 |

Not matched (structural, reported): plain h and k (Arabic is h- and k-rich), dˤ (Arabic only), rˤ (Kabyle only).

Realised fed tokens (exact sampler replay, `order.json`):

| arm | q at 1500 steps | q at 4000 steps | k at 4000 steps | effective fed speakers |
|---|---|---|---|---|
| a | 1,992 | 5,312 | 2,798 | 39.8 |
| b | 2,000 | 5,290 (ar 2,674, kab 2,616) | 3,285 | 37.9 |
| c | 1,989 | 5,220 | 3,241 | 66.5 |
| d | 1,978 | 5,314 | 3,258 | 48.3 |

Replay is the same in every arm: 1,320 cached corrected kab1b rows (the same 87 rows without a prompt are dropped, as in
K1), 16,000 replay draws per arm, and the same distribution by language. The draw sequence differs between arms.

STIT on each arm (`regression/u7_redundancy/stit/`, STIT copy 06ba2d8):
- **training-contract** on the target rows: verdict WARNING. Relation independent_same_speaker 100 %; relation,
  speaker, composition and integrity PASS. The transcript-rate heuristic flags 230–283 rows per arm, the same kind of
  WARN as the K1 and Arabic audits.
- **coverage-loss vs the K1 manifest:** PASS for all four arms.
- **atlas** (`--unique`): `atlas_{a,b,c,d}.{txt,json}`.

Pools:
- Kabyle: `kab_train` minus the 942 rows carrying a reserved novel word, so the novel-word evaluation stays novel for
  every arm.
- Arabic: vowelled-only rows from `ar_train_full`, 2–20 s, hard scan flags excluded (the Kabyle rule). That is
  10.45 h / 135 speakers, not 13.2 h: the 13.2 h figure counted rows outside 2–20 s or with hard flags.

## 3. Evaluation (frozen before generation)

- **PREREG:** `regression/u7_redundancy/PREREG_U7_20261204.md`, sha256 `e43b760cd5f63baefcd228b69847189a6f1543f7cda0ee4fe33100caba80d4b4`.
  The same file is on both workers.
- **Frozen inputs (sha prefixes):**

| input | sha256 prefix |
|---|---|
| `selection_frozen.json` | ae5e1b01 |
| `order.json` | 12d04c76 |
| `items_u7.json` | 998a6a82 |
| `eval_items.json` | 29c048e0 |
| preserve gate copy (identical to worker B `regression/preserve_gate.py`) | cd0f75b7 |
| plans a / b / c / d | f7a36b08 / 2ea4e510 / b5ebabbb / 35313a3e |

- **Reuse panel** (`u7_items.py`, the same logic as `h1_build.py`): 200 host sentences, 165 q|k pairs and 57 zˤ|z pairs.
  - 126 held-out units: the H1 pool, including the 97 H1KV-x units.
  - 74 units from `mls23clean/train` minus every replay row. These are Mixed23-seen texts, flagged; a sensitivity
    analysis on held-out units only is pre-registered.
  - Voices: host (unseen), Kabyle (held-out), and Arabic (199 held-out ar_eval speakers; q|k texts only).
  - This meets the pilot's ≥ 150 units.
- **In-language:** 150 Kabyle held-out speakers and 150 Arabic held-out speakers, one q-bearing row each, scored with
  the unchanged Kabyle L12 probes through `h1_core.Scorer`.
- **Preservation:** kab1b eval_replay, 120 rows × 2 seeds, scored with the frozen preserve gate per arm.

Rules:
- **Sentinel GO:** every core arm needs Kabyle held-out q|k d(arm) − d(base) ≥ .15 with lower bound > 0, and a k
  false-alarm increase ≤ .15. NO_GO leaves the full jobs PENDING forever, because they need PASS.
- **Full-run donor bar:** at 4000 steps, an arm with in-donor d < .30 makes its transfer reading INCONCLUSIVE.
- **Primary:**
  - Redundancy = b ≫ a and b ≫ c, with b's host plain false alarm not more than .05 above a / c, and b's donor d not more
    than .10 below the best single-donor arm.
  - Speaker diversity = c ≫ a and b ≈ c.
  - Mechanism change needed = all ≈ a.
  - Anything else is INCONCLUSIVE, which means more items before more training.
- **Secondary:** b − d, and the Kabyle- and Arabic-voice VE and DID.

## 4. Smokes (CPU)

- **Readout on synthetic data** (worker A, `smoke/synth_*`):
  - The planted redundancy scenario gives "PRIMARY: b beats the best single-donor arm".
  - The planted null gives INCONCLUSIVE, because the synthetic independent-draw CIs are about ±.09 wide. Real paired
    data should be narrower; the pilot measured an SE of .038 at 83 units.
  - The sentinel GO path triggers.
- **Training smoke on worker B** (`smoke/smoke_train.*`): the exact `train_r1.py` call ran on CPU for arms b and d.
  - A 2-step dry run passed the restoration self-test (`merged_delta` / `reloaded_factors`: PASS).
  - A resumed dry run from that checkpoint, which is the path the full runs use, also passed.
- **The real GPU job confirmed the sampler replay.** U7-S-train-a fed 2,334 target and 1,320 replay rows, with
  87 no-prompt drops, exactly as the CPU replay predicted.
- **Eval-job smoke on worker B** (`smoke/smoke_eval.*`, `smoke/runs/U7SMK-*`): the exact `u7_eval.sh` ran in all three
  modes on CPU, with the 2-step smoke deltas, 2 items per role and 40 frames.
  - **sentinel:** generation, both scorers and the readout ran. The smoke deltas give NO_GO, as expected.
  - **inlang:** in-language scoring, recognition / preservation scoring and the frozen gate per arm all ran.
  - **panel:** host, Kabyle and Arabic voices were generated, scored and read out. The donor-insufficient
    INCONCLUSIVE branch fired, as expected for smoke deltas.
- **One fix came from the smoke, before any U7 generation.** `u7_readout.py` bootstrap: when most resamples are
  undefined (too few tokens), it now returns no interval instead of crashing. No decision rule changed. The sha of
  `u7_readout.py` is printed in each eval job's log.

## 5. Copies (worker A → worker B, host to host by IP, `rsync -rtO --ignore-existing`, no `--delete`, nothing on the Mac)

New directories on B:
- `run/u7_{a,b,c,d}`
- `regression/u7_redundancy`
- `regression/reuse_h1`
- `disk/ft-audio/ar_donor_20261204/` (2,038 Arabic wavs + manifests)
- `data/mls23clean/` (84 wavs)

Every other referenced file already existed on B. Identical sha on both workers:
- Mixed23 `model.safetensors`
- `train_r1.py`, `upb_iface` data / torch_core
- `preservation.py`
- the kab1b plan and manifests
- the probe, `kab_probe.py`, the calibration summary
- STIT `ctc_tail`

## 6. Queue (worker B main lane, `persistent_dgx2.json`, RUNS pinned to `worker-runtime/dgx2/runs`)

Entries: `regression/u7_redundancy/queue_entries.json` on worker B.
- Appended with `jobs/qadd.py` (atomic). No existing entry was touched; the CUM3 / TAE entries stay as they were.
- Every entry uses pass_statuses ["COMPLETE"]. Dependencies use allow ["PASS"].
- Worker A has no U7 queue entries.

| id | depends | what | ETA (UTC, estimate) |
|---|---|---|---|
| U7-S-train-a | — | 1500 steps | **PASS** (12:01–12:20; 1500 steps in about 15 min) |
| U7-S-train-b / -c / -d | — | 1500 steps each | b RUNNING since 12:20 → about 13:15 for all three |
| U7-S-eval | S-train a b c | sentinel readout → `out/U7S.{txt,json}`; COMPLETE only on GO | about 14:15 |
| U7-F-train-a…d | U7-S-eval + own sentinel | resume 1500 → 4000 | about 16:05 |
| U7-F-eval-inlang | F-train a b c | in-language + preservation gates → `out/U7F_gates.json` | about 17:20 |
| U7-F-eval-panel | F-eval-inlang | primary readout → `out/U7F.{txt,json}` | about 21:00 |

GPU budget (estimate from the measured 0.58 s per step and about 1.2 s per generation):

| block | GPU-h |
|---|---|
| sentinel training | 1.2 |
| sentinel eval | 0.6 |
| full training | 1.7 |
| in-language + preservation eval | 0.9 |
| panel | 2.0 |
| **total** | **≈ 6.4 (cap 8)** |

Seed 2 with the rotated core is not queued. It is pre-registered (PREREG §5).

Reading order once the chain is done:
1. `out/U7S.txt`, and the GO decision in it.
2. `out/U7F_gates.json`.
3. `out/U7F.txt`: the readings, then the panel contrasts host|b-a, host|b-c, host|c-a, host|b-d.

If the sentinel says NO_GO, the F-* entries stay PENDING by design. The owner then decides whether to supersede them.

## 7. NOT VERIFIED / caveats
- European host cells are calibrated for false alarm only. There is no positive-class validation of q in host
  sentences and no listening.
- The 74 xtrain units are Mixed23-seen texts. The held-out-only sensitivity analysis is pre-registered.
- There is only one core draw and one seed.
- Plain h and k exposure is not matched: Arabic is rich in both.
- Arabic rows are vowelled-only (genre-skewed) and come mostly from CV-train speakers.
- The transcript-rate WARNING rows were not listened to.
- Run times are estimates: worker B lane 2 (EOS repair) shares the GPU.
