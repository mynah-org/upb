# Tamil near-empty outputs after adaptation: EOS calibration or acoustic? (worker B, 2026-12-04)

Unattended agent session on worker B (`ssh dgx2`), host time 03:41 → 05:25 UTC. Evidence = recogniser + Tamil probes +
frame counts / EOS logits / energy only; **no listening**. Tamil recogniser and probes are uncalibrated for this use →
every content statement is EXPLORATORY. Files: `~/fable-upb-staging/regression/ta_eos/` on worker B (all new).
**GPU seconds used: 0** (the decisive test ran on CPU, see §2). Nothing queued.

## 1. Characterisation (CPU, existing files: `characterise.py` → `characterise.txt`, `failing_rows.json`)

Empty = no recognised phone (adapt_gate definition). All empties are 1–3-frame outputs; base (Mixed23) never produces one.

| eval | model | empty pairs (of 620; all Tamil) | roles |
|---|---|---|---|
| B9 / B11 | base | 0 | — |
| B9 | lora500 | 18 | twin 11, replay 5, seen 2 |
| B9 = B11 | lora1500 | 5 (same files, regenerated identically in B11) | twin 2, replay 3 |
| B11 | lora2500 | 4 | replay 4 |
| B11 | lora4000 | 6 | twin 3, replay 3 |
| B9 | replay1500 (no Tamil data) | 66 | incl. long novel-word items |

- Candidate failures (lora1500/2500/4000) sit on **4 items, 2 speakers** (taf06796, tag05632): `taf_06796_00019711287`
  and `tag_05632_01741948007` (both the single word *pˈinnʌr*, 6 ref phones), `taf_06796_02020380744` (*ˈaɹaɪ mˈaɪlil*,
  10), `taf_06796_00078730005` (*ɹˈʌjilil sˈelɡʌ*, 12). Same items recur across checkpoints and usually in both seeds.
- **Length is the axis**: lora4000 Tamil rows ≤ 16 ref phones: 6 / 46 empty (13 %); > 16 phones: 0 / 366. All short
  Tamil eval items belong to those two speakers, so speaker and length are confounded (cannot be separated here).
- Prompts: independent same-speaker clips 2.9–5.6 s; nothing unusual. For the two *pˈinnʌr* items the prompt text is
  "*X nˈoːkki*" (see §2: base echoes it).
- The adapters shorten stopping everywhere: base trails silence (full gate: long trail .46 → lora4000 −.40), adapted
  frames ≈ ⅓–½ of base on short items. The 500-step cap rate (+.057) is a separate, transient late-stop effect.
- **Head**: `train_r1.py` freezes every parameter except LoRA factors (`self_attn.in_proj/out_proj, linear1, linear2`)
  and the text table; `out_eos` is not trainable and **not in any saved delta** (97 tensors, no `out_eos`). The adapted
  model uses Mixed23's head unchanged; `--w-eos 0.1` only moves the backbone states the head reads. So "original vs
  adapted head" is the same head (that arm was not run); "keep Mixed23's head" is not a repair option.

## 2. Decisive test (pre-registered; `eos_early_gen.py`, rule in docstring, sha256 7b52973a… in `RULE_sha256.txt`)

Same serving decoder, item / prompt / seed construction as `generate_acquisition.py` (imported); `out_eos` wrapped by a tap
that logs the logit per step and forces "no stop" for the first N steps (noise draws do not depend on EOS).
**Run on CPU** (`cpu.sh`, 6 threads; `run_cpu_short.sh`, 03:49–05:16 UTC) because the worker-B GPU queue was blocked
(AG11 / AGTA / K2 chain, hours). Amendment written before the full run: B11-parity reported, not required (CPU numerics).
The full 71-item set was too slow on CPU and was aborted (`cpu_run_aborted_full/`); the run used the failing + short
Tamil subset (23 items × 2 seeds; long-item and replay controls NOT run). A cosmetic crash in a descriptive line of
`analyse.py` (empty groups) was fixed after the run (`analyse_v1.py` kept); the rule code was not changed.

Rule (verbatim in docstring): F = candidate (lora1500/lora4000) triples empty in the original eval AND reproduced empty at
N0; RECOVERED at N10 = non-empty, ≥ 6 frames, PER ≤ T (T = 90th pct PER of the same models' short Tamil controls, clamp
[.35, .80]); GARBAGE = empty or PER > .80. EOS_CALIBRATION ≥ 70 % recovered; ACOUSTIC ≤ 30 % recovered and ≥ 50 %
garbage; else INCONCLUSIVE. Harness: N10 = N0 frames on controls (> 10 frames) ≥ 95 %.

Results (`verdict.txt / verdict.json`, gen dir `cpu_short/`):
- Harness VALID: N10 = N0 on 109 / 109 control pairs. CPU vs GPU parity 27 % (expected divergence), yet 8 of 11
  original candidate empties reproduce at N0. T = .60 (n 75, median .375).
- **PRIMARY: 5 / 8 recovered, 3 / 8 garbage → VERDICT INCONCLUSIVE.**
- EOS logit: base stays ≤ −6.6 in steps 0–3 on every short item; adapted failing items show a **one- or two-step spike
  at step 1–2** (up to +13) then fall back to ≈ −9. N5 = N10 = N20 give identical outputs: the spike is transient, the
  head does not fire again until a normal end (20–73 frames).
- By item (post-hoc reading, not the rule):
  - 2-word twin items (`02020380744`, `00078730005`): **5 / 5 recovered** (PER .1–.5, base .2–.5) → behaves as an early,
    transient EOS false positive on otherwise normal speech.
  - single word *pˈinnʌr* (`00019711287`, `01741948007`): **the base itself does not say it** — base hypotheses are
    "merkunoːki" / "terkinoki", i.e. the **prompt text** ("X nˈoːkki"); base PER 1.17–1.5. With suppression: lora4000 s12
    "binner" (correct), lora4000 s11 5.8 s of silence (0 s active), lora1500 s11/s12 "terki" (prompt-echo fragment).
    This is the short-text / prompt-echo regime of the playbook (§1 row "prompt continued or echoed"), not a head
    threshold problem; the recogniser cannot score these items for base either.
  - Secondary: lora500 15 / 18 recovered (PER ≤ T); replay1500 only 10 / 36 (median PER .89) → the replay-only damage is
    mostly not repairable by stopping.
- Probes (EXPLORATORY, 2–4 tokens per symbol added by suppression): nothing interpretable (n too small).

## 3. Interpretation and what was (not) done

Under the frozen rule the answer is **INCONCLUSIVE**. The data split into two mechanisms: (a) a transient EOS spike at
frame 1–2 on short 2-word Tamil items — suppressing it yields normal speech (calibration-type; ~half of lora4000's 6
gate empties); (b) single-word items where Mixed23 already echoes the prompt instead of the word and the adapters turn
that into an immediate stop — EOS suppression does not restore the word (1 / 4). A head refit could plausibly fix (a);
it will not fix (b), and (b) alone (3 of lora4000's 6 empty pairs = .005) may keep the empty dimension above its
upper bound even after a perfect refit.

Step 3 (repair) was conditional on EOS_CALIBRATION → **prepared, NOT queued**. Prepared and smoke-tested on CPU
(dump 2 items, fit, delta assembly, one generation through `generate_acquisition.py` with the combined delta):
`regression/ta_eos/refit/{eos_dump_ta.py (copy of worker A eos_dump.py: B11 lora4000 merged, cfg 2, playbook items minus
ta3-plan rows + 100 Tamil TRAIN rows), eos_fit_copy.py (worker A eos_fit.py unchanged), make_delta.py (lora4000 delta +
head delta → run_dir/train/delta_004000.safetensors, meta never_a_training_parent), tae_dump.sh, tae_fit.sh}` and the
exact queue entries `refit/entries_tae.json`: TAE-dump (~17 GPU-min) → TAE-fit (CPU) → TAE-eval (ta2_eval.sh, base +
lora4000eh, ~20 GPU-min) → TAE-gate (preserve_gate.sh) → TAE-fullgate (adapt_gate.sh, frozen rule unchanged). Est. ≈ 40
GPU-min. To launch: `python3 /tmp/qadd.py <queue> < ~/fable-upb-staging/regression/ta_eos/refit/entries_tae.json`.
GPU version of the decisive test (all 71 items incl. long / replay controls): `regression/ta_eos/run_job.sh` (not queued).

Proposed procedure from now on (not adopted): after every backbone adaptation, run the EOS check on short items of the
target language (EOS logit in the first 3 steps; empty rate by length bucket) and refit / verify the head on the adapted
model's own trajectories before the gate; a refitted head is never a training parent; the short-item eval set must not
use prompts whose content the base already echoes (or must report echo separately) — otherwise "empty" mixes two causes.

## 4. NOT VERIFIED
- GPU-numerics reproduction of the test (CPU only; 3 of 11 original empties did not reproduce on CPU).
- Long-item and non-Tamil replay controls under suppression (not run).
- Whether the prompt-echo reading of the *pˈinnʌr* items is right (recogniser only; no listening).
- Any effect of a head refit (repair not run); AGTA-select outcome after AG11 INCONCLUSIVE (not read).
- Speaker vs length confound of the failures.
