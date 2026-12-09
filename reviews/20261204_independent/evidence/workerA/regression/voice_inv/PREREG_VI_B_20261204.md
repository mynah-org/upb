# PREREG VI-B — training arms for voice-invariant use of an acquired phone — 2026-12-04

Written before any VI-B training or evaluation. Code: `train_vi.py` (copy of `fable-experiments/r1_acquisition/train_r1.py`
+ `--target-voice-drop`, `--cross-speaker-prompt`, `--dump-rows`; nothing else changed), `vib_train.sh`, `vib_gen.py`,
`vib_eval.sh`, `vib_summary.py`. Worker A.

## Arms (matched: plan `run/kab1b`, same rows, LoRA r16 α32 + table, 4000 steps, batch 8, target share .5, lr 1e-4 / 2e-4,
seed 20261201, base CFG dropout .2 text and voice, UPB_TRIM_SILENCE=0.10,0.15; row sampling RNG unchanged)
| id | change vs K1 | mechanism hypothesis |
|---|---|---|
| K1 | none — the existing adapter `checkpoints/kab1b_deltas/lora/delta_004000.safetensors` (no retraining) | baseline |
| VD | target rows: voice prompt dropped with extra p = .5 (total ≈ .6; replay rows unchanged .2) | the capability is keyed on the Kabyle prompt because marked phones were always trained with one; training them without a prompt must make them prompt-independent |
| XS | target rows prompted by a DIFFERENT Kabyle speaker (seeded, same row set; 6,193 of 6,193 reassigned in the dry run) | if the gate is speaker identity (the target speaker's own prompt), a mismatched prompt breaks that key; if the gate is "Kabyle-ness" of the prompt (accent / content / class) XS keeps it |
| RS | 1,500 steps; target rows get a 2nd independent same-speaker prompt (6,193 / 6,193 rows), each step uses A or B at random (separate RNG) | control for CC: prompt resampling alone |
| CC | as RS + w · relative MSE between the backbone states z with prompt A and with prompt B on the target rows (teacher-forced, no CFG dropout, same latents and text; CPU torch RNG restored so the rest of the stream equals RS), w = 1 | co-review V4 (simplified): make the produced states invariant to the prompt's CONTENT within a speaker, so the marked phones cannot key on prompt content/accent |
| FZ | LoRA only on the layers NOT chosen by the VI-A rule (`regression/night/VI_A_layers.json`; fallback frozen 0-5) | inventory idea 10: keep the voice-sensitive layers out of the adapter so the acquisition is written where the voice cannot gate it |

Training-contract implication of XS (stated before training): the backbone's contract is prompt = the start of the
recording or an independent recording of the SAME speaker. XS deliberately violates it on target rows
(`different_speaker`): the cloning objective on those rows becomes "Kabyle speaker B's audio given speaker A's prompt",
which teaches the model to partly ignore the prompt's timbre for Kabyle rows. Expected cost: lower in-language voice
similarity; possible leakage to other languages (the preserve gate covers PER and voice_cos). Replay rows keep the
contract. `stit training-contract` is run on the rows exactly as built for K1 and XS (`--dump-rows`) and its report kept
in `regression/voice_inv/contract/` (XS is expected to FAIL under the backbone policy by design; that FAIL is the arm).

Co-review integration (before any training): XS (cross-speaker prompts) is implemented and smoked but NOT queued; the
co-review's V4 (same-speaker counterfactual consistency) replaces it because it keeps the cloning contract. XS contract
audit (stit training-contract, `contract/`): K1 rows WARNING (heuristic transcript-rate rows only), XS rows FAIL
(different_speaker on every target row), as designed. CC deviates from V4 in that the consistency is on the whole
utterance's z rather than on the local marked-vs-plain difference (no aligned twin windows in this trainer); stated as a
limit. RS / CC run 1,500 steps (co-review pilot length) and are compared with each other (matched); their in-language
retention reference is RS for CC and K1 for RS.

## Evaluation (every label; table path = each adapter's own token table, no realignment)
- Host reuse: H1KV-x texts (every sub2x2 text of `reuse_h1kv/items_x.json`), host voice vs the pair's Kabyle voice,
  seed 11; scorer `reuse_h1/h1_score.py`; cells, usability, unit bootstrap as `h1kv_summary.py`; pairs complete in both
  conditions for every label. Floor = `base` (Mixed23 own table), regenerated; K1 regenerated with the same script.
- In-language: KR4 items (plan roles eval_seen_word / eval_novel_word / eval_twin, 100 each, same-speaker prompts,
  seed 11), `kab_probe_score.py`, hit rate per validated contrast (`kab_access_an.py` cell rule), n ≥ 20.
- Preserve: calibrated languages of `data/eval_clean/clean/test.jsonl`, arm table vs base table, `kab_preserve_an.py`
  unchanged (rule: pooled calibrated paired PER Δ upper ≤ +.03 PRESERVED; lower > 0 and mean > .03 DEGRADED; else
  INCONCLUSIVE).

## Decision rule per arm (fixed now)
SUCCESS iff all of:
1. host-voice d ≥ .5 × the arm's Kabyle-voice d (point estimates; Kabyle-voice d > 0);
2. host-voice d − floor host-voice d: lower 95 % > 0 (unit bootstrap);
3. in-language retention: Σ hits(arm) / Σ hits(K1) over the validated contrasts ≥ .8, and q|k and zˤ|z each ≥ .8 × K1;
4. preserve verdict not DEGRADED.
Otherwise: FAIL (cost) if 3 or 4 fail; PARTIAL if host d − REF host d has lower > 0, or VE(arm) − VE(REF) has upper < 0
(REF = K1 for VD / FZ / RS, RS for CC; floor-controlled DID logic: every comparison is a difference of differences of
the same pairs; hit and FA are reported separately);
NOT SUPPORTED otherwise; INCONCLUSIVE if an input is missing or < 15 complete pairs. Readings are per arm; arms are not
combined. Secondary (descriptive): VE per arm, voice_cos.

## Reading across arms and U2 (fixed now)
- VD succeeds, XS not → the gate is the prompt's presence/class; prompt-free training of marked rows is the mechanism.
- CC beats RS → prompt-content dependence is part of the gate and a consistency objective removes it (consistent with
  U2 = CONTENT / BOTH); CC = RS with VD succeeding → presence/class of the prompt, not its content.
- FZ succeeds → the voice gate is written in the identified layers; layer selection is the mechanism.
- None → the gate is not removed by these single changes; next: multi-donor (Arabic, other agent) combined with VD, or
  an explicit speaker-invariance loss (roadmap U8).

## Limits
One seed per arm; Kabyle probes validated on Kabyle speech only; host-language readings exploratory; table path only;
budget ≤ 5 GPU-h for VI-A + VI-B together; no listening (a listening pack is prepared separately).
