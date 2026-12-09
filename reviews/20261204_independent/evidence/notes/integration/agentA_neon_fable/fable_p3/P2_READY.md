# P2 — Atomic versus factorised segment representation: READY for integration

Status: same code base as P1 (one trainer, one generator, one scorer). Pure-Python tests pass; torch code
not yet executed. Run P1's CPU tests and dry run first; they cover this package too.

## The claim being tested, and the one that is not

**Tested: compositional *addressing* of existing acoustic knowledge.** The backbone already produces every
sound of the trained languages. Here the segment table is new for all arms and shares no row with the
pretrained pieces, and one or more segments are held out: no training utterance contains them. At test time
the atomic arm has an untrained row for the held-out segment. The factorised arm composes its embedding
from feature vectors learned on *other* segments. If the model then says the held-out sound, a feature code
plus adapted lower layers can reach a capability through a combination never trained in that interface.

**Not tested: acoustic generalisation to a sound the model never heard.** That needs the sound to be absent
from the audio of a model that has not learned it (a base that never saw it, or a new language). A positive
result here must not be reported as "the model produces unseen sounds". It is the cheaper prerequisite:
without compositional addressing, acoustic composition cannot be reached through this interface at all.

**Also separate: learning the representation.** All three arms must first learn to speak through the new
table (seen-segment PER). An arm that fails there says nothing about composition.

## Arms (matched: same data, steps, seed, trainable layers, language information, holdout)

| arm | `--embedding` | held-out segment at test |
|---|---|---|
| atomic | `atomic_fresh` | untrained row: the floor |
| factorised | `factorized` | composed from trained feature vectors |
| shuffled | `factorized_shuffled` | same sharing structure, features assigned to the wrong segments |

`factorized` rows are purely feature-composed (no per-segment residual), so the model cannot fall back on
identity. `hybrid` (pretrained row + zero-initialised feature term) exists for later use; it is not a
compositional test because the atomic row carries everything.

Language information is identical across arms: either none, or a language token prepended for every arm
(`--lang-tokens` at preflight, `--lang-token` at train and generation). Run the language token as a separate
ablation, not mixed into the main comparison. The wrong-language control is a generation flag.

## Commands

```bash
# 1. Contract with a segment table that shares nothing with pretrained pieces
python3 $FX/bin/preflight_interface.py --tokenizer $M/tokenizer.json --n-bins 4006 \
    --manifest $D/train.jsonl --manifest $D/dev.jsonl --manifest $D/test.jsonl \
    --no-reuse-native --out $RUN/contract_p2            # add --lang-tokens for the language ablation

# 2. Choose the holdout on CPU
python3 $FX/bin/plan_holdout.py --contract $RUN/contract_p2/interface_contract.json \
    --train-manifest $D/train.jsonl --eval-manifest $D/dev.jsonl --eval-manifest $D/test.jsonl
python3 $FX/bin/plan_holdout.py ... --select ɡ --out $RUN/holdout.json      # exit 0 = PASS

# 3. Three arms. Fresh keys need the readers: lower layers trainable, higher table learning rate.
for E in atomic_fresh factorized factorized_shuffled; do
  python3 $FX/bin/train_interface.py --model-dir $M --pocket-root $P \
      --contract $RUN/contract_p2/interface_contract.json --holdout $RUN/holdout.json \
      --train-manifest $D/train.jsonl --dev-manifest $D/dev.jsonl --out $RUN/P2_$E --arm P2_$E \
      --embedding $E --p-compact 1.0 --train-layers 0,1,2,3 --lr-embed 1e-3 --lr-layers 2e-5 --steps 3000
done

# 4. Free-running on test rows, then recognition with the held-out phone reported separately
python3 $FX/bin/generate_free_running.py ... --contract $RUN/contract_p2/interface_contract.json \
    --init-checkpoint $RUN/P2_factorized/step_000000.safetensors \
    --checkpoint $RUN/P2_factorized/step_003000.safetensors --out $RUN/fr_P2_factorized
python3 $FX/bin/score_recognition.py --results $RUN/fr_P2_factorized/results.json --ctc-model-dir <...> \
    --focus ɡ --out $RUN/fr_P2_factorized/per.json

# Wrong-language control (language-token ablation only)
python3 $FX/bin/generate_free_running.py ... --lang-token --wrong-language es=it --wrong-language it=es
```

Extend a promising arm without restarting: `--resume $RUN/P2_factorized --steps 6000`.

## Choosing the holdout

`plan_holdout.py` accepts a segment only if every feature it has is carried by at least two other training
segments, no other segment has the same feature vector, and the split keeps enough rows. Good first
candidates, to be confirmed by the tool on the actual manifest:

- `ɡ` (voiced + velar + stop; `b d` give voicing, `k` gives velar stop)
- a long vowel or a geminate consonant when length is bound to the segment (the default)
- `ɲ` or `ʎ` only if the tool reports enough support for the palatal place

Hold out one segment in the first run. Two seeds per arm before any claim.

## Reading the result

From `progress.jsonl`: `seen/compact` and `heldout/compact` distillation per arm.
From `per.json`: `other_recall` (seen phones) and `focus_recall` (the held-out phone), per condition.

| outcome | reading |
|---|---|
| any arm with poor `other_recall` | that arm did not learn the representation; no composition claim either way. Train longer or unfreeze more layers before comparing |
| factorised `focus_recall` near its `other_recall`, atomic and shuffled far below | compositional addressing demonstrated for this segment. Next: second segment of a different feature class, second seed, then the acoustic holdout |
| factorised ≈ shuffled, both above atomic | the gain comes from parameter sharing, not from phonetics. Not a compositional result |
| factorised ≈ atomic ≈ low | features do not address the capability at this dose. Check `heldout/compact` distillation: if it also stays high the result is consistent; do not conclude on the architecture from one small run |
| atomic `focus_recall` high | invalid: the held-out sound leaks (the recogniser guesses it from context, or the holdout is not clean). Check `plan_holdout` output and the real-speech floor |
| real-speech `focus_recall` low in `per.json` references | evaluator cannot hear this phone: choose another segment |

A failed small pilot does not falsify the hypothesis. The table above says what each failure does show.

## Estimated cost (not measured)

Three arms × 3,000 steps with four trainable layers: about 30–60 minutes each. Generation and scoring as P1.

## Known limitations

- Holdout is by segment. With length or aspiration as *sequential* tokens the relevant unit is a pair of
  tokens; that split is not implemented.
- Prompts are real utterances of the same speaker and may contain the held-out sound acoustically. They
  never contain it in the text. This is the usual cloning condition, but it is exposure.
- Feature vectors come from `upb_iface/ipa.py`. It distinguishes tap from trill, seven vowel heights, ASCII
  and IPA g, affricates by tie bar or joiner, and tone contours; it does not model secondary articulation
  timing or language-specific realisation.
- The recogniser is one model with an espeak phone inventory. Confirm a positive on a short blind listening set.
