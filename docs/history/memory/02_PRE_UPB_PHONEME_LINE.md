# The phoneme line before UPB (EU14, AFR7, Mixed21, Mixed23)

The full record is `docs/phoneme-tts-training.md` on branch `phon-v2` (commit `50dbbc6`) of the runtime
repository; it belongs to that repository and is not copied here. This file is the digest a UPB agent needs to
read old names, old results and old data correctly. Everything is RECORDED from that document and from the
28 November handoff unless marked. Section numbers (§) refer to the training record.

## 1. What the line was

- **Goal**: one compact Pocket TTS that reads IPA and speaks 21 languages (14 European and Asian, 7 African),
  matching the two single-group models on every language, keeping voice cloning.
- **Foundation**: the public English 24-layer Pocket TTS, hub revision `db04f0e` — the same foundation current UPB
  starts from. About 316 M trainable parameters with the text table.
- **Trainer**: the foundation publisher's training code as vendored, unmodified, in a public African-languages TTS
  project (MIT), commit `b4508ae`. Objective: flow loss + EOS loss; EMA 0.999; batch 32; seed 42; two loader
  processes; maximum 30 s; voice prompt 5 s; precomputed latents.
- **Text input**: IPA tokenised by a SentencePiece unigram model of 4000 pieces with byte fallback; later 4006
  (section 3). One shared table for all languages; **no language input of any kind**.
- **Exports are RAW weights**, not EMA. An earlier revision of the record said EMA; corrected on 27 November
  after comparing 271 tensors (§1.5).

## 2. Lineage and names

```
English foundation (text table reset)
 └─ s1 it → s2 +es → s3 +fr de                      s3@5000 = common ancestor
     ├─ s4 … s9 (+en nl pt pl, +cs ru tr et hi ko, stress marks at s8)   s9@15000 = EU14, published
     │    └─ EU-B (frontend 2, 1,000 steps) → B2 (Mixed21, 70 % African) → B2@10000
     │                                           └─ R2 (+3,000 steps at 5e-5, deficit-aware sampling) = R2@13000
     │                                                ├─ R2h = R2@13000 + refitted stop head (D1) = "Mixed21 V2" candidate
     │                                                ├─ R3 (+2,000) — not better
     │                                                └─ pilot arms to 14250: A, A′ (Mixed21), N (+xh, sn) = "Mixed23"
     └─ a1 sw → a2 +am → a3 +zu yo ha → a4 → a5 +lg rw → a6          a6@11000 = AFR7, published
English foundation (text table reset)
 └─ V3m (Mixed21 from the foundation) — valid, paused
 └─ "V3" / v3a of 24 November — INVALID as a mixed run (European data only)
```

Reading rules:
- **R2@13000 raw** (sha256 `a88ec6d0…`) is the training parent of everything after it. **R2h is never a training
  parent**: its stop head was refitted on free-running states; the resume check refuses it.
- **"Mixed23" = arm N at step 14250**: R2's training lines verbatim plus Xhosa and Shona at 15 % of samples each.
  Its inference weights were later published; it is the frozen backbone of UPB generation 0.
- Checkpoints called V3 / v3a 2k…15k, `v3P_lr5e5`@16k and `v3B_b70`@1k were **reclassified**: the first two are
  European-only from the foundation, the third is European model + 1,000 African-only steps (§4.1).
- Boundary hashes of every stage: §1.2. Code revisions of stages s2, s3, s5-s9: NOT RECOVERABLE (§1.3).

## 3. Phonetic representation in this line

- **Frontend 1** (published EU14, AFR7): IPA per aligned word from espeak-ng 1.51 for European languages, Swahili
  and Amharic; rule tables for Zulu, Yoruba, Hausa, Luganda, Kinyarwanda. Stress marks dropped until stage s8.
- **Frontend 2** (Mixed21 on): function words no longer stressed or lengthened; letter-name and language-flag
  artefacts removed; per-language corrections (German, Russian, Hausa, Luganda …); stress marks removed for
  Korean and Amharic. Each arm freezes its frontend as `FRONTEND.json` (every file with its sha256).
- **Change that matters for prosody** (§2.5, "effect unverified"): with frontend 2 the **African IPA no longer
  carries punctuation** — it had given one or two pause or sentence cues per row — and Swahili gained stress
  marks. Whether the European IPA of frontend 1 ever carried punctuation was not checked for this file. The G1
  pool has no punctuation in any IPA row (VERIFIED on 13 December): current UPB inherited punctuation-free IPA.
- **Tokenizer 4000 → 4006**: six pieces added for characters that were only reachable by byte fallback
  (ˈ ˌ ø ɵ, the raising diacritic, ɳ); total tokens −12.5 %; byte-fallback share 22-36 % → 0. Pieces are
  multi-phone (`ro`, `na` …): about 7 % of tokens are order-ambiguous, which is why "one vector per piece"
  could never control a single phone.
- **Known label defects of that frontend** (§7, "Rules for every new stage"): Hausa `sh` / `ts` passed through
  as spelling; Zulu `x` written with the wrong click letter; Yoruba onset n; Estonian õ sharing a symbol with
  Dutch and Russian; Korean tense stops lost by a cleaner; Amharic ejectives; decomposed nasal vowels. They are
  why the African languages were relabelled on 4 December (file 03) and why UPB's schema works on features.

## 4. What was measured (and with what)

- Intelligibility: word and character error rate by a CTC recogniser on FLEURS test sentences, native and clone
  voice, with the recogniser's error on the REAL recordings as the floor (§1.6, §6). Best unified checkpoint
  R2@13000: European native macro WER .144 (EU14 model .145), African WER .371 / CER .104 (AFR7 model .395 / .116).
- EMA weights were better on every macro and had more stopping failures; never promoted (§3.12).
- Phonemic contrasts: a contrast bench, a gold word set, owner listening. Gemination and vowel length add
  only 0.02-0.06 s and are unstable between checkpoints; Yoruba tone direction is followed (§2.6).
- **Stopping**: every Mixed21 candidate often ran to the 30 s cap. Not punctuation, not the head in teacher
  forcing, not guidance: the trained end-of-speech targets of Common Voice and long FLEURS rows kept up to 2 s of
  trailing silence. A data-only target correction and a lower EOS loss weight did NOT help against matched
  controls; refitting only the stop head on free-running states did (caps 15-20 % → 0, 2 truncations in 1,008)
  (§3.14-3.17). A separate trainer defect (EOS target at the batch maximum, "E4") was fixed by an outside hook.
  This history is the origin of `docs/EOS_PLAYBOOK.md` and of the rule that a refitted head belongs to one
  checkpoint, one weight set and one guidance value.
- **Sampling results worth keeping**: transfer Europe → Africa needs at least four times fewer steps than from
  the foundation (control arm a1base); a weight below 1 in the manifest subsamples lines and silently DROPS
  unique utterances (the `data_a70` manifest lost 32 % of the unique European utterances — use it as a source
  of rows, never as a recipe); share-only changes for Kinyarwanda were refuted at +2,000 steps;
  duration-normalised phoneme-aware sampling gave no intelligibility change and a clear gain only for Czech ř.

## 5. Why the line ended and UPB began

RECORDED in the 28 November capability audit and handoff (runtime `.work/`):

- **The language never reaches the network.** The prefix is voice prompt + IPA pieces; language is implicit in
  the symbols and in the accent of the prompt. Where two languages use one symbol for different sounds the
  model cannot separate them: the Spanish trill shares its pieces with the Italian single r (7,984 against
  118,777 uses), so "perro" is spoken with a tap.
- **Error rates cannot see it**: recognisers forgive phonetic substitutions. The public project this line
  borrowed its trainer from is evaluated on character error rate only, and its released models show the same
  failures.
- The owner's direction that day: treat the backbone as a shared store of acoustic capabilities; separate
  shared phone identity, explicit language identity, reusable capability vectors, language-specific residuals,
  and adaptation that leaves old languages bit-identical. That list is the first statement of UPB.
- Listening record of 28 November: 143 items rated; 109 correct, 16 could not be judged, 10 errors, 8 clear
  failures (Spanish trill, Czech ř, Swahili ng', Korean fortis, French onset artefact that follows the prompt,
  Hausa ejective, Luganda geminate, Zulu click letter).

## 6. Status of the line today

Legacy by the owner's decision of 12 December: not resumed. Published weights are recoverable from the hub and
were verified equal to the local files; the unpublished references (R2@13000, B2@10000) are unique
(`docs/MODEL_REGISTRY.md`, "Legacy generations"). The line remains the comparison baseline "R23 / Mixed23" in
`PLAN.md`: a performance reference, never a direction to return to (`PLAN.md` section 0).
