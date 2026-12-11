# q in the parents' pretraining corpus: what the 13 rows are (audit of 2026-12-11, CPU, text only)

Corpus: the matched parents' pool (`r9pool7s/train.jsonl`, 11,412 rows, 22.3 hours: cs 1,991 rows, en 1,816,
hi 1,518, it 2,000, sw 2,000, xh 348, yo 1,739). Parents see 64,000 row exposures (about 5.6 passes).

| language | rows | words holding the symbol q | what it is |
|---|---|---|---|
| Yoruba | 9 | `iɾäq` (4 rows), `queeŋ`, `eäɾthquäke`, `oiäk͡poque`, `käläälleq`, `qt͡ʃ` | the LETTER q of foreign names and words, passed through by the grapheme-to-phoneme fallback (Iraq, queen, earthquake …). Not a Yoruba phoneme; expected realisation [k] / [kw] |
| Hindi | 4 | `njˈuːqlɪjˌəɾ` (2 rows), `nˈʌqʃõ`, `qəɾˈiːb` | the nukta letter क़ of Perso-Arabic loans (and of "nuclear"); usually realised [k] in Hindi, [q] by some speakers |

- 13 tokens in 13 rows of 11,412 (0.11 % of rows), about 73 row exposures of 64,000. No uvular stop is a phoneme of
  any of the seven languages. Other uvulars in the corpus: χ 18 tokens (Hindi), ʁ 1 (Italian). The Xhosa clicks
  written with the letter q are transcribed ǃ (110 tokens), not q.
- So the parents saw the SYMBOL q a handful of times, most probably paired with a velar realisation. That is a
  mislabelled-symbol exposure, not an exposure to the uvular stop — but it is exposure of the symbol's feature
  vector, and the acoustic realisation in the 4 Hindi rows is NOT verified (to do: listen, and score those
  recordings with the q|k probe, noting that the probe is calibrated on Kabyle only).

## Two experiments, two names (never to be reported as one)
1. **Rare-symbol acquisition with the acquisition holdout (XQH as prepared)**: the hybrid parent as it is; q removed
   from the Kabyle donor rows and from the margin. Exposure condition to state with every number: "q absent from
   acquisition; 13 parent rows carry the symbol, realisation unverified, presumably velar". If the parent's
   symbol-level exposure taught "q sounds like k", it works AGAINST a held-out uvular: a positive result is
   conservative for that reason, a negative one is ambiguous.
2. **Genuinely held-out q**: parents trained on the pool WITHOUT the 13 rows (hybrid and flat, the matched recipe at
   the full exposure; the existing `--holdout-segments` path halves the exposure and must not be used for a matched
   parent), then seen and q-held-out arms. Cost about 2.2 GPU-h per parent and 1.75 per arm pair with q panels.
   Not generated yet: it needs a filtered manifest with its audit and a wrapper option that keeps the exposure.
The q panel (407 rows, 444 tokens, 235 speakers; 5 prompts hold q) is built: `prep/kab_qx2.jsonl.info.json`.
Reading rule for both, as written before (`TONIGHT_PLAN.md` 4d): first the parent and the seen arm on the q panel;
if the seen arm does not separate q from k there, INCONCLUSIVE; a held-out arm near a parent that already marks q is
not a floor.
