READ-ONLY REVIEW of a model release DECISION. Do not run tools; answer from the text below. You are an independent
scientific and release reviewer. A multilingual IPA-driven TTS model ("G1") is proposed for publication as an
EXPERIMENTAL PREVIEW (`v0.2.0-preview.1`) next to an earlier public release (`v0.1.0`, G0). The owner's rules:
publish a valid preview without waiting for newer research; never claim French or Kabyle (not in this checkpoint);
G1 is a candidate, not an automatic winner; evidence classes must not be confused (artefact integrity, generation
provenance, evaluation completeness, scientific validity).

Answer, most severe first, each with a class (BLOCKER FOR A PREVIEW / MUST FIX IN THE TEXT / SHOULD FIX / NOTE):
1. Is the DECISION (section 1-4 of DECISION.md) supported by the evidence it cites? Name every claim that is
   stronger than its evidence, and every requirement of the evidence table whose state label is too generous.
2. "Supported: cs, en, it, sw" rests on one recogniser, 12 sentences x 2 seeds per language, phone error at the
   real-speech floor. Is "supported" defensible for an experimental preview? What wording would you require?
3. The stopping weakness (STOP_FRAMES.md): is the reading sound? Is shipping with the default threshold and an
   optional end trim the right call, or should the preview be held / the threshold changed? Is any statement about
   it in the card misleading to a user?
4. Raw-vs-EMA selection: is the comparison sufficient to prefer EMA for this file?
5. Licences (DATA_LICENCES.md): is anything missing for redistribution of weights trained on these corpora and of
   the samples? Is the open row-level check for the other FLEURS languages a blocker?
6. The card: any sentence a reader would take as a capability that was not measured on this exact file.
7. The release process (RELEASE_PROCESS.md): is any gate missing that a preview must have, or present that it
   should not need? Keep it proportionate: no new infrastructure.
End with a verdict: PUBLISH AS PREVIEW / PUBLISH AFTER TEXT FIXES (list them) / HOLD (why), and what you could
not assess from the text.



(the files named in docs/RELEASE_PROCESS.md step 8 followed, as they were at commit 0789561)
