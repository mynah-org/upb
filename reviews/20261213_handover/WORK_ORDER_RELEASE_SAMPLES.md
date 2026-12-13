# Work order: remake the release samples and the listening pack of G1 `v0.2.0-preview.1` (owner's request, 13 December, night)

Why: the 22 samples of the first pack speak HALF sentences (they reused the target halves of corpus rows; `STATE.md`,
"Found by the owner while listening"), and the page that presents them was improvised. The owner listened: sound,
language and phones are judged very good; the one consistent defect is weak pauses at commas and full stops (cause:
no training transcription carries punctuation).

Do (inference only; NO training; G1 and the staged release directory are IMMUTABLE — read them, never write into them):
1. On worker 1 (`ssh dgx`), from the staged release
   `~/upb-runtime/releases/v0.2.0-preview.1-staging.20261213T092442Z/` and its own CLI (`inference/upb_tts.py`, the
   matched environment recorded in `releases/v0.2.0-preview.1/DECISION.md` section 6), generate for each of the seven
   languages THREE COMPLETE sentences: take them from the held-out development rows of the anchor's pool, using the
   FULL transcription (`split.ipa_full`), never a training row; add the orthographic text where the corpus has it
   and say NOT AVAILABLE where it does not; prefer sentences of 6-14 s when spoken.
2. Voices: every CONSENTED voice available (the two CC0 donated voices of the release, plus any other voice that the
   release rules allow: `docs/RELEASE_PROCESS.md`; never a corpus speaker for anything meant to be published). Each
   sentence with each voice, default settings of the release (original stop configuration), one fixed seed, recorded.
3. A second, clearly labelled variant for the sentences that have orthographic punctuation: the text cut at commas
   and full stops (only where the words of the text and of the transcription can be matched one to one), the pieces
   synthesised separately and joined with 0.25 s (comma) or 0.5 s (full stop) of silence — an inference-only
   workaround, shown BESIDE the default so the owner can compare; never a replacement.
4. For reference only (private, not for publication): the real recording of each sentence where it exists.
5. Nothing trimmed, normalised or re-encoded lossily (FLAC from the original samples; verify sample identity).
6. A listening pack directory with: the audio, `INDEX.json`, and `index.html` IN ENGLISH, UTF-8, with a font stack
   that renders IPA (system fonts: "Lucida Grande", "Helvetica Neue", "Arial Unicode MS", "Noto Sans", sans-serif),
   showing per sentence the EXACT IPA given to the model, the full text, language, voice, seconds, stop type, and
   players side by side (real | default | punctuation-split); a "what to listen for" box and the known limits; a
   banner that says which folders are private. Check the page by opening it and listening to at least one file per
   language before delivering.
7. Deliver the zipped pack to the owner's `~/Downloads` on the development machine (the owner asked for it there)
   with a name that carries the date; report file count, sizes and hashes.
8. Do NOT upload anything; do NOT change the 39 staged files. If the new samples are to replace the release's
   samples, prepare that as a NEW staging directory with its own hashes and leave the choice to the owner.

Limits: prefer the CPU (`CUDA_VISIBLE_DEVICES=""`, `nice -n 15 ionice -c3`, at most 8 threads, 40 GB free before
loading); a GPU may be used ONLY if the queue of that worker is empty at that moment, through the queue with a
budget estimate, never beside a running job. Kill only processes you started; delete nothing outside your own
output directory. Report: DONE / PARTLY per step, what you could not verify, and the path of the pack.
