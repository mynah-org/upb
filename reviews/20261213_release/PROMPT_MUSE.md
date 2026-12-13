READ-ONLY REVIEW. You are reviewing the PACKAGING, the LOADER and the REPRODUCIBILITY of a model release candidate
(`v0.2.0-preview.1`, a multilingual IPA-driven text-to-speech model). Do not modify anything. You cannot see the
weights or audio; review what the files establish and what they do not.

Read, in this workspace:
- `releases/v0.2.0-preview.1/` (MODEL_CARD.md = the hub README, RELEASE.json, DATA_LICENCES.md, model.yaml,
  requirements.txt, DECISION.md if present)
- `inference/upb_tts.py` (the standalone loader shipped with the release) and `upbn/encoder.py`,
  `upbn/schema_v3.py`, `upbn/phonetics_v2.py`, `upbn/__init__.py` (the only package files shipped)
- `tools/release/stage_release.sh` (assembles the upload directory and self-tests it),
  `tools/release/export_inference.py`
- `docs/RELEASE_PROCESS.md`, `docs/RELEASE_POLICY.md`, `docs/RELEASE_REGISTRY.md`

Answer, most severe first, each finding with file:line and a class (CONFIRMED DEFECT / GAP / NOTE):
1. LOADER. Can `inference/upb_tts.py` run with ONLY the shipped files + the packages of requirements.txt + the
   foundation directory? Any import of a module that is not shipped; any path assumption; any behaviour that
   differs between the card's command line and the Python example; any input that silently produces wrong audio
   (unknown language, unknown IPA symbol, empty text, a voice file shorter than the prompt length, sample-rate
   mismatch). Is the stop logic (threshold, countdown, cap) what the card says?
2. STAGING SELF-TEST. Does `stage_release.sh` test what it claims? Could it pass while the staged directory is not
   self-contained (for example by importing the research tree), while a manifest hash is wrong, or while a sample
   is not reproducible? What is uploaded that should not be, or missing that the card promises?
3. CARD AGAINST MANIFEST. Every number and claim of MODEL_CARD.md that is not backed by RELEASE.json or that
   contradicts it; any claim of a language or capability beyond "certified: cs, en, it, sw; trained, not certified:
   hi, xh, yo"; any mention that could be read as French or Kabyle support.
4. REPRODUCIBILITY. From the files alone, could a third party verify which checkpoint this is and regenerate a
   sample bit-for-bit? What is pinned and what is not (package versions, foundation revision, seeds, device)?
5. PROCESS. Is `docs/RELEASE_PROCESS.md` executable by another engineer without the author? Name each step that
   depends on unstated knowledge.
Finish with: MUST FIX BEFORE UPLOAD (at most 6 items), SHOULD FIX, and what you could NOT assess.
