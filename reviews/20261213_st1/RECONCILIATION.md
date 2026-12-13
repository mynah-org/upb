# Block ST1 (stop calibration at inference) — scientific review of the pre-registration, 13 December

`PROMPT.md`, `NEON.md`. **Disposition: the block is NOT run as written; version 2 is owed. Nothing of it was executed.**
| finding | class | what version 2 must contain |
|---|---|---|
| step A is circular: cutting "the last 0.4 s of speech" needs a speech end that does not come from the estimator under test | CONFIRMED | an independent end-of-speech reference for the 94 reference recordings (forced alignment or word-end times from a recogniser, or hand endpointing) |
| the noise-tail control is built and not gated; digital silence is trivial for a level detector | CONFIRMED | the noise tail inside the USABLE criterion |
| one criterion mixes two signals with an OR, while step B uses the endpoint and step C the premature-end flag | CONFIRMED | each signal validated separately for the step that uses it |
| 12 sentences per language split in two leave 6: "at most 10 % flagged" means zero of six; items of one sentence are not independent | CONFIRMED | exact integer criteria, sentences as units, pooled calibration across the evaluated languages with per-language reporting |
| edited real audio is a necessary floor, not a proxy for model truncation (babble, breath, soft final phones, fade-outs) | CONFIRMED | a direct audit on 20-30 existing generations (the five flagged, the thirteen predicted early at −4, ten random normal stops) by listening or alignment, before any early-stop count is used |
| step B: the 2 % cap is an integer cliff; the mean trailing time changes its population when capped items start to stop; non-evaluated languages unchecked; no tie-break; "ambiguous excluded" is a survivorship bias; the threshold grid was chosen after seeing these traces | CONFIRMED | integer counts stated; the gain measured on the items that stopped normally at −1; worst-case bounds counting ambiguous items as early; all usable languages reported; a tie-break; step B labelled EXPLORATORY |
| step C on the same seeds reproduces the same audio truncated at the frame step B already saw | CONFIRMED (the main flaw) | confirmation on NEW seeds (four to six), the original seeds only as a determinism check |
The offline numbers already published for the release (`STOP_FRAMES.md`) stay descriptive; the preview's default is unchanged.
