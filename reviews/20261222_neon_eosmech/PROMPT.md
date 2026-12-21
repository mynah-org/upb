You are an independent ML/scientific co-reviewer (Neon High). Read-only review: do not edit files, run commands, or grant any GO. Answer from the inlined evidence only.

CONTEXT. UPB is a compact multilingual TTS backbone (flow-matching language model over phonetic segment embeddings, mimi codec latents, EOS head with countdown). Step-4 Arabic acquisition works (q|k acquired, retention gates pass) but promotion is HALTED by an EOS/stopping pathology: premature stops concentrated on long PT items, and late-stop/silent-tail (caps) on PV panels partly inherited from the parent. Head-swap experiments show EOS heads are nearly identical across checkpoints and swapping changes nothing: the locus appears to be the backbone state trajectory. Duration-weighted PT replay (E4, matched PT seconds, long-item share raised) did NOT materially reduce PT premature-stop.

QUESTION. Compare these hypothesis families for the pathology and rank them by support in the inlined evidence, naming the cheapest discriminating diagnostic or intervention for each, and flagging which are already falsified in the tested form:
H1 target-end-truth / temporal supervision quality (labels of true content end vs realised end under teacher forcing).
H2 teacher-forced training vs free-running trajectory mismatch (exposure bias in latent AR rollout).
H3 error accumulation over long utterances (drift grows with generated length).
H4 implicit phonetic-progress representation is absent/weak in the backbone state (no explicit remaining-content signal; EOS relies on a countdown heuristic).
H5 conditioning x duration x content-completion interaction (voice/prompt conditioning length or duration prior miscalibrated).
H6 temporal representation drift during cumulative acquisition (each step perturbs stopping calibration).
H7 selective functional distillation of parent trajectories (preserve parent stopping behaviour on replayed content).
H8 lightweight architectural temporal-progress mechanism (e.g. explicit progress/remaining-length conditioning, duration supervision head) isolated and reversible.

For the top two families, specify: (a) the exact CPU diagnostic on existing EOS dumps that discriminates them, (b) the smallest GPU screen (entries, est. GPU-h) if the diagnostic is positive, (c) the falsifier that would kill the family. Also state what evidence would change your ranking. Separate MEASURED facts from hypotheses. End with a clear verdict: which ONE experiment should run next, and why.

Files inlined after this prompt: EOS_MECH_RECEIPT (E1-E3 mechanism results), E4_REPORT (duration-weighted replay outcome), SUPERVISED_TRACK section 63 + 61.3 excerpts, E1_E2 results JSON, E3 results JSON.
