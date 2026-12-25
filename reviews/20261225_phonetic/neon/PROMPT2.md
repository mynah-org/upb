Read-only scientific review. Do not edit files, run commands, or launch jobs.
Confirm receipt by printing as your FIRST line: END OF INPUT CONFIRMED <n> files.
Classify material statements as MEASURED / HYPOTHESIS / UNVERIFIED. End with a verdict.

Context: overnight continuation after your HOLD on the Georgian ejective
preregistration (previous review in this project). New measured facts since:

MEASURER (recognizer-independent, built tonight):
- Tokens extracted from real Georgian (FLEURS ka_ge) with the pinned CTC
  recognizer used ONLY for span localization (collapsed ids, fixed
  phone-index Viterbi): EJ 2684, ASP 3398, VOI 7800; hull unaspirated
  [p t k] from it/es/cs anchor audio: 9496 tokens.
- Binary EJ-vs-ASP probe learns the aspiration shortcut (hull FA 0.86-0.93,
  cross-place AUC 0.065 inverted): CONFIRMED as you predicted.
- Per-place multiclass (EJ vs {ASP,VOI,HULL} same place, balanced training,
  threshold calibrated on a DEV split under FA_ASP<=.05/FA_HULL<=.10),
  sentence-disjoint tri-split, h16 SSL features: lab AUC .988 BA .955
  FA_ASP .021; cor AUC .924 BA .851 FA_ASP .077; vel AUC .997 BA .971
  FA_ASP .012. FA_HULL small-n (8-28 test tokens/place): .125-.182.
- Codec round-trip tier (probe trained on REAL, tested on Mimi
  encode->decode audio, same partition): lab RT AUC .889-.911 lo>=.83
  BA .82-.83 FA_ASP .107; vel RT AUC .979-.981 lo>=.96 BA .93-.96
  FA_ASP .014-.125; cor RT AUC .810-.818 lo .754 BA .66-.70 (FAILS your
  lo>=.80 / BA>=.75 codec gates). Speaker-disjointness still NOT asserted
  (FLEURS has no speaker_id; splits are sentence-disjoint only).

MECHANISM CONTEXT (other tracks, for your critique):
- Variant-(a) frozen heads: deranged-prefix free-running mismatch is a
  measured null (AUC ~0.50, faithful wrong-plan generation); natural
  premature stops show weak p_hat signal (AUC .72, terminal medians
  .841 vs .885). M3 word-granular emission AUC .681 < .80 gate.

Questions:
Q1. Does the lab+vel codec-tier pass (with coronal labelled exploratory) +
    downgraded claim ceiling (marking-level only, sentence-disjoint,
    PROVISIONAL speaker status, letter-route IPA labels not MIT-receipted)
    justify a small preregistered acquisition screen now, or do the
    remaining gaps (coronal codec fail, FA_HULL small-n, no SV speaker
    audit) still block? State the minimal additional CPU work you would
    require, if any, before queueing.
Q2. Screen design critique: parent D3a@3000; dose saves 100/250/500/1000 in
    one run + FS0-analog replay-only to 1000; donor = FLEURS ka train
    ejective rows letter-route IPA, qʼ EXCLUDED from donor entirely
    (removes H3 leak + AR-q coupling); H3 = held-out place transfer among
    trained places? (with lab+vel trained, coronal tʼ is the natural
    held-out transfer cell — but coronal measurer is the weak one; assess
    this tension); prompts: self-split within utterance (first >=5 s as
    prompt, remainder target) labelled as such; replay = trimmed union
    DE+ES+PT+AR+PV frozen pool; EOS battery hooks at each dose.
    Identify confounders this design still misses.
Q3. EOS: we ran an EOS-suppression oracle (PT100, EOS silenced, cap 375)
    vs natural stops from identical-prefix captures. What analysis
    distinguishes 'content delivered if EOS delayed' from 'babble after
    completion', and what would you conclude from each pattern for the
    remediation choice (threshold/controller vs trajectory training)?
Q4. Level-II independent feasibility screen (owner ratings R_oracle still
    pending; original (c) remains blocked on it): design a small screen
    that tests learnability of temporal-supervision representations
    WITHOUT claiming EOS efficacy: frozen vs head-only vs minimal
    adaptation arms, supervision from words[] (anchor pools, QA'd),
    matched controls, gates that do not depend on human ratings.
    What is the smallest discriminating version (<3 GPU-h)?
Q5. Any overstatement in the summaries above? Exact numbers to distrust?

End with: END OF REVIEW
