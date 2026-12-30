# UPB state — the single operational source (state, budget, checklist; nothing else)

Last rewritten: 2026-12-15 (release rev3 verification, targeted historical continuity recovery, Neon strategy review, three-level evidence split, E1 timing exploration, completion calibration, listening packs and completed EMA causal readout). **What this file holds**: the live state table, the budget rule, the day's
incident, the cumulative checklist of open work, the owner's pending decisions. **What it does not**: the science
(`PLAN.md`: hypotheses, evidence, decision trees), the established results (`FINDINGS.md`), the rules of each
experiment (`docs/SUPERVISED_TRACK.md`, `docs/NEXT_CYCLE.md`), the pins (`docs/PINS.md`). Earlier snapshots of this
file are in `docs/history/STATE_LOG.md` and are HISTORY: where a revision, a budget, a queue or a keeper mode there
differs from this file or from `docs/PINS.md`, the history is superseded.

## Sessione autonoma 2026-12-30 (sera) — keeper fix, probe3 chiuso, H3 seed-29 negativo, G1-lite

- **Budget:** 258.496/380 h usati (121.004 residui dopo riserva 0.5h;
  `standalone/budget.py` 18:28Z). Coda DGX1 vuota, GPU idle con blocker
  documentato sotto (nessun lavoro reviewed+preregistered pronto;
  nessuna entry accodata per occupare la GPU).
- **Keeper (S74-66, VERIFIED):** qadd sveglia il keeper a ogni append
  (cbb93e58 + correzione CI c6183005, CI verde atteso); recovery
  controllata dimostrata su DGX1 (dead-worker wake + SIGTERM-renew,
  WAKE1/2/3 PASS, un worker, zero entry perse). Receipt:
  `reviews/20261230_next/h3/KEEPER_RECEIPT.md`.
- **Probe/EOS (S74-62/63):** probe2 INVALID (Helium+Neon: censura a
  destra, leakage, label forzate; v1 L_FP era errore di segno gradiente).
  Probe3 corretto (capture non censurate, label unconstrained-CTC +
  splice gate PASS): prima run con grid τ solo-peak INVALIDATA dai
  reviewer (artifact AUF=1.0); rerun a griglia esatta + probe3d
  frozen-transfer: **head BCE-window ≡ native EOS con τ ritunato**
  (−7.88 da A0, congelato: cut3/trail identici su L2/ABS, McNemar
  discordanti 0–2); clock_ipa congelato decisamente peggiore (trail
  32–35%). L_FP nessuna superiorità su BCE-window. Nessun KEEP gate
  met; serving τ=−1 è lontano dall'ottimo di frontiera sulle complete
  (τ≈−7.9: trail 0–1.5% vs 18–25%) — **non deployabile** senza anchor
  umano F6 + shadow test live (Helium: CONDITIONALLY CONFIRMED offline).
  Receipt: `PROBE3_RECEIPT.md` (sezione CORRECTION + addendum 3d).
- **H3 seed-29 (S74-64):** replicazione owner-autorizzata eseguita
  (s*=485 esatto; train+6 batterie PASS, retry EMA per bug naming
  builder). Diff A0−L2: RAW frames −4.26pp CI[−10.6,+1.6], EMA +2.66pp
  (segno opposto a seed23 −7.98pp). Aggregato **INCONCLUSIVE**: effetto
  trimming NON replicato a seed 29; promozione a contratto permanente
  bloccata (anche F6 aperto). Receipt `SEED29_RECEIPT.md`.
- **P2 G1-lite (S74-65):** probe ridge XLSR→fv2 leave-one-phone-out:
  cos 0.844 vs 0.563 baseline (32 telefoni) — feature composizionali
  trasferiscono per inventario base; enfatiche/click non valutabili via
  allineamento XLSR (G0 FAIL coerente). `p2/G1_RECEIPT.md`.
- **Ledger:** 533 findings (S74-62…66 aggiunti, rebuild "consistent").
- **Blocker / next (in ordine):** (1) anchor umano F6 (pack specificato in
  `F6_CALIBRATION_RECEIPT.md`, serve verdict owner dopo listening);
  (2) shadow test live τ-retuning vs τ=−1 (design + review prima di GPU);
  (3) G1 completo (log-mel, host holdout, allineamento plain-base per
  enfatiche/click); (4) H3 solo con F6 chiuso. Packs di listening e blind
  keys intatti; nessuna promozione default-on; DGX2 mai toccato.
- **NON verificato:** accordo labeler↔umano (F6), dinamica closed-loop,
  ritenzione multi-lingua del trimming, scorer ortogonale mass su seed-29.
- **Handoff (2026-12-30 18:39Z):** budget **258.681/380** (120.819 residui
  dopo riserva 0.5h); coda DGX1 vuota, nessun processo attivo; checkpoint
  seed-29 + capture CAPU presenti in `exp/nc1/`. Entry point per sessione
  fresca: `HANDOFF.md` (root) + `PLAN.md` §14. Nessun esperimento lanciato
  dopo probe3d; GPU idle sui blocker documentati sopra. Rafforzamento
  handoff (stessa data): ritrattazioni probe2/probe3/H3-seed29 esplicite,
  G1-lite come direzione positiva superstite con caveat, candidati A
  (shadow test rituning τ) e B (verifier composizionale G1→G3), gate
  pre-esecuzione vincolante (review matematica+implementazione,
  gradcheck, smoke E2E PRIMA di run costose), listening NON-blocker.

## Notte LAN 2026-12-28/29 — Stage −1/0 parziale, baseline batteria misurate, S0 in coda (§13.44)

- **Ops dgx1:** redeploy `cf47c500→499618b4` hash-verified (una collisione
  untracked byte-identical spostata in `~/upb-runtime/aside-20261228-night/`),
  fingerprint registrata, STIT `8b9631f3`, budget **230.859/380** (149.141
  residui), disco 341G, coda standalone drenata all'avvio, smoke CPU worker
  49 PASS. dgx2 intatto (asimmetria nota, redeploy simmetrico owed).
- **Batteria (S74-17):** D3BAR-EMA cap 4.79%, trail p50 0.84s/p90 6.48s/>5s
  11.7%; D3A3K-raw cap 7.45%. yo catastrofico (cap 33–42%), it pulita.
  `BATT-D3A3K-EMA` canonica ancora PENDING in coda a S0/E-B.
- **S0:** E0NONE PASS, E1ARMED in corsa, EPLAIN accodata (parità 3-vie dopo
  rilievo Neon XHigh). Gate (iii) fedeltà SDPA owed: letture cursore
  PROVISIONAL finché non esiste.
- **CPU Stage −1:** census Amharic two-build identical (CH 3187 token passa
  il gate; QW=1; Q unfrozen A1) S74-20. KA-VEL2 supply staged esaurito
  (0/150) BLOCKED-assente. Arabo §d: prompt_ipa solo skip-guard; stress
  0/10074 → braccio C droppato (provvisorio su identity R1.jsonl, owed);
  zipa REF floor NON eseguito. S74-19.
- **Review:** upstream Pocket-TTS riverificato (tutti gli 8 PR merged;
  D1 trimming/D3 guided-EOS) S74-16; audit negativi storici 47 esperimenti,
  R1(ii) eseguito → NEG-06 limited-scope PT (+13.5pp inconclusivo) S74-18.
  Neon XHigh (Helium assente in agy, sostituzione dichiarata): ordine
  rivisto E-B → M0 vs D3-supervised → M1; dose-form D1 ucciso.
- **GPU notte:** ~0.5h consummate (2 baseline), coda S0/E-B/batteria-EMA
  ~1h stimate. Nessuna pubblicazione HF; deliverable 27 dic congelati.
- **NON verificato:** fedeltà SDPA in-situ (gate iii), decomposizione
  cond/null/guided (serve cattura strumentata), R1(i), zipa REF, identity
  R1.jsonl ar, contenuto batteria pause/quiet-coda, download FLEURS ka_ge,
  port torch M1/D3-supervised (owed + review prima delle entry).
- **Chiusura notte:** batteria EMA canonica PASS (cap 5.85%); parità S0
  3-vie 100/100 bit-identica (gate i/ii PASS su output; smoke attn fixato
  8.986 chiamate 3/3 identico; test sintetico proxy 6/6 con bug GQA
  trovato e corretto) S74-21. E-B prompt-trim: NEGATIVO valido paired
  (mediana diff 0.0) S74-22. Arabo powered: GEN≈REF sulle classi
  misurabili (faringeali 4/6=4/6), emphatici non valutabili da nessun
  recognizer attuale S74-23. Budget finale **231.267/380** (stanotte
  ~0.41 GPU-h), coda drenata, dgx2 intatto (solo lettura snapshot peer
  dal guard esistente). Prossimo: entry factorial branch-z (design in
  stage0/FACTORIAL_D3_DESIGN.md) → M0 vs D3-supervised → M1 (port torch
  + review owed); §d.4 zipa-floor sostituito da floor XLSR eseguito con
  limite emphatici dichiarato.

## Continuazione LAN 2026-12-29 (parte 2) — factorial, fixed-Tv, pilota M0 negativo, r10/GUIDED10

- **Factorial FULL (18 item, D3A3000-EMA):** margini guided allo stop
  sottili (8/18 ≤2 logit); cond non cruccia mai in 2/18, null in 5/18;
  identità affine guided verificata (3.8e-6). `factorial_readout_full.json`.
- **Fixed-Tv readout (16 item):** permutare l'ordine dei frame del
  prefisso voce (multinsieme esatto preservato) comprime la durata:
  shuffle 0.746, reverse 0.851, swap2 0.950 (mediane paired, 0 cap).
  Contenuto degli output accorciati NON verificato ASR (owed).
- **Port D3 + review Neon High:** difetti reali trovati e corretti
  (righe dropped escluse, body_rng, device, denominatore anchor,
  telemetria eos_null, test anti-mutazione 41/41). Registrazione
  trainer **r10/stage GUIDED10** (G10-01 VERIFIED): i gate r8/r9
  rifiutavano fail-closed il checkout corrente. Evidenza TESTS-REPO
  rigenerata a `880739a9` (90 passed) e ledger ripinnato; ledger
  deployato su dgx1 (489 finding, sha `64d0790f`).
- **Pilota M0 NEGATIVO (S74-24):** C0/C2/D3 500 step matched; paired
  trail>2s D3−C0 +2.13pp (CI [0,+4.79]), D3≈C2 ovunque; nessun drift
  null (eos_null piatto); proxy omissioni pulito; ASR probe eseguito
  senza celle calibrate sul pannello preserve (componente ASR del
  guardrail UNMEASURED). Prossimo meccanismo pre-registrato: M1
  on-manifold, non più tuning di peso EOS.
- **Ops dgx1:** disco liberato via `retain` sanzionato su 5 arm
  (+86G, snapshot verificati; parenti/candidati intatti); keeper
  scaduto alle 04:37 UTC (8h) e riavviato 05:06 UTC — scade di nuovo
  ~13:06 UTC 29 dic se non rinnovato. Tree a `f00b87db`.
  Budget **232.246/380** (147.454 residui dopo BATT6D3; spesa pilota
  ~0.98 GPU-h). dgx2 intatto (asimmetria ledger r10 owed, fuori
  finestra Duplex).
- **NON verificato:** sweep soglia operating-point su C0 (criterio
  Pareto Neon Q3.2, serve gen a thr≠−1), contenuto ASR celle Tv,
  gate SDPA in-situ (iii), design M1.

## Finestra continuazione Mac-only 2026-12-28 (recupero sessione morta) — Neon round-3 REVISE x4, piano LAN §13.43

- **Recupero:** i 5 filoni della sessione terminata sono COMPLETI come
  design/prototipi Mac e committati (`18390657`, `cdf22c9e`): working tree
  pulito, ledger coerente, 68 test eos2 ri-eseguiti verdi dal coordinatore.
  Mancavano: correzioni Neon implementate, diagnostica araba, collegamento
  expressive, entry LAN, piano consolidato. Tutte eseguite in questa
  finestra (4 subagenti paralleli, ownership separate in
  `reviews/20261228_cont/`). Zero SSH/GPU-h; pin STIT `8b9631f` invariato;
  dgx2/Duplex intatti; PDF/gallery 27 dic congelati intatti.
- **eosfix (30 test, PROVISIONAL):** contratti corretti P0/P1 — layout
  pinnato `[n_b,n_v,n_seg]`, row-0-only con attestazione, masse vw,
  causal-A con gate seen-speech, C fail-closed su delezione, loss
  log-space C×A|C + controllo joint label-matched (`a_aux_mask=c1`),
  split speaker-first + text_id. Difetti v1 trovati da Neon round-3
  verificati in sorgente e corretti prima del commit (S74-15 PATCHED).
- **Arabo (S74-13):** 10 righe ar del pack diagnostico con
  frontend/route/expected_ipa nulli (non-autoritativi), 4 `prompt_ipa`
  stale, nessun codice frontend ar nel repo. Misurato (proxy, deterministico):
  span GEN < REF in 9/10 (mediana 0.662), pause REF 9/10 vs GEN 1/10.
  Fedeltà segmentale UNVERIFIED (nessun ascolto). LAN: bracci A/B(/C/D)
  su pannello ≥30 testi ×≥3 seed, falsificazione δ_min, matrice 2×2,
  valutatore indipendente; braccio C droppato se stress non allenato.
- **Expressive (S74-14):** IT (2 righe) span 0.59/0.61×, rate proxy ↑,
  pause dimezzate, range F0 compresso, dinamica RMS preservata; rate del
  prompt non trasferisce (r=-0.29 ricalcolato; r=-0.19/0.82 stocati
  riprodotti ma n=12 righe = 7 testi unici). Artefatto pyin ottava su ar
  registrato come guasto strumento. Fixed-Tv ridisegnato (statistiche
  signed paired, ≥12–16 testi, controlli silence-trim/2-half/timbre).
- **Acquisizioni:** KA-VEL2 ri-derivato (yield 0.155; target 120 frasi
  refutato); `census_amharic.py` fail-closed testato (3 test; pool reale
  BLOCKED-absent sul Mac). Verdetti: KA-VEL2 VE1/VE2 CONDITIONAL,
  AM-EJ1 DESIGN-ONLY, X4 BLOCKED-measurer.
- **LAN (§13.43):** Stage −1 CPU Day-1 (redeploy hash-verified, batteria
  EOS permanente registrata, census, check §d arabi a 0 GPU-h) → Stage 0
  (baseline batteria + S0 su D3A3000) → M0/M1 pilot-priced → fixed-Tv+T-1
  (D3b@3000-R1) → Arabic A/B → M2 condizionato → KA-VEL2 post-census.
  Envelope ~7.6–14.8 GPU-h su ~149.8 residui (snapshot §13.40; rileggere
  il guard a inizio LAN). **Prossima azione:** alla ripresa LAN, Stage −1
  su dgx1 poi Stage 0; nessuna entry senza clone_guard.
- **NON verificato:** comportamento GPU/torch/KV, parità SDPA, soglie
  calibrate, hook M1 (port torch owed), conteggi census reali, identità
  speaker prompt IT, qualsiasi claim percettivo arabo/italiano.

## EOS/temporal architecture round 2, Mac-only 2026-12-28 — Neon REVISE x5 adottato

Detail: PLAN §13.42; `reviews/20261228_eos2/`; ledger 476
(S74-11 gate v2 bound, S74-12 KA-VEL2 power). Eseguito localmente:
audit attention reale (stream singolo, score EOS solo training lato
acustico, estrazione diagnostica via proxy SDPA — overhead zero solo
da disinstallato); prototipi CPU P0/P1/combined (28 test, controlli
omissione/ripetizione/pausa/rate; finding chiave: sotto holdout
composizionale la fattorizzazione compone, con hard-negative nel
training tutti saturano); forensics2 sui 2 false-cut (meccanismi
diversi: pausa clausale ripagata vs burst post-pausa 17.5 s forse
babble, impossibile per regole solo-energia — prova; v2_energy1
recupera 46.14 s legit = oracle v2_ideal, proxy85 solo 19.58 s e non
esiste in serving); design temporale condiviso (trunk unico
progress/boundary/pause, rate scalare separato; tasso prompt non
trasferisce r=-0.19, registro F0 sì r=0.82 — meccanismo: pooling
appreso da decorrelazione, ipotesi); acquisizioni (census Amharic
Q/QW/CH mai contati, valore kʼ condizionato a freeze A1; KA-VEL2
serve ≥150 token paired/≥100 cluster, target 120 frasi refutato).
Neon High round 2 (bundle 17 blocchi, marker confermato, claim
riverificati in sorgente): REVISE x5 — S0 diagnostica attention
rivista + gate fedeltà/parità SDPA → M0/M1 on-manifold feedback
→ T-1 C-1 rivista (probe early-step M1-vs-M2) → M2 fattorizzato
con label A causale + controllo joint label-matched → KA-VEL2
measurement-only dopo census; M3 condizionato; T-2/P2 standalone
differiti; gate silenzio serving DROP come specificato. Zero GPU-h
spesi; pin STIT 8b9631f; dgx2/Duplex intatti.

## Mac-only EOS redesign window 2026-12-28 (owner froze Dec-27 snapshot)

Detail: PLAN §13.41; ledger 474 (S74-09 Amharic correction, S74-10
taxonomy/mitigation). Executed locally: EOS evidence map (23
mechanisms) + 5 induced-learning candidates + CPU monotonic-tracker
prototype (10 tests); failure taxonomy over the 96-row pack
(77.1% natural, 19.8% excess terminal silence, ~0 premature/omission
under stated rules) + causal gate simulation (52.2 s saved, 2 false
cuts vs oracle 85.2 s); supervision/rhythm audit (rate does not
transfer prompt→gen r=-0.19, F0 register does r=0.82; no local
phone timings exist); acquisition shortlist v2 (KA-VEL2
measurement-only READY-FOR-LAN pending census; AM-EJ1 DESIGN-ONLY);
pipeline hardening `clone_guard.py` + 16 regression tests
reproducing every overnight defect class (worker redeploy owed).
Neon High EOS review reconciled: P0 attention-cursor/on-manifold
feedback, P1 factorised heads, P2 stop-gradient twin after words[]
QA; recurrent + NeuTTS-FSM rejected-for-now. Zero GPU-h spent.
Next LAN order in PLAN §13.41.

## Finestra Mac-only 2026-12-27 sera (zero SSH/GPU) — Tamil zero-AR trovato, Neon REVISE x4 adottato, hardening pipeline/budget

- **TAMIL1 ha ereditato il replay zero-AR (S74-01, builder-proved):**
  `ta_screen_entries.py` clona KAEJ1 senza override replay (grep
  coordinatore: 0 hit) → pool 3.021 righe 0 AR, non `replay_plusar`.
  Censimento worker BLOCKED-absent (checklist L0–L5 in
  `reviews/20261227_evening/tamil/REPLAY_AUDIT.md`). TAMIL1 =
  research-only; se L1 conferma 0 AR, anchor futuro va ritrainato su
  `replay_plusar`. Retention prereg emendata fail-fast (Gate0 census →
  Gate1 R-AR+R-EOS paired → Gate2 +R-HI), R-EOS era autocontraddittoria
  (parent già 2.26%), gate NI riparati.
- **Neon High (bundle 8 file): REVISE su Q1–Q4, tutto adottato dopo
  verifica in sorgente** (`neon/RECONCILIATION.md`): h8 Tamil =
  wav2vec2-xlsr SSL, non tap FlowLM (errore della mia bozza, corretto);
  paradosso GENmimi (lag sweep dovuto, H1 condizionata); segno E1
  corretto + baseline dur_prior; A3/A4 Tamil deferiti/droppati dietro
  diagnostiche 0-train; regola equivalenza PLAST riscritta (CI piena).
- **Plasticità:** audit codice verificato (LR 1e-5/2e-4, clip per-gruppo,
  encoder sempre trainato) → step-size naive non spiega L3; screen
  Stage-0 (L4@250 + interpolazione) prima di eventuale L4-LRA.
- **Pipeline/budget (Mac-only, PATCHED non VERIFIED):** qdryrun fix +
  `cmdrender.py` + `panel_validate.py` (15 test); budget dedup C1–C8
  implementato non deployato (30 test; fixture fail-closed riparata,
  53 passed). Deploy su worker alla ripresa LAN con smoke.
- **Budget invariato** (snapshot 227.751/380, 0 GPU-h finestra); pin
  STIT 8b9631f; dgx2/Duplex intatti (zero SSH). Ledger 467 (S74-01/02/03).
  Dettagli: PLAN §13.37, `reviews/20261227_evening/`.
- **Prossima LAN (ordine):** Stage-0 CPU (census replay L0–L3, lag sweep
  GENmimi, auditor PLAST + screen L4@250/interpolazione, diagnostiche
  Tamil 0-train A0/Hindi/reverse/A5-geminate, dump audit KABIG) →
  retention Gate 1 → KAVEL-V1 → screen EOS E1/E2 → L4-LRA solo se
  guadagnato → acquisizione successiva (Amharic solo dopo arbitraggio fidel).

## Preparazione LAN Mac-only 2026-12-27 (zero SSH/GPU) — shortlist/batterie pronte, Neon REVISE adottato

- **Deliverable:** `reviews/20261227_prep/` (acquisition SHORTLIST +
  3 config JSON; expressive EXPRESSIVE_PATH + battery spec; EOS_PREP +
  `standalone/genmimi_lag_sweep.py` testato 16/16; battery spec +
  `battery_entries.py` sintetico 13/13; gallery LAN prep) + Neon
  bundle/answer/`neon/RECONCILIATION.md` (REVISE x4 adottato dopo
  verifica in sorgente; premessa same-100 GENflow/GENmimi parzialmente
  respinta con evidenza dai receipt).
- **Fatto chiave expressive:** voice conditioning = mappa lineare
  per-frame, token prefix SEQUENZIALI, nessun pooling (verificato in
  `upbn/train.py:211`); prompt troncato a [0,5s) raw in train/serving.
  Cella decisiva aggiunta: permutazione latenti post-Mimi a Tv fisso.
- **Fix pre-LAN:** pool L4-LRA nel testo shortlist contraddiceva il
  clone verbatim (sarebbe rotto il controllo matched) — corretto;
  Gate-0 battery da ">0 righe" a draw attesi >= m_c; SCREEN aggiunge
  donor-vs-parent; CI 95% pinnato; split Track-S/Track-C.
- **CI:** test gallery + lag-sweep registrati nel workflow (erano
  verdi solo in locale). Suite prep ri-eseguita: 69 passed.
- **Budget invariato** 227.751/380 (0 GPU-h finestra); pin STIT
  8b9631f; dgx2/Duplex intatti. Dettagli e lista LAN ordinata:
  PLAN §13.39.
- **Tonight in LAN:** Stage-0 CPU → KAVEL-V1 → L4-LRA solo se
  guadagnato → Gate-1 diagnostico/A0 → EOS E1/E2 → batteria
  expressive → SW/XH/YO gallery → prossima acquisizione.

## Finestra LAN overnight 2026-12-26/27 (dgx1 UPB, dgx2 Duplex RO) — KABIG/PLAST/Tamil chiusi, r9 registrato

- **Budget**: guard 227.751/380 all'ultimo gate (Tamil FS0 E500 GEN,
  residuo dopo stage 151.949; consumo serata ~5.2 GPU-h); ceiling
  invariato, dedup NON deployata, pin STIT invariato 8b9631f.
  Dettagli e receipt: `reviews/20261226_night/` (NIGHT_NOTES +
  neon_nextcycle/RECONCILIATION.md).
- **KABIG**: lab eiettivo confermato a 500/1000 step (delta +0.271/
  +0.427, CI-lo>0.29 @1000); vel INCONCLUSIVE-power (3 cluster);
  congiuntivo FAIL registrato, frontier B1 NON attivata (Neon:
  HOLD, serve pannello KAVEL-V1 prospettico cieco).
- **PLAST 30/30 PASS**: L1 encoder-only insufficiente entrambe le
  seed (ES .128) ma migliore retention DE (.084); L3 NI su ES
  entrambe le seed, superiorita DE 1/2 seed -> gate di adozione
  NON pienamente soddisfatti (step-size check dovuto prima di claim).
- **Tamil**: stop retroflesso JOINT_CALIBRATED (real+codec+permnull);
  donor GEN JOINT a 100/250/500 step (rec .880/.940/.991), delta FS0
  stop +0.530/+0.624/+0.624; catena 14/14 PASS. Laterale
  measurer-blocked. Disco dgx1 355G (margine 5G sul guard: reclaim
  candidati domani, token/gen derivabili).
- **Gate trainer r9/PLAST9** registrato (S72-12 PATCHED): pin r7/r8
  fermi a e58f996, rifiutavano fail-closed; ledger deployed patchato
  chirurgicamente (repo 461 vs deployed 427 finding: debito di
  riconciliazione + TESTS-REPO da rigenerare). v9 mirrorizzato su
  dgx2 (checkout dgx2 ancora trainer r8: sync owner-pendente).
  Disco dgx1 392G (guard 350), keeper upb-standalone attivo.
- **Prossimo**: KAVEL-V1 (pannello vel prospettico), step-size check
  PLAST (0 GPU-h), riconciliazione ledger, sync dgx2. Rating owner
  A2/oracle-ES ancora pendenti (solo protocolli dipendenti bloccati).

## Finestra architettura Mac-only 2026-12-26 (zero SSH/GPU-h) — 2 proposte droppate da Neon, 2 revisionate

- **Budget**: invariato 222.552/380, pin STIT invariato, ledger
  invariato (460): solo decisioni di design, nessun finding alterato.
- **Compositore bilineare: DROPPATO** (Neon Q1 + prototipo LOCO
  verificato: vince solo se la verita' e' bilineare, esplode a
  40x rumore sotto verita' additiva, perde sotto interazione generica;
  sostituzione U=0 non e' identita' su parent addestrati). Riapertura:
  audit residui LOCO su dati reali (0 GPU-h). Forma L2 = inter MLP
  esistente.
- **Plasticita' L1-L4: REVISE adottata** (design §8): graft≠freeze,
  S72-07 = omissione replay sotto L4. Test LAN ridisegnato L3-vs-L4
  su DE→ES entrambe le seed (ancora KAEJ2AR2 morta: zero headroom AR
  + H1 gia' fallito). STOP-flat richiede pannelli n≥60.
- **Recognizer articolatorio: REVISE adottata**: head laringee
  raggruppate 4-way, falsificatore REAL host-held-out prima del codec
  (0 GPU-h su feature cache). P3 rigettato, P2 Mimi in hold.
- **Supervisione congiunta Stage 1: DROPPATA** (Neon Q4: gate
  invertito, collinearita' TF piano≡realizzazione, gap words[]).
  Residua solo la residual screen come diagnostica standalone.
- **Stage 0 LAN aggiornato**: audit LOCO compositore + falsificatore
  trait REAL + audit coverage words[]/EN-invalid (tutti 0 GPU-h),
  in coda a §13.33/13.34. Dettagli: reviews/20261226_archwindow/.

## Finestra Mac-only 2026-12-27 (zero SSH, zero GPU-h) — curriculum/allocator/residual-head pronti per LAN

- **Budget**: invariato 222.552/380 (zero GPU-h; guard non toccato;
  proposta dedup in review, NON deployata — checklist pre-deploy in
  reviews/20261227_macwindow/NEON_RECONCILIATION.md §Q4).
- **Curriculum capability-driven**: design + emendamento Neon §7
  (T1 identita', T6 gate, T3->minima replay; due code GPU/CPU-unblock;
  G-parent/G-replay; falsificatori corretti). Nessun training
  selezionabile oggi: prima gli unblock CPU (ta joint probe, yo tone).
- **Allocator replay**: implementato (experiments/prosody/) + sims
  post-fix (pool 28-56 righe L=7..100, slope 0.224, hash 4907852d);
  22 test verdi. Claim scalabilita' DECLASSATO a ipotesi (Neon: slope
  costruito dalla famiglia sintetica). Falsificazione in LAN: audit
  manifest reali + test cross-lingual + repetition-vs-diversity.
  Vincoli EOS/durata NON enforced (esplicito nel report).
- **Residual-head EOS**: screen implementato + fix bloccanti Neon
  (leakage G2b/G2a, troncamento, Zw ceiling, co-gate attivo) PRIMA di
  qualsiasi run reale; sintetici 5/5. Precondizioni LAN registrate
  (dur_prior baseline, nested selection, controfattuale troncamento).
- **Amharic**: ordini 1/6 arbitrati (1=<ä>=ə, 6=<ə>=ɨ; due fonti +
  espeak concordi). Generatore+CSV corretti (diff 83 righe ordini 1/6).
  Freeze-blocker rimosso; restano census CH e cross-check inventari.
- **Neon High**: Q1/Q2/Q3/Q4 riconciliati in NEON_RECONCILIATION.md
  (Q3 BLOCK->fix pre-run; Q2 provisional). Ledger invariato (460):
  nessun finding empirico alterato, difetti solo in codice/design
  nuovi mai eseguiti su dati reali.
- **Prossima LAN (dgx1=UPB, dgx2=Duplex)**: Stage 0 CPU §13.33 +
  audit allocator su manifest reali + precondizioni residual screen;
  poi Stage 1 B1 solo se il drop Pareto e' confermato reale.
  Rating owner A2 + oracle ES v2 ancora pendenti.

## Finestra Mac-only 2026-12-26 (zero SSH, zero GPU-h) — LAN window da preparare

- **Budget**: formale 222.552/380 all'apertura (guard; caveat S72-11:
  il contatore non e' monotono tra snapshot — vedi riconciliazione).
  Proposta dedup guard testata, NON deployata (review in LAN).
- **Frontier share x dose**: Neon HOLD — prima ingrandire il pannello ka
  (n>=50-80 token/contrasto) e ri-scorare checkpoint esistenti (Stage 0
  CPU); branching §4 corretto (B1 AR-fail -> B3, mai B3 su ka-fail/AR-pass;
  continuation 600-step se constant-LR verificato). Design in
  reviews/20261226_macwindow/REPLAY_DESIGN.md §7.
- **Eiettive composizionali**: design completo (Stage 0 bootstrap/Manski
  ESEGUITI: bounds includono zero a s=1 — effetto donor NON worst-case
  provato sul 43% non allineato; Fisher riprodotto). pʼ = un segmento,
  differisce da p per il solo mod_ejective (codice verificato).
- **Domain shift M3**: protocollo + emendamento Neon (controllo decisivo
  Z_mimi(GEN_audio) per primo; gate recovery solo mappe non supervisionate;
  lag sweep {-6..+6}; ispezione hook Z). Nessuna cache locale: esecuzione LAN.
- **EOS**: tassonomia + batteria v2 + contratto protezione (anchor solo su
  righe replay verif. in sorgente). Primary A (residual-content head,
  elapsed-matched (t,Lsym)) PROCEED WITH CHANGES; Fallback B condizionato.
- **Amharic**: route draft 326 righe da unicodedata; freeze-blocker:
  espeak ordini 1<->6 scambiati vs draft (arbitraggio inventario prima del
  freeze); finding CH ጨ serie eiettiva terza, census gate richiesto.
- **LAN order**: Stage 0 CPU (panel+rescore+bootstrap; domain-shift control;
  EOS Primary A) -> Stage 1 B1 (~1.5 GPU-h, solo se drop confermato) ->
  Stage 2 condizionale. Dettagli PLAN §13.33. Rating owner pendenti.

## Finestra autonoma LAN 2026-12-26 continuazione (dgx1 UPB, dgx2 Pocket Duplex)

- **Budget**: formale COMPLETE 222.552/380 a chiusura braccio mitigazione
  (guard `budget_final_armit.json`; snapshot pre-ka 218.02, pre-arm
  224.736 — il charging merged peer oscilla tra run; wall-clock finestra
  ~7 GPU-h). Residuo 157.44 GPU-h.
- **dgx1 disco**: 358 GiB liberi a fine finestra (reclaim receipted 26.6G
  per gate disco trainings; dump TFATTN 123G conservato deliberatamente).
  Keeper attivo IDLE, coda drenata. dgx2 intatta (Duplex).
- **Track A — screen georgiano eseguito** (prereg v2, probe recognizer-
  independent congelate): dose readout paired — lab EJ recall parent .062
  -> D1000 .625, vel .143 -> .500 (gate punto H1 met a D1000); FS0 delta
  punti +.437/+.429 (CI-lo bootstrap NON stabilito, n=14-16); vel ASP-FA
  .508 -> .016 donor-specifico. Retention diagnostica 100-item: PT/DE/ES
  intatte a D1000, AR degrada monotono con la dose (mediana dPER D250
  +.022 / D500 +.042 / D1000 +.062; FS0 0.000). Replay-FA: nessun aumento
  donor-driven. H2 forma registrata §62 NON TESTATA; seed-2 NON autorizzata.
  Recovery coda receipted (expect snapshot, panel prompt==target, graffe
  worker format): artefatti training completi, nessun retrain.
- **Track C/M3**: premise fonetico su REAL_RT positivo (.89-.94); transfer
  REAL->GEN collassa sotto chance (domain shift); head GEN-trained
  recuperano .84-.91 speaker-disjoint. DP: TRUNC25 a chance (.52) —
  funzionali alignment non verificano completezza terminale.
- **Track B**: oracle EOS replicato su AR — item premature-proxy completi
  a stop naturale (coverage 1.0, gain 0/30), come PT. Nessuna headroom
  threshold-delay su entrambi i pannelli.
- **Arm mitigazione AR** (PREREG_V3 v3.1, Neon PROCEED WITH CHANGES):
  pool replay +360 righe AR train panel-disjoint (v2 aveva ZERO righe ar).
  AR leg PASS (mediana dPER 0.0000, agg -0.0053 vs +.062 non mitigato;
  FS0AR 0.0000 no masking). ka leg FAIL punti: vel EJ .357<.40, delta
  +.214; lab ASP-FA .115>.10 (lab recall .562 ok). Tradeoff Pareto
  pre-registrato: PASS form NOT MET, nessuno sweep sotto questo emendamento.
- **Ledger**: S72-06..S72-10 (459 findings consistent, test verdi).
  **Pending owner**: rating ciechi A2 + ES oracle v2 (R_oracle); scelta
  design frontiera share×dose ka-line vs pivot Amharic (measurer-first).

## Finestra autonoma LAN 2026-12-23/24 (dgx1 UPB, dgx2 Pocket Duplex)

- **Sync worker**: fix S69-04/F-4/contract deployati su dgx1 e staging dgx2
  (hash-verified); smoke puro worker 19 passed su entrambe. Pin STIT UPB
  invariato `8b9631f3…` (nessun bump: i consumer non richiedono gli helper
  nuovi; la collisione ũ richiede receipt + GO owner dedicato).
- **D0** (`reviews/20261223_night/D0_RECEIPT.md`): seam `kab_probe*` era già
  corretto; oracle PASS su entrambi gli alberi STIT; collisione ũ NFC lv60
  (id 191/374). **F-4 rescoring**: 19/19 denominatori puliti.
- **D1** (`D1_RECEIPT.md`): sweep lock layer6/mean (AUC 0.926–0.960);
  replica esatta same-pool attribuisce il bug; verdetto leg acustico
  **INCONCLUSIVE-measurer-calibration** (G_ac +5.13 ma anchor IQR gate
  fallisce; C1−C3 ≈ 0). LOVPO: fit-schwa→rest 0.83–0.89, reverse 0.54–0.69;
  solo ɐ gated → §70 resta bloccato.
- **D2** (`D2_RECEIPT.md`): batteria v1/v2 **LOCK_FAILED** (138/196 astensioni
  da un solo phone non mappato U+028A U+0303; v2 si auto-asteneva via lista
  `collapsed`). v3 (filtro solo equiv dichiarata, coverage 185/196):
  **LOCK_FAILED no_feasible_tau** — DROP_LAST1 false-complete 0.561
  (recall 0.735, pooled FC 0.190 a miglior tau). Autopsia Fase-0 (Neon):
  vocali ridotte finali (ɐ/ʊ/ɨ) dominanti e meno identificabili; drift
  prefix-fit 28/185 item lunghi; pool PT = gli stessi 196 item (0.79 h):
  serve corpus esterno licence-clean → `D2B_DESIGN_NOTE.md` (design;
  D3 oracle NON parte: precondition LOCKED assente).
- **D2B** (`D2B_RECEIPT.md`): recognizer PT-nativo su XLS-R-300M
  congelato, capocchia CTC allenata su FLEURS pt_br (11.39 h train /
  3.19 h val, 75 phone, zero overlap batteria): **miglior VAL PER
  0.367 @epoch54** (gate Neon ≤0.25–0.30 mancato) → braccio FT
  scatenato e fallito due volte (joint distrugge l'init: PER 0.713;
  frozen-head diverge: PER 1.0) → abbandonato. Path pt-PT chiuso:
  FLEURS non ha pt_pt; mirror CV pt_pt con accenti BR dichiarati,
  non usato. HEAD3 resta un recognizer pt-BR misurato su batteria
  pt-PT (confound dialettale dichiarato): **batteria-lock
  LOCK_FAILED no_feasible_tau** sotto la regola v3 invariata
  (PT-only descrittivo: recall 0.913 ma DROP_LAST1 FC 0.827 — il
  finale ridotto non è certificabile). Strumento non lockato; D3
  resta OFF finché non esiste un corpus pt-PT verificato.
- **D4** (`D4_RECEIPT.md`): `tf_attn` capture SDPA, 3 celle PASS
  (ptbase/ptslow/pttrunc, delta stop +0/+1/+73 replicano §66; masse
  attenzionali aggregate quasi identiche tra celle; segnali per-head
  forti ma con confound di allineamento step — next: curve allineate).
  Identità cross-strumento 97/100 (vedi receipt).
  Ablazione causale (L5H0/L6H3/L6H4 candidate): controlli esatti
  100/100 (BASE e ctrl L5H0), ma mediane di firing shift 0 su tutte
  le ablazioni (85–92 esatti) — perturbazione reale, nessun controllo
  direzionale isolato; nessun claim di meccanismo EOS da D4.
- **Repo cleanup** (`REPO_CLEANUP_PLAN.md`): 15,351 file rimossi da HEAD e
  pushati (`0d70e839`); 3 branch remoti sicuri eliminati; branch con lavoro
  unico in attesa di decisione owner (lista nel piano). CI UPB VERDE
  sull'ultimo tip (run 51448079923 success, sha 597334f29).
- **ES V4 (2026-12-24, `reviews/20261224_followup/ES_V4_RECEIPT.md`)**:
  PER floor ES 0.122 (239 righe reali). Batteria v4 ES **LOCK_FAILED**
  su tutti i bin: recall/controlli/trunc/wrong/zero passano, ma
  INTERNAL_OMIT FC 0.90-0.98 e APPEND+REPEAT 0.91-0.96 (cecità
  strutturale di p_complete), DROP160 0.24-0.50. D3 automatico resta
  OFF; oracolo ES a giudizio umano cieco in preparazione/consegnato
  (`~/Downloads/upb_es_oracle_listening/`, rating owner pending;
  fork-eval K-suppression con parity probe verde in smoke).
- **Finestra LAN notturna 2026-12-24/25** (`reviews/20261224_night/`): gallery
  finale `UPB_listening_latest.zip` (661b4a30) in Downloads — generatore
  canonico rifatto (Sketch UX), D3b@3000-R1 research candidate, 42 demo/9
  lingue/198 player con reference CC0/CC-BY verificate; regola AGENTS
  canonica aggiunta. Budget formale 217.396/380 COMPLETE (+2.72 GPU-h).
  M0/PRE-0 + M1 PT/DE/text-side (17 celle PASS): I-a falsificato
  (AUC terminali 0.29-0.52 ovunque), forensics Rank-0 tengono I-c aperto
  (classifier diretto TEXT_MISMATCH 0.845 vs length 0.509; screen (a)
  m_hat 0.95-0.99 su mismatch pieno, p_hat gate FAIL). DEV screen STIT:
  tail legs 0.989/0.926, internal_del near-chance anche con word-span.
  words[] anchor join 100% (7 lingue), anomalia offset EN registrata.
  Disco dgx1: keeper guard ripristinato a 363G, poi 344G dopo le catture M1 — sotto la linea 350: prima di nuovi start GPU serve reclaim (candidati: dir ev TFPROBE, cache conservate). dgx2 intatta
  (solo copia checkpoint D3bR1 + staging sync hash-verificato).
  Prossimo: ratings owner A2/oracle-ES v2 -> M4 R_oracle -> M3 -> (a)
  free-running read-only -> prereg Level-II (c) gated GO owner. PLAN 13.29.
- **Finestra Mac-only 2026-12-24** (`reviews/20261224_mac2/`): STIT
  branch `exp/ctc-completeness` @18cb172 pushato (modulo sperimentale
  multi-leg, suite 573 verdi, pin UPB invariato); Neon x2 riconciliati
  (REDIRECT scorer / PROBE-FIRST+HOLD-TRAINING); B+D prereg + null
  script pronti per LAN; words[] subset locale screen pulito (9.925
  righe, subset AF/HI — copertura anchor pools ancora da DGX);
  **pack oracolo ES v1 NON cieco** (nomi file con condizione, review
  indipendente UNSAFE-TO-USE) → ri-blinded in locale (audio invariato,
  KEY fuori cartella): se hai già votato la v1, quei voti sono
  esposti e vanno rifatti sulla v2. Fix fork/builder deploy su worker
  pendente di finestra LAN (zero SSH rispettato). Pack A2 verificato
  cieco nei nomi. Budget invariato 214.676/380 (zero GPU stanotte).
- **Identification vs induction (§13.28)**: Neon IND riconciliato
  (`neon_ind/`): M1-M4 possono falsificare solo il cursore implicito in
  D3A3000 congelato (I-a/I-b/I-c), mai la sua apprendibilità (II) né M3.
  BD_PREREG ora ha lo split M1-DECONFOUNDED obbligatorio (BASE-only è
  collinearità clock/progresso) + PRE-0 CPU su cache M0. Draft
  condizionale `INDUCTION_PREREG.md`: (a) head congelata 2-canale
  (progresso, on-track) con gate TEXT_* zero-splice, pause room-tone
  naturali, controllo SHUFFLED_TARGET; (b) adattamento minimo gated;
  (c) Track S differita. Accounting 12.5 fps corretto (bug Neon:
  nuclei vs frames veri → 0 violazioni raw; CTC phoneme 6.22% ma
  36-39% in subset et.cv/nl.fleurs: nessun filtro infeasibility,
  target nucleus-weighted word-interval). Zero SSH/GPU rispettati.
- **Budget (formale)**: guard standalone COMPLETE 08:54Z =
  **214.676/380 GPU-h**, residui 165.324. Include la carica
  conservativa dell'interruption TRAINB (01:02→03:34Z = 2.53 h;
  tentativo reale ~0.14 h, morto OOM 02:10) → valore corretto
  ≈212.0. TRAINB risolta via qrecover+qhold (HELD, path trainer v3
  abbandonato), worker riavviato e heartbeat verificata 04:34.
- **Deploy verificato 04:34**: dgx1 — STIT current = pin `8b9631f3`
  esatto; file stanotte hash-match locale (d2b_train, prep_ptpt,
  tf_attn_abl); `budget_guard.py` worker (b2579191…) differisce da
  main locale (a596a07b…): sync del guard pendente, lettura formale
  prodotta dalla copia worker. dgx2 (sola lettura): staging UPB
  `ef1cb714`, STIT = pin `8b9631f3`, nessun tf_attn_abl, load ~7–9
  (Pocket Duplex attivo), intatta. Checkout dgx1 HEAD `3068d540`
  (albero per-file, non sync completo di main).
  **04:36 update**: guard e test capture sincronizzati su dgx1
  (hash = main; capture 24/24 verdi). Col guard di main la lettura
  era **FAILED** (used_h identico 214.417): l'hardening rifiuta
  l'entry peer `SA-D1-CODEC-KAB-ROUNDTRIP-R1` (dgx2, 2026-12-16:
  PASS con finished_at e senza started_at → tempo non conteggiabile).
  I launcher dgx1 si rifiuteranno finché l'owner coordina la
  riparazione della coda legacy su dgx2 (fuori scope stanotte:
  dgx2 riservata a Pocket Duplex). Nessuna eccezione silenziosa.
  **Recovery eseguito 07:26 (GO owner)**: verificata indipendenza
  da Pocket Duplex (nessun worker UPB su dgx2, coda standalone UPB
  separata, entry unica anomala). `started_at` recuperato verbatim
  dalla provenance originale del run (`...T083808Z/provenance.json`:
  2026-12-16T07:38:08.488721Z; finished_at identico in coda e
  provenance; birth del run dir coerente al microsecondo). Patch
  sotto flock con backup `.bak-…-kabfix` e nota
  `accounting_recovery` nella entry; durata 20.06 s ora conteggiata.
  **Entrambi i guard COMPLETE: 214.423/380, residui 165.577;
  launcher dgx1 sbloccati.**
- **Part A**: il precedente 0/23 è INVALID (bug span, §69); senza
  strumento lockato nessuna autopsia Part A è valutabile stanotte
  (D2 receipt). Review Neon D2-next: PROCEED-WITH-CHANGES,
  ranking F-pre→A adottato ed eseguito
  (`neon_d2next/RECONCILIATION.md`); v3 LOCK_FAILED permanente.
- **Follow-up 2026-12-24 (dependency restructure)**:
  `reviews/20261224_followup/` — Neon deps review
  (RESTRUCTURE-DEPENDENCIES; B+D merged, B0/A0 split, C decoupled;
  `neon_deps/RECONCILIATION.md`), P0 receipt: scan384 (segnale
  distribuito, top16=16%), census lv60 (ES 99.2% / DE 97.9% / EN
  84.6% / IT 30.1% geminate), prefix-drift = calibrazione non ranking
  (AUC stabile per lunghezza), EOSDUMP invalid per prevalence
  (cap forzato) → eval free-running: DE 42% early / IT 39% / ES 32%
  (ratio<0.8) powered per D3; EN 10% early ma 20% late → scope
  late-stop. ES candidato guida v4 (census 99.2% + prevalenza),
  in attesa di PER-floor n>=100. words[] bloccato su reperimento
  artefatti Omni, listening pack
  A2 costruito e consegnato (rating owner pending), keeper flake =
  TEST-RACE fixato e verificato 5/5 su worker. V4 battery design
  draft in `V4_BATTERY_DESIGN.md` (pre-registrazione prima
  dell'esecuzione). PLAN §13.25.

## STIT main union + GitHub (2026-12-23, finestra Mac-only)

- STIT `main` è ora l'unione pulita: pin lineage `8b9631f` (ancora il pin UPB,
  invariato) + contract fixes fail-closed (`phone_frames`/`phone_spans`, PR
  #1 MERGED) + `research/phonetic-backends` + `integration/2026-12`; tip
  `b171e21` (dopo il fix lint ZIPA runner), suite locale 597 passed/1
  skipped, `ruff check .` clean. Branch remoti mergiati eliminati;
  `integration/2026-12` resta locale (worktree
  `mynah-stit-wt-integration`); `fix/phone-spans-contract` resta locale
  superseded (non mergiato, non eliminato). CI su main VERDE: run
  51406340553 success su tutti i job (lint, package, test Ubuntu
  3.9/3.10/3.11/3.12, macOS 3.12). Il run precedente 51405628062 sul tip
  `67dfac4` è superato (lint rosso per scope `ruff check .`).
- UPB `main` pushato (`f4dcdad4`): `.gitignore` per artefatti review locali
  non tracciati + checklist DGX sotto.
- **Finestra Mac-only 2026-12-23 (filoni 1–4)**: (1) CI UPB CPU-only
  introdotta (`.github/workflows/ci.yml`, `7a5d4ac5`): 84 file puri espliciti
  + ledger consistency, verificati in simulazione no-torch (992 passed);
  primo giro ha intercettato un test stale F-4 corretto. CI UPB VERDE sul
  tip `2a81eee4`: run 51412237803 success (pure 3.11 + 3.12); i run
  precedenti sono superati (assunzioni ambientali: checkout shallow e
  started_at fisso vs boot-time evidence, corrette senza indebolire). (2) STIT main tip
  `113aab6`: test metamorfici (`tests/test_metamorphic.py`, 16 casi; suite
  613 passed; CI run 51411323284 VERDE su tutti i job); pin UPB invariato.
  (3) Timing re-join: probe estesa a 12 casi ha trovato 4 difetti fail-open
  nel harness originale (join silenziosi), tutti corretti fail-closed e
  pinnati da `tests/test_timing_rejoin.py` (`97215963`); tabella casi in
  `DATASET_CONTRACT_DESIGN.md`. (4) Prontezza D0–D4 verificata:
  `reviews/20261223_mac_research/DGX_READINESS.md` (D0/D1/D2 pronti;
  D3/D4: machinery esiste, assemblaggio entry + smoke pending). Nessun
  SSH, nessun deploy, nessun GPU-h in questa finestra.
- **Stasera in LAN (owner presente): aggiornare le DGX al codice fixed**
  (vedi checklist D0 in ROADMAP §0): dgx1 tree aggiornato + hash verificati
  + pure test; dgx2 solo se idle/sicuro per Pocket Duplex, altrimenti
  rimanda e registra l'asimmetria. Pin STIT sui worker invariato
  (`8b9631f...`): nessun bump senza GO owner + replay fixture byte-identical.

## NOTTE 2026-12-22→23 — finestra autonoma aperta (owner GO, fino ~08:00–09:00 CET 23/12)

**Allocation vincolo (owner, 2026-12-22 sera; temporaneo, non modifica
l'infrastruttura):** dgx1 (`ssh dgx`) dedicata UPB; dgx2 (`ssh dgx2`)
riservata al progetto indipendente Pocket Duplex — solo consultazione
leggera (file/hash/trasferimenti), nessun training/generazione/scoring
UPB, nessuna modifica a code/processi/ambienti dgx2. Verificato
20:28Z: nessuna entry UPB PENDING/RUNNING sulla standalone dgx2
(861 PASS terminali + 1 HELD storico); gli orfani python inline
(PID 824732/1223332) sono stati fermati su GO owner esplicito
prima di questa finestra. Budget iniziale finestra: **202.099/380**
(guard dgx, 20:28Z).
- **Progresso 22/12 sera (CET)**: consulto Neon High completato e
  riconciliato (`reviews/20261222_neon_h1/`). Phase-0 clock audit:
  bounds items.jsonl su dump generati, disallineati vs GT (mediana pt
  −0.96 s) → §66 Tend_GT-anchored + §67 H1 preregistrati. Wiring stretch
  in `tf_eos.py` (sha feb16eab, deploy dgx1 only; dgx2 non aggiornata —
  asimmetria registrata, da chiudere alla prossima finestra dgx2):
  review indipendente PASS WITH FINDINGS, F1/F6–F9 fixati (87 test).
  `items_gt` pv/pt verificati 124/124 vs audit Phase-0. Smoke §66
  FREEZE_TRUNC pt in esecuzione su dgx1 (keeper standalone riavviato
  20:43Z dopo scadenza naturale; heartbeat fermo alle 13:59Z).
  H1 Phase-0 completo: census pool live (donor trail med 0.13 s vs
  replay code lunghe; flips estimator 3.6% donor / 32.8% replay),
  trim sb-build deterministica (dose replay −1.62%), gate
  terminal-phone 0/89 violazioni misurate ma cieco su AR/q e PT-nasali
  (abstention 67%/75%) → emendamento §67: donor verbatim R1, replay
  trimmed. Receipt `phase0/PHASE0_H1_RECEIPT.md`. Entry H1T01
  generata, in coda dopo le celle §66.
- **Risultati notte 22/12 (dgx1, budget 202.099→205.172/380, +3.07 h)**:
  §66 Q2 completo (pv+pt, identità pre-insert esatta ovunque):
  inserzioni spostano il firing di esattamente K; freeze-trunc spara
  sul clock originale ma con logit EOS deprimessi (Δk3 ≈ −2) →
  meccanismo misto timer+progresso, timer puro rigettato;
  `Q2_FINAL_RECEIPT.md`, ledger S66-01/02. Incidente freeze-trunc
  (tail<=K crash) fixato con StretchTailRefusal (reviewed, deploy
  2f2fcdaf), retry 104 stretched/96 refused.
  H1 screen (§67): train COMPLETE (queue INCONCLUSIVE = mio expect
  count 1 vs 2 checkpoint), EOS readout **INCONCLUSIVE** (PV late
  Δ=0.000, PT premature +0.065) → nessuna continuazione a 3000,
  nessuna promozione; `H1_EOS_READOUT_RECEIPT.md`, ledger S67-01.
  Track C A2 (§68): **SUPPORTED-directional** (C1 mediana +3.384 vs
  gap +3.430, S +2.954 CI>0, dose monotona, C9 esatta) contro A3-A1
  INCONCLUSIVE sulle stesse coppie; runner sbloccato per A2-steering
  (reviewed, dgx1 9237dea2; dgx2 NON aggiornata — asimmetria da
  chiudere); `A2_READOUT_RECEIPT.md`, ledger S68-01 (ledger 443).
  dgx2: zero entry UPB attive per tutta la finestra (solo letture/
  trasferimenti captures+pool R1 per analisi CPU); resta libera
  per Pocket Duplex. NON verificato: retention duals e AR/q recall
  H1 (non dovuti: gate EOS non positivo), propagazione acustica A2,
  generalizzazione composizionale.
- **Continuazione autonomia 2026-12-23 (~04:10Z, owner GO §66–68 ripresa)**:
  keeper dgx1 rinnovato 04:11Z (8 h). §69 acoustic leg (lv60 CTC contrastivo):
  coverage 8/15, calibrazione anchor FAILED (0/8 positive) → leg
  **INCONCLUSIVE-measurer** sotto regola locked; §69b fallback eseguito:
  held-out real AUC **0.529**, coverage 4/15 → leg resta INCONCLUSIVE-
  measurer, §70 NON parte; receipt `ACOUSTIC_LEG_RECEIPT.md`, ledger
  S69-01. §69c sweep eseguito: nessun front-end calibra (AUC max 0.579;
  collasso span CTC mediana 1 frame) → leg resta INCONCLUSIVE-measurer,
  ledger S69-03; candidato successivo = A/B umano cieco (labelling owner
  pendente). Consulto Neon #2 riconciliato:
  corrigendum §66 (ledger S69-02), regola NEGATIVE corretta, §70 su
  speech reale 3a lingua. §71 (DELETE_ABS D=25 fissa, FREEZE50/FTRUNC50,
  dump pv11 D3A3000) implementato in tf_eos (deploy dgx1 sha 9a722d1a3174c42c;
  dgx2 NON aggiornata per allocazione), test 108 passed, review indipendente
  in corso (risultati PROVISIONAL fino a esito). Primo dispatch §71:
  WORKER_EXCEPTION su tutte e 7 le entry (graffe singole vs interpolate del
  worker), zero GPU-h spesi; entry rigenerate con graffe raddoppiate,
  simulate localmente, requeued sotto lock (`requeue_s71.py`):
  pvdeleteabs RUNNING 04:13Z. Review indipendente tf71: nessun difetto
  bloccante (2 mutant chiusi con test). §71b (TRUNC_ONLY + RATE_SLOW,
  tf_eos staged dgx1 sha f817653e, albero deployed intatto a chain in
  corso) accodato dietro la chain §71; review §71b in corso. Commit
  852e1ce0, e75562c0, bcd0b48a. dgx2 intatta (zero entry UPB attive).
  NON verificato: readout §71/§71b, esito sweep §69c, review §71b,
  budget aggiornato (rileggere guard a fine finestra).
- **Aggiornamento 06:45Z**: §71 readout completo (receipt S71: FREEZE50
  +50 esatto; DELETE_ABS non convergente, famiglia DELETE ritirata).
  Dump pv11/pt11 PASS. Primo tentativo §71b FAILED x4: copia staged di
  tf_eos senza `eos_replay.py` sibling (import crash pre-trace, ~0.9 GPU-h
  spesi); artefatti spostati in `*.failed-attempt1-stagingimport`.
  tf_eos f817653e deployato nel tree deployed (worker idle), entry
  ripuntate e riaccodate: pvtrunc RUNNING 06:43Z. Part A in esecuzione
  CPU (decomp pv→pt). NON verificato: readout §71b, trigger Part A,
  budget finale.
- **Chiusura finestra 07:37Z**: §71b retry PASS ×4. RATE_SLOW: firing a
  completamento warp (d_manip 0, entrambi i panel) → timer puro rigettato
  senza confound da discontinuità. TRUNC_ONLY: soppressione oltre
  Tend_orig (d_orig +61/+47, dk3 ≈ −10) → anche progress×silence puro
  rigettato. Lettura congiunta: EOS = rilevatore di completamento del
  piano di contenuto × fine acustica, con soppressione da contenuto
  mancante; famiglia DELETE ritirata (derailment a ogni D); H8-lite resta
  esclusa, H1 non riaperto. Part A: trigger architetturale NON valutabile
  (allineatore lv60 certifica complete 0/23 stop on-time →
  INCONCLUSIVE-measurer). Receipt `S71_READOUT_RECEIPT.md` +
  `S71B_READOUT_RECEIPT.md`, ledger S71-01. Budget guard COMPLETE:
  **207.654/380** (finestra +5.556 h, inclusi ~0.9 h del tentativo §71b
  fallito). dgx2: zero entry UPB attive a fine finestra (solo letture).
  NON verificato: variabile interna del piano (serve intervento
  rappresentazionale), A/B umano §69 (labelling owner pendente),
  deploy tf_eos su dgx2 (allocazione Pocket Duplex; asimmetria aperta).
- **Finestra Mac-only 2026-12-23 (owner fuori casa; zero SSH/DGX)**:
  dossier `reviews/20261223_mac_research/` + Neon #3
  (`reviews/20261223_neon3/`). Finding critico: **bug di encoding stati
  Viterbi** nei consumatori §69-family (`s == 2j+1` vs convenzione
  phone-index di STIT, pin 8b9631f verificato): fix locale + regression
  test (12 passed), ledger S69-04 — verdetti §69/69b/69c restano
  no-claim ma ragioni superseded; trigger Part A INVALID (rerun
  calibrato dovuto); §68 intatto. NeuTTS Mini 1 auditato: FSM eventi
  START/DUR/END con done-counter (piano simbolico mai verificato
  acusticamente; licenza incompatibile — solo idee). Pocket Duplex
  cross-project: nessun tracker importabile; importabili protocolli
  di misura (masked scoring, K-surrender, eval contract). Roadmap
  P0–P4 per il ritorno DGX: D0/D1 measurer recovery, autopsia Part A
  calibrata + oracle EOS-suppression, head scan prefix-attention;
  HOLD su nuovi meccanismi finché le diagnostiche non parlano.
  NON verificato: identità deployed DGX del bug (D0 stasera), pack
  A/B reale (wav su DGX), coverage words[] nei pool correnti.

## NOTTE 2026-12-22 (finestra autonoma Muse Code; EOS TF §64 + Track C A3)

- **Budget: 200.207/380 GPU-h** (guard riletti 06:26Z, entrambi concordi;
  spesa finestra +1.32 GPU-h: TF 6 entry + A3 batch 12 entry). Code vuote
  a inizio e a fine finestra; keeper cron live su entrambi (worker
  ripresi ai round 06:00Z dopo scadenza naturale 04:16/04:28Z).
- **EOS E6 CPU COMPLETO** (`reviews/20261222_e6/`): nessun segnale lineare
  generalizzabile di contenuto rimanente in z oltre elapsed+lunghezza
  (partial dR2 <= 0 in 5/6 celle; D3A3000 negativo significativo su entrambi
  i panel); head EOS ortogonale a tutte le direzioni di progresso; nessun
  drift pre-cutoff; stop ~0.2*Tend + 0.5*Lsym (compressione di durata).
  Supporta H4 > H2 (Neon EOS review in `reviews/20261222_neon_eosmech/`).
- **§64 TF counterfactual ESEGUITO (v1)**: `tf_eos.py` (hook input_linear,
  GT latents, EOS silenziato; arming FIFO con replica choose_rows +
  assign_prompts, verifica fail-closed nome/traces). D3A3000 pt giudicati:
  good 5/early 7/late 22; PAR23 pt: 4/7/23 (free-run D3A: 25/7/1).
  stop-gt_len median 0 (crossing reale 34/34 verificato); logit spike-like.
  Early TF==free-run su 6/7 item (locus intrinseco). Neon H8 consult:
  HOLD H8; TF v2 naive non discriminante (causalita') — serve disegno
  differenziale Tend vs 0.5*Tend + continuazione silenzio, entrambi i
  panel (sec.64b SUPERSEDATO lato disegno, emendamento dovuto).
  Audit H1 (STIT, n=300+300): replay trail p90 1.0s (17% >0.6s; hi med
  0.74s) vs donor AR p90 0.15s (0% >0.6s), lead AR med 0.66s vs replay
  0.08s. TF pv COMPLETO su entrambi gli arm (giudicati 90): D3A
  good 15/early 12/late 63, PAR 14/12/64 (free-run D3A pv: 36/12/39):
  stesso firing all'audio-end, profili arm quasi identici. Smoke v2 trim
  pt11v2 COMPLETE con conteggi identici a v1 (5/7/22), come da causalita'
  Neon: descrittivo, non discriminante. Disco: dgx 506G, dgx2 652G liberi.
- **TF v3 (§64c) ESEGUITO — branch A1**: batch 8 celle COMPLETE
  (D3A3000 pt/pv x f1.0/f0.5 su dgx, PAR23 idem su dgx2). Paired
  (clipati esclusi: pt 6/34, pv 13/90): firing Tend+silenzio pv
  51%/48% vs controllo 0.5Tend 1% (discordanti 38v0/36v0, p~1e-11);
  pt 32%/36% vs 7% (9v2/10v2, p .065/.039, caveat: 2 item/arm
  firing solo al controllo); Dl(k) CI escludono 0 in 12/12
  combinazioni. Branch preregistrato **A1** (risposta contingente
  al completamento): **H8-lite NON corre**; prossimi = H1
  (trim pool ai speech bounds STIT) + calibrazione free-run vs TF.
  Audit `_eos_loss`: nessuna label persa (slot EOS terminale nel
  collate). Dettagli: `reviews/20261222_tfsmoke/TF_V3_ANALYSIS.md`.
  Budget finale batch 202.099/380 (entrambi i guard, 08:27Z).
  **Code vuote a fine batch**: prossimo passo = decisione H1
  (trim dei pool di training ai speech bounds STIT, prereg owed)
  + calibrazione free-run vs TF; nessun training accodato senza
  quella decisione preregistrata (idle con blocker scritto).
- **Track C A3**: decisioni coordinator BLOCCATE (minimale Neon-faithful
  LOPO steering L12, coordinate simbolo, soglie sec.8 design, sec.65).
  Machinery + review OpenCode PASS WITH FINDINGS (`20261222_a3review/`):
  fix F2/F4/F5 committati (`868d9d19`, 193 test); builder delta committato
  (`01def9f5`) ed eseguito su dgx2 (15/15 pair, 0 rifiuti, L12k1/L0k1/
  L12k2); readout+decide committati (`77cfb17d`, 74 test). Smoke C9 PASS
  (bit-equality 15/15 vs clean Gate-0b). **Batch A3 COMPLETO: 11/11 entry
  PASS su dgx2** (capture solo li'). **Readout ESEGUITO 2026-12-22
  (ripresa post-crash tmux): verdetto INCONCLUSIVE**
  (`c1_median_below_25pct_of_clean_gap`): C1 mediana +0.212 vs gap
  pulito +3.43 (floor 0.857), CI contiene 0; C9 esatto 0; C3/C12
  descrittivi > C1 (ipotesi non testate). Exporter localizzato in repo
  (`reviews/20261218_ptnasal/`) e su dgx2 in /tmp/ptpatch_read +
  /tmp/ptnasal18 (hash identici, deploy simmetrico su dgx); finding
  ledger S65-01 (439, consistente). Dettagli:
  `reviews/20261222_a3impl/A3_READOUT_RECEIPT.md`.
- Deliverable v3 invariati (PDF + gallery in Downloads; verifica browser
  Chromium 131 passata, sandbox headless impossibile — limite documentato).

## NOTTE 2026-12-21 (finestra autonoma Muse Code; E4 + Track C prefill + deliverable)

- **Budget: 196.0/380 GPU-h** (guard riletto 20:28Z, entry-wall incl. margine peer 0.5). Nessun reset.
- **E4 chain RUNNING su dgx** (keeper fino ~04:28Z, watcher sessione 1229): train E4
  duration-weighted PT replay seed23@3000 + 6 panel + EOS dump pv/pt@3000; cella §62 seed11
  (GEN+SCORE); gens caps PV47S{53,59,61,67,71}×5 per caps8 su D3a@3000. Harvest a terminale:
  readout PT premature (primario), PV late, AR q probe, caps8_count. Giudizio E4 vs D3a frozen:
  PT premature-stop come endpoint primario, q/retention come guardrail.
- **Track C prefill COMPLETO lato codice** (commits `0b95c4d1` capture `--prefill-capture`,
  `f7256339` runner anchored prefill; 248 test pure verdi). Deploy su dgx2 (idle) verificato
  SHA-256; su dgx attende idle (simmetria). Review indipendente OpenCode RUNNING (subagent
  `reviews/20261221_trackc_review/`). Smoke accodato su dgx2 (watcher 1401):
  PREFILL-CAPTURE-SMOKE-1 → PATCH-SMOKE-A0 (falsificatore bit-identity α=0) + A1.
  Primo smoke: capture rifiutata fail-closed (geometria parola vs simbolo CPE,
  26 vs 132) — fix coordinate simbolo in `f7a120ed`, smoke ri-accodato come R1
  (`reviews/20261221_trackc_smoke/SMOKE_DIAGNOSIS.md`).
  Review indipendente: round-1 FAIL -> fix F1/F2/F3/F5/F7 (`4fd0e668`) ->
  ri-review PASS WITH FINDINGS (254 test su export pulito); residui F7/F9
  chiusi in `ac2f5815` (255 test). Smoke R3/L23: identità α=0 byte-identica
  alla generazione capture (falsificatore superato end-to-end), applicazione
  registrata a posizione assoluta 159; α=1 identico = sito finale nullo per
  costruzione (confondimento KV/final-layer misurato). Smoke R4/L12 accodato
  (watcher 1501) per il test di portata a monte.
- **Deliverable A — PDF overview v3**: `~/Downloads/UPB_project_overview_v3.pdf` (20pp,
  verificato visivamente; generatore+receipt in `reviews/20261221_overview_v3/`, commit `43b70965`).
- **Deliverable B — gallery v3**: prima copia in `~/Downloads/UPB_listening_gallery_v3.zip`
  (100 card, SHA `54123085…bbbf3` verificato) + dir estratta. Rebuild followup RUNNING:
  relayati bracci SEQ62D3B23R1/B3B23R1/PARENT11/R1_11 + 345 ref umane (ar CC0, de/es MLS;
  PT assenti per licenza non registrata — marcate missing, mai inventate).
- **Subagent paralleli**: capability matrix (`reviews/20261221_capability_matrix/`),
  duplex recheck (`reviews/20261221_duplex_recheck/REPORT_NIGHT2.md`).
- **E4 HARVEST CHIUSO (22:50Z)**: readout corretto tutti i gate duali PASS;
  probe AR q|k .556 identico a D3a; §62 seed11 replica PASS su entrambi gli
  stimandi (recall .521/.547, CI975 esclude 0); caps8 D3a standard PASS,
  8-seed 2.26% FAIL vs <=2.0%. Endpoint EOS primario NON soddisfatto:
  premature PT 0.238 vs 0.280 (rumore) — E4 non adottato, promotion HALTED.
  Dettagli §63 SUPERVISED_TRACK + reviews/20261221_e4harvest/E4_REPORT.md.
- **Track C Gate-0 completo**: Gate-0a PTACQ INCONCLUSIVE (strumento);
  Gate-0b TRIM25P regola di localizzazione soddisfatta a L12 con entrambi
  i falsificatori (distant +0.04, wrong-modifier -0.36 vs A1 +1.15), stato
  diagnostico-provisorio. Prossimo: design A3 leave-one-pair-out.
- **Budget finale finestra: 198.9/380** (guard riletto 22:51Z su entrambi i
  worker, concordi; ~2.9 GPU-h spesi nella finestra). Deploy simmetrico
  prefill completato su dgx (hash verificati); code vuote su entrambi,
  keeper in scadenza ~04:28Z senza pendenti (idle corretto: blocker =
  decisioni owner su priorità EOS-trajectory vs A3, gate verdi assenti).
- **Blocker/next**: EOS trajectory-level (target-end-truth/duration
  supervision condizionati unfired; meccanismi temporali alternativi con
  Neon); A3 Track C; HF update NON proposto (gate EOS/caps8 non verdi —
  serve tuo GO esplicito comunque). M1 labeling resta in attesa tua.

## AGENT MIGRATION + §60 RUNNING — 2026-12-20 (Muse Code native takes over from OpenCode; same objectives, gates, budget)

- **Budget reconciled: 184.43/380 GPU-h entry-wall** (dgx R10 36.750 + SA 65.130; dgx2 R10 31.410 + SA 51.138).
  The 116.3 night figure was SA-only and omitted the R10 lanes (68.16 h). Receipt:
  `reviews/20261220_budget/RECONCILIATION.md`. Peer snapshots refreshed (were 16–18 h stale).
- **§58/§59 closed diagnostic-only; promotion halted.** B3b 2000-natural is the best Arabic arm
  (PT dual PASS improved, AR PER 0.2588, q 0.370 near-miss failing recall-point/CI-lo, ʕ retained)
  but §60 is not licensed until the replicate + EOS/caps land. Enrichment and PT-boost lines closed.
- **§60 endpoint JUDGED (2026-12-20 night):** R1 seed-11 replicate MET the tree criterion
  (PT dual PASS, q .352/AUC .852, ʕ retained) — two seeds agree, dose line real, promotion still
  halted (q form incomplete). Curve: run1 saved only {500,2000} (`--save-every` is a step LIST);
  C500 probe q .074. **RUNNING (watchers active):** R1B lean retrain on dgx (correct list,
  curve 500–2000 + PT/AR@2000), then scaled TRIM25P falsifier 26 cells (tool deployed symmetric
  sha `7b04fc19…`). B3b EOS done: PV late .360 / PT premature .304 / caps8 2.26% (§61.3 not fired).
  Grad probe done: ALLOCATION. Falsifier-1 (PTACQ): INCONCLUSIVE instrument.
- **Neon #15 adopted** (`reviews/20261220_neon15/RECONCILIATION.md`): unblock mismatched-donor
  falsifier first (tool change in progress locally, NOT deployed/reviewed yet), then shared-prefix +
  span-only Track C; EOS target-end-truth (both acquisition and PV replay targets) is the primary
  source-prevention test after CPU analyses; Q5 gradient probe before any replay change.
- **EOS CPU done (0 GPU-h, `reviews/20261220_eos_cpu/EOS_CPU.md`):** no bias shift in [−4,+4] cures PV
  late (≥23% everywhere; post-speech logits ≪ threshold−4) — bias-only cure falsified on these dumps.
  PV late items persist 74–79% parent→child (inherited); PT early-stop is training-modulated.
- **Q5 audit done (`reviews/20261220_neon15/Q5_AUDIT.md`):** PT erosion diffuse (top-5 share
  0.26–0.45), led by ɐ/ʊ/ɨ vowel drift; boosted arms double it; PT replay = 196 rows / 28 speakers /
  2,853 s (≈4 draws per unique row at B3 recipe).
- **Ledger 430 findings** (+S58-01 wrong-step entries, S58-02 asymmetric staging, S59-01 seed-glob;
  all PATCHED). Blockers: none for running chains. M1 owner labelling stays excluded (fixture ready).
- **Next:** R1B curve slope → §61.4 dose-extension decision (3000 steps + context-expanded PT
  replay companion per grad-probe ALLOCATION branch); TRIM25P falsifier readout vs matched sweep;
  R1/R1B EOS dumps on dgx after FT batch (PT-premature dose-vs-seed question). §61 preregistered
  in SUPERVISED_TRACK §61. Ledger owed: save-every-list builder defect + result.json naming defect.

## §61 EXECUTION + §62 PREREG — 2026-12-20T23:55Z (overnight window, Muse Code native)

- **Budget rimisurato: 188.5/380** (guard end-to-end da dgx 23:41Z, incl. 0.5 peer margin;
  entry-wall 187.98). Nessun reset, nessun guard toccato.
- **D3a/D3b RUNNING in parallelo:** D3a (3000-step natural, seed23, LR costante misurata)
  su dgx da ~23:34Z; D3b (stesso + PT replay context-expanded: 196 righe, 52 speaker
  two-token, secondi ×1.024, eval-disjoint) su dgx2 da 23:39Z. Watcher attivi su entrambi.
  Coppia matched per Neon #16; promotion resta HALTED.
- **Incidenti D3B-01..03** (receipt `reviews/20261220_s61prep/INCIDENT_D3B_ENQUEUE.md`):
  append al file queue sbagliato su dgx2; `mkdir -p` che fa rifiutare eos_dump (rc6,
  fail-closed — retry R1B accodati su dgx, dump D3A-C1000/2000/3000 da ritentare
  all'harvest); `grad_probe3.py` in `upbn/` fa rifiutare il ledger gate r8 — modulo
  preservato byte-identical fuori dal checkout (`staging-step4/held-from-checkout/`),
  nessun gate modificato. Costo GPU degli incidenti ≈ 0.
- **Track C v2 alignment: NON disponibile nelle capture esistenti** (verificato:
  `segments` è un conteggio, nessuna mappa token→step; receipt
  `reviews/20261220_trackc/ALIGNMENT_VERIFICATION.md`). Route A (span su posizioni
  token nel prefix, esatta) vs route B (alignment derivato da audio) → consulto Neon
  prima di qualsiasi implementazione.
- **§62 preregistrato** (SUPERVISED_TRACK §62): enlarged q panel n≥150 (oggi 54 item /
  24 speaker), soglie §59 invariate, confronti primari D3a-vs-B3b (dose) e
  D3b-vs-D3a (contesto); manifest hash-frozen prima di ogni generazione §62.
- **Next:** harvest D3a/D3b (panels, curve probe C500–3000, EOS diagnose
  1000/2000/3000 + retry dump, giudizio dose falsifier: plateau ≤+.02 recall e
  AUC ≤.87 chiude la linea dose); consulto Neon su Track C route A/B e §62 panel;
  findings ledger S62-01..03 owed.

## §61/§62 OUTCOME — 2026-12-21T03:30Z (overnight window closed)

- **Budget: 194.5/380** (guard end-to-end 03:21Z, incl. margine peer).
- **Dose reale e confermata:** curve q in salita fino a 3000 su entrambi
  i bracci (falsifier plateau NON scattato); §62 enlarged panel
  (213 marked/81 speaker): D3a@3000 rec .446 ΔCI-lo +.338, D3b@3000
  .502/+.386 — q-form PASS full+extension per entrambi; dose primario
  +.103 CI975 esclude 0; contesto +.056 CI975 include 0 →
  INCONCLUSIVO, tie-break Neon = ricetta più semplice (D3a).
  Dettagli: `reviews/20261220_s61prep/D3_REPORT.md`.
- **EOS: patologia a tutte le dosi** (PV late .42–.47 ereditata;
  PT premature .24–.32 già a 1000 step). Gate EOS pulito FALLITO →
  promotion resta HALTED; per branching §59: EOS mechanism track,
  ricetta AR congelata a D3a-3000-natural. Diagnose receipt in
  `reviews/20261220_s61prep/eosdiag_*`.
- **Difetto S62-04:** endpoint GEN clonati da B3b puntavano a
  checkpoint_002000 (token byte-identical alla cella C2000);
  corretti e rigenerati @3000 veri. Ledger 436 finding.
- **Seed11@3000 replica COMPLETE (04:53Z):** panels PASS (AR .2645,
  PT dual −.0082); q rec .593, Δ vs ARFS0 +.537 CI-lo +.364, AUC .913 —
  q-form PASS on seed 11 too (54-panel). Gate 1 (2-seed q+PT) evidence
  complete at 3000 on the 54-panel; §62 seed11 cell NOT generated
  (recorded limit). EOS E1–E3: premature-stop locus = backbone state
  trajectory (head-swap zero effect), concentrated on long items;
  E4 duration-weighted prevention design is the next GPU decision.
  Budget finale finestra: **196.0/380** (guard). Code vuote su
  entrambi i worker; keeper scadono 06:00Z senza lavoro pendente.
- **Next:** harvest seed11@3000 (gate due seed); design EOS-mechanism
  (target-end-truth resta non-fired; alternative da Neon);
  Track C A1 implementation (capture prefill + hook + review/smoke);
  capability matrix + spec review per eventuale promotion design.

## COORDINATOR TAKEOVER — 2026-12-15 (owner GO; P0–P3 in `reviews/20261215_research/` receipts)

- **Roles/process:** coordinator now executes directly; Neon High only for major scientific decisions; Luna is a
  specialist reserve. Symmetric deployment rule committed in `AGENTS.md` §11 (`ee3e1918`): identical code/deps/
  config/STIT on both DGX, verified by hashes + env fingerprint, never updated under an active process;
  environments identical, tasks partitioned (no duplicated experiments). Known asymmetry: dgx2 lacks
  `cleanenv.matched` and the rev3 release staging tree (dgx only) — deploy there before assigning any task that
  needs them. `preserve_score.sh`, `paired_recognition.py` (HEAD `d34bebee…`), A1-check and queue-add scripts
  are mirrored with equal SHA on both workers.
- **Budget live at takeover:** 116.79 GPU-h used under the then-180 cap; the owner-authorised +200 phase
  envelope was then recorded in both workers' guard files (ceiling 380, soft checkpoint 180, backups kept):
  guard-confirmed 116.935 used / 263.065 remaining, identical on both workers. See "Budget rule" below. R0 accounting has two records:
  entry-realised 4.2 GPU-h across both queues vs the declared charge 4.8 + R0R5 1.8 = 6.6/7.0; the parent
  baseline below (+0.6) was ordered by the owner's P3 completion instruction. No further R0 GPU spend without
  re-reading the guard. Global ceiling unchanged; no new training authorised.
- **French curve now complete (500 scored at zero GPU-h):** smoke4-500 audio was already valid (provenance =
  prelock hashes); scoring only. Corpus PER vs real floor 0.178: FX3 500/2k/4k = 0.104/0.109/0.144,
  FX3b = 0.105/0.109/0.143. Paired per-sentence (STIT v3, 100 units): 2k−500 = +0.0075 [+0.0073 seed b], CI
  includes 0 both seeds; 4k−500 = +0.0561/+0.0717, CI entirely positive both seeds. Receipts on workers:
  `readout-input-r0r5/paired_fr500_dgx{,2}.json`. Economical operating point is 500–2k steps; 4k plain
  exposure degrades. Parent retention still pending (below).
- **Parent baseline running (R0P7, dgx):** first attempt R0P6 failed closed on encoder contract — W2-HYBRID was
  trained under `16ceef2` (source `6e078808…`), FX/K0 continuations under `e58f996` (`e01aa348…`): encoder pin
  is per-checkpoint. R0P7 re-queued with `16ceef2` (FR gen started 13:31 UTC on dgx): `SA-R0P7-DGX-FR-W2-8000`
  + dependent SCORE, then the KAB pair. RAW state verified present in checkpoints (`model` + `ema` keys, mmap
  check on FX3-500); the parent RAW French cell is queued on dgx2 in parallel (`SA-R0P7-DGX2-FR-W2RAW-8000`,
  peer checkpoint, hash `0eedf70c…`, deployed scripts verified identical to HEAD on both workers).
  **Retention readout (PROVISIONAL, receipt `R0_PARENT_RETENTION_20261215.md`):** parent FR PER 0.351 vs FX3
  500/2k/4k 0.104/0.109/0.144 (paired Δ500−parent −0.247, CI [−0.262,−0.232]); parent RAW FR 0.368, cap 6/100;
  Kabyle parent q 0.121 [0.029,0.242] / k-FA 0.024 vs K0L/K0Lb q 0.576 / FA 0.000–0.024 (33 q / 41 k tokens).
  Queue SCORE entries for R0P7 did not execute (dependency BLOCKED / worker exception); scoring was completed
  manually with the same validated wrappers — no generation repeated. (Root cause found later: the R0P7
  SCORE entries still depended on the failed R0P6 generations — coordinator entry bug, patched in the queue
  with backup; the worker's BLOCKED was correct.)
- **Kabyle 4k cells queued (R0P8):** K0X@4000 on dgx2 and K0Xb@4000 on dgx, EMA, frozen Kabyle panel
  manifests (K0L/K0Lb SHA `2b27382d…`), GEN→SCORE interleaved, RUNNING at patch time. Readout pending;
  K0X/K0Xb remain diagnostics, not promoted parents. K0X@4000 blocker resolved on paper: use the frozen
  Kabyle panel manifest (K0L = K0Lb, SHA `2b27382d…`) instead of historical K0X manifests; queue only after
  parent readout + budget decision.
- **MIT discrepancy closed:** 612 unsafe was the v45a derivation (old Yoruba table, R3 audit 05:51); 381 unsafe
  is sidecar-v2 (09:31, Yoruba v2 `54611ac8…`). Delta is entirely Yoruba (461→230); sw 32 / xh 119 unchanged.
  Streaming recount + audit rerun on sidecar-v2 (`062219a0…`) agree: 3,681 clean / 23 transform / 381 unsafe /
  2 alignment / 7,325 no-table. `table_lineage_verified: false` in the v2 REPORT — rows stay
  `CANDIDATE_RULE_EXECUTION_CLEAN`, not MIT-verified. Receipt:
  `reviews/20261215_research/MIT_COUNT_RECONCILIATION_20261215.md`.
- **A1 MIT serving PASS + G1.1 PUBLISHED on HF `main` (2026-12-15):** A1 12/12 strict-IPA renders (6 MIT
  rows × HIST/MIT), 0 unknown, 0 cap, 4/6 frame-equal; G1/A0 earlier 32/32, 12/12. Owner listening suggests
  equivalence — hypothesis, not measurement; clicks are invisible to the CTC recogniser, so Xhosa needs
  acoustic checks. Per owner consolidation instruction, the separate evidence bundle was superseded by the
  official **G1.1 release at the root of HF `main`**: rev3 A0/A1 weights unchanged (hashes identical), MIT
  tables `sw/xh/yo` in `frontend/` with lineage receipt (origin MIT/clean-room + repo-written, hashes pinned,
  two-build byte-identical derivation — `table_lineage_verified` resolved by coordinator verification, acoustic
  validation still open and stated), explicit eSpeak routes for cs/en/hi/it, updated main README (two distinct
  lines, direct tag links, sources/licences/limits), `SHA256SUMS` generated last over the final tree (26 files,
  remote hash `b84ad7fe…` verified identical post-upload; tags `v0.1.0`/`v0.2.0-preview.1`/`rev3` untouched).
  Upload ran from dgx with the write token injected from `~/.hf_token.rw` (path/procedure in `AGENTS.md`;
  value never copied). The earlier `releases/mit-inference-compat-20261215/` evidence folder in git is retained
  as the pre-consolidation receipt set.
- **STIT inventory done at the pin (`8b9631f…`):** loudness/level, silence bounds, EOS, ASR/IPA, identity
  calibration, paired stats, QC and scan already exist (`audio.level_stats`, `acoustic`, `prompt_quality`,
  `speech_bounds`, `eos_margin`, `recognition`, `identity.calibrate`). Gaps: no speaker-embedding evaluator;
  no HTML/ZIP pack writer (UPB builders own packs). Receipt:
  `reviews/20261215_research/STIT_INVENTORY_20261215.md`. No new loudness code commissioned.
- **Owner hypotheses recorded (unverified):** Swahili possible initial-segment error; Xhosa possibly missing
  clicks; Italian prosody improvement; EOS mechanisms. None is a diagnosis; each needs its discriminating check
  (acoustic inspection / calibrated cells) before any claim.
- **Gate-0 readout complete (2026-12-15, PROVISIONAL):** RAW French ≈ EMA ≤2k, RAW worse at 4k (FX3 Δ
  +0.039 sign p≈1.7e-5; FX3b-2k Δ +0.0135 CI>0) → overexposure in weights, EMA lag secondary. Parent-panel
  retention (seed 29, 12 units/lang): FX3-500 calibrated Δ −0.0094 CI [−0.0226,+0.0030] intact; FX3-4k
  +0.0207 CI [+0.0066,+0.0340] outside the +0.015 bound; K0L-2k PER intact but caps 20 vs parent 10. Kabyle
  4k (R0P8, frozen panels): K0X q 0.848 [0.727,0.968] FA 0.000; K0Xb q 0.727 [0.576,0.879] FA 0.049 (33 q /
  41 k tokens) — consolidation unlike French. Gate-0 SCORE queue entries died on a coordinator template bug
  (unescaped braces vs worker `{run_dir}` formatting → WORKER_EXCEPTION, empty run dirs); all scoring was
  completed manually with the same validated wrappers, no generation repeated. B1 Arm-B LR-swap trigger
  evaluated: does NOT fire (retention clause fails), BAL stays identical-LR replay composition.
- **Neon T1 design returned + reconciled (`NEON_T1_DESIGN_20261215.md`, `NEON_T1_RECONCILIATION_20261215.md`):**
  verdict CONDITIONALLY READY FOR GATE-0 → B1. **Gate-0 is queued** on both workers (2.7 GPU-h estimates):
  FX3/FX3b RAW 500/2k/4k French gen+score, parent-panel EMA retention (W2, FX3-500/2k/4k, FX3b-500, K0L-2k).
  CPU forensics done (see retention receipt addendum): generations run *faster* than real speech, RMS drifts up
  with exposure, parent trail 1.09 s improves to 0.58–0.82 s in continuations. **B1-REPLAY-TITRATION** (≤30 GPU-h:
  CTRL vs BAL-50/50, 2 seeds, to 4k, checkpoints 100–4000 RAW+EMA, equal-steps *and* equal-exposure comparisons,
  Rule-2 French contrasts, per-language retention + EOS gates; NON-PROMOTABLE until FR/KAB upstream receipts
  close) is the adopted next training design — preregister it only on Gate-0 readout; B2 (SEQ-FR-KAB or
  SCHEDULE-EOS-FIX) strictly on B1 trigger. K0X/K0Xb@4000 gens PASS, probe scoring running at patch time.
- **CFG/EOS mechanism track (parallel to B1, no training):** FX3-500 at cfg=1.0 gives PER 0.168 but 54/100
  frame caps (cfg=2: 0.104, 1 cap); decomposition (`CFG1_VS_CFG2_DECOMP_20261215.md`) shows the penalty is
  intrinsic (completed-both subset: del 198 vs 102, sub 424 vs 282, tail insertions ~0 in both) and guided
  EOS logits cross (+0.91) where cond-only capped traces sit at −6.14. Neon High investigation launched
  (bundle `PROMPT_NEON_CFG1_20261215.md`: pinned evaluator generate loop, upstream flow_lm EOS/guidance,
  FX3 config, per-item decomp, R0/R49/A0A1 evidence) — mechanism, decoupled-guidance feasibility and a cheap
  inference-only battery are its questions; preregistration of that battery follows its answer. B1 untouched.
- **B1 Stage-1 TRAINING QUEUED (Neon PASS-WITH-FIXES, fixes applied pre-launch):** Gate-0 readouts + Probe P2
  done (retention receipt); B1 preregistered (`docs/SUPERVISED_TRACK.md` §22 as amended 2026-12-15: mandatory
  FR EMA 4k eval, W2-anchored duration gate, decidable panel_test8 gates, direct BAL−CTRL + split-outcome D1,
  realistic 7.5–8.5 GPU-h Stage-1 budget); 0-GPU-h preflights pass (replay manifest `44005561…` both workers,
  CTRL-3000 xh=145 vs BAL-348/lang, FR overlap 0/0/0, smoke-vs-FX3 config parity, encoder pin `e01aa348…`
  both workers); both 6-step smokes PASS with outputs read. `SA-B1-CTRL11-TRAIN` (dgx) and
  `SA-B1-BAL11-TRAIN` (dgx2) queued, checkpoints 100/250/500/1k/2k/4k; CFG=1 discriminator queued ahead on dgx.
  Reviews: `NEON_B1_PREREG_REVIEW_20261215.md` + `NEON_B1_RECONCILIATION_20261215.md`.
- **D1 DECIDED (2026-12-15, `B1_D1_READOUT_20261215.md`):** replay composition falsified as stabiliser —
  BAL−CTRL ns at 500 (+0.0050) and 4k (+0.0205, BAL point worse); retention @4k FAIL both arms (CTRL +0.020,
  BAL +0.034), caps fail at 500 in both (Δ+9/+6 calibrated vs W2). **Seed-23 skipped** per prereg adaptive
  rule; operating point t\*=500 (100 already passes PER acquisition component). Next branch = **B2-B**
  (cosine LR decay vs CTRL seed-11, §24 completion next; donor-share titration named alternative).
  Split-loss smokes PASS on dgx2 (GPU path validated; parent macro flow W2 0.2540 vs BAL-500 0.2533);
  CFG tomography Stage-1 DONE (`CFG_TOMOGRAPHY_READOUT_20261215.md`): C21 caps 1/28, C12 rescues clean caps
  (7→1 of 8) not high-deletion caps (6/8 remain), TF cond EOS crosses at true end in 64% — hybrid
  direct+indirect mechanism, no serving change. B2-B completion preregistered (§24.1: cosine LR arm vs
  CTRL-11, seed-11 first), smoke queued, Neon validation bundle launched.
- **D2 DECIDED — B2-B falsified at this dose** (`B2B_D2_READOUT_20261215.md`): cosine→0.1 does not
  rescue 4k (FR 4k−500 EMA +0.0292/RAW +0.0329 both CI>0; B2B−CTRL EMA @4k CI crosses 0; PV4000 macro
  FAIL +0.0239). Seed-23 not run; CTRL@2k conditional not triggered (both falsified clauses fire).
  Split-loss CTRL chain mirrors BAL (500 preserved, 4k memorisation — arm-independent, exposure-driven).
  **Next actions in order:** (1) CFG Stage-2 coupled arms READ OUT — all FAIL §23 acceptance
  (`CFG_STAGE2_READOUT_20261215.md`): 1.35 caps 10 + ΔPER CI-upper +0.025; 1.60 caps 3 (PER passes);
  FX3-4k@1.5 falsifier negative (ΔPER ns, caps 5). Stop coupled sweeps per §23. Remaining Stage-2 arm =
  decoupled (1.5,2) READ OUT: C15E2 caps 1/100 PASS but ΔPER CI-upper +0.0161 and tail-del +8 FAIL
  §23 (`CFG_STAGE2_READOUT_20261215.md` addendum) — Stage-2 complete, no arm passes, Stage-3 not reached.
  §26 AMENDED per Neon FAIL-as-written + A0 (`E1_STAGE_A0_20261216.md`: PV4000 interior-dominated,
  PV500 caps clean-ending shared items, EOS head barely moved vs encoder drift): **Δb scan READ OUT**
  (`E1_DB_SCAN_20261216.md` — threshold −2/−3 monotonically rescues PV500 caps 4→2→1 / 6→3→1 at zero
  PER cost incl. FR guard; logit-level locus supported, no serving change authorised). Next on dgx:
  S1 seam control (CTRL@2k graft) + S2 reverse transplant + cross-trajectory audit (§26.1 F3/F4);
  (1b) entry preflight SHIPPED (`entry_preflight.py` wired into entries.py + worker add_entries.py,
  regression tests per incident, deployed symmetric hash-verified);
  (2) donor-share titration
  §25 B3 AMENDED per Neon PASS-WITH-FIXES F1–F6 (`NEON_B3_RECONCILIATION_20261215.md`): Stage-0
  CTRL@2k evals PASS on dgx (FR EMA 0.1053 clean, RAW 0.1195 already degrading, split-loss
  RETENTION_PRESERVED — `B3_STAGE0_SMOKE_20261215.md`); smoke preflight PASS (2+6 rows/step, zero
  option diffs). **D3 DECIDED — B3 falsified at this dose** (`B3_D3_READOUT_20261215.md`): PV4000
  macro FAIL +0.0250 (identical to CTRL/B2B) while CTRL@2k PV is clean; FR@4k ≈ CTRL@2k (dose-delay);
  RAW 4k−1k degrades; TF memorisation pattern absent at half dose yet free-running PV still fails →
  dose reduction insufficient (step/replay/TF-mismatch/EOS candidates still confounded — causal scope
  corrected 2026-12-16 in the D3 receipt), exposure line STOPPED, seed-23 not run. **Immediate next:** EOS-side
  design as new §26 (training-side EOS calibration / stop-head sensitivity + PV500 caps mechanism —
  PV500 caps fail in every arm, blocking any operating point); dgx idle blocker = §26 design + Neon
  validation, nothing authorised to run there yet. (3) scientific
  infrastructure shipped 2026-12-15 evening (`reviews/20261215_infra/`: capability atlas, transfer matrix,
  acquisition cost, exposure replay, challenge generator incl. prompt_pairs, EOS temporal stress, artifact
  index, activation Δ-analysis; deployed symmetric both workers, hashes verified; real smokes on dgx2:
  artifact index 274 runs, EOS stress on BAL PV500, exposure on B1BAL donor) — remaining GPU diagnostic
  designs there now partly run: codec smoke PASS on dgx (tiered compare shipped), voice-invariance
  first readout descriptive (unseen-speaker ≈ donor; cross-language parent prompts collapse PER —
  confounded, leakage instrument missing; `VOICE_INVARIANCE_FIRST_20261216.md`), activation capture
  runner + routing shipped and VALIDATED (smoke3 11,376 events 0 errors; pairs20 Δ-alignment read:
  encoder Δ preserved+amplified, downstream alignment lost where measurable, n small at depth —
  `D3_CAPTURE_FIRST_20261216.md`; W2 parent captures use null-language conditioning, caveat recorded;
  single-row mode smoke-validated on dgx PV items, 18,672 events 0 errors; measured PV captures
  B3@500+W2 read: cap items show temporal stretching (125 vs 84 frames) with identical normalised
  cursor/final-mass — not cursor stall (`E1_DB_SCAN_20261216.md` routing section)). Next on dgx2:
  patching design (same-checkpoint counterfactuals first); on dgx1: S1/S2 transplant builder + entries.
  Trait-general measurer inventory done (`reviews/20261216_measurers/`): only sibilant
  pharyngealisation approaches calibrated-joint today; nasalization + quantity are the next builds
  (Neon Q7). dgx next GPU: §26.1 S1 seam control + S2 reverse transplant derived-checkpoint entries
  (builder script + one-entry-first reads); dgx idle blocker = that builder + smoke reads;
  (4) identity-calib rescoring of existing PXZS/K0 audio (CPU); (5) R49 E1 fix implementation from the
  subagent design (teacher forcing seed-0 sentinel, cond/uncond EOS, seed 47, per-head attention) with its
  pure tests; (6) dataset profiling rollout (coverage/profile tools on candidate pools from
  `PUBLIC_DATASET_CANDIDATES_20261215.md` + DGX inventory) and MPI objective validation on CPU
  (retrospective ZS1/G1 correlations). Tamil stratification DONE (`TAMIL_B11_STRATIFICATION_20261215.md`):
  empties short+speaker confounded, deconfounding panel is the only next Tamil step.
  Dataset inventory at takeover: G1 pool fully receipted per language (FLEURS train rev pinned; CV/MLS archive
  revisions unrecovered — labelled gaps); FR donor receipt exists on workers (MLS-French CC BY recorded,
  SHA `c9a10496…`); KAB/TA upstream receipts still missing — required before any new training pool becomes
  authoritative (`AGENTS.md`, dataset section).

## AUTONOMY SESSION — 2026-12-16 (owner-authorised unattended interval)

- **Budget guard re-read 07:29 UTC: 127.653 GPU-h used / 252.347 remaining (380 cap),
  identical both workers.** Both queues idle at session start.
- **E1 Stage-A discriminants READ OUT** (`reviews/20261215_research/E1_TRANSPLANT_CROSS_PATCH_RECEIPT_20261216.md`):
  head grafts (S1/S2) and encoder grafts (A2a/A2b) all inert for PV500 caps —
  polarity follows the base checkpoint; S1 seam ≈ 0. Cross-trajectory discrete
  labels saturate (parent broken on own generated trajectories 46/50; criterion
  uncalibrated there) — continuous paired end-margins: child conditional EOS
  logit lower on GT (mean −0.26), parent (−0.75) and child (−0.97) trajectories;
  child acoustics not off-manifold for parent flow. Locus narrowed to backbone
  conditioning path / free-running dynamics; backbone grafts BB0/BB1/BB2 queued dgx.
- **Patching sweep READ OUT (n=1 pair):** α=0 and L23 both directions bit-exact;
  L0–L18 host→mod attenuates `zˤ|z` score +4.34 → +0.61…+1.77 (still marked),
  uniform 49→44-frame shortening (seam confound). Queued dgx2: mod→host L0–L18,
  α=0.5 at L0/L18, multi-pair (15) L6/L18 both directions.
- **Parallel lines:** subagents on codec-D1 calibration prep, speaker-leakage
  instrument, nasalization/quantity panels (reports under `reviews/20261216_*/`);
  Neon High co-investigator bundle on cross-audit reading + §28 EOS training-side
  design candidates. No new training from this session alone: §28 needs
  preregistration + Neon validation before any GPU launch.
- **Backbone locus CONFIRMED ( Pattern 1):** BB0 seam clean (ΔPER +0.0033 ns,
  caps 2 vs 5); BB1/BB2 double dissociation stands. Guided audit: @500 GT
  uncond drift −0.475 (46/50) > cond −0.263, guided ≈ −0.05; @4000 opposite
  sign (+1.8). Generated-trajectory TF cells mismatch-flagged (GT reading only).
- **D1 codec tier QUOTABLE** for sibilant identity leg (cross recall 0.9395,
  ΔFA +0.0107, coverage 1.0); marking leg codec read zˤ 0.893/FA 0.071.
  MP2+MP3 (60/60 pair-cells): MH creation median retained 0.92–0.98, HM L18
  abolition median 0.095 — hybrid re-injection/late-binding, not seam collapse.
- **§28 ANCHOR-EOS implemented + Neon impl-review fixes applied** (no_grad
  calibration, weighted-ratio telemetry, separate calibration file, finite
  guards), λ=0.0012 preregistered from drift scale (addendum in §28), deployed
  symmetric (objective3 `615d5e46…`, acquire3 `232add33…`). Smoke queued dgx;
  arm+evals gated on smoke read. Nasalisation: 3 vowel cells validated
  real-side (AUC 0.96–0.996), œ̃ rejected; codec roundtrip queued dgx2.
  Speaker-leakage tool shipped (Experimental, uncalibrated verdicts only).
  **Trainer revision 7 registered** (v7 beside v6, stage ANCHOR28, gate
  COMPLETE both workers; first arm attempt was gate-refused under R6P and
  requeued as R1 under ANCHOR28 — receipt §8). Arm ANCHOREOS25-11 training
  on dgx; evals queued behind. **Arm readout: PV500 caps NOT rescued at
  λ=0.0012 (10 vs 10), guards clean** — dose-response completed: λ=0.01→4 caps,
  **λ=0.03→1 cap (gate i PASS)**, production XL2K gates (ii)(iii)(iv) PASS
  (receipt §10–11). §28 validated as research arm at the 500-step operating
  point; PV2000 caps 5 (=CTRL) bound longer horizons. **Seed-23 replication
  FAILED (caps 13) — rescue is seed-11 specific (receipt §12); B3-s23 control
  caps also 13, anchor inert at s23 (§13).** XL@4000 macro gate FAIL
  (+0.0285, =B3@4000; FR guard clean) — anchor line closed for retention (§14).
  Nasalisation codec tiers QUOTABLE ×3; speaker-leakage verdicts
  donor/unseen NO_LEAKAGE, parent MIXED. Listening gallery v2 + external PDF
  v2 delivered in ~/Downloads (not published; gallery MIT-row defect was
  builder-side, packs rebuilt with content-alignment gate). PDF pre-send
  pass done (v2.1, authored/dated, genealogy articulated, Kabyle row added);
  gallery ZIP rights verified (references CC BY/CC0 only, prompts
  metadata-only, builder allowlist fail-closed; ZIP hashes unchanged).
- **Blockers:** none global. Quotable Lead-B claims still need patching
  integrity PER clause certified (kab-valid recogniser). **Both GPUs idle at
  2026-12-16 ~15:10 UTC with blocker = next diagnostics need new tooling
  first:** (a) Lead-B prefix-token/range patching (Neon Q4 distributed/late
  pattern) — implement prefix-site patching in activation_patching.py;
  (b) PV4000 interior localisation via prefix-rollout (§26.1 secondary) —
  design exists, tool not built. No authorised GPU chain is pending.
- **NIGHT SESSION 2026-12-16→17 (owner-autonomous; receipt
  `reviews/20261216_night/RECEIPT.md`):** LRBB03 falsified (caps 5/7, FR
  +0.0299); BB-INTERP falsified (no knee; FR backbone-resident, collinear);
  I2 layer-subset early-band rescue = FR destruction (both in L0–17).
  ES+DE acquisitions (§31) measured: DE 0.226→0.079/0.082 @500 vs FS0 0.205,
  retention-clean points (no promotion: s23 macro CI + ç cell pending);
  ES flat ~0.09 from 100 steps (cells uncalibrated). Budget ≈137/380 used.
  Queues drained; dgx worker relaunched after 8h expiry (23:00 UTC).
  **Idle-GPU blocker (exact):** next chains need (i) ç/ɾ|lenition contrast
  calibration (CPU), (ii) T3 fragment donor alignment build (M2 missing),
  iii) TA receipts/floor. Nothing authorised-and-ready is pending.
- **NIGHT-2 2026-12-16→17 (receipt `reviews/20261217_night2/RECEIPT.md`):**
  dose is language-specific (FR R1 caps 4/3 vs R3 10/13; DE R2 caps 1/1);
  SEQ DE→ES interferes (DE retention Δ+0.037); DE ç acquired (0.996 vs
  0.314 ZS, Real→Real cell, codec tier pending); ES cells INCONCLUSIVE;
  Tamil floor INVALID (0.479) — gated off; M2 boundary_gaps shipped with
  Neon #4 fixes (Experimental); T3 frag donor caps 3/2 PV + 0/98 frag at
  FR PER +0.04 (mechanism INCONCLUSIVE per guard: donor-seconds confound).
  dgx disk gate incident recovered by moving 25 GB derived checkpoints to
  dgx2 `E1-DERIVED-moved-20261217/` (hash-verified). Queues drained.
  **Next blockers:** codec tier for ç; T3 seconds-matched control; ES
  continuancy instrument; Tamil recogniser; M1 human fixture. Budget ≈145/380.
- **NIGHT-3 2026-12-17 (receipt `reviews/20261217_night3/RECEIPT.md`):**
  storage structural fix dgx 368→545 GB free (+177 GB verified deletions,
  receipt `reviews/20261217_storage/RECEIPT.md`); 26 historical arch
  proposals recovered verbatim (Neon H4 gated packs shelved, never run).
  SEQ preservation screen all FAIL s11: capability replay Δ+0.037,
  encoder freeze Δ+0.032, replay+anchor Δ+0.036 (control +0.037).
  Phase A: backbone grad cosines ≈0 (PCGrad dead), encoder −0.167;
  drift path buggy/unverified. Dose: FR72 caps 4/3 (speakers excluded),
  DE3H caps 1/2 (no 3 h cliff), FRNAS caps 7/7 (nasal-final partial),
  PT caps 12/11 acquired to floor (nasal languages cap-heavy).
  T3-C1 caps 11 (seconds-matched full) vs T3-C2 caps 5/6 PER +0.01/+0.02:
  fragment structure proven, tradeoff curve remains. DE ç QUOTABLE
  incl codec. **Next:** distillation/preconditioning (r8 + Neon review),
  PT nasal cell (running), T3 share tuning. Queues drained; budget ≈150/380.
- **NIGHT-4 2026-12-17 (receipt `reviews/20261217_night4/RECEIPT.md`):**
  historical D1 EOS-head refit recovered verbatim (Mixed21 caps→0) and
  replicated on UPB-native: B3 multi-regime PASS (PV caps 0, FR Δ+0.0035),
  PT PASS in-regime / FAIL unseen-language FR, DE healthy control HARMED
  (+0.04 PER) ⇒ diagnose-first mandatory. Official gated tool
  `experiments/prosody/eos_repair.py` shipped (Neon #6a fixes; #6b pending),
  deployed symmetric. Upstream Kyutai audit: foundation current but UPB
  serving bypasses #319/#334; target-end-truth lineage absent. Pocket
  Duplex sw-<unk> verified NOT a UPB confounder. SEQ preservation screen
  all fail; PT anchor-transfer falsified; PT nasal cell INCONCLUSIVE.
  **Next:** Neon #6b verdict → tool pipeline smoke on fresh checkpoint;
  distillation (r8) for SEQ; T3 share tuning. Budget ≈155/380, queues drained.
- **NIGHT-5 2026-12-17 (receipt `reviews/20261217_night5/RECEIPT.md`):**
  D1 screens complete (B3/PT/T3C2 PASS in-regime, DE healthy HARMED);
  eos_repair tool Neon #6c BLOCKED→surgical pass in flight, candidate
  confirmed free-running. SEQ causal swaps: L0–17 = 103% of interference,
  encoder 0%. Branch-point audit: backbone cosines small-negative,
  drift peaks L6–17. r8 velocity distillation implemented + Neon #8
  fixes applied (34 tests), pending #8b confirm → register → smoke →
  SEQ screen. TRIM caps 1/7 seed-variable. M1 fixture awaits owner labels.
  Queues drained; budget ≈160/380.
- **TOOL UPDATE 2026-12-17:** eos_repair hardened (67 tests, deployed
  symmetric 1705b82a…); tool-exported candidate confirmed free-running
  (PV caps 0, FR +0.0035). Neon #6c verdict BLOCKED (surgical pass B1–B7
  PARTIAL→fix in flight via subagent); tool stays Experimental, not for
  promotion until the pass lands + re-review. D1 evidence across
  B3/PT/T3C2 PASS in-regime, DE healthy control HARMED — diagnose-first
  is mandatory. Receipt night-4 stands with this addendum.
- **NIGHT-6 2026-12-17→18 (owner-autonomous session; budget guard
  155.169/380 used, 224.831 remaining at start):** SEQDIST s11 READ OUT
  (`reviews/20261217_seqdist/REPORT.md`): §37 gates FAIL overall (DE Δ
  paired +0.0144 CI-upper +0.0237 >+0.020; PV macro CI-upper +0.0287;
  PV caps valid-only 4 >3) but ç PASS (0.9558/0.0429), ES PASS (0.0883),
  and vs matched controls DE Δ −0.0226 (SEQREP) / −0.0217 (SEQANCH) —
  residual DE loss ~60% below all prior screens. λ_vel=1.0 is only ~0.9%
  of late flow loss ⇒ dose-response open. §45 preregistered: SEQDIST2
  λ=2.0 s11 on dgx + SEQDIST-S23 λ=1.0 seed confirmation on dgx2 (both
  RUNNING from 20:25 UTC), EOSPIPE SEQDIST dumps queued behind on dgx2.
  eos_repair #6c (`1671dd29…`) deployed symmetric (workers held stale
  `1705b82a…`); pipeline CPU stages validated on B3 control (77/77 tests
  both sides), SEQDIST diagnose blocked on dumps by design.
  Subagents: selective-distill DESIGN (null-branch p=0.5 rank-1 zero-code
  variant; ARCH-03 Rule-2 0/4, stays held), next-language ranking (PT 3rd
  cumulative #1; ka conditional; rw NOT in anchor set — 7 anchors),
  M1 prep (fixture complete; word timings dropped at pool builders
  0/11,412; punctuation erased upstream of schema), Pocket Duplex
  recheck (no new UPB-affecting claims; sw-<unk> posture unchanged).
  **Next:** λ2/s23 readouts → branch per DESIGN §1 (λ4 / null-branch /
  stop); EOSPIPE fit+export after dumps; third cumulative PT only if a
  λ point passes §37 DE/ES gates. M1 owner labelling pending (morning).
- **NIGHT-6 CLOSE (2026-12-18 ~02:30 UTC; receipt
  `reviews/20261218_night6/RECEIPT.md`):** two load-bearing defects found
  (SEQ46-01 DE replay slice never trained in §37 arms — falsification
  INVALID; SEQ46-02 dgx2 run_train.sh hard-coded replay — deployed
  symmetric). Corrected DE-inclusive replay + λ1 velocity distillation
  eliminates DE retention loss on both seeds (Δ≈0); plain corrected
  replay (no anchors) carries ~71% of the gain point-wise. Three-step
  cumulative DE→ES→PT verified PER-level on both lineages (PT 0.240–0.242);
  PV caps do NOT seed-replicate (step3 valid-only 5 s23 / 12 s11) — no
  promotable parent under §37 as written. λ2/null/z variants stall clean.
  EXP ç panel (n=210): arm passes absolute both rules, paired no
  worsening; ç chain independently reviewed (recall quotable, FA n=70 not).
  EOSPIPE on SEQDIST: validate FAIL (premature harm), no export.
  T3 share-0.5 FAIL (FR clause). Storage tranche B executed with hash
  receipts (dgx 374→416G, dgx2 382→443G; E1-DERIVED held for owner).
  **Close state:** SEQSTEP3L2 READ OUT — PV macro repaired (+0.0164) but
  caps valid-only 11 FAIL; λ2 cure does not replicate at step 3 (receipt
  reviews/20261218_night6/RECEIPT.md). PT nasal hidden probes QUOTABLE
  (fresh eval speakers, codec PASS; code PROVISIONAL pending review; ũ
  identity still blocked, CPU fix specified). TRIM×corrected-replay
  screen BLOCKED on missing trimmed manifests (CPU build specified).
  Both queues drained, GPUs idle — exact blockers: caps-prevention
  inputs not built + PT-nasal independent review owed; nothing
  reviewed-and-ready pending (idle-with-blocker is correct).
  Budget 163.42/380 used (216.58 remaining). Disk dgx 416G / dgx2 443G
  free (E1-DERIVED owner-tier decision pending). M1 owner labelling
  pending (morning; fixture verified complete).
- **DAY-2 SESSION 2026-12-18→19 (owner steer; reports in
  reviews/20261218_*/ + 20261219_*/):** (1) Exposure contract
  fail-closed built + SEQ46 regressions, FIX-FIRST → fix → APPROVE
  (deployed symmetric a30a5962; pinned-hash gate mode only).
  Retro sweep 122 arms: SEQ46-01 confined to §37 family (+by-design
  arms unaffected); SEQ46-02 window = dgx2 2026-12-17 (TRIM-S23
  donor-only → §44 INCONCLUSIVE, SEQ46-03). (2) TRIM builder done;
  SEQTRIM cures PV caps step2 on 3 seeds (0/2/0), DE intact; prompt
  hypotheses falsified (prompts clean; caps gen-seed sensitive
  11→0, 29/47 replicate). (3) Scalable replay: 25% pool PASS step2;
  prompt-aware 17% (440 eff.) PASS step2 both seeds; at step3 17%
  fails (legs rotate/seed), 25% trimmed passes s23+s47 fully, s11
  ES-absolute only (+0.0005). Coverage ≠ better than proportional.
  Distillation marginal resolved under compression (anchors-off
  25% PV macro FAIL). (4) eos_repair fix pass#2 + confirm review
  APPROVE-FOR-EXPERIMENTAL (759e3e8c deployed); D1 SEQDIST FAIL
  stands. (5) Arabic step-4: Neon #12 CONDITIONAL PROCEED
  diagnostic from TRIM25P-S23, full trimmed pool; floor PASS
  expanded (193, clustered CI≤0.30, subset bias stated); probes
  ʕ|ħ quotable incl codec, q|k provisional-codec, ħ|h codec
  REJECTED, sˤ rejected; dgx2 sync DONE (W∪F198, hashes verified);
  entries drafted exposure-PASS — **GPU held ONLY on CC0 licence
  text capture (owner commands arprobe §4.2; donor guard enforces)**.
  (6) PT nasal probes independently reviewed (representation
  quotable, causal untested, patching design ready). Storage
  tranche A executed 2026-12-18 (717/766G*; *pre-ar-sync);
  residual audit read-only complete. Budget ≈174/380. M1 pack in
  ~/Downloads + procedure sent. EXP-TRIM25P/PV47 readout running.
- **DAY-3 SESSION 2026-12-19 (agent migration to Muse Code native;
  receipts in reviews/20261219_licence|step4prep2|step4read|exps11|ptpatch):**
  (1) Licence blocker CLOSED as RECORDED: Mozilla Common Voice Legal Terms
  in force at CV17.0 release (2018-11-30 ed. @1976adb, captured+hashed;
  edition timeline proves scope) upgraded donor receipt on both workers
  (backups kept); `upb_guard_donor` re-probed EXIT=0, guard code unchanged.
  (2) Step-4 diagnostic EXECUTED (15/15 PASS, dgx2): retention dual-bulk
  PASS vs parent AND anchors DE/ES/PT/PV; AR acquisition PER PASS
  (0.2919 ≤ floor+0.05; paired vs ARFS0 −0.0277 CI<0); probe legs SPLIT
  (ʕ|ħ recall 0.969 FA 0; q|k generated recall 0.074 — no q marking);
  caps FAIL joint PV (7/180, s29=5) + PT Δcaps +3; loops 0. No promotion.
  (3) EXP-S11 pair EXECUTED+READ (dgx): absolute EXP cell PASS both arms
  both locked rules; paired ΔFA ~0, Δrecall −8 tokens (speaker CI ∋ 0).
  Day-2 NOT-verified item closed with that qualification.
  (4) PT nasal patching §57 EXECUTED: capture aligns 3/15 (dgx) + 2/15
  (dgx2 PTACQ) pairs; α=0 null bit-exact; sweeps 36+24 cells read —
  TRIM25P-S11 shows bidirectional dose-responsive continuous causal
  effects at L6/L12/L18 (no sharp localisation), binary flips undefined
  (clean-host nasal calls); PTACQ read instrumentally inconclusive.
  EOS diagnose-first dumps queued on SEQSTEP4AR-S23 (night session).
  Track C funnel falsifies binary patching: 0/88 clean-separated pairs
  (oral-context tokens 2/3 separate; nasal-context 6/285) — continuous
  patching remains the instrument. Neon #13 Stage-A: generated q|k AUC
  0.525, donor [q] pure (recall 1.0); trimming audit reversed (donor
  trails shorter than replay). §58 preregistered: Stage0 EOS diagnose
  gates any step-5 GPU; factored q-dose arms A1/A2 after. Night
  addenda: q jitter falsified (AUC~0.5 all shifts); encoder q/k differ
  only by place feature; A2 enriched slice built+synced (draft entries
  only, no Stage-2 GPU before Stage-0 verdict). Stage-0 DONE:
  EOS_PATHOLOGY (PV late-heavy, PT early-heavy, AR healthiest);
  Stage-1 refit validate FAIL (regime trade-off) — no export.
  Stage-2 TRAINs RUNNING in parallel (A1 dgx2 1000-step dose,
  A2 dgx q-enriched), gens queued after train reads.
  Budget guard (merged inputs, fresh peers) 176.6/380 used, 203.4 rem
  (22:29Z dgx-side; merged-file rebuild moved the 190.2 midday read —
  standalone sums 61.6+46.4h). Disk 647G/703G. Queues: dgx capture
  RUNNING, dgx2 drained. **Next:** read capture smoke → patching spec+
  smoke entry → §57 sweep (cap 2.0 GPU-h); step-5 pool policy needs a
  caps design (s29 mechanism) before any promotion run. M1 owner
  labelling still pending. Native subagents cannot SSH (sandbox) —
  worker work runs in the coordinator session via escalated SSH.

## CURRENT EXECUTION — 2026-12-15 13:10 UTC

- **HF release verified remotely**: A0/A1 is already public at
  `https://huggingface.co/gabrione/pocket-tts-upb/tree/v0.2.0-preview.2-rev3/v0.2.0-preview.2-rev3`.
  Hub revision is `fa1fa08a204b25dcb9e4ce67295d7293c9711d5c`; the remote `SHA256SUMS` hash is
  `90849714d6d89f17e1fdaac08768214cc7d74ada96a68ec751ab226b82b0afc0`. The 17-file release subtree was
  enumerated and its remote checksums match the published manifest. A0 remains recommended, A1 experimental,
  and G1-original is unchanged. Receipt: `reviews/20261215_research/RELEASE_A0_A1_PUBLICATION_20261215.md`.

- **R0 continuity recovery**: the original failed retry chain is preserved as technical failure, not model evidence.
  The pre-existing 4.8 GPU-h charge plus the lean R0R5 grid's six matched 0.3 GPU-h generations (1.8 GPU-h)
  puts the authorised R0 accounting at at most 6.6/7.0 GPU-h; no further generation is queued. The full retry
  was rejected by Neon and not queued. The generation runner/encoder pin is `e58f996` and the corrected scorer
  wrapper is deployed on both workers with SHA-256
  `d23ad76b42d34103a0726f25768272e6e76aca769c6816283f253ef243bc7606`. All six live R0R5 generation/score
  entries passed with expected records, audio and provenance. The first score smoke exposed an incomplete CTC
  cache snapshot and was recovered by selecting the unique complete snapshot; those failed attempts remain
  excluded from evidence.

- **R0R5 scientific readout**: the exact report is `reviews/20261215_research/R0_R5_READOUT_20261215.md`, with
  Neon High's independent review and reconciliation beside it. French 4k is worse than 2k on both matched seeds
  (paired mean PER changes `+0.048553` and `+0.064422`; 95% intervals entirely positive), while cross-seed 2k
  is effectively unchanged. Kabyle K0L/K0Lb EMA 2k both show q-marked `0.576`, with plain-k false alarm `0.000`
  and `0.024`; this remains provisional because parent baseline, retention, exact missing-sample bounds and
  codec closure are not complete. CPU tail forensics find the same worst French text across seeds but stochastic
  cap/EOS outcomes. Neon verdict: **NO PROMOTION; no new training until zero-GPU error/bounds diagnostics and
  inference-only parent/retention/RAW-vs-EMA closure**. The cheapest future training discriminator is a
  pre-registered 50/50 replay screen to 4k total steps, only after that closure.

- **Kabyle denominator correction**: the q/k cells in the R0R5 report have exactly 33 scored q tokens and 41
  scored k tokens per model/reference on both worker outputs; flagged and unmapped tokens are outside those cells.
  K0L was rescored with the exact dgx probe source and produced identical q/k cells and aggregates. Broader
  cross-worker tail/token trace parity remains unverified; this correction does not promote the scientific result.

- **Live infrastructure**: `dgx` (`spark-950f`) and `dgx2` (`edgexpert-944a`) are reachable, standalone keepers
  are alive, both GB10 GPUs are idle, and disk free is approximately 668 GB / 792 GB. The live budget guard
  reports `116.79` GPU-h used and `63.21` remaining under the 180 GPU-h ceiling; no new training is running.
  R0 generation → scoring → paired readout → Neon interpretation is now recorded; the remaining R0 follow-up is
  CPU/inference-only and must not silently become training.

- **G1.1 MIT**: inference-only compatibility remains separate and held: 32/32 strict renders passed on the
  admitted panel; current-table (sidecar-v2) counts are 3,681 candidate-clean, 23 transform-non-identity,
  381 unsafe, 2 alignment failures, 7,325 explicit no-table historical routes (the 612-unsafe table was the
  older v45a/Yoruba-table derivation — see takeover reconciliation above). No training or release claim follows.

- **EOS/prosody**: R49/E0–E2/M/U remains held by the failed preregistration review; the next valid work is
  generation-only/CPU diagnosis after the continuity chain, not a stop-head training. Human A0/A1 listening remains
  exploratory and is not promoted to causal boundary control.

## ACTIVE SCIENTIFIC READOUT — 2026-12-14

- **Three independent milestones — 2026-12-15**: RELEASE, G1.1-MIT and RESEARCH remain explicitly decoupled. A0/A1 are documented as acoustic/voice-cloning research previews without a causal boundary-control claim; G1.1 proceeds through inference-only compatibility and fail-closed row repair; EOS/prosody/composition continue independently. The verified public A0/A1 release is `v0.2.0-preview.2-rev3` at `https://huggingface.co/gabrione/pocket-tts-upb/tree/v0.2.0-preview.2-rev3/v0.2.0-preview.2-rev3`; G1-original remains immutable. No further upload or new training was started in this continuity recovery.

- **Targeted historical continuity recovery — 2026-12-15**: French, Kabyle, Tamil and suspended-line artefacts were recovered without retraining. Complete checkpoints are classified separately from scientific verdicts in `reviews/20261215_research/HISTORICAL_CONTINUITY_RECOVERY_20261215.md`. French `FX3/FX3b`, Kabyle `K0X/K0Xb`, B11 and TAE2 remain reusable diagnostics, not promoted parents; cumulative Tamil↔Kabyle work was never validated. Neon’s independent ranking is continuation first, host/tail-balanced continuation only after a zero-training R0, and a new representative anchor only if continuation hits a measured ceiling. R0 is proposed but **not queued**: the exact blocker is owner GO plus its three pre-lock items (parent/weight hashes, codec gate thresholds, and frozen strata). Review and reconciliation: `reviews/20261215_research/NEON_CONTINUITY_STRATEGY_20261215.md` and `NEON_CONTINUITY_RECONCILIATION_20261215.md`.

- **G1.1 inference-only compatibility — 2026-12-15**: superseded in part by the takeover reconciliation
  (`MIT_COUNT_RECONCILIATION_20261215.md`): the `3,681/23/381` sidecar-v2 table is the current-table count and
  the 3,464/9/612 table was the older v45a derivation (delta entirely Yoruba table v2). Serving PASS stands
  (G1/A0 32/32; A1 12/12 added at takeover), zero unknown-symbol rows. Measured serving compatibility only;
  unsafe rows, table rights/lineage and acoustic adjudication remain open, so no MIT training claim follows.

- **Neon cumulative research disposition — 2026-12-15**: Neon ranks E0 calibrated VAD, E1 EOS/attention tomography and E2 within-speaker prompt factorial ahead of E3 stop-head training, scaled MIT adjudication and the broader U block. Its single proposal is `7.5 GPU-h + 0.3 reserve`, with a `4.9 GPU-h` zero-training entry; E3 is a separate `2.6 GPU-h` training branch requiring its own explicit owner GO after E1/P2a gates. Nothing was queued. Details and the proposed `CFG-DeltaEOS` falsifiable mechanism are in `reviews/20261215_research/NEON_CUMULATIVE_GO_20261215.md`.

- **Live infrastructure check — 2026-12-15**: `dgx` (`spark-950f`) and `dgx2` (`edgexpert-944a`) are reachable, both GPUs are idle, standalone queues have no active or pending entries, and both queue workers/keepers are alive. Free disk is `678 GB` / `793 GB`; the live budget reports `115.612 GPU-h` used and `64.388 GPU-h` remaining under the 180-hour ceiling. No new chain was queued because the next research block is still an owner-GO proposal.

- **A0/A1 release evidence — 2026-12-15**: on the matched 127-row EMA panel at seed 11, G1/A0/A1 cap rates are respectively `2.36% / 0.79% / 0%`, while long-tail rates are `8.66% / 11.02% / 11.81%`. This supports a preview discussion but not a regression-free promotion: A0 is the conservative default staging candidate, A1 is an explicitly labelled research variant, and G1 remains the reference/public default until the owner approves exact staged files. Human listening is positive but exploratory and ASR/forced-alignment completeness is still unverified.

- **A0/A1 HF candidate staging — superseded by verified publication 2026-12-15**: the owner-approved release-integrity sequence finalized the README and artifacts, generated the manifest/checksums last, verified the untagged remote revision, then created the immutable tag `v0.2.0-preview.2-rev3`. The publication receipt is `reviews/20261215_research/RELEASE_A0_A1_PUBLICATION_20261215.md`; the older staging directory and prior immutable preview tags remain preserved.

- **Prompt-tail / prompt-identity diagnostics — 2026-12-15**: the owner-authorised A0/A1 generation-only chain
  completed on both DGX workers. Build, FLAC loader smoke, trim, swap and STAGE0 readout passed in the final lanes;
  the paired summary covers 127/127 rows per arm with zero invalid rows (`reviews/20261215_research/
  PROMPT_VARIANTS_READOUT_20261215.md`, paired SHA `962c0a9d…4b92ba`). Prompt trim reduced exploratory output
  trailing estimates by 0.290 s (A0) and 0.215 s (A1), while swap produced larger but speaker-confounded shifts
  (-0.857/-0.824 s trailing, +0.455/+0.418 s active envelope; 120/127 swap rows confounded). The historical
  11,412-row target pool has exploratory trailing estimates median 0.624 s, p90 1.597 s, p95 2.156 s, with
  Yoruba p95 3.16 s; this supports target-tail as a hypothesis but is not calibrated VAD evidence. Neon High's
  independent disposition is **HOLD C0/P1 / NONE for release promotion**. G1-original remains the only confirmed
  release candidate; no training or upload was started. Next minimum work is calibrated VAD/alignment + ASR
  completeness, target-tail/prompt-dose audit, matched G1/A0/A1 second seed and EOS/CFG tomography.

- **Prosody A0/A1 milestone — 21:50 UTC**: the owner-authorised 8,000-step A0/A1 runs and raw/EMA matched
  readouts completed PASS on the two workers. Both arms use the same 11,412-row train population, 142-row dev
  population and 127-row matched panel. The preregistered raw counterfactual shows a typed-boundary waveform/timing
  response on 78 event-bearing rows and 48/48 bit-identical no-event controls; the CPU follow-up finds 11 longer,
  11 shorter and 56 unchanged event-row durations. This is **exploration only**: no calibrated pause, phonetic,
  ASR or human-listening confirmation; A1 is not promoted over G1-original. Neon High's independent disposition is
  in `reviews/20261214_prosody/NEON_MILESTONE_REVIEW.md`. The three-level readout is
  `reviews/20261214_prosody/MILESTONE_READOUT_20261214.md`.
- **EMA causal generation suite — completed 2026-12-15**: the owner-authorised generation-only block is
  `EXPLORATORY_COMPLETE` with `control_failures=[]`. The deterministic 127-row variant receipt is on `dgx2` at
  `~/upb-runtime/exp/prosody/A1-causal-variants-feb7464a/receipt.json`, source SHA-256
  `0fff869052cf463b05e090838ec3ca10729ed6400abc1067964595f44d353707`, receipt SHA-256
  `7730c7ab649a8bc2c04330696dd6c2446cddab883469688ce9c6d135ea9056fb`, with 18/18 shifts applied and all 48
  no-event rows already `boundary_known=false` (identity controls). All five generation arms and the multi-seed
  baseline completed; all six STIT reports returned PASS. The first dependent readout attempt remains preserved as
  `NO_RESULT` because it used a stale worker script and rejected the valid no-event contract. After deployment of
  the locally tested readout SHA `bbdd10ce2bc1f7a7b87e16f1dc59576131babbbf90a727ba6b67f971b1593d16`, the retry
  completed at `dgx2` with readout SHA `095501bf113382c8c7931f193afdaa10640b20a783a345a566f94179ff0c9bee`.
  The exploratory result shows boundary-presence sensitivity in RMS pause diagnostics, but no directed relocation,
  type-specific effect or boundary-knownness conclusion; seed/EOS variation is larger for aggregate timing. No
  checkpoint promotion, training or release upload is involved. Results and Neon review are in
  `reviews/20261214_prosody/CAUSAL_EMA_RESULTS_20261215.md` and
  `reviews/20261214_prosody/NEON_CAUSAL_RESULTS_REVIEW_20261215.md`. The follow-up CPU audit verified exact
  seed-11 identity on 127/127 rows; frame-cap counts are 0/127 at seed 11, 10/127 at seed 29 and 8/127 at seed 47,
  so the EOS anomaly is real in the saved outputs rather than a seed-11 staging mismatch.
- **Next-block CPU diagnostics — 04:34 UTC**: Neon High's independent next-block review is preserved in
  `reviews/20261215_research/NEON_NEXT_BLOCK_REVIEW_20261215.md`. Its code follow-up for the new waveform helper is
  `NEON_CAP_FORENSICS_CODE_REVIEW_20261215.md` (PASS for provisional use after three fix rounds). The worker CPU
  forensics audited all 18 cap waveforms and all 18 seed-11 twins with verified script SHA
  `2ac12e631cb7c2384e8f25b86a5f2ea3c5c5fe5bfe2f2483371d6b9580ebd454`; it found no missing audio, but the
  descriptors remain uncalibrated and do not classify silence, babble or completion. The immutable JSON is
  `reviews/20261215_research/CAP_WAVEFORM_FORENSICS_20261215.json` (SHA
  `f14ca88a0f6813672ac0a28de9cbb67dfcd88f035f42dbb7f2cb5b587117f462`). The MIT unsafe receipt is now also
  preserved as `MIT_UNSAFE_AUDIT_20261215_R3.json`; its 75 combining-mark drops are correctly scoped to the 612
  unsafe rows, while the two extra drops in the historical 77 count belong to the two quarantined Yoruba
  alignment failures. Training remains held; the next discriminating actions are calibrated/forced-alignment EOS
  forensics and the pre-registered codec/G-ctl gates, not an EOS threshold change or a MIT repair by fiat.
- **Target/prompt forensic split — 06:02 UTC**: the existing 127-row target panel was measured through the
  worker CPU wrapper with the verified `stage0_audio.py` SHA
  `d53212567e32078b0a33b067b9e85da15e84aaa02d604573ea39810a03b06322`; the A0, A1 and G1 target receipts are
  byte-identical because they reference the same human audio. A separate three-item prompt receipt was measured
  for the listened Czech and Italian cases (`PROMPT_AUDIO_A1_3ITEMS_20261215.json`, SHA
  `b122700ce2210d04db4cbf53d3895341b6dd42a0f474a6ea6605be0fa69c2064`). It confirms that the Czech prompt has
  2.20 s leading low-energy span in a 4.10 s file, while the two Italian prompts are independent speaker-mate
  recordings. The comparison remains an energy heuristic, not calibrated VAD or alignment. Neon therefore holds
  training and G1.1-MIT, and recommends one bounded generation-only/CPU block before any new anchor; its review is
  `reviews/20261215_research/NEON_NEXT_CHECKPOINT_REVIEW_20261215.md` and the proposed decision block is
  `GO_PROPOSAL_NEXT_CHECKPOINT_20261215.md`.
- **Human listening update — 2026-12-15**: the owner reports excellent voice cloning and understandable Italian;
  A0/A1 sound slightly better than G1-original for rhythm, pauses and implicit prosody, while the reference keeps
  stronger emphasis. On `cs__10360961202165515166`, the informal estimate is reference ≈7 s with ≈2 s final
  silence, G1 speech ending near 3 s before its 19.2 s cap, and A0/A1 speech continuing near 5 s without the cap.
  On `it__1725_1298_000029` and especially `it__1725_1298_000067`, A0/A1 sound more natural; the latter has G1
  132 frames versus A0/A1 148 frames, close to the estimated reference. This is `HUMAN_EXPLORATORY`, not a
  promotion: the required next readout separates effective speech duration, internal pause position, pre-boundary
  lengthening, vocalic duration, trailing silence, EOS latency, and prompt-side versus target-side tails. Details:
  `reviews/20261215_research/HUMAN_LISTENING_OBSERVATIONS_20261215.md`.
  The manifest check shows the Czech item is annotated (one minor internal and one final major event), while both
  Italian items are explicitly `unannotated` with `boundary_known=false`; their apparent improvement therefore
  cannot be credited to A1 boundary conditioning alone.
- **Prosody artifacts — 21:50 UTC**: the offline worker-local listening pack has 17 deterministic samples and 119
  verified audio players, with named G1/A0/A1 EMA variants, blind A/B reveal and an explicit held G1.1 section.
  ZIP: `dgx:~/upb-runtime/exp/prosody/UPB_PROSODY_MILESTONE_PACK_20261214_v2.zip`, SHA-256
  `435e5d6e458aa7b147ce8fd8c07b6e36e4dfe6e745ffe1dcf50f44d6ca388f15`. The v2 manifest contains no absolute
  worker paths. Technical and short orientation PDFs are
  local under `output/pdf/`; no upload or release change was made.

- **Worker state after milestone — 20:51 UTC**: both standalone queues have no PENDING/RUNNING entries and both
  GB10 GPUs are at 0% utilization. Current free disk is `dgx` 686 GB and `dgx2` 793 GB. The active standalone
  keepers remain healthy; pre-existing legacy queue-worker/night-keeper processes remain untouched and are not
  active standalone UPB jobs. The budget guard reports `used_h=115.004`, `stage_estimate_h=0`, `remaining=64.996`
  against the hard ceiling 180 GPU-h and soft ceiling 140 GPU-h. No new training was launched after A0/A1.

- **Worker state after next-checkpoint proposal — 05:05 UTC**: a fresh read-only check found both workers reachable,
  both GPUs at 0%, no campaign or standalone `PENDING/RUNNING` entry, no living standalone job, and healthy keeper
  state (`dgx` idle with no admissible entry; `dgx2` worker lock healthy). Free disk is `dgx` 681 GB and `dgx2`
  793 GB. The budget guard reports `used_h=115.427`, `stage_estimate_h=0`, `remaining=64.573` under the hard
  180 GPU-h ceiling. The exact blocker for new work is the owner GO in
  `reviews/20261215_research/GO_PROPOSAL_NEXT_CHECKPOINT_20261215.md`; no worker is unintentionally stalled.

- **Permanent Dataset Reproducibility Contract**: formalized in commit `1910c8b`, with
  `docs/reproducibility.md` as the single detailed specification and short binding pointers in the agent, plan,
  outcome and release documents. It defines two receipt layers, incremental deltas, rights separation, clean-room
  versus historical-DGX exceptions, and the immutable `G1-original` / `G1-recovered` / `G1-enhanced` identities.
  Neon High's final methodological verdict is **PASS**. The G1 companion pack is published at its separate
  companion tag/path and reverified at `gabrione/pocket-tts-upb` commit/tag
  `9f5c9669ef7128ae61d4e07bd7ded082bedb8f7c`; G1 remains unchanged at `846c73a40092692f89363f4965b639d8d3119a52`.
  The sanitized bundle passes on both DGX workers and after Hub download; its `SHA256SUMS` hash is
  `8b6abb6932408a6539f09ad8ee9d96e58a061d896602457ffaca69d8c2e04344`.

- **G1 release workstream**: the refreshed public listening candidate is worker-local at
  `v0.2.0-preview.1-public-listening-20261214` (12 selected sentences, 24 default renders, 2 CC0 donor prompts,
  ZIP sha256 `399c65532de4567690e32728b2bbe3d4be61ed4f90e5c9544cce666ba5c75e1b`). It has no `private/` files and no
  punctuation-split audio; HTML paths and ZIP integrity pass. FLEURS/MLS/Common Voice references are copied
  losslessly with attribution metadata. The quality screen rejects clipped/very weak prompts; one Xhosa reference is
  kept only with an INVESTIGATE warning. Corpus recordings are never used as public voice prompts because dataset
  redistribution is not a voice-cloning consent record. The two CC0 donors are therefore shown in a separate
  cross-lingual section. The owner accepted the documented limits and authorised publication. It is published at
  `gabrione/pocket-tts-upb`, tag `v0.2.0-preview.1`, Hub commit `846c73a40092692f89363f4965b639d8d3119a52`; 41/41
  published file hashes match the approved staging tree. `v0.1.0` remains present and unchanged. The listening ZIP
  remains a separate owner-review artifact with sha256 `399c65532de4567690e32728b2bbe3d4be61ed4f90e5c9544cce666ba5c75e1b`.
- **Prosody/duration line**: `docs/PROSODY_AND_DURATION.md` now records the source-level G1 recipe reconstruction:
  22.2547203 target-audio hours, 8,000 steps, 1.9014766 trainer GPU-hours, no punctuation rows and 96.5% self-prompt
  rows. The independent Neon/Muse reconciliation is in `reviews/20261214_prosody/`; the concrete fresh-anchor A0/A1
  proposal is `reviews/20261214_prosody/PROPOSAL.md`, estimated at 4.4 GPU-hours including readout and a small
  Stage-0 allowance. No G1 checkpoint was modified; the owner subsequently authorised the bounded A0/A1 block,
  whose live execution status is recorded in the update at the top of this section.

- **Guidance probe decision — 2026-12-14**: Fable's independent prosody review and Neon High's co-investigator
  review agree that stored `cfg=2` renders show exploratory speech-span compression and fewer pauses, but the
  original instrument is uncalibrated and complete-sentence/prompt-rate controls are missing. Keep the published
  G1 default unchanged; do not promote `cfg=1`. The preregistered next step is CPU codec/EOS control followed by
  matched CFG/temperature, foundation and prompt-rate inference probes. Text-only/dynamic guidance requires a
  reviewed code patch and fingerprint update before generation. No GPU probe, training or upload was started here.

- **G1 IPA provenance**: the Fable commits `8686363`, `a4773a5` and `2ddd74c` are verified ancestors of `HEAD` and
  were preserved. A direct read-only worker check confirms arm-N frontend 2 (`6e074bb`, `espeak-ng 1.51`, Yoruba
  rules, Swahili/Xhosa espeak branch; `FRONTEND.json` SHA `004c64d2…19205`) consumes `data_N`. The safe release
  wording remains “labels of the original Mixed23 `data_N` manifest”; the later MIT relabel is not G1. Details:
  `reviews/20261214_prosody/G1_IPA_PROVENANCE.md`. The model tag is immutable and the later candidate relabel remains
  a separate diagnostic derivation.

- **IPA frontend audit — 2026-12-14**: Fable/Claude read-only review succeeded through the local CLI; no files were
  changed by that sub-agent. The CPU-only historical-vs-candidate derivation was rebuilt twice on `dgx2` through
  `cpu.sh`: 11,412/11,412 source IPA values match, routes are 3,464 candidate-clean, 9 cleanup-only, 612 unsafe,
  2 alignment failures and 7,325 without a candidate table. v45/v46 sidecars, reports and receipts are byte-identical;
  local tests pass 12/12. Neon final3 reviewed the preceding corrected implementation; its findings and the failed
  exact-final headless rerun are reconciled in `reviews/20261214_prosody/NEON_MIT_IPA_RECONCILIATION.md`. Status remains
  **CPU_ONLY_PROVISIONAL / training NO-GO** pending table lineage, licensing and acoustic adjudication.

- **Neon G1.1/prosody decision — 2026-12-14**: the independent Neon High
  co-investigator memo is `reviews/20261214_prosody/NEON_G11_DECISION_MEMO.md`.
  It confirms a hard NO-GO for a seven-language MIT G1.1 (four languages have
  no verified tables) and defers the three-language candidate route because
  lineage, licensing, unsafe rows and acoustic adjudication are unresolved.
  It selects the matched historical-pool A0/A1 boundary pair as the only
  cumulative training proposal worth a future owner GO, after the CPU
  completion/calibration, typed-boundary contract, receipt and worker-smoke
  gates. No training or new inference generation was launched in this review.

- **Owner frontend clarification — 2026-12-14**: the owner confirms that MIT
  tables were created for languages lacking adequate permissive/commercial
  alternatives; `cs/en/hi/it` historically used declared eSpeak-ng routes and
  no missing MIT tables should be invented. The intended G1.1 intervention is
  therefore a separate three-route comparison: preserve those four historical
  routes and replace only `sw/xh/yo` with reviewed MIT tables. This removes the
  all-MIT completeness question as a blocker for Track B, but does not close
  the candidate tables' lineage, licensing, unsafe-row or acoustic gates. The
  clarification is recorded in `docs/IPA_FRONTEND.md` and the permanent
  history; no training was launched.

- **Corrected three-route review — 2026-12-14**: Neon High's updated
  co-investigator review is `reviews/20261214_prosody/NEON_THREE_ROUTE_REVIEW.md`
  with reconciliation beside it. It accepts the narrow matched estimand
  (`H0` historical vs `M1` replacing only `sw/xh/yo`) but requires repair of
  all 612 unsafe and 2 alignment rows, an explicit hashed historical-control
  route for `cs/en/hi/it`, and a Swahili stress control unless stress is
  restored. Track B is independent. Conditional full Track-A cost is about
  4.35 GPU-h if a function-identical A0 is reused as H0, or 6.35 GPU-h
  standalone; these are future ceilings after CPU gates and owner GO, not
  queued work.

- **G1 metadata recovery**: `G1-original` is immutable and hash-identical on both DGX workers
  (`44005561dfa26b2499104ba1debf17d3dd7bcfa3acb89827cdb945002e86bd09`), with 11,412 rows / 22.2547203 h.
  The committed exact-join builder (`b295beb`) independently reconstructs all 11,412 rows from
  `pilot_xhsn/data_N/train_ipa.jsonl`, including the 400 no-split Italian rows, and passes two byte-identical
  CPU rebuilds. The sidecar is `ffc45c66…` with 7,536 `annotated` and 3,876 `unannotated` rows; unannotated is
  unknown boundary state, never a no-boundary label. The unchanged historical 464-row / 23-language dev file
  (`5c1523ee…`) also passes two identical sidecar rebuilds (`35214790…`). `G1-recovered` is VERIFIED for exact
  row/source recovery and deterministic metadata reconstruction; `G1-enhanced` remains future work. Details and
  the superseded conservative audit are in `reviews/20261214_prosody/G1_METADATA_RECOVERY.md` and the exact join
  report. Neon High's implementation review is satisfied for this CPU-only sidecar, but A0/A1 training remains
  **NO_GO**: schema/encoder/trainer/evaluator still need a reviewed `boundary_known`/sidecar contract and worker
  torch validation. No training or new upload started.

- **Release reproducibility**: a permanent Reproducibility Pack requirement is now recorded in `PLAN.md`,
  `docs/RELEASE_POLICY.md` and `docs/RELEASE_PROCESS.md`. It is a future release gate; it caused no upload in this
  session and does not retroactively rewrite the G1 evidence.

- **M2b** is MEASURED and consolidated as described below. The old M2 verdict is INVALID/SUPERSEDED; no model-level
  stopping claim is promoted.
- **Repaired ZS1 generation**: all three `SA-zs1r-*` entries on `dgx` are generation-audited `VERIFIED`. The three
  arms have the same 464-row panel and 928 `(filename, seed)` records, with matched prompt rosters and generation
  contracts. The old source-contract failure is therefore repaired, not a model result.
- **ZS1 scoring**: the pinned free recogniser is a valid exploratory T instrument only on languages whose real-speech
  floor passes. All three arm reports are now `PARTIAL` (928 records, 15/23 language floors pass); no C-core
  composition verdict is accepted. The descriptive T table is INCONCLUSIVE because `lg` breaks the floor rule and
  the prompts are not a controlled cross-speaker test. Neon High rejected two attempted class evaluators before execution;
  the findings are in `reviews/20261214_generation/NEON_ZS1_READOUT_REVIEW.md`. C-mod remains base-token-only, not modifier evidence.
- **Evidence levels are explicit** in `docs/EVIDENCE_LEVELS.md`: exploration, confirmation, and publishable/release
  quality are cumulative claim levels. Exploration may use small existing-audio panels with hashes and an explicit
  `EXPLORATORY` label; it is not forced through the tier-3 release contract.
- **Exploration workstream**: Neon-proposed M1–M5 mechanisms and P1/P2 training candidates are recorded in
  `reviews/20261214_generation/NEON_RESEARCH_PROPOSALS.md`; no training is authorised. E1 was re-run from a Neon-
  reviewed script on PXZS2–4: the fixed-centre after-zˤ centroid shift (about −1,186 Hz) reduces to about −98 Hz at
  the target centre and −59 Hz at symmetric local peaks, supporting a timing/window hypothesis without proving cause.
  The paired free-PER screen finds no hybrid advantage over FLAT. ZS1 and dose listening packs are worker-local.
- **Validation workstream**: the targeted pure regression set now has 101 passes. On 20 real French rows, completion calibration separates complete from
  cut-30 but tolerant completion accepts wrong-final and exact completion accepts babble-tail; this is not VAD evidence.
  The ZS1 four-way/twin evaluator remains HELD because the legacy free-CTC JSON strips modifiers; Neon rejected a new
  preflight before execution. Geodesic/G-ctl remain HELD. Details are in `reviews/20261214_generation/`.
- **Dose**: the corrected CPU readout is `PROVISIONAL_ACOUSTIC_ONLY`. PXZS2–4 are complete after recovering their
  M100 probe exports; the PXZS1 dose token export is absent, but its 2k checkpoint and base generation are present.
  zˤ changes monotonically with dose, but the plain-z negative control also moves at every strength; the full audit
  therefore leaves host entanglement INCONCLUSIVE and treats this as an instrument-sensitive dose diagnostic only.
- **Context geometry**: Neon-reviewed CPU probe passed on PXZS1–4/PYZS1–2 (12 exact singleton zˤ rows per arm).
  Target post angles are 0.777–0.927 rad at scale 1.0 and 0.884–1.053 at 1.25; neighbour leakage is local and
  the tabulated maximum is 15–23% of target displacement at scale 1.0 (17–26% at 1.25). The pre-flight is measured
  but provisional encoder geometry only.
- **Geodesic and G-ctl** remain HELD: the current checkout has no reviewed standalone harness satisfying the amended
  pre-context equal-angle/geodesic contract or a current single-feature causal-control contract. No invalid legacy
  readout is being relabelled as evidence.
- **ZT implementation review**: OpenCode/Muse-Ember read the intervention launcher, tests and historical table in a
  read-only export. It found expected-count, parity/locality, provenance cross-check and strict-spec-validation gaps;
  the old ZT result remains narrow exploratory marking evidence. Reconciliation: `reviews/20261214_generation/OPENCODE_ZT_REVIEW.md`.
- **Training**: none launched or promoted. The next training proposal remains held pending a valid C-core/causal
  readout; no additional budget was requested.

## LIVE NIGHT CHECK — 2026-12-15 05:10 UTC

- `dgx`: `spark-950f`, aarch64, 681 GB free; the first causal seed entry is preserved as `NO_RESULT` (missing A1
  inputs), and its verified-input retry completed PASS after an exact checkpoint/panel copy from `dgx2`. The
  standalone worker is currently absent after the terminal queue drained; there are no PENDING/RUNNING/HELD
  entries, and pre-existing legacy keepers remain untouched.
- `dgx2`: `edgexpert-944a`, aarch64, 793 GB free; all generation, STIT and readout entries are terminal, with the
  corrected readout retry PASS/`EXPLORATORY_COMPLETE`. The canonical STIT package exists and the worker has at
  least 100 GB free. Pre-existing tmux sessions and legacy persistent queue files were left untouched.
- The local readout script and the deployed `dgx2` copy both hash to
  `bbdd10ce2bc1f7a7b87e16f1dc59576131babbbf90a727ba6b67f971b1593d16`; this exact comparison is now a permanent
  pre-queue policy in `AGENTS.md`. Budget and GPU-idle status must be rechecked from the live queue before the next
  work order; no training was submitted.
- `qstat.py` is readable only through `python3` on the workers (direct execution returned Permission denied); this is
  an operational permission quirk, not a queue failure.

## HANDOVER of 13 December 2026, night — the MAIN AGENT of this project is now Codex (`docs/agent-workflow.md`, "Permanent arrangement")
Scientific AND operational responsibility passed to it tonight, after a cold start on a clean clone and a first
independent reading in which it applied a registered paired rule and corrected the outgoing reviewer (`PLAN.md`
13.16). Its scientific reviewer and co-investigator is Neon (effort high); an outside audit is optional for the
hardest questions. What it inherits, in one paragraph: the mission of `PLAN.md` section 0; the position of 13.0 and
13.13-13.16 (the backbone decides; a feature reached an unseen host only where the interface made it large,
host-invariant and orthogonal to the base; identifiability and balance of hosts are open; nothing is known about
features inside fast segments); three generation-only tests to pre-register and have reviewed (dose sweep, geodesic,
voicing transplant); one training proposal to bring to the owner afterwards (the separated-channel interface, then
`I9-bal` / `I9`); the interrupted work orders in `reviews/20261213_handover/`; the release samples being remade.
What it may not do alone: any training, deployment, upload or budget change; changing section 0; re-basing a rule
after seeing its table. Running tonight under its name: the independent readings (branch `readouts-20261214`,
local) and the release samples (work order in `reviews/20261213_handover/`). Both queues are empty.

## START HERE (any agent; the repository is the memory, not a conversation)
1. `AGENTS.md` (rules, the two tracks) → this file → `PLAN.md` → `docs/PINS.md`.
   **If you are the agent taking over the research (from 14 December): read `PLAN.md` section 0 (the mission), then section 13 (the agenda: what was measured, the diagnosis, the ideas, the staged tests and their falsification rules), then 10.2 + 12.3 (branch tables) and `reviews/20261214_measures/EVALUATION.md` (what went wrong in the first measures run and the two standing self-check rules). The interrupted work orders to resume are in `reviews/20261213_handover/`.**
   **`PLAN.md` section 0 governs everything**: the objective is a universal, compositional, controllable backbone from few languages; many-language models, per-language adapters and inventory coverage are references, baselines and instruments — never the goal. No agent may trade that objective for a better local metric.
   **History you did not live through** (the November phoneme line, data lineage and the right manifest to join, model and trainer generations, earlier experiments and incidents, the owner's decisions): `docs/history/memory/README.md`. Independent reviews of 14 December: `reviews/20261214_prosody/G1_EXACT_SOURCE_JOIN.md` (the G1 pool joins exactly to its source; nothing is missing) and `reviews/20261214_prosody/INDEPENDENT_PROSODY_REVIEW.md`.
2. Verify the live table below with its commands before acting; workers: `dgx` (worker 1, Track S), `dgx2`
   (worker 2, Track C). No agent runs on the workers; tools newer than a worker's checkout run from an export
   (`docs/PINS.md`).
3. How to run and queue: `docs/STANDALONE.md`; the gated queueing command: `reviews/20261213_night/specs/README.md`.
4. Reviews: `docs/agent-workflow.md` (scientific reviewer with an inline prompt; implementation reviewer read-only
   on an exported copy). Every review is stored with its prompt and a reconciliation under `reviews/<date>_<topic>/`.
5. Release: `docs/RELEASE_PROCESS.md`; the candidate's one status is the last row of the live table and
   `releases/v0.2.0-preview.1/DECISION.md` sections 6-7.
6. Cross-repository continuity: `reviews/20261213_mynah_s2s_audit/REPORT.md` records what was recovered from the
   adjacent legacy/runtime workspace, what is already canonical here, and which unfinished worktrees remain
   provisional. It does not replace the live worker checks above.

## READOUT HANDOVER — 2026-12-13 21:42 UTC

- **C1-F**: 17 `SA-c1f-*` entries VERIFIED. The registered flat cell is NOT READABLE (PFZS1 plain-s kept
  35/45). Self-check corrected the apparent amended result: `analyze.sh`'s `parent` row is the primary hybrid,
  while the flat-parent baseline failed the separate `par` source-contract readout. No flat-versus-hybrid outcome
  is accepted.
- **R1**: 14 `SA-r1-*` entries VERIFIED. FAIL on the Swahili improvement clause; acquisition, twins and other-
  language retention clauses met. The fixed-small-pool explanation is weakened but pool size versus shares is not
  identified.
- **C1 extensions**: 33 `SA-c1x-*` entries VERIFIED. PFZS3/4 fixed bars pass individually, but the four-seed
  registered block is NOT READABLE because PFZS1 failed; the amended flat comparison lacks a verified flat parent.
  PYZS2 fails the cap bar (10/146 > 8/146), and the parent-2 baseline also failed the source contract, so C1-P2 is
  NOT READABLE. See `reviews/20261214_readouts/C1-extensions.md`.
- **ZS1**: all three `SA-zs1-*` generation entries FAILED before audio because the evaluator source hash differed
  from the training-time source. ZS1 is INCONCLUSIVE; no exact / nearest / other / deleted rates exist.
- **Operational close**: at 21:41 UTC both standalone queues had no PENDING or RUNNING entries, both keepers were
  healthy, both GPUs were idle, budget used was 110.247 GPU-hours with no committed entries, and free disk was
  745 GB / 865 GB. Queue workers started at 16:00 / 16:10 UTC and expire at 00:00 / 00:10 UTC. No new GPU work
  is ready: the exact blockers are the failed source contracts and the required calibrated re-score / repaired
  parent baselines. No training, generation, deployment, upload or push was done in this readout session.

## MEASURES READOUT — M2b, 2026-12-14

- **M2b is MEASURED** on the registered panel: 840 parent rows (seven languages × 24 items × five systems) plus
  500 separate Kabyle rows; all 1,340 filtered rows joined to energy observations and the self-check passed. The
  raw 1,440-row manifest is preserved; its unregistered `rw` parent block was excluded before analysis.
- The parent panel has 66 capped observations: 63 SILENT TAIL, 3 STALL, 0 BABBLE. Cap rates are 3.57–19.05% by
  system. The 36 distinct capped parent items are only partly shared (20 unique to one system; 2 shared by all
  five). Every parent system's frozen conditional candidate is STOP HEAD / INFERENCE RATE BOUND, but this is not a
  broad stopping verdict: it is conditional on the cap and the primary measure is an energy estimate, not VAD.
- The old M2 alignment-failure branch is INVALID/SUPERSEDED. It remains archived and was not rewritten. The
  evaluator defect and wrong Kabyle-only panel are instrument failures, not model failures.
- Independent Neon High review of the final evaluator is READY (`reviews/20261213_neon_m2b/NEON_FINAL.md`). The
  source is committed in the measures worktree as `cb96f0e`; the report and hashes are
  `reviews/20261214_measures/M2b.md`. Next generation-only work is the repaired ZS1 block with evaluator encoder
  pin `16ceef2`, followed by the preregistered dose/geodesic and fast-segment controls; no training is promoted.

## LIVE STATE — the one table to trust (read from the workers on 13 December, 21:41 UTC)
Verify before acting — on each worker: `date -u`; `python3 ~/upb/experiments/r9/qstat.py ~/upb-runtime/queues/standalone.json`;
`tail -3 ~/upb-runtime/worker/standalone/keeper_cron.log`; `nvidia-smi`; `crontab -l | grep upb-keeper`;
budget (worker 1): `cd ~/upb && . standalone/env.sh && python3 standalone/budget.py 0 /tmp/b.json; cat /tmp/b.json`.
| item | worker 1 (`dgx`, Track S) | worker 2 (`dgx2`, Track C; tonight also two Track S arms) |
|---|---|---|
| checkout (`~/upb`) | `3068d54` | `ef1cb71` (six commits later; no difference in executed code) |
| `main` of the repository | ahead of both: nothing committed after those revisions is installed (budget fixes, `$HOME` expansion, plan with `A0b-EMA`, paired tool for partial readouts, stop-trace accounting). Tools from `main` are run from an EXPORT (`git archive HEAD | ssh WORKER tar -x -C DIR` + the worker's `config/local.env`), never by pulling into `~/upb` while jobs run | same |
| STIT | `8b9631f` at `~/upb-runtime/stit/current`, smoke-verified; rollback tree `fac6630` retained | same |
| trainer | revision 6, stage gate `R6P`, ledger installed on 12 December (the 419-finding rebuild is not installed); revision 7 held on branch `trainer-rev7`, undeployed | same |
| evaluator / generation pin | pinned evaluator of commit `0e369e6` (sha `e1108354…`), encoder package pin `c89b99e` in every generation entry | same |
| queue worker | started by the keeper at 16:00 UTC (expires at 00:00 UTC; the keeper restarts it) | started by the keeper at 16:10 UTC (expires at 00:10 UTC; the keeper restarts it) |
| keeper (cron, every 10 min; `standalone/keeper_cron.sh`) | LIVE; `healthy` at 21:40 UTC | LIVE; `healthy` at 21:40 UTC |
| running / pending at 21:41 UTC | none; all standalone entries are terminal, including the three failed ZS1 generations | none; all standalone entries are terminal, including the six failed parent-baseline entries |
| budget | hard cap 180 GPU-hours, soft cap 140 ("Budget rule" below). At 21:41 UTC: **consumed 110.247 h; committed 0 h** | **consumed 110.247 h; committed 0 h** |
| free disk | 745 GB | 865 GB |
| scoring chains (tmux `upb-<tag>-readout` on worker 1; markers `~/upb-runtime/exp/nc1/logs/<tag>.DONE` or `.FAILED`) | current readout chains terminal: `c1f`, `c1x`, `r1`, and `zs1` attempted; `zs1` failed its source contract | none (all scoring runs on worker 1) |
| release candidate | `v0.2.0-preview.1` staged at `~/upb-runtime/releases/v0.2.0-preview.1-staging.20261213T092442Z/` (39 files, `SHA256SUMS` `4d844c2b…569e`); licence decided (weights CC BY 4.0, code MIT); clean-environment and matched-environment checks done; listening pack delivered to the owner; **only the owner's listening and approval remain; nothing is uploaded** | — |
Checkpoint identities: anchor G1 = W2-HYBRID step 8,000 `0eedf70c…29e5` (worker 1 `runs/W2-HYBRID/train/`, worker 2
`runs/FROM-PEER/W2-HYBRID/`); flat control W2-FLAT `43d28723…` (`docs/MODEL_REGISTRY.md`); release export
`0cb301cc…be06`; every arm's checkpoints under `~/upb-runtime/exp/nc1/<ARM>/train/` on the worker that trained it,
each with an index file holding its hash.
Reviewer channels (procedure: `docs/agent-workflow.md`): scientific — `agy -p "$(cat PROMPT.md)" --effort high`
(inline prompt under 150 KB, no tools); implementation, read-only enforced —
`REVIEW_MODEL='opencode/muse-ember-1.1-free#max' tools/review/opencode_review.sh WORKSPACE PROMPT.md OUT_PREFIX` on a
`git archive` export. Every review of today is stored with its prompt and a reconciliation under `reviews/20261213_*/`.
Cold-start test, phase 2 (a fresh read-only agent on an export of this repository): `reviews/20261213_cold_start/PHASE2_REPORT.md`
— its first fix is this table; its other four are in checklist H.


## Budget rule (owner's decisions of 13 and 15 December; supersedes every earlier ceiling wherever written below)
- **Hard cap 380 GPU-hours, cumulative, everything already consumed included**: 180 original (13 December) +
  200 additional authorised 2026-12-15 for the new research phase. Enforced by the budget guard through
  `~/fable-upb-staging/regression/upb_native_r9/audit/budget_ceiling.json` on each worker (`ceiling_h: 380`,
  updated symmetrically at takeover with `.bak-20261215T1345xxZ` backups; prior accounting preserved —
  116.935 GPU-h used at the update, guard-confirmed identical on both workers).
- **Soft checkpoint 180** (the former hard cap; `soft_cap_h: 180` in the guard): the guard does NOT enforce it.
  Rule for the coordinator: before queueing, compute consumed + committed (below) and report both; a block that
  would take the total above 180 is admitted only under the new-phase envelope — pre-registration states
  "reserve: …" in one sentence (result-motivated follow-up, independent confirmation, discriminating ablation
  or promising new hypothesis) and training additionally requires Neon High scientific validation. The envelope
  is a maximum, not a target: no experiment is added to use it, and publications/uploads remain owner-GO.
- **Report both numbers every time**: CONSUMED = `standalone/budget.py 0 OUT.json` on a worker (`used_h`);
  COMMITTED = the sum of `UPB_STAGE_ESTIMATE_H` over the PENDING and RUNNING entries of both standalone queues
  (an upper bound: generations have taken a third to a half of their estimates, trainings about their estimate):
  ```
  python3 - <<'PY'
  import json, os, re
  q = json.load(open(os.path.expanduser("~/upb-runtime/queues/standalone.json")))
  print(round(sum(float(m.group(1)) for e in q if e.get("status") in ("PENDING", "RUNNING")
                  for m in [re.search(r"UPB_STAGE_ESTIMATE_H=([0-9.]+)", e["command"])] if m), 2))
  PY
  ```
- Under 5 hours of headroom to the HARD cap: admit on one worker at a time after a live read (the guard's peer
  margin does not cover two simultaneous admissions).


## Incident of 13 December, 14:34 UTC (worker 1 restarted without a logged shutdown) — RESOLVED at 15:00 UTC
- With the owner's authorisation (14:54 UTC) the legacy evaluation and the legacy retry daemon on worker 1 were
  stopped by verified process id; the legacy entry `R9-RECOVER-C-ORIG-6K` is HELD with the reason in its queue; the
  keeper's pause was lifted at 14:55 UTC.
- **Worker 1, restart after the incident**: keeper round 15:00:01 `start: next SA-n2c-K0Xc-TRAIN`; new queue worker
  pid in `keeper.log`; entry RUNNING with a live heartbeat; session `upb-standalone` alive; round 15:10 `healthy`,
  attention file gone; at 15:11 the training was at step 750 with the GPU at 95 %. `K0Xc` restarted from step 0
  (fresh, as the rule requires: nothing is resumed).
- **Worker 2, normal handoff at the time limit**: the old worker left after `SA-n2-A0B0-TRAIN` finished (2,000
  steps); keeper round 15:10:01 `start: next SA-n2-A0B0-EMA-ZX`; new pid; entry RUNNING, heartbeat live, session
  alive, GPU busy at 15:11. Its following `healthy` round (15:20) is still to be read.
- GPU idle time caused: worker 1 about 14:34-15:00 UTC (the legacy job ran 14:36-14:55 on it); worker 2 about five
  minutes around 15:05-15:10.
- **Legacy entry points disabled on BOTH workers (owner's instruction, 15:12 UTC)**; crontab backups:
  `~/upb-runtime/audit/crontab.backup.20261213T15125*Z` on each worker. Commented out: `@reboot … power_recover.sh`
  (both), `@reboot … serial_gate.py` (worker 2). **`night_keeper.sh` is KEPT, without its lane argument**: it is
  shared with the current campaign — it writes the queue snapshot and its time that the PEER's budget guard reads,
  and keeps the page-cache guard and the peer sync alive; with a lane argument it also restarted a legacy lane
  worker. Verified at the 15:20 round on both workers: `ok lanes=`, snapshot 102 s old, cache guard and peer sync
  alive, budget guard `COMPLETE` with no stale charge. NOT done: the legacy lane workers started by the reboot on
  worker 1 are idle tmux sessions (`upb-dgx1r9*`) and end by themselves; worker 2's 28 PENDING legacy entries (lanes `dgx2r9t`, `dgx2r9y`) were put on HOLD at 15:59 UTC on the
  owner's instruction — only the status changed, the previous status and the reason are recorded in each entry,
  the queue files were backed up first (`~/upb-runtime/audit/legacy_queues_backup.20261213T155942Z/`); worker 2's legacy `auto_retry.sh` is still
  running and has nothing it may retry.
- **Compute lost**: the training `K0Xc` from 14:24 to 14:34 UTC (10 min, redone from step 0); worker 1's GPU idle
  for the campaign 14:34-15:00 UTC (26 min, of which the legacy evaluation used 19 min outside the budget's
  count). The scientific plan is unchanged: every queued entry is still queued; worker 1's queue ends about 45
  minutes later than planned.
- **Cause of the reboot: unknown** (no memory, temperature or panic line before it; a power dip is the likeliest).
  Since 15:13 UTC a sampler writes one synced line per minute on each worker — `~/upb-runtime/audit/mem_util.csv`:
  time, total / used / available memory (MB), swap used, load, GPU temperature and power — so that the minute
  before a future crash is on disk. At 15:21 UTC worker 1 used 31 GB of 125 with 93 GB available while training.
- **Recovery checkpoints**: analysis and proposal in `docs/RECOVERY_CHECKPOINTS.md` (measured: a checkpoint is
  5.02 GB, 2.6 s to write with fsync; proposed: a recovery point every 5 minutes, two kept, about 1.4-2.2 %
  overhead, 15 GB per training). **Not implemented; the active trainer is unchanged.** Two independent reviews of
  the proposal are running (implementation and scientific); implementation only after them, as one trainer
  revision with the resume invariants (checklist D, items 03 / 04).


## CUMULATIVE CHECKLIST (owner's rule, 13 December: nothing assigned is dropped; update the mark and the date in place; `[x]` done and verified, `[~]` partly, `[ ]` open)
Last edited 22:23 UTC, 13 December (times in this list are commit times). Each line names where its evidence is or what the next executable action is.

**A. G1 release (`v0.2.0-preview.1`) — no upload before the owner's approval**
- [x] candidate selected by measurement, staged (39 files, `SHA256SUMS` `4d844c2b…569e`), licence CC BY 4.0 / MIT, EOS default unchanged — `releases/v0.2.0-preview.1/DECISION.md`
- [x] two release reviews reconciled — `reviews/20261213_release/RECONCILIATION.md`
- [x] reproducibility: staging self-test byte-identical in the worker's environment; clean environment from `requirements.txt` (PyPI CPU torch) installs and runs with different bytes; **matched environment (`torch 2.10.0+cu130`, numpy 2.5.4, clean venv, CPU): 3 of 3 samples byte-identical** (12:36 UTC; `DECISION.md` section 6). Open detail: whether the PyPI-build audio differs audibly (not measured); the staged card says "same package versions" without naming the build — name it at the next staging if any file changes
- [x] listening pack delivered to the owner (ZIP, 83 files, lossless, verified) — built by `/tmp/make_pack.py` on worker 1, pack kept at `~/upb-runtime/releases/UPB_G1_v0.2.0-preview.1_LISTENING_PACK/`
- [ ] the owner listens (22 samples + 5 suspected incomplete + failures) — a condition of the upload
- [x] scientific PDF of 13 December delivered and validated: all 8 pages viewed once, then rebuilt twice (the third review's row; an addendum with the afternoon's readings) with the first two pages viewed again after the last build. Known cosmetic defect: the axis labels of figure 5. Source `reviews/20261213_report/build_report.py`; rebuild it when the four-seed C1 verdict and the French curve are read
- [ ] the owner's approval of exactly the staged files → upload to the tag's directory → verify hub hashes → `docs/RELEASE_REGISTRY.md`

**B. Stopping (EOS) and completion — CPU first, no training**
- [x] offline threshold replay on G1 with per-item trace accounting (numbers unchanged) — `reviews/20261213_astra_63_upb_review/eos_replay_g1_pv.json`
- [~] formal reading of block 14.1 DONE for the Kabyle panels and the parent languages (12:25 UTC, `docs/SUPERVISED_TRACK.md` "14.1 FORMAL READING": EMA changes the reading of `K0L` — zˤ joint 108 → 86 — and the raw / EMA direction differs between seeds); raw-against-EMA phone error table for the release: done (no difference). **Open**: gated verdicts per side (`verdicts.py`), the French pairs (EMA French recognition not scored), then 14.2 (mixes) and 14.2b
- [ ] re-run the five-arm Kabyle replay (`reviews/20261213_ema/tables`) with the accounting tool
- [~] stop calibration: version 1 pre-registered (`docs/SUPERVISED_TRACK.md` 14.2e) and REFUSED AS WRITTEN by its scientific review (`reviews/20261213_st1/RECONCILIATION.md`: circular calibration, same-seed confirmation). **Open, CPU**: version 2 with an independent end-of-speech reference, the noise tail gated, a direct audit of 20-30 existing generations, an exploratory offline screen and confirmation on NEW seeds; then its review
- [ ] calibrated completion check per language in STIT (intact / clipped / silent-tail / repeated controls); the five suspected incomplete generations inspected against it

**C. Scientific readouts (a table is quoted only after `audit_entries.py` + `audit_pairs.py` say VERIFIED)**
- [~] N2: first reading done (12:30 UTC, `docs/SUPERVISED_TRACK.md` 16.1): on EMA both seeds are ACQUIRED with intact twins at 3,000 and 4,000 steps (116 / 110 and 121 / 117 of 150; real 121). second reading 12:43 UTC: q still rising at 4,000 (120 / 121 of 434; real 261), sˤ at the level of real speech, stopping not worse, **Swahili error +0.07-0.08 over the anchor at 4,000 steps in both seeds (a retention cost with steps)**. **Open**: the block's paired rules 1-3 (chain `upb-n2k-readout` for the 2,000-step panels), the paired parent-language table against the anchor
- [~] plain chain: both first stages gated ACQUIRED (`A0` 113, `A0b` 110, twins OK) → **`A0B0` queued on worker 2 (12:29 UTC) and `A0bB0` on worker 1 (13:48 UTC; readout chain `upb-a0bb0-readout`)**; earlier note for the first chain: `A0B0` admitted and queued on worker 2 at 12:29 UTC (`SA-n2-A0B0-*`; watch its first entry when it starts, after `FX3b`). `A0b` being scored (`upb-n2b-readout`); **open**: its verdict (run `verdicts.py` from an export of `main` — the worker's plan lacks `A0b-EMA` — with the control row merged as in 16.1), then its second stage on worker 1 by the same rule; `A0B0`'s readout (arms `A0B0-EMA`, `A0B01k-EMA`) and rule 5
- [~] C1: two-seed and FOUR-seed readings recorded (`docs/NEXT_CYCLE.md`): registered verdict NOT READABLE (one twin gate in `PXZS2`); under the amended parent-referenced gate OUTCOME A (zˤ joint 70 / 81 / 71 / 86 of 150; sˤ 19-24 of 57); the prospective pair `PXZS3` / `PXZS4` passes every registered gate and outcome A's thresholds. The scientific review is reconciled (`reviews/20261213_c1_four_seed/`): the amended verdict is PROVISIONAL and the pair of seeds 3-4 is a replication check, not a confirmatory verdict. **Open** (mechanical, for the implementing agent): the parent's plain-k-judged-q count on the sub-panel; parent-language recognition of `PXZS1-4`; the sˤ marked / decoded split and its strength-0 value; an auditable strength-0 generation (hash the derived weights before deleting them); **then, to pre-register** (scientific): the plain-z injection on the existing checkpoints; write out the paired token table of each seed's plain twins against the parent (`paired_weights.py`, parent = `G1-EMA`); the calibrated identity re-scoring of `PXZS1-4` (CPU; identity fixtures first) BEFORE any follow-up is chosen; then `PLAN.md` 3.5 with blocks C1-F and C1-P2. NOTE for every audit: pass the block's id prefix (`audit_entries.py OUT SINCE SA-c1b-`): the default prefixes do not cover the queues added on 13 December
- [~] F2 French curve: `FX3` (worker 1, running) and `FX3b` (worker 2, queued); readout chain written and started (`upb-f2-readout`; a read-only review of the script is running). **Open**: when `logs/f2.DONE` exists — audit, then the five-row table of section 17 from `tables/f2_paired_fr_*`, `f2_paired_pv_*` and the levels in `logs/f2_fr_*.log`; the degradation rule's minimum must be recomputed inside each bootstrap draw (independent review: owed, not in the tool)
- [x] 14 Dec handover readouts: `reviews/20261214_readouts/SUMMARY.md`, `C1-F.md`, `C1-extensions.md`, `R1.md` and `ZS1.md`. C1-F and C1 extensions are not readable under their required baselines; R1 fails its Swahili improvement clause; ZS1 is inconclusive after a source-contract failure. No architecture claim or follow-up training is promoted.
- [ ] probes of 14.2b (`K0L-A025/050/075`, `K0X2k/3k/4k`, `K0X-AVG`) with `stit_stop_summary.py`

**D. Independent review of 13 December (Astra) — `reviews/20261213_astra_63_upb_review/RECONCILIATION.md`**
- [x] 02 literal paths (fixed, re-run watched) · [x] 01 budget fail-open (fixed on `main`) · [x] 09 trace accounting · [x] 10 findings text · [x] 08 STIT paired bound (local commit) · [x] `A0b-EMA` in the plan
- [ ] deploy `main` on both workers with the test suite (budget fix, plan) — at the keeper boundary
- [ ] 01: scan the guard records for a past admission with an empty peer history; concurrent admission near the ceiling (rule only)
- [ ] 06 expected rosters and missingness bounds (STIT `universe` → `joint_table.py`, `verdicts.py`)
- [ ] 07 identity fixtures (third sounds, deletions) at the real thresholds; STIT identity v3 for new verdicts
- [~] 03 / 04 / 05: a patch SPECIFICATION exists (`reviews/20261213_astra_63_upb_review/TRAINER_PATCH_SPEC.md`, read-only implementation review: each finding confirmed against the code with a counterexample, the minimal patch, the regression tests by name, an ordered list of eight items). **Open**: implement items 1-5 as ONE trainer revision with fail-before / pass-after tests, review, stage gate; resumes of experimental arms forbidden meanwhile; no historical run is affected on current evidence
- [ ] 05 receipt bound to the parsed bytes (`build_dose.py` assertion: item 5 of the patch specification; the STIT side — receipt built from the buffer — is a separate change)
- [ ] 12 access gate bounds · [ ] 13 ledger rebuilt and installed (419 findings) · [ ] multi-language donor admission (before G2)
- [x] Muse review of today's fixes reconciled (`RECONCILIATION.md`, last section): six findings accepted, each tied to the event it must precede (deploy, STIT push, calibration, French readout)

**E. Operations**
- [~] rolling recovery checkpoints — **owner's decision of 13 December: a compromise** (`docs/RECOVERY_CHECKPOINTS.md` section 8): first the resume invariants, save-timing instrumentation and regression tests; then an adaptive policy by expected duration (none up to 30 min; every 15 / 10 / 5 min for 30-60 / 60-120 / over 120 min, converted once into a fixed step interval), scientific checkpoints reused as recovery points, two recovery points at most, atomic writes, disk guard, cleanup after validation, no resume from an incomplete state, no selection by a person or a metric. **Started**: branch `trainer-rev8a` (pushed; commit `a3f1b55`; NOT merged, NOT deployed, `upbn/acquire3.py` untouched) holds `upbn/resume_checks.py` — the pure checks of the patch specification (resume inputs by role, tokenizer and ordered-pool digest; checkpoint index and later-checkpoint refusal; empty pools; non-finite gradient norm and state) and the cadence functions of section 8.1-8.2 — with `tests/test_resume_checks.py` (10 tests, pure Python) and `tests/test_resume_checks_torch.py` (run on a worker). **Open, in order** (section 8.5): finish trainer revision A on that branch — WIRE the checks into `upbn/acquire3.py` at the places the patch specification names (record `manifests_sha256_by_role`, `tokenizer_sha256`, `effective_pools_sha256` in the configuration; call the checks before the first write; `save()` raising on an existing file; `last_checkpoint_sha256` in the results; EMA and RNG presence refusals), add the in-process save timers, the receipt assertion in `build_dose.py`, run the two objective test suites unchanged → review → end-to-end overhead measurement → revision B (writer and policy) → resume-parity tests (CPU tensor-equal after three kill points; GPU six seeds) → queue-side recovery → deployment at an idle boundary. Nothing is deployed and no running training is touched until then
- [x] keeper: LIVE on both workers (worker 1 since 13:52 UTC, worker 2 since 14:38 UTC); **both first restarts observed** through the round-5 review's success sequence — worker 2 at its normal time limit (15:10 UTC), worker 1 after an unexplained reboot (15:00 UTC) — see the incident section. Next workers end about 23:00 UTC (worker 1) and 23:10 UTC (worker 2): the keeper restarts them unattended. Open: worker 2's `healthy` round after its restart to be read once; installed revisions unchanged (`3068d54`, `ef1cb71`)
- [ ] runner's reuse path closed (idle boundary) · [ ] GPU sampler and readout chains checked alive after the restart
- [~] overnight work — every block pre-registered, reviewed before queueing (`reviews/20261213_night/RECONCILIATION.md`, four parts), rendered on its worker, checked for literal variables / missing inputs / existing output directories, budget read live (97.8 of 140 h at 13:46 UTC):
  - **worker 1 (Track S), in queue order**: French seed 1 panels (`f2r1`), `K0Xb2k` panels, `K0Xc` (third curve seed, `n2c`), French step 3,000 (`f2c`), **block R1** (`r1`: `RM1`, `RM2`, the whole replay pool; section 18), raw curve panels (`n2r`) → about 21:00 UTC. NOT yet watched starting: `K0Xc-TRAIN`, `RM1-TRAIN` (the first training with the whole replay pool: watch memory and the first progress line)
  - **worker 2 (Track C, plus two Track S arms placed there to end sooner), in queue order**: `FX3b` (`f2w2`), `A0B0` (`n2`), flat holdout `PFZS1/2` (`c1f`; smoke passed), French step 3,000, raw curve panels, **extensions `c1x`**: flat seeds `PFZS3/4`, then the smoke and the two seeds of the second hybrid parent `PYZS1/2` (checkpoint copied from worker 1, hash `d6dd111c…` equal to its index and the registry) → about 01:30 UTC
  - mistake made and corrected at 13:46 UTC: two raw zˤ generations of `n2r` on worker 2 duplicated generations the morning's probes had already made (the directory check printed them and the queueing went on); both entries are SKIPPED with the reason in the queue, before running. The check is now a GATE in the queueing command (it aborts): use the command of `reviews/20261213_night/specs/README.md`
  - **worker 1 has no reviewed work after about 21:00 UTC**; candidates that need only a readout: the second stage of `A0b` (when `logs/n2b.DONE` exists: verdict from an export of `main` with the control row merged, then a specification like `spec_w2_n2_a0b0.json` for worker 1)
  - added 13:48-14:14 UTC: `A0bB0` (second chain's stage 2, worker 1, admitted by rule 4) and `par` (worker 2: the flat parent's and the second hybrid parent's own panels, evaluation only — the parent-referenced gate needs them BEFORE `PFZS*` / `PYZS*` tables are opened)
  - scoring chains on worker 1 (tmux `upb-<tag>-readout`, markers `logs/<tag>.DONE|FAILED`): `c1b`, `n2k`, `n2c`, `a0b0`, `a0bb0`, `c1f`, `f2` (French), `r1`, `n2r`, `c1x`, `par`; finished: `ema`, `n2`, `c1`, `n2b`. **The tables of `c1b` (seeds 3-4 of block C1) exist on worker 1 and have NOT been opened**: read them by `docs/NEXT_CYCLE.md` (registered verdict, then the amended gate; the new pair also alone) when `logs/c1b.DONE` exists and the audit says VERIFIED. NOT covered: the French step-3,000 generations (`f2c`: run `preserve_score.sh` on `FX3_fr3000@…`, `FX3b_fr3000@…`, `FX33k`, `FX3b3k`, then `paired_recognition.py`, as `readout_f2.sh` does)

**F. Trainer revision 7 — NOT deployed**
- [x] reproducible CPU command and its output: `experiments/r9/next/rev7_exclusion_evidence.py`, `reviews/20261213_rev7/evidence/` — on the Kabyle manifest in use revision 6 and revision 7 remove the SAME rows for the three exclusions used (1,218; 6,350; 5,081), no spelling is matched only by feature equality. Limits in its README (one manifest; the rule's own open cases)
- [ ] remaining review findings (mixed quantity marks, tied geminates, contradictory items)

**G. STIT**
- [x] Review, hardening, fast-forward and push completed 13 December. Remote `main` is `8b9631f`; the implementation review verified unit-based rule-of-three bounds, worst-case attempted-population bounds, numeric range validation, and suite opt-in (`compare.missing="attempted"`) while preserving the historical default. STIT tests: `555 passed, 1 skipped`; targeted modified-module tests: `31 passed`; modified-file lint: PASS. Full lint still has six unrelated pre-existing line-length findings in `receipt.py`, `select.py` and their tests. Review record and install plan: `reviews/20261213_stit_update/PLAN.md`.
- [x] Controlled installation on BOTH workers completed after GO: `8b9631f3df872982909d914f60b2b949442844ff` is current on both, the `fac6630` trees remain intact, queues stayed empty, and direct smoke tests matched. Worker pytest was unavailable, so the recorded verification is the deterministic import/behaviour smoke, not a worker pytest run. No training or scoring ran.
- [x] Compatibility decision: historical reports and checkpoints keep their recorded STIT revision and verdicts. No generation or scoring rerun is currently justified; a future sensitivity-only re-read may use stored paired tables, explicitly labelled, only where missingness and the declared range make the attempted-population bound relevant.
- [ ] rosters / attempted-population accounting; receipts; completion calibration (items B, D)
- [ ] capability matrix updated for the day's additions

**H. Handover to Codex**
- [~] this file (resume sections), `docs/RELEASE_PROCESS.md`, the reconciliations — kept current at every milestone
- [~] cold-start phase 2 RUN (`reviews/20261213_cold_start/PHASE2_REPORT.md`). Done from it: the LIVE STATE table; one canonical pin record `docs/PINS.md` with pointers from the documents that carried older pins; the upload / tag / verify COMMANDS in `docs/RELEASE_PROCESS.md` step 9 (written, not run). **Open**: owner-blocked items split from agent items in this checklist (owner's: A listening, A approval; everything else is the coordinator's); the reviewer runbook's install and authentication steps are the user's own setup and are not in the repository by rule
- [x] cross-repository agent documentation: UPB `docs/PINS.md` + `docs/agent-workflow.md` (both reviewer channels with their exact commands); STIT `AGENTS.md` section "Coordination with UPB" (local commit on `feature/dataset-receipt`: what is pinned, what is local, what is owed); the runtime project's private notes point here

## Direction review of 13 December — work it opens (specification: `PLAN.md` 6.9; none of it is queued)
- [ ] CPU / generation only, mechanical (implementing agent), each through STIT: codec round trip on real q / zˤ / sˤ / Yoruba; forensics of every cap and of the seed-shared stop frames (absolute index or offset after speech end; did the text finish); dry run of `UPB_TRIM_SILENCE` on 50 donor + 50 replay clips with the final phone checked; Swahili per-phone confusions by "shared with Kabyle"; corpus audit (speakers, signal-to-noise, hard-sound token counts); trainer: record the trim variable in the configuration and log trimmed seconds per role and edge.
- [ ] Scientific, to pre-register and review before queueing: panel version 2; the from-scratch stop test (three arms, two seeds); union retrain against continuation against adapters; a true core-lane held-out cell; zero-shot languages with a human spot check.
- [x] **Probe ZS1** (`docs/SUPERVISED_TRACK.md` 20): the original `SA-zs1-*` entries failed before audio because the evaluator source contract differed from training; the failure was not a model result. The repaired `SA-zs1r-*` generation-only entries use encoder pin `16ceef2`, passed audit `VERIFIED`, and are recorded in `reviews/20261214_generation/RESULTS.md`. Their phonetic readout remains INCONCLUSIVE because the T floor is broken and the paired/twin evaluator is not yet contract-valid.
- [ ] **Block JT1** (section 21): DESIGN only. Owed: the launcher proof, manifests, review, then pre-registration and queueing (about 6 h).
- [ ] **EMA**: weight-space result recorded (`PLAN.md` 6.10); owed: the function-space check on the `n2r` raw panels by the rule written there.
- [ ] **Coverage study** (`PLAN.md` A1; CPU, text only): coverage of a public inventory database by the 7 and the 23 languages and by a greedy selection.
- [ ] **Owner's rules of the late evening of 13 December** (`PLAN.md` 12): NO new training without the owner's authorisation; hard cap 180 h unchanged; R23 comparison only, no many-language hybrids; four-verdict definition approved, thresholds to revise; language selection (12.1) and hypothesis E (12.2) are CPU studies for the implementing agent, with their rules; branch table rows 14-20 (12.3) take precedence.
- [x] **M2b recovery from the interrupted measures work order**: corrected source and tests are committed in the measures worktree as `cb96f0e`; Neon High gave READY after three review/fix rounds; the worker result and report are consolidated in `reviews/20261214_measures/M2b.md`. M5-M9 remain separate and unstarted. (b) **Trainer validation of `d0fb798`** (`WORK_ORDER_TRAINER_VALIDATION.md`; evidence on worker 1 under `~/upb-runtime/audit/rev8a_validation/evidence/`, 11 GB of scratch NOT yet cleaned): steps 1-4 have evidence files that say PASS (122 tests passed; reload identical; kill between saves and in the middle of a save then resume: completed, leftovers quarantined; interrupted-and-resumed numerically identical to uninterrupted at both saved steps) — READ BY THE COORDINATOR FROM THE STATUS FIELDS ONLY, NO REPORT EXISTS, treat as NOT YET VERIFIED; steps 5 (branch against the trainer of main, numerical identity) and 6 (save cost on a real-size checkpoint) NOT done; the three lists (verified on CPU / left for a GPU smoke / not validated by design) still to be written. Owner's standing limits: no new training, deployment or budget increase without GO; no fourth static review of the trainer unless a runtime defect appears.
- [~] **CURRENT SCIENTIFIC POSITION (read `PLAN.md` 13.13-13.15 after 13.0)**: the registered flat C1/extension comparisons are NOT READABLE, R1 fails its Swahili improvement clause, repaired ZS1 generation is VERIFIED but its phonetic T/C-core readout is INCONCLUSIVE, and M2b is corrected. Existing marking evidence is scope-limited to zˤ and does not establish a realised phoneme; the sˤ C1 probe is instrument-invalid. Dose and context geometry remain provisional. The next valid actions are CPU calibration and paired readouts, then a reviewed generation-only geodesic/G-ctl design. The separated-channel interface and `I9`/`I9-bal` remain proposals, not training decisions. Nothing is queued; no training without the owner's GO.
- [~] **RESEARCH AGENDA (the scientific work of the next agent)**: M2b is complete. First complete the CPU dose drift/negative-control audit, the contract-valid paired ZS1 readout, VAD completion checks and W2 geometry controls. Only after those gates pass should a geodesic or G-ctl block be preregistered, independently reviewed and queued. Training proposals remain held pending mechanism-level evidence and the owner's GO.
- [x] **Neon High priority review, 13 December**: `reviews/20261213_neon_next_priorities/NEON.md` confirms the strict executable order as (1) CPU-only M2b plus codec/instrument calibration and frozen `T`, (2) repaired C1 parent baselines and geodesic/dose generation controls, (3) repaired ZS1 scoring plus fast-segment stop-voicing generation control. `I9`/`I9-bal`, `I2'` and `C-0` remain held; the review is not training or queue authorization.
- [ ] **BRANCH TABLE**: `PLAN.md` 10.2 is the one place that says what follows from each pending result (13 rows). Corrections of the evening (averaging schedule misread; JT1 to redesign; ZS1 rules amended before any audio) are in `PLAN.md` 10.1.
- [ ] **Trainer revision A** (branch `trainer-rev8a`, pushed, NOT deployed, NOT merged): implementing agent's report `reviews/20261213_rev8a/CODEX_REVISION_A_REPORT.md`; the read-only implementation review of the wiring is done (`reviews/20261213_rev8a/MUSE_WIRING_REVIEW.md`): verdict FIX FIRST — five small items (its section 5) must land BEFORE worker validation, because they change the bytes whose hashes the validation records; non-resuming runs were found unchanged in trajectory, RNG and batch order (static reading, not a test). The five fixes are DONE on the branch (commit `1ed7b26`, pushed, 16 pure-Python tests pass; read line by line by the coordinator). **A second, independent code review (`reviews/20261213_rev8a/NEON_CODE_REVIEW.md`) says FIX FIRST again**: two BLOCKERS — the flow-generator state is required on every resume although this trainer saves none for a model without a private generator (every such resume would be refused: the concern below, now confirmed by reading), and the checkpoint is deserialised BEFORE its index and hash are checked (a torn file crashes instead of being refused); and six SHOULD FIX — the checkpoint is published before it is hashed and indexed (a kill in between wedges the run directory), the receipt comparison accepts two missing hashes and crashes on an empty source list, a fresh run into a used directory overwrites the configuration before refusing, the save telemetry is not truncated on resume, a foreign checkpoint at the resume step is tolerated, and the host copy doubles memory and changes the stored tensors' device and container type (so checkpoint BYTES and their sha differ from the present trainer's for a non-resuming run, though values, RNG and batch order do not). Each is to be verified against the code and then fixed with a failing-then-passing test or refuted with evidence (work order 3 to the implementing agent); the branch is NOT ready for worker validation until then. TWO THINGS TO CHECK FIRST in worker validation, because a wrong answer refuses every resume: (i) the new check requires `clip_stats` to hold three DICTIONARIES (`n`, `hit`, `peak`) — confirm against a real saved checkpoint; (ii) the flow generator state is still required on resume although the trainer may save none — the review's false-refusal concern; pin the behaviour with a real checkpoint. Owed: torch tests and the resume smoke on a worker (CPU), the save-cost measurement, the stage-gate review; residuals it assigns to revision B (audio contents, the trim variable, model-directory identity) stay there.
- [ ] **Trainer branch, save path** (branch head `4e2564a`, pushed, NOT deployed): the eight first-round findings are CLOSED (second independent review, `reviews/20261213_rev8a/NEON_CODE_REVIEW_ROUND2.md`); that review says FIX FIRST on six new points — no directory sync after quarantining leftovers (a power loss during a retry can leave a mismatched checkpoint / index pair), fixed temporary names and no run-directory lock (two saves can corrupt each other), fault-injection tests that exercise the factored helper and not the trainer's own save, with some vacuous assertions, an identity helper that can report equality for unequal types and shapes, symlink handling, and loose file-name patterns. The implementing agent reports all six addressed (branch head `d0fb798`, pushed; run lock, unique temporaries, trainer save seam, 158 related pure-Python tests pass on the development machine; F12 skipped until a recovery writer exists); the confirmation review (`reviews/20261213_rev8a/NEON_CODE_REVIEW_ROUND3.md`) finds all six CLOSED, no new blocker, verdict READY FOR WORKER VALIDATION; VERIFIED by search on the branch: the trainer has exactly one `torch.save`, inside the publication seam, and no fork or worker processes. **Worker validation (implementing agent; CPU on a worker at low CPU and I/O priority, in a scratch directory, never touching a running job; GPU steps only inside a queued, budgeted entry) — the list that review says only a runtime test can settle:** (1) a real save through the hooked writer on a real checkpoint size: it succeeds, its cost is measured (the writer is unbuffered), and the reloaded state is numerically identical; (2) kill the trainer with SIGKILL, also in the middle of a save, then resume: the lock is reacquired without manual steps, the previous checkpoint validates, logs are truncated, the next save completes; (3) a non-resuming short recipe against the deployed trainer: the same RNG consumption, batch order and tensor values at every saved step (`upbn/numerical_identity.py`), file hashes NOT compared; (4) interrupted-and-resumed against uninterrupted: numerically identical; (5) the torch test files and the unchanged objective suites; (6) the save-cost measurement of `docs/RECOVERY_CHECKPOINTS.md` 8.5. NOT testable there and stated as limits: durability across a real power cut depends on the storage stack; the lock excludes two processes on one host (the run directories are local disks — if that ever changes, test the mount). Then the stage-gate review and the owner's decision; then worker validation (`docs/RECOVERY_CHECKPOINTS.md` 9, last paragraph). No deployment before.
- [~] **Measures without training**: M2b is complete and consolidated in `reviews/20261214_measures/M2b.md`; the original M2 report remains INVALID/SUPERSEDED. M1: q has a provisional codec ceiling (0.87 of real speech), zˤ none, and the sˤ probe is invalid on real speech (it finds sˤ on 12 % of real tokens: block C1's sˤ counts lose their instrument). M3: uninformative as designed. M4: fewer than 300 clean zˤ / sˤ tokens. Owed: M7, M6 (amended rule), M5 after ZS1's audit, M8, M9; a decision on publishing the per-item tables. Two standing rules for every measure are at the end of `reviews/20261214_measures/EVALUATION.md`.
- [ ] **Learning rate as a common cause** (`PLAN.md` 9.1): L0 on existing tables (CPU) → L1 averaged-checkpoint generations (0.6 h, derive step + pre-registration owed) → L2 decaying-rate continuation (1.3 h, review owed). Each only if the previous does not refute.
- [ ] **Set cover** (9.2): exploratory table recorded; world-level study (CPU) owed; the anchor comparison only after ZS1's transfer reading.
- [ ] **Earlier line as baseline** (9.3): test R23 (generation only, about 1 h) to pre-register; hybrids only after it.
- [ ] **Supported language** (9.4): four separate verdicts — the owner's acceptance of the thresholds is pending.
- [ ] **Replay line FROZEN** by the owner (`PLAN.md` 8): R1 and queued blocks are read; nothing new extends it.
- [ ] Block ST2 is REFUSED AS WRITTEN and must not be queued; block ST1 version 2 is superseded by the from-scratch test unless the owner asks for it.

## Final cold start of the implementing agent (13 December, night; `reviews/20261213_cold_start/FINAL_COLD_START_REPORT.md`) — PASSED, with these gaps closed or named
- It restated the mission and its limits, separated established / exploratory / open, refused to apply a frozen rule whose raw table contradicted it (and said what it would write where), gave non-refuting explanations with the measurement that separates them, proposed an ORIGINAL experiment and wrote its own review request with the command and the storage path.
- **Its proposal, adopted as a candidate for stage 1 (generation only; pre-registration + scientific review first): a leave-one-pair-out, cross-host TRANSPLANT of stop voicing** — take the voicing difference in encoder space from some stop pairs (t / d, k / ɡ), apply it, norm-matched and in steps, to a voiceless stop of ANOTHER place; controls: a random direction of the same norm, the true voiced phone's vector, strength 0; read-outs: closure voicing, voice-onset lag, burst spectrum, off-target place and manner, on the strength-0 alignment. Graded, transferable and specific → composed causal control of a fast-segment feature; step-like or donor-specific → stored per phone. This is the first test aimed at `PLAN.md` 13.0 point 4. READ WITH `PLAN.md` 13.12 (last item): every trained stop's partner is itself trained, so the transplant runs between two trained phones — it tests CONTROL (graded, specific, donor-independent), not composition; no valid unseen consonant cell exists for G1, so composition of a consonant feature needs a hold-out with retraining (owner's GO) or a better language set.
- Gaps it named, answered here: (1) the live state must be read from the workers, never from this file's snapshot; (2) the scorer for ZS1 and the other panels is `standalone/run_score.sh GEN_DIR ARM 2` (runbook: `docs/STANDALONE.md`, "Reading a block"), the per-class table on top of its per-token export is the part to build; (3) a valid fast-segment held-out cell: `PLAN.md` 13.12 (ɡ, b or d with balanced host sampling and masked frames — no stricter cell exists in the present seven languages); (4) "held-out q" in `FINDINGS.md` and "q was supervised" in `PLAN.md` describe two different experiments: clarified in `FINDINGS.md`; (5) workers still run trainer revision 6; revision A (`d0fb798`) is validated on CPU only in part and is NOT deployed.

## Found by the owner while listening (13 December, night)
- [~] **Remake of the release samples and the listening pack: DELIVERED to the owner on 13 December, night** (`UPB_G1_release_samples_20261213.zip` in the owner's download folder, sha256 `5a4503c3…4b9a`: 21 complete sentences in 7 languages, 42 default renders with the two consented voices, 18 punctuation-split renders, 21 private references; the staged release unchanged, nothing uploaded). NOT yet done: nobody opened the page or listened (the implementing agent could not); Italian rows use the stored transcription, not a full-sentence one; Swahili has no orthographic text. Awaiting the owner's listening; whether these replace the release's samples is the owner's choice (a new staging directory would be needed). Original order: (`reviews/20261213_handover/WORK_ORDER_RELEASE_SAMPLES.md`; inference only, complete sentences, all consented voices, a punctuation-split variant beside the default, English page; nothing uploaded, the 39 staged files untouched). Punctuation in the data contract: `PLAN.md` 4.1.
- **Both queues are EMPTY and both GPUs idle since the evening of 13 December** (read from the workers): every queued block has finished and is waiting to be READ (R1, C1-F, C1-P2, A0bB0, raw panels, French, ZS1). Nothing further is queued: the next GPU work is generation-only tests that need pre-registration, review and a small implementation, or training that needs the owner's GO.
- [ ] **The release samples speak half sentences.** Every corpus row is one recording cut in two: the first words are the voice prompt, the rest is the target (`self_prompt: true`, with `words_prompt` / `words_target` and the full transcription in `split.ipa_full` — VERIFIED on the training manifest). The 22 release samples reuse those TARGET halves as input, so each starts in the middle of a sentence. Not a synthesis bug (the audio says exactly the IPA given), but wrong for a public demo: before any upload, regenerate the release samples from COMPLETE sentences (`split.ipa_full` or new text) with the donated voices — inference only, on a worker, then a new listening pack with an `index.html` in English that shows the exact IPA spoken beside the full text.
- [ ] The same fact matters scientifically (`PLAN.md` 13.2, D4): in training, every prompt is the FIRST HALF OF THE SAME RECORDING as its target — same speaker, language, channel, and the sentence's own beginning. CORRECTED by the owner the same night: by ear, donated and other speakers' voices WORK, across languages (an Italian-sounding donated voice speaks Swahili and English well; an earlier listening page with different prompt voices, single words and sentences, also worked). So training on same-recording prompts has NOT prevented the use of other voices; whether it costs anything measurable (phonetic realisation shifting with the prompt's language) remains the question of the stage-1 prompt test — an open question, not an established weakness.
- [ ] **Owner's listening of the G1 pack (first human evidence, informal, one listener)**: sound, language and phones judged very good in every language; the one consistent defect: the synthesis follows the pauses at commas and full stops LESS than the real recordings. The training-data gap is VERIFIED (none of the 11,412 rows has punctuation in its IPA); its causal contribution to the acoustic defect is still a hypothesis, not a closed finding. A typed, receipt-backed boundary contract is a candidate for the next anchor; simply enabling `keep_punctuation` is insufficient until its type-erasure and `word_final` behaviour are tested. Nothing should be added at G1 inference. For the release samples to be remade: complete sentences, the exact IPA spoken shown beside the full text, more than one donated voice per language where consented voices exist (published voices: consented only).

## Decisions that are the owner's (pending on 13 December, 16:20 UTC)
1. **G1 preview**: listen to the pack delivered on 13 December (22 samples + suspected incomplete generations),
   then approve — or not — the upload of exactly the 39 staged files (`releases/v0.2.0-preview.1/DECISION.md` 6-7).
2. **STIT**: DELEGATED by the owner to the main agent on 13 December, night (see checklist G, first line): final review, merge, push, installation on the workers and the pin update are its to do; no owner decision is pending here.
3. **Old campaign**: whether its held entries (worker 1: `R9-RECOVER-C-ORIG-6K`; worker 2: 28 entries held on 13
   December) are ever released; whether its idle lane workers and worker 2's retry daemon are stopped for good.
4. **Direction**: whether to stop extending the replay line (R1 follow-ups, further sequential chains) in favour of the four deciding experiments of `PLAN.md` 6.9 (about 40 GPU-hours).
4b. **Budget reserve**: any block that takes consumed + committed above 140 hours is stated to the owner in its
   pre-registration (rule above).
5. The cause of worker 1's reboot is unknown; no UPS is installed: the recovery-checkpoint work (`docs/RECOVERY_CHECKPOINTS.md`
   section 8) is the mitigation chosen.

## Migration session night 2026-12-19/20 — live state at §58 readout (2026-12-20T01:34Z)

- **§58 Stage-2 complete, both arms DIAGNOSTIC** (`reviews/20261219_step5read/`):
  PT retention dual-bulk FAIL in both arms; caps A2 PASS 2/180, A1 FAIL
  6/180; AR PER PASS both; q|k 0.241 both arms (partial, all pass forms
  fail); ʕ|ħ at parent level. Independent review (F1–F11) forced Q3/
  valid-only recomputation: all PASS legs VALID as corrected.
- **Queues EMPTY on both workers** (verified 01:34Z read: no PENDING/
  RUNNING). GPUs idle behind the §59 design gate only (Neon consultation
  in flight) — not behind an unrecorded blocker.
- **Budget: 112.0/380 GPU-h used** (guard `SA-` local sums dgx 63.675 +
  dgx2 48.284, 01:34Z; merged-guard reads historically higher — per-worker
  queue-time guard authoritative). Disk free: dgx 631 G, dgx2 695 G.
- **Asymmetries closed/named:** `ar500_eval_manifest.jsonl` now present
  on both workers (hash `aa618dc7…`); dgx→dgx2 direct scp FAILS
  (connection closed) — inter-worker file transfer goes via the
  management Mac with per-hop SHA-256 (recorded in step5 REPORT §4).
- **Next (owner-autonomous window to ~05:22Z):** Neon §59 design
  (q exposure-response × PT protection, caps mechanism), preregister,
  queue diagnostic arms within budget; Track C continuous patching
  remains the §57 instrument (binary endpoints falsified by funnel).
  M1 owner labelling still pending (not blocking the above).
- **NOT verified:** corrected-readout code pending its own independent
  review; AR floor subset identity; single-seed arm comparisons.

## §59 night update (2026-12-20T03:52Z)

- **§59 B1/B2 read out DIAGNOSTIC_FAIL** (`reviews/20261220_neon14/`):
  PT fails in both (boost ×3 ineffective, substitution-dominated);
  B1 q stalls (0.185) + caps 6/180 FAIL; B2 caps 1/180 on the standard
  panel but **8-seed caps A1 26/480 / A2 18/480** — §58 A2 PASS was
  variance (Neon Q3 rule fired). EOS diagnose PATHOLOGY parent/A1/A2
  (PV late 50.0/44.1/46.0%) → caps to EOS mechanism track.
- **B3b complete (04:33Z, 13/13 PASS):** PT dual PASS improved
  (pooled −0.0094), AR PER 0.2588 best, caps 4/180 standard PASS,
  q 0.370/AUC 0.873/FA 0.000 near-miss (form fails recall + CI-lo
  legs), ʕ retained-form PASS 0.938. §60 NOT licensed; promotion
  halted. Factorial: natural dose .074→.241→.370; enrichment harmful.
- **Queues EMPTY both workers** (verified 04:35Z). Budget **116.3/380**
  (dgx 65.130 + dgx2 51.138 guard local sums; §59 spend +4.3 h vs 5.0
  cap). Disk free dgx 625 G, dgx2 684 G.
  **CORRECTION (2026-12-20 evening, `reviews/20261220_budget/`):** the
  116.3 figure counted SA standalone only; the authoritative R10+SA
  perimeter totals **184.43/380** (campaign 68.16 + SA 116.27), guard
  end-to-end 184.93 incl. 0.5 peer margin. Peer campaign snapshots
  refreshed (were 16–18 h stale). Remaining ≈195.6 GPU-h.
- **Next (next window):** B3-recipe second-train-seed replication +
  3000-step dose decision; B3b EOS diagnose + 8-seed caps before any
  recipe claim; EOS mechanism track owns caps (parent-carried
  pathology 44–50% PV late-stop). M1 owner labelling still pending.
- **Seconda finestra Mac-only (pomeriggio 23/12)**: audit contratti
  STIT-UPB completo (`CONTRACT_AUDIT.md`, Neon #4): oltre S69-04,
  trovati e in gran parte fixati localmente F-4 (leak UNCALIBRATED in
  paired_recognition, fix+test), crash None da viterbi (guardie),
  Part A su wav non troncata (slicing a stop_s ora fixato; trigger
  resta INVALID fino a ricalibrazione D2). STIT: branch candidata
  `upb-pin/8b9631f-contract-fixes` (0bc58f9) con phone_frames
  owner-aware fail-closed sulla lineage del pin, suite 558 verdi;
  pin UPB INVARIATO (bump = decisione owner con replay byte-identical).
  AVP-FSM: prototipo greedy abbandonato come formulazione (Neon #5:
  gate vacui, non è una DP); sostituzione = soft forward DP + scorer
  broad-class, solo dopo autopsia calibrata + oracle EOS (D2/D3);
  Tier-0 zero-param guard come controllo obbligato. NeuTTS
  approfondito (DUR committata pre-audio, piano mai verificato;
  Neudecide irrilevante). Duplex round-2: nessun tracker nuovo.
  Roadmap D0-D5 in `reviews/20261223_mac_research/ROADMAP.md`.
  NON verificato: seam worker-only (D0 stasera), pin bump, oracle.

## Pending DGX update — tonight on LAN (owner request 2026-12-23)

On return to LAN, BEFORE any new experiment dispatch:
1. dgx1: sync deployed tree ~/upb to UPB main (14319ad9+): pull/rsync;
   verify sha256 of experiments/nc1/paired_recognition.py,
   experiments/r9/next/tf_eos.py (expect f817653e...), reviews/20261223_a2acoustic/*
   fixed scripts; run worker pure tests (test_acoustic_leg69,
   test_paired_recognition_leak, tf_eos stretch suites) via cpu.sh.
2. dgx2: same UPB code sync ONLY if (a) no UPB entry RUNNING from that
   tree (idle check), (b) Pocket Duplex allocation respected — code
   sync of the UPB tree does not touch Duplex repo/processes; if any
   doubt, defer dgx2 and record asymmetry. NEVER update while active.
3. STIT pin on workers STAYS 8b9631f tonight (deploy candidate branch
   nowhere until pin-bump GO + byte-identical fixture replay; PR
   mynah-org/mynah-stit#1 carries the candidate).
4. Re-verify keeper/budget/disk on dgx1; then roadmap D0.
GitHub: UPB main pushed (14319ad9 lineage); UPB has NO CI workflows
configured (verified gh workflow list empty) — local suites are the
evidence. STIT PR #1 CI: check result recorded at window close.

## Night 2026-12-27→28 (LAN, autonomous) — resumable status

Owner approved gallery structure + PDF. Quota-safe mode: deterministic
waits, batched checks, STATE-first persistence. DGX1=UPB, DGX2=Duplex
(untouched). Budget guard snapshot pre-night 228.153/380 GPU-h.

Deliverables secured on Mac (2026-12-27 date kept):
- `~/Downloads/UPB_listening_20261227.zip` sha256 7ba9c6560332e15e911c0f9cc156c842cb1d11ce800969a84624d8bc4dc0e0dc
  + extracted `UPB_listening_20261227/index.html`: 78 rows, 9 langs
  (D3b@3000-R1, ee831b2b…), QA ALL_OK, SHA256SUMS ok, zero private paths
  after generator scrub (commit a142ede6, 49 gallery tests green).
  UNCALIBRATED ASR warnings sit only inside Advanced <details>.
- `~/Downloads/UPB_project_overview_20261227_final.pdf` 8pp sha256
  0f2f4c529a772609d971744ac3f7902a7f91b05f1b738f562ebbeb4ba28e9360.
  Refresh gallery_stats after 12-lang manifest lands (9→12).

Queue (dgx1, FIFO after PLAST): PLAST@250 S11 ES+DE PASS; S23 E250 GEN
PASS (SCORE running 22:09); then S23 DE250, SA-G27 SW/XH/YO + EXPVAR,
FREECAP27, A0 (TA + HICOND), KAVEL1 ×9, Gate1 TAMIL1G1-AR500, interp
PLAST-L4I ×8 (checkpoint paths fixed to staging-stage0 interp pts).
PLAST screen partial: reviews/20261227_prep/stage0/plast_screen_partial.json
(S11: L4@250 ES 0.0922 vs L3@500 0.0881; @500 mixed by seed).

Hindi: extraction-3 (full hull, timeout 2400s from 21:46) + parallel
hull_small extraction (hi_tokens3.jsonl) both running 22:09; on token
file landing → recalibrate Hindi probe (ta_probe_multiclass) → A0 readout.

NEXT on wake: (1) G27 gens → scripts_newrows → score (zipa+omni) →
merge/combine → build 96-row pack → QA → replace Downloads ZIP/index;
PDF gallery_stats refresh + rebuild _final (same date). (2) PLAST screen
verdict + interp readout. (3) FREECAP27 oracle pass. (4) KAVEL readout2
+ paired bootstrap/Manski. (5) Gate1 AR vs parent 0.2648. (6) Independent
gallery review. (7) Close-out: PLAN §13.40, ledger, budget snapshot,
commit/push/CI, morning recap. Gallery scoring/build scripts:
reviews/20261227_gallery_lan/scripts_*.py (worker staging-gallery27).

## Night close-out 2026-12-28 00:50 CET (supersedes NEXT list above)

Detail: `reviews/20261227_night2/NIGHT2_RECEIPT.md`, PLAN §13.40,
ledger 471 (S74-04..07). Budget guard 230.23/380 used, 149.77 left.
DGX1 queue drained of this night's chain (Gate1 BLOCKED by
contract, interp recovered+scored); DGX2 untouched.
Deliverables on Mac: `UPB_listening_20261227.zip` sha 4e8429d0…
(96 rows/12 langs, QA ALL_OK) + `UPB_project_overview_20261227_final.pdf`
sha 5f3eb4aa… (8 pp). Verdicts: KAVEL labial EJ acquired ≤500 steps
(velar unestablished, n=17); PLAST L3 adoptable, L4-LRA rejected by
screen+interp; residual free-run G1 FAIL (EOS tap carries
completion); Gate1 blocked on provenance identity; A0/Hindi
inconclusive-small. Next LAN: velar-enlarged KAVEL cell, Gate1
identity recovery, pipeline redeploy (S74-03), dgx2 sync when free.

## Update 2026-12-29 (permanent EOS architecture window; PLAN §13.45)

HEAD 70ca66e2 at writing. Ledger 492 findings (S74-25/26/27 added,
consistent). DGX1: keeper fixed version deployed + cron healthy
(--check HEALTHY; live renewal after expiry STILL UNOBSERVED — worker
restarted manually ~05:06Z 12-29, expiry ~13:06Z; verify renewal with
PENDING work present). DGX2 untouched (Pocket Duplex).
Budget: standalone/budget.py EST OUT order (fresh read
2026-12-29T10:20Z) 233.566/380 used, 146.434 remaining, consistent
with the 231.267 §13.44 close-out (+~2.3h C2 window). ERRATA: the
214.676/217.396 figures recorded earlier in this section were a
stale 2026-12-24 output file read by mistake (wrong argv order
failed silently); corrected here, no conclusion depended on them.
Disk dgx1 ~397G free at last check.

Torture battery v1 OFF/ON R2 COMPLETE (616 gens, all PASS):
served trail>2s 0/616 all languages (native 9.9%, p99 21.9s),
served p95 1.04s, adjudicated content cuts 11/616 (1.79%).
Gates: (1) PASS, (2) p95 FAIL, (3) cuts FAIL → v1 controller NOT
adopted as release fail-safe (ledger S74-25 updated). Panel prompt
repair: 102 rows filled — mls23split/prompt 40, ebtrim 2,
mls23prompt 60. DGX1 queue now empty; keeper HEALTHY at last check
(06:56Z; expiry ~13:06Z not yet reached — live renewal STILL owed).
CTRL94 verdict (S74-25): RMS-activity controller frontier — v1 kills
>2s tails (0% vs 12.8% native) at 2/188 content cuts; ONF 6.91% tails
at 1 confirmed cut. Adoption awaits torture readout
(`torture_readout.py`, deployed /tmp on dgx1). Controller is fork-only;
nothing integrated into serving.
Gate (iii) closed with strict-fail/mechanism-pass recorded (S74-27).
NOT verified: keeper live renewal after expiry (expiry ~13:06Z;
queue empty at last check 10:20Z), dgx2 ledger sync asymmetry (dgx2
untouched; r11 not deployed there), retention cells under torture run.
C2 shootout COMPLETE (2026-12-29): implementation Neon-reviewed
(5 blocking fixed), pool labeled (5323 rows), arms A0/A1 500 steps,
battery readout kill(ii) FIRED (trail>2s CI includes 0), kill(iii)
not fired, kill(i) measured: head tracks progress free-running
(MAE 0.039 vs clock 0.144) but has no stop authority — verdict
NEGATIVE as tested (S74-28). Trainer r11/C2PROG11 registered and
installed on dgx1 (23/38 gates COMPLETE, zero regressions; worker
evidence v11 COMPLETE 107 passed, 28/28 mutations). Next mechanism
needs its own preregistration: M1 v2 on-manifold EOS supervision
or head-as-controller-signal variant. DGX1 queue empty, keeper HEALTHY.

Mac-only C3 preparation COMPLETE (2026-12-29, no SSH/GPU): controller
+ replay implemented and Neon-fixed (6 blocking items closed; 132
tests pass incl. objective3/anchors/budget-fresh), Helium XHigh
historical adjudication reconciled, C2 forensic + Arabic audits,
M1 v2 prereg, LAN plan written (`reviews/20261229_c3/`). Ledger
497 findings (S74-29 C0→A0 unexplained control gain/H3, S74-30
within-item AUC degenerate, S74-31 pool mask-not-drop). NOT verified:
controller on real audio (SYNTHETIC-ONLY), keeper live renewal,
8add09fc CI outcome, dgx2 r11 deployment. Budget 233.566/380 GPU-h
unchanged. Next LAN window starts at LAN_PLAN.md step 0 (r12
registration + redeploy), then Gate-0 capture audit.

H3 investigation COMPLETE (2026-12-29 Mac-only, `reviews/20261229_h3/`):
C0→A0 gain proven real but unattributed (trim×filter×coverage confound
+ EMA-window variance; S74-32); silence-prior strong form refuted only
vs uncalibrated STIT ends (S74-33); EOS-aware preprocessing contract
v0.1 provisional + validator (24 tests, Neon fixes applied, Helium
amendments pinned). LAN_PLAN step 5 rewritten Stages 0–3 (L2 first,
A0−L2 pure trim contrast; P1 config read is the hard gate). Ledger
499 findings. NOT verified: H3 attribution (LAN Stages 0–3), detector
calibration on worker audio, STIT pin 8b9631f3 source check, C3 on
real audio, keeper live renewal. Budget unchanged 233.566/380 GPU-h.
Nothing ran on a worker; Dec-27 deliverables untouched.

EMA audit COMPLETE (2026-12-29 Mac-only, `reviews/20261229_ema/`):
ramped EMA = delivery-only trailing ~100-step average at 500-step
forks (parent 1.7e-18); Helium: trough untestable, late degradation
implausible (EMA mitigates), EOS secondary-variance only (S74-34).
LAN_PLAN Step 5b added (E-hist RAW reads before any EMA arm).
EOS-by-construction round COMPLETE (`reviews/20261229_arch/`):
Helium H-v0/I-v1 withdrawn under Neon challenge; adopted M-R2
(R_cap+ Tier-1 implemented as controller preset R + capped_remaining
label; G-50Hz-v2 Tier-2 DP prototype with measured kappa_skip
minimum-duration fix) (S74-35). Ledger 501 findings. NOT verified:
r_cap end accuracy, trained G emissions, Mimi lag, EMA E-hist reads,
C3 on real audio, keeper renewal. Budget unchanged 233.566/380 GPU-h.
Next LAN window: r12/redeploy → H3 Stage-0 preflights (P1 hard gate)
→ Gate-0 fused with Stage-1 probes → L2 → Tier-1 R_cap probe.

M-R2 consolidation COMPLETE (2026-12-29 Mac-only,
`reviews/20261229_mr2/`): end-to-end protocol + permanent-resolution
contract written; Mimi audit (75 Hz encoder rate, waveform is the
genuine acoustic evidence); DP v2 rewritten after Helium/Neon REJECT
(correct CTC graph, backtrace latch, geminate-safe, brute-force
exact) and integrated as controller preset M2 with fail-closed
Tier-2 gating. Ledger 502 findings (S74-36 PATCHED). Suite 236 green.
NOT verified: trained G emissions, threshold calibration, Mimi
impulse lag, R_cap end accuracy, anything on real audio. Default
inference unchanged. LAN_PLAN Step 6b is now the Stage 0–5 ladder.
Budget unchanged 233.566/380 GPU-h.

- 2026-12-29 prep window committed: opt-in M-R2 serving integration (Neon B1-B11 fixed), tiny-verifier bench, Helium Track-C NO-GO + 2 DP fixes, overnight runbook F0-F8 in LAN_PLAN. 205 Mac tests green, ledger 503. Next: LAN F0 preflight (keeper/budget/disk, P1 config read, r12) then Gate-0.

## Notte LAN 2026-12-29/30 — F0 completa, Gate-0 H1 FIRED, R_cap+ in coda

- **F0 DGX1:** backup pre-pull verificato (tarball + patch dirty,
  `~/upb-local-backup-20261229-night/`); pull `f00b87db→cafb30e0` con
  stash/aside (progress_labels DGX = sottoinsieme Mac); symlink
  `experiments/{r9,nc1,prosody,s1}→tools/` riparati; budget autoritativo
  **233.566/380** (146.434 residui); disco 376G liberi. Bundle privato
  rsyncato e verificato **75/75 hash OK** su DGX1 (digest manifest
  `3ec6a718…`). Trainer objective3 `ff22e296…` (= r11 + fix portabilità,
  C2/guided già presenti) attivo su entrambi.
- **P1:** checkpoint D3b@3000-R1 (`SEQSTEP5D3BAR-S23R1/checkpoint_003000.pt`)
  NON ha head di progresso (probe C2 separate in checkpoint A1).
- **Gate-0 (CPU):** H1 **FIRED** permanente — recall finestrato max 94%
  (τ=0,07), pause-FT 0, dip 0; head batte causal clock su
  pause-vs-terminal (ΔCI [+0,0026,+0,0355]). C3-min authority negata;
  replay dev = baseline da battere. Dettagli: receipt locale
  `reviews/20261229_c3/gate0/GATE0_RECEIPT.md`, ledger S74-38.
- **In coda:** `SA-N29-RCAP-S23` (POC R_cap+ capped k=12, matched A1,
  500 step). Keeper renewal a cavallo scadenza: UNVERIFIED finché il
  worker non scade con lavoro pendente (atteso ~05:10Z).
- DGX2 non toccato (Pocket Duplex).

## Notte LAN 2026-12-30 — readout intermedi e fix autonomia

- **RCAP batteria** (native, head diagnostiche): vs A0 trail>5s −2,66pp
  (CI esclude 0), vs A1 tutto inconclusivo; flow +1,09%. **Torture OFF**
  (616/arm): RCAP cap 0,65% vs D3A3000 3,08%, max trail 3,52 vs 5,52s.
- **RCAPCAP audit capped:** PR-AUC .956 vs clock .892; MAE terminale
  .0139 (frac .0322); recall finestrato max .940 → H1 resta fired.
- **H3 Stage-2 L2:** trimming accreditato (vedi ledger locale S74-40).
- **M1v2 head-level:** FR fine-tune migliora MAE held-out (.045→.034 frac;
  capped .254→.048); replay FR C@τ.05 complete .952 cut 0 (dev).
- **Fix monitor (P0):** causa = buffering awk downstream; qwatch v2
  unbuffered + smoke SIGKILL/stream_ended verdi; keeper fail-closed su
  coda illeggibile (69c3fed0). Dettagli: receipt locale MONITOR_RECEIPT.md.
  Renewal keeper ~05:11Z: verifica in corso stanotte (entry in coda).
- **Disco DGX1:** 367G→947G liberi (snapshot evacuation nov rimossi,
  owner-authorized; TFATTN 123G conservato, decisione aperta).
- Budget: 236.366/380 usati a 02:02Z.

## Notte LAN 2026-12-30 — FR smoke ON3 parity PASS, torture FR in coda

- **FR live wiring:** ON/ON2 falliti su device mismatch e poi su probe di
  parità fermato da FR (frame 32 vs bridge 34; contratto fail-closed
  corretto). Fix: stessa guardia `max_frames > 60` già presente per il
  controller RMS. `fr_gen.py` sha256 `6ce03cfd…f7ab` (Mac=DGX1).
- **ON3 PASS:** parità evaluator [34,34] diff 0.0 come OFF; 12/12 stop
  `controller_fr_progress`, prefissi latenti identici a OFF fino allo stop.
  Completeness resta **unverified**: smoke prova wiring/parità, non contenuto.
- **Torture OFF server-side PASS:** RCAP cap 0,65% vs D3A3000 3,08%, max
  trail 3,52 vs 5,52s; trail>2s paired +1,22pp CI [-0,52,+2,95]pp (misto).
- **In coda DGX1:** FRTORTURE OFF/ON × seed 11/29 + readout server-side
  `SA-N29-FRTORTUREOUT`. Receipt locale:
  `reviews/20261229_c3/gate0/FR_SMOKE_TORTURE_RECEIPT.md`.
- NOT verified: contenuto/cut della torture FR, renewal keeper ~05:10Z.
  DGX2 intatto; deliverable 27/12 intatti; nessun claim EOS risolto.

## Notte LAN 2026-12-30 — FR lockato FALLITO (cut 18,5%), pivot RMS12+VETO8

- **Torture FR lockata (616):** trail servita max 0,56s ma **cut3 18,51%**
  (xh 51,7%, en 33,3%). Authority FR-head **falsificata** a tau=0,07.
  Cut simili su train/test/never (21,7/20,0/17,3%): non è shift di item.
- **Cause misurate:** xh 11/12 item esclusi dal training head (click CTC
  unmapped); readout migliori (BCE/WD/asimmetrico/MLP, CV per item) non
  salvano (cut 14,5–22,9%, stessi item en falliscono ovunque); cursore
  attenzionale AUC 0,66 < kill 0,80. Backbone adaptation: HOLD (Helium #4).
- **Candidato successivo (replay esatto algoritmo live):** hangover 12 +
  veto EOS guidata -8, no floor. Dev cut3 0/188 (capture dev senza pause
  lunghe: evidenza debole), diagnostico torture cut3 2,44%.
- **In coda DGX1:** baseline OFF seed47/71 PASS; smoke RMS10/RMS12 PASS
  (prefissi identici OFF47); torture lockata RMS12 ON47/ON71 + readout
  server-side `SA-N29-RMS12OUT`. Kill: FAILED_BOUNDED>0, served gt2>0,5%,
  cut3>2,5%.
- Receipt locali: `gate0/FR_SMOKE_TORTURE_RECEIPT.md`,
  `gate0/HELIUM4_RECONCILIATION.md`. Keeper expiry 05:10Z ancora da
  verificare al confine. DGX2 intatto; nessun claim EOS risolto.

## Notte LAN 2026-12-30 (aggiornamento 03:35Z) — RMS12 PASS harness, floor arm FAIL, v2 in coda

- **RMS12+VETO8 lockato A1 (616, seed 47/71): PASS** su kill criteria
  (served gt2 0/616, cut3 proxy 1,30%, zero FAILED_BOUNDED). Sopravvivenza
  RCAP (seed 11/29): gt2 0/616, cut3 2,11% (sotto kill; yo = OFF degenerato).
- **Review Neon #2: HOLD per serving di default.** Difetti controller
  eval: median-collapse su silenzi eps>0, veto release su frame dispari
  stale, bypass max_frames<=60, parità streaming non verificata. Claim CTC
  declassato (0/8 frasi mancanti; 2 righe perdono 0,4–0,8s di coda attiva).
- **Fix applicati a `fr_gen.py`** (hash `2f930f07…`): floor RMS
  configurabile assoluto/relativo, stop solo su frame appena decodificati,
  try/finally sul hook capture. **Arm floor assoluto -60dB FALLISCE**
  il gate lockato (cut3 3,41% > 2,5%) pur con trascrizioni CTC complete
  sui nuovi cut en/xh campionati.
- **Candidato v2 (replay CPU):** hangover12 + veto guidata -10 + floor
  relativo 0,02×picco (sopra il rumore di silenzio Mimi ~3e-4, cut
  identici al no-floor ovunque). Lockato v2 in coda: A1 seed 83/97
  (baseline OFF nuovi), RCAP e D3A3000 seed 11/29, readout server-side.
- Entry floor-arm RCAP/D3 pendenti cancellate prima del dispatch;
  RCAP floor S11 (già in esecuzione) completa come dato singolo-seed.
- NOT verified: v2 lockato (in corso), renewal keeper 05:10Z (coda copre
  la finestra), pannello avversario short-utterance/pausa-lunga prima di
  qualsiasi promozione a serving default. DGX2 intatto.

## Notte LAN 2026-12-30 — RECAP FINALE (05:25Z)

- **Keeper renewal VERIFICATO:** worker scaduto 05:10Z (entry in corso
  completata PASS 05:10:34), keeper cron ha riavviato alle 05:20:01
  (nuovo pid, scadenza 13:20Z) e dispatchato l'entry pendente. Gap idle
  ~10 min (cadenza cron), nessun lavoro perso. Coda ora vuota, worker IDLE.
- **FR-head (tau=0,07): FALSIFICATA** come autorità di stop (cut 18,51%).
  Cause: dropout CTC unmapped su xh (11/12 item), readout refit non salva,
  cursore attenzionale AUC 0,66. Backbone adaptation HOLD (Helium).
- **Controller v2 (hangover12 + veto guidata -10 + floor relativo
  0,02×picco + gating fresco):**
  - A1 seed 83/97 PASS (cut 1,79%); seed 101/103 FAIL proxy (3,25%,
    yo-degenerato; non-yo 1,08%); seed 105 cut 0,32%. Combinato A1:
    served gt2 **0/1232**, zero FAILED_BOUNDED su A1.
  - RCAP PASS (cut 2,11%); D3A3000 FAIL formale (cut 5,03% + 1 bounded
    esplicito; adjudicazione CTC: contenuto completo, OFF degenerato).
  - Pannello short avversario PASS (48 gen, zero hang, gt2 0).
  - Adjudicazione CTC su ~25 righe cut campionate: contenuto ON completo
    in tutte; i "cut" sono in stragrande maggioranza babble/ripetizioni
    native che il controller tronca. Resta il caveat Neon: recognizer non
    calibrato per yo/xh; 2 righe perdono code attive 0,4–0,8s.
- **Stato:** HOLD per serving di default (Neon): integrazione nel bridge
  di serving reale + strati avversari pausa-lunga/CFG mancanti. EOS nativo
  NON riparato; Track C (prevenzione H3 + supervisione end-aligned) aperti.
- **Budget:** ultima misura guard 236,366/380 a 02:02Z; tempo GPU da
  timestamp di coda dalle 21:10Z = 3,744h su 58 entry (stima totale
  ~237–238/380, ~142 rimanenti; riconciliazione autoritativa pendente —
  le entry di eval non scrivono budget_guard).
- **Bug operativi aperti:** entry readout create da JSON Mac falliscono
  il dispatch worker (KeyError '"status"', WORKER_EXCEPTION) — i readout
  sono stati ricalcolati deterministicamente su CPU; fix del pattern di
  creazione entry da fare. DGX2 intatto; deliverable 27/12 intatti.
- Receipt locali: `gate0/RMS12_VERDICT_RECEIPT.md`,
  `gate0/HELIUM4_RECONCILIATION.md`, `gate0/neon2/NEON_RECONCILIATION.md`,
  JSON readout in `gate0/`.

## Mattina LAN 2026-12-30 — integrazione bridge + pack (07:30Z)

- **Bridge RMS12v2 opt-in integrato** in `inference/upb_tts.py` (default OFF).
  SMOKE3: OFF latenti/wav esatti vs bridge pristine (4 item A1). Review Neon
  (neon3) HOLD con 3 blocking verificati: `increment_steps` mancante nel
  decode Mimi a chunk (root cause, fr_gen:301), `ctrl_failed` morto,
  test synthesize assenti (helper-level aggiunti; mock-model completi aperti).
- **Port semantica fr_gen esatta** (commit 31848195): SMOKE4 aveva ON 5/7
  (stop 2–4 frame prima sui casi quiet-tail); dopo il port **SMOKE5 ON/OFF
  esatti 7/7** vs readout locked fr_gen (A1). RMS trace vs one-shot = 0.0.
- **Budget guard autoritativo: 244.969/380 usati, 135.03 rimanenti** (06:19Z,
  file merged+peer; +~0.25h mattutini non ancora nel sync 03:02Z).
- **Pack comparativo Dec27 rigenerato** su D3b@3000-R1 via bridge (REGEN96C:
  ON 28 stop controller, 898 frame di coda rimossi; OFF vs render Dec27
  49/96 byte-esatti — divergenza numerica evaluator, braccio boff/bon è il
  contrasto pulito same-engine). Pack locale
  `reviews/20261230_morning/packs/pack_cmp30` (288 righe, SHA verificati,
  screenshot ispezionata). Originali 27/12 intatti.
- **Pack cieco cut-case** (8 coppie OFF/ON, frame ON identici al locked):
  reference/prompt withheld per licenza non receipted (mls23clean,
  registry licence_exact=null). Chiave locale-only in
  `reviews/20261230_morning/blind8b/blind_key.json` — ascolto umano pendente.
- **IN CORSO:** SA-N30-BRIDGETORTURE locked su D3b (308×2 seed×2 bracci,
  kill-line pre-registrate identiche al locked A1). Verdetto pendente.
- **HOLD** invariato: default-on serving e promozione HF richiedono verdetto
  torture D3b + gate contenuto + GO owner esplicito. Ledger build: pendente.
- **Bridge torture locked D3b@3000-R1: FAIL preregistrato** (cut3
  28/616=4.55% > 2.5%; yo 11/de 6/xh 4). Served gt2 **0/616** (max trail
  1.04s) vs native gt2 14.61% — il meccanismo trasferisce, il proxy cut
  su D3b resta dominato da code OFF degeneri. FAIL conservato, soglie
  intatte. Pack cieco sui 28 cut: `packs/pack_blind30b` (chiave locale).
  Default-on resta HOLD; nessun pacchetto RC (gate non tutti passati).

## 2026-12-30 autonomous window (owner listening pending, DGX1 only)

Owner listening remained a promotion gate, not a research blocker. Listening
packs and blind keys untouched; DGX2 untouched; controller default-OFF.
Budget authoritative guard 2026-12-30T12:57Z: **251.423/380h used, 128.577
remaining** (COMPLETE; receipt in reviews/20261230_auto/ledger/). Queue
empty at close: idle-no-safe-work (next items need owner listening, human
labels, or preregistered fixes below). Keeper expires ~14:20Z, cron renews.

- **Serving**: mock-model synthesize() suite (22 tests: streaming cadence,
  increment ordering, CFG batching, cancellation/exceptions, isolation) +
  Helium Tier-1 fixes (final/partial decode checks, atomic chunk rollback,
  latch, cfg guards, exposed veto cap) — 49/49 DGX1 CPU, mutation killed,
  commit 10c94ddd. GPU bench (3 attempts, 2 preserved failures): SMOKE5 7/7
  post-Tier-1; ctrl decode median 0.832 ms/fed frame, +0.051s/utterance
  median overhead, −0.206s when cutting. Receipts in
  reviews/20261230_auto/serving/ (BENCH_RECEIPT.md).
- **qwatch**: permanent lifecycle (bounded exit on terminal, --follow,
  bounded retries) + dispatch-render regression tests; public CI 1096 passed.
  Deployed and smoked on DGX1.
- **Dec27 47/96**: resolved — complement of 49/96 byte-exact (29 length-diff
  + 18 same-length), evaluator-vs-bridge numerics divergence, chain verified
  (reviews/20261230_auto/dec27/).
- **Ledger**: 520 findings (S74-41..53 + G12-01), deployed on DGX1 audit tree;
  gates ABSORB12 and C2PROG11 both COMPLETE (dc07-stamped build from clean
  worktree — tree-digest binding). Trainer revision r12 registered (v12/,
  DIGEST12 f3eb6223): the C2PROG11/r11 gate refused the absorber train entry
  fail-closed in seconds; nothing trained by that attempt.
- **EOS reassessment** (Helium XHigh + Neon High, reconciled): RMS12v2 stays
  diagnostic/interim; pause-vs-completion from RMS+scalar EOS is capped;
  V-B spec killed (66-class head). Relabel diagnostic: end-aligned labels do
  NOT rescue frozen Tier-1 (cut3 10.8–16.9%, Manski >8% all arms). V-A DP:
  latch 0/12 corrected clean refs → killed at default calibration (LLR signal
  real but uncalibrated; AUROC needs owner human labels). EOS dump: native
  EOS crosses threshold only after trailing silence (logit@+1 p50 −9.16).
- **Absorber EOS v1 NEGATIVE** (tested form only): TF gain +1.70 raw/+1.51 ema
  (< +2.0 bar, CIs exclude 0, pause-max flat); FR composite worse both reads
  (ema +1.6pp, raw +0.5pp, CIs include 0); premature-truncation guardrail
  kills both reads (raw +7.45pp, ema +3.72pp, CIs exclude 0). Seed-29 NOT
  unlocked. Receipt: reviews/20261230_auto/eos/ABSORBER_RECEIPT.md.
  Code default-off (9a22c2a5 + np-import fixes eab5a89c/3a27bc36).
- **Arabic Gate-0**: training pools MEASURED `Cː`-only for plain geminates
  (14,608 colon / 0 doubled; R1 == written IPA) — SEC_D doubling assertion
  contradicted (no counts in that receipt); Dec27 serving notation matched
  training, so Arm-B "corrected" CC deviates from training notation (blind
  pack outcome still valid for that variant; framing withdrawn). it training
  mixed by consonant class; de/fr/es/pt vowel-length only. Receipt:
  reviews/20261230_auto/arabic/GATE0_TALLY.md. Row-level D3b mix provenance
  still not traced.
- **H3**: training HOLD; contract fixes F1–F7 written
  (reviews/20261230_auto/eos/H3_CONTRACT_FIXES.md); TRIM_MARGIN gating
  verified already-correct in source. No H3 entry queued.
- **Content-completion evaluator**: independent prototype delivered
  (reviews/20261230_auto/completion/, 28 tests verified locally); abstains
  fail-closed for yo/xh and uncalibrated languages; real-data use awaits
  calibrated cells + human labels.

Next justified (all gated): owner listening verdicts (packs unchanged);
V-A calibration on disjoint dev split + human labels; H3 F1–F6 then seed-29
replication (5–12h); absorber higher-dose only as new preregistration;
rms12v3 arm (active-frame reference) as separate preregistration.

## 2026-12-30 next phase: structural completion + training contract (DGX1 only)

Owner listening still pending = promotion gate only. Packs/blind keys
untouched; DGX2 untouched; controller default-OFF. Budget guard
2026-12-30T14:13Z: **252.961/380 used, 127.039 remaining** (COMPLETE).
Queue empty at close (idle-no-safe-work: seed-29 replication is designed
but gated on the trajectory read below — now satisfied in form, still
needs owner budget GO in substance; see PREREGISTRATION.md).
Details/receipts: `reviews/20261230_next/`.

- **P0 contract v0.2** (`reviews/20261229_h3/preprocess_contract.py`, 36
  tests): F1 post-speech-frame invariant under declared ceil policy;
  F2 boundary-accurate kinds only corroborate (CTC spike never certifies
  quiet finals; two-sided STIT; TAIL_NOISE_SUSPECT + true-terminal
  invariant); F3 named verifier required, masked conservative route
  needs detector/VAD agreement (disagreement abstains), both-sided end
  bound, error-bound tightening on that route only; explicit boundary
  abstention counted per language. Neon BLOCKING holes fixed with
  regression tests (masked end-before-detectors fail-open example).
  Not yet deployed as authoritative pool gate.
- **Stats corrected** (Helium found one-sided TOST: true power at n=188
  is 0.0, required n=1071 not 773; Neon added ci90/degenerate-input/
  fail-closed fixes): `h3_stats.py` v2 + 8 tests. Ledger S74-54/55.
- **Exact sampler replay**: s*=485 for seed23 (validated vs config pool
  counts); but the **trajectory battery** (L2 EMA@100/250 saved-checkpoint
  reads, 0 training) shows drift ≈0.22pp/15 steps — the 15-step offset
  cannot explain +7.45pp. **Frames-matched rerun not justified, not
  queued** (S74-56/60, TRAJECTORY_RECEIPT.md). Seed-29 preregistration
  written (superiority claim; no ±2pp TOST at this panel size; training-
  seed aggregation via v2 rules) — DESIGN ONLY.
- **F6**: agreement study (STIT vs XLSR-mass within ±0.04s only 11.5%) —
  reframed honestly per Neon: agreement ≠ calibration, **gate OPEN**
  pending human anchor (192-row blind pack spec prepared). Orthogonal
  rescore replicates H3 gap +7.98pp under both scorers; D1 trim clipped
  0/96 mass-reference codas (S74-57).
- **P1**: Helium XHigh ranking — L_FP objective worth a corrected probe;
  representation present-but-not-extractable is the surviving diagnosis;
  RMS12v2 stays diagnostic. L_FP probe run: INCONCLUSIVE (optimization
  collapse; BCE-allpost replay observation is energy-label-bound
  hypothesis). Phone-end-labeled frontier rerun specified, 0 GPU-h (S74-61).
- **P2**: G0 measured — XLSR coverage fails on ar emphatics (36% rows),
  xh clicks (81% rows), pt nasals; all length contrasts collapse;
  fv2 feature table covers full D3b inventory (0 unknown). Calibrated
  verifier viable only as offline per-language adjudicator; G1/G2 gates
  specified, not run (FEASIBILITY.md + COVERAGE_G0.md).
- **P3 closed**: D3b consumed `ar_donor/R1.jsonl` (hash tie-verified in
  checkpoint; coordinator spot-check), 6,000 Arabic draws; training and
  serving both `Cː`; token audit: serving-vs-training segment OOV 0.0%
  all trained languages. Remaining Arabic questions (diacritization
  quality, emphatic realization, exposure) are evaluator/listening-gated
  (S74-58/59).
- **Ledger**: 528 findings (S74-54..61), deployed DGX1; gates ABSORB12 +
  C2PROG11 COMPLETE.
- **Ops finding**: standalone worker 8h expiry ~13:20Z stalled the queue
  (keeper renewal gap); restarted 13:56Z via `start_worker.sh`, all 6
  eval entries PASS, nothing lost. Battery cost ≈1.05 GPU-h.

Next justified (all gated): owner listening verdicts; seed-29 replication
(5–12h, needs owner budget GO); human anchor labeling pack (owner);
phone-end L_FP frontier probe (0 GPU-h, captures exist); G1/G2 verifier
gates (0–0.1 GPU-h); contract v0.2 pool rebuild only after anchor.
