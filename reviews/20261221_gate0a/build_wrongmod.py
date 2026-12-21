#!/usr/bin/env python3
"""Wrong-modifier falsifier batch (dgx2): synthetic donor panel + entries.

For each PT pair: wrong-mod IPA = host IPA with the single differing
whitespace word replaced by the mod word with its nasal tilde swapped
for a length mark (or vice versa). Pairs where the string rule does not
apply are skipped and recorded (missing stratum, bounds reported).
Synthetic pairs are captured in pair mode (prefill, L12); patch cells
(created direction only) transplant from the synthetic donor capture
via donor_pairing + anchored.wrong_modifier (donor coordinates from the
capture's own segments). argv[1]=panel jsonl, argv[2]=out dir.
"""
import json
import sys
from pathlib import Path

panel_path = Path(sys.argv[1])
out_dir = Path(sys.argv[2])
out_dir.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
rows = [json.loads(l) for l in panel_path.read_text().splitlines() if l.strip()]
by_fn = {r["filename"]: r for r in rows}
bases = sorted({r["filename"][: -len("__base")] for r in rows if r["filename"].endswith("__base")})
assert len(bases) == 15, len(bases)

TILDE = "̃"
LONG = "ː"


def wrong_ipa(host_ipa, mod_ipa):
    """Symbol-level wrong-modifier IPA: host symbols with the single
    differing symbol replaced by its length-marked twin (tilde<->length
    swapped inside that one symbol only). Re-segmentation at capture/
    patch time re-verifies geometry fail-closed."""
    from upbn import encoder as _enc
    from upbn import phonetics_v2 as _v2
    cfg = _v2.SegmenterConfig()
    ht = _enc._segment_tokens(_v2.normalize_ipa(host_ipa, cfg), cfg, False)
    mt = _enc._segment_tokens(_v2.normalize_ipa(mod_ipa, cfg), cfg, False)
    hs = [t.text for t in ht]
    ms = [t.text for t in mt]
    if len(hs) != len(ms):
        return None, f"symbol counts differ {len(hs)} vs {len(ms)}"
    diffs = [i for i, (a, b) in enumerate(zip(hs, ms)) if a != b]
    if len(diffs) != 1:
        return None, f"{len(diffs)} differing symbols"
    i = diffs[0]
    sym = ms[i]
    if TILDE in sym:
        wrong = sym.replace(TILDE, LONG)
    elif LONG in sym:
        wrong = sym.replace(LONG, TILDE)
    else:
        return None, f"no tilde/length mark in differing symbol {sym!r}"
    wsyms = list(hs)
    wsyms[i] = wrong
    words = {}
    for tok, symv in zip(ht, wsyms):
        words.setdefault(tok.word_index, []).append(symv)
    wipa = " ".join("".join(words[k]) for k in sorted(words))
    return wipa, f"symbol {i}: {hs[i]!r} (mod {sym!r}) -> wrong {wrong!r}"


synth_rows, built, skipped = [], [], []
for base in bases:
    host = by_fn[base + "__base"]
    mod = by_fn[base + "__replace_nasal"]
    wipa, why = wrong_ipa(host["ipa"], mod["ipa"])
    if wipa is None:
        skipped.append({"base": base, "reason": why})
        continue
    sbase = base + "__wrongmod"
    sh = dict(host); sh["filename"] = sbase + "__base"
    sm = dict(mod); sm["filename"] = sbase + "__replace_nasal"; sm["ipa"] = wipa
    synth_rows += [sh, sm]
    built.append({"base": base, "synth_base": sbase, "rule": why})
print(f"built {len(built)} synthetic pairs; skipped {len(skipped)}")
for s in skipped:
    print("SKIP", s)

CKPT = "/home/gabriele/upb-runtime/exp/nc1/SEQSTEP3TRIM25P-S23/train/checkpoint_000500.pt"
STAGE = "/home/gabriele/upb-runtime/staging-wrongmod"
PANEL_ORIG = "/home/gabriele/upb-runtime/staging-ptpatch/pt_nasal_pairs.jsonl"
PANEL_SYNTH = f"{STAGE}/panel_wrongmod_synth.jsonl"
PANEL_FULL = f"{STAGE}/panel_wrongmod_full.jsonl"
EVAL = ("$HOME/upb-runtime/pinned/eval_0e369e685f9c7307e12294c1d6da089375565402_"
        "upbn_e58f996bf14dcca6486fed1dcf2f507a47853f05/eval_upb_native.py")
MODEL_DIR = "$HOME/fable-upb-staging/regression/upb_native/english24l"
POCKET = "/home/gabriele/upb-remote-evacuation-20261129/upb-pocket-tts"
PHON = "/home/gabriele/upb-remote-evacuation-20261129/upb-remote"
CAP_OUT = "/home/gabriele/upb-runtime/exp/nc1/PTPREFILL-CAPTURE-WRONGMOD"
PY = "/home/gabriele/mynah-s2s/.venv-v2/bin/python"
result_snippet = (
    "python3 -c 'import json,sys; r=int(sys.argv[2]); "
    "json.dump({{\"status\":\"COMPLETE\" if r==0 else \"FAILED\",\"rc\":r,\"log\":sys.argv[1]}},"
    "open(sys.argv[3],\"w\"),indent=1)' {run_dir}/gen.log $rc {run_dir}/results.json"
)

(out_dir / "panel_wrongmod_synth.jsonl").write_text(
    "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in synth_rows))
(out_dir / "panel_wrongmod_full.jsonl").write_text(
    "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows + synth_rows))
(out_dir / "wrongmod_manifest.json").write_text(
    json.dumps({"built": built, "skipped": skipped}, indent=1, ensure_ascii=False) + "\n")
hosts_built = [b["base"] + "__base" for b in built]
(out_dir / "items_capture_wrongmod.json").write_text(
    json.dumps([b["synth_base"] for b in built]) + "\n")
(out_dir / "items_hosts_wrongmod.json").write_text(json.dumps(hosts_built) + "\n")

cap_cmd = (
    f"UPB_STAGE_ESTIMATE_H=0.3 {PY} $HOME/upb/experiments/prosody/activation_capture.py"
    f" --checkpoint {CKPT} --panel {PANEL_SYNTH} --mode pair"
    f" --items {STAGE}/items_capture_wrongmod.json --out-dir {CAP_OUT} --prefill-capture"
    f" --layers transformer.layers.12 --layers encoder_output --layers z_pre_eos --layers flow_net"
    f" --evaluator {EVAL} --model-dir {MODEL_DIR} --pocket-root {POCKET}"
    f" --phoneme-root {PHON} --weights ema > {{run_dir}}/gen.log 2>&1; rc=$?; {result_snippet}"
)
cap_id = "SA-E1-DGX2-WRONGMOD-CAPTURE-1"
entries = [{"id": cap_id, "command": cap_cmd, "status": "PENDING", "depends": []}]

donors = {b["synth_base"]: f"{CAP_OUT}/{b['synth_base']}__capture.npz" for b in built}
pairing = {b["base"]: b["synth_base"] for b in built}
for alpha in (1.0, 0.5):
    spec = {
        "schema": "upb-activation-patch/1",
        "name": f"gate0b-wrongmod-l12-a{alpha}-host<-mod",
        "checkpoint": CKPT,
        "donor_checkpoint": CKPT,
        "donor_captures": donors,
        "donor_pairing": pairing,
        "direction": {"target": "host", "donor": "mod"},
        "anchored": {"mode": "A1", "k": 1, "wrong_modifier": True},
        "sites": [{"layer": "transformer.layers.12", "alpha": alpha}],
        "note": (f"Track C wrong-modifier falsifier L12 alpha={alpha} "
                 "(synthetic same-host wrong-modifier donor; cf. Gate-0b A1 "
                 "positive control at L12)"),
    }
    spec_name = f"spec_wrongmod_L12_a{alpha}_host.json"
    (out_dir / spec_name).write_text(json.dumps(spec, indent=1, ensure_ascii=False) + "\n")
    out_run = ("/home/gabriele/upb-runtime/exp/nc1/"
               f"PTPREFILL-WRONGMOD-L12-a{alpha}-host")
    cmd = (
        f"UPB_STAGE_ESTIMATE_H=0.2 {PY} $HOME/upb/experiments/prosody/activation_patching.py"
        f" --spec {STAGE}/{spec_name} --checkpoint {CKPT} --panel {PANEL_FULL}"
        f" --items {STAGE}/items_hosts_wrongmod.json --out-dir {out_run}"
        f" --model-dir {MODEL_DIR} --pocket-root {POCKET} --phoneme-root {PHON}"
        f" --evaluator {EVAL} --weights ema > {{run_dir}}/gen.log 2>&1; rc=$?; {result_snippet}"
    )
    entries.append({
        "id": f"SA-E1-DGX2-WRONGMOD-L12-a{alpha}-HOST-1",
        "command": cmd,
        "status": "PENDING",
        "depends": [cap_id],
    })

(out_dir / "wrongmod_entries.json").write_text(json.dumps(entries, indent=1) + "\n")
print("built:", [e["id"] for e in entries])
