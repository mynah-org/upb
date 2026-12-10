#!/usr/bin/env bash
# Test evidence for the audit ledger on THIS worker and THIS deployed revision (CPU only): the torch test suites and
# five source mutations of the objective that the tests must detect. Output: runs/AUDIT-EVIDENCE/tests_worker.json
# with the digest of v3/SOURCES.sha256, the passed / failed test ids and the mutation verdicts. Nothing deployed is
# modified: mutations are applied to a scratch copy.
# usage: run_audit_evidence.sh [REVISION_DIR]   (default v3 -> tests_worker.json; another directory, e.g. v4, holds a
#        later revision deployed BESIDE revision 3 -> tests_worker_<dir>.json; its tests and checkers are its own)
set -uo pipefail
V=${1:-v3}; SFX=""; [[ "$V" == v3 ]] || SFX="_$V"
R9=/home/gabriele/fable-upb-staging/regression/upb_native_r9
PYT() { CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=6 nice -n 15 /home/gabriele/mynah-s2s/.venv-v2/bin/python "$@"; }
OUT=$R9/runs/AUDIT-EVIDENCE; mkdir -p "$OUT"
( cd "$R9/$V" && sha256sum -c SOURCES.sha256 --quiet ) || { echo "deployed sources differ from SOURCES.sha256" >&2; exit 5; }
DIGEST=$(sha256sum "$R9/$V/SOURCES.sha256" | cut -d' ' -f1)
W=$(mktemp -d); cp -r "$R9/$V/upbn" "$R9/$V/tests" "$W/"; cp "$R9/$V/smoke_check.py" "$R9/$V/stage_smoke_check.py" "$R9/$V/payload_compare.py" "$W/"; rm -rf "$W"/*/__pycache__
( cd "$W" && PYT -m pytest -q tests/test_objective3.py tests/test_smoke_check.py tests/test_stage_smoke.py tests/test_payload_compare.py -rA -p no:cacheprovider > "$W/pytest.txt" 2>&1 ); RC=$?
PYT - "$W" "$OUT" "$DIGEST" "$RC" "$SFX" <<'PY'
import json, re, subprocess, sys, shutil
w, out, digest, rc, sfx = sys.argv[1:6]
txt = open(f"{w}/pytest.txt").read()
passed = sorted(set(re.findall(r"^PASSED (\S+)", txt, re.M))); failed = sorted(set(re.findall(r"^(?:FAILED|ERROR) (\S+)", txt, re.M)))
src = open(f"{w}/upbn/objective3.py").read()
MUT = {  # name: (text to replace, replacement, tests that must fail)
 "fixed_weight_returns_stored_value": ("        return input.new_full((*input.shape[:-1], 1), self.value)", "        return input.new_full((*input.shape[:-1], 1), 0.0752)", "gets_no_gradient_from_the_weight or is_constant_whatever"),
 "history_noise_corrupts_targets": ('        history = normalized + history_noise * torch.randn_like(normalized) * batch["mask"].unsqueeze(-1)', '        history = normalized + history_noise * torch.randn_like(normalized) * batch["mask"].unsqueeze(-1)\n        normalized = history', "history_noise_touches_inputs_only"),
 "history_noise_ignored": ("    if history_noise > 0 and model.training:", "    if False:", "history_noise_touches_inputs_only"),
 "contrast_keeps_voice_always": ("    keep_voice = torch.rand(B) >= voice_dropout if voice_dropout > 0 else torch.ones(B, dtype=torch.bool)\n    state = rng_snapshot(dev)", "    keep_voice = torch.ones(B, dtype=torch.bool)\n    state = rng_snapshot(dev)", "contrast_respects_voice_dropout"),
 "twin_fresh_dropout_draws": ("    rng_restore(state)\n    twin_emb = enc(twin_pack)", "    twin_emb = enc(twin_pack)", "contrast_shares_every_random_draw"),
 "margin_in_bare_units": ('    scale = float(getattr(model.flow, "p_equal", 1.0))', "    scale = 1.0", "contrast_margin_is_in_objective_units"),
 "contrast_history_noise_ignored": ("        c_history = normalized + c_delta", "        c_history = normalized", "contrast_history_noise_is_one_shared_draw"),
 "contrast_history_noise_per_text": ("    z_twin = run(twin_emb)", "    c_history = normalized + torch.roll(c_history - normalized, 1, 0)\n    z_twin = run(twin_emb)", "contrast_history_noise_is_one_shared_draw"),
 "contrast_history_noise_on_targets": ("    target = normalized[sel].float()\n    noise = torch.randn_like(target)", "    target = c_history[sel].float()\n    noise = torch.randn_like(target)", "contrast_history_noise_is_one_shared_draw"),
 "contrast_history_noise_on_padding": ('        c_delta = history_noise * torch.randn_like(normalized) * batch["mask"].unsqueeze(-1)', "        c_delta = history_noise * torch.randn_like(normalized)", "contrast_history_noise_is_one_shared_draw"),
 "contrast_history_noise_wrong_level_reported": ("        c_rms = float((c_history - normalized)[", "        c_history = normalized + 2.0 * c_delta\n        c_rms = float(c_delta[", "contrast_history_noise_is_one_shared_draw"),
 "contrast_history_noise_in_eval": ("    if history_noise > 0 and model.training:\n        c_delta", "    if history_noise > 0:\n        c_delta", "contrast_history_noise_is_one_shared_draw or contrast_without_history_noise_draws_exactly"),
 "contrast_history_noise_draws_when_off": ("    if history_noise > 0 and model.training:\n        c_delta", "    torch.rand(1)\n    if history_noise > 0 and model.training:\n        c_delta", "contrast_without_history_noise_draws_exactly"),
 "backbone_draws_not_shared": ("    rng_restore(body)                                          # same draws in the backbone for the twin, if it has any\n", "", "backbone_dropout_is_shared"),
}
if "c_history" in src:      # revision 4 text: two sites of the revision-3 mutations read differently there (same mutations)
    MUT["history_noise_ignored"] = ("    if history_noise > 0 and model.training:\n        history = normalized", "    if False:\n        history = normalized", "history_noise_touches_inputs_only")
    MUT["contrast_keeps_voice_always"] = ("    keep_voice = torch.rand(B) >= voice_dropout if voice_dropout > 0 else torch.ones(B, dtype=torch.bool)\n    c_history, c_rms", "    keep_voice = torch.ones(B, dtype=torch.bool)\n    c_history, c_rms", "contrast_respects_voice_dropout")
# revision 5: mutations of the encoder's vocabulary extension (file upbn/encoder.py), when the revision has it
enc_path = f"{w}/upbn/encoder.py"
enc_src = open(enc_path).read()
ENC_MUT = {
 "atomic_new_rows_not_unk": ("        weight = torch.cat([old, old[UNK].unsqueeze(0).expand(len(new), -1)], dim=0).clone()", "        weight = torch.cat([old, old[UNK + 1].unsqueeze(0).expand(len(new), -1)], dim=0).clone()", "atomic_extension_keeps_the_parent_function"),
 "atomic_old_rows_lost": ("        weight = torch.cat([old, old[UNK]", "        weight = torch.cat([old * 0.5, old[UNK]", "atomic_extension_keeps_the_parent_function"),
 "atomic_ids_shifted": ("            self.seg_to_id[x] = len(vocab) + 2", "            self.seg_to_id[x] = len(vocab) + 1", "atomic_extension"),
 "atomic_vocab_not_recorded": ("        self.cfg.atomic_vocab = vocab\n        return new", "        return new", "atomic_extension"),
 "atomic_extension_on_any_arm": ('        if self.arm != "atomic_fixed":\n            raise ValueError("add_segments is defined for the atomic arm only")', "        pass", "atomic_extension_survives_a_checkpoint or atomic_extension_edges"),
 "atomic_random_init_drawn": ("        grown = nn.Embedding(weight.shape[0], weight.shape[1], padding_idx=PAD, _weight=weight)", "        grown = nn.Embedding(weight.shape[0], weight.shape[1], padding_idx=PAD); grown.weight.data.copy_(weight)", "atomic_extension_edges"),
 "atomic_padding_row_trained": ("        grown = nn.Embedding(weight.shape[0], weight.shape[1], padding_idx=PAD, _weight=weight)", "        grown = nn.Embedding(weight.shape[0], weight.shape[1], _weight=weight)", "atomic_extension_edges"),
 "atomic_shared_vocab_edited": ("        vocab = list(self.cfg.atomic_vocab)", "        vocab = self.cfg.atomic_vocab", "atomic_extension_edges"),
 "atomic_stressed_key_accepted": ("        if stressed:", "        if False:", "atomic_extension_edges"),
 "atomic_sorted_order": ("        new = [x for x in dict.fromkeys(segments) if x and x not in self.seg_to_id]", "        new = sorted(x for x in dict.fromkeys(segments) if x and x not in self.seg_to_id)", "atomic_extension_edges"),
}
mut = {}
for name, (a, b, k) in MUT.items():
    if name.startswith("contrast_history_noise") and "c_history" not in src:
        continue                                    # revision 3 has no history noise in the contrast pass (ledger NA-I03)
    if src.count(a) != 1:
        mut[name] = "MUTATION_SITE_NOT_FOUND"; continue
    open(f"{w}/upbn/objective3.py", "w").write(src.replace(a, b))
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "tests/test_objective3.py", "-k", k, "-p", "no:cacheprovider"], cwd=w, capture_output=True, text=True)
    mut[name] = "DETECTED" if r.returncode == 1 and " failed" in r.stdout else "NOT_DETECTED"
open(f"{w}/upbn/objective3.py", "w").write(src)
acq_path = f"{w}/upbn/acquire3.py"
acq_src = open(acq_path).read()
ACQ_MUT = {  # trainer-side checks of the extension (pure function, tested without a model)
 "atomic_resume_flag_not_required": ("    if resume and bool(stored) != bool(flag):", "    if False:", "atomic_extension_is_checked_before_training"),
 "atomic_held_out_row_accepted": ("    if held:", "    if False:", "atomic_extension_is_checked_before_training"),
 "atomic_missing_row_accepted": ("    if missing:", "    if False:", "atomic_extension_is_checked_before_training"),
 "atomic_resume_rows_not_compared": ("    if resume and stored and not set(stored) <= set(donor_keys):", "    if False:", "atomic_extension_is_checked_before_training"),
}
if "def atomic_extension_problems" in acq_src:
    for name, (a, b, k) in ACQ_MUT.items():
        if acq_src.count(a) != 1:
            mut[name] = "MUTATION_SITE_NOT_FOUND"; continue
        open(acq_path, "w").write(acq_src.replace(a, b))
        r = subprocess.run([sys.executable, "-m", "pytest", "-q", "tests/test_objective3.py", "-k", k, "-p", "no:cacheprovider"], cwd=w, capture_output=True, text=True)
        mut[name] = "DETECTED" if r.returncode == 1 and " failed" in r.stdout else "NOT_DETECTED"
    open(acq_path, "w").write(acq_src)
if "def add_segments" in enc_src:
    for name, (a, b, k) in ENC_MUT.items():
        if enc_src.count(a) != 1:
            mut[name] = "MUTATION_SITE_NOT_FOUND"; continue
        open(enc_path, "w").write(enc_src.replace(a, b))
        r = subprocess.run([sys.executable, "-m", "pytest", "-q", "tests/test_objective3.py", "-k", k, "-p", "no:cacheprovider"], cwd=w, capture_output=True, text=True)
        mut[name] = "DETECTED" if r.returncode == 1 and " failed" in r.stdout else "NOT_DETECTED"
    open(enc_path, "w").write(enc_src)
ok = rc == "0" and not failed and len(passed) > 0 and all(v == "DETECTED" for v in mut.values())
res = {"schema": "upb-audit-test-evidence/1", "status": "COMPLETE" if ok else "FAILED", "where": "worker", "sources_digest": digest,
       "passed": passed, "failed": failed, "pytest_rc": int(rc), "mutations": mut}
json.dump(res, open(f"{out}/tests_worker{sfx}.json", "w"), indent=1)
print(json.dumps({k: v for k, v in res.items() if k != "passed"} | {"passed": len(passed)}, indent=1))
shutil.rmtree(w, ignore_errors=True)
sys.exit(0 if ok else 4)
PY
