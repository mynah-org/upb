# revision 6 (ledger D12-16): mutations of the detached hinge, the local twin anchor and the retention term; each must
# be detected by tests/test_objective6.py
R6_OBJ = {
 "r6_keep_under_donor_language": ('        null_pack = {**twin_pack, "lang_ids": torch.zeros_like(twin_pack["lang_ids"])}', "        null_pack = twin_pack", "keep_anchors"),
 "r6_keep_on_true_text": ("        s_emb = enc(null_pack)", '        s_emb = enc({**batch["pack"], "lang_ids": torch.zeros_like(twin_pack["lang_ids"])})', "keep_anchors"),
 "r6_keep_on_all_frames": ("        keep_term = local_anchor(z_keep, tz, sel)", "        keep_term = local_anchor(z_keep, tz, mask)", "keep_anchors"),
 "r6_twin_error_differentiated": ("    if detach_twin:\n        with torch.no_grad():", "    if detach_twin:\n        with torch.enable_grad():", "detached_twin"),
 "r6_retention_selected_by_student": ('    sel = frame_selection(tz_edit, tz_true, batch["mask"], frame_frac)', '    sel = frame_selection(z.detach(), tz_true, batch["mask"], frame_frac)', "retention_anchors"),
 "r6_retention_target_true_text": ("    term = local_anchor(z, tz_edit, sel)", "    term = local_anchor(z, tz_true, sel)", "retention_anchors"),
 "r6_anchor_not_scale_free": ("    return ((z.float() - tz.float()).square().mean(-1, keepdim=True) * m).sum() / n / scale.clamp_min(1e-8)", "    return ((z.float() - tz.float()).square().mean(-1, keepdim=True) * m).sum() / n", "local_anchor_is_scale_free"),
 "r6_empty_selection_writes_nan": ("    if bool(sel.any()):", "    if True:", "survives_an_empty_selection"),
 "r6_anchor_shifts_the_random_stream": ("        rng_restore(after)\n        keep_term", "        keep_term", "leave_the_value_and_the_random_stream"),
 "r6_tensor_in_the_metrics": ('        terms["keep"] = keep_term', '        terms["keep"] = keep_term; out["keep_term"] = keep_term', "leave_the_value_and_the_random_stream"),
}
R6_ACQ = {
 "r6_checkpoint_resumed_as_revision5": ("    if stored_config is not None and revision6_on(stored_config):", "    if False:", "resume_is_refused"),
 "r6_resume_with_terms_allowed": ("    if revision6_on(a):\n        return f\"--resume with", "    if False:\n        return f\"--resume with", "resume_is_refused"),
 "r6_reversed_pairs_accepted": ("        if wrong:", "        if False:", "inconsistent_revision6"),
 "r6_self_mapping_pair_accepted": ("or parts[0] == parts[1] or", "or", "pairs_are_validated"),
 "r6_retention_without_donor_rows": ("    if a.retain_weight > 0 and not a.donor_share > 0:", "    if False:", "inconsistent_revision6"),
}
for _path, _muts in ((f"{w}/upbn/objective3.py", R6_OBJ), (f"{w}/upbn/acquire3.py", R6_ACQ)):
    _src = open(_path).read()
    for name, (a, b, k) in _muts.items():
        if _src.count(a) != 1:
            mut[name] = "MUTATION_SITE_NOT_FOUND"; continue
        open(_path, "w").write(_src.replace(a, b))
        r = subprocess.run([sys.executable, "-m", "pytest", "-q", "tests/test_objective6.py", "-k", k, "-p", "no:cacheprovider"], cwd=w, capture_output=True, text=True)
        mut[name] = "DETECTED" if r.returncode == 1 and " failed" in r.stdout else "NOT_DETECTED"
    open(_path, "w").write(_src)
