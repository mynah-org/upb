"""Stage smoke verdict (v3/stage_smoke_check.py): each new option combination of a stage must be seen active on the
real model before the stage is released; an inactive path, a wrong scope or a short log must fail."""
import importlib.util
from pathlib import Path

import pytest

pytest.importorskip("torch")
HERE = Path(__file__).resolve().parents[1]
PATH = next(p for p in (HERE / "experiments" / "r9" / "v3" / "stage_smoke_check.py", HERE / "stage_smoke_check.py") if p.exists())
spec = importlib.util.spec_from_file_location("stage_smoke_check", PATH)
ss = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ss)
LAYERS = [f"layer_{i:02d}" for i in range(24)]
JOINT = LAYERS + ["flow_net", "out_eos", "input_linear", "out_norm", "speaker_proj_weight", "other_backbone", "upb_encoder"]


def run(groups, anchor=True, twin=True, frames=1.0, steps=2, donor=4, noise=0.0):
    tel = []
    for s in range(1, steps + 1):
        t = {"step": s, "flow_diag": 0.5, "flow_distill": 0.004 if s == 2 else None, "eos": 0.02, "grad_norm_by_group": {g: 0.1 for g in groups}, "donor_passes": 1 if donor else 0}
        t["flow"] = 0.75 * t["flow_diag"] + (t["flow_distill"] or 0.0)
        if anchor:
            t.update(anchor_z=0.0 if s == 1 else 1e-4, anchor_eos=0.0 if s == 1 else 2e-4)
        if twin:
            t.update(twin=0.05, twin_scale=0.75, twin_frames=frames)
        tel.append(t)
    return tel, {"recipe_revision": 3, "trainable_by_group": dict.fromkeys(groups, 1), "donor_rows_per_step": donor, "history_noise": noise}


def test_expected_paths_pass():
    assert ss.judge_case(*run(JOINT, twin=False, donor=0), {"joint", "anchor", "notwin"}, 2) == []
    assert ss.judge_case(*run(JOINT), {"joint", "anchor", "twin"}, 2) == []
    assert ss.judge_case(*run(["flow_net", "out_eos", "upb_encoder"]), {"head", "anchor", "twin"}, 2) == []
    assert ss.judge_case(*run([g for g in JOINT if g != "flow_net"]), {"nohead", "anchor", "twin"}, 2) == []
    assert ss.judge_case(*run([g for g in JOINT if g != "speaker_proj_weight"]), {"nospk", "anchor", "twin"}, 2) == []
    assert ss.judge_case(*run(JOINT, frames=0.25), {"joint", "twin", "local", "anchor"}, 2) == []
    assert ss.judge_case(*run(JOINT, anchor=False, twin=False, donor=0, noise=0.15), {"joint", "noanchor", "notwin", "histnoise"}, 2) == []


@pytest.mark.parametrize("name", ["anchor_missing", "anchor_never_positive", "anchor_not_zero_at_start", "twin_missing", "donor_rows_in_control", "scope_too_narrow",
                                  "head_not_frozen", "voice_projection_not_frozen", "short_log", "dead_group", "weight_not_fixed", "wrong_units", "not_local",
                                  "noise_off", "revision_2", "unknown_expectation"])
def test_inactive_or_wrong_paths_fail(name):
    tel, cfg = run(JOINT)
    expect = {"joint", "anchor", "twin"}
    if name == "anchor_missing":
        tel, cfg = run(JOINT, anchor=False)
    elif name == "anchor_never_positive":
        tel[-1].update(anchor_z=0.0, anchor_eos=0.0)
    elif name == "anchor_not_zero_at_start":
        tel[0].update(anchor_z=1e-3)
    elif name == "twin_missing":
        tel, cfg = run(JOINT, twin=False)
    elif name == "donor_rows_in_control":
        tel, cfg = run(JOINT, twin=False, donor=4); expect = {"joint", "anchor", "notwin"}
    elif name == "scope_too_narrow":
        tel, cfg = run(JOINT[5:])
    elif name == "head_not_frozen":
        expect = {"nohead", "anchor", "twin"}
    elif name == "voice_projection_not_frozen":
        expect = {"nospk", "anchor", "twin"}
    elif name == "short_log":
        tel = tel[:1]
    elif name == "dead_group":
        tel[1]["grad_norm_by_group"]["flow_net"] = 0.0
    elif name == "weight_not_fixed":
        tel[0]["flow"] *= 1.07
    elif name == "wrong_units":
        tel[0]["twin_scale"] = 1.0
    elif name == "not_local":
        expect = {"joint", "anchor", "twin", "local"}
    elif name == "noise_off":
        expect = {"joint", "anchor", "twin", "histnoise"}
    elif name == "revision_2":
        cfg["recipe_revision"] = None
    elif name == "unknown_expectation":
        expect = {"joint", "sideways"}
    assert ss.judge_case(tel, cfg, expect, 2), name


def test_stage_specific_expectations():
    tel, cfg = run(JOINT, anchor=False)
    cfg["twin_pairs"] = {"q": "k", "k": "q", "zˤ": "z", "z": "zˤ"}
    assert ss.judge_case(tel, cfg, {"joint", "twin", "noanchor", "sympairs"}, 2) == []
    cfg["twin_pairs"] = {"q": "k", "zˤ": "z"}
    assert ss.judge_case(tel, cfg, {"sympairs"}, 2)                                   # one direction only
    tel, cfg = run(JOINT)
    cfg.update(parent={"mode": "continuation_known_language"}, allow_existing_language=True, voice_dropout=0.2, donor_voice_dropout_effective=0.8)
    for t in tel:
        t["twin_dropped_voice"] = 3
    assert ss.judge_case(tel, cfg, {"joint", "anchor", "twin", "knownlang", "dvd"}, 2) == []
    assert ss.judge_case(tel, {**cfg, "parent": {"mode": "donor_admission_fork"}}, {"knownlang"}, 2)
    assert ss.judge_case(tel, {**cfg, "donor_voice_dropout_effective": 0.2}, {"dvd"}, 2)
    for t in tel:
        t["twin_dropped_voice"] = 0
    assert ss.judge_case(tel, cfg, {"dvd"}, 2)                                        # configured but never seen
    tel, cfg = run(JOINT, anchor=False)
    cfg.update(excluded_segments=["zˤ"], donor_rows_removed_excluded=37, twin_pairs={"q": "k"})
    assert ss.judge_case(tel, cfg, {"joint", "twin", "noanchor", "excluded"}, 2) == []
    assert ss.judge_case(tel, {**cfg, "twin_pairs": {"zˤ": "z"}}, {"excluded"}, 2)   # the held-out segment must not be in the margin
    assert ss.judge_case(tel, {**cfg, "donor_rows_removed_excluded": 0}, {"excluded"}, 2)


def test_history_noise_must_change_the_loss_against_its_reference_case():
    ref = run(JOINT, anchor=False, twin=False, donor=0)
    tel, cfg = run(JOINT, anchor=False, twin=False, donor=0, noise=0.15)
    for t in tel:
        t["flow_diag"] += 0.01; t["flow"] = 0.75 * t["flow_diag"] + (t["flow_distill"] or 0.0)
    assert ss.judge_case(tel, cfg, {"joint", "notwin", "noanchor", "histnoise", "noisechanges"}, 2, ref=ref) == []
    same, cfg2 = run(JOINT, anchor=False, twin=False, donor=0, noise=0.15)             # configured, but the loss is the reference's
    assert ss.judge_case(same, cfg2, {"noisechanges"}, 2, ref=ref)
    assert ss.judge_case(tel, cfg, {"noisechanges"}, 2)                                # no reference given


def test_revision4_margin_history_noise_is_measured_not_assumed():
    """Ledger NA-I03: a donor arm with history noise must show the noise ON THE MARGIN PASS'S history (measured level),
    and its clean reference must show exactly none; a revision-3 log (no such field) satisfies neither."""
    tel, cfg = run(JOINT, anchor=False, noise=0.15)
    for t in tel:
        t["twin_history_rms"] = 0.149
    assert ss.judge_case(tel, cfg, {"joint", "noanchor", "twin", "histnoise", "twinnoise"}, 2) == []
    assert ss.judge_case(tel, cfg, {"joint", "noanchor", "twin", "twinclean"}, 2) == ["expectation twinclean not met"]
    for bad in (0.0, 0.05, 0.3, None):                           # not applied, far too weak, far too strong, not reported (revision 3)
        for t in tel:
            t["twin_history_rms"] = bad
        assert ss.judge_case(tel, cfg, {"joint", "noanchor", "twin", "histnoise", "twinnoise"}, 2) == ["expectation twinnoise not met"], bad
    tel, cfg = run(JOINT, anchor=False)
    assert ss.judge_case(tel, cfg, {"joint", "noanchor", "twin", "twinclean"}, 2) == ["expectation twinclean not met"]       # field absent: not proven clean
    for t in tel:
        t["twin_history_rms"] = 0.0
    assert ss.judge_case(tel, cfg, {"joint", "noanchor", "twin", "twinclean"}, 2) == []
    assert ss.judge_case(tel, cfg, {"joint", "noanchor", "twin", "twinnoise"}, 2) == ["expectation twinnoise not met"]       # option off


def test_revision5_atomic_extension_must_be_recorded_and_exclude_the_held_out_segment():
    tel, cfg = run(JOINT, anchor=False)
    assert ss.judge_case(tel, cfg, {"joint", "noanchor", "twin", "atomicext"}, 2) == ["expectation atomicext not met"]      # not extended (revision 3 / 4, or option off)
    cfg.update(atomic_segments_added=["q", "sˤ"], atomic_vocab_size=60, excluded_segments=["zˤ"])
    assert ss.judge_case(tel, cfg, {"joint", "noanchor", "twin", "atomicext"}, 2) == []
    cfg["atomic_segments_added"] = ["q", "zˤ"]
    assert ss.judge_case(tel, cfg, {"joint", "noanchor", "twin", "atomicext"}, 2) == ["expectation atomicext not met"]      # the held-out segment got a row
