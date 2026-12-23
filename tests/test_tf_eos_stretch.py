"""Pure tests for the TF sec.66 pause/stretch helpers in
experiments/r9/next/tf_eos.py (parse_tf_stretch_flags, stretch_plan,
stretch_endpoint).

Mutation targets: accepting a non-preregistered stretch cell
(loose spelling, wrong frames matrix, combination with v3 trims),
an off-by-one in ins/manip_tend clocks (endpoint reading the wrong
Tend), censored runs counted as firing, and d_orig/d_manip clock
swaps (timer-vs-progress discrimination inverted).
"""
import importlib.util
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "tf_eos", _REPO / "experiments" / "r9" / "next" / "tf_eos.py")
tf = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tf)


def test_parse_defaults_off():
    assert tf.parse_tf_stretch_flags(["--cfg", "2"]) == ("0", 0)
    assert tf.parse_tf_stretch_flags(["--stretch-kind", "0"]) == ("0", 0)
    assert tf.parse_tf_stretch_flags(
        ["--stretch-kind", "0", "--stretch-frames", "0"]) == ("0", 0)


def test_parse_valid_cells():
    assert tf.parse_tf_stretch_flags(
        ["--stretch-kind", "freeze", "--stretch-frames", "25"]) == ("freeze", 25)
    assert tf.parse_tf_stretch_flags(
        ["--stretch-kind", "silence", "--stretch-frames", "25"]) == ("silence", 25)
    assert tf.parse_tf_stretch_flags(
        ["--stretch-kind", "freeze-trunc", "--stretch-frames", "25"]) == ("freeze-trunc", 25)
    assert tf.parse_tf_stretch_flags(
        ["--stretch-kind", "delete", "--stretch-frames", "0"]) == ("delete", 0)
    assert tf.parse_tf_stretch_flags(
        ["--stretch-kind", "delete"]) == ("delete", 0)


@pytest.mark.parametrize("rest", [
    ["--stretch-kind=freeze"],
    ["--stretch-frames=25", "--stretch-kind", "freeze"],
    ["--stretch-kind", "Freeze", "--stretch-frames", "25"],
    ["--stretch-kind", "freeze25", "--stretch-frames", "25"],
    ["--stretch-kind", "pause"],
    ["--stretch-kind", "stretch2", "--stretch-frames", "25"],
    ["--stretch-kind", "freeze"],
    ["--stretch-kind", "freeze", "--stretch-frames", "0"],
    ["--stretch-kind", "freeze", "--stretch-frames", "24"],
    ["--stretch-kind", "freeze", "--stretch-frames", "025"],
    ["--stretch-kind", "freeze", "--stretch-frames", "+25"],
    ["--stretch-kind", "silence", "--stretch-frames", "2.5"],
    ["--stretch-kind", "delete", "--stretch-frames", "25"],
    ["--stretch-kind", "0", "--stretch-frames", "25"],
    ["--stretch-frames", "25"],
    ["--stretch-kind", "freeze", "--stretch-frames", "25",
     "--stretch-kind", "silence"],
    ["--stretch-kind", "freeze", "--stretch-frames", "25", "--trim-frac", "1.0"],
    ["--stretch-kind", "freeze", "--stretch-frames", "25",
     "--silence-continue", "25"],
    ["--stretch-kind", "delete", "--trim-content-end", "1"],
])
def test_parse_refusals(rest):
    with pytest.raises(SystemExit):
        tf.parse_tf_stretch_flags(rest)


def test_stretch_plan_hand_values():
    # Tend_req from end 4.0/4.0 = 50 frames; ins=25
    p = tf.stretch_plan("freeze", 25, 50, 50, 4.0, 4.0)
    assert p == {"kind": "freeze", "ins": 25, "insert_len": 25, "delete_len": 0,
                 "tend_eff": 50, "manip_tend": 75}
    p = tf.stretch_plan("silence", 25, 50, 50, 4.0, 4.0)
    assert p["manip_tend"] == 75 and p["ins"] == 25
    # freeze-trunc keeps manip == tend_eff; needs tail > K (use Tend 80)
    p = tf.stretch_plan("freeze-trunc", 25, 80, 80, 6.4, 6.4)
    assert p == {"kind": "freeze-trunc", "ins": 40, "insert_len": 25, "delete_len": 0,
                 "tend_eff": 80, "manip_tend": 80}
    # delete: D = round(0.25*50) = 12 (banker's rounding pinned)
    p = tf.stretch_plan("delete", 0, 50, 50, 4.0, 4.0)
    assert p == {"kind": "delete", "ins": 25, "insert_len": 0, "delete_len": 12,
                 "tend_eff": 50, "manip_tend": 38}
    # clipping: requested beyond encoded GT clips tend_eff
    p = tf.stretch_plan("freeze", 25, 999, 50, 4.0, 4.0)
    assert p["tend_eff"] == 50 and p["manip_tend"] == 75
    # kind 0 is the identity plan
    assert tf.stretch_plan("0", 0, 50, 50, 4.0, 4.0)["manip_tend"] is None


@pytest.mark.parametrize("args", [
    ("freeze-trunc", 25, 50, 50, 4.0, 4.0),   # tail == K, not > K
    ("freeze", 25, 0, 50, 4.0, 4.0),          # tend_req 0 -> ins 0 degenerate
    ("delete", 0, 2, 2, 0.16, 0.16),          # tiny tend: ins+D >= tend_eff
])
def test_stretch_plan_refusals(args):
    with pytest.raises(ValueError):
        tf.stretch_plan(*args)


def test_stretch_endpoint_clock_discrimination():
    # logits all -5 except a fire at index 76: manip(75)+1 -> d_manip 0
    logits = [-5.0] * 120
    logits[76] = 0.0
    ep = tf.stretch_endpoint(logits, manip_tend=75, tend_eff=50, ins=25,
                             insert_len=25, silence_len=25)
    assert ep["j_fire"] == 76
    assert ep["d_manip"] == 0
    assert ep["d_orig"] == 25
    assert ep["window_fired"] is True
    assert ep["fire_during_insert"] is False  # ins+1..ins+25 = 26..50
    # fire at original clock 51: d_orig 0, d_manip negative
    logits = [-5.0] * 120
    logits[51] = 0.0
    ep = tf.stretch_endpoint(logits, 75, 50, 25, 25, 25)
    assert ep["d_orig"] == 0 and ep["d_manip"] == -25
    assert ep["window_fired"] is False  # 51 is outside manip window 76..87


def test_stretch_endpoint_fire_during_insert_bounds():
    logits = [-5.0] * 120
    logits[26] = 0.0   # ins+1: first insert-influenced logit -> during
    ep = tf.stretch_endpoint(logits, 75, 50, 25, 25, 25)
    assert ep["fire_during_insert"] is True
    logits = [-5.0] * 120
    logits[25] = 0.0   # ins itself: prefix logit, NOT during insert
    ep = tf.stretch_endpoint(logits, 75, 50, 25, 25, 25)
    assert ep["fire_during_insert"] is False
    logits = [-5.0] * 120
    logits[50] = 0.0   # ins+insert_len: last insert logit -> during
    ep = tf.stretch_endpoint(logits, 75, 50, 25, 25, 25)
    assert ep["fire_during_insert"] is True


def test_stretch_stream_assembly():
    import torch
    gt = torch.arange(50, dtype=torch.float32).reshape(50, 1)
    # freeze: frame ins-1 (=24) repeated K=25 times after prefix gt[:25]
    plan = tf.stretch_plan("freeze", 25, 50, 50, 4.0, 4.0)
    st = tf.stretch_stream(gt, plan)
    assert st.shape[0] == 75
    assert float(st[24, 0]) == 24.0 and float(st[25, 0]) == 24.0
    assert float(st[49, 0]) == 24.0 and float(st[50, 0]) == 25.0
    assert float(st[74, 0]) == 49.0
    # silence: supplied block inserted verbatim
    plan = tf.stretch_plan("silence", 25, 50, 50, 4.0, 4.0)
    st = tf.stretch_stream(gt, plan, torch.full((25, 1), -7.0))
    assert float(st[25, 0]) == -7.0 and float(st[49, 0]) == -7.0
    assert float(st[50, 0]) == 25.0
    with pytest.raises(ValueError):
        tf.stretch_stream(gt, plan)  # silence block missing
    # freeze-trunc: last K tail frames dropped (55..79 gone), len == tend
    plan = tf.stretch_plan("freeze-trunc", 25, 80, 80, 6.4, 6.4)
    gt80 = torch.arange(80, dtype=torch.float32).reshape(80, 1)
    st = tf.stretch_stream(gt80, plan)
    assert st.shape[0] == 80
    assert float(st[39, 0]) == 39.0 and float(st[40, 0]) == 39.0
    assert float(st[64, 0]) == 39.0 and float(st[65, 0]) == 40.0
    assert float(st[79, 0]) == 54.0  # frames 55..79 dropped, NOT 40..54
    # delete: frames ins..ins+D-1 removed
    plan = tf.stretch_plan("delete", 0, 50, 50, 4.0, 4.0)
    st = tf.stretch_stream(gt, plan)
    assert st.shape[0] == 38
    assert float(st[24, 0]) == 24.0 and float(st[25, 0]) == 37.0


def test_plan_rounding_and_clock_sources():
    # D distinguishes round-half-even from floor: Tend 54 -> round(13.5)=14
    p = tf.stretch_plan("delete", 0, 54, 54, 4.32, 4.32)
    assert p["delete_len"] == 14
    # Tend 51 -> round(12.75)=13 (floor would give 12)
    p = tf.stretch_plan("delete", 0, 51, 51, 4.08, 4.08)
    assert p["delete_len"] == 13
    # D from tend_eff (clipped), not from request: req 999, gt 54 -> D=14
    p = tf.stretch_plan("delete", 0, 999, 54, 4.32, 4.32)
    assert p["tend_eff"] == 54 and p["delete_len"] == 14
    # ins from continuous midpoint of asymmetric ends:
    # end_min 3.0 end_max 4.2 -> midpoint 3.6s = 45f; ins = round(0.5*45)=22
    # (banker's: round(22.5)=22)
    p = tf.stretch_plan("freeze", 25, 45, 45, 3.0, 4.2)
    assert p["ins"] == 22
    # freeze-trunc minimal valid tail K+1: Tend 51, ins 26 (round(25.5)=26
    # banker's-even is 26), tail 25 == K -> refused; Tend 53 ins 26 tail 27 ok
    p = tf.stretch_plan("freeze-trunc", 25, 53, 53, 4.24, 4.24)
    assert p["manip_tend"] == 53
    # delete boundary ins+D == tend_eff refused: Tend 52, ins 26, D 13 -> 39 <52 ok;
    # construct ins+D == tend_eff via clip: req large, gt 40: ins from midpoint
    # of ends (tend_req 999 ends 79.92s) clipped to 40 -> ins 40 == tend refused
    with pytest.raises(ValueError):
        tf.stretch_plan("delete", 0, 999, 40, 79.92, 79.92)
    # self-validation (review F8)
    with pytest.raises(ValueError):
        tf.stretch_plan("bogus", 25, 50, 50, 4.0, 4.0)
    with pytest.raises(ValueError):
        tf.stretch_plan("freeze", 24, 50, 50, 4.0, 4.0)
    with pytest.raises(ValueError):
        tf.stretch_plan("delete", 25, 50, 50, 4.0, 4.0)


def test_stretch_endpoint_censoring_kfields():
    # partial insert segment observed, no fire -> None (unknown), not False
    logits = [-5.0] * 30  # run ends inside insert (ins 25, K 25)
    ep = tf.stretch_endpoint(logits, 75, 50, 25, 25, 25)
    assert ep["fire_during_insert"] is None
    # fire observed in partial segment -> True
    logits = [-5.0] * 30
    logits[27] = 0.0
    ep = tf.stretch_endpoint(logits, 75, 50, 25, 25, 25)
    assert ep["fire_during_insert"] is True
    # logit_silence k-fields at manip clock: manip 75, silence after 75
    logits = [-5.0] * 120
    logits[78] = -2.0  # k3 index = manip_tend + 3 (silence_endpoint: trim_len+k)
    ep = tf.stretch_endpoint(logits, 75, 50, 25, 25, 25)
    assert ep["logit_silence_k3"] == -2.0
    assert ep["logit_silence_k6"] == -5.0 and ep["logit_silence_k12"] == -5.0
    logits[81] = -3.0  # k6 index = manip_tend + 6
    ep = tf.stretch_endpoint(logits, 75, 50, 25, 25, 25)
    assert ep["logit_silence_k6"] == -3.0


def test_freeze_trunc_tail_refusal_is_distinct_subclass():
    # short item (the pvbase-panel crash): Tend 36, ins 18, tail 18 <= K=25
    # must raise the distinct StretchTailRefusal (handled in vl_wrap as an
    # unapplied BASE-fed item), NOT a plain ValueError crash path — while
    # still being a ValueError for generic refusal callers.
    with pytest.raises(tf.StretchTailRefusal):
        tf.stretch_plan("freeze-trunc", 25, 36, 36, 2.88, 2.88)
    # boundary tail == K also raises the subclass (not plain ValueError)
    with pytest.raises(tf.StretchTailRefusal):
        tf.stretch_plan("freeze-trunc", 25, 50, 50, 4.0, 4.0)
    assert issubclass(tf.StretchTailRefusal, ValueError)
    # other kinds on the same short item still plan fine
    p = tf.stretch_plan("freeze", 25, 36, 36, 2.88, 2.88)
    assert p["manip_tend"] == 61


def test_sec71_delete_abs_and_dose50():
    # delete-abs: fixed D=25 regardless of Tend (sec.71)
    p = tf.stretch_plan("delete-abs", 0, 100, 100, 8.0, 8.0)
    assert p["delete_len"] == 25 and p["manip_tend"] == 75 and p["ins"] == 50
    p = tf.stretch_plan("delete-abs", 0, 200, 200, 16.0, 16.0)
    assert p["delete_len"] == 25 and p["ins"] == 100
    # short item: ins+25 >= tend -> StretchTailRefusal (unapplied downgrade)
    with pytest.raises(tf.StretchTailRefusal):
        tf.stretch_plan("delete-abs", 0, 40, 40, 3.2, 3.2)
    # dose K=50 plans
    p = tf.stretch_plan("freeze", 50, 80, 80, 6.4, 6.4)
    assert p["insert_len"] == 50 and p["manip_tend"] == 130
    p = tf.stretch_plan("freeze-trunc", 50, 160, 160, 12.8, 12.8)
    assert p["manip_tend"] == 160
    with pytest.raises(tf.StretchTailRefusal):
        tf.stretch_plan("freeze-trunc", 50, 80, 80, 6.4, 6.4)  # tail 40 <= 50
    # parse matrix
    assert tf.parse_tf_stretch_flags(
        ["--stretch-kind", "delete-abs"]) == ("delete-abs", 0)
    assert tf.parse_tf_stretch_flags(
        ["--stretch-kind", "freeze", "--stretch-frames", "50"]) == ("freeze", 50)
    with pytest.raises(SystemExit):
        tf.parse_tf_stretch_flags(
            ["--stretch-kind", "freeze", "--stretch-frames", "30"])
    with pytest.raises(SystemExit):
        tf.parse_tf_stretch_flags(
            ["--stretch-kind", "delete-abs", "--stretch-frames", "25"])
    # stream assembly delete-abs == delete with D=25
    import torch
    gt = torch.arange(100, dtype=torch.float32).reshape(100, 1)
    plan = tf.stretch_plan("delete-abs", 0, 100, 100, 8.0, 8.0)
    st = tf.stretch_stream(gt, plan)
    assert st.shape[0] == 75 and float(st[50, 0]) == 75.0


def test_review_mutants_boundary_and_ftrunc50_stream():
    # reviewer mutant 1: >= in delete-abs refusal (boundary Tend=50, ins=25)
    with pytest.raises(tf.StretchTailRefusal):
        tf.stretch_plan("delete-abs", 0, 50, 50, 4.0, 4.0)
    # one frame past the boundary applies (ins+25 < tend)
    p = tf.stretch_plan("delete-abs", 0, 51, 51, 4.0, 4.0)
    assert p["ins"] == 25 and p["delete_len"] == 25
    # reviewer mutant 2: freeze-trunc-50 stream tail_end = tend-K (not 25)
    import torch
    gt = torch.arange(200, dtype=torch.float32).reshape(200, 1)
    p = tf.stretch_plan("freeze-trunc", 50, 160, 160, 12.8, 12.8)
    st = tf.stretch_stream(gt, p)
    assert st.shape[0] == 160
    assert float(st[79, 0]) == 79.0 and float(st[80, 0]) == 79.0
    assert float(st[129, 0]) == 79.0 and float(st[130, 0]) == 80.0
    assert float(st[-1, 0]) == 109.0


def test_sec71b_trunc_and_rate_slow():
    import torch
    # trunc: cut last 25, manip_tend = tend-25, refusal at tend<=25
    p = tf.stretch_plan("trunc", 25, 100, 100, 8.0, 8.0)
    assert p["manip_tend"] == 75 and p["ins"] is None and p["trunc_len"] == 25
    with pytest.raises(tf.StretchTailRefusal):
        tf.stretch_plan("trunc", 25, 25, 25, 2.0, 2.0)
    gt = torch.arange(120, dtype=torch.float32).reshape(120, 1)
    st = tf.stretch_stream(gt, p)
    assert st.shape[0] == 75 and float(st[-1, 0]) == 74.0
    # rate-slow: 1.25x warp, duplicate every 4th frame
    p = tf.stretch_plan("rate-slow", 0, 100, 100, 8.0, 8.0)
    assert p["manip_tend"] == 125 and p["ins"] is None
    st = tf.stretch_stream(gt, p)
    assert st.shape[0] == 125
    vals = [float(x) for x in st[:, 0]]
    assert vals[:10] == [0, 1, 2, 3, 3, 4, 5, 6, 7, 7]
    # parse matrix
    assert tf.parse_tf_stretch_flags(
        ["--stretch-kind", "trunc", "--stretch-frames", "25"]) == ("trunc", 25)
    assert tf.parse_tf_stretch_flags(
        ["--stretch-kind", "rate-slow"]) == ("rate-slow", 0)
    with pytest.raises(SystemExit):
        tf.parse_tf_stretch_flags(["--stretch-kind", "trunc"])
    with pytest.raises(SystemExit):
        tf.parse_tf_stretch_flags(
            ["--stretch-kind", "rate-slow", "--stretch-frames", "25"])
    with pytest.raises(ValueError):
        tf.stretch_plan("trunc", 0, 100, 100, 8.0, 8.0)
    with pytest.raises(ValueError):
        tf.stretch_plan("rate-slow", 25, 100, 100, 8.0, 8.0)


def test_stretch_endpoint_censored_and_threshold():
    # never fires: j None, offsets None, window not fired
    ep = tf.stretch_endpoint([-5.0] * 120, 75, 50, 25, 25, 25)
    assert ep["j_fire"] is None and ep["d_orig"] is None and ep["d_manip"] is None
    assert ep["window_fired"] is False and ep["window_censored"] is False
    # exactly -1.0 never fires (strict > -1)
    ep = tf.stretch_endpoint([-1.0] * 120, 75, 50, 25, 25, 25)
    assert ep["j_fire"] is None
    # short run: window censored -> window_fired None (unknown, not False)
    ep = tf.stretch_endpoint([-5.0] * 80, 75, 50, 25, 25, 25)
    assert ep["window_censored"] is True and ep["window_fired"] is None
    # no manipulation (kind 0): manip None -> window fields None
    ep = tf.stretch_endpoint([-5.0] * 120, None, None, None, 0, 0)
    assert ep["window_fired"] is None and ep["fire_during_insert"] is None
