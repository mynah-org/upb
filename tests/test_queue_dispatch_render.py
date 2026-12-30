"""Worker-side dispatch rendering regressions (pure; no queue, no subprocess).

Pins the exact 2026-12-30 SA-N29 failure at the dispatch layer itself: the
standalone queue worker renders entry fields with a single str.format pass
(interpolate), so a stored single-brace Python literal in a shell snippet
({\"status\": ...}) dies with KeyError '\"status\"' before any subprocess runs,
while the doubled-brace form renders to the intended literal. The authoring
side is gated in tools/r9/qadd.py (tests/test_qadd_cmdrender_gate.py); this
file pins the worker side so a dispatch-render change cannot silently revive
the defect class.
"""
import importlib.util
import pathlib

import pytest

spec = importlib.util.spec_from_file_location(
    "queue_worker", pathlib.Path(__file__).resolve().parents[1] / "standalone" / "queue_worker.py")
qw = importlib.util.module_from_spec(spec); spec.loader.exec_module(qw)

CTX = {"run_dir": "/runs/T1", "id": "T1"}

SINGLE_BRACE_CMD = ("x.sh {run_dir}/out.json; python3 -c 'import json; "
                    "json.dump({\"status\":\"COMPLETE\"},open(\"{run_dir}/r.json\",\"w\"))'")
DOUBLED_CMD = SINGLE_BRACE_CMD.replace('json.dump({"status"', 'json.dump({{"status"').replace(
    '"COMPLETE"}', '"COMPLETE"}}')


def test_single_brace_literal_dies_at_dispatch_as_observed():
    with pytest.raises(KeyError, match='"status"'):
        qw.interpolate(SINGLE_BRACE_CMD, CTX)


def test_doubled_brace_renders_literal_and_substitutes_run_dir():
    out = qw.interpolate(DOUBLED_CMD, CTX)
    assert '{"status":"COMPLETE"}' in out
    assert "/runs/T1/out.json" in out and "/runs/T1/r.json" in out


def test_nested_env_and_expect_fields_interpolate():
    entry = {"command": "run {run_dir}", "env": {"OUT": "{run_dir}/x.json"},
             "expect": {"path": "{run_dir}/results.json"}}
    out = qw.interpolate(entry, CTX)
    assert out == {"command": "run /runs/T1", "env": {"OUT": "/runs/T1/x.json"},
                   "expect": {"path": "/runs/T1/results.json"}}


def test_unknown_placeholder_and_bad_spec_raise_loudly():
    with pytest.raises(KeyError):
        qw.interpolate("run {nonexistent}", CTX)
    with pytest.raises(ValueError):
        qw.interpolate("run {run_dir:d}", CTX)


def test_non_string_fields_pass_through():
    assert qw.interpolate({"timeout_s": 1800, "flags": [True, None]}, CTX) == \
        {"timeout_s": 1800, "flags": [True, None]}
