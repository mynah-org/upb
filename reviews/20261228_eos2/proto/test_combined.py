"""Combined P0+P1 ablation tests. Run:
python3 -m pytest -q reviews/20261228_eos2/proto/test_combined.py

Key property: toggling a switch changes the decision only through the
named signal, and cursor-only mode can never stop on declared
completion alone (policy-level conflation killer).
"""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import combined as comb
import cursor as cur
import synthetic as syn


@pytest.fixture(scope="module")
def reports(decoder=None):
    cal = syn.clean(seed=99)
    dec = cur.fit_content_decoder(cal.hidden, cal.realised_class)
    return {
        "clean": cur.analyse(syn.clean().attn, syn.clean().hidden,
                             syn.clean().target, dec),
        "omission": cur.analyse(syn.omission().attn, syn.omission().hidden,
                                syn.omission().target, dec),
    }


def policy(cursor_on=True, heads_on=True):
    return comb.CombinedPolicy(comb.FusionConfig(cursor_enabled=cursor_on,
                                                  heads_enabled=heads_on))


def test_both_mode_requires_both_signals(reports):
    p = policy(True, True)
    assert p.decide(reports["clean"], p_end=0.9).stop is True
    assert p.decide(reports["clean"], p_end=0.9).reason == "BOTH_SIGNALS_AGREE"
    assert p.decide(reports["clean"], p_end=0.1).stop is False
    d = p.decide(reports["omission"], p_end=0.9)  # heads fire, cursor blocks
    assert d.stop is False and d.reason == "CURSOR_NOT_VERIFIED"
    assert d.signals_used == ("cursor", "heads")


def test_cursor_only_never_stops_on_declared_alone(reports):
    p = policy(True, False)
    assert p.decide(reports["clean"]).stop is True
    d = p.decide(reports["omission"])  # declared jumps, content missing
    assert d.stop is False, "cursor==content conflation at policy level"
    assert d.signals_used == ("cursor",)


def test_heads_only_ablation(reports):
    p = policy(False, True)
    assert p.decide(p_end=0.9).stop is True
    assert p.decide(p_end=0.1).stop is False
    assert p.decide(p_end=0.9).signals_used == ("heads",)


def test_ablation_identifiability(reports):
    # Same inputs, one switch flipped: decision flips only because the
    # cursor signal is now consulted (omission: heads fire at 0.9).
    heads_only = policy(False, True).decide(reports["omission"], p_end=0.9)
    both = policy(True, True).decide(reports["omission"], p_end=0.9)
    assert heads_only.stop is True and both.stop is False
    assert heads_only.signals_used == ("heads",)
    assert both.signals_used == ("cursor", "heads")


def test_neither_mode_parent_passthrough():
    p = policy(False, False)
    assert p.decide(parent_eos_logit=1.0).stop is True
    assert p.decide(parent_eos_logit=-1.0).stop is False
    assert p.decide(parent_eos_logit=1.0).signals_used == ("parent_eos",)


def test_missing_signal_fails_closed(reports):
    assert policy(True, True).decide(reports["clean"], p_end=None).stop is False
    assert policy(True, True).decide(None, p_end=0.9).stop is False
    assert policy(False, False).decide().reason == "MISSING_SIGNAL"
    assert policy(True, False).decide(None).reason == "MISSING_SIGNAL"


def test_decision_records_all_signals(reports):
    d = policy(True, True).decide(reports["omission"], p_end=0.9)
    assert d.declared_complete is True
    assert d.realised_complete is False
    assert d.p_end == 0.9
