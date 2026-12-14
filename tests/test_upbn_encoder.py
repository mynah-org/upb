"""Encoder contract tests (CPU torch; run on a lab host, skipped where torch is absent)."""
import copy
import hashlib
import json
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).parents[1]))
from upbn import schema_v3 as v3  # noqa: E402
from upbn.encoder import ARMS, UPBEncoder, UnknownLanguage, build_encoder  # noqa: E402
from upbn import train as train_mod  # noqa: E402
from upbn.train import assemble, ema_decay_at, lr_factor  # noqa: E402

ROWS = [{"ipa": "hɛlˈoʊ wˈɜːld ɡˈʊd", "language": "en"}, {"ipa": "t͡ʃˈaːo bˈɛlla ɲˈɔkki", "language": "it"},
        {"ipa": "ᵑǁʰˈaːla kʼˈuɓa", "language": "xh"}, {"ipa": "bá wò ni ɡ͡bɔ̀", "language": "yo"}]
TEXTS = [r["ipa"] for r in ROWS]
LANGS = [r["language"] for r in ROWS]


def make(arm, seed=0):
    torch.manual_seed(seed)
    return UPBEncoder.build_for_corpus(arm, ROWS, seed=7, d_model=64, d_enc=32, lang_rank=4).eval()


def trained(arm):
    enc = make(arm)
    with torch.no_grad():
        for p in enc.parameters():
            p.add_(torch.randn_like(p) * 0.05)      # leave the zero initialisations so every path is live
    return enc


@pytest.mark.parametrize("arm", ARMS)
def test_shapes_padding_and_norm(arm):
    enc = trained(arm)
    out, lens = enc.encode_texts(TEXTS, LANGS)
    assert out.shape[0] == 4 and out.shape[2] == 64
    for b, n in enumerate(lens.tolist()):
        assert torch.all(out[b, n:] == 0) and torch.allclose(out[b, :n].norm(dim=-1), enc.out_gain.expand(n), atol=1e-3)


@pytest.mark.parametrize("arm", ARMS)
def test_batch_independence(arm):
    enc = trained(arm)
    full, lens = enc.encode_texts(TEXTS, LANGS)
    for b in range(4):
        single, _ = enc.encode_texts([TEXTS[b]], [LANGS[b]])
        assert torch.allclose(full[b, : lens[b]], single[0], atol=1e-5)


@pytest.mark.parametrize("arm", ARMS)
def test_add_language_keeps_old_languages_bit_identical(arm):
    enc = trained(arm)
    before, _ = enc.encode_texts(TEXTS, LANGS)
    null_before, _ = enc.encode_texts(TEXTS, [None] * 4)
    other = {k: v.clone() for k, v in enc.state_dict().items() if k != "lang_film.w"}
    assert enc.add_language("ta") == 5 and enc.cfg.languages[-1] == "ta"
    after, _ = enc.encode_texts(TEXTS, LANGS)
    assert torch.equal(before, after)
    assert all(torch.equal(v, enc.state_dict()[k]) for k, v in other.items())
    new, _ = enc.encode_texts(TEXTS, ["ta"] * 4)
    if arm.startswith("hybrid_v3"):           # the new language has a null annotation profile, like null
        assert torch.equal(new, null_before)
    else:
        assert torch.equal(new, enc.encode_texts(TEXTS, [None] * 4)[0])


def test_typological_initialisation_and_refusals():
    enc = trained("hybrid_v3")
    enc.add_language("zu", init_from=["xh"], profile=enc.cfg.profiles["xh"])
    assert torch.equal(enc.lang_film.w[-1], enc.lang_film.w[enc.lang_id("xh")])
    a, _ = enc.encode_texts(TEXTS[2:3], ["zu"])
    b, _ = enc.encode_texts(TEXTS[2:3], ["xh"])
    assert torch.equal(a, b)
    with pytest.raises(ValueError):
        enc.add_language("zu")
    with pytest.raises(UnknownLanguage):
        enc.add_language("st", init_from=["nope"])


@pytest.mark.parametrize("arm", ARMS)
def test_unknown_language_is_refused_or_counted_never_silent(arm):
    enc = trained(arm)
    with pytest.raises(UnknownLanguage):
        enc.featurize_texts(TEXTS[:1], ["kab"])
    pack = enc.featurize_texts(TEXTS[:1], ["kab"], unknown_language="null")
    assert pack["stats"]["unknown_language_rows"] == 1 and int(pack["lang_ids"][0]) == 0
    assert torch.equal(enc(pack), enc(enc.featurize_texts(TEXTS[:1], [None])))


def test_null_language_is_structural_identity():
    enc = trained("flat_v2")
    with torch.no_grad():
        enc.lang_film.w[0].fill_(3.0)          # even a drifted null row must not act
    a, _ = enc.encode_texts(TEXTS, [None] * 4)
    with torch.no_grad():
        enc.lang_film.w[0].zero_()
    assert torch.equal(a, enc.encode_texts(TEXTS, [None] * 4)[0])


def test_optimizer_state_migrates_and_training_continues():
    enc = trained("hybrid_v3").train()
    opt = torch.optim.AdamW(enc.parameters(), lr=1e-2)
    for _ in range(3):
        opt.zero_grad(); enc.encode_texts(TEXTS, LANGS)[0].square().mean().backward(); opt.step()
    old = enc.lang_film.w
    moments = {k: v.clone() for k, v in opt.state[old].items() if torch.is_tensor(v) and v.shape == old.shape}
    others = {id(p): copy.deepcopy(s) for p, s in opt.state.items() if p is not old}
    enc.add_language("ta", optimizer=opt)
    new = enc.lang_film.w
    assert old not in opt.state and any(p is new for g in opt.param_groups for p in g["params"])
    for k, v in moments.items():
        assert torch.equal(opt.state[new][k][:-1], v) and torch.all(opt.state[new][k][-1] == 0)
    for p, s in opt.state.items():
        if p is not new:
            assert all(torch.equal(s[k], others[id(p)][k]) for k in s if torch.is_tensor(s[k]))
    opt.zero_grad(); enc.encode_texts(TEXTS[:1], ["ta"])[0].square().mean().backward(); opt.step()
    assert torch.isfinite(enc.lang_film.w).all()


@pytest.mark.parametrize("arm", ARMS)
def test_serialisation_round_trip_after_expansion(arm):
    enc = trained(arm)
    enc.add_language("ta")
    clone = build_encoder(enc.cfg.to_json(), enc.state_dict()).eval()
    assert clone.cfg.languages == enc.cfg.languages
    assert torch.equal(enc.encode_texts(TEXTS, LANGS)[0], clone.encode_texts(TEXTS, LANGS)[0])
    import json
    assert json.loads(json.dumps(enc.cfg.to_json(), ensure_ascii=False))["languages"][-1] == "ta"


def test_atomic_fallback_is_base_then_trained_unk_never_padding():
    enc = trained("atomic_fixed")
    pack = enc.featurize_texts(["ˈɲa ðˤa"], ["it"])            # ˈɲ unseen with stress (base ɲ seen); ðˤ never seen
    assert pack["stats"]["atomic_fallback_base"] == 1 and pack["stats"]["atomic_unknown"] == 1
    ids = pack["seg_ids"][0].tolist()
    assert 0 not in ids[: int(pack["lengths"][0])] and ids.count(1) == 1
    out = enc(pack)
    assert torch.all(out[0, : int(pack["lengths"][0])].norm(dim=-1) > 0)
    assert pack["features"][0, 0].tolist() == [1.0, 0.0, 1.0, 0.0]          # word-initial + primary stress reach the atomic arm


def test_boundaries_reach_every_arm():
    for arm in ARMS:
        enc = trained(arm)
        a, _ = enc.encode_texts(["ab"], [None])
        b, _ = enc.encode_texts(["a b"], [None])
        assert not torch.allclose(a, b), arm


def test_typed_boundaries_are_distinct_and_reach_the_backbone():
    typed = UPBEncoder.build_for_corpus("hybrid_v3", ROWS, seed=7, d_model=64, d_enc=32, lang_rank=4,
                                        boundary_mode="typed", phonetic_word_boundaries=True).eval()
    # Matched A1 starts with the newly added columns at zero so A0/A1 share
    # their initial function.  Give the boundary lane a non-zero probe weight
    # here to test that the path is wired into the backbone.
    with torch.no_grad():
        typed.additive.weight[:, -v3.BOUNDARY_DIM:] = torch.arange(1, v3.BOUNDARY_DIM + 1, dtype=torch.float32)
    minor = typed.featurize_texts(["a b"], ["en"], boundary_events=[[None, "minor"]], boundary_known=[[True, True]])
    major = typed.featurize_texts(["a b"], ["en"], boundary_events=[[None, "major"]], boundary_known=[[True, True]])
    i_minor = v3.FEATURE_DIM + v3.BOUNDARY_INDEX["boundary_minor"]
    i_major = v3.FEATURE_DIM + v3.BOUNDARY_INDEX["boundary_major"]
    assert minor["features"].shape[-1] == v3.feature_dim("typed")
    assert minor["features"][0, -1, i_minor] == 1 and minor["features"][0, -1, i_major] == 0
    assert major["features"][0, -1, i_minor] == 0 and major["features"][0, -1, i_major] == 1
    assert minor["stats"]["boundary_minor"] == 1 and major["stats"]["boundary_major"] == 1
    assert not torch.equal(typed.front(minor), typed.front(major))
    variants = [typed.featurize_texts(["a b"], ["en"], boundary_events=[[None, event]], boundary_known=[[True, True]])
                for event in (None, "minor", "major", "question", "exclamation")]
    assert all(not torch.equal(variants[i]["features"], variants[j]["features"])
               for i in range(len(variants)) for j in range(i))
    out, lens = typed.forward(minor), minor["lengths"]
    assert out.shape[-1] == 64 and int(lens[0]) == 2 and torch.isfinite(out).all()
    clone = build_encoder(typed.cfg.to_json(), typed.state_dict()).eval()
    assert torch.equal(out, clone.forward(minor))
    for bad in (None, [], [None], [None, "bogus"]):
        with pytest.raises(ValueError):
            typed.featurize_texts(["a b"], ["en"], boundary_events=None if bad is None else [bad],
                                  boundary_known=None if bad is None else [[True, True]])
    with pytest.raises(ValueError):
        typed.featurize_texts(["a ,"], ["en"], boundary_events=[[None, "minor"]], boundary_known=[[True, True]])
    with pytest.raises(ValueError):
        typed.featurize_texts(["a b"], ["en"], boundary_events=[{"minor": 1}], boundary_known=[[True, True]])
    for arm in ("atomic_fixed", "flat_v2"):
        with pytest.raises(ValueError):
            UPBEncoder.build_for_corpus(arm, ROWS, seed=7, d_model=64, d_enc=32, boundary_mode="typed")
    plain = UPBEncoder.build_for_corpus("hybrid_v3", ROWS, seed=7, d_model=64, d_enc=32, lang_rank=4)
    assert plain.featurize_texts(["a b"], ["en"])["features"].shape[-1] == v3.FEATURE_DIM
    with pytest.raises(ValueError):
        v3.segment_feature_vector("a", boundary_type="minor")
    with pytest.raises(ValueError):
        v3.segment_feature_vector("a", boundary_type="minor", boundary_mode="typed", boundary_known=False)
    with pytest.raises(ValueError):
        v3.segment_feature_vector("a", boundary_mode="typed", boundary_known=1)


def test_typed_initialisation_preserves_the_matched_a0_parameters_and_outputs():
    kwargs = dict(d_model=64, d_enc=32, lang_rank=4, phonetic_word_boundaries=True)
    torch.manual_seed(123)
    a0 = UPBEncoder.build_for_corpus("hybrid_v3", ROWS, seed=7, boundary_mode="none", **kwargs).eval()
    torch.manual_seed(123)
    a1 = UPBEncoder.build_for_corpus("hybrid_v3", ROWS, seed=7, boundary_mode="typed", **kwargs).eval()
    a1_names = dict(a1.named_parameters())
    for name, value in a0.named_parameters():
        target = a1_names[name]
        assert torch.equal(value, target[:, :value.shape[1]] if value.ndim == 2 and target.shape != value.shape else target), name
    assert torch.count_nonzero(a1.additive.weight[:, -v3.BOUNDARY_DIM:]) == 0
    assert torch.count_nonzero(a1.inter_in.weight[:, -v3.BOUNDARY_DIM:]) == 0
    text = ["a, b"]
    plain = a0.featurize_texts(text, ["en"])
    typed = a1.featurize_texts(text, ["en"], boundary_events=[[None, None]], boundary_known=[[False, False]])
    assert torch.equal(a0.front(plain), a1.front(typed))
    typed_event = a1.featurize_texts(text, ["en"], boundary_events=[[None, "minor"]], boundary_known=[[True, True]])
    assert torch.equal(a0.front(plain), a1.front(typed_event))


def test_typed_batch_keeps_each_row_boundary_metadata_separate():
    typed = UPBEncoder.build_for_corpus("hybrid_v3", ROWS, seed=7, d_model=64, d_enc=32, lang_rank=4,
                                        boundary_mode="typed", phonetic_word_boundaries=True).eval()
    pack = typed.featurize_texts(["a b", "a b"], ["en", "it"],
                                 boundary_events=[[None, "minor"], [None, "major"]],
                                 boundary_known=[[True, True], [True, True]])
    i_minor = v3.FEATURE_DIM + v3.BOUNDARY_INDEX["boundary_minor"]
    i_major = v3.FEATURE_DIM + v3.BOUNDARY_INDEX["boundary_major"]
    assert pack["features"][0, -1, i_minor] == 1 and pack["features"][1, -1, i_minor] == 0
    assert pack["features"][0, -1, i_major] == 0 and pack["features"][1, -1, i_major] == 1


def test_typed_known_boundary_on_punctuation_only_word_fails_closed():
    typed = UPBEncoder.build_for_corpus("hybrid_v3", ROWS, seed=7, d_model=64, d_enc=32, lang_rank=4,
                                        boundary_mode="typed", phonetic_word_boundaries=True).eval()
    with pytest.raises(ValueError, match="known boundary"):
        typed.featurize_texts(["a ,"], ["en"], boundary_events=[[None, None]], boundary_known=[[True, True]])


def test_trailing_punctuation_keeps_word_final_on_the_phone():
    # Historical v2 is immutable: its punctuation token remains word-final.
    toks = v3.v2.segment_utterance("a,", v3.v2.SegmenterConfig(feature_version=2))
    assert [t.text for t in toks] == ["a", ","]
    assert not toks[0].word_final and toks[1].word_final
    only = v3.v2.segment_utterance(",", v3.v2.SegmenterConfig(feature_version=2))
    assert only and only[0].word_initial and only[0].word_final

    # Fresh prosody arms opt into the phonetic-only policy identically.
    fresh = UPBEncoder.build_for_corpus("hybrid_v3", [{"ipa": "a,", "language": "en"}], seed=7,
                                        d_model=32, d_enc=16, lang_rank=2, phonetic_word_boundaries=True)
    wi, wf = v3.FEATURE_INDEX["word_initial"], v3.FEATURE_INDEX["word_final"]
    pack = fresh.featurize_texts(["a,"], ["en"])
    assert pack["features"][0, 0, wi] == 1 and pack["features"][0, 0, wf] == 1
    assert pack["features"][0, 1, wi] == 0 and pack["features"][0, 1, wf] == 0
    assert fresh.cfg.to_json()["phonetic_word_boundaries"] is True


def test_boundary_receipt_and_cache_metadata_are_fail_closed(tmp_path):
    train_m, dev_m = tmp_path / "train.jsonl", tmp_path / "dev.jsonl"
    train_m.write_text('{"filename":"t"}\n'); dev_m.write_text('{"filename":"d"}\n')
    th = hashlib.sha256(train_m.read_bytes()).hexdigest(); dh = hashlib.sha256(dev_m.read_bytes()).hexdigest()
    receipt = tmp_path / "receipt.json"
    receipt.write_text(json.dumps({"schema": "upb-prosody-manifest-receipt/3", "matched": True,
                                   "rows": {"excluded": 0},
                                   "train_a0_sha256": th, "train_a1_sha256": th,
                                   "dev_a0_sha256": dh, "dev_a1_sha256": dh}))
    assert train_mod.validate_boundary_receipt(receipt, train_m, dev_m)["matched"] is True
    bad_schema = json.loads(receipt.read_text()); bad_schema["schema"] = "upb-prosody-manifest-receipt/2"
    receipt.write_text(json.dumps(bad_schema))
    with pytest.raises(SystemExit):
        train_mod.validate_boundary_receipt(receipt, train_m, dev_m)
    receipt.write_text(json.dumps({"schema": "upb-prosody-manifest-receipt/3", "matched": True,
                                   "rows": {"excluded": 0}, "train_a0_sha256": th, "train_a1_sha256": th,
                                   "dev_a0_sha256": dh, "dev_a1_sha256": dh}))
    bad = json.loads(receipt.read_text()); bad["train_a1_sha256"] = "0" * 64
    receipt.write_text(json.dumps(bad))
    with pytest.raises(SystemExit):
        train_mod.validate_boundary_receipt(receipt, train_m, dev_m)
    raw = [{"filename": "t", "language": "en", "boundary_events": [None, "minor"],
            "boundary_known": [True, True]}]
    items = [{"filename": "t", "language": "en"}]
    train_mod.attach_boundary_events(items, raw, "train", required=True)
    assert items[0]["boundary_events"] == [None, "minor"]
    assert items[0]["boundary_known"] == [True, True]
    with pytest.raises(RuntimeError):
        train_mod.attach_boundary_events([{"filename": "t", "language": "en"}],
                                         [{"filename": "t", "language": "en"}], "train", required=True)


def test_hybrid_starts_strictly_additive_and_shuffle_matches_capacity():
    enc = make("hybrid_v3")
    assert torch.all(enc.inter_out.weight == 0)
    shuf = make("hybrid_v3_shuffled")
    assert enc.count_parameters() == shuf.count_parameters()
    assert shuf.cfg.shuffle_map and all(k != v for k, v in shuf.cfg.shuffle_map.items())
    a = enc.featurize_texts(["ba"], [None])["features"]
    b = shuf.featurize_texts(["ba"], [None])["features"]
    wi = v3.FEATURE_INDEX["word_initial"]
    assert not torch.equal(a, b) and torch.equal(a[..., wi], b[..., wi])


def test_modifier_lane_is_shared_across_bases():
    enc = make("hybrid_v3")
    f = lambda s: enc.front(enc.featurize_texts([s], [None]))[0, 0]  # noqa: E731
    with torch.no_grad():
        d1, d2 = f("zˤ") - f("z"), f("ðˤ") - f("ð")
    assert torch.nn.functional.cosine_similarity(d1, d2, dim=0) > 0.9   # same modifier direction at initialisation


def test_conditional_dropout_layout():
    class FL:
        bos_emb = torch.zeros(4); bos_before_voice = torch.ones(1, 8) * 9
        speaker_proj_weight = torch.eye(8)[:, :4]
        input_linear = staticmethod(lambda x: torch.cat([x, x], dim=-1))
    lat = torch.randn(2, 5, 4); text = torch.ones(2, 3, 8) * 2; voice = torch.ones(2, 6, 4) * 3
    x, prefix = assemble(FL, lat, text, torch.tensor([3, 2]), voice, torch.tensor([6, 4]),
                         torch.tensor([True, False]), torch.tensor([False, True]))
    assert prefix.tolist() == [1 + 0 + 3, 1 + 4 + 0]
    assert torch.all(x[0, 1:4] == 2) and torch.all(x[1, 1:5, :4] == 3) and torch.all(x[:, 0] == 9)
    x0, p0 = assemble(FL, lat, text, torch.tensor([3, 2]), voice, torch.tensor([6, 4]),
                      torch.zeros(2, dtype=torch.bool), torch.zeros(2, dtype=torch.bool))
    assert p0.tolist() == [1, 1] and x0.shape[1] == 6                      # the unconditional branch of guided inference


def test_schedules():
    assert lr_factor(0, 1000, 100, 0.1) == 0 and abs(lr_factor(100, 1000, 100, 0.1) - 1) < 1e-9
    assert abs(lr_factor(1000, 1000, 100, 0.1) - 0.1) < 1e-9 and lr_factor(50, 1000, 100, 0.1, start=200) == 0
    assert lr_factor(300, 1000, 100, 1.0, start=200) == 1.0
    assert ema_decay_at(0, 0.999) == 0.1 and ema_decay_at(100000, 0.999) == 0.999
