"""Encoder contract tests (CPU torch; run on a lab host, skipped where torch is absent)."""
import copy
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).parents[1]))
from upbn import schema_v3 as v3  # noqa: E402
from upbn.encoder import ARMS, UPBEncoder, UnknownLanguage, build_encoder  # noqa: E402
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
