"""Utterance- and speaker-disjoint split utility.

Neon round-2 correction: decodability must use utterance- and
speaker-disjoint splits. The prototype's interleaved even/odd frame
split inside one utterance measures temporal interpolation, not
decodability -- and is impossible here by construction: the unit of
splitting is the whole UtteranceGroup. This module exposes no
frame-level split function at all; frames of an utterance can only
travel together inside their group.

Guarantees (asserted on every returned split):
- no utterance_id appears on both sides;
- no speaker_id appears on both sides (selecting a test utterance
  expands the test side to ALL utterances by that speaker);
- no (utterance_id, frame_id) pair appears on both sides when
  frame_ids are recorded;
- no non-empty text_id appears on both sides when text_ids are
  recorded (parallel-corpus guard: identical text by different
  speakers must not straddle the split; empty text_id = unknown
  and is not checked -- callers with parallel texts must record it);
- both sides non-empty, duplicate group entries rejected.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = [
    "UtteranceGroup", "SplitResult", "SplitError",
    "split_by_held_out", "deterministic_group_split",
    "assert_disjoint",
]


class SplitError(ValueError):
    """Disjointness contract violated."""


@dataclass(frozen=True)
class UtteranceGroup:
    utterance_id: str
    speaker_id: str
    n_frames: int = 0
    frame_ids: tuple = ()
    text_id: str = ""

    def __post_init__(self):
        if not isinstance(self.utterance_id, str) or not self.utterance_id:
            raise SplitError("utterance_id must be a non-empty str")
        if not isinstance(self.speaker_id, str) or not self.speaker_id:
            raise SplitError(
                "speaker_id must be a non-empty str (unknown speaker "
                "cannot be guaranteed disjoint -- fail closed)")
        if isinstance(self.n_frames, bool) or not isinstance(self.n_frames, (int, np.integer)):
            raise SplitError("n_frames must be an int")
        object.__setattr__(self, "n_frames", int(self.n_frames))
        if self.n_frames < 0:
            raise SplitError("n_frames must be >= 0")
        if not isinstance(self.text_id, str):
            raise SplitError("text_id must be a str (empty = unknown)")
        object.__setattr__(self, "frame_ids", tuple(self.frame_ids))
        if self.frame_ids and len(self.frame_ids) != self.n_frames:
            raise SplitError("frame_ids length must equal n_frames when given")


@dataclass(frozen=True)
class SplitResult:
    train: tuple
    test: tuple

    @property
    def train_utterance_ids(self):
        return tuple(g.utterance_id for g in self.train)

    @property
    def test_utterance_ids(self):
        return tuple(g.utterance_id for g in self.test)

    @property
    def train_speaker_ids(self):
        return tuple(sorted({g.speaker_id for g in self.train}))

    @property
    def test_speaker_ids(self):
        return tuple(sorted({g.speaker_id for g in self.test}))


def _index_groups(groups) -> list:
    groups = list(groups)
    if not groups:
        raise SplitError("groups must be non-empty")
    for g in groups:
        if not isinstance(g, UtteranceGroup):
            raise SplitError(f"expected UtteranceGroup, got {type(g).__name__}")
    ids = [g.utterance_id for g in groups]
    if len(set(ids)) != len(ids):
        raise SplitError("duplicate utterance_id in groups")
    return groups


def assert_disjoint(train, test) -> None:
    """Raise SplitError if utterance, speaker, or recorded frame
    identity overlaps between sides. Catches hand-built interleaved
    frame splits (same utterance on both sides) as well."""
    train, test = list(train), list(test)
    if not train or not test:
        raise SplitError("both train and test must be non-empty")
    tu = {g.utterance_id for g in train}
    te = {g.utterance_id for g in test}
    if tu & te:
        raise SplitError(f"utterance overlap: {sorted(tu & te)}")
    ts = {g.speaker_id for g in train}
    tes = {g.speaker_id for g in test}
    if ts & tes:
        raise SplitError(f"speaker overlap: {sorted(ts & tes)}")
    tt = {g.text_id for g in train if g.text_id}
    tet = {g.text_id for g in test if g.text_id}
    if tt & tet:
        raise SplitError(f"text overlap: {sorted(tt & tet)}")
    tf = {(g.utterance_id, f) for g in train for f in g.frame_ids}
    tef = {(g.utterance_id, f) for g in test for f in g.frame_ids}
    if tf & tef:
        raise SplitError(f"frame overlap: {sorted(tf & tef, key=str)[:5]}")


def split_by_held_out(groups, *, test_utterance_ids=(), test_speaker_ids=()) -> SplitResult:
    """Hold out whole utterances/speakers. Holding out an utterance
    also holds out every utterance by its speaker (speaker-disjoint
    by construction). Unknown ids raise instead of silently no-op."""
    groups = _index_groups(groups)
    test_utterance_ids = tuple(test_utterance_ids)
    test_speaker_ids = tuple(test_speaker_ids)
    if not test_utterance_ids and not test_speaker_ids:
        raise SplitError("nothing held out: pass test_utterance_ids and/or test_speaker_ids")
    known_u = {g.utterance_id for g in groups}
    known_s = {g.speaker_id for g in groups}
    unknown_u = set(test_utterance_ids) - known_u
    unknown_s = set(test_speaker_ids) - known_s
    if unknown_u:
        raise SplitError(f"unknown test utterance ids: {sorted(unknown_u)}")
    if unknown_s:
        raise SplitError(f"unknown test speaker ids: {sorted(unknown_s)}")
    held_speakers = set(test_speaker_ids)
    held_speakers.update(g.speaker_id for g in groups
                         if g.utterance_id in set(test_utterance_ids))
    held_u = set(test_utterance_ids)
    test = tuple(g for g in groups
                 if g.utterance_id in held_u or g.speaker_id in held_speakers)
    train = tuple(g for g in groups if g not in test)
    # identity-based exclusion above uses dataclass equality; groups are
    # unique by utterance_id so equality cannot alias distinct groups.
    result = SplitResult(train=train, test=test)
    assert_disjoint(result.train, result.test)
    return result


def deterministic_group_split(groups, *, test_fraction: float, seed: int) -> SplitResult:
    """Seeded speaker-disjoint split (Neon round-3 fix).

    Speakers (not utterances) are shuffled with Random(seed) and
    added to test greedily until the test side reaches
    ceil(test_fraction * n_utt) utterances. The realised fraction
    can exceed the nominal one by less than one speaker's utterance
    count (reported via the returned groups -- callers must not
    assume the nominal fraction). Nominating utterances first and
    expanding by speaker (the old implementation) collapses under
    the birthday paradox: with many utterances per speaker almost
    every speaker is nominated and the train side empties.
    Same (groups, fraction, seed) always yields the same split.
    Fails closed if reaching the target would consume every speaker.
    """
    groups = _index_groups(groups)
    frac = float(test_fraction)
    if not np.isfinite(frac) or not (0.0 < frac < 1.0):
        raise SplitError(f"test_fraction must be in (0,1), got {test_fraction!r}")
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise SplitError("seed must be an int")
    by_speaker: dict = {}
    for g in groups:
        by_speaker.setdefault(g.speaker_id, []).append(g)
    speakers = sorted(by_speaker)
    rng = np.random.default_rng(int(seed))
    order = rng.permutation(len(speakers))
    shuffled = [speakers[i] for i in order.tolist()]
    target = int(np.ceil(frac * len(groups)))
    chosen: list = []
    n_test = 0
    for spk in shuffled:
        if n_test >= target:
            break
        chosen.append(spk)
        n_test += len(by_speaker[spk])
    if len(chosen) >= len(speakers):
        raise SplitError(
            "test_fraction would consume every speaker; "
            f"{len(speakers)} speakers, target {target} of "
            f"{len(groups)} utterances -- lower test_fraction")
    return split_by_held_out(groups, test_speaker_ids=sorted(chosen))
