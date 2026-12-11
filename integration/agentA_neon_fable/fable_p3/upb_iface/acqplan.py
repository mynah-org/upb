"""Planning of a targeted acquisition experiment (P4). Pure Python.

A plan assigns every row a role and, for acquisition rows, the three texts the trainer needs:

  text      what the model is trained to say for this audio (donor rows are relabelled here)
  twin      the same text with the focus occurrence replaced by the confusable symbol
  locator   the same text with the focus occurrence replaced by a grossly different symbol
            (used only to find *where* in the audio the focus segment is, via the frozen model)
  control   the same text with an unrelated segment edited (specificity control for the contrast loss)

Evaluation rows are split by lexical novelty: ``novel_word`` rows contain the target only inside word
types that never occur in training. That split separates "learned these words" from "learned the sound".
"""
from __future__ import annotations

import hashlib
from collections import Counter, defaultdict
from dataclasses import dataclass

from . import edits
from .ipa import SegmentationConfig, analyse, segment_text


class PlanError(RuntimeError):
    pass


@dataclass(frozen=True)
class Spec:
    name: str
    target: str  # the symbol whose realisation is to be acquired
    twin: str  # the symbol it is confused with
    languages: tuple[str, ...]  # where it is to be acquired
    donors: tuple[tuple[str, str], ...] = ()  # (language, symbol in that language's labels) relabelled to target
    transfer_languages: tuple[str, ...] = ()  # evaluated only, never trained with the target
    locator_substitute: str = ""  # default: "a" for consonants, "s" for vowels
    control_from: str = "a"
    control_to: str = "i"

    @classmethod
    def from_json(cls, d: dict) -> "Spec":
        return cls(name=d["name"], target=d["target"], twin=d["twin"], languages=tuple(d["languages"]),
                   donors=tuple((x["language"], x["symbol"]) for x in d.get("donors", [])),
                   transfer_languages=tuple(d.get("transfer_languages", [])),
                   locator_substitute=d.get("locator_substitute", ""),
                   control_from=d.get("control_from", "a"), control_to=d.get("control_to", "i"))

    def locator(self) -> str:
        if self.locator_substitute:
            return self.locator_substitute
        a = analyse(self.target)
        from .ipa import BASES
        is_vowel = bool(a.bases) and BASES[a.bases[0]]["kind"] == "vowel"
        return "s" if is_vowel else "a"


def stable_fraction(key: str, seed: int) -> float:
    return int(hashlib.sha256(f"{seed}:{key}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF


def words_with(text: str, cfg: SegmentationConfig, segment: str) -> list[str]:
    return ["".join(w) for w in segment_text(text, cfg) if segment in w]


def _focus(text: str, cfg: SegmentationConfig, segment: str):
    occ = edits.occurrences(text, cfg, segment)
    return occ[len(occ) // 2] if occ else None


def context_class(text: str, cfg: SegmentationConfig, pos: tuple[int, int]) -> str:
    """Coarse left/right context of the focus segment inside its word: V, C, # (edge) or ' (stress)."""
    word = segment_text(text, cfg)[pos[0]]

    def cls(i: int) -> str:
        if i < 0 or i >= len(word):
            return "#"
        a = analyse(word[i])
        if not a.bases:
            return "'"
        from .ipa import BASES
        return "V" if BASES[a.bases[0]]["kind"] == "vowel" else "C"

    return f"{cls(pos[1] - 1)}_{cls(pos[1] + 1)}"


def acquisition_item(row: dict, cfg: SegmentationConfig, spec: Spec, true_symbol: str, other_symbol: str,
                     relabel_from: str | None = None) -> dict | None:
    """Texts for one acquisition or evaluation row whose audio contains ``true_symbol`` (after relabelling)."""
    ipa = row["ipa"]
    source = relabel_from or true_symbol
    pos = _focus(ipa, cfg, source)
    if pos is None:
        return None
    text = edits.substitute(ipa, cfg, pos, true_symbol) if relabel_from else edits.canonical(ipa, cfg)
    far = [p for p in edits.occurrences(text, cfg, spec.control_from) if p[0] != pos[0]]
    return {
        "filename": row["filename"], "language": row["language"], "speaker": str(row["speaker"]),
        "true_symbol": true_symbol, "text": text,
        "twin": edits.substitute(text, cfg, pos, other_symbol),
        "locator": edits.substitute(text, cfg, pos, spec.locator()),
        "control": edits.substitute(text, cfg, far[0], spec.control_to) if far else None,
        "focus_word": "".join(segment_text(text, cfg)[pos[0]]), "context": context_class(text, cfg, pos),
        "position_fraction": edits.position_fraction(text, cfg, pos),
        "phone_index": edits.phone_index(text, cfg, pos),
    }


def build_plan(train: list[dict], evals: list[dict], spec: Spec, cfg: SegmentationConfig, seed: int = 20261201,
               novel_word_share: float = 0.3, replay_rows: int = 400, max_acq_rows: int = 400) -> dict:
    if {str(r["speaker"]) for r in train} & {str(r["speaker"]) for r in evals}:
        raise PlanError("train and evaluation manifests share speakers")
    acq_langs = set(spec.languages)
    donor = dict(spec.donors)
    if acq_langs & set(spec.transfer_languages) or set(donor) & set(spec.transfer_languages):
        raise PlanError("a transfer language cannot also be an acquisition or donor language")

    # word types of the target in the acquisition languages; a share is reserved for evaluation
    types: Counter = Counter()
    for r in train + evals:
        if r["language"] in acq_langs:
            types.update(words_with(r["ipa"], cfg, spec.target))
    novel = {w for w in types if stable_fraction(w, seed) < novel_word_share}
    if not novel or len(novel) == len(types):
        raise PlanError(f"cannot split {len(types)} target word types into seen and novel")

    roles: dict[str, list[dict]] = defaultdict(list)
    dropped = Counter()
    replay_pool = []
    for r in train:
        lang = r["language"]
        if lang in spec.transfer_languages:
            dropped["train_transfer_language"] += 1  # never trained on, in any role
            continue
        if lang in acq_langs:
            if set(words_with(r["ipa"], cfg, spec.target)) & novel:
                dropped["train_contains_novel_word"] += 1
                continue
            item = acquisition_item(r, cfg, spec, spec.target, spec.twin)
            if item:
                roles["train_target"].append(item)
                continue
            item = acquisition_item(r, cfg, spec, spec.twin, spec.target)
            if item:
                roles["train_twin"].append(item)
                continue
        if lang in donor:
            item = acquisition_item(r, cfg, spec, spec.target, spec.twin, relabel_from=donor[lang])
            if item:
                roles["train_donor"].append(item)
                continue
        replay_pool.append(r)
    replay_pool.sort(key=lambda r: stable_fraction(r["filename"], seed))
    roles["train_replay"] = [{"filename": r["filename"], "language": r["language"], "speaker": str(r["speaker"]),
                              "text": r["ipa"]} for r in replay_pool[:replay_rows]]
    for k in ("train_target", "train_twin", "train_donor"):
        roles[k].sort(key=lambda it: stable_fraction(it["filename"], seed))
        roles[k] = roles[k][:max_acq_rows]

    seen_train_words = Counter(it["focus_word"] for it in roles["train_target"])
    for r in evals:
        lang = r["language"]
        if lang in acq_langs:
            item = acquisition_item(r, cfg, spec, spec.target, spec.twin)
            if item:
                kinds = set(words_with(r["ipa"], cfg, spec.target))
                if kinds <= novel:
                    roles["eval_novel_word"].append(item)
                elif not (kinds & novel) and item["focus_word"] in seen_train_words:
                    roles["eval_seen_word"].append(item)
                else:
                    dropped["eval_mixed_or_unseen_nonreserved_word"] += 1
                continue
            item = acquisition_item(r, cfg, spec, spec.twin, spec.target)
            if item:
                roles["eval_twin"].append(item)
                continue
        if lang in spec.transfer_languages:
            for true_s, other, role in ((spec.target, spec.twin, "eval_transfer_target"),
                                        (spec.twin, spec.target, "eval_transfer_twin")):
                item = acquisition_item(r, cfg, spec, true_s, other)
                if item:
                    roles[role].append(item)
                    break
            continue
        if lang not in donor:
            roles["eval_replay"].append({"filename": r["filename"], "language": lang, "speaker": str(r["speaker"]),
                                         "text": r["ipa"]})

    audit = {
        "target_word_types": len(types), "novel_word_types": len(novel),
        "rows": {k: len(v) for k, v in sorted(roles.items())}, "dropped": dict(dropped),
        "train_target_tokens_by_context": dict(Counter(it["context"] for it in roles["train_target"])),
        "eval_novel_tokens_by_context": dict(Counter(it["context"] for it in roles["eval_novel_word"])),
        "novel_contexts_unseen_in_training": sorted(
            {it["context"] for it in roles["eval_novel_word"]} - {it["context"] for it in roles["train_target"]}),
        "train_target_speakers": len({it["speaker"] for it in roles["train_target"]}),
        "eval_speakers": len({it["speaker"] for k, v in roles.items() if k.startswith("eval_") for it in v}),
        "replay_languages": dict(Counter(it["language"] for it in roles["train_replay"])),
    }
    problems = []
    for k, need in (("train_target", 20), ("train_replay", 50), ("eval_novel_word", 10), ("eval_twin", 10),
                    ("eval_replay", 20)):
        if len(roles[k]) < need:
            problems.append(f"{k} has {len(roles[k])} rows (need {need})")
    if spec.transfer_languages and not roles["eval_transfer_target"]:
        problems.append("no transfer-language row contains the target symbol")
    if audit["train_target_speakers"] < 4:
        problems.append("fewer than 4 training speakers for the target")
    return {"schema": "upb-acquisition-plan/1", "spec": spec.__dict__ | {"donors": [list(d) for d in spec.donors]},
            "segmentation": cfg.to_json(), "seed": seed, "novel_words": sorted(novel), "roles": dict(roles),
            "audit": audit, "problems": problems, "status": "BLOCKED" if problems else "PASS"}
