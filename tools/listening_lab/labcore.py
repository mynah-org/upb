"""UPB Listening Laboratory: shared pieces (pure standard library).

Four separate concerns, one module each:
  labcore.py    case manifests (versioned JSONL), model registry (immutable identities), the audio store
  observe.py    scoring / observations attached to stored audio (validated, exploratory, unsupported are kept apart)
  generate.py   audio: ingestion of existing generations whose provenance is valid, and evaluator manifests / queue
                entries for missing cells (generation itself is the pinned evaluator's job, on the GPU queue)
  render.py     the static HTML page (no script dependency from outside, no backend)
References (human recordings, source links, licences) are part of the case manifests and are managed by
references.py. Nothing here invents audio: a missing cell is shown as missing with its reason.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import unicodedata

CASE_SCHEMA = "upb-lab-case/1"
KINDS = ("sentence", "word", "minimal_pair", "contrast")
CATEGORIES = ("trained", "acquired", "held_out_segment", "held_out_language", "zero_shot", "unsupported")
# phenomenon -> characters / substrings of the IPA that mark it (auto-tagging; a case may add tags by hand)
PHENOMENA = {"pharyngealization": ("ˤ", "ħ", "ʕ"), "uvular": ("q", "χ", "ʁ"), "click": ("ǀ", "ǁ", "ǃ", "ǂ", "ʘ"), "implosive": ("ɓ", "ɗ", "ʄ", "ɠ"),
             "retroflex": ("ʈ", "ɖ", "ɳ", "ɭ", "ʂ", "ʐ", "ɽ"), "aspiration": ("ʰ", "ʱ"), "labialization": ("ʷ",), "length": ("ː",),
             "lexical_stress": ("ˈ", "ˌ"), "tone": ("́", "̀", "̄", "̂", "̌", "˥", "˩", "˧"), "rhotic": ("r", "ɾ", "ɹ", "ʀ", "ɽ"),
             "nasal_vowel": ("̃",), "affricate": ("t͡s", "t͡ʃ", "d͡ʒ", "d͡z")}


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def tag_phenomena(ipa: str) -> list[str]:
    s = unicodedata.normalize("NFD", ipa)
    return sorted(k for k, marks in PHENOMENA.items() if any(m in s or m in ipa for m in marks))


def read_cases(paths: list[str]) -> list[dict]:
    """Case manifests: one JSON object per line. Refuses unknown schema, kinds, categories and duplicate ids."""
    out, seen = [], set()
    for p in paths:
        for n, line in enumerate(open(p, encoding="utf-8"), 1):
            if not line.strip():
                continue
            c = json.loads(line)
            if c.get("schema") != CASE_SCHEMA:
                raise ValueError(f"{p}:{n}: schema {c.get('schema')!r}, expected {CASE_SCHEMA}")
            for k in ("id", "version", "language", "kind", "category", "ipa"):
                if c.get(k) in (None, ""):
                    raise ValueError(f"{p}:{n}: case without {k}")
            if c["kind"] not in KINDS or c["category"] not in CATEGORIES:
                raise ValueError(f"{p}:{n}: kind / category {c['kind']!r} / {c['category']!r}")
            if c["id"] in seen:
                raise ValueError(f"{p}:{n}: duplicate case id {c['id']}")
            seen.add(c["id"])
            c.setdefault("phenomena", tag_phenomena(c["ipa"]))
            out.append(c)
    return out


def read_models(path: str) -> dict:
    """Model registry {label: {...}}. Every entry resolves to an IMMUTABLE identity (sha256 of the checkpoint, taken
    from its index file or computed); an alias entry {"alias_of": LABEL} is replaced by its target and keeps the
    alias name for display, so `latest` is always recorded as the identity it meant at build time."""
    reg = json.load(open(path, encoding="utf-8"))
    out = {}
    for label, m in reg["models"].items():
        target = m
        if "alias_of" in m:
            target = dict(reg["models"][m["alias_of"]]); target["alias"] = label; target["resolved_from"] = m["alias_of"]
        if not target.get("identity"):
            idx = target.get("index")
            if idx and os.path.exists(idx):
                target["identity"] = json.load(open(idx, encoding="utf-8"))["full_sha256"]
            elif target.get("checkpoint") and os.path.exists(target["checkpoint"]):
                target["identity"] = sha256_file(target["checkpoint"])
            else:
                raise ValueError(f"model {label}: no identity (give identity, index or checkpoint)")
        out[label] = target
    return out


def cell_key(case: dict, model: dict, settings: dict) -> str:
    """Cache key of one generated cell: case content, model IDENTITY and weights, inference settings. A different
    checkpoint, weights choice, prompt, seed or guidance is a different key: no silent reuse."""
    body = {"case": [case["id"], case["version"], case["ipa"], (case.get("prompt") or {}).get("audio_sha256") or (case.get("prompt") or {}).get("audio")],
            "model": [model["identity"], model.get("weights", "raw")], "settings": settings}
    return hashlib.sha256(json.dumps(body, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:24]


class Store:
    """Audio store: ROOT/cells/<key>.wav + <key>.json (what the audio is, where it came from, its observations)."""

    def __init__(self, root: str):
        self.root = root
        os.makedirs(os.path.join(root, "cells"), exist_ok=True)

    def path(self, key: str, ext: str) -> str:
        return os.path.join(self.root, "cells", f"{key}.{ext}")

    def get(self, key: str) -> dict | None:
        p = self.path(key, "json")
        return json.load(open(p, encoding="utf-8")) if os.path.exists(p) and os.path.exists(self.path(key, "wav")) else None

    def put(self, key: str, wav_src: str, meta: dict) -> dict:
        if self.get(key) is None:
            shutil.copyfile(wav_src, self.path(key, "wav") + ".tmp"); os.replace(self.path(key, "wav") + ".tmp", self.path(key, "wav"))
        meta = {**meta, "key": key, "audio_sha256": sha256_file(self.path(key, "wav"))}
        with open(self.path(key, "json") + ".tmp", "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=1)
        os.replace(self.path(key, "json") + ".tmp", self.path(key, "json"))
        return meta
