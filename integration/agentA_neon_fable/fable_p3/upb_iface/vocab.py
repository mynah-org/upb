"""Interface vocabulary: compact segments -> embedding rows, tied to one tokenizer.

Pure Python. The tokenizer is duck-typed (HuggingFace ``tokenizers.Tokenizer``):
``token_to_id``, ``get_vocab_size``, ``encode(text).ids/.tokens`` and optionally
``normalizer.normalize_str``.

Row layout of the student table
-------------------------------
``[0, base_rows)``            the pretrained table, untouched ids (base_rows = n_bins + 1)
``[base_rows, pad_id)``       rows created for segments without a pretrained row
``pad_id = total_rows - 1``   padding row (the trainer pads with ``num_embeddings - 1``)

Nothing is reconstructed at load time: ids, initialisation sources and the
tokenizer fingerprint are serialised, and ``validate`` fails on any mismatch.
"""
from __future__ import annotations

import hashlib
import json
import random
import unicodedata
from dataclasses import dataclass

from .ipa import SegmentationConfig, normalize_text, segment_text

MARKER = "▁"  # SentencePiece word-start marker
SCHEMA = "upb-interface-contract/1"


class ContractError(RuntimeError):
    """The vocabulary, tokenizer or checkpoint do not belong together."""


class MissingRow(KeyError):
    """A segment has no row in this vocabulary."""


def tokenizer_fingerprint(tok) -> str:
    """Stable digest of the id <-> piece mapping."""
    n = tok.get_vocab_size()
    h = hashlib.sha256()
    for i in range(n):
        h.update(f"{i}\t{tok.id_to_token(i)}\n".encode())
    return h.hexdigest()


def detect_marker(tok) -> str:
    tokens = tok.encode("a").tokens
    if not tokens or not tokens[0].startswith(MARKER):
        raise ContractError(f"unsupported tokenizer: encode('a') gave {tokens!r}; expected a piece "
                            f"starting with the word-start marker {MARKER!r}")
    return MARKER


def _forms(tok, segment: str) -> list[str]:
    forms = [unicodedata.normalize("NFC", segment), unicodedata.normalize("NFD", segment)]
    norm = getattr(tok, "normalizer", None)
    if norm is not None:
        # some normalisers prepend the word-start marker or add spaces; the lookup adds the marker itself
        forms.append(norm.normalize_str(segment).replace(MARKER, "").strip())
    seen, out = set(), []
    for f in forms:
        if f and f not in seen:
            seen.add(f)
            out.append(f)
    return out


def native_id(tok, segment: str, initial: bool, n_bins: int) -> int | None:
    for form in _forms(tok, segment):
        i = tok.token_to_id((MARKER if initial else "") + form)
        if i is not None and 0 <= int(i) < n_bins:
            return int(i)
    return None


def key_of(segment: str, initial: bool) -> str:
    return (MARKER if initial else "") + segment


@dataclass
class Row:
    key: str
    segment: str
    initial: bool
    id: int
    native: bool
    init_ids: list[int]  # pretrained rows averaged to initialise a created row ([] for native rows)
    init_kind: str  # native | copy_internal | mean_chars | tokenizer_encode

    def to_json(self) -> dict:
        return {"key": self.key, "segment": self.segment, "initial": self.initial, "id": self.id,
                "native": self.native, "init_ids": self.init_ids, "init_kind": self.init_kind}


class InterfaceVocab:
    def __init__(self, cfg: SegmentationConfig, n_bins: int, rows: dict[str, Row], fingerprint: str,
                 reuse_native: bool, lang_tokens: dict[str, int]):
        self.cfg, self.n_bins, self.rows = cfg, n_bins, rows
        self.fingerprint, self.reuse_native, self.lang_tokens = fingerprint, reuse_native, lang_tokens

    # ------------------------------------------------------------------ construction
    @classmethod
    def build(cls, texts: list[str], tok, n_bins: int, cfg: SegmentationConfig, reuse_native: bool = True,
              languages: list[str] | None = None) -> "InterfaceVocab":
        """``reuse_native=False`` gives every segment a created row (used when the segment
        table must not share parameters with the pretrained pieces)."""
        if tok.get_vocab_size() != n_bins:
            raise ContractError(f"tokenizer has {tok.get_vocab_size()} pieces, n_bins={n_bins}")
        detect_marker(tok)
        keys: set[tuple[str, bool]] = set()
        for text in texts:
            for word in segment_text(text, cfg):
                for i, seg in enumerate(word):
                    keys.add((seg, i == 0))
        base_rows = n_bins + 1
        rows: dict[str, Row] = {}
        next_id = base_rows
        for seg, initial in sorted(keys):  # sorted: ids do not depend on corpus order
            nid = native_id(tok, seg, initial, n_bins)
            if nid is not None and reuse_native:
                rows[key_of(seg, initial)] = Row(key_of(seg, initial), seg, initial, nid, True, [], "native")
                continue
            if nid is not None:
                init, kind = [nid], "native"
            else:
                init, kind = cls._init_sources(tok, seg, initial, n_bins)
            rows[key_of(seg, initial)] = Row(key_of(seg, initial), seg, initial, next_id, False, init, kind)
            next_id += 1
        lang_tokens = {}
        for lang in sorted(set(languages or [])):
            lang_tokens[lang] = next_id
            next_id += 1
        return cls(cfg, n_bins, rows, tokenizer_fingerprint(tok), reuse_native, lang_tokens)

    @staticmethod
    def _init_sources(tok, seg: str, initial: bool, n_bins: int) -> tuple[list[int], str]:
        internal = native_id(tok, seg, False, n_bins)
        if initial and internal is not None:
            return [internal], "copy_internal"
        ids = []
        for j, ch in enumerate(unicodedata.normalize("NFD", seg)):
            i = native_id(tok, ch, initial and j == 0, n_bins)
            if i is None:
                i = native_id(tok, ch, False, n_bins)
            if i is None:
                ids = []
                break
            ids.append(i)
        if ids:
            return ids, "mean_chars"
        ids = [int(i) for i in tok.encode(seg).ids if 0 <= int(i) < n_bins]
        if not ids:
            raise ContractError(f"segment {seg!r} cannot be initialised from the tokenizer")
        return ids, "tokenizer_encode"

    # ------------------------------------------------------------------ geometry
    @property
    def base_rows(self) -> int:
        return self.n_bins + 1

    @property
    def created(self) -> list[Row]:
        return sorted((r for r in self.rows.values() if not r.native), key=lambda r: r.id)

    @property
    def total_rows(self) -> int:
        return self.base_rows + len(self.created) + len(self.lang_tokens) + 1

    @property
    def pad_id(self) -> int:
        return self.total_rows - 1

    # ------------------------------------------------------------------ encoding
    def word_ids(self, word: list[str]) -> list[int]:
        out = []
        for i, seg in enumerate(word):
            row = self.rows.get(key_of(seg, i == 0))
            if row is None:
                raise MissingRow(key_of(seg, i == 0))
            out.append(row.id)
        return out

    def compact_ids(self, text: str) -> list[int]:
        return [i for word in segment_text(text, self.cfg) for i in self.word_ids(word)]

    def mixed_ids(self, text: str, tok, rng: random.Random, p_compact: float) -> tuple[list[int], int, int]:
        """Per word: compact rows with probability ``p_compact``, else the tokenizer's own pieces.
        Returns (ids, compact_words, words). A word with a missing row raises; it is never
        silently encoded another way."""
        ids: list[int] = []
        n_compact = 0
        words = normalize_text(text, self.cfg).split()
        for raw, word in zip(words, segment_text(text, self.cfg), strict=True):
            if rng.random() < p_compact:
                ids.extend(self.word_ids(word))
                n_compact += 1
            else:
                ids.extend(int(i) for i in tok.encode(raw).ids)
        return ids, n_compact, len(words)

    def with_language(self, ids: list[int], language: str) -> list[int]:
        if not self.lang_tokens:
            return ids
        if language not in self.lang_tokens:
            raise MissingRow(f"language token for {language!r}")
        return [self.lang_tokens[language]] + ids

    # ------------------------------------------------------------------ serialisation
    def to_json(self) -> dict:
        body = {"schema": SCHEMA, "segmentation": self.cfg.to_json(), "n_bins": self.n_bins,
                "tokenizer_fingerprint": self.fingerprint, "reuse_native": self.reuse_native,
                "lang_tokens": self.lang_tokens, "total_rows": self.total_rows, "pad_id": self.pad_id,
                "rows": [r.to_json() for r in sorted(self.rows.values(), key=lambda r: r.key)]}
        body["contract_sha256"] = contract_digest(body)
        return body

    @classmethod
    def from_json(cls, d: dict) -> "InterfaceVocab":
        if d.get("schema") != SCHEMA:
            raise ContractError(f"unsupported contract schema {d.get('schema')!r}")
        body = {k: v for k, v in d.items() if k != "contract_sha256"}
        if contract_digest(body) != d.get("contract_sha256"):
            raise ContractError("contract digest mismatch: the file was edited or truncated")
        rows = {r["key"]: Row(**r) for r in d["rows"]}
        v = cls(SegmentationConfig.from_json(d["segmentation"]), d["n_bins"], rows, d["tokenizer_fingerprint"],
                d["reuse_native"], dict(d["lang_tokens"]))
        if v.total_rows != d["total_rows"] or v.pad_id != d["pad_id"]:
            raise ContractError("row geometry does not match the serialised contract")
        created = [r.id for r in v.created] + sorted(v.lang_tokens.values())
        if created != list(range(v.base_rows, v.base_rows + len(created))):
            raise ContractError("created row ids are not contiguous from base_rows")
        return v

    def validate(self, tok) -> None:
        """Fail unless ``tok`` is the tokenizer this vocabulary was built for."""
        if tok.get_vocab_size() != self.n_bins:
            raise ContractError(f"tokenizer has {tok.get_vocab_size()} pieces, contract says {self.n_bins}")
        if tokenizer_fingerprint(tok) != self.fingerprint:
            raise ContractError("tokenizer fingerprint differs from the contract")
        for r in self.rows.values():
            if r.native and native_id(tok, r.segment, r.initial, self.n_bins) != r.id:
                raise ContractError(f"native row of {r.key!r} moved")


def contract_digest(body: dict) -> str:
    return hashlib.sha256(json.dumps(body, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def check_word_additivity(tok, texts: list[str], cfg: SegmentationConfig) -> list[str]:
    """Texts for which encoding word by word differs from encoding the sentence. Mixed
    segmentation relies on this being empty."""
    bad = []
    for text in texts:
        norm = normalize_text(text, cfg)
        whole = [int(i) for i in tok.encode(norm).ids]
        parts = [int(i) for w in norm.split() for i in tok.encode(w).ids]
        if whole != parts:
            bad.append(text)
    return bad
