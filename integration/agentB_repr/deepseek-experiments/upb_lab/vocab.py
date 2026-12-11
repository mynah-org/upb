"""Symbol -> embedding-row vocabulary for the phonetic interface.

The vocabulary is a *contract*: training, evaluation and every audit read the
same serialized mapping, so the student cannot be trained on one id sequence
and evaluated on another.  A missing symbol raises; it is never encoded some
other way and never silently maps to row 0.

Row layout of the (expanded) pretrained lookup table::

    0 .. base_size-1     pretrained rows, untouched by construction
    base_size            the pretrained padding row (id ``PAD``)
    base_size+1 ..       one row per invented symbol
    last row             spare: ``nn.Embedding.num_embeddings - 1`` is the fill
                         id used by ``build_sequences_with_conditions`` for
                         masked text positions; keeping it unused means the
                         fill can never coincide with a real symbol.

Every invented row is initialized from the rows of the pretrained tokenizer's
own encoding of that symbol, and the source ids are recorded.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field

from .ipa import WORD_START, symbols


@dataclass
class RowSpec:
    key: str
    id: int
    native: bool  # reuses a pretrained row
    init_sources: list[int] = field(default_factory=list)  # pretrained ids averaged
    init_mode: str = "native"  # native | exact | mean | fallback
    first_seen: int = 0  # corpus index that introduced the key (provenance)


@dataclass
class SegmentVocabulary:
    scheme: str
    base_size: int  # pretrained tokenizer vocabulary size (ids 0..base_size-1)
    rows: dict[str, int] = field(default_factory=dict)
    specs: dict[str, RowSpec] = field(default_factory=dict)

    # -- ids
    @property
    def pad_id(self) -> int:
        """The pretrained padding row."""
        return self.base_size

    def next_id(self) -> int:
        return max([self.base_size] + list(self.rows.values())) + 1

    @property
    def n_rows(self) -> int:
        """Embedding rows needed: last symbol id + 1 spare + 1."""
        return self.next_id() + 1

    def invented(self) -> list[RowSpec]:
        return [self.specs[k] for k in sorted(self.specs, key=lambda k: self.specs[k].id) if not self.specs[k].native]

    def native_share(self) -> dict:
        n = len(self.specs)
        nat = sum(1 for s in self.specs.values() if s.native)
        return {"symbols": n, "native": nat, "invented": n - nat,
                "native_share": nat / n if n else 0.0}

    # -- text -> ids
    def ids(self, text: str) -> list[int]:
        out = []
        for key in symbols(text, self.scheme):
            if key not in self.rows:
                raise KeyError(f"symbol {key!r} is not in the vocabulary contract (scheme={self.scheme})")
            out.append(self.rows[key])
        return out

    def keys(self, text: str) -> list[str]:
        return symbols(text, self.scheme)

    # -- serialization
    def to_dict(self) -> dict:
        return {
            "scheme": self.scheme,
            "base_size": self.base_size,
            "pad_id": self.pad_id,
            "word_start_symbol": WORD_START,
            "rows": dict(sorted(self.rows.items(), key=lambda kv: kv[1])),
            "specs": {k: {"id": v.id, "native": v.native, "init_sources": v.init_sources,
                          "init_mode": v.init_mode, "first_seen": v.first_seen}
                      for k, v in sorted(self.specs.items(), key=lambda kv: kv[1].id)},
        }

    def digest(self) -> str:
        payload = json.dumps(self.to_dict(), sort_keys=True, ensure_ascii=False).encode()
        return hashlib.sha256(payload).hexdigest()

    def save(self, path) -> str:
        from pathlib import Path
        payload = self.to_dict()
        payload["digest"] = self.digest()
        Path(path).write_text(json.dumps(payload, ensure_ascii=False, indent=1) + "\n")
        return payload["digest"]

    @classmethod
    def load(cls, path) -> "SegmentVocabulary":
        payload = json.loads(open(path).read())
        vocab = cls(scheme=payload["scheme"], base_size=int(payload["base_size"]))
        for key, row in payload["rows"].items():
            spec = payload["specs"][key]
            vocab.rows[key] = int(row)
            vocab.specs[key] = RowSpec(key=key, id=int(spec["id"]), native=bool(spec["native"]),
                                       init_sources=list(spec.get("init_sources", [])),
                                       init_mode=spec.get("init_mode", "native"),
                                       first_seen=int(spec.get("first_seen", 0)))
        if payload.get("digest") and payload["digest"] != vocab.digest():
            raise ValueError(f"{path}: vocabulary digest mismatch (file was edited)")
        return vocab


def _token_lookup(tokenizer, key: str):
    """Native id of ``key`` in the pretrained tokenizer, or None.

    ``tokenizer`` is a pocket_tts ``JsonTokenizer``/``SentencePieceTokenizer``
    wrapper or the raw ``tokenizers.Tokenizer``.  Isolated ``encode()`` is never
    used: it would prepend the word-start marker and turn every symbol into a
    word-initial piece (the defect that invalidated the earlier segmentation
    probe).
    """
    backend = getattr(tokenizer, "tokenizer", tokenizer)
    if hasattr(backend, "token_to_id"):
        value = backend.token_to_id(key)
        return None if value is None else int(value)
    if hasattr(backend, "sp") and hasattr(backend.sp, "PieceToId"):
        value = int(backend.sp.PieceToId(key))
        return None if value < 0 else value
    raise TypeError("tokenizer has no token_to_id / PieceToId: pass the pocket_tts tokenizer wrapper")


def init_sources_for_key(tokenizer, key: str, base_size: int) -> tuple[list[int], str]:
    """Pretrained rows to average for an invented symbol, and how they were found."""
    backend = getattr(tokenizer, "tokenizer", tokenizer)
    try:
        ids = list(backend.encode(key).ids)
    except Exception:  # noqa: BLE001 -- a symbol the tokenizer cannot even encode
        return [], "fallback"
    valid = [int(i) for i in ids if 0 <= int(i) < base_size]
    if not valid:
        return [], "fallback"
    return valid, ("exact" if len(valid) == 1 else "mean")


def extend_vocabulary(vocab: SegmentVocabulary, texts: list[str], scheme: str, tokenizer) -> SegmentVocabulary:
    """Add every symbol ``scheme`` needs for ``texts`` to an existing contract, in place.

    One table can serve several schemes only if all of them draw their ids from the *same*
    contract. Two contracts built independently both start their invented rows at
    ``base_size + 1``: the ids of one are then meaningless (or out of range) in a table
    expanded for the other. A key string means the same symbol in every scheme, so rows
    already present are reused.
    """
    for index, text in enumerate(texts):
        for key in symbols(text, scheme):
            if key in vocab.rows:
                continue
            native = _token_lookup(tokenizer, key)
            if native is not None and native < vocab.base_size:
                vocab.rows[key] = native
                vocab.specs[key] = RowSpec(key=key, id=native, native=True, init_mode="native",
                                           first_seen=index)
            else:
                sources, mode = init_sources_for_key(tokenizer, key, vocab.base_size)
                row_id = vocab.next_id()
                vocab.rows[key] = row_id
                vocab.specs[key] = RowSpec(key=key, id=row_id, native=False,
                                           init_sources=sources, init_mode=mode,
                                           first_seen=index)
    ids = list(vocab.rows.values())
    if len(set(ids)) != len(ids):
        raise AssertionError("two symbols share an embedding row")
    if any(i == vocab.pad_id for i in ids):
        raise AssertionError("a symbol collides with the padding row")
    return vocab


def build_vocabulary(texts: list[str], scheme: str, tokenizer, base_size: int) -> SegmentVocabulary:
    """Build the contract from training text only.  Dev/test out-of-contract symbols raise."""
    return extend_vocabulary(SegmentVocabulary(scheme=scheme, base_size=base_size), texts, scheme,
                             tokenizer)


def missing_keys(text: str, vocab: SegmentVocabulary, schemes: tuple[str, ...]) -> list[str]:
    """Symbols of ``text`` under any of ``schemes`` that have no row in the contract."""
    return sorted({key for scheme in schemes for key in symbols(text, scheme) if key not in vocab.rows})


def filter_oov(texts: list[str], vocab: SegmentVocabulary) -> tuple[list[str], list[dict]]:
    """Drop texts whose symbols are not all in the contract.

    The contract is built from training text only, so an evaluation row can
    legitimately need a symbol the student has no row for.  Such a row is
    *dropped and counted*, never encoded another way (a silent zero row is the
    defect this rule exists to prevent).
    """
    kept, dropped = [], []
    for text in texts:
        missing = [key for key in vocab.keys(text) if key not in vocab.rows]
        if missing:
            dropped.append({"text": text, "missing": sorted(set(missing))})
        else:
            kept.append(text)
    return kept, dropped


def audit_vocabulary(vocab: SegmentVocabulary, texts: list[str]) -> dict:
    """Out-of-contract rate, sequence lengths and word-marker placement."""
    missing: dict[str, int] = {}
    lengths, n_symbols, markers = [], 0, 0
    for text in texts:
        keys = vocab.keys(text)
        lengths.append(len(keys))
        n_symbols += len(keys)
        for i, key in enumerate(keys):
            if key not in vocab.rows:
                missing[key] = missing.get(key, 0) + 1
            if key == WORD_START:
                markers += 1
    import statistics
    return {
        "rows": len(texts),
        "missing_symbols": missing,
        "oov_rate": sum(missing.values()) / max(1, n_symbols),
        "mean_symbol_len": statistics.fmean(lengths) if lengths else 0.0,
        "p50_symbol_len": statistics.median(lengths) if lengths else 0,
        "p90_symbol_len": _pct(lengths, 0.9),
        "max_symbol_len": max(lengths) if lengths else 0,
        "n_above_50": sum(1 for x in lengths if x > 50),
        "n_above_200": sum(1 for x in lengths if x > 200),
        "word_markers": markers,
    }


def _pct(values: list[int], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    k = min(len(ordered) - 1, max(0, int(round(q * (len(ordered) - 1)))))
    return float(ordered[k])
