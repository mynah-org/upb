"""Pure label/vocab helpers for the D2B PT CTC recognizer.

Vocab convention (must match what d2_calib_battery reads):
vocab.json maps token -> id, "<pad>" is the CTC blank (id 0).
Phones come from stit.ctc_tail.expected_phones over IPA strings.
No torch/numpy imports here so the logic is unit-testable anywhere.
"""


def build_vocab(phones):
    """<pad>=0, then phones sorted by codepoint for determinism."""
    uniq = sorted(set(phones))
    vocab = {"<pad>": 0}
    for i, p in enumerate(uniq, start=1):
        vocab[p] = i
    return vocab


def encode_phones(phones, vocab):
    """Phone list -> id list; raises KeyError on OOV (fail closed)."""
    return [vocab[p] for p in phones]


def collapse_greedy(ids, blank=0):
    """CTC greedy collapse: drop blanks, merge repeats (blank-separated)."""
    out = []
    prev = None
    for i in ids:
        if i != blank and i != prev:
            out.append(i)
        prev = i
    return out


def phone_error_rate(ref_ids, hyp_ids):
    """Levenshtein-based PER over two rows (classic DP, O(n*m))."""
    n, m = len(ref_ids), len(hyp_ids)
    if n == 0:
        return 0.0 if m == 0 else 1.0
    prev = list(range(m + 1))
    for i in range(1, n + 1):
        cur = [i] + [0] * m
        for j in range(1, m + 1):
            cur[j] = min(
                prev[j] + 1,                      # deletion
                cur[j - 1] + 1,                   # insertion
                prev[j - 1] + (ref_ids[i - 1] != hyp_ids[j - 1]),  # subst
            )
        prev = cur
    return prev[m] / n
