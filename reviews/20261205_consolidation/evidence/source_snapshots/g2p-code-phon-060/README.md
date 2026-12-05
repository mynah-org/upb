# Historical G2P source capture — `code-phon-060`

Captured on 2026-12-05 from both DGXs before further G2P changes. This is the
phonetic frontend source named by the overnight matched G2P run, not the current
versioned candidate.

| host | source path | archive members | archive SHA256 |
|---|---|---:|---|
| DGX1 | `/home/gabriele/frankenstein-lab/code-phon-060/labs/phoneme_tts` | 161 | `67652f23a2842abdf4111b3f0bbb2ad7f5da35b19a57d179ba007fafef9205e9` |
| DGX2 | `/home/gabriele/frankenstein-lab/code-phon-060/labs/phoneme_tts` | 162 | `44f02bbcc06380e48b4c00f5d1c9e3e45c62b65665c8dd096f3a9aa4c80bce09` |

The key files used by the rule frontend were identical on both hosts:

| file | SHA256 |
|---|---|
| `ipa_words.py` | `9bfbdca968c53a7ebbeaf86b4a7785cff7599c26f158b9621ca1883f68f74245` |
| `rule_g2p.py` | `30ae231bf7ba04fe91a62827dd66b5c61edae803f039298f5534ac29dd6b3a3d` |
| `g2p/sw.csv` | `c3c041274b61732f326261bde9772753cc8fd0d57c77c63b5430da5b21772d05` |
| `g2p/am.csv` | `a74d77592a3f92d70fd0d3768cdd277397c5058ce5121c73d4d7d3f0ff51e948` |
| `g2p/am.rewrites.json` | `1f16c780dcbfd9742028bd742aab413f143b59536106717cf8120a9390b0a559` |

The overnight run is therefore attributable to this historical source snapshot
and its declared manifest, not retroactively to G2P worktree commits
`3cab5b8` or `ab7f155`. The current candidate adds explicit versioned tables,
opt-in Swahili stress and conservative Amharic postprocessing; those changes
need their own release validation.
