# G1.1 MIT inference-only compatibility — 2026-12-15

Status: `MEASURED / INFERENCE_COMPATIBILITY_PASS`, not a training or release
promotion result. `G1-original` and the A0 staging checkpoint were not
modified.

## CPU sidecar gate

The locally tested comparison implementation was deployed with matching hashes:

- `compare_g1_ipa_frontends.py`: `95633515f0bff8f8ca81d4106fd3394ea63f8f8d275b2bbf437144374fa65f93`;
- `upbn/schema_v3.py`: `da6406bbca99b35e44ad77a55c27af48ab0758f1a2069dfe40a11ec2ad7399a1`;
- `upbn/phonetics_v2.py`: `de73c8d735cd0e071d5bbae8a4172901b9bfd846ad5e29844db3b3f8ba0acb9f`.

The v2 tables used for `sw/xh/yo` were the clean-room routes, including
Yoruba SHA `54611ac83627d3552160f08bded8d9b7bbf1405dcff815a9c28883107d6791bf`.
The complete 11,412-row CPU derivation had no source join miss, source IPA
mismatch or trace implementation mismatch:

| route | rows |
|---|---:|
| candidate clean | 3,681 |
| transform non-identity | 23 |
| unsafe transform | 381 |
| word alignment mismatch | 2 |
| no MIT table (historical route retained) | 7,325 |

The unsafe and alignment rows remain quarantined. No fallback to eSpeak or
another frontend was used by this derivation, and no training subset was
created from the result.

Evidence artifacts on `dgx`:

- sidecar/report: `~/upb-runtime/audit/g11-mit-compat-20261215-r1/sidecar-v2/`;
- `REPORT.json` SHA-256 `e8495a15e132330f6688257c54c8fed4a39d26d65cdbc558109f7f600e8ab702`;
- `g1_mit_sidecar.jsonl` SHA-256 `cd14ecaeed3e51fabe926ff781a1d25612f18303645c931a60c2d0166e7e2af2`.

## Existing-checkpoint serving gate

The admitted panel contains 10 rows: one historical control for `cs/en/hi/it`
and two candidate-clean MIT rows for each of `sw/xh/yo`. The same panel was
passed through G1 and A0, using verified release hashes, CPU inference,
`strict_ipa=true`, CFG 2.0, temperature 0.3, seed 11, EOS threshold -1.0 and
the 240-frame cap.

| check | result |
|---|---:|
| renders | 32/32 PASS |
| release hash verification | PASS for G1 and A0 |
| unknown-symbol rows | 0 |
| inference failures | 0 |
| cap-hit rows | 4 |
| MIT paired rows with identical frame count | 12/12 |

The frame-count agreement is only a serving compatibility observation. It does
not establish IPA equivalence, acoustic superiority, phonetic correctness or
prosodic improvement; the generated waveforms are not bit-identical and the
panel is too small for a scientific quality claim.

Artifacts:

- panel JSONL SHA-256 `c4576e4a045e619a128b95520e65b5d8a48313520c527b9d32e8df855b268ad7`;
- inference records SHA-256 `b8ae70d8ba9f589113dd637ffd7e786ff815234c444b4199286237217a6f7433`;
- summary SHA-256 `306e1cd7cda6c593f3c7d24b7f06ed7369cc8b44c26de4ee4c669e21075c4f18`.

The listening pack is offline-valid (`72/72` HTML audio references resolve,
`unzip -t` passes) and was copied to:

`~/Downloads/UPB_G11_MIT_INFERENCE_PACK_20261215_r1.zip`

ZIP SHA-256: `2a6717d7cfd0a7e2b2ef104cdaf0ef7795ba4e88866daf9e6d5dba70df152b80`.

## Decision

The inference-only compatibility gate passes for the admitted panel. This
removes the assumption that G1.1 necessarily needs a new training run, but it
does not close the G1.1 scientific gates. The remaining 381 unsafe, 23
non-identity and 2 alignment rows, table-rights/lineage adjudication and a
larger real-audio comparison remain prerequisites for any MIT training or
release claim. The next training proposal must therefore keep G1.1 separate
from EOS/prosody and Track U.
