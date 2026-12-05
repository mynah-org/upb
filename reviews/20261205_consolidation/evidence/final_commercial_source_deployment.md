# Final commercial source deployment — 2026-12-05

This is the deployment evidence for the final local `main` baseline. It is
separate from historical G2P measurements, whose recorded source identities
are preserved unchanged.

## Source identity

- `mynah-s2s` official local `main`: `c6b6f4b965721c56528d22c466cc6267656b5cf8`
- release-content commit: `2dd1bb9023fd659bc2efeb119615635e12db8ce1`
- commercial runtime code commit: `634a816e8a7455c9967e0b1f17e4bc20b88e62eb`
- STIT official local `main`: `986d85379f77aab498ef5d83f3a22edce0c46ca2`
- DGX archive on both hosts: `source-baselines/mynah-s2s-5b915d5` (code-equivalent to current `main`; subsequent commits are docs/approval/PDF-only)
- source manifests commit: `53386a964f77dd2ea152717fc64ac99d87443fb5`
- source matrix commit: `db164d6f47491f7404340dc332c32194c23bc1dc`

Manifest SHA-256 values:

- DGX1: `9ecf83efe8e1e3e43bec716d19c2438f4436cb9b1c09355961f2587dc1f7f63f`
- DGX2: `be407d00b1a3f516053c087cb7787c29017e97c89373fede0a467ace8f969682`

Pinned runtime hashes are `ipa_words.py`
`035f451efb8ef9592fcc051e88d958687192ab56af4f010caa274e49be5a8602` and
`hybrid/tts/phonemes/frontend.py`
`643664e68415e745e579677c3c335b63726fbb949f3898568aa397a9014cbdaf`.

## Remote identity checks

The STIT source-identity helper was run against the updated manifest on both
hosts and returned `verdict: PASS`, with no failures. The imports resolved to
the versioned archive on both systems:

```text
/home/gabriele/fable-upb-staging/source-baselines/mynah-s2s-5b915d5/labs/phoneme_tts/ipa_words.py
/home/gabriele/fable-upb-staging/source-baselines/mynah-s2s-5b915d5/hybrid/tts/phonemes/frontend.py
```

Dependency versions matched on both hosts: `numpy 2.5.4`, `soundfile 0.14.0`,
and `torch 2.10.0+cu130`. Python was `3.12.3` on DGX1 and `3.12.16` on DGX2.

The actual frontend smoke on both hosts used `g2p_tables=v2`,
`sw=rules`, `am=rules`, and `keep_stress=True`:

```text
sw -> ˈm̩ɟi ˈmvua ˈndio
am -> bəβetəsəb
```

## Commercial boundary

The active commercial African profile uses eSpeak-ng or repository-authored
MIT rule tables. AfricaG2P/AfricaTTS are not dependencies, selected backends,
installer inputs, release inputs, or DGX runtime imports. Historical
non-commercial experiments remain labelled provenance only.

No public push was performed.
