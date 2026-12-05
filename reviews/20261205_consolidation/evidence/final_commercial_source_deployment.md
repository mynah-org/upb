# Final commercial source deployment — 2026-12-05

This is the deployment evidence for the final local `main` baseline. It is
separate from historical G2P measurements, whose recorded source identities
are preserved unchanged.

## Source identity

- `mynah-s2s` official local `main`: `c6b6f4b965721c56528d22c466cc6267656b5cf8`
- release-content commit: `2dd1bb9023fd659bc2efeb119615635e12db8ce1`
- commercial runtime code commit: `634a816e8a7455c9967e0b1f17e4bc20b88e62eb`
- STIT official local `main`: `986d85379f77aab498ef5d83f3a22edce0c46ca2`
- DGX archive on both hosts: `source-baselines/mynah-s2s-c6b6f4b`, with `SOURCE_COMMIT=c6b6f4b965721c56528d22c466cc6267656b5cf8`
- deployment tarball SHA-256: `915dc7292b8ccaadf92889c1cc29322114f7852b57a172c9fc81fb09f893b981`
- previous `mynah-s2s-5b915d5` archive and manifest retained as historical provenance
- source manifests commit: `9fd0c4a4a97e0908d8c71171018a6732f32d5782`
- source matrix commit: `08bf0dccf017009657b79d70042a542ef1309439`

The host-local manifests now include `phonemizer==3.6.0` in the checked
dependency set. Their post-update SHA-256 values are:

- DGX1: `0b464d2a9161576c48aef4da0387890bca9f6ee98faeec54a2bd05e23a9e800e`
- DGX2: `3cdf42deb6dd6f396f7fc91cc66b358ff34fcbdc551b9657f03116be2a44b919`

Pinned runtime hashes are `ipa_words.py`
`035f451efb8ef9592fcc051e88d958687192ab56af4f010caa274e49be5a8602` and
`hybrid/tts/phonemes/frontend.py`
`643664e68415e745e579677c3c335b63726fbb949f3898568aa397a9014cbdaf`.

## Remote identity checks

The STIT source-identity helper was run against the updated manifest on both
hosts and returned `verdict: PASS`, with no failures. The imports resolved to
the current versioned archive on both systems:

```text
/home/gabriele/fable-upb-staging/source-baselines/mynah-s2s-c6b6f4b/labs/phoneme_tts/ipa_words.py
/home/gabriele/fable-upb-staging/source-baselines/mynah-s2s-c6b6f4b/hybrid/tts/phonemes/frontend.py
```

Dependency versions matched on both hosts: `numpy 2.5.4`, `soundfile 0.14.0`,
`torch 2.10.0+cu130`, and `phonemizer 3.6.0`. Python was `3.12.3` on DGX1
and `3.12.16` on DGX2; `libespeak-ng 1.51` was loaded on both.

The actual frontend smoke on both hosts used the commercial profile mapping
(`sw=espeak`, `am=espeak`, rule tables for `zu/yo/ha/lg/rw`) and produced:

```text
sw -> ˈm̩ɟi mvˈua n̩dˈio
am -> bəβetəsəb
```

## Commercial boundary

The active commercial African profile uses eSpeak-ng or repository-authored
MIT rule tables. AfricaG2P/AfricaTTS are not dependencies, selected backends,
installer inputs, release inputs, or DGX runtime imports. Historical
non-commercial experiments remain labelled provenance only.

No public push was performed.
