# Disagreement cases for listening (written by rule from the decodes of 2026-12-12; nothing was listened to here)

Audio: real recordings under `data/kab_raw/wav/`; generated under `runs/XZ2/<ARM>/kab/wav/` (zˤ panel) and `runs/QX2/<ARM>/kab/wav/` (q panel) of the campaign tree on worker 1. The day pack shows other rows of the same arms; these are the rows where probe and decode disagree.

## 1. zˤ held out, hybrid seed 2 (HYBRID-XZS-S2): probe MARKED, decode NOT z, real recording decoded z
Listen for: is there a sibilant at all at the position, or a v / ð / vowel with a backed quality? Compare with seed 1 (HYBRID-XZS) on the same row.

| recording | token index | generated file | probe score | decoded (generated) | decoded (real) |
|---|---|---|---|---|---|
| common_voice_kab_17363562 | 14 | upb_true_cfg2__common_voice_kab_17363562__s11.wav | 8.2 | ð | z |
| common_voice_kab_17422612 | 2 | upb_true_cfg2__common_voice_kab_17422612__s11.wav | 3.4 | o | z |
| common_voice_kab_17456799 | 10 | upb_true_cfg2__common_voice_kab_17456799__s11.wav | 5.7 | ð | z |
| common_voice_kab_17504461 | 13 | upb_true_cfg2__common_voice_kab_17504461__s11.wav | 3.4 | l | z |
| common_voice_kab_17523952 | 28 | upb_true_cfg2__common_voice_kab_17523952__s11.wav | 9.3 | o | z |
| common_voice_kab_17570772 | 6 | upb_true_cfg2__common_voice_kab_17570772__s11.wav | 6.4 | v | z |
| common_voice_kab_17622469 | 14 | upb_true_cfg2__common_voice_kab_17622469__s11.wav | 6.5 | deleted | z |
| common_voice_kab_17637718 | 2 | upb_true_cfg2__common_voice_kab_17637718__s11.wav | 8.6 | a | z |

(70 tokens in this class)

## 2. Same rows class in seed 1 (HYBRID-XZS): probe MARKED and decode z
The reference of a held-out zˤ that keeps its base.

| recording | token index | generated file | probe score | decoded (generated) | decoded (real) |
|---|---|---|---|---|---|
| common_voice_kab_17363562 | 14 | upb_true_cfg2__common_voice_kab_17363562__s11.wav | 7.0 | z | z |
| common_voice_kab_17422612 | 12 | upb_true_cfg2__common_voice_kab_17422612__s11.wav | 4.8 | z | z |
| common_voice_kab_17456799 | 10 | upb_true_cfg2__common_voice_kab_17456799__s11.wav | 6.9 | z | z |
| common_voice_kab_17504461 | 13 | upb_true_cfg2__common_voice_kab_17504461__s11.wav | 0.6 | z | z |
| common_voice_kab_17523952 | 2 | upb_true_cfg2__common_voice_kab_17523952__s11.wav | 11.0 | z | deleted |
| common_voice_kab_17570772 | 6 | upb_true_cfg2__common_voice_kab_17570772__s11.wav | 4.9 | z | z |
| common_voice_kab_17622469 | 14 | upb_true_cfg2__common_voice_kab_17622469__s11.wav | 5.8 | z | z |
| common_voice_kab_17637718 | 2 | upb_true_cfg2__common_voice_kab_17637718__s11.wav | 7.3 | z | z |

(59 tokens in this class)

## 3. Seen arm (HYBRID-A4K), q: probe MARKED, decode p, real recording decoded q
Listen for: a uvular stop, a labial stop, or something between? This is the largest class of the q disagreement.

| recording | token index | generated file | probe score | decoded (generated) | decoded (real) |
|---|---|---|---|---|---|
| common_voice_kab_17414745 | 19 | upb_true_cfg2__common_voice_kab_17414745__s11.wav | 8.9 | p | q |
| common_voice_kab_17422289 | 2 | upb_true_cfg2__common_voice_kab_17422289__s11.wav | 10.9 | p | q |
| common_voice_kab_17447145 | 3 | upb_true_cfg2__common_voice_kab_17447145__s11.wav | 16.1 | p | q |
| common_voice_kab_17456793 | 27 | upb_true_cfg2__common_voice_kab_17456793__s11.wav | 13.4 | p | q |
| common_voice_kab_17556822 | 9 | upb_true_cfg2__common_voice_kab_17556822__s11.wav | 9.9 | p | q |
| common_voice_kab_17578311 | 66 | upb_true_cfg2__common_voice_kab_17578311__s11.wav | 12.2 | p | q |
| common_voice_kab_17625515 | 8 | upb_true_cfg2__common_voice_kab_17625515__s11.wav | 25.0 | p | q |
| common_voice_kab_17644565 | 4 | upb_true_cfg2__common_voice_kab_17644565__s11.wav | 2.8 | p | q |

(63 tokens in this class)

## 4. Seen arm, q: probe MARKED and decode q
The seen arm's best q tokens: are these real uvulars?

| recording | token index | generated file | probe score | decoded (generated) | decoded (real) |
|---|---|---|---|---|---|
| common_voice_kab_17588503 | 29 | upb_true_cfg2__common_voice_kab_17588503__s11.wav | 10.3 | q | q |
| common_voice_kab_17648561 | 13 | upb_true_cfg2__common_voice_kab_17648561__s11.wav | 20.2 | q | deleted |
| common_voice_kab_17648561 | 15 | upb_true_cfg2__common_voice_kab_17648561__s11.wav | 16.5 | q | q |
| common_voice_kab_17771070 | 18 | upb_true_cfg2__common_voice_kab_17771070__s11.wav | 23.1 | q | q |
| common_voice_kab_17938592 | 3 | upb_true_cfg2__common_voice_kab_17938592__s11.wav | 25.5 | q | q |
| common_voice_kab_17951005 | 14 | upb_true_cfg2__common_voice_kab_17951005__s11.wav | 24.4 | q | q |
| common_voice_kab_18000150 | 1 | upb_true_cfg2__common_voice_kab_18000150__s11.wav | 26.3 | q | q |
| common_voice_kab_18005680 | 19 | upb_true_cfg2__common_voice_kab_18005680__s11.wav | 7.5 | q | q |

(27 tokens in this class)

## 5. Seen arm, PLAIN k decoded ɡ (parent decodes k on the same token)
Listen for: is plain k voiced or weakened after the acquisition (twin damage)?

| recording | token index | generated file | probe score | decoded (generated) | decoded (real) |
|---|---|---|---|---|---|
| common_voice_kab_17511898 | 9 | upb_true_cfg2__common_voice_kab_17511898__s11.wav | -26.9 | ɡ | k |
| common_voice_kab_17570774 | 17 | upb_true_cfg2__common_voice_kab_17570774__s11.wav | -22.2 | ɡ | k |
| common_voice_kab_17654189 | 1 | upb_true_cfg2__common_voice_kab_17654189__s11.wav | -29.9 | ɡ | deleted |
| common_voice_kab_17660956 | 31 | upb_true_cfg2__common_voice_kab_17660956__s11.wav | -19.9 | ɡ | deleted |
| common_voice_kab_17751646 | 11 | upb_true_cfg2__common_voice_kab_17751646__s11.wav | -21.5 | ɡ | k |
| common_voice_kab_17771070 | 7 | upb_true_cfg2__common_voice_kab_17771070__s11.wav | -20.3 | ɡ | k |
| common_voice_kab_17771099 | 19 | upb_true_cfg2__common_voice_kab_17771099__s11.wav | -20.1 | ɡ | k |
| common_voice_kab_17820537 | 1 | upb_true_cfg2__common_voice_kab_17820537__s11.wav | -17.5 | ɡ | k |

(22 tokens in this class)

## 6. Seen arm, PLAIN h not decoded h (parent decodes h on the same token)
Listen for: is plain h still an h, or weakened / deleted, while ħ sounds like h?

| recording | token index | generated file | probe score | decoded (generated) | decoded (real) |
|---|---|---|---|---|---|
| common_voice_kab_17363916 | 28 | upb_true_cfg2__common_voice_kab_17363916__s11.wav | -9.0 | deleted | h |
| common_voice_kab_17363920 | 3 | upb_true_cfg2__common_voice_kab_17363920__s11.wav | -5.5 | deleted | dʒ |
| common_voice_kab_17520652 | 1 | upb_true_cfg2__common_voice_kab_17520652__s11.wav | -9.7 | iː | h |
| common_voice_kab_17588486 | 43 | upb_true_cfg2__common_voice_kab_17588486__s11.wav | -7.7 | v | h |
| common_voice_kab_17588503 | 11 | upb_true_cfg2__common_voice_kab_17588503__s11.wav | -11.9 | j | h |
| common_voice_kab_17820562 | 1 | upb_true_cfg2__common_voice_kab_17820562__s11.wav | -7.2 | ʔ | h |
| common_voice_kab_17970985 | 14 | upb_true_cfg2__common_voice_kab_17970985__s11.wav | 1.4 | ʊ | h |
| common_voice_kab_18180313 | 12 | upb_true_cfg2__common_voice_kab_18180313__s11.wav | -5.9 | ɑː | h |

(17 tokens in this class)

## 7. Seen arm, ħ decoded h
The acquired ħ: pharyngeal or glottal?

| recording | token index | generated file | probe score | decoded (generated) | decoded (real) |
|---|---|---|---|---|---|
| common_voice_kab_17414737 | 2 | upb_true_cfg2__common_voice_kab_17414737__s11.wav | 13.1 | h | ɹ |
| common_voice_kab_17422289 | 4 | upb_true_cfg2__common_voice_kab_17422289__s11.wav | 9.2 | h | deleted |
| common_voice_kab_17615184 | 1 | upb_true_cfg2__common_voice_kab_17615184__s11.wav | -0.7 | h | h |
| common_voice_kab_17624054 | 14 | upb_true_cfg2__common_voice_kab_17624054__s11.wav | -3.6 | h | h |
| common_voice_kab_17625515 | 24 | upb_true_cfg2__common_voice_kab_17625515__s11.wav | 8.3 | h | ħ |
| common_voice_kab_17637719 | 2 | upb_true_cfg2__common_voice_kab_17637719__s11.wav | 10.8 | h | ħ |
| common_voice_kab_17638255 | 2 | upb_true_cfg2__common_voice_kab_17638255__s11.wav | 2.3 | h | h |
| common_voice_kab_17638255 | 32 | upb_true_cfg2__common_voice_kab_17638255__s11.wav | 1.6 | h | h |

(50 tokens in this class)
