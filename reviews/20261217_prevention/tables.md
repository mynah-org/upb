## E-A restricted to speech_found=True rows (trail=total for not-found rows in raw)
| corpus | n | found | dur med | trail med | trail p90 | >0.3s | >1s | lead med | lead>0.3 | word_trail med (n) |
|---|---|---|---|---|---|---|---|---|---|---|
| FR R3 (mls_frv) | 80 | 80 | 14.545 | 0.415 (0.36, 0.45) | 0.893 | 0.725 | 0.05 | 0.48 | 0.787 | 0.501 (0.44, 0.58) (80, >1s 0.113) |
| FR R1 (mls_frv) | 80 | 80 | 14.855 | 0.44 (0.4, 0.51) | 0.872 | 0.7 | 0.05 | 0.49 | 0.8 | 0.52 (0.44, 0.62) (80, >1s 0.163) |
| DE R1 (mls_dev) | 80 | 75 | 14.47 | 0.37 (0.32, 0.45) | 0.746 | 0.64 | 0.04 | 0.46 | 0.827 | 0.48 (0.42, 0.53) (80, >1s 0.05) |
| DE R2 (mls_dev) | 80 | 78 | 14.805 | 0.39 (0.315, 0.45) | 0.953 | 0.615 | 0.09 | 0.48 | 0.872 | 0.501 (0.42, 0.56) (80, >1s 0.125) |
| ES R1 (mls_esv) | 80 | 80 | 14.225 | 0.35 (0.31, 0.45) | 0.761 | 0.613 | 0.025 | 0.42 | 0.713 | 0.48 (0.401, 0.56) (80, >1s 0.05) |
| PT R1 (recipe_eu pt) | 80 | 80 | 14.9 | 0.41 (0.355, 0.475) | 0.923 | 0.675 | 0.1 | 0.52 | 0.7 | 0.55 (0.47, 0.68) (80, >1s 0.225) |
| FR frag donor (dgx2) | 80 | 80 | 5.662 | 0.014 (0.011, 0.015) | 0.177 | 0.087 | 0.0 | 0.06 | 0.15 | 0.05 (0.05, 0.05) (80, >1s 0.0) |
| PV pool r9pool7s | 200 | 199 | 6.012 | 0.621 (0.572, 0.72) | 1.62 | 0.864 | 0.221 | 0.04 | 0.035 | None None (0, >1s None) |

## E-A words-source diagnostics
FR R3 (mls_frv) joined_external= 80 sha= c9a10496b976 manifest_n= 722
FR R1 (mls_frv) joined_external= 80 sha= e21025a1ada2 manifest_n= 238
FR frag donor (dgx2) joined_external= 0 sha= d3d7f9f24d62 manifest_n= 704

## E-F end-repeat / cap / empty
| set | n | caps | empty | shortgen<=6fr | endrep_strict | endrep_loose4 (caps/noncaps hits) |
|---|---|---|---|---|---|---|
| B3DONOR25_PV500 | 188 | 24 (0.1277) | 0 | 0 | 0 | 1 (0/1) |
| B3DONOR25_FR500 | 100 | 1 (0.01) | 0 | 0 | 0 | 0 (0/0) |
| DEACQ_S11_PV500 | 188 | 8 (0.0426) | 0 | 0 | 0 | 1 (0/1) |
| DEACQ_S11_DE500 | 100 | 3 (0.03) | 0 | 0 | 0 | 0 (0/0) |
| T3C2_S11_PV500 | 188 | 17 (0.0904) | 0 | 0 | 0 | 1 (0/1) |
| T3C2_S11_FR500 | 100 | 0 (0.0) | 0 | 0 | 0 | 0 (0/0) |
| PTACQ_S11_PV500 | 188 | 20 (0.1064) | 0 | 0 | 0 | 0 (0/0) |
| PTACQ_S11_PT500 | 100 | 1 (0.01) | 0 | 0 | 0 | 0 (0/0) |

## E-F shortest quartile (ref_len <= Q1)
| set | n_Q1 | Q1 ref_len<= | caps in Q1 | cap_rate Q1 | cap_rate all | empty Q1 | shortgen Q1 |
|---|---|---|---|---|---|---|
| B3DONOR25_PV500 | 50 | 31.0 | 8 | 0.16 | 0.1277 | 0 | 0 |
| B3DONOR25_FR500 | 26 | 86.0 | 0 | 0.0 | 0.01 | 0 | 0 |
| DEACQ_S11_PV500 | 50 | 31.0 | 3 | 0.06 | 0.0426 | 0 | 0 |
| DEACQ_S11_DE500 | 25 | 97.75 | 0 | 0.0 | 0.03 | 0 | 0 |
| T3C2_S11_PV500 | 50 | 31.0 | 4 | 0.08 | 0.0904 | 0 | 0 |
| T3C2_S11_FR500 | 26 | 86.0 | 0 | 0.0 | 0.0 | 0 | 0 |
| PTACQ_S11_PV500 | 50 | 31.0 | 3 | 0.06 | 0.1064 | 0 | 0 |
| PTACQ_S11_PT500 | 25 | 110.75 | 0 | 0.0 | 0.01 | 0 | 0 |

## E-F loose4 hit examples
B3DONOR25_PV500 sw__common_voice_sw_30335436 seed 11 cap False k 5
DEACQ_S11_PV500 sw__common_voice_sw_30335436 seed 29 cap False k 6
T3C2_S11_PV500 sw__common_voice_sw_30335436 seed 11 cap False k 6

## #319 simulation (PV sets + targets)
| set | traces | no_crossing(=caps) | first<6 | first<12 | first_cross_min | first_cross_med | crossing_not_at_last |
|---|---|---|---|---|---|---|---|
| B3DONOR25_PV500 | 188 | 24 | 0 | 0 | 24 | 59.5 | 0 |
| B3DONOR25_FR500 | 100 | 1 | 0 | 0 | 31 | 124.0 | 0 |
| DEACQ_S11_PV500 | 188 | 8 | 0 | 0 | 24 | 62.5 | 0 |
| DEACQ_S11_DE500 | 100 | 3 | 0 | 0 | 22 | 123.0 | 0 |
| T3C2_S11_PV500 | 188 | 17 | 0 | 0 | 27 | 63.0 | 0 |
| T3C2_S11_FR500 | 100 | 0 | 0 | 0 | 25 | 109.5 | 0 |
| PTACQ_S11_PV500 | 188 | 20 | 0 | 0 | 26 | 62.5 | 0 |
| PTACQ_S11_PT500 | 100 | 1 | 0 | 0 | 82 | 133.0 | 0 |

## Pacing noncaps: eff_ratio median by ref_len quartile (gen trail median in s)
| set | Q1 eff (n) | Q2 eff (n) | Q3 eff (n) | Q4 eff (n) | all-noncap eff | gen_trail med | gen_lead med |
|---|---|---|---|---|---|
| B3DONOR25_PV500 | 0.8623 (42) | 0.8429 (39) | 0.8011 (40) | 0.8586 (43) | 0.8441 | 0.98 | 0.0 |
| B3DONOR25_FR500 | 0.6833 (26) | 0.7737 (28) | 0.8003 (21) | 0.8411 (24) | 0.7803 | 0.58 | 0.58 |
| DEACQ_S11_PV500 | 0.86 (47) | 0.8235 (44) | 0.8351 (44) | 0.9032 (45) | 0.8564 | 1.05 | 0.0 |
| DEACQ_S11_DE500 | 0.7236 (25) | 0.7989 (25) | 0.8327 (27) | 0.886 (20) | 0.8059 | 0.58 | 0.5 |
| T3C2_S11_PV500 | 0.8826 (46) | 0.859 (39) | 0.8664 (42) | 0.8451 (44) | 0.8595 | 1.04 | 0.0 |
| T3C2_S11_FR500 | 0.6258 (26) | 0.7385 (29) | 0.7212 (21) | 0.7796 (24) | 0.7243 | 0.11 | 0.12 |
| PTACQ_S11_PV500 | 0.86 (47) | 0.8187 (40) | 0.8225 (42) | 0.8806 (39) | 0.8478 | 1.09 | 0.0 |
| PTACQ_S11_PT500 | 0.7701 (25) | 0.8766 (27) | 0.8706 (22) | 0.976 (25) | 0.8812 | 0.54 | 0.54 |

## Pacing caps vs noncaps
| set | caps n | caps eff_ratio med | caps total_ratio med | caps gen_trail med | noncaps gen_trail med | ref_trail med (items) |
|---|---|---|---|---|---|---|
| B3DONOR25_PV500 | 24 | 0.8024 | 3.8898 | 16.08 | 0.98 | 0.596 |
| B3DONOR25_FR500 | 1 | 1.059 | 1.7894 | 8.74 | 0.58 | 0.35 |
| DEACQ_S11_PV500 | 8 | 0.7885 | 3.3152 | 15.93 | 1.05 | 0.596 |
| DEACQ_S11_DE500 | 3 | 0.8968 | 1.4264 | 7.16 | 0.58 | 0.46 |
| T3C2_S11_PV500 | 17 | 0.9397 | 3.4409 | 15.08 | 1.04 | 0.596 |
| T3C2_S11_FR500 | 0 | None | None | None | 0.11 | 0.35 |
| PTACQ_S11_PV500 | 20 | 0.8586 | 3.2935 | 14.9 | 1.09 | 0.596 |
| PTACQ_S11_PT500 | 1 | 1.4334 | 1.3813 | 0.0 | 0.54 | 0.32 |
