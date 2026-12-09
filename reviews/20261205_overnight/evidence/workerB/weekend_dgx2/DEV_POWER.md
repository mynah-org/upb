# Dev-cell power / precision (CPU; hold untouched)

Dev-cell power / precision (CPU; coordinator item 3; hold split untouched). For each dev cell of the frozen readouts
(candidate vs single specialist, paired item-cluster bootstrap 95 % CI of delta d), the bootstrap standard error is
estimated as SE = (upper - lower) / 3.92; minimum detectable effect (two-sided alpha .05, power .80) MDE = 2.80 * SE;
non-inferiority interval width = upper - lower; power to show lower 95 >= -.10 when the true difference is 0:
Phi(.10 / SE - 1.96); the n at which that power reaches .80 is n_obs * (2.80 * SE / .10)^2 (units scale as 1 / SE^2).

| readout | arm | cell | units m/p | delta d [95 %] | NI width | SE | MDE80 | P(show NI) at true 0 | units for P=.8 |
|---|---|---|---|---|---|---|---|---|---|
| B25_dev | sum11 | ta|ɻ|r | 11/38 | -0.205 [-0.411, -0.002] | 0.409 | 0.1043 | 0.292 | 0.158 | 94 |
| B25_dev | sum11 | ta|ɖ|d | 38/41 | -0.012 [-0.098, 0.067] | 0.165 | 0.0421 | 0.118 | 0.661 | 53 |
| B25_dev | sum11 | ta|ʈ|t | 21/38 | +0.061 [-0.009, 0.144] | 0.153 | 0.039 | 0.109 | 0.726 | 26 |
| B25_dev | sum11 | ta|ɭ|l | 38/38 | -0.101 [-0.224, 0.014] | 0.238 | 0.0607 | 0.17 | 0.377 | 110 |
| B25_dev | sum11 | kab|q|k | 18/12 | +0.174 [0.048, 0.304] | 0.256 | 0.0653 | 0.183 | 0.334 | 41 |
| B25_dev | sum11 | kab|ħ|h | 13/8 | not evaluable | | | | | |
| B25_dev | sum11 | kab|zˤ|z | 5/9 | not evaluable | | | | | |
| B25_dev | sum11 | kab|ðˤ|ð | 47/39 | -0.075 [-0.172, 0.017] | 0.189 | 0.0482 | 0.135 | 0.545 | 72 |
| B25_dev | c1_75 | ta|ɻ|r | 11/38 | -0.182 [-0.458, 0.012] | 0.47 | 0.1199 | 0.336 | 0.13 | 124 |
| B25_dev | c1_75 | ta|ɖ|d | 38/41 | -0.026 [-0.119, 0.053] | 0.172 | 0.0439 | 0.123 | 0.625 | 58 |
| B25_dev | c1_75 | ta|ʈ|t | 21/38 | +0.071 [-0.02, 0.174] | 0.194 | 0.0495 | 0.139 | 0.524 | 41 |
| B25_dev | c1_75 | ta|ɭ|l | 38/38 | -0.018 [-0.137, 0.095] | 0.232 | 0.0592 | 0.166 | 0.393 | 105 |
| B25_dev | c1_75 | kab|q|k | 18/12 | -0.202 [-0.462, 0.0] | 0.462 | 0.1179 | 0.33 | 0.133 | 131 |
| B25_dev | c1_75 | kab|ħ|h | 13/8 | not evaluable | | | | | |
| B25_dev | c1_75 | kab|zˤ|z | 5/9 | not evaluable | | | | | |
| B25_dev | c1_75 | kab|ðˤ|ð | 47/39 | -0.054 [-0.167, 0.063] | 0.23 | 0.0587 | 0.164 | 0.399 | 106 |
| B30_dev | targeted | ta|ɻ|r | 11/38 | +0.011 [0.0, 0.038] | 0.038 | 0.0097 | 0.027 | 1.0 | 1 |
| B30_dev | targeted | ta|ɖ|d | 38/41 | -0.001 [-0.075, 0.07] | 0.145 | 0.037 | 0.104 | 0.771 | 41 |
| B30_dev | targeted | ta|ʈ|t | 21/38 | -0.130 [-0.347, 0.081] | 0.428 | 0.1092 | 0.306 | 0.148 | 197 |
| B30_dev | targeted | ta|ɭ|l | 38/38 | -0.234 [-0.405, -0.061] | 0.344 | 0.0878 | 0.246 | 0.206 | 230 |
| B30_dev | targeted | kab|q|k | 18/12 | -0.565 [-0.783, -0.357] | 0.426 | 0.1087 | 0.304 | 0.149 | 112 |
| B30_dev | targeted | kab|ħ|h | 13/8 | not evaluable | | | | | |
| B30_dev | targeted | kab|zˤ|z | 5/9 | not evaluable | | | | | |
| B30_dev | targeted | kab|ðˤ|ð | 47/39 | -0.717 [-0.871, -0.559] | 0.312 | 0.0796 | 0.223 | 0.241 | 194 |
| B30M_dev | b30m | ta|ɻ|r | 11/38 | -0.262 [-0.513, -0.011] | 0.502 | 0.1281 | 0.359 | 0.119 | 142 |
| B30M_dev | b30m | ta|ɖ|d | 38/41 | +0.001 [-0.087, 0.085] | 0.172 | 0.0439 | 0.123 | 0.625 | 58 |
| B30M_dev | b30m | ta|ʈ|t | 21/38 | -0.037 [-0.13, 0.054] | 0.184 | 0.0469 | 0.131 | 0.568 | 37 |
| B30M_dev | b30m | ta|ɭ|l | 38/38 | -0.088 [-0.222, 0.042] | 0.264 | 0.0673 | 0.189 | 0.317 | 136 |
| B30M_dev | b30m | kab|q|k | 18/12 | -0.158 [-0.36, 0.0] | 0.36 | 0.0918 | 0.257 | 0.192 | 80 |
| B30M_dev | b30m | kab|ħ|h | 13/8 | not evaluable | | | | | |
| B30M_dev | b30m | kab|zˤ|z | 5/9 | not evaluable | | | | | |
| B30M_dev | b30m | kab|ðˤ|ð | 47/39 | -0.113 [-0.237, 0.016] | 0.253 | 0.0645 | 0.181 | 0.341 | 128 |
| B25_dev_pooled_SUPPLEMENTARY | sum11 | ta|ɻ|r | 11/38 | -0.193 [-0.352, -0.014] | 0.338 | 0.0862 | 0.241 | 0.212 | 65 |
| B25_dev_pooled_SUPPLEMENTARY | sum11 | ta|ɖ|d | 38/41 | -0.011 [-0.059, 0.034] | 0.093 | 0.0237 | 0.066 | 0.988 | 17 |
| B25_dev_pooled_SUPPLEMENTARY | sum11 | ta|ʈ|t | 21/38 | +0.080 [0.028, 0.145] | 0.117 | 0.0298 | 0.084 | 0.918 | 15 |
| B25_dev_pooled_SUPPLEMENTARY | sum11 | ta|ɭ|l | 38/38 | -0.086 [-0.206, 0.027] | 0.233 | 0.0594 | 0.166 | 0.391 | 106 |
| B25_dev_pooled_SUPPLEMENTARY | sum11 | kab|q|k | 18/12 | +0.109 [0.024, 0.2] | 0.176 | 0.0449 | 0.126 | 0.605 | 19 |
| B25_dev_pooled_SUPPLEMENTARY | sum11 | kab|ħ|h | 13/8 | not evaluable | | | | | |
| B25_dev_pooled_SUPPLEMENTARY | sum11 | kab|zˤ|z | 5/9 | not evaluable | | | | | |
| B25_dev_pooled_SUPPLEMENTARY | sum11 | kab|ðˤ|ð | 47/39 | -0.074 [-0.157, -0.003] | 0.154 | 0.0393 | 0.11 | 0.721 | 48 |
