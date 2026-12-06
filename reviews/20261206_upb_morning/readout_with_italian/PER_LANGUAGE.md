# UPB-native morning checkpoint readout

Audio rows are existing free-running WAVs scored by STIT `genaudio@1`/`acoustic@1`. Percentages are energy/timing estimates, not calibrated phonetic judgments. `content/recognition` is the saved XLS-R CTC readout: only cells with a valid real-speech floor are labelled calibrated for content comparison; it is not a phonetic-contrast evaluator.

## Per-language true-language panel

| system | lang | n | gen_s | real_s | ratio | cap% | empty% | trail% | pause% | early% | long% | content/recognition |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B_orig_1K | cs | 4 | 8.48 | 6.58 | 1.289 | 0.0 | 0.0 | 50.0 | 50.0 | 50.0 | 0.0 | CALIBRATED_CONTENT PER=0.652; del=0.2384; ins=0.0993; sub=0.3146 |
| B_orig_1K | en | 4 | 5.36 | 5.278 | 1.016 | 0.0 | 0.0 | 0.0 | 75.0 | 0.0 | 0.0 | CALIBRATED_CONTENT PER=0.776; del=0.3059; ins=0.0059; sub=0.4647 |
| B_orig_1K | hi | 4 | 4.0 | 3.07 | 1.303 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | EXPLORATORY_CONTENT PER=0.839; del=0.1864; ins=0.0763; sub=0.5763 |
| B_orig_1K | rw | 4 | 3.48 | 3.388 | 1.027 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | EXPLORATORY_CONTENT PER=0.797; del=0.178; ins=0.0339; sub=0.5847 |
| B_orig_1K | sw | 4 | 3.64 | 4.198 | 0.867 | 0.0 | 0.0 | 0.0 | 25.0 | 0.0 | 0.0 | CALIBRATED_CONTENT PER=0.337; del=0.0481; ins=0.2019; sub=0.0865 |
| B_orig_1K | xh | 4 | 7.76 | 5.735 | 1.353 | 25.0 | 75.0 | 0.0 | 100.0 | 0.0 | 100.0 | EXPLORATORY_CONTENT PER=0.803; del=0.5; ins=0.0051; sub=0.298 |
| B_orig_1K | yo | 4 | 3.6 | 5.075 | 0.709 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | EXPLORATORY_CONTENT PER=0.646; del=0.0417; ins=0.1979; sub=0.4062 |
| B_orig_2K | cs | 4 | 7.52 | 6.58 | 1.143 | 0.0 | 0.0 | 50.0 | 50.0 | 50.0 | 0.0 | CALIBRATED_CONTENT PER=0.705; del=0.3411; ins=0.1126; sub=0.2517 |
| B_orig_2K | en | 4 | 5.24 | 5.278 | 0.993 | 0.0 | 0.0 | 0.0 | 75.0 | 0.0 | 0.0 | CALIBRATED_CONTENT PER=0.782; del=0.1647; ins=0.0353; sub=0.5824 |
| B_orig_2K | hi | 4 | 4.76 | 3.07 | 1.55 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | EXPLORATORY_CONTENT PER=0.797; del=0.1356; ins=0.1356; sub=0.5254 |
| B_orig_2K | rw | 4 | 4.0 | 3.388 | 1.181 | 0.0 | 0.0 | 0.0 | 50.0 | 0.0 | 0.0 | EXPLORATORY_CONTENT PER=0.864; del=0.1017; ins=0.1186; sub=0.6441 |
| B_orig_2K | sw | 4 | 4.12 | 4.198 | 0.981 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | CALIBRATED_CONTENT PER=0.452; del=0.0288; ins=0.3173; sub=0.1058 |
| B_orig_2K | xh | 4 | 10.0 | 5.735 | 1.744 | 25.0 | 25.0 | 0.0 | 100.0 | 33.3 | 0.0 | EXPLORATORY_CONTENT PER=0.793; del=0.3687; ins=0.0051; sub=0.4192 |
| B_orig_2K | yo | 4 | 3.32 | 5.075 | 0.654 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | EXPLORATORY_CONTENT PER=0.667; del=0.0625; ins=0.1771; sub=0.4271 |
| B_orig_4K | cs | 4 | 9.04 | 6.58 | 1.374 | 0.0 | 25.0 | 33.3 | 66.7 | 33.3 | 0.0 | CALIBRATED_CONTENT PER=0.775; del=0.3179; ins=0.1291; sub=0.3278 |
| B_orig_4K | en | 4 | 7.56 | 5.278 | 1.432 | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | CALIBRATED_CONTENT PER=0.894; del=0.0824; ins=0.1235; sub=0.6882 |
| B_orig_4K | hi | 4 | 5.08 | 3.07 | 1.655 | 0.0 | 0.0 | 0.0 | 50.0 | 0.0 | 0.0 | EXPLORATORY_CONTENT PER=0.958; del=0.0085; ins=0.1864; sub=0.7627 |
| B_orig_4K | it | 2 | 4.48 | 10.95 | 0.409 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | NOT_SCORED |
| B_orig_4K | rw | 4 | 3.76 | 3.388 | 1.11 | 0.0 | 0.0 | 0.0 | 25.0 | 0.0 | 0.0 | EXPLORATORY_CONTENT PER=0.822; del=0.1864; ins=0.2119; sub=0.4237 |
| B_orig_4K | sw | 4 | 4.32 | 4.198 | 1.029 | 0.0 | 0.0 | 0.0 | 25.0 | 0.0 | 0.0 | CALIBRATED_CONTENT PER=0.596; del=0.0288; ins=0.375; sub=0.1923 |
| B_orig_4K | xh | 4 | 9.16 | 5.735 | 1.597 | 25.0 | 25.0 | 0.0 | 66.7 | 66.7 | 0.0 | EXPLORATORY_CONTENT PER=0.818; del=0.5; ins=0.0101; sub=0.3081 |
| B_orig_4K | yo | 4 | 3.92 | 5.075 | 0.772 | 0.0 | 0.0 | 0.0 | 25.0 | 0.0 | 0.0 | EXPLORATORY_CONTENT PER=0.760; del=0.1042; ins=0.3542; sub=0.3021 |
| B_orig_6K | cs | 4 | 9.92 | 6.58 | 1.508 | 0.0 | 0.0 | 50.0 | 50.0 | 50.0 | 0.0 | CALIBRATED_CONTENT PER=0.775; del=0.3709; ins=0.0762; sub=0.3278 |
| B_orig_6K | en | 4 | 10.12 | 5.278 | 1.917 | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | CALIBRATED_CONTENT PER=0.841; del=0.1765; ins=0.0471; sub=0.6176 |
| B_orig_6K | hi | 4 | 4.64 | 3.07 | 1.511 | 0.0 | 0.0 | 0.0 | 25.0 | 0.0 | 0.0 | EXPLORATORY_CONTENT PER=0.890; del=0.0763; ins=0.1356; sub=0.678 |
| B_orig_6K | rw | 4 | 4.32 | 3.388 | 1.275 | 0.0 | 0.0 | 0.0 | 50.0 | 0.0 | 25.0 | EXPLORATORY_CONTENT PER=0.924; del=0.0847; ins=0.178; sub=0.661 |
| B_orig_6K | sw | 4 | 4.8 | 4.198 | 1.143 | 0.0 | 0.0 | 0.0 | 25.0 | 0.0 | 0.0 | CALIBRATED_CONTENT PER=0.577; del=0.0096; ins=0.2788; sub=0.2885 |
| B_orig_6K | xh | 4 | 8.96 | 5.735 | 1.562 | 0.0 | 50.0 | 50.0 | 100.0 | 100.0 | 0.0 | EXPLORATORY_CONTENT PER=0.833; del=0.3434; ins=0.0152; sub=0.4747 |
| B_orig_6K | yo | 4 | 3.68 | 5.075 | 0.725 | 0.0 | 0.0 | 0.0 | 25.0 | 0.0 | 0.0 | EXPLORATORY_CONTENT PER=0.719; del=0.0208; ins=0.1979; sub=0.5 |
| B_orig_8K | cs | 4 | 9.08 | 6.58 | 1.38 | 0.0 | 25.0 | 33.3 | 100.0 | 33.3 | 0.0 | CALIBRATED_CONTENT PER=0.778; del=0.3709; ins=0.0364; sub=0.3709 |
| B_orig_8K | en | 4 | 9.52 | 5.278 | 1.804 | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | CALIBRATED_CONTENT PER=0.876; del=0.1529; ins=0.1647; sub=0.5588 |
| B_orig_8K | hi | 4 | 4.92 | 3.07 | 1.603 | 0.0 | 0.0 | 0.0 | 50.0 | 0.0 | 25.0 | EXPLORATORY_CONTENT PER=0.907; del=0.0424; ins=0.1441; sub=0.7203 |
| B_orig_8K | rw | 4 | 11.68 | 3.388 | 3.447 | 50.0 | 0.0 | 0.0 | 25.0 | 0.0 | 50.0 | EXPLORATORY_CONTENT PER=0.932; del=0.1949; ins=0.0763; sub=0.661 |
| B_orig_8K | sw | 4 | 6.0 | 4.198 | 1.429 | 0.0 | 0.0 | 0.0 | 50.0 | 0.0 | 0.0 | CALIBRATED_CONTENT PER=0.663; del=0.0288; ins=0.3173; sub=0.3173 |
| B_orig_8K | xh | 4 | 9.64 | 5.735 | 1.681 | 0.0 | 75.0 | 0.0 | 100.0 | 100.0 | 0.0 | EXPLORATORY_CONTENT PER=0.848; del=0.3737; ins=0.0; sub=0.4747 |
| B_orig_8K | yo | 4 | 3.64 | 5.075 | 0.717 | 0.0 | 0.0 | 0.0 | 25.0 | 0.0 | 0.0 | EXPLORATORY_CONTENT PER=0.677; del=0.0312; ins=0.2604; sub=0.3854 |
| B_lr_cum6K | cs | 4 | 9.08 | 6.58 | 1.38 | 0.0 | 0.0 | 50.0 | 75.0 | 50.0 | 0.0 | NOT_SCORED: existing saved readout has no reduced-LR recogniser pass |
| B_lr_cum6K | en | 4 | 10.04 | 5.278 | 1.902 | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | NOT_SCORED: existing saved readout has no reduced-LR recogniser pass |
| B_lr_cum6K | hi | 4 | 3.32 | 3.07 | 1.081 | 0.0 | 0.0 | 0.0 | 25.0 | 0.0 | 0.0 | NOT_SCORED: existing saved readout has no reduced-LR recogniser pass |
| B_lr_cum6K | rw | 4 | 3.84 | 3.388 | 1.133 | 0.0 | 0.0 | 0.0 | 50.0 | 0.0 | 0.0 | NOT_SCORED: existing saved readout has no reduced-LR recogniser pass |
| B_lr_cum6K | sw | 4 | 5.12 | 4.198 | 1.22 | 0.0 | 0.0 | 0.0 | 25.0 | 0.0 | 0.0 | NOT_SCORED: existing saved readout has no reduced-LR recogniser pass |
| B_lr_cum6K | xh | 4 | 8.28 | 5.735 | 1.444 | 0.0 | 75.0 | 0.0 | 100.0 | 100.0 | 0.0 | NOT_SCORED: existing saved readout has no reduced-LR recogniser pass |
| B_lr_cum6K | yo | 4 | 3.44 | 5.075 | 0.678 | 0.0 | 0.0 | 0.0 | 25.0 | 0.0 | 0.0 | NOT_SCORED: existing saved readout has no reduced-LR recogniser pass |
| B_lr_cum4K | cs | 4 | 9.0 | 6.58 | 1.368 | 0.0 | 0.0 | 50.0 | 75.0 | 50.0 | 0.0 | NOT_SCORED: existing saved readout has no reduced-LR recogniser pass |
| B_lr_cum4K | en | 4 | 4.32 | 5.278 | 0.818 | 0.0 | 0.0 | 0.0 | 75.0 | 50.0 | 0.0 | NOT_SCORED: existing saved readout has no reduced-LR recogniser pass |
| B_lr_cum4K | hi | 4 | 3.44 | 3.07 | 1.121 | 0.0 | 0.0 | 0.0 | 25.0 | 25.0 | 0.0 | NOT_SCORED: existing saved readout has no reduced-LR recogniser pass |
| B_lr_cum4K | rw | 4 | 2.8 | 3.388 | 0.826 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | NOT_SCORED: existing saved readout has no reduced-LR recogniser pass |
| B_lr_cum4K | sw | 4 | 4.48 | 4.198 | 1.067 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | NOT_SCORED: existing saved readout has no reduced-LR recogniser pass |
| B_lr_cum4K | xh | 4 | 8.4 | 5.735 | 1.465 | 0.0 | 75.0 | 0.0 | 100.0 | 100.0 | 0.0 | NOT_SCORED: existing saved readout has no reduced-LR recogniser pass |
| B_lr_cum4K | yo | 4 | 3.48 | 5.075 | 0.686 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | NOT_SCORED: existing saved readout has no reduced-LR recogniser pass |
| C_orig_1K | cs | 4 | 6.88 | 6.58 | 1.046 | 0.0 | 0.0 | 50.0 | 100.0 | 75.0 | 0.0 | CALIBRATED_CONTENT PER=0.719; del=0.3146; ins=0.0397; sub=0.3642 |
| C_orig_1K | en | 4 | 8.88 | 5.278 | 1.682 | 0.0 | 0.0 | 0.0 | 100.0 | 25.0 | 0.0 | CALIBRATED_CONTENT PER=0.800; del=0.3; ins=0.1471; sub=0.3529 |
| C_orig_1K | hi | 4 | 6.48 | 3.07 | 2.111 | 0.0 | 0.0 | 0.0 | 25.0 | 0.0 | 25.0 | EXPLORATORY_CONTENT PER=1.119; del=0.0593; ins=0.4322; sub=0.6271 |
| C_orig_1K | rw | 4 | 3.8 | 3.388 | 1.122 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | EXPLORATORY_CONTENT PER=0.890; del=0.1356; ins=0.2288; sub=0.5254 |
| C_orig_1K | sw | 4 | 5.68 | 4.198 | 1.353 | 0.0 | 0.0 | 0.0 | 50.0 | 0.0 | 0.0 | CALIBRATED_CONTENT PER=0.663; del=0.0096; ins=0.5096; sub=0.1442 |
| C_orig_1K | xh | 4 | 8.76 | 5.735 | 1.527 | 0.0 | 75.0 | 100.0 | 100.0 | 100.0 | 0.0 | EXPLORATORY_CONTENT PER=0.833; del=0.1919; ins=0.0404; sub=0.601 |
| C_orig_1K | yo | 4 | 4.44 | 5.075 | 0.875 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | EXPLORATORY_CONTENT PER=0.854; del=0.0; ins=0.5104; sub=0.3438 |
| C_orig_2K | cs | 4 | 11.08 | 6.58 | 1.684 | 0.0 | 0.0 | 25.0 | 100.0 | 25.0 | 0.0 | CALIBRATED_CONTENT PER=0.732; del=0.0596; ins=0.202; sub=0.4702 |
| C_orig_2K | en | 4 | 8.88 | 5.278 | 1.682 | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | CALIBRATED_CONTENT PER=0.912; del=0.1176; ins=0.2118; sub=0.5824 |
| C_orig_2K | hi | 4 | 6.44 | 3.07 | 2.098 | 0.0 | 0.0 | 0.0 | 25.0 | 0.0 | 25.0 | EXPLORATORY_CONTENT PER=1.085; del=0.0085; ins=0.4746; sub=0.6017 |
| C_orig_2K | rw | 4 | 4.4 | 3.388 | 1.299 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | EXPLORATORY_CONTENT PER=0.941; del=0.0; ins=0.3983; sub=0.5424 |
| C_orig_2K | sw | 4 | 5.44 | 4.198 | 1.296 | 0.0 | 0.0 | 0.0 | 25.0 | 0.0 | 0.0 | CALIBRATED_CONTENT PER=0.788; del=0.0096; ins=0.6731; sub=0.1058 |
| C_orig_2K | xh | 4 | 9.24 | 5.735 | 1.611 | 0.0 | 100.0 | None | None | None | None | EXPLORATORY_CONTENT PER=0.828; del=0.2323; ins=0.0; sub=0.596 |
| C_orig_2K | yo | 4 | 4.48 | 5.075 | 0.883 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | EXPLORATORY_CONTENT PER=0.833; del=0.0; ins=0.4896; sub=0.3438 |
| C_orig_4K | cs | 4 | 10.08 | 6.58 | 1.532 | 0.0 | 0.0 | 0.0 | 100.0 | 50.0 | 0.0 | CALIBRATED_CONTENT PER=0.695; del=0.0695; ins=0.2053; sub=0.4205 |
| C_orig_4K | en | 4 | 9.84 | 5.278 | 1.864 | 0.0 | 0.0 | 0.0 | 75.0 | 0.0 | 0.0 | CALIBRATED_CONTENT PER=0.806; del=0.2118; ins=0.0824; sub=0.5118 |
| C_orig_4K | hi | 4 | 6.2 | 3.07 | 2.02 | 0.0 | 0.0 | 0.0 | 50.0 | 0.0 | 0.0 | EXPLORATORY_CONTENT PER=1.085; del=0.0085; ins=0.4153; sub=0.661 |
| C_orig_4K | it | 2 | 14.12 | 10.95 | 1.289 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | NOT_SCORED |
| C_orig_4K | rw | 4 | 4.6 | 3.388 | 1.358 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | EXPLORATORY_CONTENT PER=1.000; del=0.0085; ins=0.5; sub=0.4915 |
| C_orig_4K | sw | 4 | 5.72 | 4.198 | 1.363 | 0.0 | 0.0 | 0.0 | 25.0 | 0.0 | 0.0 | CALIBRATED_CONTENT PER=0.788; del=0.0; ins=0.625; sub=0.1635 |
| C_orig_4K | xh | 4 | 10.72 | 5.735 | 1.869 | 0.0 | 50.0 | 50.0 | 100.0 | 100.0 | 0.0 | EXPLORATORY_CONTENT PER=0.894; del=0.202; ins=0.0404; sub=0.6515 |
| C_orig_4K | yo | 4 | 4.56 | 5.075 | 0.899 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | EXPLORATORY_CONTENT PER=0.802; del=0.0104; ins=0.5104; sub=0.2812 |
| C_orig_6K | cs | 4 | 12.2 | 6.58 | 1.854 | 0.0 | 0.0 | 50.0 | 75.0 | 50.0 | 0.0 | CALIBRATED_CONTENT PER=0.772; del=0.1722; ins=0.1457; sub=0.4536 |
| C_orig_6K | en | 4 | 8.04 | 5.278 | 1.523 | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | CALIBRATED_CONTENT PER=0.882; del=0.1294; ins=0.2353; sub=0.5176 |
| C_orig_6K | hi | 4 | 6.48 | 3.07 | 2.111 | 0.0 | 0.0 | 0.0 | 50.0 | 0.0 | 0.0 | EXPLORATORY_CONTENT PER=1.076; del=0.0169; ins=0.3644; sub=0.6949 |
| C_orig_6K | rw | 4 | 4.12 | 3.388 | 1.216 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | EXPLORATORY_CONTENT PER=0.924; del=0.0424; ins=0.2881; sub=0.5932 |
| C_orig_6K | sw | 4 | 5.4 | 4.198 | 1.286 | 0.0 | 0.0 | 0.0 | 50.0 | 0.0 | 0.0 | CALIBRATED_CONTENT PER=0.663; del=0.0; ins=0.5673; sub=0.0962 |
| C_orig_6K | xh | 4 | 9.36 | 5.735 | 1.632 | 0.0 | 75.0 | 0.0 | 100.0 | 100.0 | 0.0 | EXPLORATORY_CONTENT PER=0.864; del=0.404; ins=0.0; sub=0.4596 |
| C_orig_6K | yo | 4 | 4.44 | 5.075 | 0.875 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | EXPLORATORY_CONTENT PER=0.792; del=0.0; ins=0.4479; sub=0.3438 |
| C_orig_8K | cs | 4 | 9.68 | 6.58 | 1.471 | 0.0 | 0.0 | 50.0 | 100.0 | 50.0 | 0.0 | CALIBRATED_CONTENT PER=0.712; del=0.2285; ins=0.1424; sub=0.3411 |
| C_orig_8K | en | 4 | 8.64 | 5.278 | 1.637 | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | CALIBRATED_CONTENT PER=0.976; del=0.1412; ins=0.2588; sub=0.5765 |
| C_orig_8K | hi | 4 | 5.32 | 3.07 | 1.733 | 0.0 | 0.0 | 0.0 | 25.0 | 0.0 | 0.0 | EXPLORATORY_CONTENT PER=1.059; del=0.0; ins=0.2966; sub=0.7627 |
| C_orig_8K | rw | 4 | 3.72 | 3.388 | 1.098 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | EXPLORATORY_CONTENT PER=0.975; del=0.0254; ins=0.3559; sub=0.5932 |
| C_orig_8K | sw | 4 | 4.68 | 4.198 | 1.115 | 0.0 | 0.0 | 0.0 | 50.0 | 0.0 | 0.0 | CALIBRATED_CONTENT PER=0.740; del=0.0096; ins=0.5; sub=0.2308 |
| C_orig_8K | xh | 4 | 8.6 | 5.735 | 1.5 | 0.0 | 100.0 | None | None | None | None | EXPLORATORY_CONTENT PER=0.823; del=0.3434; ins=0.0101; sub=0.4697 |
| C_orig_8K | yo | 4 | 4.52 | 5.075 | 0.891 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | EXPLORATORY_CONTENT PER=0.844; del=0.0; ins=0.5104; sub=0.3333 |
| C_lr_cum6K | cs | 4 | 10.48 | 6.58 | 1.593 | 0.0 | 0.0 | 50.0 | 100.0 | 50.0 | 0.0 | NOT_SCORED: existing saved readout has no reduced-LR recogniser pass |
| C_lr_cum6K | en | 4 | 8.12 | 5.278 | 1.538 | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | NOT_SCORED: existing saved readout has no reduced-LR recogniser pass |
| C_lr_cum6K | hi | 4 | 6.88 | 3.07 | 2.241 | 0.0 | 0.0 | 0.0 | 50.0 | 0.0 | 0.0 | NOT_SCORED: existing saved readout has no reduced-LR recogniser pass |
| C_lr_cum6K | rw | 4 | 4.4 | 3.388 | 1.299 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | NOT_SCORED: existing saved readout has no reduced-LR recogniser pass |
| C_lr_cum6K | sw | 4 | 5.52 | 4.198 | 1.315 | 0.0 | 0.0 | 0.0 | 25.0 | 0.0 | 0.0 | NOT_SCORED: existing saved readout has no reduced-LR recogniser pass |
| C_lr_cum6K | xh | 4 | 10.72 | 5.735 | 1.869 | 0.0 | 50.0 | 100.0 | 100.0 | 100.0 | 0.0 | NOT_SCORED: existing saved readout has no reduced-LR recogniser pass |
| C_lr_cum6K | yo | 4 | 4.48 | 5.075 | 0.883 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | NOT_SCORED: existing saved readout has no reduced-LR recogniser pass |
| C_lr_cum4K | cs | 4 | 8.84 | 6.58 | 1.343 | 0.0 | 0.0 | 0.0 | 75.0 | 50.0 | 0.0 | NOT_SCORED: existing saved readout has no reduced-LR recogniser pass |
| C_lr_cum4K | en | 4 | 9.84 | 5.278 | 1.864 | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | NOT_SCORED: existing saved readout has no reduced-LR recogniser pass |
| C_lr_cum4K | hi | 4 | 5.96 | 3.07 | 1.941 | 0.0 | 0.0 | 0.0 | 50.0 | 0.0 | 0.0 | NOT_SCORED: existing saved readout has no reduced-LR recogniser pass |
| C_lr_cum4K | rw | 4 | 3.88 | 3.388 | 1.145 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | NOT_SCORED: existing saved readout has no reduced-LR recogniser pass |
| C_lr_cum4K | sw | 4 | 5.48 | 4.198 | 1.305 | 0.0 | 0.0 | 0.0 | 25.0 | 0.0 | 0.0 | NOT_SCORED: existing saved readout has no reduced-LR recogniser pass |
| C_lr_cum4K | xh | 4 | 10.36 | 5.735 | 1.806 | 0.0 | 50.0 | 100.0 | 100.0 | 100.0 | 0.0 | NOT_SCORED: existing saved readout has no reduced-LR recogniser pass |
| C_lr_cum4K | yo | 4 | 4.4 | 5.075 | 0.867 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | NOT_SCORED: existing saved readout has no reduced-LR recogniser pass |

## Interpretation limits

- Italian is represented by a separate two-seed 4K prompt-complete probe because the original overnight evaluator had no independent prompt for its single test row; it is not mixed into the other checkpoint trajectories.
- `rw` has no train/dev acoustic rows. Its true-language prompt condition is still target-language prompt conditioning, so it is an exploratory held-out composition probe, not pure language-only zero-shot.
- Missing/repeated content is reported only through the saved recogniser alignment where available. Reduced-LR WAVs were not regenerated or re-recognised; their content status is `NOT_SCORED`.
- No calibrated target-contrast observations were present in the saved free-running records. Phonetic correctness remains `NOT_MEASURED`; no B/C acoustic superiority is promoted.
- EOS is represented by `cap_rate` plus truncation/early-end proxies. The generator did not save an independent calibrated EOS posterior trace.
