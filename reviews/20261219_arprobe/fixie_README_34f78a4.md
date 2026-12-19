---
dataset_info:
- config_name: ar
  features:
  - name: client_id
    dtype: string
  - name: path
    dtype: string
  - name: audio
    dtype:
      audio:
        sampling_rate: 48000
  - name: sentence
    dtype: string
  - name: up_votes
    dtype: int64
  - name: down_votes
    dtype: int64
  - name: age
    dtype: string
  - name: gender
    dtype: string
  - name: accent
    dtype: string
  - name: locale
    dtype: string
  - name: segment
    dtype: string
  - name: variant
    dtype: string
  - name: continuation
    dtype: string
  splits:
  - name: validation
    num_bytes: 300234489.0
    num_examples: 10470
  - name: test
    num_bytes: 311234035.0
    num_examples: 10480
  - name: train
    num_bytes: 718845895.0
    num_examples: 28369
  download_size: 1250028526
  dataset_size: 1330314419.0
- config_name: ast
  features:
  - name: client_id
    dtype: string
  - name: path
    dtype: string
  - name: audio
    dtype:
      audio:
        sampling_rate: 48000
  - name: sentence
    dtype: string
  - name: up_votes
    dtype: int64
  - name: down_votes
    dtype: int64
  - name: age
    dtype: string
  - name: gender
    dtype: string
  - name: accent
    dtype: string
  - name: locale
    dtype: string
  - name: segment
    dtype: string
  - name: variant
    dtype: string
  - name: continuation
    dtype: string
  splits:
  - name: train
    num_bytes: 10829705.0
    num_examples: 387
  - name: validation
    num_bytes: 2892341.0
    num_examples: 112
  - name: test
    num_bytes: 4465643.0
    num_examples: 162
  - name: other
    num_bytes: 23505247.0
    num_examples: 865
  - name: invalidated
    num_bytes: 482228.0
    num_examples: 16
  - name: validated
    num_bytes: 18236675.0
    num_examples: 663
  download_size: 58002985
  dataset_size: 60411839.0
- config_name: be
  features:
  - name: client_id
    dtype: string
  - name: path
    dtype: string
  - name: audio
    dtype:
      audio:
        sampling_rate: 48000
  - name: sentence
    dtype: string
  - name: up_votes
    dtype: int64
  - name: down_votes
    dtype: int64
  - name: age
    dtype: string
  - name: gender
    dtype: string
  - name: accent
    dtype: string
  - name: locale
    dtype: string
  - name: segment
    dtype: string
  - name: variant
    dtype: string
  - name: continuation
    dtype: string
  splits:
  - name: train
    num_bytes: 10733982640.578
    num_examples: 347637
  - name: validation
    num_bytes: 568083900.76
    num_examples: 15880
  - name: test
    num_bytes: 554671489.332
    num_examples: 15878
  download_size: 10989547372
  dataset_size: 11856738030.67
- config_name: bg
  features:
  - name: client_id
    dtype: string
  - name: path
    dtype: string
  - name: audio
    dtype:
      audio:
        sampling_rate: 48000
  - name: sentence
    dtype: string
  - name: up_votes
    dtype: int64
  - name: down_votes
    dtype: int64
  - name: age
    dtype: string
  - name: gender
    dtype: string
  - name: accent
    dtype: string
  - name: locale
    dtype: string
  - name: segment
    dtype: string
  - name: variant
    dtype: string
  - name: continuation
    dtype: string
  splits:
  - name: train
    num_bytes: 148338156.76
    num_examples: 4849
  - name: validation
    num_bytes: 94198533.448
    num_examples: 2766
  - name: test
    num_bytes: 111571602.198
    num_examples: 3201
  - name: other
    num_bytes: 72720896.586
    num_examples: 2087
  - name: invalidated
    num_bytes: 27583684.0
    num_examples: 746
  - name: validated
    num_bytes: 377935138.456
    num_examples: 10832
  download_size: 799144053
  dataset_size: 832348011.448
- config_name: bn
  features:
  - name: client_id
    dtype: string
  - name: path
    dtype: string
  - name: audio
    dtype:
      audio:
        sampling_rate: 48000
  - name: sentence
    dtype: string
  - name: up_votes
    dtype: int64
  - name: down_votes
    dtype: int64
  - name: age
    dtype: string
  - name: gender
    dtype: string
  - name: accent
    dtype: string
  - name: locale
    dtype: string
  - name: segment
    dtype: string
  - name: variant
    dtype: string
  - name: continuation
    dtype: string
  splits:
  - name: train
    num_bytes: 795807824.692
    num_examples: 21228
  - name: validation
    num_bytes: 363996381.568
    num_examples: 9327
  - name: test
    num_bytes: 370072482.835
    num_examples: 9327
  - name: other
    num_bytes: 26967604917.410995
    num_examples: 997561
  - name: invalidated
    num_bytes: 304500639.372
    num_examples: 7811
  - name: validated
    num_bytes: 1750921644.0849998
    num_examples: 44121
  download_size: 28621279582
  dataset_size: 30552903889.962997
- config_name: br
  features:
  - name: client_id
    dtype: string
  - name: path
    dtype: string
  - name: audio
    dtype:
      audio:
        sampling_rate: 48000
  - name: sentence
    dtype: string
  - name: up_votes
    dtype: int64
  - name: down_votes
    dtype: int64
  - name: age
    dtype: string
  - name: gender
    dtype: string
  - name: accent
    dtype: string
  - name: locale
    dtype: string
  - name: segment
    dtype: string
  - name: variant
    dtype: string
  - name: continuation
    dtype: string
  splits:
  - name: train
    num_bytes: 65441060.952
    num_examples: 2663
  - name: validation
    num_bytes: 58381364.479
    num_examples: 2253
  - name: test
    num_bytes: 57203564.256
    num_examples: 2212
  - name: other
    num_bytes: 196312974.159
    num_examples: 8037
  - name: invalidated
    num_bytes: 38704614.352
    num_examples: 1364
  - name: validated
    num_bytes: 542193361.699
    num_examples: 21007
  download_size: 871007071
  dataset_size: 958236939.897
- config_name: cs
  features:
  - name: client_id
    dtype: string
  - name: path
    dtype: string
  - name: audio
    dtype:
      audio:
        sampling_rate: 48000
  - name: sentence
    dtype: string
  - name: up_votes
    dtype: int64
  - name: down_votes
    dtype: int64
  - name: age
    dtype: string
  - name: gender
    dtype: string
  - name: accent
    dtype: string
  - name: locale
    dtype: string
  - name: segment
    dtype: string
  - name: variant
    dtype: string
  - name: continuation
    dtype: string
  splits:
  - name: train
    num_bytes: 715383853.824
    num_examples: 20144
  - name: validation
    num_bytes: 313988229.844
    num_examples: 9009
  - name: test
    num_bytes: 343116085.98
    num_examples: 9067
  - name: other
    num_bytes: 4245083794.24
    num_examples: 148316
  - name: invalidated
    num_bytes: 81780482.483
    num_examples: 2213
  - name: validated
    num_bytes: 1867262013.204
    num_examples: 61391
  download_size: 7228185761
  dataset_size: 7566614459.575001
- config_name: cy
  features:
  - name: client_id
    dtype: string
  - name: path
    dtype: string
  - name: audio
    dtype:
      audio:
        sampling_rate: 48000
  - name: sentence
    dtype: string
  - name: up_votes
    dtype: int64
  - name: down_votes
    dtype: int64
  - name: age
    dtype: string
  - name: gender
    dtype: string
  - name: accent
    dtype: string
  - name: locale
    dtype: string
  - name: segment
    dtype: string
  - name: variant
    dtype: string
  - name: continuation
    dtype: string
  splits:
  - name: train
    num_bytes: 334497968.0
    num_examples: 7960
  - name: validation
    num_bytes: 202144347.435
    num_examples: 5371
  - name: test
    num_bytes: 219542714.248
    num_examples: 5379
  - name: other
    num_bytes: 853036757.62
    num_examples: 20145
  - name: invalidated
    num_bytes: 168127588.328
    num_examples: 4449
  - name: validated
    num_bytes: 3386459797.8919997
    num_examples: 90369
  download_size: 4946011941
  dataset_size: 5163809173.523001
- config_name: da
  features:
  - name: client_id
    dtype: string
  - name: path
    dtype: string
  - name: audio
    dtype:
      audio:
        sampling_rate: 48000
  - name: sentence
    dtype: string
  - name: up_votes
    dtype: int64
  - name: down_votes
    dtype: int64
  - name: age
    dtype: string
  - name: gender
    dtype: string
  - name: accent
    dtype: string
  - name: locale
    dtype: string
  - name: segment
    dtype: string
  - name: variant
    dtype: string
  - name: continuation
    dtype: string
  splits:
  - name: train
    num_bytes: 82011190.3
    num_examples: 3484
  - name: validation
    num_bytes: 68072840.16
    num_examples: 2105
  - name: test
    num_bytes: 71855204.48
    num_examples: 2530
  - name: other
    num_bytes: 9809263.0
    num_examples: 396
  - name: invalidated
    num_bytes: 11802077.0
    num_examples: 404
  - name: validated
    num_bytes: 167119907.175
    num_examples: 10225
  download_size: 489135817
  dataset_size: 410670482.115
- config_name: de
  features:
  - name: client_id
    dtype: string
  - name: path
    dtype: string
  - name: audio
    dtype:
      audio:
        sampling_rate: 48000
  - name: sentence
    dtype: string
  - name: up_votes
    dtype: int64
  - name: down_votes
    dtype: int64
  - name: age
    dtype: string
  - name: gender
    dtype: string
  - name: accent
    dtype: string
  - name: locale
    dtype: string
  - name: segment
    dtype: string
  - name: variant
    dtype: string
  - name: continuation
    dtype: string
  splits:
  - name: train
    num_bytes: 23759438592.6
    num_examples: 589100
  - name: test
    num_bytes: 715601886.0
    num_examples: 16183
  - name: validation
    num_bytes: 710830645.0
    num_examples: 16183
  download_size: 24582787064
  dataset_size: 25185871123.6
- config_name: el
  features:
  - name: client_id
    dtype: string
  - name: path
    dtype: string
  - name: audio
    dtype:
      audio:
        sampling_rate: 48000
  - name: sentence
    dtype: string
  - name: up_votes
    dtype: int64
  - name: down_votes
    dtype: int64
  - name: age
    dtype: string
  - name: gender
    dtype: string
  - name: accent
    dtype: string
  - name: locale
    dtype: string
  - name: segment
    dtype: string
  - name: variant
    dtype: string
  - name: continuation
    dtype: string
  splits:
  - name: train
    num_bytes: 54020374.6
    num_examples: 1920
  - name: validation
    num_bytes: 45994345.6
    num_examples: 1700
  - name: test
    num_bytes: 53316364.508
    num_examples: 1701
  - name: other
    num_bytes: 286461727.86
    num_examples: 10330
  - name: invalidated
    num_bytes: 24280825.0
    num_examples: 837
  - name: validated
    num_bytes: 506396669.318
    num_examples: 16199
  download_size: 931351333
  dataset_size: 970470306.886
- config_name: en
  features:
  - name: client_id
    dtype: string
  - name: path
    dtype: string
  - name: audio
    dtype:
      audio:
        sampling_rate: 48000
  - name: sentence
    dtype: string
  - name: up_votes
    dtype: int64
  - name: down_votes
    dtype: int64
  - name: age
    dtype: string
  - name: gender
    dtype: string
  - name: accent
    dtype: string
  - name: locale
    dtype: string
  - name: segment
    dtype: string
  - name: variant
    dtype: string
  - name: continuation
    dtype: string
  splits:
  - name: test
    num_bytes: 9329520290.338
    num_examples: 16393
  - name: validation
    num_bytes: 9434608798.338
    num_examples: 16393
  - name: train
    num_bytes: 44987747251.6
    num_examples: 1101170
  - name: validated
    num_bytes: 68921650062.024
    num_examples: 1799288
  download_size: 128219063641
  dataset_size: 132673526402.3
- config_name: es
  features:
  - name: client_id
    dtype: string
  - name: path
    dtype: string
  - name: audio
    dtype:
      audio:
        sampling_rate: 48000
  - name: sentence
    dtype: string
  - name: up_votes
    dtype: int64
  - name: down_votes
    dtype: int64
  - name: age
    dtype: string
  - name: gender
    dtype: string
  - name: accent
    dtype: string
  - name: locale
    dtype: string
  - name: segment
    dtype: string
  - name: variant
    dtype: string
  - name: continuation
    dtype: string
  splits:
  - name: train
    num_bytes: 13216214878.31
    num_examples: 336846
  - name: test
    num_bytes: 748084507.0
    num_examples: 15857
  - name: validation
    num_bytes: 770184703.0
    num_examples: 15857
  download_size: 14415677901
  dataset_size: 14734484088.309998
- config_name: et
  features:
  - name: client_id
    dtype: string
  - name: path
    dtype: string
  - name: audio
    dtype:
      audio:
        sampling_rate: 48000
  - name: sentence
    dtype: string
  - name: up_votes
    dtype: int64
  - name: down_votes
    dtype: int64
  - name: age
    dtype: string
  - name: gender
    dtype: string
  - name: accent
    dtype: string
  - name: locale
    dtype: string
  - name: segment
    dtype: string
  - name: variant
    dtype: string
  - name: continuation
    dtype: string
  splits:
  - name: train
    num_bytes: 155780274.846
    num_examples: 3157
  - name: validation
    num_bytes: 124261027.42200002
    num_examples: 2653
  - name: test
    num_bytes: 142296894.679
    num_examples: 2653
  - name: other
    num_bytes: 2511793.0
    num_examples: 60
  - name: invalidated
    num_bytes: 442940142.204
    num_examples: 7449
  - name: validated
    num_bytes: 1309302759.063
    num_examples: 24381
  download_size: 1894945286
  dataset_size: 2177092891.2139997
- config_name: fa
  features:
  - name: client_id
    dtype: string
  - name: path
    dtype: string
  - name: audio
    dtype:
      audio:
        sampling_rate: 48000
  - name: sentence
    dtype: string
  - name: up_votes
    dtype: int64
  - name: down_votes
    dtype: int64
  - name: age
    dtype: string
  - name: gender
    dtype: string
  - name: accent
    dtype: string
  - name: locale
    dtype: string
  - name: segment
    dtype: string
  - name: variant
    dtype: string
  - name: continuation
    dtype: string
  splits:
  - name: train
    num_bytes: 796909284.504
    num_examples: 28893
  - name: validation
    num_bytes: 366343505.737
    num_examples: 10559
  - name: test
    num_bytes: 403851344.903
    num_examples: 10559
  - name: other
    num_bytes: 1242584327.472
    num_examples: 32421
  - name: invalidated
    num_bytes: 663271290.15
    num_examples: 14558
  - name: validated
    num_bytes: 9949122461.2
    num_examples: 328720
  download_size: 12556870202
  dataset_size: 13422082213.966
- config_name: fi
  features:
  - name: client_id
    dtype: string
  - name: path
    dtype: string
  - name: audio
    dtype:
      audio:
        sampling_rate: 48000
  - name: sentence
    dtype: string
  - name: up_votes
    dtype: int64
  - name: down_votes
    dtype: int64
  - name: age
    dtype: string
  - name: gender
    dtype: string
  - name: accent
    dtype: string
  - name: locale
    dtype: string
  - name: segment
    dtype: string
  - name: variant
    dtype: string
  - name: continuation
    dtype: string
  splits:
  - name: train
    num_bytes: 59037222.672
    num_examples: 2076
  - name: validation
    num_bytes: 49998252.45
    num_examples: 1770
  - name: test
    num_bytes: 57656484.763
    num_examples: 1763
  - name: other
    num_bytes: 171069411.222
    num_examples: 6202
  - name: invalidated
    num_bytes: 9828536.0
    num_examples: 293
  - name: validated
    num_bytes: 345303318.762
    num_examples: 10447
  download_size: 639777329
  dataset_size: 692893225.869
- config_name: fr
  features:
  - name: client_id
    dtype: string
  - name: path
    dtype: string
  - name: audio
    dtype:
      audio:
        sampling_rate: 48000
  - name: sentence
    dtype: string
  - name: up_votes
    dtype: int64
  - name: down_votes
    dtype: int64
  - name: age
    dtype: string
  - name: gender
    dtype: string
  - name: accent
    dtype: string
  - name: locale
    dtype: string
  - name: segment
    dtype: string
  - name: variant
    dtype: string
  - name: continuation
    dtype: string
  splits:
  - name: train
    num_bytes: 20630346378.228
    num_examples: 558054
  - name: test
    num_bytes: 684908439.0
    num_examples: 16159
  - name: validation
    num_bytes: 703910244.0
    num_examples: 16159
  download_size: 21981003249
  dataset_size: 22019165061.228
- config_name: frold
  features:
  - name: client_id
    dtype: string
  - name: path
    dtype: string
  - name: audio
    dtype:
      audio:
        sampling_rate: 48000
  - name: sentence
    dtype: string
  - name: up_votes
    dtype: int64
  - name: down_votes
    dtype: int64
  - name: age
    dtype: string
  - name: gender
    dtype: string
  - name: accent
    dtype: string
  - name: locale
    dtype: string
  - name: segment
    dtype: string
  - name: variant
    dtype: string
  - name: continuation
    dtype: string
  splits:
  - name: train
    num_bytes: 20616364930.228
    num_examples: 558054
  - name: test
    num_bytes: 674959025.258
    num_examples: 16159
  - name: validation
    num_bytes: 703829746.38
    num_examples: 16159
  download_size: 21972606682
  dataset_size: 21995153701.866
- config_name: gl
  features:
  - name: client_id
    dtype: string
  - name: path
    dtype: string
  - name: audio
    dtype:
      audio:
        sampling_rate: 48000
  - name: sentence
    dtype: string
  - name: up_votes
    dtype: int64
  - name: down_votes
    dtype: int64
  - name: age
    dtype: string
  - name: gender
    dtype: string
  - name: accent
    dtype: string
  - name: locale
    dtype: string
  - name: segment
    dtype: string
  - name: variant
    dtype: string
  - name: continuation
    dtype: string
  splits:
  - name: train
    num_bytes: 765856451.168
    num_examples: 25159
  - name: validation
    num_bytes: 304535689.856
    num_examples: 9982
  - name: test
    num_bytes: 324580802.22
    num_examples: 9990
  - name: other
    num_bytes: 1258726401.146
    num_examples: 41313
  - name: invalidated
    num_bytes: 149035909.144
    num_examples: 4688
  - name: validated
    num_bytes: 1488072059.26
    num_examples: 45780
  download_size: 4105373800
  dataset_size: 4290807312.7939997
- config_name: ha
  features:
  - name: client_id
    dtype: string
  - name: path
    dtype: string
  - name: audio
    dtype:
      audio:
        sampling_rate: 48000
  - name: sentence
    dtype: string
  - name: up_votes
    dtype: int64
  - name: down_votes
    dtype: int64
  - name: age
    dtype: string
  - name: gender
    dtype: string
  - name: accent
    dtype: string
  - name: locale
    dtype: string
  - name: segment
    dtype: string
  - name: variant
    dtype: string
  - name: continuation
    dtype: string
  splits:
  - name: train
    num_bytes: 52293332.0
    num_examples: 1925
  - name: validation
    num_bytes: 15326816.0
    num_examples: 582
  - name: test
    num_bytes: 19095449.0
    num_examples: 661
  download_size: 83233267
  dataset_size: 86715597.0
- config_name: hi
  features:
  - name: client_id
    dtype: string
  - name: path
    dtype: string
  - name: audio
    dtype:
      audio:
        sampling_rate: 48000
  - name: sentence
    dtype: string
  - name: up_votes
    dtype: int64
  - name: down_votes
    dtype: int64
  - name: age
    dtype: string
  - name: gender
    dtype: string
  - name: accent
    dtype: string
  - name: locale
    dtype: string
  - name: segment
    dtype: string
  - name: variant
    dtype: string
  - name: continuation
    dtype: string
  splits:
  - name: train
    num_bytes: 275394930.996
    num_examples: 4690
  - name: validation
    num_bytes: 145392985.176
    num_examples: 2430
  - name: test
    num_bytes: 220164125.264
    num_examples: 3154
  - name: other
    num_bytes: 253400896.056
    num_examples: 4040
  - name: invalidated
    num_bytes: 53706876.0
    num_examples: 775
  - name: validated
    num_bytes: 721036368.28
    num_examples: 10300
  download_size: 1481543483
  dataset_size: 1669096181.7719998
- config_name: hu
  features:
  - name: client_id
    dtype: string
  - name: path
    dtype: string
  - name: audio
    dtype:
      audio:
        sampling_rate: 48000
  - name: sentence
    dtype: string
  - name: up_votes
    dtype: int64
  - name: down_votes
    dtype: int64
  - name: age
    dtype: string
  - name: gender
    dtype: string
  - name: accent
    dtype: string
  - name: locale
    dtype: string
  - name: segment
    dtype: string
  - name: variant
    dtype: string
  - name: continuation
    dtype: string
  splits:
  - name: train
    num_bytes: 1290925823.46
    num_examples: 37140
  - name: validation
    num_bytes: 386527859.2
    num_examples: 11350
  - name: test
    num_bytes: 408581762.4
    num_examples: 11435
  - name: other
    num_bytes: 1601200599.1889997
    num_examples: 49019
  - name: invalidated
    num_bytes: 106830322.07899998
    num_examples: 3091
  - name: validated
    num_bytes: 2029885437.988
    num_examples: 60358
  download_size: 5649520486
  dataset_size: 5823951804.316
- config_name: it
  features:
  - name: client_id
    dtype: string
  - name: path
    dtype: string
  - name: audio
    dtype:
      audio:
        sampling_rate: 48000
  - name: sentence
    dtype: string
  - name: up_votes
    dtype: int64
  - name: down_votes
    dtype: int64
  - name: age
    dtype: string
  - name: gender
    dtype: string
  - name: accent
    dtype: string
  - name: locale
    dtype: string
  - name: segment
    dtype: string
  - name: variant
    dtype: string
  - name: continuation
    dtype: string
  splits:
  - name: train
    num_bytes: 6137402083.638
    num_examples: 169771
  - name: validation
    num_bytes: 701042124.0
    num_examples: 15149
  - name: test
    num_bytes: 741163579.0
    num_examples: 15155
  download_size: 7600033249
  dataset_size: 7579607786.638
- config_name: ja
  features:
  - name: client_id
    dtype: string
  - name: path
    dtype: string
  - name: audio
    dtype:
      audio:
        sampling_rate: 48000
  - name: sentence
    dtype: string
  - name: up_votes
    dtype: int64
  - name: down_votes
    dtype: int64
  - name: age
    dtype: string
  - name: gender
    dtype: string
  - name: accent
    dtype: string
  - name: locale
    dtype: string
  - name: segment
    dtype: string
  - name: variant
    dtype: string
  - name: continuation
    dtype: string
  splits:
  - name: validation
    num_bytes: 186515137.0
    num_examples: 6261
  - name: test
    num_bytes: 199063298.0
    num_examples: 6261
  - name: train
    num_bytes: 307772889.0
    num_examples: 10039
  download_size: 684220424
  dataset_size: 693351324.0
- config_name: ka
  features:
  - name: client_id
    dtype: string
  - name: path
    dtype: string
  - name: audio
    dtype:
      audio:
        sampling_rate: 48000
  - name: sentence
    dtype: string
  - name: up_votes
    dtype: int64
  - name: down_votes
    dtype: int64
  - name: age
    dtype: string
  - name: gender
    dtype: string
  - name: accent
    dtype: string
  - name: locale
    dtype: string
  - name: segment
    dtype: string
  - name: variant
    dtype: string
  - name: continuation
    dtype: string
  splits:
  - name: train
    num_bytes: 1734206832.784
    num_examples: 52321
  - name: validation
    num_bytes: 460968626.98
    num_examples: 12545
  - name: test
    num_bytes: 484176773.044
    num_examples: 12618
  - name: other
    num_bytes: 1647678864.023
    num_examples: 48563
  - name: invalidated
    num_bytes: 154652385.072
    num_examples: 4252
  - name: validated
    num_bytes: 3039590286.645
    num_examples: 97230
  download_size: 7191808920
  dataset_size: 7521273768.547998
- config_name: ko
  features:
  - name: client_id
    dtype: string
  - name: path
    dtype: string
  - name: audio
    dtype:
      audio:
        sampling_rate: 48000
  - name: sentence
    dtype: string
  - name: up_votes
    dtype: int64
  - name: down_votes
    dtype: int64
  - name: age
    dtype: string
  - name: gender
    dtype: string
  - name: accent
    dtype: string
  - name: locale
    dtype: string
  - name: segment
    dtype: string
  - name: variant
    dtype: string
  - name: continuation
    dtype: string
  splits:
  - name: train
    num_bytes: 14414452.0
    num_examples: 376
  - name: validation
    num_bytes: 10399952.0
    num_examples: 330
  - name: test
    num_bytes: 10995530.0
    num_examples: 339
  - name: other
    num_bytes: 81478785.762
    num_examples: 2057
  - name: invalidated
    num_bytes: 12109483.0
    num_examples: 270
  - name: validated
    num_bytes: 35445686.402
    num_examples: 1046
  download_size: 154764122
  dataset_size: 164843889.164
- config_name: lt
  features:
  - name: client_id
    dtype: string
  - name: path
    dtype: string
  - name: audio
    dtype:
      audio:
        sampling_rate: 48000
  - name: sentence
    dtype: string
  - name: up_votes
    dtype: int64
  - name: down_votes
    dtype: int64
  - name: age
    dtype: string
  - name: gender
    dtype: string
  - name: accent
    dtype: string
  - name: locale
    dtype: string
  - name: segment
    dtype: string
  - name: variant
    dtype: string
  - name: continuation
    dtype: string
  splits:
  - name: train
    num_bytes: 209835116.997
    num_examples: 7253
  - name: validation
    num_bytes: 151062682.688
    num_examples: 4436
  - name: test
    num_bytes: 162556442.629
    num_examples: 4753
  - name: other
    num_bytes: 6904494.0
    num_examples: 228
  - name: invalidated
    num_bytes: 30174752.0
    num_examples: 817
  - name: validated
    num_bytes: 569626378.111
    num_examples: 16643
  download_size: 1095722603
  dataset_size: 1130159866.425
- config_name: lv
  features:
  - name: client_id
    dtype: string
  - name: path
    dtype: string
  - name: audio
    dtype:
      audio:
        sampling_rate: 48000
  - name: sentence
    dtype: string
  - name: up_votes
    dtype: int64
  - name: down_votes
    dtype: int64
  - name: age
    dtype: string
  - name: gender
    dtype: string
  - name: accent
    dtype: string
  - name: locale
    dtype: string
  - name: segment
    dtype: string
  - name: variant
    dtype: string
  - name: continuation
    dtype: string
  splits:
  - name: train
    num_bytes: 389918186.736
    num_examples: 11364
  - name: validation
    num_bytes: 214444094.4
    num_examples: 6752
  - name: test
    num_bytes: 247016773.056
    num_examples: 6752
  - name: other
    num_bytes: 774575206.568
    num_examples: 32248
  - name: invalidated
    num_bytes: 246579090.149
    num_examples: 9533
  - name: validated
    num_bytes: 5125871207.440001
    num_examples: 171652
  download_size: 6544433914
  dataset_size: 6998404558.348999
- config_name: mk
  features:
  - name: client_id
    dtype: string
  - name: path
    dtype: string
  - name: audio
    dtype:
      audio:
        sampling_rate: 48000
  - name: sentence
    dtype: string
  - name: up_votes
    dtype: int64
  - name: down_votes
    dtype: int64
  - name: age
    dtype: string
  - name: gender
    dtype: string
  - name: accent
    dtype: string
  - name: locale
    dtype: string
  - name: segment
    dtype: string
  - name: variant
    dtype: string
  - name: continuation
    dtype: string
  splits:
  - name: train
    num_bytes: 47301367.808
    num_examples: 1686
  - name: validation
    num_bytes: 34148332.96
    num_examples: 1289
  - name: test
    num_bytes: 33004372.576
    num_examples: 1097
  - name: other
    num_bytes: 360214120.86600006
    num_examples: 12289
  - name: invalidated
    num_bytes: 7369474.0
    num_examples: 243
  - name: validated
    num_bytes: 197695517.31999996
    num_examples: 6512
  download_size: 565282221
  dataset_size: 679733185.53
- config_name: ml
  features:
  - name: client_id
    dtype: string
  - name: path
    dtype: string
  - name: audio
    dtype:
      audio:
        sampling_rate: 48000
  - name: sentence
    dtype: string
  - name: up_votes
    dtype: int64
  - name: down_votes
    dtype: int64
  - name: age
    dtype: string
  - name: gender
    dtype: string
  - name: accent
    dtype: string
  - name: locale
    dtype: string
  - name: segment
    dtype: string
  - name: variant
    dtype: string
  - name: continuation
    dtype: string
  splits:
  - name: train
    num_bytes: 31264003.679
    num_examples: 1259
  - name: validation
    num_bytes: 18739113.0
    num_examples: 764
  - name: test
    num_bytes: 18614275.0
    num_examples: 710
  - name: other
    num_bytes: 141699368.196
    num_examples: 5621
  - name: invalidated
    num_bytes: 3191472.0
    num_examples: 106
  - name: validated
    num_bytes: 76056084.6
    num_examples: 2984
  download_size: 277861858
  dataset_size: 289564316.475
- config_name: mn
  features:
  - name: client_id
    dtype: string
  - name: path
    dtype: string
  - name: audio
    dtype:
      audio:
        sampling_rate: 48000
  - name: sentence
    dtype: string
  - name: up_votes
    dtype: int64
  - name: down_votes
    dtype: int64
  - name: age
    dtype: string
  - name: gender
    dtype: string
  - name: accent
    dtype: string
  - name: locale
    dtype: string
  - name: segment
    dtype: string
  - name: variant
    dtype: string
  - name: continuation
    dtype: string
  splits:
  - name: train
    num_bytes: 91286618.6
    num_examples: 2175
  - name: validation
    num_bytes: 83918248.11
    num_examples: 1870
  - name: test
    num_bytes: 87301693.544
    num_examples: 1896
  - name: other
    num_bytes: 261783831.25699997
    num_examples: 5773
  - name: invalidated
    num_bytes: 37994415.0
    num_examples: 809
  - name: validated
    num_bytes: 401045422.717
    num_examples: 8757
  download_size: 877760445
  dataset_size: 963330229.2279999
- config_name: mr
  features:
  - name: client_id
    dtype: string
  - name: path
    dtype: string
  - name: audio
    dtype:
      audio:
        sampling_rate: 48000
  - name: sentence
    dtype: string
  - name: up_votes
    dtype: int64
  - name: down_votes
    dtype: int64
  - name: age
    dtype: string
  - name: gender
    dtype: string
  - name: accent
    dtype: string
  - name: locale
    dtype: string
  - name: segment
    dtype: string
  - name: variant
    dtype: string
  - name: continuation
    dtype: string
  splits:
  - name: train
    num_bytes: 82324371.32
    num_examples: 2215
  - name: validation
    num_bytes: 72622291.4
    num_examples: 1780
  - name: test
    num_bytes: 69184965.291
    num_examples: 1751
  - name: other
    num_bytes: 105920245.12000002
    num_examples: 2805
  - name: invalidated
    num_bytes: 89957578.6
    num_examples: 2265
  - name: validated
    num_bytes: 430654155.517
    num_examples: 10901
  download_size: 807328544
  dataset_size: 850663607.2479999
- config_name: nl
  features:
  - name: client_id
    dtype: string
  - name: path
    dtype: string
  - name: audio
    dtype:
      audio:
        sampling_rate: 48000
  - name: sentence
    dtype: string
  - name: up_votes
    dtype: int64
  - name: down_votes
    dtype: int64
  - name: age
    dtype: string
  - name: gender
    dtype: string
  - name: accent
    dtype: string
  - name: locale
    dtype: string
  - name: segment
    dtype: string
  - name: variant
    dtype: string
  - name: continuation
    dtype: string
  splits:
  - name: train
    num_bytes: 1296442281.912
    num_examples: 34898
  - name: validation
    num_bytes: 368174915.228
    num_examples: 11252
  - name: test
    num_bytes: 408713015.03199995
    num_examples: 11266
  - name: other
    num_bytes: 83953868.822
    num_examples: 2771
  - name: invalidated
    num_bytes: 191476101.2
    num_examples: 5580
  - name: validated
    num_bytes: 2890451379.794
    num_examples: 90449
  download_size: 4761956599
  dataset_size: 5239211561.988001
- config_name: oc
  features:
  - name: client_id
    dtype: string
  - name: path
    dtype: string
  - name: audio
    dtype:
      audio:
        sampling_rate: 48000
  - name: sentence
    dtype: string
  - name: up_votes
    dtype: int64
  - name: down_votes
    dtype: int64
  - name: age
    dtype: string
  - name: gender
    dtype: string
  - name: accent
    dtype: string
  - name: locale
    dtype: string
  - name: segment
    dtype: string
  - name: variant
    dtype: string
  - name: continuation
    dtype: string
  splits:
  - name: train
    num_bytes: 8370168.0
    num_examples: 271
  - name: validation
    num_bytes: 7369724.0
    num_examples: 260
  - name: test
    num_bytes: 7981225.0
    num_examples: 254
  - name: other
    num_bytes: 233530880.4
    num_examples: 7632
  - name: invalidated
    num_bytes: 5792724.0
    num_examples: 182
  - name: validated
    num_bytes: 49584538.944
    num_examples: 1668
  download_size: 292926902
  dataset_size: 312629260.344
- config_name: pl
  features:
  - name: client_id
    dtype: string
  - name: path
    dtype: string
  - name: audio
    dtype:
      audio:
        sampling_rate: 48000
  - name: sentence
    dtype: string
  - name: up_votes
    dtype: int64
  - name: down_votes
    dtype: int64
  - name: age
    dtype: string
  - name: gender
    dtype: string
  - name: accent
    dtype: string
  - name: locale
    dtype: string
  - name: segment
    dtype: string
  - name: variant
    dtype: string
  - name: continuation
    dtype: string
  splits:
  - name: train
    num_bytes: 681180803.048
    num_examples: 20729
  - name: validation
    num_bytes: 325217628.02
    num_examples: 9230
  - name: test
    num_bytes: 368033596.56
    num_examples: 9230
  - name: other
    num_bytes: 22160515.0
    num_examples: 662
  - name: invalidated
    num_bytes: 279557995.4
    num_examples: 6605
  - name: validated
    num_bytes: 4518718954.4609995
    num_examples: 132661
  download_size: 6000668493
  dataset_size: 6194869492.488999
- config_name: pt
  features:
  - name: client_id
    dtype: string
  - name: path
    dtype: string
  - name: audio
    dtype:
      audio:
        sampling_rate: 48000
  - name: sentence
    dtype: string
  - name: up_votes
    dtype: int64
  - name: down_votes
    dtype: int64
  - name: age
    dtype: string
  - name: gender
    dtype: string
  - name: accent
    dtype: string
  - name: locale
    dtype: string
  - name: segment
    dtype: string
  - name: variant
    dtype: string
  - name: continuation
    dtype: string
  splits:
  - name: validation
    num_bytes: 290319070.0
    num_examples: 9464
  - name: test
    num_bytes: 304560776.0
    num_examples: 9467
  - name: train
    num_bytes: 624494986.0
    num_examples: 21968
  download_size: 1188978689
  dataset_size: 1219374832.0
- config_name: ro
  features:
  - name: client_id
    dtype: string
  - name: path
    dtype: string
  - name: audio
    dtype:
      audio:
        sampling_rate: 48000
  - name: sentence
    dtype: string
  - name: up_votes
    dtype: int64
  - name: down_votes
    dtype: int64
  - name: age
    dtype: string
  - name: gender
    dtype: string
  - name: accent
    dtype: string
  - name: locale
    dtype: string
  - name: segment
    dtype: string
  - name: variant
    dtype: string
  - name: continuation
    dtype: string
  splits:
  - name: train
    num_bytes: 133078550.984
    num_examples: 5141
  - name: validation
    num_bytes: 105068346.48
    num_examples: 3881
  - name: test
    num_bytes: 123465190.968
    num_examples: 3896
  - name: other
    num_bytes: 543898614.704
    num_examples: 23087
  - name: invalidated
    num_bytes: 23898694.0
    num_examples: 977
  - name: validated
    num_bytes: 560844530.353
    num_examples: 17737
  download_size: 1437521485
  dataset_size: 1490253927.4889998
- config_name: ru
  features:
  - name: client_id
    dtype: string
  - name: path
    dtype: string
  - name: audio
    dtype:
      audio:
        sampling_rate: 48000
  - name: sentence
    dtype: string
  - name: up_votes
    dtype: int64
  - name: down_votes
    dtype: int64
  - name: age
    dtype: string
  - name: gender
    dtype: string
  - name: accent
    dtype: string
  - name: locale
    dtype: string
  - name: segment
    dtype: string
  - name: variant
    dtype: string
  - name: continuation
    dtype: string
  splits:
  - name: validation
    num_bytes: 393037777.0
    num_examples: 10203
  - name: test
    num_bytes: 397099376.0
    num_examples: 10203
  - name: train
    num_bytes: 977625337.0
    num_examples: 26377
  download_size: 1734268016
  dataset_size: 1767762490.0
- config_name: sk
  features:
  - name: client_id
    dtype: string
  - name: path
    dtype: string
  - name: audio
    dtype:
      audio:
        sampling_rate: 48000
  - name: sentence
    dtype: string
  - name: up_votes
    dtype: int64
  - name: down_votes
    dtype: int64
  - name: age
    dtype: string
  - name: gender
    dtype: string
  - name: accent
    dtype: string
  - name: locale
    dtype: string
  - name: segment
    dtype: string
  - name: variant
    dtype: string
  - name: continuation
    dtype: string
  splits:
  - name: train
    num_bytes: 74831491.866
    num_examples: 3258
  - name: validation
    num_bytes: 67653499.816
    num_examples: 2588
  - name: test
    num_bytes: 70771288.681
    num_examples: 2647
  - name: other
    num_bytes: 92158853.128
    num_examples: 3392
  - name: invalidated
    num_bytes: 25400576.0
    num_examples: 833
  - name: validated
    num_bytes: 524330322.198
    num_examples: 19513
  download_size: 767611996
  dataset_size: 855146031.689
- config_name: sl
  features:
  - name: client_id
    dtype: string
  - name: path
    dtype: string
  - name: audio
    dtype:
      audio:
        sampling_rate: 48000
  - name: sentence
    dtype: string
  - name: up_votes
    dtype: int64
  - name: down_votes
    dtype: int64
  - name: age
    dtype: string
  - name: gender
    dtype: string
  - name: accent
    dtype: string
  - name: locale
    dtype: string
  - name: segment
    dtype: string
  - name: variant
    dtype: string
  - name: continuation
    dtype: string
  splits:
  - name: train
    num_bytes: 30021851.608
    num_examples: 1388
  - name: validation
    num_bytes: 33182159.072
    num_examples: 1232
  - name: test
    num_bytes: 36852679.33
    num_examples: 1242
  - name: other
    num_bytes: 71031102.54
    num_examples: 3145
  - name: invalidated
    num_bytes: 8357183.0
    num_examples: 281
  - name: validated
    num_bytes: 318885513.516
    num_examples: 10819
  download_size: 481787837
  dataset_size: 498330489.066
- config_name: sr
  features:
  - name: client_id
    dtype: string
  - name: path
    dtype: string
  - name: audio
    dtype:
      audio:
        sampling_rate: 48000
  - name: sentence
    dtype: string
  - name: up_votes
    dtype: int64
  - name: down_votes
    dtype: int64
  - name: age
    dtype: string
  - name: gender
    dtype: string
  - name: accent
    dtype: string
  - name: locale
    dtype: string
  - name: segment
    dtype: string
  - name: variant
    dtype: string
  - name: continuation
    dtype: string
  splits:
  - name: train
    num_bytes: 33763655.765
    num_examples: 1879
  - name: validation
    num_bytes: 25179221.496
    num_examples: 1583
  - name: test
    num_bytes: 31283094.164
    num_examples: 1539
  - name: other
    num_bytes: 34633621.309
    num_examples: 1781
  - name: invalidated
    num_bytes: 5912716.0
    num_examples: 290
  - name: validated
    num_bytes: 121128666.78
    num_examples: 5970
  download_size: 219387774
  dataset_size: 251900975.514
- config_name: sv-SE
  features:
  - name: client_id
    dtype: string
  - name: path
    dtype: string
  - name: audio
    dtype:
      audio:
        sampling_rate: 48000
  - name: sentence
    dtype: string
  - name: up_votes
    dtype: int64
  - name: down_votes
    dtype: int64
  - name: age
    dtype: string
  - name: gender
    dtype: string
  - name: accent
    dtype: string
  - name: locale
    dtype: string
  - name: segment
    dtype: string
  - name: variant
    dtype: string
  - name: continuation
    dtype: string
  splits:
  - name: train
    num_bytes: 201604157.344
    num_examples: 7744
  - name: validation
    num_bytes: 145407584.16
    num_examples: 5210
  - name: test
    num_bytes: 168456898.744
    num_examples: 5259
  - name: other
    num_bytes: 182626841.121
    num_examples: 6759
  - name: invalidated
    num_bytes: 43666692.56
    num_examples: 1428
  - name: validated
    num_bytes: 1302439008.81
    num_examples: 40770
  download_size: 1772780355
  dataset_size: 2044201182.7389998
- config_name: sw
  features:
  - name: client_id
    dtype: string
  - name: path
    dtype: string
  - name: audio
    dtype:
      audio:
        sampling_rate: 48000
  - name: sentence
    dtype: string
  - name: up_votes
    dtype: int64
  - name: down_votes
    dtype: int64
  - name: age
    dtype: string
  - name: gender
    dtype: string
  - name: accent
    dtype: string
  - name: locale
    dtype: string
  - name: segment
    dtype: string
  - name: variant
    dtype: string
  - name: continuation
    dtype: string
  splits:
  - name: train
    num_bytes: 1625554237.232
    num_examples: 46494
  - name: validation
    num_bytes: 393719831.126
    num_examples: 12251
  - name: test
    num_bytes: 447161293.396
    num_examples: 12253
  - name: other
    num_bytes: 11713924829.874
    num_examples: 377365
  - name: invalidated
    num_bytes: 2500259913.3079996
    num_examples: 80612
  - name: validated
    num_bytes: 9054232290.616999
    num_examples: 267001
  download_size: 25679221842
  dataset_size: 25734852395.552998
- config_name: ta
  features:
  - name: client_id
    dtype: string
  - name: path
    dtype: string
  - name: audio
    dtype:
      audio:
        sampling_rate: 48000
  - name: sentence
    dtype: string
  - name: up_votes
    dtype: int64
  - name: down_votes
    dtype: int64
  - name: age
    dtype: string
  - name: gender
    dtype: string
  - name: accent
    dtype: string
  - name: locale
    dtype: string
  - name: segment
    dtype: string
  - name: variant
    dtype: string
  - name: continuation
    dtype: string
  splits:
  - name: train
    num_bytes: 1787645589.3039997
    num_examples: 45587
  - name: validation
    num_bytes: 411960865.99
    num_examples: 12095
  - name: test
    num_bytes: 478673592.114
    num_examples: 12074
  - name: other
    num_bytes: 3643795189.905
    num_examples: 93989
  - name: invalidated
    num_bytes: 230273211.249
    num_examples: 5693
  - name: validated
    num_bytes: 5422820571.824
    num_examples: 135391
  download_size: 11548448217
  dataset_size: 11975169020.386002
- config_name: te
  features:
  - name: client_id
    dtype: string
  - name: path
    dtype: string
  - name: audio
    dtype:
      audio:
        sampling_rate: 48000
  - name: sentence
    dtype: string
  - name: up_votes
    dtype: int64
  - name: down_votes
    dtype: int64
  - name: age
    dtype: string
  - name: gender
    dtype: string
  - name: accent
    dtype: string
  - name: locale
    dtype: string
  - name: segment
    dtype: string
  - name: variant
    dtype: string
  - name: continuation
    dtype: string
  splits:
  - name: train
    num_bytes: 1696115.0
    num_examples: 62
  - name: validation
    num_bytes: 1381471.0
    num_examples: 48
  - name: test
    num_bytes: 1293519.0
    num_examples: 49
  - name: other
    num_bytes: 43324939.612
    num_examples: 1732
  - name: invalidated
    num_bytes: 441556.0
    num_examples: 18
  - name: validated
    num_bytes: 6161936.0
    num_examples: 224
  download_size: 54489346
  dataset_size: 54299536.612
- config_name: th
  features:
  - name: client_id
    dtype: string
  - name: path
    dtype: string
  - name: audio
    dtype:
      audio:
        sampling_rate: 48000
  - name: sentence
    dtype: string
  - name: up_votes
    dtype: int64
  - name: down_votes
    dtype: int64
  - name: age
    dtype: string
  - name: gender
    dtype: string
  - name: accent
    dtype: string
  - name: locale
    dtype: string
  - name: segment
    dtype: string
  - name: variant
    dtype: string
  - name: continuation
    dtype: string
  splits:
  - name: train
    num_bytes: 865414649.837
    num_examples: 32823
  - name: validation
    num_bytes: 328919810.63
    num_examples: 11042
  - name: test
    num_bytes: 337683048.872
    num_examples: 11042
  - name: other
    num_bytes: 5266135437.405999
    num_examples: 206935
  - name: invalidated
    num_bytes: 332435894.647
    num_examples: 9267
  - name: validated
    num_bytes: 4151072931.0839996
    num_examples: 147160
  download_size: 10608529487
  dataset_size: 11281661772.476
- config_name: tr
  features:
  - name: client_id
    dtype: string
  - name: path
    dtype: string
  - name: audio
    dtype:
      audio:
        sampling_rate: 48000
  - name: sentence
    dtype: string
  - name: up_votes
    dtype: int64
  - name: down_votes
    dtype: int64
  - name: age
    dtype: string
  - name: gender
    dtype: string
  - name: accent
    dtype: string
  - name: locale
    dtype: string
  - name: segment
    dtype: string
  - name: variant
    dtype: string
  - name: continuation
    dtype: string
  splits:
  - name: train
    num_bytes: 854586956.976
    num_examples: 35147
  - name: validation
    num_bytes: 265450510.268
    num_examples: 11258
  - name: test
    num_bytes: 363424742.28
    num_examples: 11290
  - name: other
    num_bytes: 4238883.0
    num_examples: 117
  - name: invalidated
    num_bytes: 152949072.07
    num_examples: 4530
  - name: validated
    num_bytes: 2694662410.926
    num_examples: 114056
  download_size: 4038924157
  dataset_size: 4335312575.5199995
- config_name: uk
  features:
  - name: client_id
    dtype: string
  - name: path
    dtype: string
  - name: audio
    dtype:
      audio:
        sampling_rate: 48000
  - name: sentence
    dtype: string
  - name: up_votes
    dtype: int64
  - name: down_votes
    dtype: int64
  - name: age
    dtype: string
  - name: gender
    dtype: string
  - name: accent
    dtype: string
  - name: locale
    dtype: string
  - name: segment
    dtype: string
  - name: variant
    dtype: string
  - name: continuation
    dtype: string
  splits:
  - name: train
    num_bytes: 824014245.552
    num_examples: 25137
  - name: validation
    num_bytes: 338351263.068
    num_examples: 10007
  - name: test
    num_bytes: 363575667.839
    num_examples: 10011
  - name: other
    num_bytes: 211123163.846
    num_examples: 7851
  - name: invalidated
    num_bytes: 141986802.304
    num_examples: 3204
  - name: validated
    num_bytes: 2579348540.4549994
    num_examples: 75489
  download_size: 4037277320
  dataset_size: 4458399683.063999
- config_name: ur
  features:
  - name: client_id
    dtype: string
  - name: path
    dtype: string
  - name: audio
    dtype:
      audio:
        sampling_rate: 48000
  - name: sentence
    dtype: string
  - name: up_votes
    dtype: int64
  - name: down_votes
    dtype: int64
  - name: age
    dtype: string
  - name: gender
    dtype: string
  - name: accent
    dtype: string
  - name: locale
    dtype: string
  - name: segment
    dtype: string
  - name: variant
    dtype: string
  - name: continuation
    dtype: string
  splits:
  - name: train
    num_bytes: 133627299.408
    num_examples: 5368
  - name: validation
    num_bytes: 98509203.154
    num_examples: 4057
  - name: test
    num_bytes: 117242341.632
    num_examples: 4056
  - name: other
    num_bytes: 3630451215.8669996
    num_examples: 135861
  - name: invalidated
    num_bytes: 197321142.268
    num_examples: 6818
  - name: validated
    num_bytes: 1353163990.006
    num_examples: 53858
  download_size: 5354414559
  dataset_size: 5530315192.335001
- config_name: vi
  features:
  - name: client_id
    dtype: string
  - name: path
    dtype: string
  - name: audio
    dtype:
      audio:
        sampling_rate: 48000
  - name: sentence
    dtype: string
  - name: up_votes
    dtype: int64
  - name: down_votes
    dtype: int64
  - name: age
    dtype: string
  - name: gender
    dtype: string
  - name: accent
    dtype: string
  - name: locale
    dtype: string
  - name: segment
    dtype: string
  - name: variant
    dtype: string
  - name: continuation
    dtype: string
  splits:
  - name: train
    num_bytes: 76589078.04
    num_examples: 2298
  - name: validation
    num_bytes: 14388627.0
    num_examples: 641
  - name: test
    num_bytes: 34782072.802
    num_examples: 1274
  - name: other
    num_bytes: 329412205.64
    num_examples: 11533
  - name: invalidated
    num_bytes: 11291189.0
    num_examples: 377
  - name: validated
    num_bytes: 139846021.79
    num_examples: 5135
  download_size: 519996701
  dataset_size: 606309194.272
configs:
- config_name: ar
  data_files:
  - split: validation
    path: ar/validation-*
  - split: test
    path: ar/test-*
  - split: train
    path: ar/train-*
- config_name: ast
  data_files:
  - split: train
    path: ast/train/**
  - split: validation
    path: ast/validation/**
  - split: test
    path: ast/test/**
  - split: other
    path: ast/other/**
  - split: invalidated
    path: ast/invalidated/**
  - split: validated
    path: ast/validated/**
- config_name: be
  data_files:
  - split: train
    path: be/train/**
  - split: validation
    path: be/validation/**
  - split: test
    path: be/test/**
- config_name: bg
  data_files:
  - split: train
    path: bg/train/**
  - split: validation
    path: bg/validation/**
  - split: test
    path: bg/test/**
  - split: other
    path: bg/other/**
  - split: invalidated
    path: bg/invalidated/**
  - split: validated
    path: bg/validated/**
- config_name: bn
  data_files:
  - split: train
    path: bn/train/**
  - split: validation
    path: bn/validation/**
  - split: test
    path: bn/test/**
  - split: other
    path: bn/other/**
  - split: invalidated
    path: bn/invalidated/**
  - split: validated
    path: bn/validated/**
- config_name: br
  data_files:
  - split: train
    path: br/train/**
  - split: validation
    path: br/validation/**
  - split: test
    path: br/test/**
  - split: other
    path: br/other/**
  - split: invalidated
    path: br/invalidated/**
  - split: validated
    path: br/validated/**
- config_name: cs
  data_files:
  - split: train
    path: cs/train/**
  - split: validation
    path: cs/validation/**
  - split: test
    path: cs/test/**
  - split: other
    path: cs/other/**
  - split: invalidated
    path: cs/invalidated/**
  - split: validated
    path: cs/validated/**
- config_name: cy
  data_files:
  - split: train
    path: cy/train/**
  - split: validation
    path: cy/validation/**
  - split: test
    path: cy/test/**
  - split: other
    path: cy/other/**
  - split: invalidated
    path: cy/invalidated/**
  - split: validated
    path: cy/validated/**
- config_name: da
  data_files:
  - split: train
    path: da/train/**
  - split: validation
    path: da/validation/**
  - split: test
    path: da/test/**
  - split: other
    path: da/other/**
  - split: invalidated
    path: da/invalidated/**
  - split: validated
    path: da/validated/**
- config_name: de
  data_files:
  - split: validation
    path: de/validation-*
  - split: test
    path: de/test-*
  - split: train
    path: de/train-*
- config_name: el
  data_files:
  - split: train
    path: el/train/**
  - split: validation
    path: el/validation/**
  - split: test
    path: el/test/**
  - split: other
    path: el/other/**
  - split: invalidated
    path: el/invalidated/**
  - split: validated
    path: el/validated/**
- config_name: en
  data_files:
  - split: test
    path: en/test-*
  - split: validation
    path: en/validation-*
  - split: train
    path: en/train-*
  - split: validated
    path: en/validated-*
- config_name: es
  data_files:
  - split: validation
    path: es/validation-*
  - split: test
    path: es/test-*
  - split: train
    path: es/train-*
- config_name: et
  data_files:
  - split: train
    path: et/train/**
  - split: validation
    path: et/validation/**
  - split: test
    path: et/test/**
  - split: other
    path: et/other/**
  - split: invalidated
    path: et/invalidated/**
  - split: validated
    path: et/validated/**
- config_name: fa
  data_files:
  - split: train
    path: fa/train/**
  - split: validation
    path: fa/validation/**
  - split: test
    path: fa/test/**
  - split: other
    path: fa/other/**
  - split: invalidated
    path: fa/invalidated/**
  - split: validated
    path: fa/validated/**
- config_name: fi
  data_files:
  - split: train
    path: fi/train/**
  - split: validation
    path: fi/validation/**
  - split: test
    path: fi/test/**
  - split: other
    path: fi/other/**
  - split: invalidated
    path: fi/invalidated/**
  - split: validated
    path: fi/validated/**
- config_name: fr
  data_files:
  - split: validation
    path: fr/validation-*
  - split: train
    path: frnew/train-*
  - split: test
    path: fr/test-*
- config_name: frold
  data_files:
  - split: train
    path: fr/train-*
  - split: test
    path: fr/test-*
  - split: validation
    path: fr/validation-*
- config_name: gl
  data_files:
  - split: train
    path: gl/train/**
  - split: validation
    path: gl/validation/**
  - split: test
    path: gl/test/**
  - split: other
    path: gl/other/**
  - split: invalidated
    path: gl/invalidated/**
  - split: validated
    path: gl/validated/**
- config_name: ha
  data_files:
  - split: train
    path: ha/train/**
  - split: validation
    path: ha/validation/**
  - split: test
    path: ha/test/**
- config_name: hi
  data_files:
  - split: train
    path: hi/train/**
  - split: validation
    path: hi/validation/**
  - split: test
    path: hi/test/**
  - split: other
    path: hi/other/**
  - split: invalidated
    path: hi/invalidated/**
  - split: validated
    path: hi/validated/**
- config_name: hu
  data_files:
  - split: train
    path: hu/train/**
  - split: validation
    path: hu/validation/**
  - split: test
    path: hu/test/**
  - split: other
    path: hu/other/**
  - split: invalidated
    path: hu/invalidated/**
  - split: validated
    path: hu/validated/**
- config_name: it
  data_files:
  - split: validation
    path: it/validation-*
  - split: test
    path: it/test-*
  - split: train
    path: it/train-*
- config_name: ja
  data_files:
  - split: validation
    path: ja/validation-*
  - split: test
    path: ja/test-*
  - split: train
    path: ja/train-*
- config_name: ka
  data_files:
  - split: train
    path: ka/train/**
  - split: validation
    path: ka/validation/**
  - split: test
    path: ka/test/**
  - split: other
    path: ka/other/**
  - split: invalidated
    path: ka/invalidated/**
  - split: validated
    path: ka/validated/**
- config_name: ko
  data_files:
  - split: train
    path: ko/train/**
  - split: validation
    path: ko/validation/**
  - split: test
    path: ko/test/**
  - split: other
    path: ko/other/**
  - split: invalidated
    path: ko/invalidated/**
  - split: validated
    path: ko/validated/**
- config_name: lt
  data_files:
  - split: train
    path: lt/train/**
  - split: validation
    path: lt/validation/**
  - split: test
    path: lt/test/**
  - split: other
    path: lt/other/**
  - split: invalidated
    path: lt/invalidated/**
  - split: validated
    path: lt/validated/**
- config_name: lv
  data_files:
  - split: train
    path: lv/train/**
  - split: validation
    path: lv/validation/**
  - split: test
    path: lv/test/**
  - split: other
    path: lv/other/**
  - split: invalidated
    path: lv/invalidated/**
  - split: validated
    path: lv/validated/**
- config_name: mk
  data_files:
  - split: train
    path: mk/train/**
  - split: validation
    path: mk/validation/**
  - split: test
    path: mk/test/**
  - split: other
    path: mk/other/**
  - split: invalidated
    path: mk/invalidated/**
  - split: validated
    path: mk/validated/**
- config_name: ml
  data_files:
  - split: train
    path: ml/train/**
  - split: validation
    path: ml/validation/**
  - split: test
    path: ml/test/**
  - split: other
    path: ml/other/**
  - split: invalidated
    path: ml/invalidated/**
  - split: validated
    path: ml/validated/**
- config_name: mn
  data_files:
  - split: train
    path: mn/train/**
  - split: validation
    path: mn/validation/**
  - split: test
    path: mn/test/**
  - split: other
    path: mn/other/**
  - split: invalidated
    path: mn/invalidated/**
  - split: validated
    path: mn/validated/**
- config_name: mr
  data_files:
  - split: train
    path: mr/train/**
  - split: validation
    path: mr/validation/**
  - split: test
    path: mr/test/**
  - split: other
    path: mr/other/**
  - split: invalidated
    path: mr/invalidated/**
  - split: validated
    path: mr/validated/**
- config_name: nl
  data_files:
  - split: train
    path: nl/train/**
  - split: validation
    path: nl/validation/**
  - split: test
    path: nl/test/**
  - split: other
    path: nl/other/**
  - split: invalidated
    path: nl/invalidated/**
  - split: validated
    path: nl/validated/**
- config_name: oc
  data_files:
  - split: train
    path: oc/train/**
  - split: validation
    path: oc/validation/**
  - split: test
    path: oc/test/**
  - split: other
    path: oc/other/**
  - split: invalidated
    path: oc/invalidated/**
  - split: validated
    path: oc/validated/**
- config_name: pl
  data_files:
  - split: train
    path: pl/train/**
  - split: validation
    path: pl/validation/**
  - split: test
    path: pl/test/**
  - split: other
    path: pl/other/**
  - split: invalidated
    path: pl/invalidated/**
  - split: validated
    path: pl/validated/**
- config_name: pt
  data_files:
  - split: validation
    path: pt/validation-*
  - split: test
    path: pt/test-*
  - split: train
    path: pt/train-*
- config_name: ro
  data_files:
  - split: train
    path: ro/train/**
  - split: validation
    path: ro/validation/**
  - split: test
    path: ro/test/**
  - split: other
    path: ro/other/**
  - split: invalidated
    path: ro/invalidated/**
  - split: validated
    path: ro/validated/**
- config_name: ru
  data_files:
  - split: validation
    path: ru/validation-*
  - split: test
    path: ru/test-*
  - split: train
    path: ru/train-*
- config_name: sk
  data_files:
  - split: train
    path: sk/train/**
  - split: validation
    path: sk/validation/**
  - split: test
    path: sk/test/**
  - split: other
    path: sk/other/**
  - split: invalidated
    path: sk/invalidated/**
  - split: validated
    path: sk/validated/**
- config_name: sl
  data_files:
  - split: train
    path: sl/train/**
  - split: validation
    path: sl/validation/**
  - split: test
    path: sl/test/**
  - split: other
    path: sl/other/**
  - split: invalidated
    path: sl/invalidated/**
  - split: validated
    path: sl/validated/**
- config_name: sr
  data_files:
  - split: train
    path: sr/train/**
  - split: validation
    path: sr/validation/**
  - split: test
    path: sr/test/**
  - split: other
    path: sr/other/**
  - split: invalidated
    path: sr/invalidated/**
  - split: validated
    path: sr/validated/**
- config_name: sv-SE
  data_files:
  - split: train
    path: sv-SE/train/**
  - split: validation
    path: sv-SE/validation/**
  - split: test
    path: sv-SE/test/**
  - split: other
    path: sv-SE/other/**
  - split: invalidated
    path: sv-SE/invalidated/**
  - split: validated
    path: sv-SE/validated/**
- config_name: sw
  data_files:
  - split: train
    path: sw/train/**
  - split: validation
    path: sw/validation/**
  - split: test
    path: sw/test/**
  - split: other
    path: sw/other/**
  - split: invalidated
    path: sw/invalidated/**
  - split: validated
    path: sw/validated/**
- config_name: ta
  data_files:
  - split: train
    path: ta/train/**
  - split: validation
    path: ta/validation/**
  - split: test
    path: ta/test/**
  - split: other
    path: ta/other/**
  - split: invalidated
    path: ta/invalidated/**
  - split: validated
    path: ta/validated/**
- config_name: te
  data_files:
  - split: train
    path: te/train/**
  - split: validation
    path: te/validation/**
  - split: test
    path: te/test/**
  - split: other
    path: te/other/**
  - split: invalidated
    path: te/invalidated/**
  - split: validated
    path: te/validated/**
- config_name: th
  data_files:
  - split: train
    path: th/train/**
  - split: validation
    path: th/validation/**
  - split: test
    path: th/test/**
  - split: other
    path: th/other/**
  - split: invalidated
    path: th/invalidated/**
  - split: validated
    path: th/validated/**
- config_name: tr
  data_files:
  - split: train
    path: tr/train/**
  - split: validation
    path: tr/validation/**
  - split: test
    path: tr/test/**
  - split: other
    path: tr/other/**
  - split: invalidated
    path: tr/invalidated/**
  - split: validated
    path: tr/validated/**
- config_name: uk
  data_files:
  - split: train
    path: uk/train/**
  - split: validation
    path: uk/validation/**
  - split: test
    path: uk/test/**
  - split: other
    path: uk/other/**
  - split: invalidated
    path: uk/invalidated/**
  - split: validated
    path: uk/validated/**
- config_name: ur
  data_files:
  - split: train
    path: ur/train/**
  - split: validation
    path: ur/validation/**
  - split: test
    path: ur/test/**
  - split: other
    path: ur/other/**
  - split: invalidated
    path: ur/invalidated/**
  - split: validated
    path: ur/validated/**
- config_name: vi
  data_files:
  - split: train
    path: vi/train/**
  - split: validation
    path: vi/validation/**
  - split: test
    path: vi/test/**
  - split: other
    path: vi/other/**
  - split: invalidated
    path: vi/invalidated/**
  - split: validated
    path: vi/validated/**
---
