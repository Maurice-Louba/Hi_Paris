# EDA tables (proxy targets = NRC lexicon)

## Rows per source (train / test)

| source      |   train |   test |
|:------------|--------:|-------:|
| assemblee   |  217474 |   2443 |
| senat       |  217474 |   2498 |
| uk_commons  |  217474 |   2613 |
| us_congress |  217474 |   2446 |

## Year range per source (train)

| source      |   min |   median |   max |
|:------------|------:|---------:|------:|
| assemblee   |  2007 |     2016 |  2024 |
| senat       |  1996 |     2011 |  2026 |
| uk_commons  |  1988 |     2006 |  2019 |
| us_congress |  1994 |     2005 |  2024 |

## Missing values (train, top 10)

|                               |   na_rate |
|:------------------------------|----------:|
| date                          |         0 |
| year                          |         0 |
| log_n_words                   |         0 |
| source                        |         0 |
| nrc_A_mean                    |         0 |
| nrc_D_mean                    |         0 |
| ctx_high_arousal_fraction     |         0 |
| nrc_V_mean                    |         0 |
| ctx_extreme_negative_fraction |         0 |
| exclamation_density           |         0 |

## Mean of key features by source (train)

|                               |   assemblee |   senat |   uk_commons |   us_congress |
|:------------------------------|------------:|--------:|-------------:|--------------:|
| log_n_words                   |      3.096  |  3.058  |       4.1012 |        3.89   |
| nrc_V_mean                    |      0.5497 |  0.5428 |       0.5697 |        0.5776 |
| nrc_A_mean                    |      0.454  |  0.4537 |       0.4668 |        0.4695 |
| nrc_D_mean                    |      0.5323 |  0.5428 |       0.551  |        0.5693 |
| ctx_high_arousal_fraction     |      0.0849 |  0.0694 |       0.1036 |        0.1219 |
| ctx_extreme_negative_fraction |      0.044  |  0.0338 |       0.0423 |        0.033  |
| exclamation_density           |      3.5267 |  3.5019 |       0.0388 |        0.0009 |
| question_density              |      1.4046 |  1.7719 |       1.1056 |        0.4443 |
| native_interruption_cue       |      0.0006 |  0.0005 |       0.0007 |        0.0002 |
| native_applause_cue           |      0.0096 |  0.0001 |       0.0001 |        0.0003 |
| native_laughter_cue           |      0.0013 |  0      |       0.0001 |        0.0002 |
| en_confrontation_density      |      0.0003 |  0.0002 |       0.0002 |        0.0002 |
| en_negative_frame_density     |      0.001  |  0.0006 |       0.001  |        0.0004 |

## Interruption / applause / laughter cue rate by arousal decile (train)

|   arousal_decile |   native_interruption_cue |   native_applause_cue |   native_laughter_cue |
|-----------------:|--------------------------:|----------------------:|----------------------:|
|                1 |                    0.0001 |                0      |                0.0001 |
|                2 |                    0.0005 |                0.0002 |                0.0001 |
|                3 |                    0.0006 |                0.0011 |                0.0003 |
|                4 |                    0.0007 |                0.0023 |                0.0004 |
|                5 |                    0.0008 |                0.0038 |                0.0004 |
|                6 |                    0.0006 |                0.0034 |                0.0006 |
|                7 |                    0.0005 |                0.0038 |                0.0006 |
|                8 |                    0.0007 |                0.0045 |                0.0009 |
|                9 |                    0.0004 |                0.0037 |                0.0005 |
|               10 |                    0.0003 |                0.0021 |                0.0005 |
