# FinVouch results on FinDVer

[Project overview](../README.md) · [Scores by subset](../results/frozen_supplement/results.csv) · [Predictions](../results/frozen_supplement/claim_predictions.csv)

Each configuration covers 700 claims. Accuracy and binary macro-F1 are percentages. The last three columns give accuracy for information extraction (IE, 250 claims), numerical reasoning (NUM, 250 claims) and knowledge-intensive verification (KNOW, 200 claims).

## Qwen3.5-27B

| Configuration | Correct | Accuracy | Macro-F1 | IE | NUM | KNOW |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Dense Top-10 Direct | 477/700 | 68.14 | 67.79 | 70.00 | 63.60 | 71.50 |
| Base Agent | 518/700 | 74.00 | 73.32 | 75.60 | 72.40 | 74.00 |
| Skill Agent | 524/700 | 74.86 | 74.17 | 76.80 | 72.00 | 76.00 |
| Standard Search | 538/700 | 76.86 | 76.33 | 77.20 | 76.00 | 77.50 |
| Shared Reranker | 535/700 | 76.43 | 75.89 | 77.20 | 75.60 | 76.50 |
| Merged Reranker | 535/700 | 76.43 | 75.84 | 77.20 | 76.00 | 76.00 |
| w/o Router | 526/700 | 75.14 | 74.34 | 75.60 | 76.00 | 73.50 |
| w/o Verifier | 536/700 | 76.57 | 76.10 | 77.60 | 75.20 | 77.00 |
| **FinVouch (Full)** | 541/700 | 77.29 | 76.70 | 78.40 | 77.20 | 76.00 |

## Qwen3.8-Flash

| Configuration | Correct | Accuracy | Macro-F1 | IE | NUM | KNOW |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Dense Top-10 Direct | 515/700 | 73.57 | 73.47 | 80.00 | 62.40 | 79.50 |
| Base Agent | 541/700 | 77.29 | 76.61 | 76.40 | 81.20 | 73.50 |
| Skill Agent | 557/700 | 79.57 | 79.15 | 80.80 | 81.20 | 76.00 |
| Standard Search | 570/700 | 81.43 | 81.12 | 82.00 | 82.80 | 79.00 |
| Shared Reranker | 558/700 | 79.71 | 79.27 | 79.20 | 80.80 | 79.00 |
| Merged Reranker | 557/700 | 79.57 | 79.20 | 81.20 | 80.00 | 77.00 |
| w/o Router | 540/700 | 77.14 | 76.56 | 78.00 | 80.00 | 72.50 |
| w/o Verifier | 570/700 | 81.43 | 81.10 | 86.40 | 79.60 | 77.50 |
| **FinVouch (Full)** | 579/700 | 82.71 | 82.50 | 87.20 | 79.20 | 81.50 |

## DeepSeek Flash

| Configuration | Correct | Accuracy | Macro-F1 | IE | NUM | KNOW |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Dense Top-10 Direct | 528/700 | 75.43 | 75.43 | 84.80 | 60.80 | 82.00 |
| Base Agent | 550/700 | 78.57 | 78.38 | 82.80 | 73.60 | 79.50 |
| Skill Agent | 559/700 | 79.86 | 79.57 | 82.00 | 79.60 | 77.50 |
| Standard Search | 569/700 | 81.29 | 81.14 | 85.60 | 77.60 | 80.50 |
| Shared Reranker | 569/700 | 81.29 | 81.13 | 84.00 | 77.20 | 83.00 |
| Merged Reranker | 565/700 | 80.71 | 80.57 | 85.60 | 78.00 | 78.00 |
| w/o Router | 565/700 | 80.71 | 80.51 | 82.40 | 80.40 | 79.00 |
| w/o Verifier | 572/700 | 81.71 | 81.60 | 85.60 | 77.60 | 82.00 |
| **FinVouch (Full)** | 580/700 | 82.86 | 82.73 | 84.80 | 82.00 | 81.50 |
