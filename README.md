# FinVouch

**Conditional Uncertainty Reduction for Long-Filing Financial Claim Verification via Structure-Aware Routing and Source-Bound Reasoning**

Zhen Bi, Xin Tao, Benyao Chen, XueShu Chen, Qing Shen, Jungang Lou, and Kang Zhao  
Submitted to *Entropy* · [Citation and ORCIDs](CITATION.cff)

FinVouch verifies claims against long financial filings. It starts from ten filing blocks per claim. The Full system uses structure-aware routing to update the visible evidence and a source-bound verifier to check the preliminary decision before conditional review.

## Recompute the paper offline

Run this command from the repository root with Python 3.12. The check uses only the standard library and the [frozen supplement](results/frozen_supplement/). It took under three seconds in the release check, with no installed packages, API keys, network access, filings or vectors.

```sh
python3 scripts/verify_paper.py
```

The verifier checks 18,900 scored predictions. Each backbone and configuration covers the same 700 distinct FinDVer testmini claims. It prints the four panels for each of the 27 runs and exits with an error if a check fails. For DeepSeek Flash Full it checks **580/700 (82.86%)** overall and **205/250 (82.00%)** on NUM.

To replay one configuration or inspect the routing and resource checks separately, run

```sh
python3 reproduce.py replay full --backbone "DeepSeek Flash"
python3 scripts/verify_router.py
python3 scripts/verify_resources.py
```

### What the verifier checks

| Paper result | Frozen records and calculation |
| --- | --- |
| Classification and uncertainty | [Claim predictions](results/frozen_supplement/claim_predictions.csv) give the gold and final verdicts. The script computes accuracy, macro-F1, empirical mutual information and residual conditional entropy from 108 confusion matrices. Invalid verdicts count as errors and enter the binary matrix opposite the gold label. |
| Paired comparisons | The script joins Full and control verdicts by claim, checks all four correctness counts and computes the [16 exact two-sided McNemar tests](results/frozen_supplement/paired_comparisons.csv) from the binomial tails. |
| Conditional review | [9,100 paired verdicts](results/frozen_supplement/review_verdicts.csv) cover 13 configurations. The change in mutual information is the final value minus the preliminary value over the same 700 claims, including unchanged verdicts. |
| Retrieval and routing | [Retrieval rounds](results/frozen_supplement/router_audit.jsonl) support replay of rank fusion and protected sources on Qwen3.8-Flash and DeepSeek Flash. [Evidence strata](results/frozen_supplement/evidence_information.csv) group claims by whether Full changed visible evidence on each backbone. |
| Resource use | [Table 6](results/frozen_supplement/table6_reported.csv) divides the completed calls, tokens, searches and reads from the scored attempts by 700. [Information efficiency](results/frozen_supplement/information_efficiency.csv) uses the displayed token means and exact retrieval request counts. |
| Worked examples | The verifier checks [filing excerpts](results/frozen_supplement/case_evidence.json), nine DeepSeek Flash verdicts for each worked example and the [57 numerical cases](results/frozen_supplement/numerical_cases.csv). |

The [answer archive](results/frozen_supplement/final-outputs.jsonl.gz) joins to the predictions by `backbone`, `configuration` and `example_id`. All 18,900 rows have a scored verdict. Of these, 14,688 have a retained text or structured answer. The other rows record the response status. Standard JSON Unicode escapes preserve the original wording of financial terms. The [prompt templates](results/frozen_supplement/prompt-templates.json) include the calculator contracts.

## Frozen results

Accuracy, macro-F1 and subset accuracies are percentages. IE covers 250 information-extraction claims, NUM covers 250 numerical claims and KNOW covers 200 knowledge-intensive claims. The final two columns give overall residual conditional entropy and empirical mutual information in bits. The [classification results](results/frozen_supplement/results.csv) and [information measures](results/frozen_supplement/verdict_information.csv) include the subset scores at full reporting precision.

### Qwen3.5-27B

| Configuration | Correct | Accuracy | Macro-F1 | IE | NUM | KNOW | H(Y ∣ Ŷ) | I(Y; Ŷ) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Direct | 477/700 | 68.14 | 67.79 | 70.00 | 63.60 | 71.50 | 0.897789 | 0.102211 |
| Base | 518/700 | 74.00 | 73.32 | 75.60 | 72.40 | 74.00 | 0.800406 | 0.199594 |
| Skill | 524/700 | 74.86 | 74.17 | 76.80 | 72.00 | 76.00 | 0.783131 | 0.216869 |
| ReAct | 538/700 | 76.86 | 76.33 | 77.20 | 76.00 | 77.50 | 0.749767 | 0.250233 |
| ReAct + shared reranker | 535/700 | 76.43 | 75.89 | 77.20 | 75.60 | 76.50 | 0.757921 | 0.242079 |
| ReAct + Merged Reranker | 535/700 | 76.43 | 75.84 | 77.20 | 76.00 | 76.00 | 0.755086 | 0.244914 |
| w/o Router | 526/700 | 75.14 | 74.34 | 75.60 | 76.00 | 73.50 | 0.770164 | 0.229836 |
| w/o Verifier | 536/700 | 76.57 | 76.10 | 77.60 | 75.20 | 77.00 | 0.759578 | 0.240422 |
| Full | 541/700 | 77.29 | 76.70 | 78.40 | 77.20 | 76.00 | 0.735095 | 0.264905 |

### Qwen3.8-Flash

| Configuration | Correct | Accuracy | Macro-F1 | IE | NUM | KNOW | H(Y ∣ Ŷ) | I(Y; Ŷ) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Direct | 515/700 | 73.57 | 73.47 | 80.00 | 62.40 | 79.50 | 0.829962 | 0.170038 |
| Base | 541/700 | 77.29 | 76.61 | 76.40 | 81.20 | 73.50 | 0.727700 | 0.272300 |
| Skill | 557/700 | 79.57 | 79.15 | 80.80 | 81.20 | 76.00 | 0.692942 | 0.307058 |
| ReAct | 570/700 | 81.43 | 81.12 | 82.00 | 82.80 | 79.00 | 0.655265 | 0.344735 |
| ReAct + shared reranker | 558/700 | 79.71 | 79.27 | 79.20 | 80.80 | 79.00 | 0.686554 | 0.313446 |
| ReAct + Merged Reranker | 557/700 | 79.57 | 79.20 | 81.20 | 80.00 | 77.00 | 0.698192 | 0.301808 |
| w/o Router | 540/700 | 77.14 | 76.56 | 78.00 | 80.00 | 72.50 | 0.739079 | 0.260921 |
| w/o Verifier | 570/700 | 81.43 | 81.10 | 86.40 | 79.60 | 77.50 | 0.653220 | 0.346780 |
| Full | 579/700 | 82.71 | 82.50 | 87.20 | 79.20 | 81.50 | 0.634200 | 0.365800 |

### DeepSeek Flash

| Configuration | Correct | Accuracy | Macro-F1 | IE | NUM | KNOW | H(Y ∣ Ŷ) | I(Y; Ŷ) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Direct | 528/700 | 75.43 | 75.43 | 84.80 | 60.80 | 82.00 | 0.804283 | 0.195717 |
| Base | 550/700 | 78.57 | 78.38 | 82.80 | 73.60 | 79.50 | 0.736244 | 0.263756 |
| Skill | 559/700 | 79.86 | 79.57 | 82.00 | 79.60 | 77.50 | 0.699230 | 0.300770 |
| ReAct | 569/700 | 81.29 | 81.14 | 85.60 | 77.60 | 80.50 | 0.680295 | 0.319705 |
| ReAct + shared reranker | 569/700 | 81.29 | 81.13 | 84.00 | 77.20 | 83.00 | 0.679200 | 0.320800 |
| ReAct + Merged Reranker | 565/700 | 80.71 | 80.57 | 85.60 | 78.00 | 78.00 | 0.693175 | 0.306825 |
| w/o Router | 565/700 | 80.71 | 80.51 | 82.40 | 80.40 | 79.00 | 0.687598 | 0.312402 |
| w/o Verifier | 572/700 | 81.71 | 81.60 | 85.60 | 77.60 | 82.00 | 0.673054 | 0.326946 |
| Full | 580/700 | 82.86 | 82.73 | 84.80 | 82.00 | 81.50 | 0.643506 | 0.356494 |

## Run new inference with the Zenodo data

The [inference entry point](reproduce.py) combines the two frozen engines, the merged-evidence control and the supplementary prompt templates. The unified runner supports the nine configurations below. The frozen records above are the reference for the paper. New API responses can vary.

1. Extract `FinVouch-Replication-Data-v1.0.0.zip` into its own directory alongside the repository. The dataset DOI is [10.5281/zenodo.25219844](https://doi.org/10.5281/zenodo.25219844). The SHA-256 of this release ZIP is `d92f3d80e040ad74472f14e6d2e2a9744f4ccd9b2c58fae4b6b4050b32e570d9`.
2. Verify the extracted directory and link its `data/` into this repository. Pass the directory that contains `SHA256SUMS.txt`. Omit `--mount` to check files without creating the link.

   ```sh
   python3 scripts/fetch_or_verify_zenodo_data.py ../FinVouch-Replication-Data-v1.0.0 --mount
   ```

   The [manifest](data_manifest_sha256.json) covers the archive README, checksum list and all data files, including 255 reports, 255 pairs of dense matrices and index metadata, the initial Dense Top-10 lists, the reference tokenizer and the FinDVer benchmark.
3. Install the online dependencies in a Python 3.12 environment and create a private configuration.

   ```sh
   python3.12 -m venv .venv
   . .venv/bin/activate
   python -m pip install -r requirements.lock
   cp configs/.env.example configs/.env
   ```

   Follow the [configuration guide](configs/README.md) to set the model name, endpoints and credentials. Initial evidence is fixed. Online retrieval uses Qwen3-Embedding-8B with 4,096 dimensions and Qwen3-Reranker-8B where applicable.
4. Check the configuration locally, then run inference on 20 claims or the complete 700-claim panel. Each `run` sends API requests and writes to a new directory. The `check` command makes no requests.

   ```sh
   python reproduce.py check full --config configs/.env --panel smoke
   python reproduce.py run full --config configs/.env --panel smoke --output work/full-smoke
   python reproduce.py run full --config configs/.env --panel testmini --output work/full-testmini
   ```

The runner scores the new predictions after inference and writes `verdicts.csv` in the output directory. For other configurations, replace `full` with the corresponding argument below and select a fresh output directory. For replay, select `Qwen3.5-27B`, `Qwen3.8-Flash` or `DeepSeek Flash` with `--backbone`.

| Argument | Configuration | Evidence and verification |
| --- | --- | --- |
| `direct` | Direct | Single response with Dense Top-10 evidence |
| `base` | Base | Base Agent with fixed evidence |
| `skill` | Skill | Base Agent with financial reading and final-check instructions |
| `react` | ReAct | Standard Search with keyword and dense retrieval |
| `shared` | ReAct + shared reranker | Shared Reranker scores new search candidates |
| `merged` | ReAct + Merged Reranker | Merged Reranker scores current blocks together with new candidates |
| `no-router` | w/o Router | Source-bound verification with fixed evidence |
| `no-verifier` | w/o Verifier | Structure-aware routing without the source-bound verifier |
| `full` | Full | Structure-aware routing and source-bound verification |

## License

The FinVouch software is released under the [MIT license](LICENSE). See [third-party notices](THIRD_PARTY_NOTICES.md) for FinDVer and the reference tokenizer.
