# FinVouch

**Evidence Retention and Source-Bound Reasoning for Financial Claim Verification**

Zhen Bi, Xin Tao, Benyao Chen, Xueshu Chen, Qing Shen, Jungang Lou and Kang Zhao

[Reproduce the results](#reproduce-the-results) · [All 27 configurations](docs/results.md) · [Replication data](https://doi.org/10.5281/zenodo.25219844) · [Citation](CITATION.cff)

FinVouch checks claims against long financial filings. The Verifier links numerical inputs to specific passages and table cells. When a new search changes the ranking, the Router keeps cited sources in a ten-block evidence window.

![FinVouch keeps the loan balance in Block 135 while retrieving the collateral disclosure. Two further updates show how protected blocks outside the top ten stay visible.](docs/finvouch-workflow.png)

In the [term-loan example](results/frozen_supplement/case_evidence.json), the initial window contains the debt schedule but lacks the collateral value. After one search, the verifier can check both amounts against the filing.

## Main results

Each model was evaluated on the same 700 claims from [FinDVer](https://github.com/yilunzhao/FinDVer) `testmini`. The gain in overall accuracy is relative to the fixed-evidence Base Agent, in percentage points.

| Model | Correct | Accuracy | Gain | Macro-F1 | Numerical accuracy |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3.5-27B | 541/700 | 77.29% | +3.29 | 76.70% | 77.20% |
| Qwen3.8-Flash | 579/700 | 82.71% | +5.43 | 82.50% | 79.20% |
| DeepSeek Flash | 580/700 | 82.86% | +4.29 | 82.73% | 82.00% |

**Evidence retention.** In 31 of 147 evidence-changing updates on Qwen3.8-Flash and 4 of 15 on DeepSeek Flash, the Router kept at least one cited block that fell outside the reranker's top ten. The [retrieval traces](results/frozen_supplement/router_audit.jsonl) record the ranking and the window before and after each update.

## Reproduce the results

From the repository root, run the offline checks with Python 3.12 and the standard library. The [archived records](results/frozen_supplement/) are included in the repository. No API key or data download is needed.

```sh
python3 scripts/verify_paper.py
```

For a single configuration, replay the saved predictions. The other commands check coverage, routing and resource counts separately.

```sh
python3 reproduce.py replay full --backbone "DeepSeek Flash"
python3 scripts/coverage_and_pairs.py
python3 scripts/verify_router.py
python3 scripts/verify_resources.py
```

| Result | Supporting records |
| --- | --- |
| Accuracy and macro-F1 | [Claim predictions](results/frozen_supplement/claim_predictions.csv) and [overall and subset scores](results/frozen_supplement/results.csv) |
| Paired tests | [Exact McNemar comparisons](results/frozen_supplement/paired_extended.csv), including Holm adjustments for the nine ReAct comparisons |
| Evidence coverage | [Reference blocks](results/frozen_supplement/reference_blocks.csv), [changes by claim](results/frozen_supplement/coverage_by_claim.csv) and [coverage totals](results/frozen_supplement/coverage.csv) |
| Source retention | [Router audit](results/frozen_supplement/router_audit.jsonl) and [retention statistics](results/frozen_supplement/router_retention.csv) |
| Conditional review | [Preliminary and final verdicts](results/frozen_supplement/review_verdicts.csv) |
| Worked examples | [Filing excerpts](results/frozen_supplement/case_evidence.json), [case records](results/frozen_supplement/case_records.json) and [numerical cases](results/frozen_supplement/numerical_cases.csv) |
| Resource use | [Calls, tokens, searches and reads](results/frozen_supplement/resource_summary.csv) |

The [response archive](results/frozen_supplement/final-outputs.jsonl.gz) joins to the predictions on `backbone`, `configuration` and `example_id`. All 18,900 records have a scored verdict. Of these, 14,688 contain a saved text or structured answer. The remaining records give the response status. The [prompt templates](results/frozen_supplement/prompt-templates.json) include the calculator contracts.

## Run new inference

The [inference runner](reproduce.py) supports all nine configurations. It uses the [Zenodo archive](https://doi.org/10.5281/zenodo.25219844) for the benchmark, 255 filings, frozen indexes, initial Dense Top-10 lists and reference tokenizer.

1. Extract `FinVouch-Replication-Data.zip` into its own directory alongside the repository. The ZIP file has SHA-256 digest `1b3529cc9680659495eab9a7adf9a7dcb7845b90f500da39d2d4259aef1a7dc4`.
2. Verify the extracted directory and link its `data/` into this repository. Pass the directory that contains `SHA256SUMS.txt`. Omit `--mount` to check files without creating the link.

   ```sh
   python3 scripts/fetch_or_verify_zenodo_data.py ../FinVouch-Replication-Data --mount
   ```

   The [manifest](data_manifest_sha256.json) covers every file in the archive.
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

## Citation

The [citation file](CITATION.cff) lists the authors, ORCIDs and software title. Please cite the [replication data](https://doi.org/10.5281/zenodo.25219844) separately when using the archive.

## License

The FinVouch software is released under the [MIT license](LICENSE). See [third-party notices](THIRD_PARTY_NOTICES.md) for FinDVer and the reference tokenizer.
