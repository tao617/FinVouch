# Model and retrieval settings

Copy `configs/.env.example` to `configs/.env`. Supply the chat and retrieval base URLs and keys locally. The engine appends `/chat/completions` to the chat base URL, and `/embeddings` and `/rerank` to the retrieval base URL. Include the provider's version prefix in each base URL where needed. The retrieval service must support Qwen3-Embedding-8B at 4,096 dimensions and Qwen3-Reranker-8B. Direct only reads the chat settings.

Select one of the following profiles. The first four settings identify the model, disable thinking, and determine which output tokens to count. The final column gives the model rate setting in the frozen examples.

| Backbone | MODEL_NAME | MODEL_PROVIDER | MODEL_THINKING | MODEL_OUTPUT_CAP_SCOPE | MODEL_TPM |
| --- | --- | --- | --- | --- | --- |
| DeepSeek Flash | deepseek-flash | deepseek | deepseek | total | omit |
| Qwen3.8-Flash | qwen3.8-flash | alibaba | enable_thinking | visible | 4500000 |
| Qwen3.5-27B | Qwen/Qwen3.5-27B | local | vllm | visible | 900000 |

The Qwen3.5-27B adapter also accepts `qwen3.5-27b`. The `enable_thinking` and `vllm` options send a false value for the corresponding thinking flag. Keep streaming off and both analysis settings at 2,048. Analysis and independent checking use a 2,048-token limit. Submission and conditional review use a 1,024-token limit. The four DeepSeek controls in `deepseek-output-windows.csv` apply that limit at scoring using provider token boundaries.

From the repository root, check the mounted data and configuration locally. The second command sends paid requests for 20 claims and writes one row per claim to `work/full/verdicts.csv` alongside the execution records. Always use a fresh output directory. Select `--panel testmini` for 700 claims.

```sh
python3 reproduce.py check full --panel smoke --config configs/.env
python3 reproduce.py run full --panel smoke --config configs/.env --output work/full
```

| CLI argument | Procedure |
| --- | --- |
| `direct` | Ask once with the ten ranked paragraphs and the Direct prompt. |
| `base` | Use the common calculator on the initial evidence. |
| `skill` | Add the financial reading, numerical verification and final-check instructions from the S1 templates to Base. |
| `react` | Search by free text and take the ten highest fused lexical and dense ranks. |
| `shared` | Rerank the newly recalled pool before replacing the visible evidence. |
| `merged` | Rerank the deduplicated union of current and newly recalled blocks. |
| `no-router` | Keep source-bound reasoning on the initial evidence. |
| `no-verifier` | Enable the router with the common calculator. |
| `full` | Enable structure-aware routing and source-bound reasoning together. |

The launcher combines the two frozen engines and the merged-reranker patch. The Skill instructions come from the prompt archive. Standard Search uses the frozen reciprocal-rank fusion order with reranking disabled. The settings above let each backbone run all nine procedures in a fresh execution. For the scored attempts in the paper, use `python3 reproduce.py replay full --backbone "DeepSeek Flash"` or `python3 scripts/verify_paper.py`.
