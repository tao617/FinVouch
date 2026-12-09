# FinVouch

Replication materials for **FinVouch: Financial Claim Verification over Long Filings via Structure-Aware Retrieval Routing and Dimension-Aligned Reasoning**.

## Versioned downloads

The [v1.0.1 release](https://github.com/tao617/FinVouch/releases/tag/v1.0.1) accompanies the 9 December 2026 manuscript revision prepared for *Electronics*.

- [FinVouch-Supplement.zip](https://github.com/tao617/FinVouch/releases/download/v1.0.1/FinVouch-Supplement.zip) is the manuscript's Supplementary File S1. It contains all 18,900 scored predictions, available model responses, prompt and calculator contracts, case evidence, paired comparisons, resource records, and verification scripts.
- [FinVouch-Replication-Inputs.zip on Zenodo](https://doi.org/10.5281/zenodo.24990897) contains 255 filings, 255 frozen dense vector files and their index metadata, the 700-claim panel, frozen initial evidence, and inference code.
- [SHA256SUMS.txt](https://github.com/tao617/FinVouch/releases/download/v1.0.1/SHA256SUMS.txt) gives SHA-256 checksums for the S1 and Zenodo archives.

Table 6, Figure 3, and Section 5.2 use resource counts from the scored attempt, excluding failed transport and rate-limit retries and superseded recovery runs. Figure 3 plots accuracy against mean backbone tokens for DeepSeek Flash. The [v1.0.0 release](https://github.com/tao617/FinVouch/releases/tag/v1.0.0) documents the earlier accounting convention.

## Verify the reported results

Extract the supplementary ZIP and run the scoring verifier from its top-level directory:

```sh
python3.12 verify_current_paper.py
```

To also verify the frozen source snapshot and the manuscript tables, clone this repository and run from the checkout:

```sh
python3 verify_all.py
```

The verifier uses the Python standard library to check file identities, the registered source snapshot, benchmark alignment, all scored predictions, paired comparisons, retrieval and review records, and the manuscript's numerical tables.

| Full configuration | Overall | Numerical |
| --- | ---: | ---: |
| Qwen3.5-27B | 541/700 | 193/250 |
| Qwen3.8-Flash | 579/700 | 198/250 |
| DeepSeek Flash | 580/700 | 205/250 |

## Files

- `scoring/`: claim-level scoring, responses, prompts, calculations, cases, retrieval traces and scoring code.
- `method/`: Qwen3.5-27B Full source snapshot and initial evidence from the v1.0.0 audit.
- `benchmark/`: FinDVer testmini and the two case-study filings.
- `reference/experiments.tex`: machine-checked result tables and their statistical statements.
- `verification/`: source and table verification records.
- `evidence-map.csv`: manuscript sections mapped to supporting files.
- `data-fields.txt`: record status and resource-field definitions.
- `manifest.json`: file provenance and SHA-256 values.

## Full frozen inputs

Extract the Zenodo archive, enter its top-level directory, and run:

```sh
python3.12 reproduce.py verify
```

Its README describes the frozen inputs and the Full verifier entry point.

## Source benchmark and licensing

The benchmark is [FinDVer testmini](https://github.com/yilunzhao/FinDVer), with 700 claims across 255 filings. Original license notices are retained with the software, filing data and benchmark. The tokenizer's license is retained with its resources.
