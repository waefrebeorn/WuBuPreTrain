# HF Omni Datasets — Verified Zero-Download Parquet Streaming Basins

Live-verified catalog of open, non-gated, zero-download Parquet-streamable Hugging Face
datasets for WuBu pretraining and post-training across all intelligence domains.

- **Verification date:** 2026-12-25
- **Basins registered:** 50
- **Basins verified live:** 50 / 50 (0 errors)
- **Domains covered:** 11
- **Rows decoded live:** 100 (2 per basin)
- **Text extracted live:** 374,286 characters
- **Parquet range bytes read:** 6,385,404 bytes (header+footer windows only, zero full shard downloads)
- **Aggregate measured wire throughput:** 41,475 B/s (6,385,404 bytes / 153.959s across all 50 range probes)
- **Required basin `PleIAs/SYNTH`:** VERIFIED

All numbers below come from an actual live run of:

```bash
python3 scripts/hf_omni_catalog.py --verify-basins --rows 2 --workers 6
```

## Zero-Download Streaming Architecture

`scripts/hf_omni_catalog.py` is pure Python standard library (no pip dependencies, no tokens,
no local dataset files). Every basin is probed through two independent HTTP paths:

1. **Parquet HTTP Range reads** — resolves the shard URL through
   `https://datasets-server.huggingface.co/parquet?dataset=<id>`, then issues
   `Range: bytes=0-65535` (header) and `Range: bytes=<size-65536>-<size-1>` (footer).
   Both must carry the Parquet magic `PAR1`; the measured throughput is the sum of the
   two HTTP responses divided by wall time. The full shard is never downloaded.
2. **Decoded row streaming** — `datasets-server /rows` pages are decoded live and passed
   through the basin's schema-aware extractor (plain fields, OpenAI `messages`, ShareGPT
   `conversations`, Cauldron/FineVision `texts`, `natural_reasoning` `responses`).

A basin only enters the catalog if both paths succeed with non-empty text. Dead, gated, or
renamed-out datasets are never included.

## `PleIAs/SYNTH` verification proof

```text
dataset       : PleIAs/SYNTH
config/split  : default / train
shards        : 7 parquet files, probed 0000.parquet
shard size    : 472,170,367 bytes
range probe   : 131,072 bytes in 0.919s = 142,618 B/s
parquet magic : header=PAR1 footer=PAR1
rows decoded  : 2 rows, 8,122 chars (total split rows: 1,089,584)
preview       : Wie genau interagieren die Wärmegradienten zwischen dem kalten nordwestlichen Wintermonsun und dem warmen Sommerwind mit der Topographie der japanischen Inseln,
parquet url   : https://huggingface.co/datasets/PleIAs/SYNTH/resolve/refs%2Fconvert%2Fparquet/default/partial-train/0000.parquet
```

The extractor reads `query` + `synthetic_reasoning` + `synthetic_answer`, which yields
the seed query, the reasoning trace, and the final synthetic answer as one training sample.

## Verified Basins by Domain (measured live)

Throughput is the measured header+footer Range probe rate for that basin's first shard.
Weights are the default curriculum mixing weights used by `Basin.weight`; quality is a
0-1 freshness/verification factor (all live-verified basins start at 1.0).

### `alignment` (3 basins)

| Dataset | Config | Split | Weight | Quality | Rows | Chars | Wire B/s |
|---|---|---|---:|---:|---:|---:|---:|
| `HuggingFaceTB/smoltalk` | `all` | `train` | 1.20 | 1.00 | 2 | 1,550 | 93,344 |
| `HuggingFaceH4/ultrachat_200k` | `default` | `train_sft` | 1.10 | 1.00 | 2 | 9,918 | 4,160 |
| `HuggingFaceH4/ultrafeedback_binarized` | `default` | `train_prefs` | 1.10 | 1.00 | 2 | 2,186 | 4,044 |

### `code_agentic` (6 basins)

| Dataset | Config | Split | Weight | Quality | Rows | Chars | Wire B/s |
|---|---|---|---:|---:|---:|---:|---:|
| `open-r1/codeforces-cots` | `solutions` | `train` | 1.30 | 1.00 | 2 | 27,026 | 155,760 |
| `SWE-Gym/SWE-Gym` | `default` | `train` | 1.20 | 1.00 | 2 | 7,092 | 194,238 |
| `SWE-bench/SWE-smith` | `default` | `train` | 1.20 | 1.00 | 2 | 7,486 | 110,264 |
| `codeparrot/codeparrot-clean` | `default` | `train` | 1.20 | 1.00 | 2 | 5,152 | 85,394 |
| `SWE-bench/SWE-bench` | `default` | `test` | 1.10 | 1.00 | 2 | 19,960 | 152,998 |
| `openai/openai_humaneval` | `openai_humaneval` | `test` | 0.90 | 1.00 | 2 | 1,529 | 59,034 |

### `knowledge_eval` (3 basins)

| Dataset | Config | Split | Weight | Quality | Rows | Chars | Wire B/s |
|---|---|---|---:|---:|---:|---:|---:|
| `Salesforce/wikitext` | `wikitext-103-raw-v1` | `test` | 0.90 | 1.00 | 2 | 21 | 95,306 |
| `allenai/ai2_arc` | `ARC-Challenge` | `train` | 0.90 | 1.00 | 2 | 199 | 80,493 |
| `cais/mmlu` | `abstract_algebra` | `test` | 0.80 | 1.00 | 2 | 148 | 13,620 |

### `math_reasoning` (14 basins)

| Dataset | Config | Split | Weight | Quality | Rows | Chars | Wire B/s |
|---|---|---|---:|---:|---:|---:|---:|
| `open-r1/OpenR1-Math-220k` | `default` | `train` | 1.50 | 1.00 | 2 | 3,514 | 140,680 |
| `project-numina/NuminaMath-1.5` | `default` | `train` | 1.50 | 1.00 | 2 | 2,926 | 131,327 |
| `project-numina/NuminaMath-CoT` | `default` | `train` | 1.50 | 1.00 | 2 | 1,147 | 136,585 |
| `agentica-org/DeepScaleR-Preview-Dataset` | `default` | `train` | 1.40 | 1.00 | 2 | 2,899 | 155,694 |
| `nvidia/OpenMathInstruct-2` | `default` | `train_1M` | 1.40 | 1.00 | 2 | 1,947 | 105,790 |
| `nvidia/OpenMathReasoning` | `default` | `cot` | 1.40 | 1.00 | 2 | 64,352 | 93,277 |
| `TIGER-Lab/WebInstruct-verified` | `default` | `train` | 1.30 | 1.00 | 2 | 535 | 100,469 |
| `open-r1/OpenR1-Math-Raw` | `default` | `train` | 1.30 | 1.00 | 2 | 2,912 | 127,525 |
| `TIGER-Lab/MathInstruct` | `default` | `train` | 1.20 | 1.00 | 2 | 645 | 66,224 |
| `TIGER-Lab/WebInstructSub` | `default` | `train` | 1.20 | 1.00 | 2 | 2,717 | 107,000 |
| `microsoft/orca-math-word-problems-200k` | `default` | `train` | 1.20 | 1.00 | 2 | 766 | 80,053 |
| `meta-math/MetaMathQA` | `default` | `train` | 1.10 | 1.00 | 2 | 1,075 | 105,727 |
| `openai/gsm8k` | `main` | `train` | 1.10 | 1.00 | 2 | 514 | 99,172 |
| `HuggingFaceH4/MATH-500` | `default` | `test` | 0.90 | 1.00 | 2 | 1,594 | 106,408 |

### `multimodal` (5 basins)

| Dataset | Config | Split | Weight | Quality | Rows | Chars | Wire B/s |
|---|---|---|---:|---:|---:|---:|---:|
| `PleIAs/SYNTH-OCR` | `default` | `train` | 1.20 | 1.00 | 2 | 5,851 | 92,658 |
| `HuggingFaceM4/FineVision` | `CoSyn_400k_chart` | `train` | 1.10 | 1.00 | 2 | 5,184 | 101,965 |
| `HuggingFaceM4/the_cauldron` | `ai2d` | `train` | 1.10 | 1.00 | 2 | 2,292 | 78,413 |
| `lmms-lab/LLaVA-OneVision-Data` | `CLEVR-Math(MathV360K)` | `train` | 1.00 | 1.00 | 2 | 338 | 94,179 |
| `openslr/librispeech_asr` | `all` | `train.clean.100` | 1.00 | 1.00 | 2 | 392 | 168,096 |

### `reasoning_cot` (4 basins)

| Dataset | Config | Split | Weight | Quality | Rows | Chars | Wire B/s |
|---|---|---|---:|---:|---:|---:|---:|
| `bespokelabs/Bespoke-Stratos-17k` | `default` | `train` | 1.50 | 1.00 | 2 | 20,172 | 66,482 |
| `open-thoughts/OpenThoughts-114k` | `default` | `train` | 1.50 | 1.00 | 2 | 42,378 | 108,977 |
| `Magpie-Align/Magpie-Reasoning-V2-250K-CoT-Deepseek-R1-Llama-70B` | `default` | `train` | 1.40 | 1.00 | 2 | 11,131 | 85,735 |
| `Magpie-Align/Magpie-Pro-300K-Filtered` | `default` | `train` | 1.20 | 1.00 | 2 | 6,130 | 93,887 |

### `reasoning_rl` (1 basins)

| Dataset | Config | Split | Weight | Quality | Rows | Chars | Wire B/s |
|---|---|---|---:|---:|---:|---:|---:|
| `facebook/natural_reasoning` | `default` | `train` | 1.30 | 1.00 | 2 | 7,746 | 139,088 |

### `stem` (3 basins)

| Dataset | Config | Split | Weight | Quality | Rows | Chars | Wire B/s |
|---|---|---|---:|---:|---:|---:|---:|
| `HuggingFaceTB/finemath` | `finemath-3plus` | `train` | 1.30 | 1.00 | 2 | 5,709 | 111,100 |
| `open-web-math/open-web-math` | `default` | `train` | 1.30 | 1.00 | 2 | 9,098 | 114,048 |
| `nvidia/OpenScience` | `OS-Q2.5-32B-10` | `train` | 1.20 | 1.00 | 2 | 13,191 | 68,881 |

### `synthetic_reasoning` (1 basins)

| Dataset | Config | Split | Weight | Quality | Rows | Chars | Wire B/s |
|---|---|---|---:|---:|---:|---:|---:|
| `PleIAs/SYNTH` | `default` | `train` | 1.60 | 1.00 | 2 | 8,122 | 142,618 |

### `tool_use` (2 basins)

| Dataset | Config | Split | Weight | Quality | Rows | Chars | Wire B/s |
|---|---|---|---:|---:|---:|---:|---:|
| `NousResearch/hermes-function-calling-v1` | `func_calling_singleturn` | `train` | 1.20 | 1.00 | 2 | 7,628 | 4,084 |
| `glaiveai/glaive-function-calling-v2` | `default` | `train` | 1.20 | 1.00 | 2 | 2,764 | 149,155 |

### `web_pretrain` (8 basins)

| Dataset | Config | Split | Weight | Quality | Rows | Chars | Wire B/s |
|---|---|---|---:|---:|---:|---:|---:|
| `HuggingFaceFW/fineweb-edu` | `default` | `train` | 1.50 | 1.00 | 2 | 4,671 | 97,800 |
| `HuggingFaceFW/fineweb-2` | `deu_Latn` | `train` | 1.20 | 1.00 | 2 | 3,073 | 106,208 |
| `HuggingFaceTB/smollm-corpus` | `cosmopedia-v2` | `train` | 1.20 | 1.00 | 2 | 8,180 | 103,498 |
| `mlfoundations/dclm-baseline-1.0` | `default` | `train` | 1.20 | 1.00 | 2 | 7,620 | 170,270 |
| `HuggingFaceFW/finepdfs` | `eng_Latn` | `train` | 1.10 | 1.00 | 2 | 11,674 | 169,786 |
| `HuggingFaceTB/cosmopedia` | `auto_math_text` | `train` | 1.10 | 1.00 | 2 | 13,763 | 155,858 |
| `DKYoon/SlimPajama-6B` | `default` | `train` | 1.00 | 1.00 | 2 | 4,994 | 74,638 |
| `allenai/c4` | `en` | `train` | 1.00 | 1.00 | 2 | 2,375 | 96,831 |

## Parquet Shard URLs and Sizes

Exact `datasets-server` Parquet URLs probed live (first shard of each config/split).

| Dataset | Config / Split | Parquet URL | Shard bytes | Files in split |
|---|---|---|---:|---:|
| `agentica-org/DeepScaleR-Preview-Dataset` | `default` / `train` | `https://huggingface.co/datasets/agentica-org/DeepScaleR-Preview-Dataset/resolve/refs%2Fconvert%2Fparquet/default/train/0000.parquet` | 10,157,907 | 1 |
| `allenai/ai2_arc` | `ARC-Challenge` / `train` | `https://huggingface.co/datasets/allenai/ai2_arc/resolve/refs%2Fconvert%2Fparquet/ARC-Challenge/train/0000.parquet` | 189,909 | 1 |
| `allenai/c4` | `en` / `train` | `https://huggingface.co/datasets/allenai/c4/resolve/refs%2Fconvert%2Fparquet/en/partial-train/0000.parquet` | 308,258,175 | 10 |
| `bespokelabs/Bespoke-Stratos-17k` | `default` / `train` | `https://huggingface.co/datasets/bespokelabs/Bespoke-Stratos-17k/resolve/refs%2Fconvert%2Fparquet/default/train/0000.parquet` | 125,307,344 | 1 |
| `cais/mmlu` | `abstract_algebra` / `test` | `https://huggingface.co/datasets/cais/mmlu/resolve/refs%2Fconvert%2Fparquet/abstract_algebra/test/0000.parquet` | 9,964 | 1 |
| `codeparrot/codeparrot-clean` | `default` / `train` | `https://huggingface.co/datasets/codeparrot/codeparrot-clean/resolve/refs%2Fconvert%2Fparquet/default/partial-train/0000.parquet` | 186,107,504 | 10 |
| `DKYoon/SlimPajama-6B` | `default` / `train` | `https://huggingface.co/datasets/DKYoon/SlimPajama-6B/resolve/refs%2Fconvert%2Fparquet/default/train/0000.parquet` | 292,286,056 | 48 |
| `facebook/natural_reasoning` | `default` / `train` | `https://huggingface.co/datasets/facebook/natural_reasoning/resolve/refs%2Fconvert%2Fparquet/default/train/0000.parquet` | 238,207,177 | 9 |
| `glaiveai/glaive-function-calling-v2` | `default` / `train` | `https://huggingface.co/datasets/glaiveai/glaive-function-calling-v2/resolve/refs%2Fconvert%2Fparquet/default/train/0000.parquet` | 95,504,254 | 1 |
| `HuggingFaceFW/finepdfs` | `eng_Latn` / `train` | `https://huggingface.co/datasets/HuggingFaceFW/finepdfs/resolve/refs%2Fconvert%2Fparquet/eng_Latn/train/0000.parquet` | 4,833,972,460 | 579 |
| `HuggingFaceFW/fineweb-2` | `deu_Latn` / `train` | `https://huggingface.co/datasets/HuggingFaceFW/fineweb-2/resolve/refs%2Fconvert%2Fparquet/deu_Latn/train/0000.parquet` | 4,845,556,135 | 181 |
| `HuggingFaceFW/fineweb-edu` | `default` / `train` | `https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/resolve/refs%2Fconvert%2Fparquet/default/train/0000.parquet` | 2,369,456,837 | 2410 |
| `HuggingFaceH4/MATH-500` | `default` / `test` | `https://huggingface.co/datasets/HuggingFaceH4/MATH-500/resolve/refs%2Fconvert%2Fparquet/default/test/0000.parquet` | 208,262 | 1 |
| `HuggingFaceH4/ultrachat_200k` | `default` / `train_sft` | `https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k/resolve/refs%2Fconvert%2Fparquet/default/train_sft/0000.parquet` | 243,999,189 | 3 |
| `HuggingFaceH4/ultrafeedback_binarized` | `default` / `train_prefs` | `https://huggingface.co/datasets/HuggingFaceH4/ultrafeedback_binarized/resolve/refs%2Fconvert%2Fparquet/default/train_prefs/0000.parquet` | 225,891,836 | 1 |
| `HuggingFaceM4/FineVision` | `CoSyn_400k_chart` / `train` | `https://huggingface.co/datasets/HuggingFaceM4/FineVision/resolve/refs%2Fconvert%2Fparquet/CoSyn_400k_chart/train/0000.parquet` | 487,706,838 | 52 |
| `HuggingFaceM4/the_cauldron` | `ai2d` / `train` | `https://huggingface.co/datasets/HuggingFaceM4/the_cauldron/resolve/refs%2Fconvert%2Fparquet/ai2d/train/0000.parquet` | 438,136,609 | 1 |
| `HuggingFaceTB/cosmopedia` | `auto_math_text` / `train` | `https://huggingface.co/datasets/HuggingFaceTB/cosmopedia/resolve/refs%2Fconvert%2Fparquet/auto_math_text/train/0000.parquet` | 248,133,641 | 18 |
| `HuggingFaceTB/finemath` | `finemath-3plus` / `train` | `https://huggingface.co/datasets/HuggingFaceTB/finemath/resolve/refs%2Fconvert%2Fparquet/finemath-3plus/train/0000.parquet` | 507,607,173 | 128 |
| `HuggingFaceTB/smollm-corpus` | `cosmopedia-v2` / `train` | `https://huggingface.co/datasets/HuggingFaceTB/smollm-corpus/resolve/refs%2Fconvert%2Fparquet/cosmopedia-v2/train/0000.parquet` | 1,174,424,341 | 104 |
| `HuggingFaceTB/smoltalk` | `all` / `train` | `https://huggingface.co/datasets/HuggingFaceTB/smoltalk/resolve/refs%2Fconvert%2Fparquet/all/train/0000.parquet` | 222,842,864 | 9 |
| `lmms-lab/LLaVA-OneVision-Data` | `CLEVR-Math(MathV360K)` / `train` | `https://huggingface.co/datasets/lmms-lab/LLaVA-OneVision-Data/resolve/refs%2Fconvert%2Fparquet/CLEVR-Math(MathV360K)/train/0000.parquet` | 150,042,733 | 2 |
| `Magpie-Align/Magpie-Pro-300K-Filtered` | `default` / `train` | `https://huggingface.co/datasets/Magpie-Align/Magpie-Pro-300K-Filtered/resolve/refs%2Fconvert%2Fparquet/default/train/0000.parquet` | 187,600,397 | 3 |
| `Magpie-Align/Magpie-Reasoning-V2-250K-CoT-Deepseek-R1-Llama-70B` | `default` / `train` | `https://huggingface.co/datasets/Magpie-Align/Magpie-Reasoning-V2-250K-CoT-Deepseek-R1-Llama-70B/resolve/refs%2Fconvert%2Fparquet/default/train/0000.parquet` | 166,560,657 | 9 |
| `meta-math/MetaMathQA` | `default` / `train` | `https://huggingface.co/datasets/meta-math/MetaMathQA/resolve/refs%2Fconvert%2Fparquet/default/train/0000.parquet` | 185,580,808 | 1 |
| `microsoft/orca-math-word-problems-200k` | `default` / `train` | `https://huggingface.co/datasets/microsoft/orca-math-word-problems-200k/resolve/refs%2Fconvert%2Fparquet/default/train/0000.parquet` | 84,248,748 | 1 |
| `mlfoundations/dclm-baseline-1.0` | `default` / `train` | `https://huggingface.co/datasets/mlfoundations/dclm-baseline-1.0/resolve/refs%2Fconvert%2Fparquet/default/partial-train/0000.parquet` | 300,364,636 | 10 |
| `NousResearch/hermes-function-calling-v1` | `func_calling_singleturn` / `train` | `https://huggingface.co/datasets/NousResearch/hermes-function-calling-v1/resolve/refs%2Fconvert%2Fparquet/func_calling_singleturn/train/0000.parquet` | 6,701,049 | 1 |
| `nvidia/OpenMathInstruct-2` | `default` / `train_1M` | `https://huggingface.co/datasets/nvidia/OpenMathInstruct-2/resolve/refs%2Fconvert%2Fparquet/default/train_1M/0000.parquet` | 212,931,526 | 3 |
| `nvidia/OpenMathReasoning` | `default` / `cot` | `https://huggingface.co/datasets/nvidia/OpenMathReasoning/resolve/refs%2Fconvert%2Fparquet/default/cot/0000.parquet` | 220,414,147 | 144 |
| `nvidia/OpenScience` | `OS-Q2.5-32B-10` / `train` | `https://huggingface.co/datasets/nvidia/OpenScience/resolve/refs%2Fconvert%2Fparquet/OS-Q2.5-32B-10/partial-train/0000.parquet` | 238,892,865 | 10 |
| `open-r1/codeforces-cots` | `solutions` / `train` | `https://huggingface.co/datasets/open-r1/codeforces-cots/resolve/refs%2Fconvert%2Fparquet/solutions/train/0000.parquet` | 173,613,880 | 10 |
| `open-r1/OpenR1-Math-220k` | `default` / `train` | `https://huggingface.co/datasets/open-r1/OpenR1-Math-220k/resolve/refs%2Fconvert%2Fparquet/default/train/0000.parquet` | 213,636,225 | 10 |
| `open-r1/OpenR1-Math-Raw` | `default` / `train` | `https://huggingface.co/datasets/open-r1/OpenR1-Math-Raw/resolve/refs%2Fconvert%2Fparquet/default/train/0000.parquet` | 348,876,414 | 39 |
| `open-thoughts/OpenThoughts-114k` | `default` / `train` | `https://huggingface.co/datasets/open-thoughts/OpenThoughts-114k/resolve/refs%2Fconvert%2Fparquet/default/train/0000.parquet` | 250,112,845 | 6 |
| `open-web-math/open-web-math` | `default` / `train` | `https://huggingface.co/datasets/open-web-math/open-web-math/resolve/refs%2Fconvert%2Fparquet/default/train/0000.parquet` | 236,268,485 | 114 |
| `openai/gsm8k` | `main` / `train` | `https://huggingface.co/datasets/openai/gsm8k/resolve/refs%2Fconvert%2Fparquet/main/train/0000.parquet` | 2,306,545 | 1 |
| `openai/openai_humaneval` | `openai_humaneval` / `test` | `https://huggingface.co/datasets/openai/openai_humaneval/resolve/refs%2Fconvert%2Fparquet/openai_humaneval/test/0000.parquet` | 83,920 | 1 |
| `openslr/librispeech_asr` | `all` / `train.clean.100` | `https://huggingface.co/datasets/openslr/librispeech_asr/resolve/refs%2Fconvert%2Fparquet/all/train.clean.100/0000.parquet` | 469,629,285 | 14 |
| `PleIAs/SYNTH` | `default` / `train` | `https://huggingface.co/datasets/PleIAs/SYNTH/resolve/refs%2Fconvert%2Fparquet/default/partial-train/0000.parquet` | 472,170,367 | 7 |
| `PleIAs/SYNTH-OCR` | `default` / `train` | `https://huggingface.co/datasets/PleIAs/SYNTH-OCR/resolve/refs%2Fconvert%2Fparquet/default/train/0000.parquet` | 383,938,864 | 105 |
| `project-numina/NuminaMath-1.5` | `default` / `train` | `https://huggingface.co/datasets/project-numina/NuminaMath-1.5/resolve/refs%2Fconvert%2Fparquet/default/train/0000.parquet` | 195,064,200 | 3 |
| `project-numina/NuminaMath-CoT` | `default` / `train` | `https://huggingface.co/datasets/project-numina/NuminaMath-CoT/resolve/refs%2Fconvert%2Fparquet/default/train/0000.parquet` | 246,635,854 | 5 |
| `Salesforce/wikitext` | `wikitext-103-raw-v1` / `test` | `https://huggingface.co/datasets/Salesforce/wikitext/resolve/refs%2Fconvert%2Fparquet/wikitext-103-raw-v1/test/0000.parquet` | 732,610 | 1 |
| `SWE-bench/SWE-bench` | `default` / `test` | `https://huggingface.co/datasets/SWE-bench/SWE-bench/resolve/refs%2Fconvert%2Fparquet/default/test/0000.parquet` | 33,293,897 | 1 |
| `SWE-bench/SWE-smith` | `default` / `train` | `https://huggingface.co/datasets/SWE-bench/SWE-smith/resolve/refs%2Fconvert%2Fparquet/default/train/0000.parquet` | 7,879,557 | 11 |
| `SWE-Gym/SWE-Gym` | `default` / `train` | `https://huggingface.co/datasets/SWE-Gym/SWE-Gym/resolve/refs%2Fconvert%2Fparquet/default/train/0000.parquet` | 43,644,473 | 1 |
| `TIGER-Lab/MathInstruct` | `default` / `train` | `https://huggingface.co/datasets/TIGER-Lab/MathInstruct/resolve/refs%2Fconvert%2Fparquet/default/train/0000.parquet` | 98,118,592 | 1 |
| `TIGER-Lab/WebInstruct-verified` | `default` / `train` | `https://huggingface.co/datasets/TIGER-Lab/WebInstruct-verified/resolve/refs%2Fconvert%2Fparquet/default/train/0000.parquet` | 43,775,058 | 1 |
| `TIGER-Lab/WebInstructSub` | `default` / `train` | `https://huggingface.co/datasets/TIGER-Lab/WebInstructSub/resolve/refs%2Fconvert%2Fparquet/default/train/0000.parquet` | 138,656,648 | 13 |

## Column Schemas and Extractors

Columns are the live schema returned by `datasets-server /rows`. Extractor fields:
`text_fields` are concatenated verbatim; `messages` / `conversations` are rendered as
`role: content` blocks; `texts` renders Cauldron/FineVision user+assistant turns;
`responses` renders `natural_reasoning` model responses.

| Dataset | Extractor | Live columns |
|---|---|---|
| `agentica-org/DeepScaleR-Preview-Dataset` | text_fields=`problem, solution` | `answer`, `problem`, `solution` |
| `allenai/ai2_arc` | text_fields=`question` | `answerKey`, `choices`, `id`, `question` |
| `allenai/c4` | text_fields=`text` | `text`, `timestamp`, `url` |
| `bespokelabs/Bespoke-Stratos-17k` | conversations | `conversations`, `system` |
| `cais/mmlu` | text_fields=`question` | `answer`, `choices`, `question`, `subject` |
| `codeparrot/codeparrot-clean` | text_fields=`content` | `alpha_frac`, `autogenerated`, `content`, `copies`, `hash`, `license`, `line_max`, `line_mean`, `path`, `repo_name`, `size` |
| `DKYoon/SlimPajama-6B` | text_fields=`text` | `__index_level_0__`, `meta`, `text` |
| `facebook/natural_reasoning` | text_fields=`question, reference_answer` + responses | `question`, `reference_answer`, `responses` |
| `glaiveai/glaive-function-calling-v2` | text_fields=`system, chat` | `chat`, `system` |
| `HuggingFaceFW/finepdfs` | text_fields=`text` | `date`, `dclm_scores`, `dump`, `duplicate_count`, `extractor`, `file_path`, `full_doc_lid`, `full_doc_lid_score`, `fw_edu_scores`, `fw_edu_v2_scores`, `id`, `is_truncated`, `language`, `minhash_cluster_size`, `ocr_quality_scores`, `offset`, `page_average_lid`, `page_average_lid_score`, `page_ends`, `per_page_languages`, `text`, `token_count`, `url` |
| `HuggingFaceFW/fineweb-2` | text_fields=`text` | `date`, `dump`, `file_path`, `id`, `language`, `language_score`, `language_script`, `minhash_cluster_size`, `text`, `top_langs`, `url` |
| `HuggingFaceFW/fineweb-edu` | text_fields=`text` | `date`, `dump`, `file_path`, `id`, `int_score`, `language`, `language_score`, `score`, `text`, `token_count`, `url` |
| `HuggingFaceH4/MATH-500` | text_fields=`problem, solution` | `answer`, `level`, `problem`, `solution`, `subject`, `unique_id` |
| `HuggingFaceH4/ultrachat_200k` | messages | `messages`, `prompt`, `prompt_id` |
| `HuggingFaceH4/ultrafeedback_binarized` | messages | `chosen`, `messages`, `prompt`, `prompt_id`, `rejected`, `score_chosen`, `score_rejected` |
| `HuggingFaceM4/FineVision` | texts | `formatting_min`, `formatting_ratings`, `image_correspondence_min`, `image_correspondence_ratings`, `images`, `relevance_min`, `relevance_ratings`, `source`, `texts`, `visual_dependency_min`, `visual_dependency_ratings` |
| `HuggingFaceM4/the_cauldron` | texts | `images`, `texts` |
| `HuggingFaceTB/cosmopedia` | text_fields=`text` | `audience`, `format`, `prompt`, `seed_data`, `text`, `text_token_length` |
| `HuggingFaceTB/finemath` | text_fields=`text` | `char_count`, `content_mime_type`, `crawl`, `fetch_time`, `int_score`, `language`, `language_score`, `metadata`, `score`, `snapshot_type`, `text`, `token_count`, `url`, `warc_filename`, `warc_record_length`, `warc_record_offset` |
| `HuggingFaceTB/smollm-corpus` | text_fields=`text` | `audience`, `format`, `prompt`, `seed_data`, `text`, `token_length` |
| `HuggingFaceTB/smoltalk` | messages | `messages`, `source` |
| `lmms-lab/LLaVA-OneVision-Data` | conversations | `conversations`, `data_source`, `id`, `image` |
| `Magpie-Align/Magpie-Pro-300K-Filtered` | conversations | `conversations`, `uuid` |
| `Magpie-Align/Magpie-Reasoning-V2-250K-CoT-Deepseek-R1-Llama-70B` | text_fields=`instruction, response` | `conversation_id`, `conversations`, `difficulty`, `difficulty_generator`, `gen_input_configs`, `gen_response_configs`, `input_quality`, `instruction`, `intent`, `knowledge`, `language`, `other_task_category`, `quality_explanation`, `quality_generator`, `response`, `task_category`, `task_category_generator` |
| `meta-math/MetaMathQA` | text_fields=`query, response` | `original_question`, `query`, `response`, `type` |
| `microsoft/orca-math-word-problems-200k` | text_fields=`question, answer` | `answer`, `question` |
| `mlfoundations/dclm-baseline-1.0` | text_fields=`text` | `bff_contained_ngram_count_before_dedupe`, `fasttext_openhermes_reddit_eli5_vs_rw_v2_bigram_200k_train_prob`, `language_id_whole_page_fasttext`, `metadata`, `previous_word_count`, `text`, `url`, `warcinfo` |
| `NousResearch/hermes-function-calling-v1` | conversations | `category`, `conversations`, `id`, `subcategory`, `task`, `tools` |
| `nvidia/OpenMathInstruct-2` | text_fields=`problem, generated_solution` | `expected_answer`, `generated_solution`, `problem`, `problem_source` |
| `nvidia/OpenMathReasoning` | text_fields=`problem, generated_solution` | `expected_answer`, `generated_solution`, `generation_model`, `inference_mode`, `pass_rate_72b_tir`, `problem`, `problem_source`, `problem_type`, `used_in_kaggle` |
| `nvidia/OpenScience` | text_fields=`input, output` | `input`, `output` |
| `open-r1/codeforces-cots` | text_fields=`prompt, generation` | `aliases`, `api_metadata`, `contest_id`, `contest_name`, `contest_start`, `contest_start_year`, `contest_type`, `description`, `editorial`, `examples`, `finish_reason`, `generation`, `id`, `index`, `input_format`, `interaction_format`, `memory_limit`, `messages`, `note`, `output_format`, `prompt`, `time_limit`, `title` |
| `open-r1/OpenR1-Math-220k` | text_fields=`problem, solution, answer` | `answer`, `correctness_count`, `correctness_llama`, `correctness_math_verify`, `finish_reasons`, `generations`, `is_reasoning_complete`, `messages`, `problem`, `problem_type`, `question_type`, `solution`, `source`, `uuid` |
| `open-r1/OpenR1-Math-Raw` | text_fields=`problem, solution` | `answer`, `correctness`, `generations`, `generations_count`, `problem`, `problem_is_valid`, `problem_type`, `question_type`, `reparsed_answers`, `solution`, `solution_is_valid`, `source`, `synthetic` |
| `open-thoughts/OpenThoughts-114k` | conversations | `conversations`, `system` |
| `open-web-math/open-web-math` | text_fields=`text` | `date`, `metadata`, `text`, `url` |
| `openai/gsm8k` | text_fields=`question, answer` | `answer`, `question` |
| `openai/openai_humaneval` | text_fields=`prompt, canonical_solution` | `canonical_solution`, `entry_point`, `prompt`, `task_id`, `test` |
| `openslr/librispeech_asr` | text_fields=`text` | `audio`, `chapter_id`, `file`, `id`, `speaker_id`, `text` |
| `PleIAs/SYNTH` | text_fields=`query, synthetic_reasoning, synthetic_answer` | `additional_seed_url`, `constraints`, `exercise`, `language`, `model`, `query`, `query_seed_text`, `query_seed_url`, `script`, `seed_license`, `synth_id`, `synthetic_answer`, `synthetic_reasoning`, `words` |
| `PleIAs/SYNTH-OCR` | text_fields=`text` | `document_type`, `ground_truth`, `image`, `language`, `lines`, `metadata`, `page_id`, `script`, `text`, `year` |
| `project-numina/NuminaMath-1.5` | text_fields=`problem, solution, answer` | `answer`, `problem`, `problem_is_valid`, `problem_type`, `question_type`, `solution`, `solution_is_valid`, `source`, `synthetic` |
| `project-numina/NuminaMath-CoT` | text_fields=`problem, solution` | `messages`, `problem`, `solution`, `source` |
| `Salesforce/wikitext` | text_fields=`text` | `text` |
| `SWE-bench/SWE-bench` | text_fields=`problem_statement, patch` | `FAIL_TO_PASS`, `PASS_TO_PASS`, `base_commit`, `created_at`, `difficulty`, `environment_setup_commit`, `eval_script`, `eval_type`, `hints_text`, `image`, `instance_id`, `log_parser`, `patch`, `problem_statement`, `repo`, `test_patch`, `version` |
| `SWE-bench/SWE-smith` | text_fields=`problem_statement, patch` | `FAIL_TO_PASS`, `PASS_TO_PASS`, `image_name`, `instance_id`, `patch`, `problem_statement`, `repo` |
| `SWE-Gym/SWE-Gym` | text_fields=`problem_statement, patch` | `FAIL_TO_PASS`, `PASS_TO_PASS`, `base_commit`, `created_at`, `hints_text`, `instance_id`, `patch`, `problem_statement`, `repo`, `test_patch`, `version` |
| `TIGER-Lab/MathInstruct` | text_fields=`instruction, output` | `instruction`, `output`, `source` |
| `TIGER-Lab/WebInstruct-verified` | text_fields=`question, answer` | `answer`, `answer_type`, `category`, `difficulty`, `id`, `question` |
| `TIGER-Lab/WebInstructSub` | text_fields=`question, answer` | `answer`, `index`, `orig_answer`, `orig_question`, `question`, `source` |

## Excluded Datasets (and why)

These commonly requested datasets were probed live and deliberately excluded so that
every ID in the registry is guaranteed open, non-gated, and streamable:

- `bigcode/starcoderdata`, `bigcode/the-stack`, `bigcode/the-stack-dedup`, `bigcode/the-stack-smol` — gated (`gated: true`), cannot stream without a token.
- `HuggingFaceFW/fineweb` — datasets-server Parquet index exceeds the 10 MB API response cap; use `HuggingFaceFW/fineweb-edu` (verified) instead.
- `open-thoughts/OpenThoughts2-1M`, `nvidia/OpenCodeReasoning`, `nvidia/OpenCodeReasoning-2`, `facebook/voxpopuli`, `liuhaotian/LLaVA-Instruct-150K`, `HuggingFaceFW/finephrase` — `/rows` returns HTTP 422/501 on the default split (dataset-server conversion limits); no substitute shard was verified, so they are not listed.
- `AI-MO/NuminaMath-CoT` — renamed; canonical ID is `project-numina/NuminaMath-CoT` (verified above).
- `allenai/dolma`, `cerebras/SlimPajama-627B`, `togethercomputer/RedPajama-Data-1T-Sample`, `nvidia/OpenWebMath`, `HuggingFaceFW/blogposts`, `HuggingFaceFW/infiniweb`, `HuggingFaceFW/fineweb-pro` — metadata returns HTTP 401 (not publicly readable/renamed); excluded.
- `HuggingFaceFW/finehq` — HTTP 401; excluded.

## CLI Reference

```bash
# List the full verified registry with domains and weights
python3 scripts/hf_omni_catalog.py --list

# Live-verify every basin (Parquet range bytes + decoded rows, zero disk writes)
python3 scripts/hf_omni_catalog.py --verify-basins

# Write a machine-readable verification report
python3 scripts/hf_omni_catalog.py --verify-basins --json /tmp/hf_omni_report.json

# Stream extracted training text from one basin
python3 scripts/hf_omni_catalog.py --basin PleIAs/SYNTH --rows 8 --text-only

# Verify a single domain, e.g. all math basins
python3 scripts/hf_omni_catalog.py --verify-basins --domain math_reasoning
```

## Notes

- No versioned filenames, symbols, or tags are used anywhere in this catalog; all IDs are
  timeless and all weights are overridable registry data, not code constants.
- No tokens, credentials, or secrets are stored or required: every request is anonymous.
- The catalog performs HTTP Range reads only against shards plus small JSON row pages;
  it never writes Parquet files to disk and never downloads a full shard.
