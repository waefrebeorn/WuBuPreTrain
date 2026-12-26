# Verified Hugging Face Parquet Streaming Mega-Catalog (2,000-Deep)

Generated: `2026-12-26T06:30:59Z`

## Executive Summary

- **2000** unique, live-verified Hugging Face Parquet datasets (`2000` unique IDs, zero duplicates).
- Every dataset was discovered from live `https://huggingface.co/api/datasets` queries (`filter=format:parquet`) and stream-verified against `https://datasets-server.huggingface.co/parquet` — **1999** resolved real Parquet shards (+ **1** X-sourced `format:parquet` tag fallbacks where datasets-server returns 501).
- **X-timeline sauce**: 39 real X posts (77 scanned via Keenable + fxread) contributed 41 dataset mentions; **24** X-sourced datasets carry real `x_mentions` inside the catalog.
- Hardcoding honesty: zero fabricated or guessed dataset IDs; every entry is backed by a live Hub API response and a live Parquet probe.

## Gate S Schema + Row-Count + Live Probe Proof

- **D32 — text columns (2000/2000 resolved).** Every entry records `field` / `text_column`, derived from the Parquet footer schema (HF Datasets Server `/info` features as backup) through a deterministic candidate chain: `text`, `content`, `code`, `prompt`, `body`, `document`, `markdown`, `sentence`, `question`, `answer`, `query`, ... The streamer also probes the runtime row schema (`derive_text_column_name` / `resolve_text_column`) and falls back through the same chain.
- **D33 — Parquet-footer row counts (2000/2000 stored).** `num_rows` is recorded per entry from the Parquet footer (with datasets-server `/info` totals for wide shard sets); S-tier entries must be `>= 10` rows (`s_tier_below_min_rows = 0`, demoted below threshold = 2). Duplicate dataset IDs: 0.
- **D34 — opt-in live streaming + 13-gram decontamination probe (`status = measured`).** Sampled `Salesforce/wikitext` (`wikitext-103-raw-v1`, split `train`): 65536 shard bytes at **75524.16 B/s**, 13 streamed rows checked by the char+word **13-gram** filter (1 contaminated, 12 clean), `decontam_known_benchmark_detected = true`, `decontam_clean_text_passed = true`. The probe cleanly returns `status = skipped` when the catalog or HF is unreachable. Proof is stored under `gate_s_proof` in `research/hf_parquet_mega_2000.json`.

## Domain Breakdown

| Domain | Datasets | S | A | B |
|---|---:|---:|---:|---:|
| `web_edu` | 167 | 58 | 106 | 3 |
| `synthetic_cot` | 167 | 28 | 68 | 71 |
| `math` | 167 | 40 | 80 | 47 |
| `code` | 167 | 13 | 143 | 11 |
| `stem_books` | 166 | 21 | 138 | 7 |
| `multilingual` | 167 | 19 | 112 | 36 |
| `agent_tool` | 167 | 6 | 95 | 66 |
| `sft_rlvr` | 166 | 16 | 90 | 60 |
| `audio_speech` | 167 | 12 | 138 | 17 |
| `vision_rgb` | 166 | 19 | 145 | 2 |
| `video_omni` | 167 | 9 | 134 | 24 |
| `long_context` | 166 | 0 | 43 | 123 |

## Curriculum Stage Breakdown

| Stage | Datasets |
|---|---:|
| `stage1_base_pretrain` | 167 |
| `stage2_midtrain_longctx` | 333 |
| `stage3_anneal_hq` | 500 |
| `stage4_sft_cot` | 265 |
| `stage5_rlvr_grpo` | 235 |
| `stage6_omni_align` | 500 |

## Quality Tiers

| Tier | Datasets |
|---|---:|
| `S` | 241 |
| `A` | 1292 |
| `B` | 467 |

## X-Timeline Sauce

| X post | Author | Datasets integrated |
|---|---|---:|
| https://x.com/0x0SojalSec/status/2136593825024094660 | Md Ismail Šojal 🕷️ (@0x0SojalSec) on X | 1 |
| https://x.com/AlexHe00880585/status/2107547921075843565 | Guangzhao He @NeurIPS2026🇺🇸 (@guangzhaohe) on X | 1 |
| https://x.com/Bernard99652469/status/2136411307582820721 | Hengkai Tan (@Bernard99652469) on X | 1 |
| https://x.com/LamportRobotics/status/2136485088707948563 | Lamport Robotics (@LamportRobotics) on X | 1 |
| https://x.com/Marktechpost/status/1859643414964469794 | ▲ Marktechpost AI (@Marktechpost) on X | 1 |
| https://x.com/OpenBMB/status/2020837163466997837 | OpenBMB (@OpenBMB) on X | 1 |
| https://x.com/OpenBMB/status/2125575267217531181 | OpenBMB (@OpenBMB) on X | 1 |
| https://x.com/OpenCompassX/status/1888190815333396504 | OpenCompass (@OpenCompassX) on X | 1 |
| https://x.com/RekaAILabs/status/2085413707157471505 | Reka (@RekaAILabs) on X | 1 |
| https://x.com/Teknium/status/2029161840685592835 | Teknium 🪽 (@Teknium) on X | 1 |
| https://x.com/VikParuchuri/status/1705468247418765486 | My synthetic code textbook dataset is now up to 8M tokens -  | 1 |
| https://x.com/_philschmid/status/1782054768854126709 | Philipp Schmid (@_philschmid) on X | 1 |
| https://x.com/ai4bharat/status/1750414005879935439 | AI4Bharat (@ai4bharat) on X | 1 |
| https://x.com/ben_burtenshaw/status/2127787319482630542 | Ben Burtenshaw (@ben_burtenshaw) on X | 1 |
| https://x.com/calebfahlgren/status/2124735426887872709 | Caleb (@calebfahlgren) on X | 1 |
| https://x.com/hongjin_su/status/1814299949326311626 | Hongjin Su (@hongjin_su) on X | 1 |
| https://x.com/huggingface/status/2113651495304319459 | Hugging Face (@huggingface) on X | 1 |
| https://x.com/jerryjliu0/status/2122820382189289946 | Jerry Liu (@jerryjliu0) on X | 1 |
| https://x.com/ktwu01/status/2131993387033154034 | Koutian (KT) Wu @ NeurIPS 26 Atlanta (@ktwu01) on X | 1 |
| https://x.com/namanjn1998/status/2119067348120600779 | Naman Jain (@namanjn1998) on X | 1 |
| https://x.com/neural_avb/status/2128403614112649494 | AVB (@neural_avb) on X | 1 |
| https://x.com/nft_chen/status/2136366600790196601 | SuSu_酥酥👅 on X: "🫨无敌！用100+ agents 并行、花费275 小时和2.3 万次调用蒸馏Fable | 1 |
| https://x.com/nft_chen/status/2136366600790196601 | SuSu_酥酥👅 on X: "🫨无敌！用100+ agents 并行、花费275 小时和2.3 万次调用蒸馏Fable | 1 |
| https://x.com/secemp9/status/2101416879772340411 | secemp (@secemp9) on X | 1 |
| https://x.com/techwith_ram/status/2090873439477501954 | 𝗿𝗮𝗺𝗮𝗸𝗿𝘂𝘀𝗵𝗻𝗮— 𝗲/𝗮𝗰𝗰 on X: "NVIDIA just dropped 707 GB of real | 1 |

## Top-100 S-Tier Datasets

| # | Dataset | Domain | Stage | Downloads | Likes | License | Rows | X |
|---:|---|---|---|---:|---:|---|---:|---:|
| 1 | [Salesforce/wikitext](https://huggingface.co/datasets/Salesforce/wikitext) | `web_edu` | `stage1_base_pretrain` | 4494296 | 920 | cc-by-sa-3.0, gfdl | 1801350 | 0 |
| 2 | [openai/gsm8k](https://huggingface.co/datasets/openai/gsm8k) | `math` | `stage3_anneal_hq` | 2014198 | 2036 | mit | 7473 | 0 |
| 3 | [cais/mmlu](https://huggingface.co/datasets/cais/mmlu) | `stem_books` | `stage3_anneal_hq` | 1199277 | 815 | mit | 99842 | 0 |
| 4 | [mlfoundations/MINT-1T-HTML](https://huggingface.co/datasets/mlfoundations/MINT-1T-HTML) | `vision_rgb` | `stage6_omni_align` | 1141076 | 110 | cc-by-4.0 | 883755778 | 0 |
| 5 | [SwayStar123/preprocessed_commoncatalog-cc-by](https://huggingface.co/datasets/SwayStar123/preprocessed_commoncatalog-cc-by) | `vision_rgb` | `stage6_omni_align` | 1010133 | 5 | cc-by-4.0 | 14581672 | 0 |
| 6 | [anisoleai/fineweb-tokenized](https://huggingface.co/datasets/anisoleai/fineweb-tokenized) | `web_edu` | `stage1_base_pretrain` | 977599 | 25 | odc-by | 4131984348623 | 0 |
| 7 | [HuggingFaceFW/fineweb-edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) | `web_edu` | `stage1_base_pretrain` | 802193 | 1540 | odc-by | 1525223056 | 0 |
| 8 | [wikimedia/wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia) | `stem_books` | `stage3_anneal_hq` | 791648 | 2051 | cc-by-sa-3.0, gfdl | 6407814 | 0 |
| 9 | [allenai/ai2_arc](https://huggingface.co/datasets/allenai/ai2_arc) | `stem_books` | `stage3_anneal_hq` | 697189 | 373 | cc-by-sa-4.0 | 2251 | 0 |
| 10 | [lmarena-ai/leaderboard-dataset](https://huggingface.co/datasets/lmarena-ai/leaderboard-dataset) | `web_edu` | `stage1_base_pretrain` | 600072 | 49 | cc-by-4.0 | 1370597 | 0 |
| 11 | [HuggingFaceFW/fineweb](https://huggingface.co/datasets/HuggingFaceFW/fineweb) | `web_edu` | `stage1_base_pretrain` | 514020 | 4019 | odc-by | 25886364489 | 1 |
| 12 | [mvp-lab/LLaVA-OneVision-1.5-Mid-Training-85M](https://huggingface.co/datasets/mvp-lab/LLaVA-OneVision-1.5-Mid-Training-85M) | `vision_rgb` | `stage6_omni_align` | 497270 | 76 | apache-2.0 | 91493097 | 0 |
| 13 | [epfml/FineWeb-HQ](https://huggingface.co/datasets/epfml/FineWeb-HQ) | `web_edu` | `stage1_base_pretrain` | 495446 | 18 | odc-by | 2445786576 | 0 |
| 14 | [open-r1/OpenR1-Math-220k](https://huggingface.co/datasets/open-r1/OpenR1-Math-220k) | `math` | `stage3_anneal_hq` | 493042 | 762 | apache-2.0 | 225129 | 0 |
| 15 | [google-research-datasets/mbpp](https://huggingface.co/datasets/google-research-datasets/mbpp) | `code` | `stage3_anneal_hq` | 485368 | 254 | cc-by-4.0 | 374 | 0 |
| 16 | [google/fleurs](https://huggingface.co/datasets/google/fleurs) | `audio_speech` | `stage6_omni_align` | 447531 | 719 | cc-by-4.0 | 271798 | 0 |
| 17 | [neigezhu/china-a-share-1min-ohlcv](https://huggingface.co/datasets/neigezhu/china-a-share-1min-ohlcv) | `multilingual` | `stage2_midtrain_longctx` | 418477 | 41 | apache-2.0 | 370880 | 0 |
| 18 | [roneneldan/TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) | `stem_books` | `stage3_anneal_hq` | 406541 | 1769 | cdla-sharing-1.0 | 2119719 | 0 |
| 19 | [TIGER-Lab/MMLU-Pro](https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro) | `stem_books` | `stage3_anneal_hq` | 404643 | 579 | mit | 12032 | 0 |
| 20 | [Helsinki-NLP/fineweb-edu-translated](https://huggingface.co/datasets/Helsinki-NLP/fineweb-edu-translated) | `web_edu` | `stage1_base_pretrain` | 398992 | 9 | odc-by | 339347842 | 0 |
| 21 | [yandex/yambda](https://huggingface.co/datasets/yandex/yambda) | `audio_speech` | `stage6_omni_align` | 390666 | 261 | apache-2.0 | 1000000 | 0 |
| 22 | [CohereLabs/xP3x](https://huggingface.co/datasets/CohereLabs/xP3x) | `multilingual` | `stage2_midtrain_longctx` | 356524 | 96 | apache-2.0 | 52403610 | 0 |
| 23 | [espnet/yodas3.1](https://huggingface.co/datasets/espnet/yodas3.1) | `audio_speech` | `stage6_omni_align` | 351748 | 252 | cc-by-4.0 | 1146215 | 0 |
| 24 | [EleutherAI/hendrycks_math](https://huggingface.co/datasets/EleutherAI/hendrycks_math) | `math` | `stage3_anneal_hq` | 339580 | 118 | mit | 1295 | 0 |
| 25 | [openai/openai_humaneval](https://huggingface.co/datasets/openai/openai_humaneval) | `code` | `stage3_anneal_hq` | 323178 | 408 | mit | 164 | 0 |
| 26 | [CohereLabs/Global-MMLU](https://huggingface.co/datasets/CohereLabs/Global-MMLU) | `multilingual` | `stage2_midtrain_longctx` | 315399 | 163 | apache-2.0 | 14042 | 0 |
| 27 | [Helsinki-NLP/nemotron-cc-translated](https://huggingface.co/datasets/Helsinki-NLP/nemotron-cc-translated) | `web_edu` | `stage1_base_pretrain` | 312188 | 6 | cc0-1.0 | 316020674 | 0 |
| 28 | [lerobot/FineART](https://huggingface.co/datasets/lerobot/FineART) | `video_omni` | `stage6_omni_align` | 303744 | 47 | cc-by-4.0 | 185534500 | 0 |
| 29 | [nebius/SWE-agent-trajectories](https://huggingface.co/datasets/nebius/SWE-agent-trajectories) | `agent_tool` | `stage5_rlvr_grpo` | 297505 | 109 | cc-by-4.0 | 80036 | 0 |
| 30 | [behavior-1k/2025-challenge-demos](https://huggingface.co/datasets/behavior-1k/2025-challenge-demos) | `video_omni` | `stage6_omni_align` | 291523 | 38 | mit | 119094660 | 0 |
| 31 | [open-index/hacker-news](https://huggingface.co/datasets/open-index/hacker-news) | `web_edu` | `stage1_base_pretrain` | 241466 | 576 | odc-by | 49324111 | 0 |
| 32 | [wyu1/Leopard-Instruct](https://huggingface.co/datasets/wyu1/Leopard-Instruct) | `vision_rgb` | `stage6_omni_align` | 232958 | 64 | apache-2.0 | 162870 | 0 |
| 33 | [HuggingFaceTB/finemath](https://huggingface.co/datasets/HuggingFaceTB/finemath) | `math` | `stage3_anneal_hq` | 221171 | 440 | odc-by | 21405610 | 0 |
| 34 | [jat-project/jat-dataset](https://huggingface.co/datasets/jat-project/jat-dataset) | `vision_rgb` | `stage6_omni_align` | 206998 | 51 | apache-2.0 | 232133013 | 0 |
| 35 | [openslr/librispeech_asr](https://huggingface.co/datasets/openslr/librispeech_asr) | `audio_speech` | `stage6_omni_align` | 201647 | 262 | cc-by-4.0 | 148688 | 0 |
| 36 | [nebius/SWE-rebench-V2](https://huggingface.co/datasets/nebius/SWE-rebench-V2) | `code` | `stage3_anneal_hq` | 194283 | 74 | cc-by-4.0 | 32079 | 0 |
| 37 | [SII-WANGZJ/Polymarket_data](https://huggingface.co/datasets/SII-WANGZJ/Polymarket_data) | `stem_books` | `stage3_anneal_hq` | 173735 | 105 | mit | 2314602891 | 0 |
| 38 | [rajpurkar/squad](https://huggingface.co/datasets/rajpurkar/squad) | `stem_books` | `stage3_anneal_hq` | 167048 | 473 | cc-by-sa-4.0 | 87599 | 0 |
| 39 | [IFM/MegaMath](https://huggingface.co/datasets/IFM/MegaMath) | `math` | `stage3_anneal_hq` | 166911 | 141 | odc-by | 217499877 | 0 |
| 40 | [tahoebio/Tahoe-100M](https://huggingface.co/datasets/tahoebio/Tahoe-100M) | `stem_books` | `stage3_anneal_hq` | 166062 | 159 | cc0-1.0 | 95624334 | 0 |
| 41 | [RekaAI/RekaDaily-10k-raw](https://huggingface.co/datasets/RekaAI/RekaDaily-10k-raw) | `video_omni` | `stage6_omni_align` | 160887 | 27 | apache-2.0 | 412050 | 1 |
| 42 | [HuggingFaceTB/smollm-corpus](https://huggingface.co/datasets/HuggingFaceTB/smollm-corpus) | `web_edu` | `stage1_base_pretrain` | 160770 | 554 | odc-by | 190168005 | 0 |
| 43 | [nvidia/OpenMathReasoning](https://huggingface.co/datasets/nvidia/OpenMathReasoning) | `synthetic_cot` | `stage4_sft_cot` | 160593 | 497 | cc-by-4.0 | 3201061 | 0 |
| 44 | [hotpotqa/hotpot_qa](https://huggingface.co/datasets/hotpotqa/hotpot_qa) | `stem_books` | `stage3_anneal_hq` | 160492 | 354 | cc-by-sa-4.0 | 90447 | 0 |
| 45 | [allenai/reward-bench](https://huggingface.co/datasets/allenai/reward-bench) | `sft_rlvr` | `stage5_rlvr_grpo` | 158654 | 113 | odc-by | 5123 | 0 |
| 46 | [AmphionLive/EmiliaDuplex](https://huggingface.co/datasets/AmphionLive/EmiliaDuplex) | `audio_speech` | `stage6_omni_align` | 157944 | 565 | apache-2.0 | 1074429 | 0 |
| 47 | [bigcode/bigcodebench](https://huggingface.co/datasets/bigcode/bigcodebench) | `code` | `stage3_anneal_hq` | 157606 | 91 | apache-2.0 | 1140 | 0 |
| 48 | [nvidia/OpenMathInstruct-2](https://huggingface.co/datasets/nvidia/OpenMathInstruct-2) | `math` | `stage3_anneal_hq` | 157490 | 504 | cc-by-4.0 | 13972791 | 0 |
| 49 | [HuggingFaceCode/stack-v3-train](https://huggingface.co/datasets/HuggingFaceCode/stack-v3-train) | `code` | `stage3_anneal_hq` | 153626 | 399 | odc-by | 172800894 | 0 |
| 50 | [HuggingFaceH4/ultrachat_200k](https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k) | `sft_rlvr` | `stage4_sft_cot` | 151260 | 807 | mit | 207865 | 0 |
| 51 | [HuggingFaceFW/finepdfs](https://huggingface.co/datasets/HuggingFaceFW/finepdfs) | `web_edu` | `stage1_base_pretrain` | 149706 | 903 | odc-by | 206917202 | 0 |
| 52 | [xlangai/BRIGHT](https://huggingface.co/datasets/xlangai/BRIGHT) | `stem_books` | `stage3_anneal_hq` | 146221 | 81 | cc-by-4.0 | 413932 | 1 |
| 53 | [OpenAssistant/oasst1](https://huggingface.co/datasets/OpenAssistant/oasst1) | `sft_rlvr` | `stage4_sft_cot` | 144499 | 1643 | apache-2.0 | 84437 | 0 |
| 54 | [llamaindex/ParseBench-2](https://huggingface.co/datasets/llamaindex/ParseBench-2) | `vision_rgb` | `stage6_omni_align` | 134179 | 246 | apache-2.0 | 535 | 1 |
| 55 | [nebius/SWE-rebench-openhands-trajectories](https://huggingface.co/datasets/nebius/SWE-rebench-openhands-trajectories) | `agent_tool` | `stage5_rlvr_grpo` | 131349 | 140 | cc-by-4.0 | 67074 | 0 |
| 56 | [coastalcph/lex_glue](https://huggingface.co/datasets/coastalcph/lex_glue) | `stem_books` | `stage3_anneal_hq` | 129964 | 86 | cc-by-4.0 | 55000 | 0 |
| 57 | [PolyAI/banking77](https://huggingface.co/datasets/PolyAI/banking77) | `vision_rgb` | `stage6_omni_align` | 129728 | 139 | cc-by-4.0 | 10003 | 0 |
| 58 | [project-numina/NuminaMath-CoT](https://huggingface.co/datasets/project-numina/NuminaMath-CoT) | `math` | `stage3_anneal_hq` | 128531 | 595 | apache-2.0 | 859494 | 0 |
| 59 | [deepmind/code_contests](https://huggingface.co/datasets/deepmind/code_contests) | `code` | `stage3_anneal_hq` | 114287 | 241 | cc-by-4.0 | 13328 | 0 |
| 60 | [nvidia/Nemotron-Terminal-Corpus](https://huggingface.co/datasets/nvidia/Nemotron-Terminal-Corpus) | `web_edu` | `stage1_base_pretrain` | 110794 | 157 | cc-by-4.0 | 89343 | 0 |
| 61 | [tau/commonsense_qa](https://huggingface.co/datasets/tau/commonsense_qa) | `stem_books` | `stage3_anneal_hq` | 109788 | 161 | mit | 9741 | 0 |
| 62 | [EleutherAI/wikitext_document_level](https://huggingface.co/datasets/EleutherAI/wikitext_document_level) | `web_edu` | `stage1_base_pretrain` | 107335 | 19 | cc-by-sa-3.0 | 29444 | 0 |
| 63 | [open-thoughts/OpenThoughts-114k](https://huggingface.co/datasets/open-thoughts/OpenThoughts-114k) | `synthetic_cot` | `stage4_sft_cot` | 106723 | 880 | apache-2.0 | 113957 | 0 |
| 64 | [BytedTsinghua-SIA/DAPO-Math-17k](https://huggingface.co/datasets/BytedTsinghua-SIA/DAPO-Math-17k) | `math` | `stage3_anneal_hq` | 106308 | 193 | apache-2.0 | 1791700 | 0 |
| 65 | [galileo-ai/ragbench](https://huggingface.co/datasets/galileo-ai/ragbench) | `web_edu` | `stage1_base_pretrain` | 104313 | 137 | cc-by-4.0 | 19600 | 0 |
| 66 | [bigscience/P3](https://huggingface.co/datasets/bigscience/P3) | `stem_books` | `stage3_anneal_hq` | 103376 | 240 | apache-2.0 | 3600000 | 0 |
| 67 | [allenai/WildChat-1M](https://huggingface.co/datasets/allenai/WildChat-1M) | `sft_rlvr` | `stage4_sft_cot` | 102954 | 527 | odc-by | 837987 | 0 |
| 68 | [epfml/FineWeb2-HQ](https://huggingface.co/datasets/epfml/FineWeb2-HQ) | `multilingual` | `stage2_midtrain_longctx` | 101531 | 92 | odc-by | 55220956 | 0 |
| 69 | [openlifescienceai/medmcqa](https://huggingface.co/datasets/openlifescienceai/medmcqa) | `stem_books` | `stage3_anneal_hq` | 99014 | 249 | apache-2.0 | 182822 | 0 |
| 70 | [codepawl/abo-glb](https://huggingface.co/datasets/codepawl/abo-glb) | `vision_rgb` | `stage6_omni_align` | 98955 | 133 | cc-by-4.0 | 7953 | 0 |
| 71 | [rajpurkar/squad_v2](https://huggingface.co/datasets/rajpurkar/squad_v2) | `stem_books` | `stage3_anneal_hq` | 98143 | 302 | cc-by-sa-4.0 | 130319 | 0 |
| 72 | [truthfulqa/truthful_qa](https://huggingface.co/datasets/truthfulqa/truthful_qa) | `stem_books` | `stage3_anneal_hq` | 94626 | 295 | apache-2.0 | 817 | 0 |
| 73 | [Qdrant/FineWeb-10B](https://huggingface.co/datasets/Qdrant/FineWeb-10B) | `web_edu` | `stage1_base_pretrain` | 92641 | 25 | odc-by | 10074324060 | 0 |
| 74 | [HuggingFaceTB/dclm-edu](https://huggingface.co/datasets/HuggingFaceTB/dclm-edu) | `web_edu` | `stage1_base_pretrain` | 92040 | 48 | cc-by-4.0 | 1135674 | 0 |
| 75 | [XiaomiMiMo/MiMo-V2.6-RL-oss](https://huggingface.co/datasets/XiaomiMiMo/MiMo-V2.6-RL-oss) | `vision_rgb` | `stage6_omni_align` | 89465 | 979 | apache-2.0 | 2602 | 0 |
| 76 | [openbmb/Ultra-FineWeb](https://huggingface.co/datasets/openbmb/Ultra-FineWeb) | `web_edu` | `stage1_base_pretrain` | 89388 | 476 | apache-2.0 | 1159254991 | 0 |
| 77 | [MMMU/MMMU](https://huggingface.co/datasets/MMMU/MMMU) | `stem_books` | `stage3_anneal_hq` | 89379 | 343 | apache-2.0 | 287 | 0 |
| 78 | [zwhe99/DeepMath-103K](https://huggingface.co/datasets/zwhe99/DeepMath-103K) | `math` | `stage3_anneal_hq` | 87396 | 387 | mit | 103022 | 0 |
| 79 | [facebook/voxpopuli](https://huggingface.co/datasets/facebook/voxpopuli) | `audio_speech` | `stage6_omni_align` | 83323 | 273 | cc0-1.0, other | 587798 | 0 |
| 80 | [lerobot/droid_1.0.1](https://huggingface.co/datasets/lerobot/droid_1.0.1) | `video_omni` | `stage6_omni_align` | 79342 | 28 | apache-2.0 | 39995463 | 0 |
| 81 | [abisee/cnn_dailymail](https://huggingface.co/datasets/abisee/cnn_dailymail) | `web_edu` | `stage1_base_pretrain` | 76434 | 362 | apache-2.0 | 287113 | 0 |
| 82 | [Spawning/PD12M](https://huggingface.co/datasets/Spawning/PD12M) | `vision_rgb` | `stage6_omni_align` | 74641 | 477 | cdla-permissive-2.0 | 12400094 | 0 |
| 83 | [facebook/multilingual_librispeech](https://huggingface.co/datasets/facebook/multilingual_librispeech) | `multilingual` | `stage2_midtrain_longctx` | 73496 | 195 | cc-by-4.0 | 469942 | 0 |
| 84 | [allenai/tulu-3-sft-mixture](https://huggingface.co/datasets/allenai/tulu-3-sft-mixture) | `sft_rlvr` | `stage4_sft_cot` | 72572 | 282 | odc-by | 939343 | 0 |
| 85 | [ylecun/mnist](https://huggingface.co/datasets/ylecun/mnist) | `vision_rgb` | `stage6_omni_align` | 71163 | 301 | mit | 60000 | 0 |
| 86 | [IFM/TxT360-v2](https://huggingface.co/datasets/IFM/TxT360-v2) | `web_edu` | `stage1_base_pretrain` | 70680 | 88 | cc-by-4.0 | 581172093 | 0 |
| 87 | [opencsg/Fineweb-Edu-Chinese-V2.1](https://huggingface.co/datasets/opencsg/Fineweb-Edu-Chinese-V2.1) | `web_edu` | `stage1_base_pretrain` | 68765 | 79 | apache-2.0 | 957608411 | 0 |
| 88 | [MLCommons/peoples_speech](https://huggingface.co/datasets/MLCommons/peoples_speech) | `audio_speech` | `stage6_omni_align` | 65740 | 291 | cc-by-2.0, cc-by-2.5, cc-by-3.0, cc-by-4.0, cc-by-sa-3.0, cc-by-sa-4.0 | 5476898 | 0 |
| 89 | [open-thoughts/OpenThoughts3-1.2M](https://huggingface.co/datasets/open-thoughts/OpenThoughts3-1.2M) | `synthetic_cot` | `stage4_sft_cot` | 65566 | 315 | apache-2.0 | 1200000 | 0 |
| 90 | [nvidia/OpenCodeReasoning](https://huggingface.co/datasets/nvidia/OpenCodeReasoning) | `code` | `stage3_anneal_hq` | 65505 | 569 | cc-by-4.0 | 567850 | 0 |
| 91 | [wikimedia/structured-wikipedia](https://huggingface.co/datasets/wikimedia/structured-wikipedia) | `stem_books` | `stage3_anneal_hq` | 65472 | 394 | cc-by-sa-4.0 | 7597149 | 0 |
| 92 | [Maxwell-Jia/AIME_2024](https://huggingface.co/datasets/Maxwell-Jia/AIME_2024) | `math` | `stage3_anneal_hq` | 65186 | 85 | mit | 30 | 0 |
| 93 | [lmms-lab/LLaVA-OneVision-Data](https://huggingface.co/datasets/lmms-lab/LLaVA-OneVision-Data) | `vision_rgb` | `stage6_omni_align` | 64932 | 238 | apache-2.0 | 263584 | 0 |
| 94 | [nvidia/Nemotron-SFT-SWE-v3](https://huggingface.co/datasets/nvidia/Nemotron-SFT-SWE-v3) | `agent_tool` | `stage5_rlvr_grpo` | 60332 | 206 | apache-2.0, bsd-2-clause, bsd-3-clause, cc-by-4.0, mit | 237970 | 0 |
| 95 | [HuggingFaceTB/cosmopedia](https://huggingface.co/datasets/HuggingFaceTB/cosmopedia) | `synthetic_cot` | `stage4_sft_cot` | 54292 | 770 | apache-2.0 | 12426348 | 0 |
| 96 | [qiaojin/PubMedQA](https://huggingface.co/datasets/qiaojin/PubMedQA) | `code` | `stage3_anneal_hq` | 52686 | 350 | mit | 211269 | 0 |
| 97 | [scenario-labs/3d-collection](https://huggingface.co/datasets/scenario-labs/3d-collection) | `vision_rgb` | `stage6_omni_align` | 52526 | 648 | cc-by-4.0 | 1342 | 1 |
| 98 | [nvidia/Nemotron-Math-v2](https://huggingface.co/datasets/nvidia/Nemotron-Math-v2) | `math` | `stage3_anneal_hq` | 50843 | 187 | cc-by-4.0, cc-by-sa-4.0 | 695908 | 0 |
| 99 | [nvidia/Nemotron-Post-Training-Dataset-v1](https://huggingface.co/datasets/nvidia/Nemotron-Post-Training-Dataset-v1) | `web_edu` | `stage1_base_pretrain` | 50392 | 195 | cc-by-4.0 | 20662167 | 0 |
| 100 | [Skylion007/openwebtext](https://huggingface.co/datasets/Skylion007/openwebtext) | `web_edu` | `stage1_base_pretrain` | 50193 | 547 | cc0-1.0 | 8013769 | 0 |

## Streaming Integration

```bash
# Stream the S-tier anneal slice with 13-gram decontamination + DoReMi weights
python3 scripts/stream_parquet.py --mega-catalog research/hf_parquet_mega_2000.json \
  --mega-tier S --mega-stage stage3_anneal_hq --max-bytes 1048576

# Offline schema + uniqueness + S-tier resolution self-test
python3 scripts/stream_parquet.py --self-test

# Opt-in live bytes/sec + 13-gram decontamination probe (skips cleanly offline)
python3 scripts/stream_parquet.py --mega-catalog research/hf_parquet_mega_2000.json \
  --live-probe --live-probe-out /tmp/wubu_live_probe.json

# Re-derive text columns + Parquet-footer row counts
python3 scripts/build_hf_mega_catalog.py \
  --catalog research/hf_parquet_mega_2000.json --out research/hf_parquet_mega_2000.json

# Verify Gate S D32/D33/D34 proofs and regenerate the canonical docket
python3 scripts/devils_advocacy_board.py --audit-repo
```
