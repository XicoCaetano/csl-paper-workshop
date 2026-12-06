# Replication package: open-source LLMs for trustworthiness assessment of web applications

This package replicates the experiment of Yarotskyi et al. (ICST 2026), *Leveraging LLMs for
Trustworthiness Assessment of Web Applications*, using open-source LLMs served with Ollama.

Based on the original tool: https://github.com/oleksandry24/llms_for_trustworthiness_in_web_app

## Contents

| Path (under `tool/`) | Content |
|---|---|
| `Dataset/wsvd-bench` | WSVD-Bench Java code |
| `main2.py` | Runs the models on the dataset |
| `src/llms_and_prompts` | Prompts, system roles and LLM clients (`llm_ollama.py`) |
| `src/joern_processing/processing_output/summary.json` | Precomputed call context (Joern), used by P3 |
| `src/test_results/individual_practices` | Raw results of the 7 models and 4 prompts |
| `src/dashboard_llms` | Ground truth, quality model weights and analysis scripts |
| `ollama_model_info.py` | Collects model details from the Ollama server |

## Setup

```bash
cd tool
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Reproduce the analysis from the provided results

No LLM server is needed.

```bash
python src/dashboard_llms/analyze_open_source.py
```

Tables and figures (metrics, quality model scores, Mann-Whitney U) are written to
`src/dashboard_llms/output_open_source/`.

## Re-run the models

1. Copy `.env_example` to `.env` and set `OLLAMA_ENDPOINT` (the `/api/chat` URL),
   `OLLAMA_USERNAME` and `OLLAMA_PASSWORD`.
2. Pull the models in Ollama (version 0.34.0 was used).
3. Move the provided `src/test_results/` elsewhere. New runs are saved as new numbered files, and
   the analysis could otherwise keep using the provided ones.
4. From `tool/`, run:

```bash
python main2.py --llms 22 37 18 13 12 15 28 --prompts 1 2 4 5
```

| Id | Model | Id | Model |
|---|---|---|---|
| 22 | llama3.1:8b | 12 | qwen3-coder:30b |
| 37 | gpt-oss:20b | 15 | gemma4:31b |
| 18 | gpt-oss:120b | 28 | qwen2.5-coder:32b |
| 13 | qwen3.8:27b | | |

| Paper prompt | `--prompts` value | Results folder |
|---|---|---|
| P1 | 1 | `prompt_1_a` |
| P2 | 2 | `prompt_2_a` |
| P3 (call context) | 4 | `prompt_4_a` |
| P4 (rules) | 5 | `prompt_5_a` |

Generation settings are in `src/llms_and_prompts/llm_ollama.py` (temperature 0.2, top_p 1,
num_ctx 16384, thinking disabled). Outputs may differ slightly between runs.
