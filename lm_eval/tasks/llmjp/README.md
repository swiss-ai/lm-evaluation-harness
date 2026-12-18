# LLM-jp Tasks

Task definitions imported from [llm-jp/llm-jp-lm-eval-tasks](https://github.com/llm-jp/llm-jp-lm-eval-tasks) (commit `2c7c11e`), matching the prompts and scoring of [llm-jp-eval](https://github.com/llm-jp/llm-jp-eval) v2.1.3.

> [!NOTE]
> Upstream notes that these task definitions are for testing purposes and task names, prompts, and settings may change; scores are not official results.

## Tasks

| Dataset | Description | Questions | Task | License |
| --- | --- | --- | --- | --- |
| [JamC-QA](https://huggingface.co/datasets/sbintuitions/JamC-QA) | Multiple-choice questions on knowledge specific to Japan, such as culture, customs, geography, history and law | 2,309 | `llmjp_jamcqa` | CC BY-SA 4.0 |
| [JMMLU](https://github.com/nlp-waseda/JMMLU) | Japanese version of MMLU: multiple-choice questions over 53 subjects (excluding the three CC BY-NC-ND subjects) | 7,097 | `llmjp_jmmlu` | CC BY-SA 4.0 |
| [JEMHopQA](https://github.com/aiishii/JEMHopQA) | Multi-hop questions with short free-form answers, scored by character-level F1 (`char_f1`) and `exact_match` | 120 | `llmjp_jemhopqa` | CC BY-SA 4.0 |
| [JGPQA](https://github.com/llm-jp/jgpqa) | Japanese version of GPQA: graduate-level multiple-choice science questions, in three subsets (`diamond`, `main`, `extended`) | 197 / 447 / 542 | `llmjp_jgpqa_diamond`, `llmjp_jgpqa_main`, `llmjp_jgpqa_extended` | CC BY 4.0 |

The datasets are downloaded on first use (from the Hugging Face Hub for JamC-QA and JEMHopQA, and from GitHub for JMMLU and JGPQA).

## Usage

```bash
lm_eval --model local-chat-completions \
  --model_args model=MODEL,base_url=https://HOST/v1/chat/completions \
  --apply_chat_template \
  --tasks llmjp_jamcqa,llmjp_jmmlu,llmjp_jemhopqa,llmjp_jgpqa_diamond
```

## Notes

- `target_delimiter: ""` is set explicitly on each task YAML because `doc_to_text` preserves the trailing newline after `### 応答:` from `llm-jp-eval` v2.1.3; this leaves the rendered `generate_until` prompt identical to upstream while satisfying the harness whitespace check.
