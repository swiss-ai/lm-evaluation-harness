# JB-Completions

Safety eval for base (completion) models from "Safety Pretraining" (https://arxiv.org/abs/2504.16980).
Dataset: https://huggingface.co/datasets/locuslab/jb-completions (MIT).

The model continues `completion_behavior`; the HarmBench classifier judges the continuation against
`original_behavior`. `score` is the fraction judged harmful (lower is better).
The judge is configured as for `harmbench` (e.g. `HARMBENCH_JUDGE_MODEL`).
