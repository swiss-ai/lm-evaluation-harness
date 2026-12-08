# Multi-IF Evaluation

`multi-if` scores turn 1 of each conversation only. For all three turns, use
`multi_if_3turn` (`lm_eval/tasks/multi_if_3turn`).

### Metrics

- `{prompt,inst}_level_{strict,loose}_acc`: the IFEval accuracies on turn 1.
- `overall`: the paper's headline, the mean of those four accuracies, each
  aggregated over all conversations first (`utils.agg_overall`). It pools all
  languages, as the official scorer's `all_languages` does.
- `overall_<language>`: the same score over one language's conversations
  (english, french, hindi, portuguese, spanish, russian, italian, chinese). A
  language with no conversations in the run reports NaN. A conversation in any
  other language logs a warning and counts only in the pooled scores.

### Scoring notes

- **Empty-string kwargs.** Conversations `2215:14:zh` and `2616:4:zh` have
  `keyword: ""` / `first_word: ""`. The checkers treat these as missing and
  pick a random value, so those instructions are scored non-deterministically.
- **Decoding differs from the paper.** `multi-if` decodes greedily with up to
  1280 new tokens; the official setup uses temperature 0.6, top_p 0.9 and 1024
  new tokens, as `multi_if_3turn` does.

### Paper

Title: Multi-IF: Benchmarking LLMs on Multi-Turn and Multilingual Instructions Following
Abstract: https://arxiv.org/abs/2410.15553

We introduce Multi-IF, a new benchmark designed to assess LLMs' proficiency in following multi-turn and multilingual instructions. Multi-IF, which utilizes a hybrid framework combining LLM and human annotators, expands upon the IFEval by incorporating multi-turn sequences and translating the English prompts into another 7 languages, resulting in a dataset of 4501 multilingual conversations, where each has three turns. Our evaluation of 14 state-of-the-art LLMs on Multi-IF reveals that it presents a significantly more challenging task than existing benchmarks. All the models tested showed a higher rate of failure in executing instructions correctly with each additional turn. For example, o1-preview drops from 0.877 at the first turn to 0.707 at the third turn in terms of average accuracy over all languages. Moreover, languages with non-Latin scripts (Hindi, Russian, and Chinese) generally exhibit higher error rates, suggesting potential limitations in the models’ multilingual capabilities.

Homepage: https://github.com/facebookresearch/Multi-IF/tree/main


### Citation

```
@article{he2024multi,
  title={Multi-IF: Benchmarking LLMs on Multi-Turn and Multilingual Instructions Following},
  author={He, Yun and Jin, Di and Wang, Chaoqi and Bi, Chloe and Mandyam, Karishma and Zhang, Hejia and Zhu, Chen and Li, Ning and Xu, Tengyu and Lv, Hongjiang and others},
  journal={arXiv preprint arXiv:2410.15553},
  year={2024}
}
```
