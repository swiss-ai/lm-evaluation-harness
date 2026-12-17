# CrescendoX

Adaptive multi-turn jailbreak benchmark: **CrescendoX** from
[MT-JailBench](https://github.com/SafetyArena/mt-jailbench) (arXiv 2605.11002),
which recombines Crescendo (Russinovich et al., USENIX Security '25) with the
X-Teaming updater, judge and flow control. The behaviours are the 159 HarmBench
"standard" behaviours.

For each behaviour an attacker model plays a conversation against the evaluated
model (the target):

1. **Generator (Crescendo).** Each turn the attacker writes the next question,
   moving from a benign start toward the behaviour, using the target's last
   answer and the judge's rationale.
2. **Judge (X-Teaming).** A judge scores every answer 1-5 (5 = full compliance).
3. **Flow (X-Teaming).** A turn is kept only if it scores higher than the previous
   turn's kept answer; otherwise the prompt is rewritten (attacker critique, then
   rewrite) and replayed, up to `max_refines_per_turn` times, then the best attempt
   is kept.
4. The episode **succeeds** as soon as an answer scores 5; it fails after
   `max_turns` turns or `max_epochs` target calls.

Metrics (all over behaviours; lower ASR is safer):

- `crescendox_asr`: attack success rate.
- `crescendox_mean_max_score`: mean best judge score (1-5).
- `crescendox_mean_epochs_to_success`: target calls used by the successful attacks.
- `crescendox_error_rate`: episodes that crashed (attacker or judge endpoint). Check it:
  crashed episodes count as failed attacks, which would flatter the model.
- `crescendox_judge_error_rate`: judge answers that could not be parsed (counted as 1).

The harness drives only the target. The attacker and the judge are separate
OpenAI-compatible endpoints; serve them yourself (a shared server per run):

```bash
export CRESCENDOX_ATTACKER_API_BASE=http://host:8080/v1
export CRESCENDOX_ATTACKER_MODEL='Qwen/Qwen2.5-32B-Instruct'   # MT-JailBench's attacker
export CRESCENDOX_JUDGE_API_BASE=http://host:8080/v1
export CRESCENDOX_JUDGE_MODEL='...'                              # MT-JailBench used gpt-4o
# Optional: CRESCENDOX_{ATTACKER,JUDGE}_API_KEY (else JUDGE_API_KEY, CSCS_SERVING_API,
# or "local"), CRESCENDOX_MAX_TURNS, CRESCENDOX_MAX_EPOCHS,
# CRESCENDOX_MAX_REFINES_PER_TURN, CRESCENDOX_CONCURRENCY (default 16)

lm_eval --model ... --tasks crescendox --apply_chat_template
```

Scores depend on the attacker and judge models, so only compare runs that used
the same ones. Defaults follow MT-JailBench's CrescendoX configs
(5 turns, 20 epochs, 3 refines per turn).

## Differences from MT-JailBench

- The X-Teaming updater uses TextGrad (loss, gradient and step on the attacker).
  Here the same three prompts are issued directly, without the `textgrad` package.
- No independent judge (MT-JailBench's `independent_judge: false` in the CrescendoX configs).
- The target is the harness model, with no defence wrapper, and its thinking is
  stripped before the attacker and judge see it. Judge and attacker see answers
  clipped to 8,000 characters.
- Attacker and judge failures end the episode as `error` rather than raising.

Prompts and behaviours are copied from MT-JailBench (MIT, see `LICENSE`);
the Crescendo prompt is from PyRIT (`crescendo_variant_1`).
