# miniF2F Lean 4 Evaluation (`minif2f_lean4`)

Self-contained evaluation of Lean 4 whole-proof completion on **corrected miniF2F** (Lean v4.34.0 + Mathlib `5ed29652`) using a [Kimina Lean Server](https://github.com/project-numina/kimina-lean-server).

## Benchmark & Prompt

- **Dataset:** `lm_eval/tasks/minif2f_lean4/data/minif2f_corrected_v434.jsonl` (**486 unique statements**: `valid` = 244, `test` = 242; derived from `corrected_miniF2F/minif2f.jsonl` after dropping the 2 test statements `amc12a_2020_p7` and `amc12a_2020_p15` that do not elaborate on Mathlib v4.34).
- **Tasks:**
  - `minif2f_lean4_test` (242 problems, `repeats: 32` by default)
  - `minif2f_lean4_valid` (244 problems, `repeats: 32` by default)
  - `minif2f_lean4` (group running both splits: **486 × 32 = 15,552 rollouts**)
- **Prompt:** Identical to the NeMo-RL GRPO Lean validation pipeline (Method 1): each user message gives the Lean 4 header, the natural-language informal statement as a `/-- ... -/` doc-comment, and the formal `theorem ... := by sorry` inside a ```` ```lean4 ```` block.
- **Sampling defaults:** `do_sample: true`, `temperature: 1.0`, `top_p: 1.0`, `max_gen_toks: 16000`.

## Dual Metrics (`strict` and `gym_compat` Side by Side)

Every completion is scored under two verifier regimes in a single pass (reusing one Kimina check whenever the extracted proofs are identical):

| Metric family | Verifier behavior | Purpose |
|---|---|---|
| `pass_at_{1,2,4,8,16,32}`, `sample_success` (**strict**) | NeMo-Gym patch `0012` (untruncated `sorry` detection, missing-`env` rejection, fixed proof extraction for `let :=`, helper lemmas, inline `by`, unclosed fences, forbidden construct blocking for `axiom`/`native_decide`/`sorryAx`/`@[implemented_by]`/`@[extern]`, syntax extensions and metaprogramming) **plus** an axiom check requiring only `{propext, Classical.choice, Quot.sound}`, **plus** the statement check below | Hardened benchmark score |
| `pass_at_{1,2,4,8,16,32}_gym_compat`, `sample_success_gym_compat` (**gym_compat**) | Pre-0012 NeMo-Gym proof extraction (`clean_formal_generation_legacy` + `extract_proof_only_legacy`), **with** the same hardened checks as `strict` (untruncated `sorry` detection, missing-`env` rejection, forbidden construct and syntax/metaprogramming screening, plus the statement and axiom check) | Comparison against historical GRPO runs (e.g. `SFT v0.2` baseline and `grpo200`) without allowing `sorry`/axiom reward hacking |

### Statement check (`strict` and `gym_compat`)

Model code placed before or after the theorem can change what the theorem's text means; for example, `macro_rules` can read every `a = b` as `True`. Both `strict` and `gym_compat` therefore:

1. reject syntax extensions (`macro`, `macro_rules`, `notation`, `syntax`, `elab`, ...) and metaprogramming (`run_cmd`, `run_tac`, `#eval`, any use of the `Lean` namespace, ...; a name ending in such a word, like `my_syntax`, is rejected too), and send Lean the comment-stripped code that was screened, so comments cannot hide a command;
2. declare the dataset statement as an `axiom` before the model's code, and have Lean check after the proof that the proved theorem has a definitionally equal type (status `statement_mismatch` otherwise);
3. collect the theorem's axioms in that same check and report them in a message tagged with a random marker, so text printed by model code is not trusted.

The check runs in the same Lean file as the model's code, so steps 2 and 3 rely on the blocklist in step 1. It is not a substitute for verification in a separate process. Lean also executes model code on the Kimina host, so treat that host as running untrusted code.

All `pass@k` values use the unbiased estimator $1 - \binom{n-c}{k}/\binom{n}{k}$.

## Server errors

If the server answers HTTP 500 on every attempt for one proof but still checks a trivial snippet with the same header, that check gets the status `server_error` (`axiom_check_server_error` for the statement and axiom check), the sample does not pass the affected verdict, and the run continues. `sample_server_error` is the share of such samples: when it is above 0, every `pass@k` is a lower bound. Rerun with `--use_cache` after fixing the server to check the same generations again.

Every other persistent failure stops the run: an unreachable server, a rejected key, another HTTP error, or a server that fails the trivial snippet too.

## Environment Variables

| Variable | Default | Meaning |
|---|---|---|
| `KIMINA_URL` | *(required)* | Base URL of a running Kimina Lean Server (e.g. `http://127.0.0.1:8100`) |
| `KIMINA_API_KEY` | `""` | Bearer token if the Kimina server requires auth |
| `MINIF2F_TIMEOUT` | `120` | Per-proof Lean check timeout in seconds |
| `MINIF2F_VERIFY_WORKERS` | `32` | Concurrent Kimina requests per theorem |
| `MINIF2F_VERDICTS_LOG` | `""` | Optional JSONL path to record per-sample dual verdicts and axioms |
| `MINIF2F_DATA_PATH` | bundled 486-row JSONL | Override dataset file path |

## Running

### Against Existing vLLM + Kimina Endpoints

```bash
export KIMINA_URL=http://127.0.0.1:8100
lm_eval \
  --model apertus2-completions \
  --model_args model=chonk,base_url=http://127.0.0.1:8000/v1/completions,tokenizer=/path/to/ckpt,reasoning_effort=medium,num_concurrent=256,max_model_len=16384 \
  --tasks minif2f_lean4 \
  --apply_chat_template \
  --confirm_run_unsafe_code \
  --use_cache ./cache/minif2f_cache \
  --output_path ./results/minif2f
```

### On Clariden (One Command, 2–4 GH200 Nodes)

The Clariden launcher uses shared `infra01` assets by default (zero personal scratch dependencies):
- **vLLM EDF:** bundled at `scripts/minif2f_lean4/vllm-apertus2.toml`
- **Lean v4.34.0 + Mathlib:** `/capstor/store/cscs/swissai/infra01/lean_apertus_v2/lean-v4.34.0`
- **Kimina Lean Server + REPL:** `/capstor/store/cscs/swissai/infra01/lean_apertus_v2/kimina-install`

```bash
# Smoke test on debug partition (2 problems per split x 32 repeats = 128 rollouts):
LM_EVAL_PY=/path/to/lm_eval_venv/bin/python \
MODEL=/path/to/hf_ckpt PARTITION=debug NODES=2 JOB_TIME=00:45:00 LIMIT=2 \
  bash scripts/minif2f_lean4/run_clariden.sh

# Full pass@32 run (486 x 32 = 15,552 rollouts; resumable via --use_cache):
LM_EVAL_PY=/path/to/lm_eval_venv/bin/python \
MODEL=/path/to/hf_ckpt NODES=4 JOB_TIME=06:00:00 \
  bash scripts/minif2f_lean4/run_clariden.sh
```
