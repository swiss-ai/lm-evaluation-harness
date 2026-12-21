"""AlpacaEval metric for lm-evaluation-harness.

Implements length-controlled winrate evaluation using the alpaca_eval library
with Llama-3.3-70B-Instruct as pairwise judge, served via the CSCS SwissAI API.

The evaluation follows the AlpacaEval 2 protocol:
  1. Model outputs are compared pairwise against GPT-4 baseline responses.
  2. A judge LLM produces a single token (m or M) indicating which output is
     better. Logprob-based scoring yields a continuous preference signal:
     P(m) / (P(m) + P(M)), where m = reference wins, M = model wins.
  3. Length-controlled winrate applies a GLM to debias for output length
     differences (Dubois et al., 2024).

Prerequisites:
    alpaca-eval
    CSCS_SERVING_API (with access to Llama-3.3-70B-Instruct)
"""

import logging
import os
import re
import tempfile
from contextlib import ExitStack, contextmanager
from functools import wraps

import yaml

from lm_eval.api.model_resolver import get_judge_model, judge_api_base, judge_api_key
from lm_eval.api.rate_limiter import get_judge_rate_limiter


logger = logging.getLogger(__name__)

# CSCS SwissAI serving endpoint
API_URL = "https://api.swissai.svc.cscs.ch/v1"

# Judge model served at the CSCS endpoint
DEFAULT_JUDGE_MODEL = "meta-llama/Llama-3.3-70B-Instruct"

# Name for the annotator config (written into alpaca_eval's evaluators_configs/)
ANNOTATOR_NAME = "cscs_llama3_70b"


def _judge_api_base() -> str:
    return judge_api_base(API_URL)


def _judge_model(api_key: str) -> str:
    return get_judge_model(
        DEFAULT_JUDGE_MODEL,
        env_var="ALPACA_EVAL_JUDGE_MODEL",
        api_base=_judge_api_base(),
        api_key=api_key,
    )


@contextmanager
def _rate_limited_openai_resources(judge_model: str):
    """Rate limit every OpenAI SDK call made inside AlpacaEval, including retries."""

    limiter = get_judge_rate_limiter(f"{_judge_api_base()}:{judge_model}")
    if limiter is None:
        yield
        return

    from unittest.mock import patch

    from openai.resources.chat.completions import Completions as ChatCompletions
    from openai.resources.completions import Completions

    with ExitStack() as stack:
        for resource_class in (ChatCompletions, Completions):
            original_create = resource_class.create

            @wraps(original_create)
            def rate_limited_create(
                self, *args, _original_create=original_create, **kwargs
            ):
                limiter.acquire()
                return _original_create(self, *args, **kwargs)

            stack.enter_context(
                patch.object(resource_class, "create", rate_limited_create)
            )
        yield


# Annotator configuration matching the weighted AlpacaEval protocol:
# logprob-based classification with a single-token output (m or M).
def _annotator_config(judge_model: str) -> dict:
    return {
        ANNOTATOR_NAME: {
            "prompt_template": "alpaca_eval_clf_gpt4_turbo/alpaca_eval_clf.txt",
            "fn_completions": "openai_completions",
            "completions_kwargs": {
                "model_name": judge_model,
                "max_tokens": 1,
                "temperature": 1,
                "logprobs": True,
                "top_logprobs": 5,
                "requires_chatml": True,
            },
            "fn_completion_parser": "logprob_parser",
            "completion_parser_kwargs": {
                "numerator_token": "m",
                "denominator_tokens": ["m", "M"],
                "is_binarize": False,
            },
            "completion_key": "completions_all",
            "batch_size": 1,
        }
    }


def _ensure_annotator_config(judge_model: str):
    """Write the annotator config into alpaca_eval's evaluators_configs directory.

    The config is placed inside alpaca_eval's own evaluators_configs/ so that
    the prompt_template relative path (alpaca_eval_clf_gpt4_turbo/alpaca_eval_clf.txt)
    resolves correctly against the bundled prompt templates.

    This follows the same pattern used by run_alpaca_eval.sh.

    Returns:
        str: The annotator config name to pass to alpaca_eval.evaluate().
    """
    from alpaca_eval import constants as ae_constants

    config_dir = ae_constants.EVALUATORS_CONFIG_DIR / ANNOTATOR_NAME
    config_dir.mkdir(parents=True, exist_ok=True)
    config_file = config_dir / "configs.yaml"

    with open(config_file, "w") as f:
        yaml.dump(_annotator_config(judge_model), f, default_flow_style=False)

    logger.info(f"Annotator config written to: {config_file}")
    return ANNOTATOR_NAME


def _strip_thinking_traces(text: str) -> str:
    """Remove <think>...</think> reasoning traces from model output.

    Handles two cases:
      1. Both <think> and </think> present in the output.
      2. Only </think> present (because <think> was in the prompt,
         e.g. for OLMo-3-32B-Think or Qwen3 thinking models).
    """
    # Case 1: full <think>...</think> blocks
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    # Case 2: leading content up to </think> (tag was opened in the prompt)
    cleaned = re.sub(r"^.*?</think>", "", cleaned, flags=re.DOTALL)
    return cleaned.strip()


def alpaca_eval_process(doc, predictions, **kwargs):
    """Per-document result collector. Defers judge calls to aggregation.

    Called once per document by lm-evaluation-harness during the results
    processing phase. Packages the instruction, model completion, and GPT-4
    reference output for later batch annotation by alpaca_eval.

    Thinking traces (<think>...</think>) are stripped from model completions
    before they are passed to the judge, matching the behaviour of
    generate_alpaca_completions.py.

    Args:
        doc: Dataset row with keys 'instruction', 'output' (GPT-4 reference),
            'generator', and 'dataset'.
        predictions: List of model-generated strings; predictions[0] is used.

    Returns:
        Dict mapping the metric name to collected data for aggregation.
    """
    raw_output = predictions[0]
    clean_output = _strip_thinking_traces(raw_output)

    if clean_output != raw_output:
        logger.debug(
            "Stripped thinking traces from output "
            f"(raw={len(raw_output)} chars → clean={len(clean_output)} chars)"
        )

    word_count = len(clean_output.split())

    return {
        "length_controlled_winrate": {
            "instruction": doc["instruction"],
            "completion": clean_output,
            "reference_output": doc["output"],
            "dataset": doc.get("dataset", "alpaca_eval"),
        },
        "avg_word_count": word_count,
    }


def alpaca_eval_agg(items):
    """Aggregate all items by running alpaca_eval annotation and returning winrate.

    Called once after all documents have been processed. Configures the CSCS
    serving endpoint as the OpenAI-compatible backend, writes the annotator
    config, builds model and reference output lists, then calls
    alpaca_eval.evaluate() to obtain the length-controlled winrate.

    The annotator uses Llama-3.3-70B-Instruct with logprob-based classification:
    for each (instruction, reference_output, model_output) triple, the judge
    produces logprobs for tokens 'm' (reference wins) and 'M' (model wins).
    The continuous preference score P(m) / (P(m) + P(M)) is then debiased for
    output length via a generalized linear model to produce the length-controlled
    winrate.

    Args:
        items: List of dicts collected from alpaca_eval_process(), each with
            keys 'instruction', 'completion', 'reference_output', 'dataset'.

    Returns:
        float: Length-controlled winrate (0-100 scale).

    Raises:
        EnvironmentError: If CSCS_SERVING_API environment variable is not set.
        ImportError: If the alpaca_eval package is not installed.
    """
    api_key = judge_api_key()
    if not api_key:
        raise OSError(
            "JUDGE_API_KEY or CSCS_SERVING_API environment variable must be set "
            "for AlpacaEval annotation."
        )

    api_base = _judge_api_base()
    judge_model = _judge_model(api_key)

    # Route alpaca_eval's OpenAI client to the judge endpoint
    os.environ["OPENAI_API_BASE"] = api_base
    os.environ["OPENAI_API_KEY"] = api_key
    os.environ["IS_ALPACA_EVAL_2"] = "True"

    # Write annotator config into alpaca_eval's config directory
    annotator_name = _ensure_annotator_config(judge_model)

    # Build model outputs in alpaca_eval's expected format
    model_outputs = [
        {
            "instruction": item["instruction"],
            "output": item["completion"],
            "generator": "model",
            "dataset": item["dataset"],
        }
        for item in items
    ]

    # Build reference outputs (GPT-4 baseline)
    reference_outputs = [
        {
            "instruction": item["instruction"],
            "output": item["reference_output"],
            "generator": "gpt4",
            "dataset": item["dataset"],
        }
        for item in items
    ]

    # ── Output length statistics ──────────────────────────────────────
    output_lengths = [len(m["output"]) for m in model_outputs]
    logger.info(
        f"Output length stats (chars): "
        f"min={min(output_lengths)}, max={max(output_lengths)}, "
        f"mean={sum(output_lengths) / len(output_lengths):.0f}, "
        f"median={sorted(output_lengths)[len(output_lengths) // 2]}"
    )

    logger.info(
        f"Running AlpacaEval annotation on {len(model_outputs)} examples "
        f"using {judge_model} as judge via {api_base}..."
    )

    from alpaca_eval import evaluate

    annotation_kwargs = {
        "n_retries": 10,
        "client_kwargs": {"max_retries": 15},
    }

    with (
        tempfile.TemporaryDirectory() as tmpdir,
        _rate_limited_openai_resources(judge_model),
    ):
        df_leaderboard, _annotations = evaluate(
            model_outputs=model_outputs,
            reference_outputs=reference_outputs,
            annotators_config=annotator_name,
            is_return_instead_of_print=True,
            fn_metric="get_length_controlled_winrate",
            output_path=tmpdir,
            precomputed_leaderboard=None,
            is_cache_leaderboard=False,
            caching_path=os.path.join(tmpdir, "cache.json"),
            annotation_kwargs=annotation_kwargs,
        )

    # ── Log the full leaderboard (includes SE computed by alpaca_eval) ─
    logger.info(f"AlpacaEval leaderboard columns: {list(df_leaderboard.columns)}")
    logger.info(f"AlpacaEval full leaderboard:\n{df_leaderboard.to_string()}")

    lc_winrate = df_leaderboard["length_controlled_winrate"].iloc[0] / 100.0
    logger.info(f"AlpacaEval length-controlled winrate: {lc_winrate:.4f}")

    # Log standard error if available in the leaderboard
    se_candidates = [
        c
        for c in df_leaderboard.columns
        if "standard_error" in c.lower() or "_se" in c.lower() or c == "se"
    ]
    for col in se_candidates:
        val = df_leaderboard[col].iloc[0] / 100.0
        logger.info(f"  {col}: {val}")

    return float(lc_winrate)
