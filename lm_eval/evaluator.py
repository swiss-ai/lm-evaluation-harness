from __future__ import annotations

import inspect
import itertools
import json
import logging
import random
import time
from collections import defaultdict
from copy import deepcopy
from dataclasses import replace
from typing import TYPE_CHECKING, Any, cast

import numpy as np

import lm_eval.api.model
import lm_eval.api.registry
from lm_eval import repeats as repeat_scoring_utils
from lm_eval.api.instance import Instance
from lm_eval.caching.cache import delete_cache
from lm_eval.defaults import DEFAULT_OTHER_SEED, DEFAULT_RANDOM_SEED, LMEVAL_HASHMM
from lm_eval.evaluator_utils import (
    ResultAcc,
    _handle_back_comp,
    _log_selected_tasks,
    _process_results,
    get_sample_size,
    print_writeout,
    promote_generation_info_metrics,
    run_task_tests,
)
from lm_eval.loggers.utils import add_env_info, add_tokenizer_info, get_git_commit_hash
from lm_eval.tasks import TaskManager
from lm_eval.utils import (
    handle_non_serializable,
    hash_dict_images,
    hash_string,
    positional_deprecated,
    set_torch_seed,
    setup_logging,
    simple_parse_args_string,
    wrap_text,
)


if TYPE_CHECKING:
    from lm_eval.api.group import Group
    from lm_eval.api.model import LM
    from lm_eval.api.task import Task
    from lm_eval.loggers import EvaluationTracker
    from lm_eval.result_schema import EvalResults
    from lm_eval.tasks.manager import TaskDict

    _NestedDict = dict[Group, dict[str, Task] | Group] | dict[str, Task]

eval_logger = logging.getLogger(__name__)


def _attempts(req):
    """One request per repeat, each with its own repeat index and responses."""
    return [
        replace(req, repeat_index=index, resps=[], length_info=[])
        for index in range(req.repeats)
    ]


def _request_group_key(instance) -> tuple[str, str, int]:
    """Identify requests that a model adapter may batch together."""
    gen_kwargs = instance.args[1] if instance.request_type == "generate_until" else {}
    serialized_kwargs = json.dumps(
        gen_kwargs,
        sort_keys=True,
        default=handle_non_serializable,
        separators=(",", ":"),
    )
    return instance.request_type, serialized_kwargs, instance.repeats or 1


def _init_multiturn_state(task, doc, ctx, gen_kwargs, multiturn_kwargs):
    parameters = inspect.signature(task.init_multiturn_state).parameters
    accepts_kwargs = any(
        parameter.kind == inspect.Parameter.VAR_KEYWORD
        for parameter in parameters.values()
    )
    if accepts_kwargs or any(key in parameters for key in multiturn_kwargs):
        return task.init_multiturn_state(doc, ctx, gen_kwargs, **multiturn_kwargs)
    return task.init_multiturn_state(doc, ctx, gen_kwargs)


def run_multi_turn_rollout(
    lm: LM,
    eval_tasks: dict[str, Task],
    requests: list,
    apply_chat_template: bool = False,
    chat_template=None,
) -> None:
    """Run interactive multi-turn generation episodes in batched waves.

    A ``multi_turn_generate`` task still uses the model's regular
    ``generate_until`` method. The task owns episode state and decides which prompt
    to issue next after each response. Turn ``t+1``'s prompt contains turn ``t``'s
    response, so each wave is a synchronization barrier; within a wave all pending
    episodes across all multi-turn tasks share a single batched ``generate_until``
    call.
    """
    if lm.world_size > 1:
        raise NotImplementedError(
            "multi_turn_generate does not currently support distributed "
            "evaluation. Please run with world_size=1."
        )

    multiturn_kwargs = {
        "apply_chat_template": apply_chat_template,
        "chat_template": chat_template,
    }
    episodes = []
    for instance in requests:
        task = eval_tasks[instance.task_name]
        ctx, gen_kwargs = instance.arguments
        for index in range(instance.repeats):
            episodes.append(
                {
                    "task": task,
                    "instance": instance,
                    "index": index,
                    "state": _init_multiturn_state(
                        task,
                        instance.doc,
                        ctx,
                        deepcopy(gen_kwargs),
                        multiturn_kwargs,
                    ),
                    "step": 0,
                }
            )

    max_steps = (
        max(getattr(episode["task"], "MAX_MULTITURN_STEPS", 64) for episode in episodes)
        if episodes
        else 0
    )

    for _ in range(max_steps):
        active = []
        wave_requests = []
        for episode in episodes:
            task = episode["task"]
            if task.multiturn_is_done(episode["state"]):
                continue
            next_args = task.multiturn_next_request(episode["state"])
            if next_args is None:
                continue
            request = Instance(
                request_type="generate_until",
                doc=episode["instance"].doc,
                arguments=next_args,
                idx=episode["step"],
                metadata=(
                    episode["instance"].task_name,
                    episode["instance"].doc_id,
                    1,
                ),
                episode=episode["index"],
                repeat_index=episode["index"],
            )
            active.append((episode, request))
            wave_requests.append(request)

        if not wave_requests:
            break

        eval_logger.info(
            f"Running multi_turn_generate wave with {len(wave_requests)} requests"
        )
        responses = lm.generate_until(wave_requests)
        for response, (episode, request) in zip(responses, active, strict=True):
            request.resps.append(response)
            if episode["instance"].repeats > 1:
                episode["instance"].length_info.extend(
                    {**info, "_episode": episode["index"]}
                    if isinstance(info, dict)
                    else info
                    for info in request.length_info
                )
            else:
                episode["instance"].length_info.extend(request.length_info)
            episode["task"].multiturn_consume_response(episode["state"], response)
            episode["step"] += 1
    else:
        unfinished = sum(
            not episode["task"].multiturn_is_done(episode["state"])
            for episode in episodes
        )
        if unfinished:
            eval_logger.warning(
                f"{unfinished} multi_turn_generate episodes reached the "
                f"maximum step limit ({max_steps})."
            )

    for episode in episodes:
        episode["instance"].resps.append(
            episode["task"].multiturn_result(episode["state"])
        )


def _warn_if_system_prompt_authority_inactive(
    lm: LM, eval_tasks: dict[str, Task]
) -> list[str]:
    """Warn when a task needs an authoritative system prompt but the model's
    system-prompt authority check was not activated (it is OFF by default).

    A task opts in with ``metadata: {requires_system_prompt_authority: true}``.
    HF/vLLM set ``lm.system_prompt_authority_handled`` to ``True`` when any of
    ``check_system_prompt_authority`` / ``strip_system_boilerplate`` /
    ``allow_system_boilerplate`` is passed; backends without the concept lack
    the attribute (treated as handled → no warning). Returns the offending task
    names (``[]`` if none), so the behaviour is unit-testable.
    """
    if getattr(lm, "system_prompt_authority_handled", True):
        return []
    needy = []
    for task_name, task in eval_tasks.items():
        cfg = getattr(task, "config", None)
        metadata = getattr(cfg, "metadata", None)
        if isinstance(metadata, dict) and metadata.get(
            "requires_system_prompt_authority"
        ):
            needy.append(task_name)
    if needy:
        eval_logger.warning(
            "Task(s) %s expect an authoritative system prompt, but the "
            "system-prompt authority check is not active for this model (OFF by "
            "default). Chat-template boilerplate (e.g. Llama 3.x date headers) "
            "can silently skew these scores. Pass `check_system_prompt_authority=true` to "
            "verify, `strip_system_boilerplate=true` to auto-fix Llama 3.x "
            "boilerplate, or `allow_system_boilerplate=true` to acknowledge and "
            "silence this warning.",
            needy,
        )
    return needy


@positional_deprecated
def simple_evaluate(
    model: str | LM,
    model_args: str | dict[str, str | int | float] | None = None,
    tasks: list[str | dict[str, Any] | Task] | None = None,
    num_fewshot: int | None = None,
    batch_size: int | str | None = None,
    max_batch_size: int | None = None,
    device: str | None = None,
    use_cache: str | None = None,
    cache_requests: bool = False,
    rewrite_requests_cache: bool = False,
    delete_requests_cache: bool = False,
    limit: float | None = None,
    samples: dict[str, list[int]] | None = None,
    bootstrap_iters: int = 100000,
    check_integrity: bool = False,
    write_out: bool = False,
    log_samples: bool = True,
    evaluation_tracker: EvaluationTracker | None = None,
    system_instruction: str | None = None,
    apply_chat_template: bool | str = False,
    fewshot_as_multiturn: bool = True,
    gen_kwargs: str | dict[str, str | float | int] | None = None,
    task_manager: TaskManager | None = None,
    verbosity=None,
    predict_only: bool = False,
    random_seed: int = DEFAULT_RANDOM_SEED,
    numpy_random_seed: int = DEFAULT_OTHER_SEED,
    torch_random_seed: int = DEFAULT_OTHER_SEED,
    fewshot_random_seed: int = DEFAULT_OTHER_SEED,
    confirm_run_unsafe_code: bool = False,
    log_length_metrics: bool = False,
    metadata: dict[str, Any] | None = None,
    repeats: int | None = None,
    repeat_scoring: dict | None = None,
    task_overrides: dict | None = None,
) -> EvalResults | None:
    """Instantiate and evaluate a model on a list of tasks.

    Args:
        model (str | LM): Name of model or LM object. See
            lm_eval.models.__init__.py for available aliases.
        model_args: String or dict arguments for each model class, e.g.,
            "pretrained=EleutherAI/pythia-1.3B,revision=main" or {"pretrained": "EleutherAI/pythia-1.3B"}.
            Ignored if ``model`` argument is a LM object.
        tasks (list[str | dict | Task]): List of task names or Task objects.
            Task objects will be taken to have name task.EVAL_HARNESS_NAME if defined
            and type(task).__name__ otherwise.
        num_fewshot (int): Number of examples in few-shot context.
        batch_size (int | str | None): Batch size for model.
        max_batch_size (int | None): Maximal batch size to try with automatic
            batch size detection.
        device (str | None): PyTorch device (e.g. "cpu" or "cuda:0") for running
            models.
        use_cache (str | None): A path to a sqlite db file for caching model
            responses. `None` if not caching.
        cache_requests (bool): Speed up evaluation by caching the building of
            dataset requests (inputs). `None` if not caching.
        rewrite_requests_cache (bool): Rewrites all the request cache if set to
            `True`. `None` if not desired.
        delete_requests_cache (bool): Deletes all the request cache if set to
            `True`. `None` if not desired.
        limit (int | float | None): Limit the number of examples per task (only
            use this for testing). If <1, limit is a percentage of the total
            number of examples.
        samples (dict | None): Dictionary indicating which examples should be
            tested in each task, e.g.,
            {"mmlu_astronomy": [0, 3, 6], "mmlu_anatomy": [1, 4, 7, 10]}.
            Incompatible with `limit`.
        bootstrap_iters (int): Number of iterations for bootstrap statistics, used
            when calculating stderrs. Set to 0 for no stderr calculations to be
            performed.
        check_integrity (bool): Whether to run the relevant part of the test suite
            for the tasks.
        write_out (bool): If True, write out an example document and model input
            for checking task integrity.
        log_samples (bool): If True, write out all model outputs and documents for
            per-sample measurement and post-hoc analysis.
        evaluation_tracker (EvaluationTracker | None): Tracker for logging
            experiment configuration and results.
        system_instruction (str | None): System instruction to be applied to the
            prompt.
        apply_chat_template (bool | str): Specifies whether to apply a chat
            template to the prompt. If set to True, the default chat template is
            applied. If set to a string, applies the specified chat template by
            name. Defaults to False (no chat template applied).
        fewshot_as_multiturn (bool): Whether to provide the fewshot examples as a
            multiturn conversation or a single user turn.
        gen_kwargs (dict | str | None): Arguments for model generation. Ignored
            for all tasks with loglikelihood output_type.
        repeats (int | None): Attempts per document for generative tasks.
        repeat_scoring (dict | None): Run-level repeat scoring policy
            (``enabled``, ``mean``, ``pass_at_k``); see docs/repeated_sampling.md.
        task_overrides (dict | None): Per-task ``repeats`` and ``repeat_scoring``,
            keyed by leaf task name.
        task_manager (TaskManager | None): Task manager instance to use.
        verbosity (str | None): Verbosity level for logging.
        predict_only (bool): If True, only model outputs will be generated and
            returned. Metrics will not be evaluated.
        random_seed (int): Random seed for python's random module. If set to None,
            the seed will not be set.
        numpy_random_seed (int): Random seed for numpy. If set to None, the seed
            will not be set.
        torch_random_seed (int): Random seed for torch. If set to None, the seed
            will not be set.
        fewshot_random_seed (int): Random seed for fewshot sampler random generator.
            If set to None, the seed of generator will be set to None.
        confirm_run_unsafe_code (bool): Whether to confirm running tasks marked
            as unsafe.
        log_length_metrics (bool): If True, aggregate per-response response/thinking
            length (from each Instance's length_info) into per-task metrics in the
            results and W&B, in addition to the always-on thinking-format flags.
            Off by default (length stays per-sample in the logged samples).
        metadata (dict | None): Additional metadata to be added to the task
            manager. Will get passed to the download function of the task.

    Returns:
        dict | None: Dictionary of results, or None if not on rank 0.
    """
    if verbosity is not None:
        eval_logger.info("Setting verbosity through simple_evaluate is deprecated.")
    start_date = time.time()

    if limit is not None and samples is not None:
        raise ValueError(
            "Either 'limit' or 'samples' must be None, but both are not None."
        )

    _NEEDS_CHAT_TEMPLATE = ("inst", "chat")
    if (
        (
            isinstance(model_args, str)
            and any(kw in model_args.lower() for kw in _NEEDS_CHAT_TEMPLATE)
        )
        or (
            isinstance(model_args, dict)
            and any(
                any(kw in str(v).lower() for kw in _NEEDS_CHAT_TEMPLATE)
                for v in model_args.values()
            )
        )
    ) and not apply_chat_template:
        eval_logger.warning(
            wrap_text(
                f"""pretrained={model_args.get("pretrained") if isinstance(model_args, dict) else model_args} appears to be an
                instruct or chat variant but chat template is not applied.
                Recommend setting `apply_chat_template` (optionally `fewshot_as_multiturn`).""",
            )
        )

    if delete_requests_cache:
        eval_logger.info("Deleting requests cache...")
        delete_cache()

    seed_message = []
    if random_seed is not None:
        # See https://github.com/EleutherAI/lm-evaluation-harness/pull/1412
        seed_message.append(f"Setting random seed to {random_seed}")
        random.seed(random_seed)

    if numpy_random_seed is not None:
        seed_message.append(f"Setting numpy seed to {numpy_random_seed}")
        np.random.seed(numpy_random_seed)

    if torch_random_seed is not None:
        seed_message.append(f"Setting torch manual seed to {torch_random_seed}")
        set_torch_seed(torch_random_seed)

    if fewshot_random_seed is not None:
        seed_message.append(f"Setting fewshot manual seed to {fewshot_random_seed}")

    if seed_message:
        eval_logger.info(" | ".join(seed_message))

    if tasks is None:
        tasks = []
    if len(tasks) == 0:
        raise ValueError(
            "No tasks specified, or no tasks found. Please verify the task names."
        )

    if gen_kwargs:
        if isinstance(gen_kwargs, str):
            gen_kwargs = simple_parse_args_string(gen_kwargs)
        eval_logger.warning(
            "generation_kwargs: %s specified through cli, these settings will update set parameters in yaml tasks. Ensure 'do_sample=True' for non-greedy decoding!",
            gen_kwargs,
        )
        if not gen_kwargs:
            gen_kwargs = None

    if isinstance(model, str):
        if model_args is None:
            eval_logger.warning("model_args not specified. Using defaults.")
            model_args = ""

        if isinstance(model_args, dict):
            eval_logger.info(
                "Initializing %s model, with arguments: %s", model, model_args
            )
            lm = lm_eval.api.registry.get_model(model).create_from_arg_obj(
                model_args,
                {
                    "batch_size": batch_size,
                    "max_batch_size": max_batch_size,
                    "device": device,
                },
            )

        else:
            eval_logger.info(
                wrap_text(
                    f"Initializing {model} model, with arguments: {simple_parse_args_string(model_args)}"
                )
            )
            lm = lm_eval.api.registry.get_model(model).create_from_arg_string(
                model_args,
                {
                    "batch_size": batch_size,
                    "max_batch_size": max_batch_size,
                    "device": device,
                },
            )
    else:
        if not isinstance(model, lm_eval.api.model.LM):
            raise TypeError(
                f"The value of `model` passed to simple_evaluate() was of type {type(model)}, but is required to be a subclass of lm_eval.api.model.LM . This may be because you are passing an initialized Hugging Face PreTrainedModel without having wrapped it in `lm_eval.models.huggingface.HFLM(pretrained=my_model)` first."
            )
        eval_logger.info("Using pre-initialized model")
        lm = model

    is_main_process = lm.is_main_process
    cache_rank = lm.cache_rank

    if use_cache is not None:
        eval_logger.info(
            f"Using cache at {use_cache + '_rank' + str(cache_rank) + '.db'}"
        )
        cache_namespace = None
        if isinstance(model, str):
            answer_args = (
                simple_parse_args_string(model_args)
                if isinstance(model_args, str)
                else dict(model_args or {})
            )
            # Request handling and credentials do not change answers, so a
            # resumed run may retune them and keep its cached attempts.
            for key in (
                "num_concurrent",
                "timeout",
                "max_retries",
                "requests_per_minute",
                "auth_token",
                "header",
                "verify_certificate",
                "ca_cert_path",
            ):
                answer_args.pop(key, None)
            cache_namespace = hash_string(
                json.dumps(
                    {
                        "model": model,
                        "args": answer_args,
                        "template": apply_chat_template,
                        "fewshot_as_multiturn": fewshot_as_multiturn,
                        "system": system_instruction,
                    },
                    sort_keys=True,
                    default=handle_non_serializable,
                )
            )
        lm = lm_eval.api.model.CachingLM(
            lm,
            use_cache
            # each rank receives a different cache db.
            # necessary to avoid multiple writes to cache at once
            + "_rank"
            + str(cache_rank)
            + ".db",
            cache_namespace=cache_namespace,
        )

    if task_manager is None:
        metadata = (
            simple_parse_args_string(model_args)
            if isinstance(model_args, str)
            else model_args
            if isinstance(model_args, dict)
            else {}
        ) | (metadata or {})
        task_manager = TaskManager(metadata=metadata)

    # Load tasks - returns {"tasks":.., "groups":..}
    loaded = task_manager.load(tasks)

    repeat_scoring_utils.configure_repeats(
        loaded["tasks"],
        repeats,
        repeat_scoring,
        task_overrides,
        loaded["groups"].values(),
    )
    if predict_only and any(
        repeat_scoring_utils.enabled(task) for task in loaded["tasks"].values()
    ):
        raise ValueError(
            "Repeat scoring grades every attempt; it cannot run with predict_only"
        )

    # Log selected tasks with hierarchy
    _log_selected_tasks(loaded["tasks"], loaded["groups"], task_manager)

    # Apply config overrides to the flat task mapping returned by TaskManager.load().
    for task_name, task_obj in loaded["tasks"].items():
        if task_obj.get_config("output_type") in (
            "generate_until",
            "multi_turn_generate",
        ):
            if gen_kwargs is not None:
                task_obj.set_config(
                    key="generation_kwargs", value=gen_kwargs, update=True
                )
            eval_logger.info(
                f"{task_obj.config.task}: Using gen_kwargs: {task_obj.config.generation_kwargs}"
            )

        if predict_only:
            eval_logger.info(
                "Processing %s in output-only mode. Metrics will not be calculated!",
                task_name,
            )
            # we have to change the class properties post-hoc. This is pretty hacky.
            task_obj.override_metric(metric_name="bypass")

        # override tasks' fewshot values to the provided num_fewshot arg value
        # except if tasks have it set to 0 manually in their configs--then we should never overwrite that
        if num_fewshot is not None:
            if (default_num_fewshot := task_obj.get_config("num_fewshot")) == 0:
                eval_logger.info(
                    "num_fewshot has been set to 0 for %s in its config. Manual configuration will be ignored.",
                    task_name,
                )
            else:
                eval_logger.warning(
                    "Overwriting default num_fewshot of %s from %s to %s",
                    task_name,
                    default_num_fewshot,
                    num_fewshot,
                )
                task_obj.set_config(key="num_fewshot", value=num_fewshot)
        else:
            # if num_fewshot not provided, and the task does not define a default one, default to 0
            if (default_num_fewshot := task_obj.get_config("num_fewshot")) is None:
                task_obj.set_config(key="num_fewshot", value=0)
        # fewshot_random_seed set for tasks, even with a default num_fewshot (e.g. in the YAML file)
        task_obj.set_fewshot_seed(seed=fewshot_random_seed)

    # Rank 0 only — `simple_evaluate` runs on every rank under accelerate/DDP,
    # so guard to avoid one identical warning per process.
    if is_main_process:
        _warn_if_system_prompt_authority_inactive(lm, loaded["tasks"])

    if check_integrity:
        run_task_tests(task_list=tasks)

    if evaluation_tracker is not None:
        evaluation_tracker.general_config_tracker.log_experiment_args(
            model_source=model if isinstance(model, str) else "CUSTOM",
            model_args=model_args or "",
            system_instruction=system_instruction,
            chat_template=lm.chat_template(apply_chat_template)
            if apply_chat_template
            else None,
            fewshot_as_multiturn=fewshot_as_multiturn,
        )

    results = evaluate(
        lm=lm,
        task_dict=loaded,
        limit=limit,
        samples=samples,
        cache_requests=cache_requests,
        rewrite_requests_cache=rewrite_requests_cache,
        bootstrap_iters=bootstrap_iters,
        write_out=write_out,
        log_samples=True if predict_only else log_samples,
        system_instruction=system_instruction,
        apply_chat_template=apply_chat_template,
        fewshot_as_multiturn=fewshot_as_multiturn,
        verbosity=verbosity,
        confirm_run_unsafe_code=confirm_run_unsafe_code,
        log_length_metrics=log_length_metrics,
    )
    if verbosity is not None:
        setup_logging(verbosity=verbosity)

    if is_main_process:
        if isinstance(model, str):
            model_name = model
        elif hasattr(model, "config") and hasattr(model.config, "_name_or_path"):
            model_name = model.config._name_or_path
        else:
            model_name = type(model).__name__

        # add info about the model and few shot config
        results["config"] = {
            "model": model_name,
            "model_args": model_args,
        }
        # add more detailed model info if available
        if hasattr(lm, "get_model_info"):
            results["config"].update(lm.get_model_info())  # type: ignore
        # add info about execution
        results["config"].update(
            {
                "batch_size": batch_size,
                "batch_sizes": (
                    list(lm.batch_sizes.values()) if hasattr(lm, "batch_sizes") else []  # type: ignore
                ),
                "device": device,
                "use_cache": use_cache,
                "limit": limit,
                "bootstrap_iters": bootstrap_iters,
                "gen_kwargs": gen_kwargs,
                "random_seed": random_seed,
                "numpy_seed": numpy_random_seed,
                "torch_seed": torch_random_seed,
                "fewshot_seed": fewshot_random_seed,
            }
        )
        results["git_hash"] = get_git_commit_hash()
        results["date"] = start_date
        add_env_info(results)  # additional environment info to results
        add_tokenizer_info(results, lm)  # additional info about tokenizer
        return results
    else:
        return None


@positional_deprecated
def evaluate(
    lm: LM,
    task_dict: TaskDict | _NestedDict,
    limit: int | None = None,
    samples: dict[str, list[int]] | None = None,
    cache_requests: bool = False,
    rewrite_requests_cache: bool = False,
    bootstrap_iters: int | None = 100000,
    write_out: bool = False,
    log_samples: bool = True,
    system_instruction: str | None = None,
    apply_chat_template: bool | str = False,
    fewshot_as_multiturn: bool = False,
    verbosity: str = "INFO",
    confirm_run_unsafe_code: bool = False,
    log_length_metrics: bool = False,
) -> EvalResults | None:
    """Instantiate and evaluate a model on a list of tasks.

    Args:
        lm (LM): Language Model.
        task_dict (TaskDict): Dictionary returned by TaskManager.load() containing
            'tasks', 'groups', and 'group_map' entries.
        limit (int | None): Limit the number of examples per task (only use this
            for testing).
        samples (dict | None): Dictionary indicating which examples should be
            tested in each task, e.g.,
            {"mmlu_astronomy": [0, 3, 6], "mmlu_anatomy": [1, 4, 7, 10]}.
        cache_requests (bool): Speed up evaluation by caching the building of
            dataset requests.
        rewrite_requests_cache (bool): Rewrites all the request cache if set to
            `True`.
        bootstrap_iters (int | None): Number of iterations for bootstrap
            statistics, used when calculating stderr. Set to 0 for skipping all
            stderr calculations.
        write_out (bool): If True, write out an example document and model input
            for checking task integrity.
        log_samples (bool): If True, write out all model outputs and documents
            for per-sample measurement and post-hoc analysis.
        system_instruction (str | None): System instruction to be applied to the
            prompt.
        apply_chat_template (bool | str): Specifies whether to apply a chat
            template to the prompt. If set to True, the default chat template is
            applied. If set to a string, applies the specified chat template by
            name. Defaults to False (no chat template applied).
        fewshot_as_multiturn (bool): Whether to provide the fewshot examples as a
            multiturn conversation or a single user turn.
        verbosity (str): Verbosity level for logging. (no-op, deprecated)
        confirm_run_unsafe_code (bool): Whether to confirm running tasks marked
            as unsafe.
        log_length_metrics (bool): If True, also aggregate per-response response/thinking
            length (from each Instance's length_info) into per-task metrics, alongside
            the always-on thinking-format flags. Off by default.

    Returns:
        dict | None: Dictionary of results, or None if not on rank 0.
    """
    if limit is not None and samples is not None:
        raise ValueError(
            "Either 'limit' or 'samples' must be None, but both are not None."
        )
    if samples is not None:
        eval_logger.info(f"Evaluating examples for tasks {list(samples.keys())}")
    # tracks all Instances/requests a model must generate output on.
    requests = defaultdict(list)
    # stores the amount to pad out reqs per req. type for ordinary distributed
    # models. Adapters with cross-rank forward collectives are aligned below.
    padding_requests = defaultdict(int)

    # Initialize groups and tasks
    # handle back_comp. Assume if "tasks" not present, then using old nested.
    if "tasks" not in task_dict:
        groups, eval_tasks = _handle_back_comp(cast("_NestedDict", task_dict))
    else:
        task_dict = cast("TaskDict", task_dict)
        groups, eval_tasks = task_dict.get("groups", {}), task_dict.get("tasks", {})

    repeat_scoring_utils.configure_repeats(eval_tasks)
    repeat_scoring_utils.check_scope(eval_tasks, groups, lm)

    # Initialize accumulators for per-sample metrics and logged samples
    eval_results_acc: dict[str, ResultAcc] = {
        task_name: {
            "task": task_obj,
            "raw_metrics": defaultdict(list),
            "logged_samples": [],
        }
        for task_name, task_obj in eval_tasks.items()
    }
    if not log_samples and not all(
        "bypass" not in getattr(task_obj, "_metric_fn_list", {})
        for task_obj in eval_tasks.values()
    ):
        raise ValueError("log_samples must be True for 'bypass' metric-only tasks")

    # validation checks:
    # 1.are we running code that is marked as unsafe.
    # 2.are we running multimodal task <-> non-multimodal model class, or vice-versa.
    incompatible_tasks = []
    for task_name, task in eval_tasks.items():
        if getattr(task, "UNSAFE_CODE", False) and not confirm_run_unsafe_code:
            raise ValueError(
                f"Attempted to run task: {task_name} which is marked as unsafe. Set confirm_run_unsafe_code=True to run this task."
            )

        if getattr(task, "MULTIMODAL", False) and not getattr(lm, "MULTIMODAL", False):
            incompatible_tasks.append(task_name)
    if len(incompatible_tasks) > 0 and not getattr(lm, "MULTIMODAL", False):
        raise ValueError(
            f"Attempted to run tasks: {incompatible_tasks} which require multimodal input, but the selected model type does not currently implement this. Multimodal support is currently restricted to the ['hf-multimodal', 'vllm-vlm'] model type."
        )
    # end validation check

    # Cache the limit arg.
    requires_uniform_request_groups = getattr(
        lm, "requires_uniform_request_groups", False
    )
    limit_arg = limit
    limits = []
    for task_name, task in eval_tasks.items():
        limit = get_sample_size(task, limit_arg)
        limits.append(limit)
        task.build_all_requests(
            limit=limit,
            samples=samples.get(task_name, None) if samples is not None else samples,
            rank=lm.rank,
            world_size=lm.world_size,
            cache_rank=lm.cache_rank,
            cache_requests=cache_requests,
            rewrite_requests_cache=rewrite_requests_cache,
            system_instruction=system_instruction,
            apply_chat_template=bool(apply_chat_template),
            fewshot_as_multiturn=fewshot_as_multiturn,
            chat_template=getattr(lm, "apply_chat_template", None)
            if apply_chat_template
            else None,
            tokenizer_name=getattr(lm, "tokenizer_name", "")
            if apply_chat_template
            else "",
        )
        eval_logger.debug(
            f"Task: {task_name}; number of requests on this rank: {len(task.instances)}"
        )
        if write_out:
            print_writeout(task)
        if lm.world_size > 1 and requires_uniform_request_groups:
            # EP ranks process different data shards but join the same model
            # collectives. Align every task/generation group independently so
            # regrouping inside generate_until cannot change the forward count.
            local_groups = defaultdict(list)
            for instance in task.instances:
                local_groups[_request_group_key(instance)].append(instance)

            gathered_groups = lm.all_gather_object(
                {key: (len(group), group[-1]) for key, group in local_groups.items()}
            )
            group_keys = sorted(set(itertools.chain.from_iterable(gathered_groups)))
            for group_key in group_keys:
                local_group = local_groups[group_key]
                group_size = max(
                    groups.get(group_key, (0, None))[0] for groups in gathered_groups
                )
                # Here we use a real task instance to be able to create our paddings so they have the same rules (because we need each task to have things like the same amount of max gen toks)
                padding_example = next(
                    groups[group_key][1]
                    for groups in gathered_groups
                    if group_key in groups
                )
                requests[group_key[0]].extend(local_group)
                requests[group_key[0]].extend(
                    [padding_example] * (group_size - len(local_group))
                )
        else:
            # Aggregate Instances by LM method requested to get output.
            for instance in task.instances:
                requests[instance.request_type].append(instance)

        if lm.world_size > 1 and not requires_uniform_request_groups:
            import torch

            instances_rnk = torch.tensor(
                len(task._instances) if task._instances else 0, device=lm.device
            )
            gathered_item = lm.all_gather(instances_rnk).cpu().detach().numpy().tolist()
            # "multiple_choice" task types dispatch (several) "loglikelihood" request types
            reqtype = (
                "loglikelihood"
                if task.OUTPUT_TYPE == "multiple_choice"
                else task.OUTPUT_TYPE
            )
            # compute number of pseudo-batches to pad with (FSDP/DDP require even batches among ranks)
            numpad = max(gathered_item) - gathered_item[lm.rank]
            # todo: may not account for padding in cases like SquadV2 which has multiple req types
            padding_requests[reqtype] += numpad

    ### Run LM on inputs, get all outputs ###
    # Multi-turn requests need a barrier between each generated turn, so handle
    # them outside the normal one-shot dispatch loop.
    multiturn_requests = requests.pop("multi_turn_generate", [])
    if multiturn_requests:
        eval_logger.info("Running multi_turn_generate requests")
        run_multi_turn_rollout(
            lm,
            eval_tasks,
            multiturn_requests,
            apply_chat_template=bool(apply_chat_template),
            chat_template=getattr(lm, "apply_chat_template", None)
            if apply_chat_template
            else None,
        )

    if lm.world_size > 1:
        # Include reqtypes that only exist on other ranks so empty shards still enter.
        gathered_reqtypes = lm.all_gather_object(
            sorted(set(requests) | set(padding_requests))
        )
        all_reqtypes = sorted(set(itertools.chain.from_iterable(gathered_reqtypes)))
        padding_examples = {}
        for reqtype in all_reqtypes:
            # Empty ranks need a real request shape for padding-only forward passes.
            local_example = requests[reqtype][0] if len(requests[reqtype]) > 0 else None
            gathered_examples = lm.all_gather_object(local_example)
            padding_examples[reqtype] = next(
                (example for example in gathered_examples if example is not None),
                None,
            )
    else:
        all_reqtypes = sorted(requests)
        padding_examples = {}

    # execute each type of request
    for reqtype in all_reqtypes:
        reqs = requests[reqtype]
        eval_logger.info("Running %s requests", reqtype)
        # create `K` copies of each request `req` based off `K = req.repeats`
        cloned_reqs = []
        originals = []
        for req in reqs:
            attempts = [req] if req.repeats == 1 else _attempts(req)
            cloned_reqs.extend(attempts)
            originals.extend([req] * len(attempts))

        if (lm.world_size > 1) and (padding_requests[reqtype] > 0):
            padding_req = reqs[-1] if reqs else padding_examples[reqtype]
            if padding_req is None:
                raise ValueError(
                    f"Could not find a padding request for distributed reqtype {reqtype}"
                )
            for _ in range(padding_requests[reqtype]):
                attempts = _attempts(padding_req)
                cloned_reqs.extend(attempts)
                originals.extend([None] * len(attempts))

        # run requests through model
        resps = getattr(lm, reqtype)(cloned_reqs)

        # put responses from model into a list of length K for each request.
        for x, attempt, req in zip(resps, cloned_reqs, originals, strict=True):
            if req is not None:
                req.resps.append(x)
                if attempt is not req:
                    req.length_info.extend(attempt.length_info)

        if lm.world_size > 1:
            lm.barrier()

    RANK = lm.rank
    WORLD_SIZE = lm.world_size
    ### Postprocess outputs ###
    # TODO: del model here, maybe (idea: allow user to specify device of e.g. reward model separately)
    for (task_name, acc), limit in zip(eval_results_acc.items(), limits, strict=True):
        task = acc["task"]

        # Skip post-processing for ranks with no instances (data parallel with
        # small datasets, or multi_turn_generate when world_size > docs-for-task,
        # leaving some ranks an empty shard). Must come BEFORE apply_filters():
        # Filter.apply does `zip(*(... for inst in instances))`, which raises
        # `ValueError: not enough values to unpack` on an empty instance list.
        # The gather will collect empty results from this rank.
        if len(task.instances) == 0:
            continue

        scored = repeat_scoring_utils.enabled(task)
        if scored:
            repeat_scoring_utils.apply_repeat_filters(task)
        else:
            task.apply_filters()

        ### Collect values of metrics on all datapoints ###
        # # unpack results and sort back in order and return control to Task
        # TODO: make it possible to use a different metric per filter
        # Pre-process task.instances to group by doc_id
        instances_by_doc_id = defaultdict(list)
        for instance in task.instances:
            instances_by_doc_id[instance.doc_id].append(instance)
        # Sort instances within each group
        for instances in instances_by_doc_id.values():
            instances.sort(key=lambda x: x.idx)
        # iterate over different filters used
        for filter_key in task.instances[0].filtered_resps:
            indices = samples.get(task_name, None) if samples is not None else None
            doc_iterator = task.doc_iterator(
                rank=RANK,
                limit=limit,
                world_size=WORLD_SIZE,
                samples=indices,
            )
            for doc_id, doc in doc_iterator:
                doc_id_true = indices[doc_id] if indices else doc_id
                requests = instances_by_doc_id[doc_id]
                metrics = (
                    repeat_scoring_utils.score_attempts(task, doc, requests, filter_key)
                    if scored
                    else task.process_results(
                        doc, [req.filtered_resps[filter_key] for req in requests]
                    )
                )
                if log_samples:
                    target = task.doc_to_target(doc)
                    example = {
                        "doc_id": doc_id_true,
                        "doc": doc,
                        "target": target,
                        "arguments": [req.args for req in requests],
                        "resps": [req.resps for req in requests],
                        "filtered_resps": [
                            req.filtered_resps[filter_key] for req in requests
                        ],
                        # Per-response generation info (see Instance.length_info).
                        "length_info": [req.length_info for req in requests],
                        "filter": filter_key,
                        "metrics": list(metrics.keys()),
                        "doc_hash": hash_string(
                            json.dumps(
                                requests[0].doc,
                                indent=2,
                                default=handle_non_serializable,
                                ensure_ascii=False,
                            )
                        ),
                        "prompt_hash": hash_string(requests[0].arguments[0]),
                        "target_hash": hash_string(str(target)),
                    }
                    if scored:
                        example["repeat_indices"] = list(
                            range(task.get_config("repeats"))
                        )
                    example.update(metrics)
                    acc["logged_samples"].append(example)
                for metric, value in metrics.items():
                    acc["raw_metrics"][(metric, filter_key)].append(value)

    # Promote per-response generation info into the upstream ResultAcc before the
    # distributed gather. This is independent of sample logging.
    for acc in eval_results_acc.values():
        promote_generation_info_metrics(acc, include_length=log_length_metrics)

    if WORLD_SIZE > 1:
        # Gather all sample metrics across ranks, keyed by task name.
        if log_samples:
            rank_samples = {
                task_name: acc["logged_samples"]
                for task_name, acc in eval_results_acc.items()
            }
            all_samples = lm.gather_object(rank_samples, dst=0)
            if lm.is_main_process:
                for task_name, acc in eval_results_acc.items():
                    acc["logged_samples"] = list(
                        itertools.chain.from_iterable(
                            rank_data[task_name]
                            for rank_data in all_samples  # type: ignore
                        )
                    )

        rank_metrics = {
            task_name: dict(acc["raw_metrics"])
            for task_name, acc in eval_results_acc.items()
        }
        all_metrics = lm.gather_object(rank_metrics, dst=0)
        if lm.is_main_process:
            for task_name, acc in eval_results_acc.items():
                metric_keys = {
                    metric_key
                    for rank_data in all_metrics  # type: ignore[union-attr]
                    for metric_key in rank_data[task_name]
                }
                for metric_key in metric_keys:
                    acc["raw_metrics"][metric_key] = list(
                        itertools.chain.from_iterable(
                            rank_data[task_name].get(metric_key, [])
                            for rank_data in all_metrics  # type: ignore
                        )
                    )

    if lm.is_main_process:
        res = _process_results(eval_results_acc, groups, bootstrap_iters)

        samples = None
        if log_samples:
            samples = res.samples
            if LMEVAL_HASHMM and hasattr(lm, "MULTIMODAL"):
                samples = hash_dict_images(samples)

        results = res._to_eval_results(samples=samples)
        for name, protocol in results.get("repeat_protocols", {}).items():
            protocol["seed_support"] = lm.repeat_seed_support
            if name in eval_tasks:
                # API models sample by temperature; they do not send do_sample.
                gen_kwargs = eval_tasks[name].get_config("generation_kwargs") or {}
                protocol["sampling_enabled"] = (
                    float(gen_kwargs.get("temperature") or 0) > 0
                )
        model_metrics = lm.get_model_metrics()
        if model_metrics:
            results["model_metrics"] = model_metrics
        return results
    else:
        return None
