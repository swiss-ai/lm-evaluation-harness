from unittest.mock import MagicMock, patch

import pytest

from lm_eval import tasks
from lm_eval.api.instance import Instance


task_manager = tasks.TaskManager()


class TestVLLMValidation:
    """Tests for VLLM constructor validation."""

    vllm = pytest.importorskip("vllm")

    def test_data_parallel_with_expert_parallel_raises(self):
        """data_parallel_size > 1 with enable_expert_parallel=True must raise."""
        from lm_eval.models.vllm_causallms import VLLM

        with (
            patch.multiple(
                "lm_eval.models.vllm_causallms",
                find_spec=lambda name: None if name == "ray" else MagicMock(),
                LLM=MagicMock(),
                get_tokenizer=MagicMock(return_value=MagicMock()),
            ),
            patch("transformers.AutoConfig.from_pretrained", MagicMock()),
            pytest.raises(ValueError, match=r"data_parallel_size > 1.*expert_parallel"),
        ):
            VLLM(
                pretrained="mock-model",
                data_parallel_size=2,
                enable_expert_parallel=True,
            )

    @pytest.mark.parametrize(
        ("kwargs", "expected"),
        [
            ({}, None),
            ({"enable_thinking": False}, False),
            ({"enable_thinking": True}, True),
            ({"chat_template_args": {"enable_thinking": False}}, False),
        ],
    )
    def test_enable_thinking_forwarded_only_when_set(self, kwargs, expected):
        """Unset leaves the template default: no enable_thinking kwarg reaches it."""
        from lm_eval.models.vllm_causallms import VLLM

        tokenizer = MagicMock()
        tokenizer.chat_template = None
        with (
            patch.multiple(
                "lm_eval.models.vllm_causallms",
                LLM=MagicMock(),
                get_tokenizer=MagicMock(return_value=tokenizer),
                configure_pad_token=lambda tok, **_: tok,
            ),
            patch("transformers.AutoConfig.from_pretrained", MagicMock()),
        ):
            lm = VLLM(pretrained="mock-model", **kwargs)
        lm.apply_chat_template([{"role": "user", "content": "hi"}])
        rendered = tokenizer.apply_chat_template.call_args.kwargs
        assert lm.enable_thinking is expected
        if expected is None:
            assert "enable_thinking" not in rendered
        else:
            assert rendered["enable_thinking"] is expected

    def test_generate_until_unconditional_token_counts(self):
        from types import SimpleNamespace

        from lm_eval.api.model import CacheHook
        from lm_eval.models.vllm_causallms import VLLM

        class _Tok:
            eos_token = "<eos>"  # noqa: S105
            eos_token_id = 0

            def encode(self, text, add_special_tokens=False):
                return text.split()

            def decode(self, token_id):
                return "<eos>"

        lm = VLLM.__new__(VLLM)
        lm._rank = 0
        lm._world_size = 1
        lm.batch_size = 4
        lm.tokenizer = _Tok()
        lm._max_length = 1024
        lm._max_gen_toks = 64
        lm.truncation_side = "left"
        lm.add_bos_token = False
        lm.think_start_token = "<think>"  # noqa: S105
        lm.think_end_token = "</think>"  # noqa: S105
        lm.think_open_prefilled = False
        lm.track_thinking_metrics = True
        lm.cache_hook = CacheHook(None)
        lm.tok_encode = lambda xs, **kw: (
            xs.split() if isinstance(xs, str) else [x.split() for x in xs]
        )

        def _out(text, n_out, n_in, finish_reason):
            return SimpleNamespace(
                prompt_token_ids=[1] * n_in,
                outputs=[
                    SimpleNamespace(
                        text=text,
                        token_ids=[2] * n_out,
                        finish_reason=finish_reason,
                    )
                ],
            )

        lm._model_generate = MagicMock(
            return_value=[
                _out("<think>a b</think> ans", 6, 10, "stop"),
                _out("<think>cut off mid thought", 64, 12, "length"),
                _out("no open </think> ans", 5, 8, "stop"),
                _out("direct answer", 2, 9, "stop"),
            ]
        )

        reqs = [
            Instance(
                request_type="generate_until",
                doc={},
                arguments=(f"p{i}", {"until": []}),
                idx=i,
                metadata=("t", i, 1),
            )
            for i in range(4)
        ]
        VLLM.generate_until(lm, reqs, disable_tqdm=True)

        n = reqs[0].length_info[0]
        assert (
            n["input_tokens"],
            n["response_length_tokens"],
            n["total_tokens"],
            n["thinking_length_tokens"],
        ) == (10, 6, 16, 2)

        t = reqs[1].length_info[0]
        assert (
            t["input_tokens"],
            t["response_length_tokens"],
            t["total_tokens"],
            t["thinking_length_tokens"],
        ) == (12, 64, 76, 64)
        assert t["thinking_length_chars"] == t["response_length_chars"]

        m = reqs[2].length_info[0]
        assert m["thinking_length_tokens"] == 3
        assert m["thinking_length_chars"] == len("no open </think>")

        nt = reqs[3].length_info[0]
        assert nt["thinking_length_tokens"] == 0
        assert nt["thinking_length_chars"] == 0
        assert nt["total_tokens"] == 11


@pytest.mark.skip(reason="requires CUDA")
class Test_VLLM:
    vllm = pytest.importorskip("vllm")
    try:
        from lm_eval.models.vllm_causallms import VLLM

        LM = VLLM(pretrained="EleutherAI/pythia-70m")
    except ModuleNotFoundError:
        pass
    # torch.use_deterministic_algorithms(True)
    task_list = task_manager.load(["arc_easy", "gsm8k", "wikitext"])["tasks"]
    multiple_choice_task = task_list["arc_easy"]  # type: ignore
    multiple_choice_task.build_all_requests(
        samples=list(range(10)), rank=0, world_size=1
    )  # the first 10 docs: the expected values below are theirs
    MULTIPLE_CH: list[Instance] = multiple_choice_task.instances
    generate_until_task = task_list["gsm8k"]  # type: ignore
    generate_until_task._config.generation_kwargs["max_gen_toks"] = 10
    generate_until_task.build_all_requests(
        samples=list(range(10)), rank=0, world_size=1
    )  # the first 10 docs: the expected values below are theirs
    generate_until: list[Instance] = generate_until_task.instances
    rolling_task = task_list["wikitext"]  # type: ignore
    rolling_task.build_all_requests(
        samples=list(range(10)), rank=0, world_size=1
    )  # the first 10 docs: the expected values below are theirs
    ROLLING: list[Instance] = rolling_task.instances

    # TODO: make proper tests
    def test_logliklihood(self) -> None:
        res = self.LM.loglikelihood(self.MULTIPLE_CH)
        assert len(res) == len(self.MULTIPLE_CH)
        for x in res:
            assert isinstance(x[0], float)

    def test_generate_until(self) -> None:
        res = self.LM.generate_until(self.generate_until)
        assert len(res) == len(self.generate_until)
        for x in res:
            assert isinstance(x, str)

    def test_logliklihood_rolling(self) -> None:
        res = self.LM.loglikelihood_rolling(self.ROLLING)
        for x in res:
            assert isinstance(x, float)

    def test_loglikelihood_rejects_enable_thinking(self) -> None:
        with patch.object(self.LM, "enable_thinking", True):
            with pytest.raises(ValueError) as exc_info:
                self.LM.loglikelihood(self.MULTIPLE_CH)
            assert "arc_easy" in str(exc_info.value)
            assert "enable_thinking=True" in str(exc_info.value)
