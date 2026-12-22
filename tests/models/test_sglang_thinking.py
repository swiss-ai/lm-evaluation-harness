from unittest.mock import MagicMock, patch

import pytest

from lm_eval.api.instance import Instance
from lm_eval.api.model import CacheHook, TemplateLM
from lm_eval.models.sglang_causallms import SGLangLM


@pytest.mark.parametrize(
    ("enable_thinking", "raises"), [(True, True), (False, False), (None, False)]
)
def test_loglikelihood_rejects_only_explicit_enable_thinking(enable_thinking, raises):
    """Matches vllm/hf: only an explicit True blocks loglikelihood tasks."""
    lm = MagicMock(spec=SGLangLM)
    lm.enable_thinking = enable_thinking
    request = MagicMock(spec=Instance)
    request.task_name = "arc_easy"
    with patch.object(TemplateLM, "loglikelihood", return_value=[]) as parent:
        if raises:
            with pytest.raises(ValueError, match="arc_easy"):
                SGLangLM.loglikelihood(lm, [request])
            parent.assert_not_called()
        else:
            assert SGLangLM.loglikelihood(lm, [request]) == []
            parent.assert_called_once()


def test_sglang_generate_until_unconditional_token_counts():
    class _Tok:
        eos_token_id = 0

        def encode(self, text, add_special_tokens=False):
            return text.split()

        def decode(self, token_id):
            return "<eos>"

    lm = SGLangLM.__new__(SGLangLM)
    lm._rank = 0
    lm._world_size = 1
    lm.batch_size = 4
    lm.tokenizer = _Tok()
    lm._max_length = 1024
    lm._max_gen_toks = 64
    lm.add_bos_token = False
    lm.think_start_token = "<think>"  # noqa: S105
    lm.think_end_token = "</think>"  # noqa: S105
    lm.think_open_prefilled = False
    lm.track_thinking_metrics = True
    lm.cache_hook = CacheHook(None)
    lm.tok_encode = lambda xs, **kw: (
        xs.split() if isinstance(xs, str) else [x.split() for x in xs]
    )
    lm.modify_gen_kwargs = lambda kw: kw

    outputs = [
        {
            "text": "<think>a b</think> ans",
            "meta_info": {
                "prompt_tokens": 10,
                "completion_tokens": 6,
                "finish_reason": {"type": "stop"},
            },
        },
        {
            "text": "<think>cut off mid thought",
            "meta_info": {
                "prompt_tokens": 12,
                "completion_tokens": 64,
                "finish_reason": {"type": "length"},
            },
        },
        {
            "text": "no open </think> ans",
            "meta_info": {
                "prompt_tokens": 8,
                "completion_tokens": 5,
                "finish_reason": {"type": "stop"},
            },
        },
        {
            "text": "direct answer",
            "meta_info": {
                "prompt_tokens": 9,
                "completion_tokens": 2,
                "finish_reason": {"type": "stop"},
            },
        },
    ]
    lm._model_generate = MagicMock(return_value=outputs)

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
    SGLangLM.generate_until(lm, reqs, disable_tqdm=True)

    # Normal well-formed
    n = reqs[0].length_info[0]
    assert n["input_tokens"] == 10
    assert n["response_length_tokens"] == 6
    assert n["total_tokens"] == 16
    assert n["thinking_length_tokens"] == 2  # ["<think>a", "b</think>"]
    assert "thinking_length_chars" in n

    # Truncated mid-thought: counts full response across all units
    t = reqs[1].length_info[0]
    assert t["input_tokens"] == 12
    assert t["response_length_tokens"] == 64
    assert t["total_tokens"] == 76
    assert t["thinking_length_tokens"] == 64
    assert t["thinking_length_chars"] == t["response_length_chars"]
    assert t["thinking_length_words"] == t["response_length_words"]

    # Malformed (no open) but closed: still counts thinking_length_*
    m = reqs[2].length_info[0]
    assert m["thinking_length_tokens"] == 3  # ["no", "open", "</think>"]
    assert m["thinking_length_chars"] == len("no open </think>")

    # Non-thinking: 0 across all thinking units
    nt = reqs[3].length_info[0]
    assert nt["thinking_length_tokens"] == 0
    assert nt["thinking_length_chars"] == 0
    assert nt["thinking_length_words"] == 0
    assert nt["response_length_tokens"] == 2
    assert nt["total_tokens"] == 11
