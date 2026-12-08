import json
import logging
import os
from functools import cached_property
from operator import itemgetter
from typing import Any

import requests
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

from lm_eval.api.registry import register_model
from lm_eval.models.api_models import (
    Generation,
    JsonChatStr,
    PrefixedChat,
    TemplateAPI,
)
from lm_eval.models.utils import cap_stop_sequences, handle_stop_sequences


eval_logger = logging.getLogger(__name__)

# Separates a chat response's text from its structured tool calls (JSON) in the
# string generate_until returns; tasks that send "tools" split on it.
TOOL_CALLS_MARKER = "<|lm_eval_tool_calls|>"


def _is_transient(error: BaseException) -> bool:
    """Whether a request that failed this way may succeed when sent again."""
    if isinstance(error, (requests.ConnectionError, requests.Timeout)):
        return True
    status = getattr(getattr(error, "response", None), "status_code", None)
    return status in (429, 500, 502, 503, 504)


@register_model("local-completions")
class LocalCompletionsAPI(TemplateAPI):
    def __init__(
        self,
        base_url=None,
        tokenizer_backend="auto",
        verify_certificate=True,
        ca_cert_path=None,
        auth_token=None,
        max_stop_sequences=4,
        **kwargs,
    ):
        # Stop strings per request the server accepts (OpenAI's and vLLM's
        # default: 4); a longer list is trimmed (cap_stop_sequences). 0 sends
        # the task's list as it is.
        self.max_stop_sequences = int(max_stop_sequences or 0)
        # Auto-detect tokenizer backend
        if tokenizer_backend == "auto":
            if base_url:
                from lm_eval.utils import check_remote_tokenizer_support

                if check_remote_tokenizer_support(
                    base_url,
                    verify_certificate=verify_certificate,
                    ca_cert_path=ca_cert_path,
                    auth_token=auth_token,
                ):
                    eval_logger.info(
                        "Auto-detected remote tokenizer support. Using remote tokenizer backend."
                    )
                    tokenizer_backend = "remote"
                else:
                    eval_logger.info(
                        "Remote tokenizer not supported. Using huggingface tokenizer backend."
                    )
                    tokenizer_backend = "huggingface"
            else:
                eval_logger.warning(
                    "No base_url provided. Using huggingface tokenizer backend."
                )
                tokenizer_backend = "huggingface"

        super().__init__(
            base_url=base_url,
            tokenizer_backend=tokenizer_backend,
            verify_certificate=verify_certificate,
            ca_cert_path=ca_cert_path,
            auth_token=auth_token,
            **kwargs,
        )

    def apply_chat_template(
        self,
        chat_history: list[dict[str, str]],
        add_generation_prompt: bool = True,
        **kwargs,
    ):
        # The /v1/completions endpoint takes a flat string prompt, never a
        # messages array -- so whenever a local HF tokenizer is available we
        # can render the template to text ourselves, regardless of
        # tokenized_requests (which only controls whether *that* string then
        # gets sent as token IDs or decoded back to text). Without this
        # override, TemplateAPI falls back to JsonChatStr whenever
        # tokenized_requests=False, which breaks loglikelihood tasks
        # (_encode_pair needs a real str to .rstrip()) and produces an
        # invalid completions payload for generate_until.
        #
        # Note this template is resolved independently, client-side, from
        # whatever the serving engine was actually launched with -- if the
        # server is running a custom --chat-template override that differs
        # from this tokenizer's own bundled default, this will silently
        # score against a different template than what real inference
        # traffic sees. They match as long as serving wasn't given an
        # explicit template override.
        #
        # Extra kwargs come from tasks that render tool schemas into the prompt
        # (e.g. a task passing tools=[...]).
        if self.tokenizer_backend == "huggingface":
            full = self.tokenizer.apply_chat_template(
                chat_history,
                tokenize=False,
                add_generation_prompt=add_generation_prompt,
                continue_final_message=not add_generation_prompt,
                **self.chat_template_args,
                **kwargs,
            )
            if add_generation_prompt:
                return full
            return self._prefixed_prompt(
                chat_history,
                lambda history, add_generation_prompt: (
                    self.tokenizer.apply_chat_template(
                        history,
                        tokenize=False,
                        add_generation_prompt=add_generation_prompt,
                        continue_final_message=not add_generation_prompt,
                        **self.chat_template_args,
                        **kwargs,
                    )
                ),
                full,
            )
        return super().apply_chat_template(
            chat_history, add_generation_prompt, **kwargs
        )

    def _create_payload(
        self,
        messages: list[list[int]] | list[dict] | list[str] | str,
        generate=False,
        gen_kwargs: dict | None = None,
        seed: int = 1234,
        eos=None,
        **kwargs,
    ) -> dict:
        if generate:
            gen_kwargs.pop("do_sample", False)
            if "max_tokens" in gen_kwargs:
                max_tokens = gen_kwargs.pop("max_tokens")
            else:
                max_tokens = gen_kwargs.pop("max_gen_toks", self._max_gen_toks)
            temperature = gen_kwargs.pop("temperature", 0)
            stop = cap_stop_sequences(
                handle_stop_sequences(gen_kwargs.pop("until", None), eos),
                self.max_stop_sequences,
                eos,
            )
            return {
                "prompt": messages,
                "model": self.model,
                "max_tokens": max_tokens,
                "temperature": temperature,
                "stop": stop,
                "seed": seed,
                # reasoning markers made of special tokens (see TemplateAPI)
                **({"skip_special_tokens": False} if self.keep_special_tokens else {}),
                **({"add_special_tokens": False} if self.bos_by_client else {}),
                **gen_kwargs,
            }
        else:
            return {
                "model": self.model,
                "prompt": messages,
                "temperature": 0,
                "max_tokens": 1,
                "logprobs": 1,
                "seed": seed,
                "echo": True,
                **({"add_special_tokens": False} if self.bos_by_client else {}),
            }

    @staticmethod
    def parse_logprobs(
        outputs: dict | list[dict],
        tokens: list[list[int]] | None = None,
        ctxlens: list[int] | None = None,
        **kwargs,
    ) -> list[tuple[float, bool]]:
        res = []
        if not isinstance(outputs, list):
            outputs = [outputs]
        # One token list per request, in the same order as the choices across
        # all outputs. Without them (or with untokenized inputs) fall back to
        # slicing from the start.
        inputs = iter(tokens) if tokens else None
        for out in outputs:
            for choice, ctxlen in zip(
                sorted(out["choices"], key=itemgetter("index")),
                ctxlens,
                strict=False,
            ):
                assert ctxlen > 0, "Context length must be greater than 0"
                start = ctxlen
                toks = next(inputs, None) if inputs is not None else None
                if isinstance(toks, list) and toks and isinstance(toks[0], int):
                    # The echoed prompt ends with the continuation and then the
                    # one generated token, so anchor the continuation at the
                    # end: the server may tokenize the start differently from
                    # the local tokenizer that counted ctxlen (e.g. adding its
                    # own BOS before a chat template's), which would otherwise
                    # shift the slice into the context.
                    n_cont = len(toks) - ctxlen
                    start = len(choice["logprobs"]["token_logprobs"]) - 1 - n_cont
                logprobs = sum(choice["logprobs"]["token_logprobs"][start:-1])
                tokens_logprobs = choice["logprobs"]["token_logprobs"][start:-1]
                top_logprobs = choice["logprobs"]["top_logprobs"][start:-1]
                is_greedy = True
                for tok, top in zip(tokens_logprobs, top_logprobs, strict=False):
                    if tok != max(top.values()):
                        is_greedy = False
                        break
                res.append((logprobs, is_greedy))
        return res

    @staticmethod
    def parse_generations(outputs: dict | list[dict], **kwargs) -> list[str]:
        res = []
        if not isinstance(outputs, list):
            outputs = [outputs]
        for out in outputs:
            tmp = [None] * len(out["choices"])
            for choices in out["choices"]:
                tmp[choices["index"]] = choices["text"]
            res = res + tmp
        return res

    @property
    def api_key(self):
        return os.environ.get("OPENAI_API_KEY", "")


# The choice key of a response made up for a prompt that was not sent.
_UNSENT = "lm_eval_unsent"


def _unsent_response() -> dict:
    return {"choices": [{"index": 0, "message": {"content": ""}, _UNSENT: True}]}


@register_model("local-chat-completions")
class LocalChatCompletion(LocalCompletionsAPI):
    """
    Minimal chat-completions wrapper.
    - Only accepts messages as list[dict].
    - No tokenization or template logic.
    - Use with --apply_chat_template or ensure upstream formats messages correctly.
    """

    def __init__(
        self,
        base_url=None,
        tokenizer_backend=None,
        tokenized_requests=None,
        verify_certificate=True,
        ca_cert_path=None,
        auth_token=None,
        # With a reasoning close known: what a reasoning that never closed answers,
        # "keep" (its text, as on completions) or "empty".
        unfinished_reasoning: str = "keep",
        # Send an answer's reasoning back (`reasoning`, vLLM's field) when the answer returns
        # in the history of a multi-turn task; the server's renderer must take it.
        replay_reasoning: bool = False,
        # With clamp_gen_toks: a prompt that leaves no room in the context isn't sent;
        # it answers empty, flagged generation_prompt_too_long.
        skip_overlong_prompts: bool = False,
        **kwargs,
    ):
        super().__init__(
            base_url=base_url,
            tokenizer_backend=tokenizer_backend,
            tokenized_requests=tokenized_requests,
            verify_certificate=verify_certificate,
            ca_cert_path=ca_cert_path,
            auth_token=auth_token,
            **kwargs,
        )
        if unfinished_reasoning not in ("keep", "empty"):
            raise ValueError(
                f"unfinished_reasoning must be 'keep' or 'empty', got {unfinished_reasoning!r}"
            )
        self.unfinished_reasoning = unfinished_reasoning
        self.replay_reasoning = bool(replay_reasoning)
        self.skip_overlong_prompts = bool(skip_overlong_prompts)
        self._inline_replay: bool | None = None  # see _replays_inline
        if (self.unfinished_reasoning == "empty" or self.replay_reasoning) and not (
            self.think_start_token and self.think_end_token
        ):
            raise ValueError(
                "unfinished_reasoning=empty and replay_reasoning need think_start_token "
                "and think_end_token: they tell the server's reasoning from its answer."
            )
        if self._batch_size > 1:
            eval_logger.warning(
                "Chat completions does not support batching. Defaulting to batch size 1."
            )
            self._batch_size = 1

    def apply_chat_template(
        self,
        chat_history: list[dict[str, str]],
        add_generation_prompt: bool = True,
        **kwargs,
    ):
        # Always needs list[dict] messages (see _create_payload's assert
        # below) -- never take LocalCompletionsAPI's plain-string override,
        # which would break the assert here regardless of tokenizer_backend.
        # The server renders the template: chat_template_args travel with each
        # request as chat_template_kwargs (see _create_payload), and a closing
        # assistant message is continued there. Task template kwargs (e.g. tools)
        # can't be applied here; tasks send tools as a generation kwarg instead.
        if kwargs:
            raise ValueError(
                "Task template arguments need the chat template rendered "
                "client-side; the chat-completions server renders it, so they "
                f"can't be applied: {sorted(kwargs)}"
            )
        # An earlier answer that still carries its reasoning (see _after_reasoning).
        chat_history = [
            {**message, "reasoning": reasoning}
            if (reasoning := getattr(message.get("content"), "reasoning", None))
            else message
            for message in chat_history
        ]
        full = json.dumps(chat_history, ensure_ascii=False)
        if not self._holds_prefix(chat_history):
            return JsonChatStr(full)
        # The prefix belongs after the reasoning: generate_until sends the history
        # without it first, then the reasoning and the prefix (see PrefixedChat).
        return PrefixedChat(
            full,
            json.dumps(chat_history[:-1], ensure_ascii=False),
            (self.think_start_token or "", self.think_end_token),
        )

    def _holds_prefix(self, chat_history: list[dict]) -> bool:
        """Whether the history ends in a task gen_prefix to move after the reasoning."""
        return bool(
            self.after_think_prefix
            and self.think_end_token
            and chat_history
            and chat_history[-1].get("role") == "assistant"
            and isinstance(chat_history[-1].get("content"), str)
            and chat_history[-1]["content"]
        )

    def _continuation_text(self, text: str) -> str:
        # Sent after the close, the continuation has no close of its own: the server's
        # parser files it under `reasoning` (_message_text wraps it in the think
        # tokens). Either field, it is the answer; a reasoning that did close is not.
        if self.think_end_token in text:
            return text.split(self.think_end_token, 1)[1]
        return text.removeprefix(self.think_start_token or "")

    def _continue_after_think(self, texts, prefixed, gen_kwargs_list):
        held = next(
            (
                p
                for text, p in zip(texts, prefixed, strict=True)
                if p is not None and self.think_end_token in str(text)
            ),
            None,
        )
        if held is not None:
            inline = self._replays_inline(held)
            for request in prefixed:
                if request is not None:
                    request.inline = inline
        return super()._continue_after_think(texts, prefixed, gen_kwargs_list)

    def _replays_inline(self, held: PrefixedChat) -> bool:
        """Once per run, how the second request hands the reasoning back: False, in
        the message's ``reasoning`` field; True, written into its text between the
        think tokens, for a template that drops the field (Apertus 1.5). The server
        is asked how it renders both (/tokenize, as vLLM serves it), else the client
        tokenizer's template is. A template that keeps the reasoning neither way
        would have the model answer without it, silently: that raises. So does a
        server that keeps failing: that says nothing about its template."""
        if self._inline_replay is not None:
            return self._inline_replay
        for source, render in (
            ("server", self._server_render),
            ("client tokenizer", self._client_render),
        ):
            try:
                inline = self._replay_form(held, render)
            except Exception as error:  # no /tokenize, no template
                if _is_transient(error):
                    raise
                eval_logger.warning(
                    "gen_prefix after the reasoning: could not render with the "
                    f"{source}'s template ({error!r})."
                )
                continue
            if inline is None:
                raise RuntimeError(
                    f"The {source}'s chat template keeps an assistant message's "
                    "reasoning neither as `reasoning` nor in its text, so a "
                    "gen_prefix after the reasoning would be answered without it. "
                    "Use --api-endpoint completions for these tasks."
                )
            self._inline_replay = inline
            return inline
        eval_logger.warning(
            "gen_prefix after the reasoning: not checked; sending the reasoning as "
            "`reasoning`."
        )
        self._inline_replay = False
        return False

    def _replay_form(self, held: PrefixedChat, render) -> bool | None:
        """Whether ``render`` keeps a probe reasoning sent as a field (False), only
        in the message's text (True), or neither way (None)."""
        start, close = held.markers
        probe = "lm_eval_reasoning_probe"
        # without an open token the text would not read as reasoning
        for inline in (False, True) if start else (False,):
            held.inline = inline
            messages = json.loads(held.after_think(f"{start}{probe}{close}").prompt)
            try:
                rendered = render(messages, continue_final=True)
            except Exception as error:
                # a server refuses with 400; the client template just raises
                status = getattr(getattr(error, "response", None), "status_code", None)
                if not inline or _is_transient(error) or status not in (None, 400):
                    raise
                # the field form rendered, so it is this text that is refused: a
                # template that cuts it leaves nothing to continue
                eval_logger.warning(
                    "gen_prefix after the reasoning: the template cannot continue "
                    f"a text with the reasoning in it ({error!r})."
                )
                return None
            # templates may trim a message's content (GLM drops its last newline)
            content = messages[-1]["content"].strip()
            if inline:
                # right after the generation prompt, as completions would send it
                head = render(messages[:-1], continue_final=False)
                if rendered.startswith(head + content):
                    return True
            else:
                after = rendered.partition(probe)[2]
                between = after[: after.rfind(content)] if content in after else ""
                # With replay_reasoning the think tokens only wrap the server's field,
                # and its renderer closes the reasoning in tokens of its own (the
                # Apertus 2 format); without it they are what the template writes.
                if close in between or (self.replay_reasoning and between.strip()):
                    return False
        return None

    def _server_render(self, messages: list[dict], continue_final: bool) -> str:
        body = {
            "model": self.model,
            "messages": messages,
            "add_generation_prompt": not continue_final,
            "continue_final_message": continue_final,
        }
        if self.chat_template_args:
            body["chat_template_kwargs"] = dict(self.chat_template_args)
        root = (self.base_url or "").partition("/v1/")[0]
        post = retry(
            retry=retry_if_exception(_is_transient),
            stop=stop_after_attempt(self.max_retries),
            wait=wait_exponential(multiplier=0.5, min=1, max=10),
            reraise=True,
        )(self._post)
        tokens = post(body, url=f"{root}/tokenize")["tokens"]
        return post({"model": self.model, "tokens": tokens}, url=f"{root}/detokenize")[
            "prompt"
        ]

    def _client_render(self, messages: list[dict], continue_final: bool) -> str:
        if self.tokenizer_backend != "huggingface" or not getattr(
            self.tokenizer, "chat_template", None
        ):
            raise ValueError("no client chat template")
        # vLLM hands a message's reasoning to the template under both names
        messages = [
            {**m, "reasoning_content": m["reasoning"]} if m.get("reasoning") else m
            for m in messages
        ]
        return self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=not continue_final,
            continue_final_message=continue_final,
            **(self.chat_template_args or {}),
        )

    def _after_reasoning(self, text: str, until) -> str:
        closed = self.think_end_token in text
        if (
            not closed
            and self.unfinished_reasoning == "empty"
            and text.startswith(self.think_start_token)
        ):
            return ""
        answer = super()._after_reasoning(text, until)
        if not (closed and self.replay_reasoning):
            return answer
        # A task puts the returned string into its history as it is.
        replayable = Generation(answer)
        replayable.reasoning = text.rsplit(self.think_end_token, 1)[0].removeprefix(
            self.think_start_token
        )
        return replayable

    @property
    def _flags_overlong_prompts(self) -> bool:
        return self.skip_overlong_prompts and self.clamp_gen_toks

    def _is_overlong(self, payload: dict) -> bool:
        if not (self._flags_overlong_prompts and "messages" in payload):
            return False
        used = self._prompt_token_count(payload["messages"], payload.get("tools"))
        if used is None:
            return False
        return used + self._CLAMP_SLACK_TOKENS >= self._context_limit

    def _send(self, payload: dict) -> dict:
        if self._is_overlong(payload):
            return _unsent_response()
        return super()._send(payload)

    async def _asend(self, session, payload: dict) -> dict:
        if self._is_overlong(payload):
            return _unsent_response()
        return await super()._asend(session, payload)

    def _create_payload(
        self,
        messages: list[dict],
        generate=False,
        gen_kwargs: dict | None = None,
        seed=1234,
        eos=None,
        **kwargs,
    ) -> dict:
        assert isinstance(messages, list) and all(
            isinstance(m, dict) for m in messages
        ), (
            "LocalChatCompletion expects messages as list[dict]. "
            "If you see this error, ensure --apply_chat_template is set or upstream code formats messages correctly."
        )
        gen_kwargs = gen_kwargs or {}
        gen_kwargs.pop("do_sample", False)
        if "max_tokens" in gen_kwargs:
            max_tokens = gen_kwargs.pop("max_tokens")
        else:
            max_tokens = gen_kwargs.pop("max_gen_toks", self._max_gen_toks)
        temperature = gen_kwargs.pop("temperature", 0)
        stop = handle_stop_sequences(gen_kwargs.pop("until", None), eos)
        if not isinstance(stop, (list, tuple)):
            stop = [stop]
        stop = cap_stop_sequences(list(stop), self.max_stop_sequences, eos)
        # Tasks pass tools as a JSON string: gen_kwargs are grouped by value, and a
        # list of dicts isn't hashable (requests with different tools would merge).
        tools = gen_kwargs.pop("tools", None)
        if isinstance(tools, str):
            tools = json.loads(tools)
        payload = {
            "messages": messages,
            "model": self.model,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stop": stop,
            "seed": seed,
            # reasoning markers made of special tokens (see TemplateAPI): without
            # a server-side reasoning parser they come back in the content
            **({"skip_special_tokens": False} if self.keep_special_tokens else {}),
            **gen_kwargs,
        }
        if tools:
            payload["tools"] = tools
        if self.chat_template_args:
            # e.g. enable_thinking / reasoning_effort; vLLM and SGLang apply them
            # when rendering the template.
            payload["chat_template_kwargs"] = dict(self.chat_template_args)
        if messages and messages[-1].get("role") == "assistant":
            # gen_prefix: continue the assistant's started answer (vLLM/SGLang).
            payload["add_generation_prompt"] = False
            payload["continue_final_message"] = True
        return payload

    def parse_generations(self, outputs: dict | list[dict], **kwargs) -> list[str]:
        res = []
        if not isinstance(outputs, list):
            outputs = [outputs]
        for out in outputs:
            try:
                tmp = [None] * len(out["choices"])
                for choices in out["choices"]:
                    text = self._message_text(choices["message"])
                    if text is not None and self._flags_overlong_prompts:
                        text = Generation(text)
                        text.generation_info = {
                            "generation_prompt_too_long": int(_UNSENT in choices)
                        }
                    tmp[choices["index"]] = text
            except (IndexError, KeyError, TypeError) as e:
                # account for cases that generation is blocked by content filter,
                # which is common for Azure OpenAI Service,
                # not sure if need to account for multiple choices
                eval_logger.warning(f"Could not parse generations: {e}")
                tmp = [""]
            res = res + tmp
        return res

    def _message_text(self, message: dict) -> str | None:
        """The response message as one string. The server returns reasoning in its
        own field; with a reasoning close configured it is put back in front of the
        answer between the markers, so the usual strip and thinking metrics apply.
        Reasoning without any answer is left unclosed: the server's parser puts all
        of an unclosed reasoning there, which completions would score as is.
        Structured tool calls follow TOOL_CALLS_MARKER as JSON."""
        text = message.get("content")
        reasoning = message.get("reasoning") or message.get("reasoning_content")
        if reasoning and self.think_end_token:
            text = (
                f"{self.think_start_token or ''}{reasoning}{self.think_end_token}{text or ''}"
                if text or message.get("tool_calls")
                else f"{self.think_start_token or ''}{reasoning}"
            )
        if message.get("tool_calls"):
            text = (
                f"{text or ''}{TOOL_CALLS_MARKER}"
                f"{json.dumps(message['tool_calls'], ensure_ascii=False)}"
            )
        return text

    def tok_encode(
        self,
        string: str | Any,
        left_truncate_len=None,
        add_special_tokens=None,
        **kwargs,
    ) -> list[str] | list[int] | Any:
        return string

    def loglikelihood(self, requests, **kwargs):
        raise NotImplementedError(
            "Loglikelihood is not supported for chat completions. Consider using the completions API instead."
        )


@register_model(
    "openai-completions",
)
class OpenAICompletionsAPI(LocalCompletionsAPI):
    def __init__(
        self,
        base_url="https://api.openai.com/v1/completions",
        tokenizer_backend="tiktoken",
        **kwargs,
    ):
        super().__init__(
            base_url=base_url, tokenizer_backend=tokenizer_backend, **kwargs
        )

    @cached_property
    def api_key(self):
        """Override this property to return the API key for the API request."""
        key = os.environ.get("OPENAI_API_KEY", None)
        if key is None:
            raise ValueError(
                "API key not found. Please set the `OPENAI_API_KEY` environment variable."
            )
        return key

    def loglikelihood(self, requests, **kwargs):
        assert self.model in [
            "babbage-002",
            "davinci-002",
        ], (
            f"Prompt loglikelihoods are only supported by OpenAI's API for {['babbage-002', 'davinci-002']}."
        )
        return super().loglikelihood(requests, **kwargs)

    def chat_template(self, chat_template: bool | str = False) -> str | None:
        return ""


@register_model("openai-chat-completions")
class OpenAIChatCompletion(LocalChatCompletion):
    def __init__(
        self,
        base_url="https://api.openai.com/v1/chat/completions",
        tokenizer_backend=None,
        tokenized_requests=False,
        **kwargs,
    ):
        if "o1" in kwargs.get("model", ""):
            eval_logger.warning(
                "o1 models do not support `stop` and only support temperature=1"
            )

        super().__init__(
            base_url=base_url,
            tokenizer_backend=tokenizer_backend,
            tokenized_requests=tokenized_requests,
            **kwargs,
        )

    @cached_property
    def api_key(self):
        """Override this property to return the API key for the API request."""
        key = os.environ.get("OPENAI_API_KEY", None)
        if key is None:
            raise ValueError(
                "API key not found. Please set the `OPENAI_API_KEY` environment variable."
            )
        return key

    def loglikelihood(self, requests, **kwargs):
        raise NotImplementedError(
            "Loglikelihood (and therefore `multiple_choice`-type tasks) is not supported for chat completions as OpenAI does not provide prompt logprobs. See https://github.com/EleutherAI/lm-evaluation-harness/issues/942#issuecomment-1777836312 or https://github.com/EleutherAI/lm-evaluation-harness/issues/1196 for more background on this limitation."
        )

    def _create_payload(
        self,
        messages: list[dict],
        generate=False,
        gen_kwargs: dict | None = None,
        seed=1234,
        eos="<|endoftext|>",
        **kwargs,
    ) -> dict:
        assert type(messages) is not str, (
            "chat-completions require the --apply_chat_template flag."
        )
        if self.chat_template_args:
            # OpenAI's API takes no chat_template_kwargs; refuse rather than drop.
            raise ValueError(
                "chat_template_args (including enable_thinking) can't be applied "
                f"through OpenAI's chat API: {sorted(self.chat_template_args)}"
            )
        gen_kwargs.pop("do_sample", False)
        if "max_tokens" in gen_kwargs:
            max_tokens = gen_kwargs.pop("max_tokens")
        else:
            max_tokens = gen_kwargs.pop("max_gen_toks", self._max_gen_toks)
        temperature = gen_kwargs.pop("temperature", 0)
        stop = handle_stop_sequences(gen_kwargs.pop("until", ["<|endoftext|>"]), eos)
        if not isinstance(stop, (list, tuple)):
            stop = [stop]
        output = {
            "messages": messages,
            "model": self.model,
            "max_completion_tokens": max_tokens,
            "temperature": temperature,
            "stop": stop[:4],
            "seed": seed,
            **gen_kwargs,
        }
        if (
            "o1" in self.model
            or "5" in self.model
            or "o3" in self.model
            or "o4" in self.model
        ):
            output.pop("stop")
            output["temperature"] = 1
        return output


@register_model("azure-openai-chat-completions")
class AzureOpenaiChatCompletionsLM(OpenAIChatCompletion):
    def __init__(
        self,
        model: str = os.getenv("AZURE_OPENAI_DEPLOYMENT_NAME"),
        base_url: str = os.getenv("AZURE_OPENAI_ENDPOINT"),
        api_version: str = os.getenv("AZURE_OPENAI_API_VERSION", "2025-03-01-preview"),
        truncate: bool = False,
        **kwargs,
    ) -> None:
        super().__init__()
        try:
            import openai
        except ModuleNotFoundError as exc:
            raise ModuleNotFoundError(
                "attempted to use 'openai' LM type, but package `openai` or `tiktoken` are not installed. \
    please install these via `pip install lm-eval[openai]` or `pip install -e .[openai]`",
            ) from exc
        self.model = model
        self.base_url = f"{base_url}/openai/deployments/{model}/chat/completions?api-version={api_version}"
        self.truncate = truncate
        self.client = openai.AzureOpenAI(
            azure_endpoint=base_url, api_version=api_version, api_key=self.api_key
        )

    @cached_property
    def api_key(self):
        key = os.environ.get("AZURE_OPENAI_API_KEY", None)
        if key is None:
            raise ValueError(
                "API key not found. Please set the `AZURE_OPENAI_API_KEY` environment variable."
            )
        return key
